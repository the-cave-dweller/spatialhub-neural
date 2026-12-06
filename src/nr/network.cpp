/* network.cpp — see network.h. */
#include "network.h"

#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <stdexcept>

#include "kernels.h"
#include "nr_graph.h"
#include "nr_model.h"
#include "numeric.h"
#include "reference.h"
#include "vk_context.h"

namespace nrnet {

namespace {
double now() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
bool isFile(const std::string &path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
std::string dataHome() {
  const char *x = std::getenv("XDG_DATA_HOME");
  if (x && x[0] == '/') return x;
  const char *h = std::getenv("HOME");
  return std::string(h ? h : "") + "/.local/share";
}
}  // namespace

struct Network::Core {
  std::unique_ptr<vk::Context> context;
  std::unique_ptr<nr::Model> model;
  std::unique_ptr<nr::Kernels> kernels;
};

Where find(std::string *why, const std::string &model) {
  Where w;
  std::string looked;
  /* the kernels: next to this module, as the build and the install leave them */
  std::vector<std::string> kernelDirs;
  if (const char *e = std::getenv("SPATIALHUB_NEURAL_KERNELS"); e && e[0]) kernelDirs.push_back(e);
  Dl_info info{};
  if (dladdr((void *)&find, &info) && info.dli_fname) {
    std::string dir = info.dli_fname;
    const size_t slash = dir.rfind('/');
    dir = slash == std::string::npos ? "." : dir.substr(0, slash);
    kernelDirs.push_back(dir + "/nr"), kernelDirs.push_back(dir + "/plugin/nr");
  }
  for (const std::string &d : kernelDirs) {
    if (isFile(d + "/shaders/ops.spv") && isFile(d + "/ptx/block32_e4m3_f2.ptx")) {
      w.kernels = d;
      break;
    }
    looked += (looked.empty() ? "" : ", ") + d;
  }
  if (w.kernels.empty() && why) *why = "the network's kernels are not installed (looked in " + looked + ")";
  /* the model: the user's own extraction. The same places, in the same order, as SpatialHub's `spatialhub neural status` */
  std::vector<std::string> modelDirs;
  const bool named = !model.empty() && model != "official";
  if (named) {
    /* a model of the user's own, by its folder's name: letters, digits, dot, dash and underscore, so that it names no path */
    bool plain = model.size() <= 64 && model[0] != '.';
    for (const char c : model) plain = plain && (std::isalnum((unsigned char)c) || c == '.' || c == '-' || c == '_');
    if (!plain) {
      if (why && why->empty()) *why = "«" + model + "» is not a model's name (letters, digits, dot, dash and underscore)";
      return w;
    }
    const std::string root = dataHome() + "/spatialhub/plugins/neural/models/" + model;
    modelDirs.push_back(root), modelDirs.push_back(root + "/full");
    w.training = "unknown";
    if (FILE *f = fopen((root + "/model.conf").c_str(), "r")) {
      char line[256];
      while (fgets(line, sizeof line, f)) {
        char key[64], value[64];
        if (sscanf(line, " %63[a-z_] = %63[a-z-]", key, value) == 2 && std::string(key) == "training") w.training = value;
      }
      fclose(f);
    }
    if (w.training != "temporal" && w.training != "single-frame") w.training = "unknown";
  } else {
    if (const char *e = std::getenv("SPATIALHUB_NEURAL_MODEL"); e && e[0]) modelDirs.push_back(e);
    modelDirs.push_back(dataHome() + "/spatialhub/plugins/neural/model/full");   /* the plugin's own place (tools/find-model.sh) */
    modelDirs.push_back(dataHome() + "/odysseyvk/models/neural-rendering/full");
    modelDirs.push_back(dataHome() + "/neural-forge/model/full");
  }
  looked.clear();
  for (const std::string &d : modelDirs) {
    if (isFile(d + "/manifest.json")) {
      w.model = d;
      break;
    }
    looked += (looked.empty() ? "" : ", ") + d;
  }
  if (w.model.empty() && why && why->empty())
    *why = named ? "the model «" + model + "» is not installed (looked in " + looked + ")"
                 : "no model was found: the user extracts it from their own files (looked in " + looked + ")";
  return w;
}

void Network::log(const char *fmt, ...) {
  char line[900];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(line, sizeof line, fmt, ap);
  va_end(ap);
  if (host_.log) host_.log(host_.context, line);
}

Network::Network(const nrhost::Owner &owner, VkInstance instance, VkPhysicalDevice physical, VkDevice device, const Where &where)
    : host_(owner), instance_(instance), physical_(physical), device_(device), where_(where) {
  std::string why;
  if (!nrhost::bind(owner, instance, physical, device, &why)) throw std::runtime_error(why);
  core_ = new Core;
  loader_ = std::thread([this] { run(); });
}

Network::~Network() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  if (loader_.joinable()) loader_.join();
  /* the device is idle: nothing recorded can still use any of this */
  for (auto &e : entries_) {
    delete (nr::Graph *)e->graph;
    nrhost::freeTape(e->tape);
  }
  entries_.clear();
  core_->kernels.reset(), core_->model.reset(), core_->context.reset();
  delete core_;
  nrhost::unbind();
}

std::string Network::failure() {
  std::lock_guard<std::mutex> lock(mutex_);
  return failure_;
}

std::string Network::said() {
  if (busy()) return "loading";
  char b[200];
  std::string out;
  for (auto &e : entries_) {
    snprintf(b, sizeof b, "%s%ux%u (field %ux%u, %u launches, %u dispatches, %s)", out.empty() ? "" : ", ", e->width, e->height, e->fullWidth, e->fullHeight,
             e->count.launches, e->count.dispatches, e->chained ? "chained" : "barriers");
    out += b;
  }
  snprintf(b, sizeof b, "%s · %llu MiB on the card", out.empty() ? "no size built yet" : "", (unsigned long long)(nrhost::deviceBytes() >> 20));
  return out + b;
}

uint32_t Network::chainTimeouts() {
  if (busy() || !core_->kernels) return 0;
  return core_->kernels->chainTimeouts().waits;
}

Entry *Network::want(uint32_t width, uint32_t height, bool chain, uint32_t queueFamily) {
  const int state = state_.load(std::memory_order_acquire);
  if (state == kLoading) return nullptr;
  for (auto &e : entries_)
    if (e->width == width && e->height == height && e->chain == chain) return e.get();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (state == kFailed) {
      /* the same thing is not tried again at once; another size, or the settings changed, is */
      const bool same = failedWidth_ == width && failedHeight_ == height && failedChain_ == chain;
      if (failedForGood_ || (same && now() - failedAt_ < 30.0)) return nullptr;
    }
    askWidth_ = width, askHeight_ = height, askChain_ = chain, askFamily_ = queueFamily, asked_ = true;
    state_.store(kLoading, std::memory_order_release);
  }
  wake_.notify_all();
  return nullptr;
}

bool Network::flush(VkCommandBuffer commands) {
  const uint64_t bytes = nrhost::flushUploads(commands);
  if (bytes) log("the network's weights go to the card with this frame: %llu MiB copied in its command buffer", (unsigned long long)(bytes >> 20));
  return bytes > 0;
}
void Network::play(Entry *entry, VkCommandBuffer commands) { nrhost::play(entry->tape, commands); }

void Network::present(uint64_t frame, bool uploadsRan) {
  if (uploadsRan) nrhost::releaseStaging();
  if (busy()) return;
  /* a size no frame has used for a long while goes (never one a command buffer may still use) */
  const double t = now();
  for (size_t i = 0; i < entries_.size();) {
    Entry *e = entries_[i].get();
    if (e->usedFrame && frame > e->usedFrame + 600 && t - e->usedAt > 5.0 && entries_.size() > 1) {
      log("the network's %ux%u graph was not used for a while: freed", e->width, e->height);
      delete (nr::Graph *)e->graph;
      nrhost::freeTape(e->tape);
      entries_.erase(entries_.begin() + (long)i);
    } else {
      i++;
    }
  }
}

void Network::run() {
  /* a thread of ours inside somebody's game (under Wine, a process full of its own signals): none of them are for us */
  sigset_t all;
  sigfillset(&all);
  sigdelset(&all, SIGSEGV), sigdelset(&all, SIGBUS), sigdelset(&all, SIGFPE), sigdelset(&all, SIGILL);
  pthread_sigmask(SIG_BLOCK, &all, nullptr);
  pthread_setname_np(pthread_self(), "shn-network");
  while (true) {
    uint32_t width, height;
    bool chain;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait(lock, [this] { return stop_ || asked_; });
      if (stop_) return;
      asked_ = false, width = askWidth_, height = askHeight_, chain = askChain_;
    }
    std::string why;
    bool forGood = false;
    try {
      build(width, height, chain);
    } catch (const std::exception &e) {
      why = e.what();
      forGood = why.find(": -4") != std::string::npos;   /* VK_ERROR_DEVICE_LOST: the game is going */
    } catch (...) {
      why = "an error without a name";
    }
    if (why.empty()) {
      state_.store(kIdle, std::memory_order_release);
    } else {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        failure_ = why, failedAt_ = now(), failedWidth_ = width, failedHeight_ = height, failedChain_ = chain, failedForGood_ = forGood;
      }
      log("the network stays off for %ux%u: %s", width, height, why.c_str());
      state_.store(kFailed, std::memory_order_release);
    }
  }
}

void Network::build(uint32_t width, uint32_t height, bool chain) {
  const double t0 = now();
  Core &c = *core_;
  if (!c.context) {
    c.context = std::make_unique<vk::Context>(instance_, physical_, device_, askFamily_, 0);
    c.model = std::make_unique<nr::Model>(*c.context, where_.model, false);
    c.kernels = std::make_unique<nr::Kernels>(*c.context, where_.kernels + "/shaders");
    c.kernels->setSiluTable(ref::siluTable());
    const nr::Tensor &blend = c.model->tensor(70, 0, "blend_scale");
    blendScale_ = blend.byteLength >= 2 ? num::f16ToF32((uint16_t)(blend.bytes[0] | (blend.bytes[1] << 8))) : 1.0f;
    modelSeconds_ = now() - t0;
    log("the network's model is read (%s, %u blocks, %.2f s) on %s, %u SMs", where_.model.c_str(), c.model->blockCount(), modelSeconds_,
        c.context->deviceName().c_str(), c.context->smCount());
  }
  nr::Kernels::setChainEnabled(chain);
  const nr::Geometry geometry = nr::Geometry::fromValid(width, height);
  auto graph = std::make_unique<nr::Graph>(*c.context, *c.model, *c.kernels, geometry, nr::Graph::Options{});
  nr::Activation *features = graph->allocate("input features", geometry.fullWidth * geometry.fullHeight, 16, nr::Format::F32);
  nrhost::Tape *tape = nrhost::newTape();
  try {
    graph->record(nrhost::handleOf(tape), *features);
  } catch (...) {
    nrhost::freeTape(tape);
    throw;
  }
  auto e = std::make_unique<Entry>();
  e->width = width, e->height = height, e->fullWidth = geometry.fullWidth, e->fullHeight = geometry.fullHeight;
  e->chain = chain, e->chained = graph->chained();
  e->features = features->buffer.buffer, e->featuresBytes = features->buffer.size;
  e->head = graph->head().buffer.buffer, e->headBytes = graph->head().buffer.size;
  e->tape = tape, e->count = nrhost::count(tape);
  e->builtIn = now() - t0, e->serial = ++serials_;
  e->graph = graph.release();
  log("the network is ready for %ux%u (field %ux%u): %u kernel launches and %u dispatches, %s, built in %.2f s · %llu MiB on the card", width, height,
      geometry.fullWidth, geometry.fullHeight, e->count.launches, e->count.dispatches, e->chained ? "chained by device counters" : "a barrier between launches",
      e->builtIn, (unsigned long long)(nrhost::deviceBytes() >> 20));
  if (chain && !e->chained) log("chaining was asked for and this size cannot have it: barriers");
  entries_.push_back(std::move(e));
}

}  // namespace nrnet
