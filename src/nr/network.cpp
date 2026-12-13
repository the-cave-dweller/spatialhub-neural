/* network.cpp — see network.h. */
#include "network.h"

#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <stdexcept>
#include <fstream>
#include <map>
#include <sstream>

#include "kernels.h"
#include "nr_graph.h"
#include "nr_model.h"
#include "numeric.h"
#include "json.h"
#include "sha256.h"
#include "reference.h"
#include "vk_context.h"

namespace nrnet {

namespace {
std::string fileText(const std::string &path);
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
  std::unique_ptr<nr::Kernels> kernels;
  /* (0.3.0) every model loaded, by its name: the network's own first. Each is its weights on the card */
  struct Loaded {
    std::unique_ptr<nr::Model> model;
    Where where;
    float blendScale = 1.0f;
  };
  std::map<std::string, Loaded> models;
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
  if (named) w.name = model;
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
    w.conf = root + "/model.conf";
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
  if (!w.model.empty() && named) {
    const std::string refusal = compatible(w, model);
    if (!refusal.empty()) {
      if (why) *why = refusal;
      w.model.clear();
    }
  }
  return w;
}

// An extraction may appear after the Re-Detailer has already been installed.
std::string automaticModel() {
  const Where official = find(nullptr, "official");
  if (!official.model.empty()) {
    try {
      const auto manifest = json::parse(fileText(official.model + "/manifest.json"));
      const auto &stages = manifest["stages"].array;
      bool ready = !stages.empty();
      for (const auto &stage : stages) {
        const std::string name = stage["file"].str();
        struct stat st{};
        if (name.empty() || name.find('/') != std::string::npos || stage["packedByteLength"].integer() <= 0 ||
            ::stat((official.model + "/model/" + name).c_str(), &st) || !S_ISREG(st.st_mode) ||
            st.st_size != stage["packedByteLength"].integer()) { ready = false; break; }
      }
      if (ready) return "official";
    } catch (const std::exception &) {
      // An import in progress can have an incomplete manifest.
    }
  }
  return "neural-re-detailer";
}

namespace {
std::string fileText(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}
/* `key = value` lines */
std::map<std::string, std::string> confOf(const std::string &text) {
  std::map<std::string, std::string> out;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos || line[0] == '#') continue;
    auto trim = [](std::string s) {
      while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
      size_t a = 0;
      while (a < s.size() && (s[a] == ' ' || s[a] == '\t')) a++;
      return s.substr(a);
    };
    out[trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
  }
  return out;
}
/* the official extraction's identity: its stages by id and SHA-256, as its manifest names them (docs/MODELS.md) */
std::string baseIdentity(const std::string &manifestText) {
  json::Value m = json::parse(manifestText);
  std::vector<std::string> parts;
  for (const json::Value &s : m["stages"].array) parts.push_back(s["id"].str() + ":" + s["sha256"].str());
  std::sort(parts.begin(), parts.end());
  std::string all;
  for (auto &p : parts) {
    for (char &c : p) c = (char)std::tolower((unsigned char)c);
    all += p + "\n";
  }
  return sha256Hex((const uint8_t *)all.data(), all.size());
}
}  // namespace

std::string compatible(const Where &where, const std::string &model) {
  if (where.conf.empty()) return {};
  const std::string conf = fileText(where.conf);
  if (conf.empty()) return "the model «" + model + "» has no model.conf: import it again with SpatialHub (Modelos › Importar) or tools/models.py";
  const auto c = confOf(conf);
  const auto get = [&](const char *k) {
    const auto it = c.find(k);
    return it == c.end() ? std::string() : it->second;
  };
  if (get("schema") != "1") return "the model «" + model + "» was registered by a newer plugin (model.conf schema «" + get("schema") + "»): update the plugin";
  if (!get("network").empty() && get("network") != "ht")
    return "the model «" + model + "» is for the «" + get("network") + "» network; this plugin runs the 71-block one (HT) only";
  std::string text = fileText(where.model + "/manifest.json");
  try {
    json::Value m = json::parse(text);
    if (m["totals"]["blockCount"].integer() != 71 || m["tensors"].array.size() != 153)
      return "the model «" + model + "» does not have the network's 71 blocks and 153 weight records: it is not for this network";
    /* every record the size the official extraction has: the FP8 layout is the network's (nr_graph checks the rest when it builds) */
    std::string why;
    const Where official = find(&why);
    if (!official.model.empty()) {
      json::Value o = json::parse(fileText(official.model + "/manifest.json"));
      std::map<std::string, int64_t> sizes;
      for (const json::Value &t : o["tensors"].array) sizes[t["name"].str()] = t["byteLength"].integer();
      for (const json::Value &t : m["tensors"].array) {
        const auto it = sizes.find(t["name"].str());
        if (it == sizes.end() || it->second != t["byteLength"].integer())
          return "the model «" + model + "»'s record " + t["name"].str() + " is not the shape the network has: it is not for this network";
      }
      const std::string base = get("base_sha256");
      if (!base.empty() && base != baseIdentity(fileText(official.model + "/manifest.json")))
        return "the model «" + model + "» was merged onto another official extraction than the one installed now: import it again";
    } else if (!get("base_sha256").empty()) {
      return "the model «" + model + "» is a change on the official model, which is not installed";
    }
  } catch (const std::exception &e) {
    return "the model «" + model + "»'s manifest.json cannot be read (" + e.what() + ")";
  }
  return {};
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
    : host_(owner), instance_(instance), physical_(physical), device_(device), where_(where), model_(where.name) {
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
  core_->models.clear();
  core_->kernels.reset(), core_->context.reset();
  delete core_;
  nrhost::unbind();
}

void Network::retry() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!failedForGood_) failedAt_ = 0.0;
}

bool Network::failedFor(const std::string &model) {
  std::lock_guard<std::mutex> lock(mutex_);
  return failedAt_ > 0.0 && failedModel_ == model;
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

Entry *Network::want(uint32_t width, uint32_t height, int chain, uint32_t queueFamily, const std::string &modelAsked) {
  const std::string &model = modelAsked.empty() ? model_ : modelAsked;
  const int state = state_.load(std::memory_order_acquire);
  if (state == kLoading) return nullptr;
  std::unique_lock<std::mutex> entriesLock(mutex_);
  for (auto &e : entries_)
    if (e->width == width && e->height == height && e->chain == chain && e->model == model) {
      /* a size that runs: the failure was another size's (or model's), and the menu should not say it any more. When that
         one is asked for again, the 30 s rule below still holds it back */
      if (state == kFailed && !failedForGood_) state_.store(kIdle, std::memory_order_release);
      return e.get();
    }
  {
    std::unique_lock<std::mutex> lock(std::move(entriesLock));
    if (failedAt_ > 0.0) {
      /* the same thing is not tried again at once (even after another size ran in between); another size, model, or the
         settings changed (retry), is */
      const bool same = failedWidth_ == width && failedHeight_ == height && failedChain_ == chain && failedModel_ == model;
      if (failedForGood_ || (same && now() - failedAt_ < 30.0)) return nullptr;
    }
    askWidth_ = width, askHeight_ = height, askChain_ = chain, askFamily_ = queueFamily, askModel_ = model, asked_ = true;
    state_.store(kLoading, std::memory_order_release);
  }
  wake_.notify_all();
  return nullptr;
}

bool Network::flush(VkCommandBuffer commands, uint64_t maxBytes, uint64_t throughTicket) {
  const uint64_t bytes = nrhost::flushUploads(commands, maxBytes, throughTicket);
  if (bytes >= (1u << 20))
    log("the network's weights go to the card with this frame: %llu MiB copied in its command buffer%s", (unsigned long long)(bytes >> 20),
        nrhost::uploadsPending() ? ", more with the next ones" : "");
  return bytes > 0;
}

Entry *Network::ready(uint32_t width, uint32_t height, int chain, const std::string &model) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto &e : entries_)
    if (e->width == width && e->height == height && e->chain == chain && e->model == model) return e.get();
  return nullptr;
}

void Network::setModel(const std::string &model) {
  std::lock_guard<std::mutex> lock(mutex_);
  model_ = model;
}

void Network::retire(const std::string &model, double seconds) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto &e : entries_)
    if (e->model == model) e->linger = std::min(e->linger, seconds);
}

bool Network::alive(uint64_t serial) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto &e : entries_)
    if (e->serial == serial) return true;
  return false;
}
void Network::play(Entry *entry, VkCommandBuffer commands) { nrhost::play(entry->tape, commands); }

void Network::present(uint64_t frame, bool uploadsRan, uint64_t doneRecord) {
  if (uploadsRan) nrhost::releaseStaging();
  if (busy()) return;
  std::lock_guard<std::mutex> lock(mutex_);   /* (0.5.6) the viewer looks entries up while the loader builds (ready) */
  /* a size no frame has used for a long while goes (never one a command buffer may still use: (0.5.6) with the records
     counted, only once the card has run the last one that used it) */
  const double t = now();
  for (size_t i = 0; i < entries_.size();) {
    Entry *e = entries_[i].get();
    /* (0.5.6) a graph of another model than the one picked that no frame ever used (the user changed the model, then changed
       it back before this one was ready) goes too */
    const bool neverUsed = !e->usedFrame && e->model != model_ && t - e->readyAt > 10.0 && nrhost::uploadsSettled();
    if (((e->usedFrame && frame > e->usedFrame + (e->linger < 5.0 ? 30 : 600) && t - e->usedAt > e->linger) || neverUsed) && e->usedRecord <= doneRecord &&
        (entries_.size() > 1 || e->model != model_)) {
      log("the network's %ux%u graph was not used for a while: freed", e->width, e->height);
      delete (nr::Graph *)e->graph;
      nrhost::freeTape(e->tape);
      entries_.erase(entries_.begin() + (long)i);
    } else {
      i++;
    }
  }
  /* (0.3.0) a model no graph uses any more goes too: its weights leave the card (it is read again if it is asked for again).
     (0.5.6) Never while a copy into its weights may not have run: a model whose graph failed to build has had its weights
     flushed all the same */
  if (!nrhost::uploadsSettled()) return;
  for (auto it = core_->models.begin(); it != core_->models.end();) {
    bool used = false;
    for (auto &e : entries_) used = used || e->model == it->first;
    if (used) {
      ++it;
      continue;
    }
    log("the model «%s» is not used any more: its weights leave the card", it->first.c_str());
    it = core_->models.erase(it);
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
    int chain;
    std::string model;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait(lock, [this] { return stop_ || asked_; });
      if (stop_) return;
      asked_ = false, width = askWidth_, height = askHeight_, chain = askChain_, model = askModel_;
    }
    std::string why;
    bool forGood = false;
    try {
      build(width, height, chain, model);
    } catch (const std::exception &e) {
      nrhost::discardUploads();   /* (0.5.6) what the failed graph queued never reaches a command buffer */
      why = e.what();
      forGood = why.find(": -4") != std::string::npos;   /* VK_ERROR_DEVICE_LOST: the game is going */
    } catch (...) {
      nrhost::discardUploads();
      why = "an error without a name";
    }
    if (why.empty()) {
      state_.store(kIdle, std::memory_order_release);
    } else {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        failure_ = why, failedAt_ = now(), failedWidth_ = width, failedHeight_ = height, failedChain_ = chain, failedModel_ = model;
        /* a model that cannot be had is that model's failure, not the device's: another model, or the first again, may still run */
        failedForGood_ = forGood;
      }
      log("the network stays off for %ux%u with the model «%s»: %s", width, height, model.c_str(), why.c_str());
      state_.store(kFailed, std::memory_order_release);
    }
  }
}

void Network::build(uint32_t width, uint32_t height, int chain, const std::string &modelName) {
  const double t0 = now();
  Core &c = *core_;
  std::string defaultModel;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    defaultModel = model_;   /* (0.5.6) the viewer may change it (setModel) */
  }
  if (!c.context) {
    c.context = std::make_unique<vk::Context>(instance_, physical_, device_, askFamily_, 0);
    c.kernels = std::make_unique<nr::Kernels>(*c.context, where_.kernels + "/shaders");
    c.kernels->setSiluTable(ref::siluTable());
    nrhost::publishUploads();   /* (0.5.6) kept whatever comes after: they go out on their own */
  }
  auto loaded = c.models.find(modelName);
  if (loaded == c.models.end()) {
    Where where = where_;
    if (modelName != where_.name) {
      std::string why;
      where = find(&why, modelName);
      if (where.model.empty()) throw std::runtime_error(why);
    }
    Core::Loaded l;
    l.where = where;
    l.model = std::make_unique<nr::Model>(*c.context, where.model, false);
    const nr::Tensor &blend = l.model->tensor(70, 0, "blend_scale");
    l.blendScale = blend.byteLength >= 2 ? num::f16ToF32((uint16_t)(blend.bytes[0] | (blend.bytes[1] << 8))) : 1.0f;
    if (modelName == defaultModel) blendScale_ = l.blendScale, modelSeconds_ = now() - t0;
    log("the network's model «%s» is read (%s, %u blocks, %.2f s) on %s, %u SMs", modelName.c_str(), where.model.c_str(), l.model->blockCount(), now() - t0,
        c.context->deviceName().c_str(), c.context->smCount());
    loaded = c.models.emplace(modelName, std::move(l)).first;
    nrhost::publishUploads();   /* (0.5.6) the weights: kept whatever the graph does, so they go out now, a part each frame */
  }
  nr::Model &model = *loaded->second.model;
  nr::Kernels::setChainEnabled(chain == 1);
  const nr::Geometry geometry = nr::Geometry::fromValid(width, height);
  auto graph = std::make_unique<nr::Graph>(*c.context, model, *c.kernels, geometry, nr::Graph::Options{});
  nr::Activation *features = graph->allocate("input features", geometry.fullWidth * geometry.fullHeight, 16, nr::Format::F32);
  nrhost::Tape *tape = nrhost::newTape();
  try {
    graph->record(nrhost::handleOf(tape), *features);
    /* the tests' way to a build that fails after the graph queued its uploads (tests/run_viewer_test.sh): SHN_TEST_FAIL_BUILD=WxH */
    if (const char *fail = getenv("SHN_TEST_FAIL_BUILD"); fail && std::to_string(width) + "x" + std::to_string(height) == fail)
      throw std::runtime_error("a failure asked for by SHN_TEST_FAIL_BUILD");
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
  /* (0.5.4) the serial counts in the process, not in this network. The module keeps the descriptor sets it made for an entry
     by its serial (plugin.cpp, netSetsFor); a network made again (after the round trip gave the network back, or the device's
     network replaced) counted from 1 again, found the sets of the first one's entry 1, and its passes read and wrote that
     network's freed buffers: MEASURED in NINJA GAIDEN 2 on 6 Dec 2026, Xid 13 «MMU Fault» on the game's card right after the
     network came back from the RTX 5080, and the game hung on its next fence */
  static std::atomic<uint64_t> serials{0};
  e->builtIn = now() - t0, e->serial = ++serials, e->readyAt = now();
  e->model = modelName, e->blendScale = loaded->second.blendScale;
  e->ticket = nrhost::publishUploads();   /* (0.5.6) before anyone can see the entry */
  e->graph = graph.release();
  log("the network is ready for %ux%u (field %ux%u): %u kernel launches and %u dispatches, %s, built in %.2f s · %llu MiB on the card", width, height,
      geometry.fullWidth, geometry.fullHeight, e->count.launches, e->count.dispatches, e->chained ? "chained by device counters" : "a barrier between launches",
      e->builtIn, (unsigned long long)(nrhost::deviceBytes() >> 20));
  if (chain == 1 && !e->chained) log("chaining was asked for and this size cannot have it: barriers");
  std::lock_guard<std::mutex> lock(mutex_);
  entries_.push_back(std::move(e));
}

}  // namespace nrnet
