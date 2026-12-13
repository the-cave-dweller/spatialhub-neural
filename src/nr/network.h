/* network.h — the DLSS 5 Neural Rendering network (third_party/OpenDLSS-NR) ready to be played into a game's command
   buffers: the model and the kernels loaded on a thread of ours, and one graph per render size, recorded once into a tape
   (nr_host.h).

   Threads. The LOADER thread owns the model, the kernels and the graphs, and is the only one that calls into the
   network's sources. The game's threads (the layer calls the plugin from one at a time) only look at finished entries,
   play their tapes and flush the uploads. `busy()` is the hand-over: while the loader builds, the game's side asks for
   nothing and gets nothing, and the frame goes on untouched. */
#pragma once
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nr_host.h"

namespace nrnet {

/* one render size, ready */
struct Entry {
  uint32_t width = 0, height = 0;           /* the picture the network runs on */
  uint32_t fullWidth = 0, fullHeight = 0;   /* its padded field */
  int chain = 0;                            /* asked for: 0 a barrier between launches · 1 linked by device counters */
  bool chained = false;                     /* and built so (a field too tall for the counters gets barriers) */
  VkBuffer features = VK_NULL_HANDLE;       /* f32 [full][16]: written by the pass before the network */
  VkBuffer head = VK_NULL_HANDLE;           /* f32 [full][4]: its answer */
  VkDeviceSize featuresBytes = 0, headBytes = 0;
  nrhost::Tape *tape = nullptr;
  nrhost::TapeCount count;
  uint64_t usedFrame = 0;
  double usedAt = 0.0, builtIn = 0.0;
  uint64_t serial = 0;                      /* never reused in the process (0.5.4: not per network, see network.cpp): what a
                                               descriptor set made for this entry is told by */
  void *graph = nullptr;                    /* the loader's: nr::Graph */
  std::string model;                        /* (0.3.0) the model's name it was built with («official» or one of the user's) */
  float blendScale = 1.0f;                  /* that model's own cap on the history */
  double linger = 5.0;                      /* (0.4.2) seconds unused before it goes; less for a compare's crop (src/compare.h) */
  /* (0.5.6) the uploads it needs went out with this ticket (nrhost::publishUploads): it may run once nrhost::flushedTicket()
     has reached it. And the last record that used it, as its owner counts them (0: none said) */
  uint64_t ticket = 0;
  uint64_t usedRecord = 0;
  double readyAt = 0.0;                     /* (0.5.6) when it was built: one of another model never used goes after a while */
};

struct Where {
  std::string kernels;   /* a folder with shaders/ and ptx/ (tools/build-kernels.sh) */
  std::string model;     /* a folder with manifest.json and model/ (the user's own extraction) */
  /* how the model was trained, as its own `model.conf` says (`training = temporal | single-frame | unknown`). The official
     extraction is temporal: it expects its previous answer carried along the motion. A single-frame model expects none */
  std::string training = "temporal";
  std::string name = "official";   /* (0.3.0) the name it was asked by */
  std::string conf;                /* a model of the user's own: its model.conf (docs/MODELS.md) */
};

class Network {
 public:
  /* the device's functions are bound here (nrhost::bind); throws std::runtime_error with the reason when it cannot be */
  Network(const nrhost::Owner &owner, VkInstance instance, VkPhysicalDevice physical, VkDevice device, const Where &where);
  ~Network();   /* the device is idle */

  /* the game's side. The entry for this size if it is ready; else nullptr, and the loader is asked for it. `model`: a model by
     its name (nrnet::find), empty for the one this network was made with. (0.3.0) Several models may be loaded at once on one
     network (the compare line puts one against another); they share the kernels, and each has its own weights on the card */
  Entry *want(uint32_t width, uint32_t height, int chain, uint32_t queueFamily, const std::string &model = std::string());
  /* (0.5.6) the entry for this size and model if it is built, even while the loader builds another; nothing is asked for.
     The viewer keeps showing the model it had while another one is made ready */
  Entry *ready(uint32_t width, uint32_t height, int chain, const std::string &model);
  /* (0.5.6) the model whose last graph is kept however long it goes unused (the one the user picked); and a model left
     behind, whose graphs go `seconds` after their last use once the card has run it */
  void setModel(const std::string &model);
  void retire(const std::string &model, double seconds);
  bool alive(uint64_t serial);     /* (0.5.6) an entry with this serial is still there */
  /* into the game's command buffer, in this order with the pass that writes the features between them: what waits to be
     uploaded (true when something went in), and the network */
  /* (0.5.6) every batch up to `throughTicket`, then at most maxBytes of copies more (nrhost::flushUploads) */
  bool flush(VkCommandBuffer commands, uint64_t maxBytes = UINT64_MAX, uint64_t throughTicket = 0);
  void play(Entry *entry, VkCommandBuffer commands);
  /* once a frame: frees what no command buffer can still use. (0.5.6) `doneRecord`: every record up to it has run on the
     card (an entry's usedRecord); the layer, which does not count so, leaves it out */
  void present(uint64_t frame, bool uploadsRan, uint64_t doneRecord = UINT64_MAX);

  bool busy() const { return state_.load(std::memory_order_acquire) == kLoading; }
  bool failed() const { return state_.load(std::memory_order_acquire) == kFailed; }
  std::string failure();           /* why the last build failed; empty when none did */
  bool failedFor(const std::string &model);   /* (0.4.2) the last build that failed was this model's (held back for 30 s) */
  /* the settings changed (the user turned it off and on, or picked another size): what failed may be tried again at once
     instead of after its 30 s. Never after a lost device */
  void retry();
  const std::string &modelName() const { return model_; }
  std::string said();              /* one line: what is loaded */
  float blendScale() const { return blendScale_; }
  uint32_t chainTimeouts();        /* waits of a chained graph that gave up: that frame was wrong (0 with barriers) */

 private:
  enum { kIdle = 0, kLoading = 1, kFailed = 2 };
  void run();
  void build(uint32_t width, uint32_t height, int chain, const std::string &model);
  void log(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

  nrhost::Owner host_{};
  VkInstance instance_;
  VkPhysicalDevice physical_;
  VkDevice device_;
  Where where_;
  std::atomic<int> state_{kIdle};
  std::thread loader_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false, asked_ = false;
  uint32_t askWidth_ = 0, askHeight_ = 0, askFamily_ = 0;
  int askChain_ = 0;
  std::string askModel_, model_;
  std::string failure_;
  double failedAt_ = 0.0;
  uint32_t failedWidth_ = 0, failedHeight_ = 0;
  std::string failedModel_;
  int failedChain_ = 0, failedForGood_ = false;
  std::vector<std::unique_ptr<Entry>> entries_;
  float blendScale_ = 1.0f;
  double modelSeconds_ = 0.0;
  /* the loader's (opaque here: the network's own types) */
  struct Core;
  Core *core_ = nullptr;
};

/* where the kernels and the model are, as this process sees them. Empty strings when not found; `why` says what was looked at.
   `model`: «official» (or empty) is the user's extraction of NVIDIA's own, looked for where SpatialHub looks; any other name is
   a model the user put in ~/.local/share/spatialhub/plugins/neural/models/<name>/ (with `manifest.json` and `model/`, as an
   extraction has them, and a `model.conf` that says how it was trained). Nothing is downloaded, and no name falls back to
   another model */
std::string automaticModel();
Where find(std::string *why, const std::string &model = std::string());

/* (0.3.0) a model of the user's own may be used: its folder's `model.conf` (docs/MODELS.md) says it is for this network and
   this plugin's format, and, for a delta merged onto the official extraction, that the official extraction is still the one
   it was merged onto. Empty when it may; else why not, in a sentence. `official` is the model the user extracted */
std::string compatible(const Where &where, const std::string &model);

}  // namespace nrnet
