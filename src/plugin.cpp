/* plugin.cpp — SpatialHub Neural: the plugin SpatialHub's Vulkan layer loads inside a game (include/spatialhub/neural_plugin.h).

   At the upscaler's evaluate the layer hands over the game's command buffer and the frame's images; this file records,
   into that command buffer:
       the game's colour  → `in`   (ours, RGBA16F; a copy, or a blit when the game's format is another)
       the pass           in → `out`
       `out`              → the game's colour, in place
   so the upscaler reads what the pass wrote. The game's images are only ever touched with transfer commands: nothing of
   ours is bound to them, and no view of them is made.

   The pass is THE NETWORK (milestone 2): NVIDIA's DLSS 5 Neural Rendering network as third_party/OpenDLSS-NR implements
   it, on the user's own extracted model, between two compute passes of ours (shaders/nr_pre.comp: the display proxy and
   the network's input lanes; shaders/nr_post.comp: its answer back in the game's scene values). src/nr/ holds how that
   runs on a game's device: no queue, no push constants, the graph recorded once into a tape. `network = off` in the
   settings puts milestone 1's test pass (shaders/test_pass.comp) in its place, which also holds the depth and the
   motion vectors and shows them.

   Whatever keeps the network from running (no RTX 40, the extension not on in the game's device, no model, no memory, a
   size it cannot do) leaves the frame untouched and says why in the layer's log, once, and in the status line.

   The network's history is here too: its previous answer, carried to where each pixel was by the game's motion vectors,
   goes back into it and is blended with the new answer by the network's own weight (shaders/nr_blend.comp). Without
   it every frame is invented afresh and what the network adds flickers as the picture moves. The camera's jitter is not
   known from a layer, so the carried answer is off by a part of a pixel (docs/DESIGN.md, section 7).

   `placement = auto`: before the upscaler where that can be done, and after it by itself where it cannot (the layer found
   no input to hold, or the hold was refused, or the evaluate reads guide images as Ray Reconstruction does).

   What is not here yet: the edit cache, the VRAM guard, a scene-cut detector.

   Rules this file keeps (the interface's): no push constants, nothing on the graphics bind point, the game's images back
   in the layout they came in, our writes visible to every later command; what the recorded commands use lives until the
   device is destroyed or was last used 600 presents and 5 seconds ago. */
#include "spatialhub/neural_plugin.h"

#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <atomic>
#include <thread>

#include "compare.h"   /* (0.4.2) two models side by side */
#include "fovea.h"         /* (0.4.0) foveation steered by the head */
#include "passes.h"        /* (0.4.7) where each pass runs while the area is on */
#include "nr/network.h"
#include "offload.h"   /* (0.5.0) the network on the other card */
#include "remote.h"
#include "nr_blend_spv.h"    /* generated from shaders/nr_blend.comp */
#include "nr_blend_cache_spv.h"   /* the same with SHN_CACHE: it keeps the proxy too */
#include "nr_cache_spv.h"    /* generated from shaders/nr_cache.comp */
#include "nr_post_spv.h"     /* generated from shaders/nr_post.comp */
#include "nr_pre_spv.h"      /* generated from shaders/nr_pre.comp */
#include "nr_choose_spv.h"   /* (0.5.0) the offload's passes on this card (src/remote.h) */
#include "nr_fetch_spv.h"
#include "nr_send_spv.h"
#include "nr_cache_offload_spv.h"
#include "nr_pre_remote_spv.h"     /* and the other card's two (SHN_REMOTE) */
#include "nr_blend_remote_spv.h"
#include "presets.h"
#include "test_pass_spv.h"   /* generated from shaders/test_pass.comp */
#include "fov_saliency_spv.h" /* generated from shaders/fov_saliency.comp */

/* (0.5.11) the version is the project's (CMakeLists.txt), as the viewer's has been: this one stayed «0.5.6» from 0.5.6 to 0.5.10,
   so the game's log and status file named a version that was not the one running */
#ifndef SHN_VERSION_TEXT
#define SHN_VERSION_TEXT "unknown"
#endif

namespace {

double now() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* the device's functions, from below the layer */
#define SHN_FUNCTIONS(F) \
  F(CreateImage) F(DestroyImage) F(GetImageMemoryRequirements) F(BindImageMemory) F(CreateImageView) F(DestroyImageView) \
  F(CreateBuffer) F(DestroyBuffer) F(GetBufferMemoryRequirements) F(BindBufferMemory) F(AllocateMemory) F(FreeMemory) \
  F(MapMemory) F(UnmapMemory) F(CreateSampler) F(DestroySampler) F(CreateShaderModule) F(DestroyShaderModule) \
  F(CreateDescriptorSetLayout) F(DestroyDescriptorSetLayout) F(CreatePipelineLayout) F(DestroyPipelineLayout) \
  F(CreateComputePipelines) F(DestroyPipeline) F(CreateDescriptorPool) F(DestroyDescriptorPool) F(AllocateDescriptorSets) \
  F(UpdateDescriptorSets) F(CreateQueryPool) F(DestroyQueryPool) F(GetQueryPoolResults) F(CmdPipelineBarrier) \
  F(CmdCopyImage) F(CmdBlitImage) F(CmdCopyImageToBuffer) F(CmdUpdateBuffer) F(CmdBindPipeline) F(CmdBindDescriptorSets) \
  F(CmdDispatch) F(CmdResetQueryPool) F(CmdWriteTimestamp) F(CmdFillBuffer) F(CmdCopyBuffer)

struct Vk {
#define F(name) PFN_vk##name name = nullptr;
  SHN_FUNCTIONS(F)
#undef F
};

struct Image {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};
struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void *mapped = nullptr;
  VkDeviceSize size = 0;
};

/* the passes' parameters, as the shaders read them (std140; shaders/test_pass.comp reads the first four lines,
   shaders/nr_frame.glsl all of it) */
struct Params {
  int32_t size[2];
  int32_t depthSize[2];
  int32_t stage, depthMode, hasMotion, debug;
  float strength, split, white, side;   /* side: 0 the edit left of the compare line · 1 right of it */
  uint32_t fullWidth, fullHeight, validWidth, validHeight;
  uint32_t seed;
  float autoMask, paperWhite, colorStrength;
  float intensity, localTone, localStructure, skinStructure;
  float style;
  uint32_t scaled, historyValid;
  float blendScale, motionScaleX, motionScaleY;
  float gradeShadows, gradeContrast, gradeSaturation, gradeWarmth;   /* the grade after the style's (nr_post.comp); all zero: none */
  uint32_t keepOther;                     /* (0.3.0) nr_post.comp leaves the other side of the line as it is: a second model is there */
  float cacheLow, cacheHigh;              /* (0.3.0) the edit cache's test (nr_cache.comp) */
  uint32_t cacheSlot;
  float cropLo, cropSpan;                 /* (0.4.2) the compare's crop of the grid (src/compare.h); 0 and 1: all of it */
  fovea::Params fov;                      /* (0.4.0) the foveation's warp, this frame's and the previous one's (src/fovea.h) */
  remote::Params remote;                  /* (0.5.0) the offload to the other card (src/remote.h) */
};

/* what one stage works with at one size: made when a frame of that shape first comes, kept while they keep coming */
struct Shape {
  uint32_t stage = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{}, depthExtent{};
  int depthMode = 0;
  bool hasMotion = false;
  bool guided = false;   /* (0.5.11) Ray Reconstruction's input, before it: a history of its own, apart from Super Resolution's */
  bool same(const Shape &o) const {
    return stage == o.stage && format == o.format && extent.width == o.extent.width && extent.height == o.extent.height &&
           depthExtent.width == o.depthExtent.width && depthExtent.height == o.depthExtent.height && depthMode == o.depthMode && hasMotion == o.hasMotion &&
           guided == o.guided;
  }
};
/* the two sets the network's passes use with one of its sizes: the features and the answer are that size's buffers */
struct NetSets {
  uint64_t serial = 0;   /* nrnet::Entry::serial */
  int pass = 0;          /* which of the frame's passes: each has a history of its own (kPasses and up: the compare model's) */
  bool cache = false;    /* (0.3.0) made for the edit cache: the proxies below, and the blend's set has them */
  Image proxy[2];        /* with the cache: the proxy each answer stood on, by the same turns as the history */
  int carried = 0;       /* frames in a row the edit was carried instead of the network run */
  VkDescriptorPool pool = VK_NULL_HANDLE;
  /* the network's answers kept from frame to frame, at its own size: one is read while the other is written, by turns */
  Image history[2];
  VkDescriptorSet sets[2][3] = {};   /* [which history is read][before the network · the blend · back to the picture] */
  uint32_t turn = 0;
  bool fresh = true;                 /* the history images have never been written */
  uint64_t lastEvaluate = 0;
  double lastAt = 0.0;
  uint32_t lastCrop = 0;             /* (0.4.2) where the compare's crop started when the history was written */
  fovea::Zone lastZone;              /* (0.4.0) the warp the history was written with (off: none) */
  fovea::FaceHistory lastFaces;   /* (0.4.1) the faces' crops its tiles' history was written with */
};
/* (0.5.0) the round trip's side on this card, for one size of the network's field (src/remote.h): the carried answer and the
   proxy it stands on (one read while the other is written, by turns), the proxies kept per ring slot for answers to land on,
   the offload's state, and the shared ring as this device imports it */
struct Trip {
  uint32_t width = 0, height = 0;
  Image history[2], proxy[2];
  Buffer proxies, state;
  Buffer sent;   /* this hold's input on this card, before the copy takes it into the ring */
  std::shared_ptr<remote::Ring> ring;
  VkBuffer ringBuffer = VK_NULL_HANDLE;
  VkDeviceMemory ringMemory = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet carry[2] = {}, send[2] = {}, post[2] = {};   /* [turn] */
  uint32_t turn = 0;
  bool fresh = true;
  uint64_t lastEvaluate = 0;
  double lastAt = 0.0;
  fovea::Zone lastZone;
  uint32_t lagSeen[6] = {};   /* the state's counts when last read */
  uint64_t usedFrame = 0;
  double usedAt = 0.0;
};
struct Work {
  Shape shape;
  Image in, out, motion;
  Buffer depth, params;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  std::vector<NetSets> netSets;
  std::vector<std::unique_ptr<Trip>> trips;   /* (0.5.0) */
  uint64_t usedFrame = 0;
  double usedAt = 0.0;
};

struct Dump {
  bool pending = false;
  uint32_t stage = 0, slot = 0;
  uint64_t hold = 0;
  VkExtent2D extent{};
  VkFormat format = VK_FORMAT_UNDEFINED;
  Buffer in, out, motion;   /* motion: the game's vectors as held (RG16F at the colour's size), when they were */
  bool hasMotion = false;
  float motionScale[2] = {0, 0};
  double at = 0.0;
};
constexpr int kDumps = 4;   /* holds in a row that one request may dump (the file's number) */

constexpr uint32_t kSlots = 64;   /* holds whose timestamps may be pending at once */
constexpr int kPasses = 3;        /* the network at most this many times in one hold */
constexpr uint32_t kStamps = 6;   /* a hold's timestamps: start, the first pass's start, each pass's end, end */

struct Plugin {
  ShnHost host{};
  Vk vk;
  VkDevice dev = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties memory{};
  PFN_vkGetPhysicalDeviceFormatProperties formatProps = nullptr;
  double nsPerTick = 1.0;
  std::string stateDir, dumpDir;

  VkSampler sampler = VK_NULL_HANDLE, linearSampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE, prePipeline = VK_NULL_HANDLE, blendPipeline = VK_NULL_HANDLE, postPipeline = VK_NULL_HANDLE;
  VkPipeline cachePipeline = VK_NULL_HANDLE, blendCachePipeline = VK_NULL_HANDLE;   /* (0.3.0) the edit cache's, made when it is first on */
  /* (0.3.0) per slot: the pixels the cache pass dropped and the ones it saw. Counted on the card (atomics on host-visible memory
     cross the bus one by one: MEASURED 3.5 ms a pass in Raji) and copied to the host-visible one after the pass */
  Buffer counters, countersHost;
  VkQueryPool queries = VK_NULL_HANDLE;
  std::vector<std::unique_ptr<Work>> works;

  /* the network: made at the first hold that wants it (a game makes and drops devices before the one it draws with) */
  VkInstance instance = VK_NULL_HANDLE;
  std::string deviceName, appId;
  bool hasCuda = false;
  std::unique_ptr<nrnet::Network> net;
  bool netTried = false;
  std::string netOff;           /* why there is no network on this device; empty while there may be one */
  std::string netSaid;          /* the last reason logged, so that each is logged once */
  uint64_t uploadHold = 0;      /* the hold whose command buffer carries the weights' copies; 0: none pending */
  bool uploadRan = false;
  uint32_t netSize[2] = {0, 0};
  bool toldWaiting = false;
  /* (0.5.11) the layer gave no motion vectors although the history or the edit cache is asked for: said once per settings.
     `motionGiven`: the last hold's, for the status file (-1 no hold yet) */
  bool toldNoMotion = false;
  int motionGiven = -1;
  long netSkipped = 0;          /* holds left untouched because the network was not ready, or could not run */

  /* settings (configure) */
  bool enabled = true;
  bool network = true;          /* false: the test pass */
  bool chain = false;           /* the network's launches linked by device counters instead of barriers */
  bool autoMask = true, movingNoise = false;
  float modelResolution = 1.0f, exposure = 1.0f, colorStrength = 1.0f;
  bool history = true;          /* the previous answer goes back into the network, carried by the game's motion vectors */
  /* (0.3.0) which model: «official» (the user's extraction) or one of the user's own (docs/MODELS.md). `compare_model`: with
     the compare line on, that model's edit is on the other side of it instead of the picture as it came */
  std::string model = "official", compareModel;
  std::string modelOff;         /* why the chosen model cannot run (it is not installed, or not for this network); said once */
  /* (0.3.0) THE EDIT CACHE, Neural Forge's `model_interval`: the network runs on one frame of every N and the frames in between
     get its edit carried along the game's motion vectors (nr_cache.comp). 1: off, and nothing of it is made */
  int modelInterval = 1;
  float cacheLow = 0.03f, cacheHigh = 0.10f, cacheDropLimit = 0.20f;
  bool forceRun = true;         /* the next hold runs the network whatever the interval says (settings changed; many pixels dropped) */
  long cachedHolds = 0, cacheN = 0, cacheRefused = 0;
  double cacheSum = 0.0, cacheLast = 0.0, droppedSum = 0.0;
  double droppedLast = 0.0;     /* the part of the picture the last cache pass dropped */
  /* the network again on its own answer, up to three times, each pass at a size and a strength of its own (0: the first's) */
  int passes = 1;
  float passScale[kPasses] = {0, 0, 0}, passIntensity[kPasses] = {1, 1, 1};
  /* a later pass may have a look of its own (passN_preset, passN_style, passN_local_tone…); what it does not say is the
     first pass's. kAsFirst: not said */
  static constexpr float kAsFirst = -100.0f;
  float passBase[kPasses] = {kAsFirst, kAsFirst, kAsFirst}, passTone[kPasses] = {kAsFirst, kAsFirst, kAsFirst},
        passStructure[kPasses] = {kAsFirst, kAsFirst, kAsFirst}, passSkin[kPasses] = {kAsFirst, kAsFirst, kAsFirst};
  int passStyle[kPasses] = {-1, -1, -1};
  passes::Options later;   /* (0.4.7) where each pass runs while the area is on (src/passes.h) */
  double passLast[kPasses] = {0, 0, 0};
  /* what the game's stored vectors are: 0 pixels of their own image (MEASURED in Raji: vectors at the output's size, in
     output pixels) · 1 pixels of the colour held · 2 parts of the picture · 3 clip space */
  int motionUnits = 0;
  float motionSign = 1.0f;      /* 1: they point from a pixel to where it was · -1: from where it was */
  /* `placement = auto`: before the upscaler where it can be, after it where it cannot */
  bool autoPlacement = false, actingAfter = false;
  uint64_t beforeOffered = 0;   /* the last evaluate whose input could be held before the upscaler (ready or not) */
  long beforeMissed = 0;        /* evaluates in a row without one */
  std::string beforeWhy;        /* why the last one could not */
  long historyHolds = 0, freshHolds = 0;
  /* (0.5.11) holds on Ray Reconstruction's input (SHN_FRAME_GUIDED), and of them those whose history stayed where each pixel
     is because the layer gave no vectors; when the layer last offered the after stage (auto: RR goes there if it can) */
  long guidedHolds = 0, guidedStill = 0;
  double afterOfferedAt = -10.0;
  bool toldGuidedPath = false;
  int debug = 1;
  /* the compare: off, the whole picture is edited; on, only one side of the line at `split` (the left one, unless
     `compare_side = right`). SpatialHub's panel puts its own preview line here while it is over the game, with the edit
     on the right: its lines come after the game's own */
  bool compare = false, editRight = false;
  float split = 0.5f;
  /* (0.4.2) two models on the line (compare.h): the sides swapped, and each side's crop of the grid (the last hold's widths: the
     chosen model's side, then the other's). (0.5.9) Both sides wear the page's look */
  bool compareSwap = false, compareCrop = true;   /* compareCrop: `compare_crop = 0` runs both on the whole grid (to measure) */
  cmp::Sides sides;
  uint32_t compareWidths[2] = {0, 0};
  /* what the network is conditioned with (presets.h): a strength preset, each of its values changeable by its own
     line, and a style. In the test pass only the intensity acts, as its strength */
  /* (0.5.11) the look a game has when the settings do not say: SpatialHub's factory look (Remix, intensity 2, natural) */
  int strengthPreset = presets::kRemix, style = presets::kNatural;
  float intensity = 2.0f, localTone = 0.30f, localStructure = 0.70f, skinStructure = 0.50f;
  /* a grade of our own on the network's answer, after the style's and before the intensity (presets.h): each -1..1, 0 none */
  float gradeShadows = 0.0f, gradeContrast = 0.0f, gradeSaturation = 0.0f, gradeWarmth = 0.0f;
  /* (0.4.0) foveation (src/fovea.h): the user's choice, the centre steered by the head, and what the last hold ran */
  fovea::Options fov;
  fovea::Steer steer;
  VkPipeline saliencyPipeline = VK_NULL_HANDLE;
  Buffer saliency;              /* where the picture moves, 32x18 cells (shaders/fov_saliency.comp), read on the host */
  bool fovActive = false, fovStoodDown = false;
  bool fovBridging = false;     /* (0.5.10) the foveated graph is being built: the holds run the uniform one meanwhile */
  long fovBridged = 0;          /* holds that ran the uniform graph while a foveated one was built */
  float fovShare = 1.0f;        /* the grid's pixels against the uniform pass's */
  fovea::Zone fovZone;
  uint32_t fovUniform[2] = {0, 0};
  long fovHistoryKept = 0, fovFresh = 0;   /* foveated holds that carried the history, and those that started it again */
  /* (0.4.1) faces: the boxes SpatialHub sees, followed, and where their tiles go in the field */
  fovea::FaceSteer faces;
  fovea::FaceLayout faceLayout;
  bool facesActive = false;
  long presents = 0;
  double presentsSince = 0.0, fps = 0.0;   /* the game's frames a second (present) */

  /* (0.5.0) THE NETWORK ON THE OTHER CARD (src/offload.h, src/remote.h, docs/DESIGN.md section 20) */
  int offloadMode = offload::kAuto;   /* `offload`: auto · game · roundtrip · second */
  std::string offloadCard;            /* `offload_card`: the other card's PCI address; empty, the first other NVIDIA card */
  int offloadLag = 2;                 /* `offload_lag`: an answer lands at most this many holds after its own */
  bool onRemote = false;              /* the network is on the other card now */
  std::string offloadNow = "game", offloadWhy;   /* what the status file says: where, and why there */
  bool hostMemory = false;            /* VK_EXT_external_memory_host is on in this device (the layer turns it on) */
  PFN_vkGetMemoryHostPointerPropertiesEXT hostPointerProps = nullptr;
  uint8_t uuid[16] = {};
  std::string pci;
  std::string displayPci;   /* SPATIALHUB_DISPLAY_PCI: the card the game's monitor hangs from, when SpatialHub's launcher says it */
  /* the other card, opened on a thread of its own (making a device takes a few hundred milliseconds) */
  std::unique_ptr<remote::Remote> remote;
  std::string remoteOff;              /* why there is none */
  std::thread opener;
  std::atomic<int> openState{0};      /* 0 not asked · 1 opening · 2 done (remote or remoteOff) */
  std::unique_ptr<remote::Remote> opened;
  std::string openedWhy;
  /* the game's card's network, out of use and waiting for the holds that used it to run before it goes */
  std::unique_ptr<nrnet::Network> netRetired;
  double retiredAt = 0.0;
  /* Automatic: time the network here, decide, try, keep (offload::decide) */
  enum { kMeasure = 0, kTrial = 1, kKeepGame = 2, kKeepRemote = 3 };
  int autoPhase = kMeasure;
  double phaseAt = 0.0, landedAt = 0.0;
  uint64_t autoKey = 0;
  double gameFps = 0.0, gameNetSum = 0.0;
  long gameNetN = 0;
  long phasePresents = 0;
  double otherNetMs = 0.0;            /* the network on the other card, last measured */
  offload::Decision decision;
  offload::Link homeLink, otherLink;
  bool linksRead = false;
  /* measured in the round trip, a second's means */
  double tripApplySum = 0.0, tripSendSum = 0.0, tripApplyMs = 0.0, tripSendMs = 0.0;
  long tripN = 0;
  remote::Numbers remoteNumbers;
  double landedShare = 0.0;           /* of the holds, the part an answer landed in (last second) */
  uint32_t lagShare[6] = {};          /* per mille, by age: none, 1..4 holds, older */
  long tripHolds = 0;
  uint32_t tripSize[2] = {0, 0};
  VkDescriptorSetLayout tripSetLayout = VK_NULL_HANDLE;
  VkPipelineLayout tripLayout = VK_NULL_HANDLE;
  VkPipeline choosePipeline = VK_NULL_HANDLE, fetchPipeline = VK_NULL_HANDLE, carryPipeline = VK_NULL_HANDLE, sendPipeline = VK_NULL_HANDLE;

  /* each hold's four timestamps (start, before the network, after it, end): when all are there, the card ran it */
  struct Slot {
    bool pending = false, network = false;
    uint32_t stage = 0;
    uint64_t hold = 0;
    bool cached = false;   /* (0.3.0) its first pass carried the edit; the network did not run */
    bool trip = false;     /* (0.5.0) a round-trip hold: start, before the landing, after the picture, after the send, end */
    Trip *tripOf = nullptr;
    double at = 0.0;       /* (0.5.4) when it was recorded: the watchdog's measure */
  } slots[kSlots];
  /* the first timestamp each slot had when it was last read: until the card runs the slot's next hold, the pool still holds
     that one's, available */
  uint64_t slotStamp[kSlots] = {};
  uint64_t holds = 0, frame = 0;
  long held[2] = {0, 0}, ran[2] = {0, 0}, lost = 0, refused = 0;
  double gpuSum[2] = {0, 0}, gpuMax[2] = {0, 0};
  long gpuN[2] = {0, 0};
  double gpuLast[2] = {0, 0};
  /* the network alone, of the holds that ran it */
  double netSum = 0, netMax = 0, netMin = 1e9, netLast = 0, netAllSum = 0;
  long netN = 0, netRan = 0, netAllN = 0;
  double statusWritten = 0.0, lastRanAt = 0.0;
  uint32_t lastStage = 0;   /* of the last hold the card ran: 0 before the upscaler · 1 after */
  bool toldUsage = false, toldFormat = false, toldQueue = false, toldShape = false, toldGuided = false;
  std::string lastRefusal;
  double lastRecordedAt = 0.0;
  bool wasHolding = false;
  /* (0.5.4) THE WATCHDOG (record(), stalled()): when the card has run none of the holds for a while, the plugin records no more
     and the frames go on untouched; it tries again later, each time waiting longer. Never a wait of its own: a hold never
     waits for anything, so this only keeps a card that is stuck for any reason from getting more of the plugin's work */
  bool asideStalled = false;
  double asideSince = 0.0, asideFor = 0.0, asideRetryAt = 0.0;
  long asideTimes = 0, asideHolds = 0;
  std::string asideWhy;

  /* a dump of one hold of each stage: SPATIALHUB_NEURAL_DUMP_AT=<hold>, or the file <state>/neural-dump */
  long dumpAt = -1;
  int dumpArmed[2] = {0, 0};   /* holds of each stage still to dump */
  Dump dumps[2 * kDumps];
  double dumpLooked = 0.0;
  int dumpsWritten = 0;

  void log(const char *fmt, ...) __attribute__((format(printf, 2, 3))) {
    char line[900];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (host.log) host.log(host.context, line);
  }
};

uint32_t memoryType(Plugin *p, uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < p->memory.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (p->memory.memoryTypes[i].propertyFlags & want) == want) return i;
  return UINT32_MAX;
}

bool makeImage(Plugin *p, Image *im, VkFormat format, VkExtent2D e, VkImageUsageFlags usage) {
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = format;
  ci.extent = {e.width, e.height, 1};
  ci.mipLevels = 1, ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = usage;
  ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (p->vk.CreateImage(p->dev, &ci, nullptr, &im->image) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{};
  p->vk.GetImageMemoryRequirements(p->dev, im->image, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = memoryType(p, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (ai.memoryTypeIndex == UINT32_MAX || p->vk.AllocateMemory(p->dev, &ai, nullptr, &im->memory) != VK_SUCCESS) return false;
  if (p->vk.BindImageMemory(p->dev, im->image, im->memory, 0) != VK_SUCCESS) return false;
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = im->image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = format;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  return p->vk.CreateImageView(p->dev, &vi, nullptr, &im->view) == VK_SUCCESS;
}
void freeImage(Plugin *p, Image *im) {
  if (im->view) p->vk.DestroyImageView(p->dev, im->view, nullptr);
  if (im->image) p->vk.DestroyImage(p->dev, im->image, nullptr);
  if (im->memory) p->vk.FreeMemory(p->dev, im->memory, nullptr);
  *im = Image{};
}
bool makeBuffer(Plugin *p, Buffer *b, VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.size = size;
  ci.usage = usage;
  ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (p->vk.CreateBuffer(p->dev, &ci, nullptr, &b->buffer) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{};
  p->vk.GetBufferMemoryRequirements(p->dev, b->buffer, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = memoryType(p, mr.memoryTypeBits,
                                  host ? (VkMemoryPropertyFlags)(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                       : (VkMemoryPropertyFlags)VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (ai.memoryTypeIndex == UINT32_MAX || p->vk.AllocateMemory(p->dev, &ai, nullptr, &b->memory) != VK_SUCCESS) return false;
  if (p->vk.BindBufferMemory(p->dev, b->buffer, b->memory, 0) != VK_SUCCESS) return false;
  if (host && p->vk.MapMemory(p->dev, b->memory, 0, VK_WHOLE_SIZE, 0, &b->mapped) != VK_SUCCESS) return false;
  b->size = size;
  return true;
}
void freeBuffer(Plugin *p, Buffer *b) {
  if (b->buffer) p->vk.DestroyBuffer(p->dev, b->buffer, nullptr);
  if (b->memory) p->vk.FreeMemory(p->dev, b->memory, nullptr);   /* unmaps it */
  *b = Buffer{};
}
/* (0.5.0) */
void freeTrip(Plugin *p, Trip *t) {
  for (int i = 0; i < 2; i++) freeImage(p, &t->history[i]), freeImage(p, &t->proxy[i]);
  freeBuffer(p, &t->proxies), freeBuffer(p, &t->state), freeBuffer(p, &t->sent);
  if (t->pool) p->vk.DestroyDescriptorPool(p->dev, t->pool, nullptr);
  /* this device's import goes before the pages can */
  if (t->ringBuffer) p->vk.DestroyBuffer(p->dev, t->ringBuffer, nullptr);
  if (t->ringMemory) p->vk.FreeMemory(p->dev, t->ringMemory, nullptr);
  t->ring.reset();
  t->pool = VK_NULL_HANDLE, t->ringBuffer = VK_NULL_HANDLE, t->ringMemory = VK_NULL_HANDLE;
}
void freeWork(Plugin *p, Work *w) {
  for (NetSets &n : w->netSets) {
    if (n.pool) p->vk.DestroyDescriptorPool(p->dev, n.pool, nullptr);
    freeImage(p, &n.history[0]), freeImage(p, &n.history[1]);
    freeImage(p, &n.proxy[0]), freeImage(p, &n.proxy[1]);
  }
  w->netSets.clear();
  for (auto &t : w->trips) freeTrip(p, t.get());
  w->trips.clear();
  if (w->pool) p->vk.DestroyDescriptorPool(p->dev, w->pool, nullptr);
  freeImage(p, &w->in), freeImage(p, &w->out), freeImage(p, &w->motion);
  freeBuffer(p, &w->depth), freeBuffer(p, &w->params);
}

Work *makeWork(Plugin *p, const Shape &s) {
  auto w = std::make_unique<Work>();
  w->shape = s;
  const VkExtent2D one{1, 1};
  const VkDeviceSize depthBytes = s.depthMode ? (VkDeviceSize)s.depthExtent.width * s.depthExtent.height * (s.depthMode == 3 ? 2 : 4) : 16;
  bool ok = makeImage(p, &w->in, VK_FORMAT_R16G16B16A16_SFLOAT, s.extent,
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) &&
            makeImage(p, &w->out, VK_FORMAT_R16G16B16A16_SFLOAT, s.extent,
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
            makeImage(p, &w->motion, VK_FORMAT_R16G16_SFLOAT, s.hasMotion ? s.extent : one,
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) &&
            makeBuffer(p, &w->depth, (depthBytes + 3) & ~(VkDeviceSize)3, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false) &&
            makeBuffer(p, &w->params, sizeof(Params), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
  if (ok) {
    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
                                          {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 1;
    pi.poolSizeCount = 4, pi.pPoolSizes = sizes;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ok = p->vk.CreateDescriptorPool(p->dev, &pi, nullptr, &w->pool) == VK_SUCCESS;
    ai.descriptorPool = w->pool;
    ai.descriptorSetCount = 1, ai.pSetLayouts = &p->setLayout;
    ok = ok && p->vk.AllocateDescriptorSets(p->dev, &ai, &w->set) == VK_SUCCESS;
  }
  if (!ok) {
    p->log("no memory for a %ux%u frame: it goes on untouched", s.extent.width, s.extent.height);
    freeWork(p, w.get());
    return nullptr;
  }
  /* written once: a set a recorded command buffer uses is never updated */
  const VkDescriptorImageInfo in{p->sampler, w->in.view, VK_IMAGE_LAYOUT_GENERAL}, out{VK_NULL_HANDLE, w->out.view, VK_IMAGE_LAYOUT_GENERAL},
      motion{p->sampler, w->motion.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo params{w->params.buffer, 0, VK_WHOLE_SIZE}, depth{w->depth.buffer, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet wr[5]{};
  for (int i = 0; i < 5; i++) wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr[i].dstSet = w->set, wr[i].dstBinding = (uint32_t)i, wr[i].descriptorCount = 1;
  wr[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[0].pImageInfo = &in;
  wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, wr[1].pImageInfo = &out;
  wr[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, wr[2].pBufferInfo = &params;
  wr[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[3].pBufferInfo = &depth;
  wr[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[4].pImageInfo = &motion;
  p->vk.UpdateDescriptorSets(p->dev, 5, wr, 0, nullptr);
  p->works.push_back(std::move(w));
  return p->works.back().get();
}

Work *workFor(Plugin *p, const Shape &s) {
  for (auto &w : p->works)
    if (w->shape.same(s)) return w.get();
  return makeWork(p, s);
}

bool formatHas(Plugin *p, VkFormat f, VkFormatFeatureFlags want) {
  if (!p->formatProps) return false;
  VkFormatProperties fp{};
  p->formatProps(p->pd, f, &fp);
  return (fp.optimalTilingFeatures & want) == want;
}

int depthModeOf(VkFormat f) {
  switch (f) {
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:   /* a typeless R32 the game reads as float */
      return 1;
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
      return 2;
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_R16_UNORM:
      return 3;
    default:
      return 0;
  }
}
bool isDepthFormat(VkFormat f) {
  return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_X8_D24_UNORM_PACK32 ||
         f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D16_UNORM_S8_UINT;
}

/* everything before `to` has happened, and `to` may read and write what it left */
void sync(Plugin *p, VkCommandBuffer cb, VkPipelineStageFlags from, VkAccessFlags fromAccess, VkPipelineStageFlags to, VkAccessFlags toAccess) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = fromAccess, mb.dstAccessMask = toAccess;
  p->vk.CmdPipelineBarrier(cb, from, to, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
/* one of ours, whatever it held: it is written whole right after */
void fresh(Plugin *p, VkCommandBuffer cb, VkImage img) {
  VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  ib.srcAccessMask = 0, ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  ib.image = img;
  ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  p->vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                           nullptr, 1, &ib);
}
/* between two images of the same size: a copy when the formats allow it bit for bit, else a blit that converts */
void transfer(Plugin *p, VkCommandBuffer cb, VkImage from, VkImageLayout fromLayout, VkFormat fromFormat, VkImage to, VkImageLayout toLayout, VkFormat toFormat,
              VkExtent2D fromExtent, VkExtent2D toExtent) {
  if (fromFormat == toFormat && fromExtent.width == toExtent.width && fromExtent.height == toExtent.height) {
    VkImageCopy r{};
    r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.extent = {fromExtent.width, fromExtent.height, 1};
    p->vk.CmdCopyImage(cb, from, fromLayout, to, toLayout, 1, &r);
    return;
  }
  VkImageBlit r{};
  r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  r.srcOffsets[1] = {(int32_t)fromExtent.width, (int32_t)fromExtent.height, 1};
  r.dstOffsets[1] = {(int32_t)toExtent.width, (int32_t)toExtent.height, 1};
  p->vk.CmdBlitImage(cb, from, fromLayout, to, toLayout, 1, &r, VK_FILTER_NEAREST);
}
VkImageLayout layoutOf(const ShnImage &im) { return im.layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : im.layout; }

/* what the network's passes use with one of its sizes: the two history images and the sets, made once and never written
   again. The features and the answer are that size's buffers */
NetSets *netSetsFor(Plugin *p, Work *w, const nrnet::Entry *e, int pass, bool cache) {
  for (NetSets &n : w->netSets)
    if (n.serial == e->serial && n.pass == pass && n.cache == cache) return &n;
  NetSets n;
  n.serial = e->serial, n.pass = pass, n.cache = cache;
  const VkExtent2D size{e->width, e->height};
  const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5 * 6},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3 * 6},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 6},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * 6}};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = 6, pi.poolSizeCount = 4, pi.pPoolSizes = sizes;
  const VkDescriptorSetLayout layouts[6] = {p->setLayout, p->setLayout, p->setLayout, p->setLayout, p->setLayout, p->setLayout};
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorSetCount = 6, ai.pSetLayouts = layouts;
  bool ok = makeImage(p, &n.history[0], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage) && makeImage(p, &n.history[1], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage) &&
            (!cache || (makeImage(p, &n.proxy[0], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage) &&
                        makeImage(p, &n.proxy[1], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage) && p->counters.buffer)) &&
            p->vk.CreateDescriptorPool(p->dev, &pi, nullptr, &n.pool) == VK_SUCCESS;
  ai.descriptorPool = n.pool;
  ok = ok && p->vk.AllocateDescriptorSets(p->dev, &ai, &n.sets[0][0]) == VK_SUCCESS;
  if (!ok) {
    if (n.pool) p->vk.DestroyDescriptorPool(p->dev, n.pool, nullptr);
    freeImage(p, &n.history[0]), freeImage(p, &n.history[1]);
    freeImage(p, &n.proxy[0]), freeImage(p, &n.proxy[1]);
    return nullptr;
  }
  const VkDescriptorImageInfo in{p->sampler, w->in.view, VK_IMAGE_LAYOUT_GENERAL}, out{VK_NULL_HANDLE, w->out.view, VK_IMAGE_LAYOUT_GENERAL},
      motion{p->sampler, w->motion.view, VK_IMAGE_LAYOUT_GENERAL}, inLinear{p->linearSampler, w->in.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo params{w->params.buffer, 0, VK_WHOLE_SIZE}, depth{w->depth.buffer, 0, VK_WHOLE_SIZE},
      features{e->features, 0, VK_WHOLE_SIZE}, answer{e->head, 0, VK_WHOLE_SIZE};
  for (int turn = 0; turn < 2; turn++) {
    /* before the network and in the blend, the history read is the previous frame's and the blend writes the other;
       back to the picture, what is read is what the blend has just written */
    const VkDescriptorImageInfo read{p->linearSampler, n.history[turn].view, VK_IMAGE_LAYOUT_GENERAL},
        written{p->linearSampler, n.history[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL}, write{VK_NULL_HANDLE, n.history[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL},
        other{VK_NULL_HANDLE, n.history[turn].view, VK_IMAGE_LAYOUT_GENERAL};
    for (int k = 0; k < 3; k++) {
      VkWriteDescriptorSet wr[9]{};
      for (int i = 0; i < 9; i++)
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr[i].dstSet = n.sets[turn][k], wr[i].dstBinding = (uint32_t)i, wr[i].descriptorCount = 1;
      wr[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[0].pImageInfo = &in;
      wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, wr[1].pImageInfo = &out;
      wr[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, wr[2].pBufferInfo = &params;
      wr[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[3].pBufferInfo = &depth;
      wr[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[4].pImageInfo = &motion;
      wr[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[5].pBufferInfo = k == 0 ? &features : &answer;
      wr[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[6].pImageInfo = &inLinear;
      wr[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[7].pImageInfo = k == 2 ? &written : &read;
      wr[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, wr[8].pImageInfo = k == 2 ? &other : &write;
      p->vk.UpdateDescriptorSets(p->dev, 9, wr, 0, nullptr);
      /* (0.4.0) the foveation's motion cells */
      const VkDescriptorBufferInfo cells{p->saliency.buffer, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet ws{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      ws.dstSet = n.sets[turn][k], ws.dstBinding = 13, ws.descriptorCount = 1, ws.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ws.pBufferInfo = &cells;
      p->vk.UpdateDescriptorSets(p->dev, 1, &ws, 0, nullptr);
    }
    if (cache) {
      /* the blend's set (the cache pass uses it too): the proxy the last answer stood on, the one this answer stands on, the counters */
      const VkDescriptorImageInfo proxyRead{p->linearSampler, n.proxy[turn].view, VK_IMAGE_LAYOUT_GENERAL},
          proxyWrite{VK_NULL_HANDLE, n.proxy[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL};
      const VkDescriptorBufferInfo counted{p->counters.buffer, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet wr[3]{};
      for (int i = 0; i < 3; i++)
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr[i].dstSet = n.sets[turn][1], wr[i].dstBinding = (uint32_t)(10 + i), wr[i].descriptorCount = 1;
      wr[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[0].pImageInfo = &proxyRead;
      wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, wr[1].pImageInfo = &proxyWrite;
      wr[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[2].pBufferInfo = &counted;
      p->vk.UpdateDescriptorSets(p->dev, 3, wr, 0, nullptr);
    }
  }
  w->netSets.push_back(n);
  return &w->netSets.back();
}

/* (0.5.0) the round trip's side for a field of this size: made at the first hold of that size, kept with its Work */
Trip *tripFor(Plugin *p, Work *w, uint32_t width, uint32_t height) {
  for (auto &t : w->trips)
    if (t->width == width && t->height == height) return t.get();
  auto t = std::make_unique<Trip>();
  t->width = width, t->height = height;
  const VkExtent2D size{width, height};
  const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  const uint64_t pixels = (uint64_t)width * height;
  bool ok = true;
  for (int i = 0; i < 2 && ok; i++)
    ok = makeImage(p, &t->history[i], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage) && makeImage(p, &t->proxy[i], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage);
  ok = ok && makeBuffer(p, &t->proxies, pixels * remote::kProxyWords * 4 * remote::kRing, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false) &&
       makeBuffer(p, &t->state, sizeof(remote::State), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
       makeBuffer(p, &t->sent, pixels * remote::kSentWords * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
  if (ok) std::memset(t->state.mapped, 0, sizeof(remote::State));
  if (ok && !p->counters.buffer)
    ok = makeBuffer(p, &p->counters, kSlots * 2 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false) &&
         makeBuffer(p, &p->countersHost, kSlots * 2 * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
  /* the ring: pages of the computer's memory, imported here and on the other card */
  if (ok) t->ring = remote::makeRing(width, height, std::max<uint64_t>(p->remote ? p->remote->hostAlign() : 4096, 65536));
  ok = ok && t->ring;
  if (ok) {
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.pNext = &ext, ci.size = t->ring->layout.size;
    ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    ok = p->vk.CreateBuffer(p->dev, &ci, nullptr, &t->ringBuffer) == VK_SUCCESS;
    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VkMemoryRequirements mr{};
    if (ok) p->vk.GetBufferMemoryRequirements(p->dev, t->ringBuffer, &mr);
    ok = ok && p->hostPointerProps(p->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, t->ring->pages, &hp) == VK_SUCCESS;
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, imp.pHostPointer = t->ring->pages;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &imp, ai.allocationSize = t->ring->layout.size;
    ai.memoryTypeIndex = ok ? memoryType(p, mr.memoryTypeBits & hp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) : UINT32_MAX;
    ok = ok && ai.memoryTypeIndex != UINT32_MAX && p->vk.AllocateMemory(p->dev, &ai, nullptr, &t->ringMemory) == VK_SUCCESS &&
         p->vk.BindBufferMemory(p->dev, t->ringBuffer, t->ringMemory, 0) == VK_SUCCESS;
  }
  if (ok) {
    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6 * 6},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 6 * 6},
                                          {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 6},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 * 6}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 6, pi.poolSizeCount = 4, pi.pPoolSizes = sizes;
    ok = p->vk.CreateDescriptorPool(p->dev, &pi, nullptr, &t->pool) == VK_SUCCESS;
    const VkDescriptorSetLayout layouts[6] = {p->tripSetLayout, p->tripSetLayout, p->tripSetLayout, p->tripSetLayout, p->setLayout, p->setLayout};
    VkDescriptorSet sets[6] = {};
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = t->pool, ai.descriptorSetCount = 6, ai.pSetLayouts = layouts;
    ok = ok && p->vk.AllocateDescriptorSets(p->dev, &ai, sets) == VK_SUCCESS;
    if (ok) t->carry[0] = sets[0], t->carry[1] = sets[1], t->send[0] = sets[2], t->send[1] = sets[3], t->post[0] = sets[4], t->post[1] = sets[5];
  }
  if (!ok) {
    p->log("the round trip could not be made ready for a %ux%u field (memory, or the computer's memory could not be imported)", width, height);
    freeTrip(p, t.get());
    return nullptr;
  }
  const VkDescriptorImageInfo in{p->sampler, w->in.view, VK_IMAGE_LAYOUT_GENERAL}, inLinear{p->linearSampler, w->in.view, VK_IMAGE_LAYOUT_GENERAL},
      motion{p->sampler, w->motion.view, VK_IMAGE_LAYOUT_GENERAL}, out{VK_NULL_HANDLE, w->out.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo params{w->params.buffer, 0, VK_WHOLE_SIZE}, counters{p->counters.buffer, 0, VK_WHOLE_SIZE},
      ring{t->ringBuffer, 0, VK_WHOLE_SIZE}, state{t->state.buffer, 0, VK_WHOLE_SIZE}, proxies{t->proxies.buffer, 0, VK_WHOLE_SIZE},
      sent{t->sent.buffer, 0, VK_WHOLE_SIZE};
  for (int turn = 0; turn < 2; turn++) {
    const VkDescriptorImageInfo histRead{p->linearSampler, t->history[turn].view, VK_IMAGE_LAYOUT_GENERAL},
        histWrite{VK_NULL_HANDLE, t->history[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL},
        histLanded{VK_NULL_HANDLE, t->history[turn].view, VK_IMAGE_LAYOUT_GENERAL},
        proxyRead{p->linearSampler, t->proxy[turn].view, VK_IMAGE_LAYOUT_GENERAL},
        proxyWrite{VK_NULL_HANDLE, t->proxy[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL},
        proxyLanded{VK_NULL_HANDLE, t->proxy[turn].view, VK_IMAGE_LAYOUT_GENERAL},
        histNow{p->linearSampler, t->history[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL},
        proxyNow{p->linearSampler, t->proxy[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL};
    struct W {
      uint32_t binding;
      VkDescriptorType type;
      const VkDescriptorImageInfo *image;
      const VkDescriptorBufferInfo *buffer;
    };
    const auto write = [&](VkDescriptorSet set, std::initializer_list<W> list) {
      std::vector<VkWriteDescriptorSet> wr;
      for (const W &x : list) {
        VkWriteDescriptorSet d{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        d.dstSet = set, d.dstBinding = x.binding, d.descriptorCount = 1, d.descriptorType = x.type, d.pImageInfo = x.image, d.pBufferInfo = x.buffer;
        wr.push_back(d);
      }
      p->vk.UpdateDescriptorSets(p->dev, (uint32_t)wr.size(), wr.data(), 0, nullptr);
    };
    const VkDescriptorType cis = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, si = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, ub = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                           sb = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    /* choose, fetch and the carry */
    write(t->carry[turn], {{0, cis, &in, nullptr}, {2, ub, nullptr, &params}, {4, cis, &motion, nullptr}, {6, cis, &inLinear, nullptr},
                           {7, cis, &histRead, nullptr}, {8, si, &histWrite, nullptr}, {10, cis, &proxyRead, nullptr}, {11, si, &proxyWrite, nullptr},
                           {12, sb, nullptr, &counters}, {15, sb, nullptr, &ring}, {16, sb, nullptr, &state}, {17, sb, nullptr, &proxies},
                           {18, si, &histLanded, nullptr}, {19, si, &proxyLanded, nullptr}});
    /* the send: what the carry has just written */
    write(t->send[turn], {{2, ub, nullptr, &params}, {7, cis, &histNow, nullptr}, {10, cis, &proxyNow, nullptr}, {15, sb, nullptr, &sent},
                          {16, sb, nullptr, &state}, {17, sb, nullptr, &proxies}});
    /* back to the picture, as nr_post.comp always does */
    write(t->post[turn], {{0, cis, &in, nullptr}, {1, si, &out, nullptr}, {2, ub, nullptr, &params}, {6, cis, &inLinear, nullptr}, {7, cis, &histNow, nullptr}});
  }
  p->log("the round trip made ready for a %ux%u field: %.1f MB out and %.1f MB back a hold, a ring of %llu MB in the computer's memory", width, height,
         (double)pixels * offload::kBytesOut / 1e6, (double)pixels * offload::kBytesBack / 1e6, (unsigned long long)(t->ring->layout.size >> 20));
  w->trips.push_back(std::move(t));
  return w->trips.back().get();
}

/* ---------- the interface ---------- */
void destroyPlugin(void *self);

/* before the game's device is made: what the network needs turned on in it. The layer adds the extensions the card has
   and the chain below, unless the game passes one of these structs itself. Only what no game turns on by itself is asked
   for; the core features the kernels use (buffer addresses, 8 and 16 bit storage, half floats) are what DXVK and
   vkd3d-proton already turn on, and NVIDIA's driver does not refuse a shader over them. The layer links the game's own
   chain behind this one, so it is made again at every call */
VkPhysicalDeviceCudaKernelLaunchFeaturesNV g_wantCuda;
VkPhysicalDeviceCooperativeMatrixFeaturesKHR g_wantMatrix;
VkPhysicalDeviceCooperativeMatrix2FeaturesNV g_wantMatrix2;
VkPhysicalDeviceShaderFloat8FeaturesEXT g_wantFloat8;
const char *const kWantExtensions[] = {VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
                                       VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME};
void queryDevice(const ShnHost *host, VkPhysicalDevice pd, ShnDeviceRequest *request) {
  if (!host || !request || request->struct_size < sizeof(ShnDeviceRequest)) return;
  auto props = (PFN_vkGetPhysicalDeviceProperties)host->instance_proc(host->context, "vkGetPhysicalDeviceProperties");
  auto extensions = (PFN_vkEnumerateDeviceExtensionProperties)host->instance_proc(host->context, "vkEnumerateDeviceExtensionProperties");
  if (!props || !extensions) return;
  VkPhysicalDeviceProperties pp{};
  props(pd, &pp);
  if (pp.vendorID != 0x10DE) return;
  /* all four or nothing: a card without the kernel launches (before the RTX 40) gets no request at all */
  uint32_t n = 0;
  extensions(pd, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> has(n);
  extensions(pd, nullptr, &n, has.data());
  for (const char *want : kWantExtensions) {
    bool there = false;
    for (uint32_t i = 0; i < n; i++) there = there || !std::strcmp(has[i].extensionName, want);
    if (!there) {
      char line[400];
      std::snprintf(line, sizeof line, "%s has no %s: no network on it (the test pass still works there)", pp.deviceName, want);
      if (host->log) host->log(host->context, line);
      return;
    }
  }
  g_wantCuda = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
  g_wantCuda.cudaKernelLaunchFeatures = VK_TRUE;
  g_wantMatrix = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  g_wantMatrix.cooperativeMatrix = VK_TRUE;
  g_wantMatrix2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
  g_wantMatrix2.cooperativeMatrixWorkgroupScope = g_wantMatrix2.cooperativeMatrixFlexibleDimensions = g_wantMatrix2.cooperativeMatrixReductions = VK_TRUE;
  g_wantMatrix2.cooperativeMatrixConversions = g_wantMatrix2.cooperativeMatrixPerElementOperations = g_wantMatrix2.cooperativeMatrixTensorAddressing = VK_TRUE;
  g_wantMatrix2.cooperativeMatrixBlockLoads = VK_TRUE;
  g_wantFloat8 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
  g_wantFloat8.shaderFloat8 = g_wantFloat8.shaderFloat8CooperativeMatrix = VK_TRUE;
  g_wantCuda.pNext = &g_wantMatrix, g_wantMatrix.pNext = &g_wantMatrix2, g_wantMatrix2.pNext = &g_wantFloat8, g_wantFloat8.pNext = nullptr;
  request->extension_count = 4, request->extensions = kWantExtensions;
  request->features = &g_wantCuda;
}

VkPipeline makePipeline(Plugin *p, const uint32_t *code, size_t bytes) {
  VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  mi.codeSize = bytes, mi.pCode = code;
  VkShaderModule module = VK_NULL_HANDLE;
  if (p->vk.CreateShaderModule(p->dev, &mi, nullptr, &module) != VK_SUCCESS) return VK_NULL_HANDLE;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, ci.stage.module = module, ci.stage.pName = "main";
  ci.layout = p->layout;
  VkPipeline pipeline = VK_NULL_HANDLE;
  if (p->vk.CreateComputePipelines(p->dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline) != VK_SUCCESS) pipeline = VK_NULL_HANDLE;
  p->vk.DestroyShaderModule(p->dev, module, nullptr);
  return pipeline;
}

void *create(const ShnHost *host, const ShnDeviceInfo *info) {
  if (!host || !info || info->struct_size < sizeof(ShnDeviceInfo) || host->abi_version != SHN_ABI_VERSION) return nullptr;
  if (info->vendor_id != 0x10DE) return nullptr;   /* the network's kernels are NVIDIA's CUDA; and the hold leans on its driver */
  auto p = std::make_unique<Plugin>();
  p->host = *host;
  p->dev = info->device, p->pd = info->physical_device, p->instance = info->instance;
  p->stateDir = info->state_dir ? info->state_dir : "/tmp";
  p->deviceName = info->device_name ? info->device_name : "?";
  p->appId = info->app_id ? info->app_id : "";
  /* the kernel launches are on in this device if their function is there: the layer added the extension, or the game asked
     for it, or a layer below did (Neural Forge's, where both are in the game) */
  p->hasCuda = host->device_proc(host->context, "vkCmdCudaLaunchKernelNV") != nullptr && host->device_proc(host->context, "vkCreateCudaModuleNV") != nullptr;
#define F(name) p->vk.name = (PFN_vk##name)host->device_proc(host->context, "vk" #name);
  SHN_FUNCTIONS(F)
#undef F
#define F(name) \
  if (!p->vk.name) { \
    p->log("the device lacks vk" #name ": staying out"); \
    return nullptr; \
  }
  SHN_FUNCTIONS(F)
#undef F
  auto memProps = (PFN_vkGetPhysicalDeviceMemoryProperties)host->instance_proc(host->context, "vkGetPhysicalDeviceMemoryProperties");
  auto props = (PFN_vkGetPhysicalDeviceProperties)host->instance_proc(host->context, "vkGetPhysicalDeviceProperties");
  p->formatProps = (PFN_vkGetPhysicalDeviceFormatProperties)host->instance_proc(host->context, "vkGetPhysicalDeviceFormatProperties");
  if (!memProps || !props || !p->formatProps) return nullptr;
  memProps(p->pd, &p->memory);
  VkPhysicalDeviceProperties pp{};
  props(p->pd, &pp);
  p->nsPerTick = pp.limits.timestampPeriod;

  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = si.minFilter = VK_FILTER_NEAREST;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  VkSamplerCreateInfo sl = si;
  sl.magFilter = sl.minFilter = VK_FILTER_LINEAR;
  /* one layout for every pass: 0 the held colour, 1 what the pass writes, 2 the parameters, 3 the depth, 4 the motion
     vectors, 5 the network's features (before it) or its answer (after it), 6 the colour through a linear sampler, 7 the
     history read, 8 the history written */
  const VkDescriptorSetLayoutBinding b[] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            /* (0.3.0) the edit cache's: written only in the sets made for it, used only by its passes */
                                            {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {11, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            /* (0.4.0) where the picture moves, for the foveation (shaders/fov_saliency.comp) */
                                            {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 13, li.pBindings = b;
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP, qi.queryCount = kSlots * kStamps;
  bool ok = p->vk.CreateSampler(p->dev, &si, nullptr, &p->sampler) == VK_SUCCESS && p->vk.CreateSampler(p->dev, &sl, nullptr, &p->linearSampler) == VK_SUCCESS &&
            p->vk.CreateDescriptorSetLayout(p->dev, &li, nullptr, &p->setLayout) == VK_SUCCESS;
  pl.setLayoutCount = 1, pl.pSetLayouts = &p->setLayout;
  ok = ok && p->vk.CreatePipelineLayout(p->dev, &pl, nullptr, &p->layout) == VK_SUCCESS && p->vk.CreateQueryPool(p->dev, &qi, nullptr, &p->queries) == VK_SUCCESS;
  if (ok) {
    p->pipeline = makePipeline(p.get(), kTestPassSpv, sizeof kTestPassSpv);
    p->prePipeline = makePipeline(p.get(), kNrPreSpv, sizeof kNrPreSpv);
    p->blendPipeline = makePipeline(p.get(), kNrBlendSpv, sizeof kNrBlendSpv);
    p->postPipeline = makePipeline(p.get(), kNrPostSpv, sizeof kNrPostSpv);
    p->saliencyPipeline = makePipeline(p.get(), kFovSaliencySpv, sizeof kFovSaliencySpv);
    ok = p->pipeline && p->prePipeline && p->blendPipeline && p->postPipeline && p->saliencyPipeline &&
         makeBuffer(p.get(), &p->saliency, fovea::kCellsX * fovea::kCellsY * sizeof(fovea::Cell), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    if (ok) std::memset(p->saliency.mapped, 0, (size_t)p->saliency.size);
  }
  /* (0.5.0) the round trip's passes on this card, with a layout of their own (src/remote.h): the colour, the parameters,
     the motion, the carried answer and its proxy read and written, the counters, the ring, the offload's state, the proxies
     kept per slot, and where an answer lands */
  if (ok) {
    const VkDescriptorType cis = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, si = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, sb = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const VkDescriptorSetLayoutBinding tb[] = {{0, cis, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                               {4, cis, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  {6, cis, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                               {7, cis, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  {8, si, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                               {10, cis, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}, {11, si, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                               {12, sb, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  {15, sb, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                               {16, sb, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  {17, sb, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                               {18, si, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  {19, si, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo tl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    tl.bindingCount = (uint32_t)(sizeof tb / sizeof tb[0]), tl.pBindings = tb;
    VkPipelineLayoutCreateInfo tp{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    if (p->vk.CreateDescriptorSetLayout(p->dev, &tl, nullptr, &p->tripSetLayout) == VK_SUCCESS) {
      tp.setLayoutCount = 1, tp.pSetLayouts = &p->tripSetLayout;
      if (p->vk.CreatePipelineLayout(p->dev, &tp, nullptr, &p->tripLayout) != VK_SUCCESS) p->tripLayout = VK_NULL_HANDLE;
    }
    if (p->tripLayout) {
      const VkPipelineLayout mainLayout = p->layout;
      p->layout = p->tripLayout;   /* makePipeline takes the module's layout */
      p->choosePipeline = makePipeline(p.get(), kNrChooseSpv, sizeof kNrChooseSpv);
      p->fetchPipeline = makePipeline(p.get(), kNrFetchSpv, sizeof kNrFetchSpv);
      p->carryPipeline = makePipeline(p.get(), kNrCacheOffloadSpv, sizeof kNrCacheOffloadSpv);
      p->sendPipeline = makePipeline(p.get(), kNrSendSpv, sizeof kNrSendSpv);
      p->layout = mainLayout;
    }
    for (uint32_t i = 0; i < info->extension_count; i++)
      p->hostMemory = p->hostMemory || !std::strcmp(info->extensions[i], VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    p->hostPointerProps = (PFN_vkGetMemoryHostPointerPropertiesEXT)host->device_proc(host->context, "vkGetMemoryHostPointerPropertiesEXT");
    if (!p->hostPointerProps) p->hostMemory = false;
    /* this card, as the other one is told apart from it: its UUID and its PCI address */
    if (auto props2 = (PFN_vkGetPhysicalDeviceProperties2)host->instance_proc(host->context, "vkGetPhysicalDeviceProperties2")) {
      VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
      VkPhysicalDevicePCIBusInfoPropertiesEXT bus{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
      VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      p2.pNext = &id, id.pNext = &bus;
      props2(p->pd, &p2);
      std::memcpy(p->uuid, id.deviceUUID, 16);
      char t[32];
      std::snprintf(t, sizeof t, "%04x:%02x:%02x.%x", bus.pciDomain, bus.pciBus, bus.pciDevice, bus.pciFunction);
      p->pci = t;
    }
  }
  if (const char *e = std::getenv("SPATIALHUB_DISPLAY_PCI")) p->displayPci = e;
  if (const char *e = std::getenv("SPATIALHUB_NEURAL_DUMP_AT")) p->dumpAt = std::atol(e);
  if (const char *e = std::getenv("SPATIALHUB_NEURAL_DUMP_DIR"); e && e[0]) p->dumpDir = e;
  else p->dumpDir = p->stateDir;
  if (!ok) {
    p->log("could not make the passes on %s: staying out", p->deviceName.c_str());
    destroyPlugin(p.release());
    return nullptr;
  }
  if (!p->hasCuda)
    p->netOff = info->features_added ? "VK_NV_cuda_kernel_launch is not on in the game's device (the card has none: an RTX 40 or newer is needed)"
                                     : "VK_NV_cuda_kernel_launch is not on in the game's device (the layer could not add what the plugin asked for)";
  p->log("SpatialHub Neural " SHN_VERSION_TEXT " on %s · the network's kernel launches are %s in this device · dumps go to %s", p->deviceName.c_str(),
         p->hasCuda ? "on" : "NOT on", p->dumpDir.c_str());
  return p.release();
}

void destroyPlugin(void *self) {
  Plugin *p = (Plugin *)self;
  if (!p) return;
  p->net.reset();   /* joins its thread; the device is idle */
  p->netRetired.reset();
  /* (0.5.0) the other card: its network, its thread and its device */
  if (p->opener.joinable()) p->opener.join();
  p->opened.reset();
  p->remote.reset();
  for (auto &w : p->works) freeWork(p, w.get());
  for (Dump &d : p->dumps) freeBuffer(p, &d.in), freeBuffer(p, &d.out), freeBuffer(p, &d.motion);
  freeBuffer(p, &p->counters), freeBuffer(p, &p->countersHost), freeBuffer(p, &p->saliency);
  if (p->queries) p->vk.DestroyQueryPool(p->dev, p->queries, nullptr);
  for (VkPipeline pipeline : {p->pipeline, p->prePipeline, p->blendPipeline, p->postPipeline, p->cachePipeline, p->blendCachePipeline, p->saliencyPipeline,
                              p->choosePipeline, p->fetchPipeline, p->carryPipeline, p->sendPipeline})
    if (pipeline) p->vk.DestroyPipeline(p->dev, pipeline, nullptr);
  if (p->tripLayout) p->vk.DestroyPipelineLayout(p->dev, p->tripLayout, nullptr);
  if (p->tripSetLayout) p->vk.DestroyDescriptorSetLayout(p->dev, p->tripSetLayout, nullptr);
  if (p->layout) p->vk.DestroyPipelineLayout(p->dev, p->layout, nullptr);
  if (p->setLayout) p->vk.DestroyDescriptorSetLayout(p->dev, p->setLayout, nullptr);
  if (p->sampler) p->vk.DestroySampler(p->dev, p->sampler, nullptr);
  if (p->linearSampler) p->vk.DestroySampler(p->dev, p->linearSampler, nullptr);
  delete p;
}

void writeStatus(Plugin *p, bool closing);

void destroy(void *self) {
  Plugin *p = (Plugin *)self;
  p->log("closing: held before the upscaler %ld (the card ran %ld), after %ld (ran %ld) · the network ran in %ld holds, mean %.2f ms on the card", p->held[0],
         p->ran[0], p->held[1], p->ran[1], p->netRan, p->netAllN ? p->netAllSum / (double)p->netAllN : 0.0);
  writeStatus(p, true);
  destroyPlugin(self);
}

std::string trim(const std::string &s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) a++;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) b--;
  return s.substr(a, b - a);
}
void configure(void *self, const char *text) {
  Plugin *p = (Plugin *)self;
  p->enabled = true, p->debug = 1, p->split = 0.5f, p->compare = false, p->editRight = false;
  p->network = true, p->chain = false, p->autoMask = true, p->movingNoise = false, p->modelResolution = 1.0f, p->exposure = 1.0f, p->colorStrength = 1.0f;
  p->history = true, p->motionUnits = 0, p->motionSign = 1.0f;
  p->fov = fovea::Options{};
  p->later = passes::Options{};
  const std::string modelBefore = p->model, compareBefore = p->compareModel;
  p->model = "official", p->compareModel.clear();
  bool modelGiven = false;   /* (0.5.11) a `model` line, even `official`, is the user's choice */
  p->compareSwap = false, p->compareCrop = true;
  p->modelInterval = 1, p->cacheLow = 0.03f, p->cacheHigh = 0.10f, p->cacheDropLimit = 0.20f;
  p->forceRun = true;   /* whatever changed, the next frame is the network's own */
  p->passes = 1;
  for (int k = 0; k < kPasses; k++) {
    p->passScale[k] = 0.0f, p->passIntensity[k] = 1.0f, p->passStyle[k] = -1;
    p->passBase[k] = p->passTone[k] = p->passStructure[k] = p->passSkin[k] = Plugin::kAsFirst;
  }
  const int offloadBefore = p->offloadMode;
  const std::string offloadCardBefore = p->offloadCard;
  p->offloadMode = offload::kAuto, p->offloadCard.clear(), p->offloadLag = 2;
  const bool wasAuto = p->autoPlacement;
  p->autoPlacement = false;
  const auto preset = [&](int i) {
    const presets::Strength &k = presets::kStrengths[i];
    p->strengthPreset = i, p->intensity = k.intensity, p->localTone = k.localTone, p->localStructure = k.localStructure, p->skinStructure = k.skinStructure;
  };
  /* (0.5.11) the factory look: what a key the settings do not say keeps (a `preset` line sets the four values, and
     `intensity` after it is the factory's own 2 only where the file says nothing) */
  preset(presets::kRemix);
  p->intensity = 2.0f;
  p->style = presets::kNatural;
  p->gradeShadows = p->gradeContrast = p->gradeSaturation = p->gradeWarmth = 0.0f;
  const std::string all = text ? text : "";
  const auto number = [](const std::string &v, float lo, float hi) { return std::min(hi, std::max(lo, (float)std::atof(v.c_str()))); };
  const auto yes = [](const std::string &v) { return !(v == "0" || v == "no" || v == "off" || v.empty()); };
  size_t at = 0;
  while (at < all.size()) {
    size_t end = all.find('\n', at);
    if (end == std::string::npos) end = all.size();
    const std::string line = all.substr(at, end - at);
    at = end + 1;
    const size_t eq = line.find('=');
    if (eq == std::string::npos || trim(line)[0] == '#') continue;
    /* (0.5.0) a comment after the value, as 0.2.0's README wrote them («placement = both   # before | after | both») */
    std::string value = line.substr(eq + 1);
    for (size_t h = value.find('#'); h != std::string::npos; h = value.find('#', h + 1))
      if (h == 0 || value[h - 1] == ' ' || value[h - 1] == '\t') {
        value.erase(h);
        break;
      }
    const std::string k = trim(line.substr(0, eq)), v = trim(value);
    if (k == "enabled") p->enabled = yes(v);
    /* a preset sets the four values and the intensity; a line after it changes one of them */
    else if (k == "preset" && presets::strengthNamed(v) >= 0) preset(presets::strengthNamed(v));
    else if (k == "intensity") p->intensity = number(v, 0.0f, 4.0f);
    else if (k == "local_tone") p->localTone = number(v, 0.0f, 4.0f);
    else if (k == "local_structure") p->localStructure = number(v, 0.0f, 4.0f);
    else if (k == "skin_structure") p->skinStructure = number(v, -1.0f, 4.0f);
    else if (k == "style" && presets::styleNamed(v) >= 0) p->style = presets::styleNamed(v);
    else if (k == "grade_shadows") p->gradeShadows = number(v, -1.0f, 1.0f);
    else if (k == "grade_contrast") p->gradeContrast = number(v, -1.0f, 1.0f);
    else if (k == "grade_saturation") p->gradeSaturation = number(v, -1.0f, 1.0f);
    else if (k == "grade_warmth") p->gradeWarmth = number(v, -1.0f, 1.0f);
    else if (k == "compare") p->compare = v == "split";
    else if (k == "compare_split") p->split = number(v, 0.0f, 1.0f);
    else if (k == "compare_side") p->editRight = v == "right";
    else if (k == "debug") p->debug = v == "identity" || v == "off" ? 0 : v == "insets" ? 2 : 1;
    /* the network: `off` puts the test pass in its place. `full` is the only network there is (the small one has no
       open implementation) */
    else if (k == "network") p->network = !(v == "off" || v == "0" || v == "none" || v == "test");
    else if (k == "model_resolution") p->modelResolution = number(v, 0.25f, 1.0f);
    else if (fovea::parse(k, v, p->fov)) {}
    else if (passes::parse(k, v, p->later)) {}
    else if (k == "chain") p->chain = yes(v);
    else if (k == "auto_mask") p->autoMask = yes(v);
    else if (k == "noise") p->movingNoise = v == "moving";
    else if (k == "exposure") p->exposure = number(v, 0.05f, 20.0f);
    else if (k == "color_strength") p->colorStrength = number(v, 0.0f, 1.0f);
    else if (k == "history") p->history = yes(v);
    else if (k == "model" && !v.empty()) p->model = v, modelGiven = true;
    else if (k == "compare_model") p->compareModel = v == "none" || v == "off" ? std::string() : v;
    else if (k == "compare_swap") p->compareSwap = yes(v);
    else if (k == "compare_crop") p->compareCrop = yes(v);
    else if (cmp::oldLookKey(k)) {}   /* (0.5.9) 0.4.2's look on the other side: both sides wear the page's now (compare.h) */
    else if (k == "model_interval") p->modelInterval = std::max(1, std::min(4, std::atoi(v.c_str())));
    else if (k == "edit_cache") p->modelInterval = yes(v) ? std::max(2, p->modelInterval) : 1;
    else if (k == "cache_low") p->cacheLow = number(v, 0.0f, 0.5f);
    else if (k == "cache_high") p->cacheHigh = number(v, 0.001f, 1.0f);
    else if (k == "cache_drop_limit") p->cacheDropLimit = number(v, 0.0f, 1.0f);
    else if (k == "motion_units") p->motionUnits = v == "render" ? 1 : v == "uv" ? 2 : v == "clip" ? 3 : 0;
    else if (k == "passes") p->passes = std::max(1, std::min(kPasses, std::atoi(v.c_str())));
    else if (k.size() > 6 && k.compare(0, 4, "pass") == 0 && (k[4] == '2' || k[4] == '3') && k[5] == '_' && k != "pass2_scale" && k != "pass3_scale" &&
             k != "pass2_intensity" && k != "pass3_intensity") {
      /* a later pass's own look: a preset sets its four values, a line after it changes one */
      const int n = k[4] - '1';
      const std::string what = k.substr(6);
      if (what == "preset" && presets::strengthNamed(v) >= 0) {
        const presets::Strength &ps = presets::kStrengths[presets::strengthNamed(v)];
        p->passBase[n] = ps.intensity, p->passTone[n] = ps.localTone, p->passStructure[n] = ps.localStructure, p->passSkin[n] = ps.skinStructure;
      } else if (what == "style" && presets::styleNamed(v) >= 0) p->passStyle[n] = presets::styleNamed(v);
      else if (what == "local_tone") p->passTone[n] = number(v, 0.0f, 4.0f);
      else if (what == "local_structure") p->passStructure[n] = number(v, 0.0f, 4.0f);
      else if (what == "skin_structure") p->passSkin[n] = number(v, -1.0f, 4.0f);
    } else if (k == "pass2_scale") p->passScale[1] = number(v, 0.0f, 1.0f);
    else if (k == "pass3_scale") p->passScale[2] = number(v, 0.0f, 1.0f);
    else if (k == "pass2_intensity") p->passIntensity[1] = number(v, 0.0f, 4.0f);
    else if (k == "pass3_intensity") p->passIntensity[2] = number(v, 0.0f, 4.0f);
    else if (k == "motion_sign") p->motionSign = std::atof(v.c_str()) < 0.0 ? -1.0f : 1.0f;
    /* the layer reads this line too: with `auto` it offers both stages and this plugin takes one */
    else if (k == "placement") p->autoPlacement = v == "auto";
    /* (0.5.0) which card runs the network (src/offload.h) */
    else if (k == "offload") p->offloadMode = offload::modeNamed(v);
    else if (k == "offload_card") p->offloadCard = v == "auto" ? std::string() : v;
    else if (k == "offload_lag") p->offloadLag = std::max(1, std::min(3, std::atoi(v.c_str())));
  }
  if (p->autoPlacement != wasAuto) p->actingAfter = false, p->beforeMissed = 0, p->beforeOffered = 0;
  /* (0.5.0) any change of the settings: Automatic looks again (the network may cost something else now) */
  p->autoKey = 0;
  if (p->offloadCard != offloadCardBefore && p->openState.load() == 2 && !p->onRemote) {
    p->remote.reset(), p->remoteOff.clear(), p->openState = 0;   /* another card asked for: opened again when wanted */
  }
  if (p->offloadMode != offloadBefore) p->log("offload: %s", offload::kModeNames[p->offloadMode]);
  /* the swap goes after every line, the panel's own line among them (it puts the edit on the right) */
  if (p->compareSwap) p->editRight = !p->editRight;
  if (p->cacheHigh <= p->cacheLow) p->cacheHigh = p->cacheLow + 0.01f;
  /* (0.5.11) no `model` line: the Neural Re-Detailer where it is installed and fits this network (the factory model, whatever the user
     extracted); else NVIDIA's own extraction when there is one, else `official` as before (the frames stay untouched and the log says
     why). An `official` the settings name stays official, and any other name is taken as it is: no name falls back */
  if (p->network && !modelGiven) {
    if (nrnet::find(nullptr, "neural-re-detailer").model.empty()) {
      /* not installed or not compatible: official stays (extracted or not) */
    } else {
      p->model = "neural-re-detailer";
      if (modelBefore != p->model) p->log("model: no model line, the Neural Re-Detailer is the default model");
    }
  }
  if (p->model != modelBefore || p->compareModel != compareBefore || p->modelOff.empty()) {
    /* (0.3.0) a model that is not installed, or not for this network, is said now and leaves the frames untouched: no name falls
       back to another model. Reading two manifests; the layer calls this only when the settings change */
    p->modelOff.clear(), p->netSaid.clear();
    for (const std::string &name : {p->model, p->compareModel}) {
      if (name.empty() || !p->network) continue;
      std::string why;
      if (nrnet::find(&why, name).model.empty() && p->modelOff.empty()) p->modelOff = why;
    }
  }
  char line[64] = "compare off";
  if (p->compare) std::snprintf(line, sizeof line, "compare line at %.2f, the edit %s of it", p->split, p->editRight ? "right" : "left");
  char pass[260];
  if (p->network)
    std::snprintf(pass, sizeof pass, "the network %d time(s) at %.0f %% of the picture, %s, exposure %.2f, %s%s", p->passes, p->modelResolution * 100.0,
                  p->chain ? "chained launches" : "barriers between launches", p->exposure,
                  p->history ? "with its history" : p->movingNoise ? "no history, moving noise" : "no history, still noise",
                  p->autoPlacement ? ", before the upscaler where it can be and after it where not" : "");
  else std::snprintf(pass, sizeof pass, "test pass %s", p->debug == 0 ? "identity" : p->debug == 2 ? "tint and insets" : "tint");
  char cache[160] = "";
  if (p->network && p->modelInterval > 1)
    std::snprintf(cache, sizeof cache, " · edit cache: the network on 1 frame of %d, the edit carried between (dropped where the proxy moved %.2f-%.2f)", p->modelInterval,
                  p->cacheLow, p->cacheHigh);
  if (p->network && (p->model != "official" || !p->compareModel.empty()))
    std::snprintf(cache + std::strlen(cache), sizeof cache - std::strlen(cache), " · model «%s»%s%s%s", p->model.c_str(),
                  p->compareModel.empty() ? "" : ", against ", p->compareModel.c_str(), p->compareSwap ? " (sides swapped)" : "");
  char grade[120] = "";
  if (p->gradeShadows != 0.0f || p->gradeContrast != 0.0f || p->gradeSaturation != 0.0f || p->gradeWarmth != 0.0f)
    std::snprintf(grade, sizeof grade, " · grade: shadows %+.2f, contrast %+.2f, saturation %+.2f, warmth %+.2f", p->gradeShadows, p->gradeContrast,
                  p->gradeSaturation, p->gradeWarmth);
  char fov[160] = "";
  if (p->network && p->fov.on)
    std::snprintf(fov, sizeof fov, " · foveated, %s zones at %.0f %%, contour at %.0f %%, %s%s", fovea::kSizeNames[p->fov.size], p->fov.scale * 100.0, p->fov.contour * 100.0,
                  p->fov.follow == fovea::kHead ? "following the head (the motion without one)" : p->fov.follow == fovea::kMotion ? "following the motion" : "in the middle",
                  p->fov.overlay ? ", zones shown" : "");
  p->log("settings: %s · %s · %s · strength «%s» (intensity %.2f, local tone %.2f, local structure %.2f, skin %.2f), style «%s»%s%s%s", p->enabled ? "on" : "off",
         pass, line, presets::kStrengths[p->strengthPreset].name, p->intensity, p->localTone, p->localStructure, p->skinStructure,
         presets::kStyles[p->style].name, grade, cache, fov);
  p->toldWaiting = false, p->toldNoMotion = false;
}

/* why the network does not run now, said once per reason */
void sayNetwork(Plugin *p, const std::string &why) {
  if (why == p->netSaid) return;
  p->netSaid = why;
  p->log("the network is off, the frames go on untouched: %s", why.c_str());
}

/* the network for this device, made at the first hold that wants one. nullptr: there is none, and p->netOff says why */
nrnet::Network *networkOf(Plugin *p) {
  if (p->net) return p->net.get();
  if (!p->netOff.empty() || p->netTried) return nullptr;
  p->netTried = true;
  std::string why;
  /* the kernels and a model to start with: the one chosen, else the official one (another is read when it is asked for) */
  nrnet::Where where = nrnet::find(&why, p->model);
  if (where.model.empty()) where = nrnet::find(&why);
  if (where.kernels.empty() || where.model.empty()) {
    p->netOff = why;
    return nullptr;
  }
  try {
    /* the network's host takes the device's functions from the layer, as this file does */
    nrhost::Owner owner;
    owner.context = p->host.context, owner.log = p->host.log, owner.device_proc = p->host.device_proc, owner.instance_proc = p->host.instance_proc;
    p->net = std::make_unique<nrnet::Network>(owner, p->instance, p->pd, p->dev, where);
  } catch (const std::exception &e) {
    p->netOff = e.what();
    return nullptr;
  }
  p->log("the network: kernels from %s, the model from %s (the user's own extraction; nothing of it is in this plugin)", where.kernels.c_str(),
         where.model.c_str());
  return p->net.get();
}

/* the frame's colour cannot be held at all: said once per reason, counted */
uint32_t refuse(Plugin *p, bool *told, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
uint32_t refuse(Plugin *p, bool *told, const char *fmt, ...) {
  char why[300];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(why, sizeof why, fmt, ap);
  va_end(ap);
  p->refused++;
  p->lastRefusal = why;
  if (!*told) *told = true, p->log("refused: %s", why);
  return SHN_RECORD_NOTHING;
}

/* the stored vector times this is the step to where the pixel was, in parts of the picture */
void motionScaleOf(const Plugin *p, const ShnFrame *f, const Shape &s, float motionScale[2]) {
  motionScale[0] = motionScale[1] = 0.0f;
  if (!s.hasMotion) return;
  if (f->flags & SHN_FRAME_MOTION_SCALE) {   /* the game's own word: stored times this is render pixels */
    motionScale[0] = f->motion_scale[0] / (float)std::max(1u, f->render_extent.width ? f->render_extent.width : s.extent.width);
    motionScale[1] = f->motion_scale[1] / (float)std::max(1u, f->render_extent.height ? f->render_extent.height : s.extent.height);
  } else if (p->motionUnits == 1) {
    const VkExtent2D render = f->render_extent.width ? f->render_extent : s.extent;
    motionScale[0] = 1.0f / (float)render.width, motionScale[1] = 1.0f / (float)render.height;
  } else if (p->motionUnits == 2) {
    motionScale[0] = motionScale[1] = 1.0f;
  } else if (p->motionUnits == 3) {
    motionScale[0] = 0.5f, motionScale[1] = -0.5f;
  } else {
    motionScale[0] = 1.0f / (float)f->motion.extent.width, motionScale[1] = 1.0f / (float)f->motion.extent.height;
  }
  motionScale[0] *= p->motionSign, motionScale[1] *= p->motionSign;
}

/* ---------- (0.5.0) the network on the other card ---------- */
enum Where { kWhereGame = 0, kWhereRemote = 1, kWhereWait = 2, kWhereAside = 3 };

/* the other card's device, made on a thread of its own the first time a mode may want it */
void openRemote(Plugin *p) {
  if (p->openState.load() == 2 && p->opened) p->remote = std::move(p->opened);
  if (p->openState.load() == 2 && !p->remote && p->remoteOff.empty()) p->remoteOff = p->openedWhy.empty() ? "the other card could not be opened" : p->openedWhy;
  if (p->openState.load() != 0) return;
  if (!p->hostMemory) {
    p->remoteOff = "VK_EXT_external_memory_host is not on in the game's device (SpatialHub's layer turns it on: an older layer?)";
    p->openState = 2;
    return;
  }
  if (!p->tripLayout || !p->choosePipeline || !p->fetchPipeline || !p->carryPipeline || !p->sendPipeline) {
    p->remoteOff = "the round trip's passes could not be made on the game's card";
    p->openState = 2;
    return;
  }
  remote::Options o;
  o.logContext = p->host.context, o.log = p->host.log;
  std::memcpy(o.homeUuid, p->uuid, 16);
  o.wantPci = p->offloadCard;
  o.preSpv = kNrPreRemoteSpv, o.preBytes = sizeof kNrPreRemoteSpv, o.blendSpv = kNrBlendRemoteSpv, o.blendBytes = sizeof kNrBlendRemoteSpv;
  o.paramsBytes = sizeof(Params), o.fullWidthAt = offsetof(Params, fullWidth), o.fullHeightAt = offsetof(Params, fullHeight);
  o.blendScaleAt = offsetof(Params, blendScale);
  if (p->opener.joinable()) p->opener.join();
  p->openState = 1;
  p->opener = std::thread([p, o] {
    std::string why;
    auto r = remote::Remote::open(o, &why);
    p->opened = std::move(r);
    p->openedWhy = why;
    p->openState = 2;
  });
}

/* (0.5.4) Automatic measures and says what the round trip would give, but does not try it by itself: its switch back to the
   game's card hung NINJA GAIDEN 2 in 0.5.2 (the module's stale descriptor sets, fixed in this version: nrnet's serials), and it
   stays on the game's card until that move has been proven in games. The round trip chosen by hand is unchanged */
constexpr bool kAutoTries = false;

/* where the network runs for this hold, and the moves between the cards. A move never happens inside a hold that may still
   be using what moves: the game's card's network waits for its holds to run (present() lets it go), the other card's stops
   idle */
int steerOffload(Plugin *p, const ShnFrame *f, const Shape &s) {
  const double t = now();
  const bool comparing = p->compare && !p->compareModel.empty() && p->compareModel != p->model;
  const auto goGame = [&](const std::string &why) {
    if (p->onRemote) {
      p->remote->stopNetwork();
      p->onRemote = false, p->netTried = false;
      p->log("offload: the network goes back to the game's card (%s)", why.c_str());
    }
    p->offloadNow = "game", p->offloadWhy = why;
  };
  /* Automatic where the game is drawn on one card and its monitor hangs from the other («Tarjeta de render»): the frame crosses
     to the monitor's card anyway, so the network runs there, in SpatialHub's viewer, on the finished frame. SpatialHub's
     launcher names the monitor's card only where its viewer has the plugin's module */
  const bool drawnElsewhere = !p->displayPci.empty() && !p->pci.empty() && p->displayPci != p->pci;
  if (p->offloadMode == offload::kSecond || (p->offloadMode == offload::kAuto && drawnElsewhere)) {
    goGame(p->offloadMode == offload::kSecond ? "the other card shows the frame and runs the network in SpatialHub's viewer"
                                              : "the game is drawn on this card and shown by " + p->displayPci +
                                                    ": that card runs the network in SpatialHub's viewer (Automatic)");
    p->offloadNow = "second";
    return kWhereAside;
  }
  if (s.guided) {
    /* (0.5.13) Ray Reconstruction's input is edited where it is: the gain it keeps from frame to frame is made by the blend on
       this card (nr_blend.comp), which the other card's passes do not have */
    goGame("Ray Reconstruction's input is edited on the game's card");
    return kWhereGame;
  }
  if (p->offloadMode == offload::kGame) {
    goGame("chosen");
    return kWhereGame;
  }
  openRemote(p);
  bool want = false;
  std::string why;
  if (p->onRemote && p->remote) {
    const std::string state = p->remote->networkState();
    if (state.rfind("failed", 0) == 0) {
      p->remoteOff = "the network failed on " + p->remote->name() + ": " + state.substr(8);
      p->autoPhase = Plugin::kKeepGame;
    }
  }
  const bool usable = p->remote && p->remoteOff.empty();
  if (p->offloadMode == offload::kRoundTrip) {
    if (!usable && p->openState.load() != 2) {
      p->offloadNow = "opening", p->offloadWhy = "opening the other card";
      return kWhereWait;
    }
    if (!usable) why = p->remoteOff;
    else if (!s.hasMotion || !p->history) why = "the frame has no motion vectors to carry the edit along";
    else if (p->passes > 1) why = "more than one pass: the round trip carries one";
    else if (comparing) why = "the compare line runs two models: both stay on the game's card";
    else want = true;
  } else {
    /* Automatic (offload.h, decide): time the network here, decide, try it, keep it */
    const uint64_t key = ((uint64_t)s.extent.width << 40) ^ ((uint64_t)s.extent.height << 20) ^ (uint64_t)(p->modelResolution * 1000.0f) ^
                         ((uint64_t)p->passes << 60) ^ (comparing ? 1ull << 62 : 0) ^ (p->fov.on ? 1ull << 63 : 0) ^ 1;
    if (key != p->autoKey) {
      p->autoKey = key, p->autoPhase = Plugin::kMeasure, p->phaseAt = t, p->gameNetSum = 0.0, p->gameNetN = 0, p->phasePresents = 0;
    }
    switch (p->autoPhase) {
      case Plugin::kMeasure: {
        why = "timing the network on the game's card";
        if (t - p->phaseAt < 3.0 || p->gameNetN < 30 || p->openState.load() == 1) break;
        if (!p->linksRead) {
          p->homeLink = remote::readLink(p->pci);
          if (p->remote) p->otherLink = remote::readLink(p->remote->pci());
          p->linksRead = true;
        }
        offload::Inputs in;
        in.otherCard = p->remote != nullptr || p->remoteOff.find("no other") == std::string::npos;
        in.capable = usable;
        in.motion = s.hasMotion && p->history, in.onePass = p->passes == 1, in.compare = comparing;
        in.pixels = (double)p->netSize[0] * p->netSize[1];
        in.gameNetMs = p->gameNetSum / (double)p->gameNetN;
        in.otherNetMs = p->otherNetMs;
        in.fps = (double)p->phasePresents / (t - p->phaseAt);
        in.home = p->homeLink, in.other = p->otherLink, in.maxLag = p->offloadLag;
        if (!p->remote) in.otherCard = false;
        p->decision = offload::decide(in);
        p->log("offload, automatic: the network %.2f ms on the game's card at %.1f frames a second, %ux%u · round trip: %.1f MB out, %.1f MB back, %.2f ms on "
               "the game's card, answers in %.2f ms (%d hold(s)) · %s: %s",
               in.gameNetMs, in.fps, p->netSize[0], p->netSize[1], p->decision.est.outMb, p->decision.est.backMb, p->decision.est.homeMs,
               p->decision.est.latencyMs, p->decision.est.lagHolds, p->decision.roundTrip ? "trying it" : "the game's card", p->decision.why.c_str());
        if (p->decision.roundTrip && kAutoTries) {
          p->autoPhase = Plugin::kTrial, p->phaseAt = t, p->gameFps = in.fps, p->landedAt = 0.0;
        } else {
          if (p->decision.roundTrip) p->decision.why = "the round trip would help here, but Automatic does not try it by itself in this version (choose the round trip by hand)";
          p->autoPhase = Plugin::kKeepGame;
        }
        why = p->decision.why;
        break;
      }
      case Plugin::kTrial: {
        want = usable;
        why = "trying the other card";
        if (!usable) {
          p->autoPhase = Plugin::kKeepGame, want = false, why = p->remoteOff;
          break;
        }
        if (p->landedAt <= 0.0) {
          if (p->landedShare > 0.0) p->landedAt = t, p->phasePresents = 0;
          else if (t - p->phaseAt > 20.0) p->autoPhase = Plugin::kKeepGame, want = false, why = "tried: the other card gave no answers";
          break;
        }
        if (t - p->landedAt < 3.0) break;
        const double fps = (double)p->phasePresents / (t - p->landedAt);
        char line[200];
        if (fps < p->gameFps * 0.97) {
          std::snprintf(line, sizeof line, "tried: %.1f frames a second with the round trip against %.1f on the game's card", fps, p->gameFps);
          p->autoPhase = Plugin::kKeepGame, want = false;
        } else if (p->landedShare < 0.5) {
          std::snprintf(line, sizeof line, "tried: answers landed in only %.0f %% of the holds", p->landedShare * 100.0);
          p->autoPhase = Plugin::kKeepGame, want = false;
        } else {
          std::snprintf(line, sizeof line, "tried: %.1f frames a second with the round trip against %.1f on the game's card", fps, p->gameFps);
          p->autoPhase = Plugin::kKeepRemote;
        }
        why = line;
        p->decision.why = line;
        p->log("offload, automatic: %s · %s", line, want ? "the other card keeps it" : "back to the game's card");
        break;
      }
      case Plugin::kKeepRemote:
        want = usable;
        why = usable ? p->decision.why : p->remoteOff;
        break;
      default:
        why = p->decision.why.empty() ? p->remoteOff : p->decision.why;
        break;
    }
  }
  if (!want) {
    goGame(why);
    return kWhereGame;
  }
  if (!p->onRemote) {
    /* the game's card lets its network go first: its holds may still be running */
    if (p->net) {
      p->netRetired = std::move(p->net);
      p->retiredAt = t, p->netTried = false;
      p->log("offload: the network moves to %s (%s); the game's card lets its own go once its holds have run", p->remote->name().c_str(), why.c_str());
    }
    if (p->netRetired) {
      p->offloadNow = "moving", p->offloadWhy = why;
      return kWhereWait;
    }
    std::string missing;
    nrnet::Where where = nrnet::find(&missing, p->model);
    if (where.model.empty()) where = nrnet::find(&missing);
    if (where.kernels.empty() || where.model.empty() || !p->remote->startNetwork(where, &missing)) {
      p->remoteOff = "the network could not start on " + p->remote->name() + ": " + missing;
      p->autoPhase = Plugin::kKeepGame;
      goGame(p->remoteOff);
      return kWhereGame;
    }
    p->onRemote = true, p->tripHolds = 0;
  }
  (void)f;
  p->offloadNow = "roundtrip", p->offloadWhy = why;
  return kWhereRemote;
}

/* a hold with the network on the other card (src/remote.h): the answer that has come back lands and is carried to this frame,
   the picture as always, and this hold's input goes */
uint32_t recordTrip(Plugin *p, const ShnFrame *f, Shape s, uint32_t si) {
  const VkCommandBuffer cb = f->command_buffer;
  if (!p->modelOff.empty()) {
    sayNetwork(p, p->modelOff);
    p->netSkipped++;
    return SHN_RECORD_NOTHING;
  }
  remote::Remote *r = p->remote.get();
  const bool apply = r->networkState() == "ready";
  /* the network's field: the first pass's, with its foveation (no faces' column: their tiles stay on the game's card) */
  bool fovNow = false;
  if (p->fov.on) {
    const bool moving = p->fov.follow != fovea::kMiddle && s.hasMotion;
    p->fovZone = p->steer.update(p->fov, s.extent.width, s.extent.height, moving ? (const fovea::Cell *)p->saliency.mapped : nullptr);
    const double share = fovea::span(p->steer.centred.x, p->fov.contour) * fovea::span(p->steer.centred.y, p->fov.contour);
    fovNow = share < 0.95;
    p->fovStoodDown = !fovNow;
  }
  const float scale = p->modelResolution;
  uint32_t vw = scale >= 0.999f ? s.extent.width : std::max(64u, (uint32_t)std::lround((double)s.extent.width * scale)),
           vh = scale >= 0.999f ? s.extent.height : std::max(64u, (uint32_t)std::lround((double)s.extent.height * scale));
  p->fovUniform[0] = vw, p->fovUniform[1] = vh;
  fovNow = fovNow && p->later.area[0];
  if (fovNow) {
    vw = fovea::gridSize(vw, p->steer.centred.x, p->fov.contour), vh = fovea::gridSize(vh, p->steer.centred.y, p->fov.contour);
    p->fovShare = (float)((double)vw * vh / ((double)p->fovUniform[0] * p->fovUniform[1]));
  } else {
    p->fovShare = 1.0f;
  }
  p->fovActive = fovNow, p->facesActive = false;
  p->netSize[0] = p->tripSize[0] = vw, p->netSize[1] = p->tripSize[1] = vh;
  Work *w = workFor(p, s);
  if (!w) return SHN_RECORD_NOTHING;
  Trip *t = tripFor(p, w, vw, vh);
  if (!t) {
    p->remoteOff = "the round trip could not be made ready on the game's card";
    return SHN_RECORD_NOTHING;
  }
  r->attach(t->ring);
  r->setModel(p->model, p->chain ? 1 : 0);
  const double now_ = now();
  w->usedFrame = t->usedFrame = f->frame + 1, w->usedAt = t->usedAt = now_;
  const uint64_t hold = ++p->holds;
  const uint32_t slot = (uint32_t)(hold % kSlots);
  if (p->slots[slot].pending) p->lost++;
  p->slots[slot] = {true, true, si, hold, false, true, t, now_};
  p->lastRecordedAt = now_;
  p->tripHolds++;
  float motionScale[2];
  motionScaleOf(p, f, s, motionScale);
  const bool follows = !t->fresh && f->evaluate > t->lastEvaluate && f->evaluate - t->lastEvaluate <= 4 && now_ - t->lastAt < 0.25;
  const bool useHistory = p->history && s.hasMotion && follows && !(f->flags & SHN_FRAME_RESET);
  (useHistory ? p->historyHolds : p->freshHolds)++;

  Params params{};
  params.size[0] = (int32_t)s.extent.width, params.size[1] = (int32_t)s.extent.height;
  params.stage = (int32_t)f->stage, params.hasMotion = s.hasMotion ? 1 : 0, params.debug = p->debug;
  params.strength = std::min(1.0f, p->intensity);
  params.split = p->compare ? p->split : 1.0f, params.side = p->compare && p->editRight ? 1.0f : 0.0f;
  params.white = s.format == VK_FORMAT_R16G16B16A16_SFLOAT || s.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || s.format == VK_FORMAT_R32G32B32A32_SFLOAT ? 2.0f : 1.0f;
  params.autoMask = p->autoMask ? 1.0f : 0.0f;
  params.paperWhite = 1.0f / p->exposure, params.colorStrength = p->colorStrength;
  params.intensity = p->intensity, params.localTone = p->localTone, params.localStructure = p->localStructure, params.skinStructure = p->skinStructure;
  params.style = (float)p->style;
  params.gradeShadows = p->gradeShadows, params.gradeContrast = p->gradeContrast, params.gradeSaturation = p->gradeSaturation, params.gradeWarmth = p->gradeWarmth;
  params.motionScaleX = motionScale[0], params.motionScaleY = motionScale[1];
  params.cacheLow = p->cacheLow, params.cacheHigh = p->cacheHigh, params.cacheSlot = slot;
  params.fullWidth = vw, params.fullHeight = vh, params.validWidth = vw, params.validHeight = vh;   /* the other card puts its padded field */
  params.seed = p->history && s.hasMotion ? (uint32_t)(hold * kPasses) : 0u;
  params.scaled = vw != s.extent.width || vh != s.extent.height || fovNow ? 1u : 0u;
  params.historyValid = useHistory ? 1u : 0u;
  params.blendScale = 1.0f;   /* the other card puts its model's own */
  params.cropLo = 0.0f, params.cropSpan = 1.0f;
  if (fovNow) {
    params.fov.on = 1, params.fov.ratio = p->fov.contour, params.fov.overlay = p->fov.overlay ? 1u : 0u;
    fovea::pack(p->fovZone, params.fov.now);
    if (t->lastZone.on) params.fov.prevOn = 1, fovea::pack(t->lastZone, params.fov.prev);
    (useHistory ? p->fovHistoryKept : p->fovFresh)++;
  }
  t->lastZone = fovNow ? p->fovZone : fovea::Zone{};
  params.remote = remote::paramsFor(t->ring->layout, (uint32_t)hold, (uint32_t)p->offloadLag);
  r->post((uint32_t)hold, &params, sizeof params);

  const VkPipelineStageFlags kAll = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, kCopy = VK_PIPELINE_STAGE_TRANSFER_BIT, kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const VkPipelineStageFlagBits kDone = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
  const VkAccessFlags kReadWrite = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  const uint32_t gx = (vw + 7) / 8, gy = (vh + 7) / 8, turn = t->turn;
  p->vk.CmdResetQueryPool(cb, p->queries, slot * kStamps, kStamps);
  p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps);
  sync(p, cb, kAll, VK_ACCESS_MEMORY_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  fresh(p, cb, w->in.image), fresh(p, cb, w->out.image), fresh(p, cb, w->motion.image);
  if (t->fresh) {
    for (int i = 0; i < 2; i++) fresh(p, cb, t->history[i].image), fresh(p, cb, t->proxy[i].image);
    t->fresh = false;
  }
  transfer(p, cb, f->color.image, layoutOf(f->color), f->color.format, w->in.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, s.extent, s.extent);
  if (s.hasMotion)
    transfer(p, cb, f->motion.image, layoutOf(f->motion), f->motion.format, w->motion.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16_SFLOAT, f->motion.extent,
             s.extent);
  p->vk.CmdUpdateBuffer(cb, w->params.buffer, 0, sizeof params, &params);
  p->vk.CmdFillBuffer(cb, p->counters.buffer, slot * 2 * sizeof(uint32_t), 2 * sizeof(uint32_t), 0);
  sync(p, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kCompute, kReadWrite | VK_ACCESS_UNIFORM_READ_BIT);
  p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps + 1);
  /* does an answer land? (one invocation: the heads may change while a pass runs) · it lands · carried to this frame */
  p->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->tripLayout, 0, 1, &t->carry[turn], 0, nullptr);
  p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->choosePipeline);
  p->vk.CmdDispatch(cb, 1, 1, 1);
  sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, kReadWrite);
  p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->fetchPipeline);
  p->vk.CmdDispatch(cb, gx, gy, 1);
  sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, kReadWrite);
  p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->carryPipeline);
  p->vk.CmdDispatch(cb, gx, gy, 1);
  sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute | kCopy, kReadWrite | VK_ACCESS_TRANSFER_READ_BIT);
  const VkBufferCopy counted{slot * 2 * sizeof(uint32_t), slot * 2 * sizeof(uint32_t), 2 * sizeof(uint32_t)};
  p->vk.CmdCopyBuffer(cb, p->counters.buffer, p->countersHost.buffer, 1, &counted);
  if (apply) {
    /* back to the game's picture, as always (until the other card's network is ready the picture goes on untouched) */
    p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->postPipeline);
    p->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &t->post[turn], 0, nullptr);
    p->vk.CmdDispatch(cb, (s.extent.width + 7) / 8, (s.extent.height + 7) / 8, 1);
    sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    transfer(p, cb, w->out.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, f->color.image, layoutOf(f->color), f->color.format, s.extent, s.extent);
  }
  /* what comes next, the upscaler's kernels first, sees it */
  sync(p, cb, kCopy | kCompute, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, kAll, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
  p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps + 2);
  /* this hold's input, into the computer's memory: its number first, the input, its number again. Nothing after this hold
     waits for it but those two numbers */
  const remote::Layout &l = t->ring->layout;
  const VkDeviceSize head = l.inputHeads + (hold % remote::kRing) * 16;
  p->vk.CmdFillBuffer(cb, t->ringBuffer, head, 4, (uint32_t)hold);
  sync(p, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_SHADER_WRITE_BIT);
  p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->sendPipeline);
  p->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->tripLayout, 0, 1, &t->send[turn], 0, nullptr);
  p->vk.CmdDispatch(cb, gx, gy, 1);
  sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT);
  const VkBufferCopy out{0, l.input + (hold % remote::kRing) * l.inputStride, (VkDeviceSize)vw * vh * remote::kSentWords * 4};
  p->vk.CmdCopyBuffer(cb, t->sent.buffer, t->ringBuffer, 1, &out);
  sync(p, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT);
  p->vk.CmdFillBuffer(cb, t->ringBuffer, head + 4, 4, (uint32_t)hold);
  sync(p, cb, kCopy | kCompute, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
  for (uint32_t q = 3; q < kStamps; q++) p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps + q);
  t->turn = 1 - turn, t->lastEvaluate = f->evaluate, t->lastAt = now_;
  p->netSaid.clear(), p->toldWaiting = false;
  if (!p->toldShape || w->usedFrame == 1) {
    p->toldShape = true;
    p->log("%s the upscaler: colour %ux%u format %d · the network on %ux%u of it, on %s (the round trip)", si ? "after" : "before", s.extent.width, s.extent.height,
           (int)s.format, vw, vh, r->name().c_str());
  }
  p->held[si]++;
  return SHN_RECORD_DONE | SHN_RECORD_COMPUTE_STATE;
}

/* (0.5.4) THE WATCHDOG. true: this hold steps aside (the frame goes on as the game drew it). A hold is late when it was
   recorded more than kStallSeconds ago and the card has run none of the plugin's holds since then; holds in command buffers
   the game never submits stay pending too, so the plugin then waits for a while (asideFor, doubled each time up to a
   minute), lets the late ones go and tries again. Nothing here waits: it only stops the plugin adding work to a card that does
   not answer, whatever stopped it, and says why */
void readSlots(Plugin *p, double t);
constexpr double kStallSeconds = 1.5;
bool stalled(Plugin *p, double t) {
  readSlots(p, t);
  double oldest = 0.0;
  uint64_t oldestHold = 0;
  for (uint32_t i = 0; i < kSlots; i++)
    if (p->slots[i].pending && (oldest == 0.0 || p->slots[i].at < oldest)) oldest = p->slots[i].at, oldestHold = p->slots[i].hold;
  const bool late = oldest > 0.0 && t - oldest > kStallSeconds && t - p->lastRanAt > kStallSeconds;
  if (p->asideStalled) {
    if (!late) {
      p->asideStalled = false;
      p->log("watchdog: the card ran the plugin's holds again after %.1f s: the plugin acts again", t - p->asideSince);
      return false;
    }
    if (t < p->asideRetryAt) return true;
    /* time to try again: the late holds are let go (counted as lost), and the next hold is recorded */
    for (uint32_t i = 0; i < kSlots; i++)
      if (p->slots[i].pending) p->slots[i].pending = false, p->lost++;
    p->asideFor = std::min(60.0, p->asideFor * 2.0);
    p->asideRetryAt = t + p->asideFor;
    p->log("watchdog: trying one hold again; if the card does not run it either, the plugin steps aside for %.0f s", p->asideFor);
    return false;
  }
  if (!late) {
    if (p->asideFor > 2.0 && t - p->lastRanAt < 0.5 && t - p->asideSince > 120.0) p->asideFor = 2.0;   /* well again for a while */
    return false;
  }
  p->asideStalled = true, p->asideTimes++, p->asideSince = t;
  if (p->asideFor <= 0.0) p->asideFor = 2.0;
  p->asideRetryAt = t + p->asideFor;
  char why[300];
  snprintf(why, sizeof why, "the card has not run hold %llu, recorded %.0f ms ago, nor any hold after it (the last one it ran: %.0f ms ago)",
           (unsigned long long)oldestHold, (t - oldest) * 1e3, p->lastRanAt > 0.0 ? (t - p->lastRanAt) * 1e3 : -1.0);
  p->asideWhy = why;
  p->log("watchdog: %s · the plugin steps aside for %.0f s, the frames go on untouched", why, p->asideFor);
  return true;
}

uint32_t record(void *self, const ShnFrame *f) {
  Plugin *p = (Plugin *)self;
  if (!p->enabled || !f || f->struct_size < sizeof(ShnFrame) || f->color.image == VK_NULL_HANDLE) return SHN_RECORD_NOTHING;
  if (stalled(p, now())) {
    p->asideHolds++;
    return SHN_RECORD_NOTHING;
  }
  const uint32_t si = f->stage == SHN_STAGE_AFTER_UPSCALER ? 1 : 0;
  const VkCommandBuffer cb = f->command_buffer;

  /* `placement = auto`: the layer offers both stages. After the upscaler nothing is done for an evaluate whose input
     could be held before it; when that has not happened for a while (this mode gives no input to hold, or the hold is
     refused), the work moves after the upscaler by itself, and back when the input can be held again */
  if (p->autoPlacement && si == 1) {
    p->afterOfferedAt = now();
    if (p->beforeOffered == f->evaluate) return SHN_RECORD_NOTHING;
    if (!p->actingAfter && ++p->beforeMissed >= 30) {
      p->actingAfter = true;
      if (p->beforeWhy.empty()) p->beforeWhy = "the layer found no input of the upscaler to hold in this mode";
      p->log("placement: AFTER the upscaler by itself: before it is not possible now (%s)", p->beforeWhy.c_str());
    }
    if (!p->actingAfter) return SHN_RECORD_NOTHING;
  }

  const VkImageUsageFlags both = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  uint32_t no = 0;
  bool refusedNow = true;
  if ((f->color.usage & both) != both || f->color.samples != VK_SAMPLE_COUNT_1_BIT)
    no = refuse(p, &p->toldUsage, "the game's colour (format %d, usage 0x%x, %d samples) cannot be copied both ways", (int)f->color.format, (unsigned)f->color.usage,
                (int)f->color.samples);
  else if (f->color.format != VK_FORMAT_R16G16B16A16_SFLOAT && f->queue_flags && !(f->queue_flags & VK_QUEUE_GRAPHICS_BIT))
    /* a blit converts, and wants a queue that draws and a format that takes it */
    no = refuse(p, &p->toldQueue, "the colour is format %d and this command buffer's queue cannot blit", (int)f->color.format);
  else if (f->color.format != VK_FORMAT_R16G16B16A16_SFLOAT && !formatHas(p, f->color.format, VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT))
    no = refuse(p, &p->toldFormat, "the card cannot blit to and from the colour's format %d", (int)f->color.format);
  else if (p->autoPlacement && si == 0 && (f->flags & SHN_FRAME_GUIDED) && now() - p->afterOfferedAt < 1.0)
    /* Ray Reconstruction's colour input is the noisy frame: after RR is the better place, where the layer offers one. (0.5.11)
       Where it does not (Cyberpunk 2077: RR writes three images of the output's size in its last launch, and the layer cannot
       tell which is the picture), RR's input is edited the guided way below instead of being left alone: «auto» did
       nothing at all with path tracing on */
    no = refuse(p, &p->toldGuided, "the upscaler reads guide images with its input, as Ray Reconstruction does: its input is not a finished picture");
  else refusedNow = false;
  if (refusedNow) {
    if (si == 0) p->beforeWhy = p->lastRefusal;
    return no;
  }
  const bool sameFormat = f->color.format == VK_FORMAT_R16G16B16A16_SFLOAT;
  if (si == 0) {
    /* this evaluate's input can be held: nothing is done after it, whether the network is ready or not */
    p->beforeOffered = f->evaluate, p->beforeMissed = 0;
    if (p->actingAfter) p->actingAfter = false, p->beforeWhy.clear(), p->log("placement: BEFORE the upscaler again: its input can be held");
  }
  Shape s;
  s.stage = f->stage, s.format = f->color.format, s.extent = f->color.extent;
  s.guided = si == 0 && (f->flags & SHN_FRAME_GUIDED);
  s.hasMotion = f->motion.image != VK_NULL_HANDLE && (f->motion.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) && f->motion.samples == VK_SAMPLE_COUNT_1_BIT &&
                (!f->queue_flags || (f->queue_flags & VK_QUEUE_GRAPHICS_BIT)) && formatHas(p, f->motion.format, VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                f->motion.extent.width > 1;

  /* (0.5.0) which card runs the network: this one, the other one (the round trip), or (the other card shows the frame and runs
     it in SpatialHub's viewer) none in the game */
  if (p->network) {
    const int where = steerOffload(p, f, s);
    if (where == kWhereAside) return SHN_RECORD_NOTHING;
    if (where == kWhereWait) {
      p->netSkipped++;
      return SHN_RECORD_NOTHING;
    }
    if (where == kWhereRemote) return recordTrip(p, f, s, si);
  }
  /* the network, when its size for every pass is ready. Until then, and whenever it cannot run, the frame goes on as the game drew it */
  nrnet::Entry *entries[kPasses] = {};
  nrnet::Entry *entry = nullptr;
  const int passes = p->network ? p->passes : 0;
  /* (0.3.0) the compare model's, on the other side of the line: only while the line is there */
  nrnet::Entry *against[kPasses] = {};
  const bool comparing = p->network && p->compare && !p->compareModel.empty() && p->compareModel != p->model;
  /* (0.4.2) each model on its side only (compare.h): the chosen model's side and its crop, the other's, for each pass */
  const int mineSide = p->editRight ? 1 : 0;
  cmp::Crop crops[2][kPasses] = {};
  uint32_t grids[kPasses] = {};
  if (p->network) {
    if (!p->modelOff.empty()) {
      sayNetwork(p, p->modelOff);
      p->netSkipped++;
      return SHN_RECORD_NOTHING;
    }
    nrnet::Network *net = networkOf(p);
    if (!net) {
      sayNetwork(p, p->netOff);
      p->netSkipped++;
      return SHN_RECORD_NOTHING;
    }
    /* (0.4.0) foveation: this hold's zones, and whether they save enough to be worth it (5 % of the pixels at least) */
    bool fovNow = false;
    if (p->fov.on) {
      const bool moving = p->fov.follow != fovea::kMiddle && s.hasMotion;
      p->fovZone = p->steer.update(p->fov, s.extent.width, s.extent.height, moving ? (const fovea::Cell *)p->saliency.mapped : nullptr);
      const double share = fovea::span(p->steer.centred.x, p->fov.contour) * fovea::span(p->steer.centred.y, p->fov.contour);
      fovNow = share < 0.95;
      if (!fovNow && !p->fovStoodDown) p->log("foveation stands down: its zones cover %.0f %% of the picture, it would save under 5 %%", share * 100.0);
      p->fovStoodDown = !fovNow;
    }
    /* (0.5.10) Switching foveation on, or changing its size, asks for a graph of a new size; the loader builds it on its own
       thread (0.4 s at 1080p on an RTX 4090). Until then the holds run the uniform graph they ran before, if it is still on
       the card, instead of leaving the frames untouched: the edit stays on screen and nothing waits. Only `ready` is asked
       on that second try, so it never starts another build */
    for (int attempt = 0; attempt < 2; attempt++) {
    const bool ask = attempt == 0;
    bool missing = false;
    uint32_t missingSize[2] = {0, 0};
    for (int k = 0; k < passes && !missing; k++) {
      const float scale = k > 0 && p->passScale[k] > 0.0f ? p->passScale[k] : p->modelResolution;
      uint32_t vw = scale >= 0.999f ? s.extent.width : std::max(64u, (uint32_t)std::lround((double)s.extent.width * scale)),
               vh = scale >= 0.999f ? s.extent.height : std::max(64u, (uint32_t)std::lround((double)s.extent.height * scale));
      if (k == 0) p->fovUniform[0] = vw, p->fovUniform[1] = vh;
      /* (0.4.7) each pass on the area or on the whole picture (src/passes.h) */
      const bool area = fovNow && p->later.area[k];
      if (area && k > 0 && p->later.wide) {
        /* a later pass on the wide area: the whole picture, thinner away from the first pass's full zone */
        const fovea::Zone wide = fovea::wideZone(p->steer.centred, p->later.density);
        vw = fovea::gridSize(vw, wide.x, wide.ratio), vh = fovea::gridSize(vh, wide.y, wide.ratio);
      } else if (area) {
        vw = fovea::gridSize(vw, p->steer.centred.x, p->fov.contour), vh = fovea::gridSize(vh, p->steer.centred.y, p->fov.contour);
        /* (0.4.1) the faces' column right of the grid: there while the option is on, faces or not (one size, one graph) */
        if (k == 0 && p->fov.faces) {
          p->faceLayout = fovea::faceLayout(vw, vh, p->fovUniform[0], p->fovUniform[1]);
          vw = p->faceLayout.width;
        }
        if (k == 0) p->fovShare = (float)((double)vw * vh / ((double)p->fovUniform[0] * p->fovUniform[1]));
      }
      const uint32_t family = f->queue_family == UINT32_MAX ? 0 : f->queue_family;
      grids[k] = vw;
      crops[0][k] = crops[1][k] = cmp::Crop{vw, 0};
      if (comparing && !fovNow && p->compareCrop) {
        if (k == 0) p->sides.update(p->split, now());
        crops[0][k] = cmp::cropOf(vw, p->sides.span[mineSide], mineSide), crops[1][k] = cmp::cropOf(vw, p->sides.span[1 - mineSide], 1 - mineSide);
      }
      entries[k] = ask ? net->want(crops[0][k].width, vh, p->chain ? 1 : 0, family, p->model) : net->ready(crops[0][k].width, vh, p->chain ? 1 : 0, p->model);
      if (entries[k] && comparing) {
        against[k] = ask ? net->want(crops[1][k].width, vh, p->chain ? 1 : 0, family, p->compareModel) : net->ready(crops[1][k].width, vh, p->chain ? 1 : 0, p->compareModel);
        if (!against[k] && !net->busy() && net->failedFor(p->compareModel)) {
          /* the other model cannot be had: the compare goes on as it was, against the picture as it came */
          if (p->netSaid != net->failure()) sayNetwork(p, "compare model: " + net->failure());
        } else if (!against[k]) {
          entries[k] = nullptr;   /* both models' sizes ready, or neither: a half compare is not shown */
        }
      }
      if (!entries[k]) {
        missing = true, missingSize[0] = crops[0][k].width, missingSize[1] = vh;
        break;
      }
      /* a crop's graph goes soon after the line leaves its width: the widths a moving line passes are not kept on the card */
      if (crops[0][k].width != vw) entries[k]->linger = cmp::kLinger;
      if (against[k] && crops[1][k].width != vw) against[k]->linger = cmp::kLinger;
      if (k == 0) p->netSize[0] = crops[0][k].width, p->netSize[1] = vh;
      if (k == 0) p->compareWidths[0] = comparing ? crops[0][k].width : 0, p->compareWidths[1] = against[k] ? crops[1][k].width : 0;
    }
    if (!missing) {
      if (attempt == 1) {
        if (!p->fovBridging) p->log("foveation's graph is being made ready: the holds run the uniform one until it is");
        p->fovBridging = true, p->fovBridged++;
      } else if (p->fovBridging && fovNow) {
        p->fovBridging = false, p->log("foveation's graph is ready: the area runs from this hold on");
      }
      break;
    }
    if (net->failed()) sayNetwork(p, net->failure());
    /* the uniform graph instead, only while a foveated one is wanted and not ready (being built, or its build failed) */
    if (attempt == 0 && fovNow) {
      fovNow = false;
      continue;
    }
    if (!net->failed() && !p->toldWaiting)
      p->toldWaiting = true, p->log("the network is being made ready for %ux%u: the frames go on untouched until it is", missingSize[0], missingSize[1]);
    p->netSkipped++;
    return SHN_RECORD_NOTHING;
    }
    if (!p->fov.on) p->fovBridging = false;
    entry = entries[0];
    p->fovActive = fovNow;
    p->facesActive = fovNow && p->later.area[0] && p->fov.faces;
    if (p->facesActive) p->faces.update(true, p->appId, p->fovZone, p->faceLayout);
    if (!fovNow || !p->later.area[0]) p->fovShare = 1.0f;
    p->netSaid.clear(), p->toldWaiting = false;
    /* (0.5.11) Cyberpunk 2077: no vectors came (SpatialHub's layer took only two-channel ones before 3.1.2), so every hold
       ran without the history it asked for and «Modelo cada» could not carry the edit: the network's detail changed from
       one jittered frame to the next and DLSS showed it as flickering textures. Said once, and in the status file */
    p->motionGiven = s.hasMotion ? 1 : 0;
    if (!s.hasMotion && (p->history || p->modelInterval > 1) && !p->toldNoMotion) {
      p->toldNoMotion = true;
      p->log("no motion vectors for this upscaler from the layer: %s%s%s cannot run, every frame is the network's own (its detail may flicker)",
             p->history ? "the history" : "", p->history && p->modelInterval > 1 ? " and " : "", p->modelInterval > 1 ? "the edit cache" : "");
    }
    if (!p->history) s.hasMotion = false;   /* the vectors are only held for the history */
  } else {
    /* the test pass shows the depth too */
    const bool depthOk = f->depth.image != VK_NULL_HANDLE && (f->depth.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) && f->depth.samples == VK_SAMPLE_COUNT_1_BIT &&
                         depthModeOf(f->depth.format) != 0;
    if (depthOk) s.depthMode = depthModeOf(f->depth.format), s.depthExtent = f->depth.extent;
  }
  /* (0.3.0) the edit cache: its passes and its counters are made the first time it is on, never before */
  /* (0.5.13) not on Ray Reconstruction's input: its history's fourth channel is the gain kept there (nr_blend.comp), which the
     cache's passes write as «there was an answer»; the network runs on every one of its frames */
  const bool cacheOn = entry && p->modelInterval > 1 && s.hasMotion && !s.guided;
  if (cacheOn && !p->cachePipeline) {
    if (!p->counters.buffer &&
        (!makeBuffer(p, &p->counters, kSlots * 2 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false) ||
         !makeBuffer(p, &p->countersHost, kSlots * 2 * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true)))
      freeBuffer(p, &p->counters), freeBuffer(p, &p->countersHost);
    p->cachePipeline = makePipeline(p, kNrCacheSpv, sizeof kNrCacheSpv);
    p->blendCachePipeline = makePipeline(p, kNrBlendCacheSpv, sizeof kNrBlendCacheSpv);
    if (!p->cachePipeline || !p->blendCachePipeline || !p->counters.buffer) {
      p->log("the edit cache could not be made: the network runs on every frame");
      p->modelInterval = 1;
    } else {
      p->log("the edit cache is made: the network on 1 frame of %d, its edit carried along the motion vectors in between", p->modelInterval);
    }
  }
  const bool caching = cacheOn && p->modelInterval > 1;
  Work *w = workFor(p, s);
  if (!w) return SHN_RECORD_NOTHING;
  for (int k = 0; k < passes; k++)
    if (!netSetsFor(p, w, entries[k], k, caching) || (against[k] && !netSetsFor(p, w, against[k], kPasses + k, false))) return SHN_RECORD_NOTHING;
  if (!p->toldShape || w->usedFrame == 0) {
    p->toldShape = true;
    if (entry)
      p->log("%s the upscaler: colour %ux%u format %d (%s) · the network on %ux%u of it · motion vectors %s", si ? "after" : "before", s.extent.width,
             s.extent.height, (int)s.format, sameFormat ? "copied" : "blitted to RGBA16F and back", entry->width, entry->height,
             s.hasMotion ? "held for its history" : p->history ? "none: no history" : "not held");
    else
      p->log("%s the upscaler: colour %ux%u format %d (%s) · depth %s · motion vectors %s", si ? "after" : "before", s.extent.width, s.extent.height, (int)s.format,
             sameFormat ? "copied" : "blitted to RGBA16F and back", s.depthMode ? "held" : "none", s.hasMotion ? "held" : "none");
  }
  const double t = now();
  w->usedFrame = f->frame + 1, w->usedAt = t;
  for (int k = 0; k < passes; k++) {
    entries[k]->usedFrame = f->frame + 1, entries[k]->usedAt = t;
    if (against[k]) against[k]->usedFrame = f->frame + 1, against[k]->usedAt = t;
  }

  const uint64_t hold = ++p->holds;
  const uint32_t slot = (uint32_t)(hold % kSlots);
  if (p->slots[slot].pending) p->lost++;   /* its command buffer never ran, or 64 holds later it still has not */
  p->slots[slot] = {true, entry != nullptr, si, hold, false, false, nullptr, t};
  p->lastRecordedAt = t;

  float motionScale[2];
  motionScaleOf(p, f, s, motionScale);

  /* a dump of this hold? */
  Dump *dump = nullptr;
  if (p->dumpArmed[si] > 0 || (p->dumpAt >= 0 && p->held[si] == p->dumpAt)) {
    for (int k = 0; k < kDumps && !dump; k++)
      if (!p->dumps[si * kDumps + k].pending) dump = &p->dumps[si * kDumps + k];
    if (dump) {
      freeBuffer(p, &dump->in), freeBuffer(p, &dump->out), freeBuffer(p, &dump->motion);
      const VkDeviceSize pixels = (VkDeviceSize)s.extent.width * s.extent.height;
      if (makeBuffer(p, &dump->in, pixels * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true) && makeBuffer(p, &dump->out, pixels * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true) &&
          (!s.hasMotion || makeBuffer(p, &dump->motion, pixels * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true))) {
        dump->pending = true, dump->stage = f->stage, dump->slot = slot, dump->hold = hold, dump->extent = s.extent, dump->format = s.format, dump->at = t;
        dump->hasMotion = s.hasMotion, dump->motionScale[0] = motionScale[0], dump->motionScale[1] = motionScale[1];
      } else {
        dump = nullptr;
      }
    }
    if (p->dumpArmed[si] > 0) p->dumpArmed[si]--;
  }

  const VkPipelineStageFlags kAll = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, kCopy = VK_PIPELINE_STAGE_TRANSFER_BIT, kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const VkPipelineStageFlagBits kDone = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
  const VkAccessFlags kReadWrite = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  p->vk.CmdResetQueryPool(cb, p->queries, slot * kStamps, kStamps);
  p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps);
  /* whatever wrote the game's images has finished */
  sync(p, cb, kAll, VK_ACCESS_MEMORY_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  fresh(p, cb, w->in.image), fresh(p, cb, w->out.image), fresh(p, cb, w->motion.image);
  transfer(p, cb, f->color.image, layoutOf(f->color), f->color.format, w->in.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, s.extent, s.extent);
  if (s.depthMode) {
    VkBufferImageCopy r{};
    r.imageSubresource = {(VkImageAspectFlags)(isDepthFormat(f->depth.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 0, 1};
    r.imageExtent = {s.depthExtent.width, s.depthExtent.height, 1};
    p->vk.CmdCopyImageToBuffer(cb, f->depth.image, layoutOf(f->depth), w->depth.buffer, 1, &r);
  }
  if (s.hasMotion)
    transfer(p, cb, f->motion.image, layoutOf(f->motion), f->motion.format, w->motion.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16_SFLOAT, f->motion.extent,
             s.extent);
  Params params{};
  params.size[0] = (int32_t)s.extent.width, params.size[1] = (int32_t)s.extent.height;
  params.depthSize[0] = (int32_t)s.depthExtent.width, params.depthSize[1] = (int32_t)s.depthExtent.height;
  params.stage = (int32_t)f->stage, params.depthMode = s.depthMode, params.hasMotion = s.hasMotion ? 1 : 0, params.debug = p->debug;
  params.strength = std::min(1.0f, p->intensity);
  /* (0.5.11) Ray Reconstruction's input (nr_frame.glsl, `guided`). MEASURED in Cyberpunk 2077 with path tracing, its layer log
     (21:13-21:34): every hold on RR's input said «with its history 0, without 490» and the textures flickered; the layer
     cannot tell RR's vectors from its normals (SpatialHub 3.1.2, capa/neural_motion.h). So: a history that stays where each
     pixel is, kept for most of each answer, and the edit put on as a smooth gain on RR's own noisy light */
  const bool guidedStill = entry && s.guided && !s.hasMotion && p->history;
  params.remote.guided = s.guided && entry ? 2u | (guidedStill ? 1u : 0u) : 0u;
  if (s.guided && entry) {
    p->guidedHolds++, p->guidedStill += guidedStill ? 1 : 0;
    if (!p->toldGuidedPath)
      p->toldGuidedPath = true,
      p->log("Ray Reconstruction's input, before it: what the network does to the light is kept as a gain from frame to frame (%s), held to "
             "what this frame's answer allows, and multiplies its noisy light: its denoiser sees its own noise on steady light, and "
             "nothing of the frames before",
             guidedStill ? "left where each pixel is: the layer gives no vectors for RR" : "carried by the game's vectors");
  }
  /* compare off: the line at the right edge with the edit on its left, which is the whole picture */
  params.split = p->compare ? p->split : 1.0f, params.side = p->compare && p->editRight ? 1.0f : 0.0f;
  params.white = s.format == VK_FORMAT_R16G16B16A16_SFLOAT || s.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || s.format == VK_FORMAT_R32G32B32A32_SFLOAT ? 2.0f : 1.0f;
  if (!entry) {
    p->vk.CmdUpdateBuffer(cb, w->params.buffer, 0, sizeof params, &params);
    sync(p, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kCompute, kReadWrite | VK_ACCESS_UNIFORM_READ_BIT);
    for (uint32_t q = 1; q + 1 < kStamps; q++) p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps + q);
    p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    p->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &w->set, 0, nullptr);
    p->vk.CmdDispatch(cb, (s.extent.width + 7) / 8, (s.extent.height + 7) / 8, 1);
  } else {
    /* the weights, the first time (and whatever a new size made): copies in this same command buffer, before anything reads them */
    if (p->net->flush(cb)) p->uploadHold = hold, p->uploadRan = false;
    params.autoMask = p->autoMask ? 1.0f : 0.0f;
    params.paperWhite = 1.0f / p->exposure, params.colorStrength = p->colorStrength;
    params.localTone = p->localTone, params.localStructure = p->localStructure, params.skinStructure = p->skinStructure;
    params.style = (float)p->style;
    params.motionScaleX = motionScale[0], params.motionScaleY = motionScale[1];
    params.cacheLow = p->cacheLow, params.cacheHigh = p->cacheHigh, params.cacheSlot = slot;
    /* one model's passes over the picture. `base`: whose histories (0 the chosen model's, kPasses the compare model's). With
       `keepOther` the other side of the line is left as the passes before wrote it */
    const auto runPasses = [&](nrnet::Entry *const *list, int base, bool keepOther, bool timed) {
      for (int k = 0; k < passes; k++) {
        nrnet::Entry *e = list[k];
        const bool cache = base == 0 && caching;
        NetSets *sets = netSetsFor(p, w, e, base + k, cache);   /* made above: found */
        /* (0.4.2) the side's crop of this pass's grid */
        const cmp::Crop &crop = crops[base == 0 ? 0 : 1][k];
        params.cropLo = (float)((double)crop.offset / grids[k]), params.cropSpan = (float)((double)crop.width / grids[k]);
        /* the history holds the previous frame's answer only if the previous evaluate was held here too, a moment ago */
        const bool follows = !sets->fresh && f->evaluate > sets->lastEvaluate && f->evaluate - sets->lastEvaluate <= 4 && t - sets->lastAt < 0.25 &&
                             sets->lastCrop == crop.offset;
        const bool useHistory = p->history && (s.hasMotion || guidedStill) && follows && !(f->flags & SHN_FRAME_RESET);
        /* (0.3.0) the edit cache: this pass carries its last edit instead of running the network, while the interval allows it,
           the history follows, and the last cache pass did not drop too much of the picture */
        const bool carry = cache && useHistory && !p->forceRun && sets->carried + 1 < p->modelInterval;
        const uint32_t turn = sets->turn;
        params.fullWidth = e->fullWidth, params.fullHeight = e->fullHeight, params.validWidth = e->width, params.validHeight = e->height;
        /* with a history the noise is new every frame, as the network's own runtime has it; without one every frame is a
           first frame, and the same noise each time keeps what the network invents still */
        params.seed = (p->history && (s.hasMotion || guidedStill)) || p->movingNoise ? (uint32_t)(hold * kPasses + (uint64_t)k) : (uint32_t)k;
        const auto own = [&](float mine, float first) { return k > 0 && mine != Plugin::kAsFirst ? mine : first; };
        params.intensity = own(p->passBase[k], p->intensity) * (k > 0 ? p->passIntensity[k] : 1.0f);
        params.localTone = own(p->passTone[k], p->localTone), params.localStructure = own(p->passStructure[k], p->localStructure);
        params.skinStructure = own(p->passSkin[k], p->skinStructure);
        params.style = (float)(k > 0 && p->passStyle[k] >= 0 ? p->passStyle[k] : p->style);
        /* the grade goes on the picture once: with the last pass */
        const bool last = k == passes - 1;
        params.gradeShadows = last ? p->gradeShadows : 0.0f, params.gradeContrast = last ? p->gradeContrast : 0.0f;
        params.gradeSaturation = last ? p->gradeSaturation : 0.0f, params.gradeWarmth = last ? p->gradeWarmth : 0.0f;
        const bool area = p->fovActive && p->later.area[k];   /* (0.4.7) this pass on the area (src/passes.h) */
        params.scaled = e->width != s.extent.width || e->height != s.extent.height || area || crop.width != grids[k] ? 1u : 0u;
        params.historyValid = useHistory ? 1u : 0u;
        params.blendScale = e->blendScale;
        params.keepOther = keepOther ? 1u : 0u;
        /* (0.4.0) the warp, and the one the history was written with: a moved centre keeps the history (nr_frame.glsl) */
        params.fov = fovea::Params{};
        /* (0.4.7) a later pass on the wide area: its own warp (src/passes.h) */
        const fovea::Zone zone = k > 0 && p->later.wide ? fovea::wideZone(p->fovZone, p->later.density) : p->fovZone;
        if (area) {
          params.fov.on = 1, params.fov.ratio = k > 0 && p->later.wide ? zone.ratio : p->fov.contour, params.fov.overlay = p->fov.overlay && k == passes - 1 ? 1u : 0u;   /* (0.4.7) once, on the last: an earlier pass's tint would be the next one's input */
          fovea::pack(zone, params.fov.now);
          if (sets->lastZone.on) params.fov.prevOn = 1, fovea::pack(sets->lastZone, params.fov.prev);
          if (k == 0 && base == 0) (useHistory ? p->fovHistoryKept : p->fovFresh)++;
        }
        sets->lastZone = area ? zone : fovea::Zone{};
        /* (0.4.1) the faces' tiles, in the first pass's field only */
        if (k == 0 && p->facesActive) {
          fovea::FaceHistory after;
          fovea::packFaces(p->faces, p->faceLayout, useHistory ? sets->lastFaces : fovea::FaceHistory{}, params.fov, after);
          sets->lastFaces = after;
        } else {
          sets->lastFaces = fovea::FaceHistory{};
        }
        if (k == 0 && base == 0) (useHistory ? p->historyHolds : p->freshHolds)++;
        if (k > 0) {
          /* the next pass reads what this one wrote */
          sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
          transfer(p, cb, w->out.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, w->in.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT,
                   s.extent, s.extent);
        } else if (base > 0) {
          /* the compare model starts again from the picture as it came; the first model's passes may have written over it */
          sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
          transfer(p, cb, f->color.image, layoutOf(f->color), f->color.format, w->in.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, s.extent,
                   s.extent);
        }
        p->vk.CmdUpdateBuffer(cb, w->params.buffer, 0, sizeof params, &params);
        if (carry && k == 0) p->vk.CmdFillBuffer(cb, p->counters.buffer, slot * 2 * sizeof(uint32_t), 2 * sizeof(uint32_t), 0);
        if (sets->fresh) {
          fresh(p, cb, sets->history[0].image), fresh(p, cb, sets->history[1].image);
          if (cache) fresh(p, cb, sets->proxy[0].image), fresh(p, cb, sets->proxy[1].image);
          sets->fresh = false;
        }
        sync(p, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kCompute, kReadWrite | VK_ACCESS_UNIFORM_READ_BIT);
        if (k == 0 && timed) p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps + 1);
        if (carry) {
          /* the last answer's edit, carried to this frame: the next frame's history too */
          p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->cachePipeline);
          p->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &sets->sets[turn][1], 0, nullptr);
          p->vk.CmdDispatch(cb, (e->width + 7) / 8, (e->height + 7) / 8, 1);
          sets->carried++;
          if (k == 0) p->slots[slot].cached = true, p->cachedHolds++;
        } else {
          p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->prePipeline);
          p->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &sets->sets[turn][0], 0, nullptr);
          p->vk.CmdDispatch(cb, (e->fullWidth + 7) / 8, (e->fullHeight + 7) / 8, 1);
          sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, kReadWrite);
          p->net->play(e, cb);
          sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, kReadWrite);
          /* the answer on the proxy, with the history: the next frame's history (and, with the cache, the proxy it stands on) */
          p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cache ? p->blendCachePipeline : p->blendPipeline);
          p->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &sets->sets[turn][1], 0, nullptr);
          p->vk.CmdDispatch(cb, (e->width + 7) / 8, (e->height + 7) / 8, 1);
          sets->carried = 0;
        }
        sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, kReadWrite);
        /* and back to the game's picture */
        p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->postPipeline);
        p->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &sets->sets[turn][2], 0, nullptr);
        p->vk.CmdDispatch(cb, (s.extent.width + 7) / 8, (s.extent.height + 7) / 8, 1);
        /* (0.4.0) where the picture moves, for the next frames' centre when no head steers it: one small dispatch, read on the host */
        if (k == 0 && base == 0 && p->fovActive && p->fov.follow != fovea::kMiddle && s.hasMotion) {
          p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->saliencyPipeline);
          p->vk.CmdDispatch(cb, (fovea::kCellsX + 7) / 8, (fovea::kCellsY + 7) / 8, 1);
          sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        }
        sets->turn = 1 - turn, sets->lastEvaluate = f->evaluate, sets->lastAt = t, sets->lastCrop = crop.offset;
        if (timed) p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps + 2 + (uint32_t)k);
      }
    };
    runPasses(entries, 0, false, true);
    if (caching) p->forceRun = false;
    /* what the cache pass counted is read on the host once the card has run this */
    if (p->slots[slot].cached) {
      sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT);
      const VkBufferCopy r{slot * 2 * sizeof(uint32_t), slot * 2 * sizeof(uint32_t), 2 * sizeof(uint32_t)};
      p->vk.CmdCopyBuffer(cb, p->counters.buffer, p->countersHost.buffer, 1, &r);
      sync(p, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    }
    bool againstAll = comparing;
    for (int k = 0; k < passes; k++) againstAll = againstAll && against[k];
    if (againstAll) {
      /* (0.3.0) the compare model on the other side of the line, from the picture as it came, over what the first left there */
      const float side = params.side;
      params.side = 1.0f - side;
      /* (0.5.9) with the page's own look, passes and grade, so that only the model differs */
      runPasses(against, kPasses, true, false);
      params.side = side;
    }
    for (int k = passes; k < kPasses; k++) p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps + 2 + (uint32_t)k);
  }
  sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  /* back over the game's colour, in place */
  transfer(p, cb, w->out.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, f->color.image, layoutOf(f->color), f->color.format, s.extent, s.extent);
  if (dump) {
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {s.extent.width, s.extent.height, 1};
    p->vk.CmdCopyImageToBuffer(cb, w->in.image, VK_IMAGE_LAYOUT_GENERAL, dump->in.buffer, 1, &r);
    p->vk.CmdCopyImageToBuffer(cb, w->out.image, VK_IMAGE_LAYOUT_GENERAL, dump->out.buffer, 1, &r);
    if (dump->hasMotion) p->vk.CmdCopyImageToBuffer(cb, w->motion.image, VK_IMAGE_LAYOUT_GENERAL, dump->motion.buffer, 1, &r);
  }
  /* and what comes next, the upscaler's kernels first, sees it */
  sync(p, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kAll, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
  p->vk.CmdWriteTimestamp(cb, kDone, p->queries, slot * kStamps + kStamps - 1);
  p->held[si]++;
  return SHN_RECORD_DONE | SHN_RECORD_COMPUTE_STATE;
}

void writeDump(Plugin *p, Dump &d) {
  char base[600];
  snprintf(base, sizeof base, "%s/neural-%d-%s-%llu", p->dumpDir.c_str(), (int)getpid(), d.stage == SHN_STAGE_AFTER_UPSCALER ? "after" : "before",
           (unsigned long long)d.hold);
  const size_t bytes = (size_t)d.extent.width * d.extent.height * 8;
  bool ok = true;
  for (int k = 0; k < 3; k++) {
    if (k == 2 && !d.hasMotion) break;
    const std::string path = std::string(base) + (k == 2 ? "-motion.rg16f" : k ? "-out.rgba16f" : "-in.rgba16f");
    FILE *f = fopen(path.c_str(), "wb");
    const size_t n = k == 2 ? bytes / 2 : bytes;
    ok = ok && f && fwrite(k == 2 ? d.motion.mapped : k ? d.out.mapped : d.in.mapped, 1, n, f) == n;
    if (f) fclose(f);
  }
  if (FILE *f = fopen((std::string(base) + ".json").c_str(), "w")) {
    fprintf(f, "{\"format\": \"spatialhub-neural-dump\", \"version\": 1, \"stage\": \"%s\", \"hold\": %llu, \"width\": %u, \"height\": %u, "
               "\"game_format\": %d, \"motion\": %s, \"motion_scale\": [%g, %g], \"files\": {\"in\": \"in.rgba16f\", \"out\": \"out.rgba16f\"}}\n",
            d.stage == SHN_STAGE_AFTER_UPSCALER ? "after" : "before", (unsigned long long)d.hold, d.extent.width, d.extent.height, (int)d.format,
            d.hasMotion ? "true" : "false", (double)d.motionScale[0], (double)d.motionScale[1]);
    fclose(f);
  }
  p->dumpsWritten++;
  p->log("dump of hold %llu %s the upscaler (%ux%u): %s-{in,out}.rgba16f%s", (unsigned long long)d.hold, d.stage == SHN_STAGE_AFTER_UPSCALER ? "after" : "before",
         d.extent.width, d.extent.height, base, ok ? "" : " (INCOMPLETE: could not write)");
}

/* what runs now, for SpatialHub's menu and for whoever switches renderers while the game runs: a small file of
   `key = value` lines in the layer's folder, written whole and renamed into place, once a second. `holding` is the word
   that matters for a switch: 1 while this plugin edits the game's frames, 0 when it has stopped */
void writeStatus(Plugin *p, bool closing) {
  const bool holding = !closing && p->wasHolding;
  /* (0.5.10) whether the layer still hands this plugin frames: SpatialHub's Smoke can switch the hook off in a game, and
     then nothing here changes any more. Without this, the foveation's word stayed «waiting» and network_ms frozen, which
     read as a stalled build (Raji, 7 Dec 2026) */
  const double sinceHold = p->lastRecordedAt > 0.0 ? now() - p->lastRecordedAt : -1.0;
  const bool recent = sinceHold >= 0.0 && sinceHold < 1.5;
  char path[600], tmp[620];
  snprintf(path, sizeof path, "%s/neural-status-%d", p->stateDir.c_str(), (int)getpid());
  snprintf(tmp, sizeof tmp, "%s.tmp", path);
  FILE *f = fopen(tmp, "w");
  if (!f) return;
  std::string net = "off", why;
  if (p->network) {
    if (!p->netOff.empty()) net = "unavailable", why = p->netOff;
    else if (!p->net) net = "idle";
    else if (p->net->busy()) net = "loading";
    else if (p->net->failed()) net = "failed", why = p->net->failure();
    else net = "ready";
  }
  /* (0.4.2) what the compare line divides: the chosen model's side and both crops' widths (0: whole) */
  fprintf(f, "last_hold_s = %.1f\nfoveated_bridged = %ld\n", sinceHold, p->fovBridged);
  /* (0.5.11) whether the layer gives the upscaler's motion vectors: without them no history and no edit cache */
  fprintf(f, "motion = %s\n", p->motionGiven < 0 ? "unknown" : p->motionGiven ? "given" : "none");
  fprintf(f, "compare_side = %s\ncompare_swap = %d\ncompare_widths = %u %u\n", p->editRight ? "right" : "left", p->compareSwap ? 1 : 0, p->compareWidths[0],
          p->compareWidths[1]);
  fprintf(f, "pid = %d\napp = %s\ndevice = %s\nversion = " SHN_VERSION_TEXT "\nclosing = %d\nenabled = %d\nholding = %d\npass = %s\nnetwork = %s\nreason = %s\n"
             "network_size = %ux%u\nnetwork_ms = %.3f\nhold_ms = %.3f\nheld = %ld\nran = %ld\nskipped = %ld\nplacement = %s\nplacement_now = %s\n"
             "placement_reason = %s\nhistory = %d\npasses = %d\npass_ms = %.3f,%.3f,%.3f\nmodel_resolution = %.3f\n"
             "model = %s\ncompare_model = %s\nmodel_reason = %s\nmodel_interval = %d\ncached = %ld\ncache_ms = %.3f\ncache_dropped = %.3f\n"
             "foveated = %s\nfoveated_follow = %s\nfoveated_size = %s\nfoveated_share = %.3f\nfoveated_uniform_size = %ux%u\nfoveated_center = %.3f %.3f\nfoveated_head = %s\n"
             "foveated_moves = %ld\nfoveated_history_kept = %ld\nfoveated_history_fresh = %ld\nfps = %.1f\n",
          (int)getpid(), p->appId.c_str(), p->deviceName.c_str(), closing ? 1 : 0, p->enabled ? 1 : 0, holding ? 1 : 0, p->network ? "network" : "test", net.c_str(),
          why.c_str(), p->netSize[0], p->netSize[1], p->netLast, p->lastStage ? p->gpuLast[1] : p->gpuLast[0], p->held[0] + p->held[1],
          p->ran[0] + p->ran[1], p->netSkipped, p->autoPlacement ? "auto" : "fixed", p->lastStage ? "after" : "before",
          p->autoPlacement && p->actingAfter ? p->beforeWhy.c_str() : "", p->history ? 1 : 0, p->network ? p->passes : 0, p->passLast[0], p->passLast[1],
          p->passLast[2], (double)p->modelResolution, p->model.c_str(), p->compareModel.c_str(), p->modelOff.c_str(), p->modelInterval, p->cachedHolds,
          p->cacheLast, p->droppedLast, !p->fov.on ? "off" : !recent ? "no-holds" : p->fovActive ? "on" : p->fovStoodDown ? "standing-down" : p->fovBridging ? "building" : "waiting", fovea::kFollowNames[p->fov.follow],
          fovea::kSizeNames[p->fov.size], (double)p->fovShare, p->fovUniform[0], p->fovUniform[1], (double)p->fovZone.x.c, (double)p->fovZone.y.c,
          p->steer.kind == 3 ? "motion" : p->steer.kind == 2 ? "direction" : p->steer.kind == 1 ? "position" : "middle", p->steer.moves, p->fovHistoryKept, p->fovFresh, p->fps);
  fovea::writeFaces(f, p->fov.faces, p->facesActive, p->faces, p->fovActive ? &p->fovZone : nullptr, &p->steer);
  /* (0.5.0) the other card (src/offload.h): the mode chosen, where the network is now and why, the cards and their links
     (bytes a second each way, measured or by PCIe's arithmetic), Automatic's estimate, and what the round trip measures */
  const remote::Numbers &rn = p->remoteNumbers;
  const offload::Estimate &est = p->decision.est;
  const char *phases[] = {"measuring", "trying", "kept-game", "kept-other"};
  /* (0.5.4) the watchdog: stepping aside now (1/0), times it did, holds it let go by, and why the last time */
  fprintf(f, "watchdog = %d\nwatchdog_times = %ld\nwatchdog_holds = %ld\nwatchdog_reason = %s\n", p->asideStalled ? 1 : 0, p->asideTimes, p->asideHolds,
          p->asideWhy.c_str());
  fprintf(f, "offload = %s\noffload_now = %s\noffload_reason = %s\noffload_auto = %s\noffload_card = %s\noffload_card_pci = %s\noffload_card_off = %s\n"
             "offload_home_pci = %s\noffload_links = %d %d %.0f %.0f %d · %d %d %.0f %.0f %d\n"
             "offload_estimate = %.2f %.2f %.3f %.3f %.3f %d %.3f\noffload_field = %ux%u\n"
             "offload_measured = %.3f %.3f %.3f %.3f %.3f %.3f\noffload_answers = %ld %ld %ld %ld\noffload_landed = %.3f %u %u %u %u %u %u\n",
          offload::kModeNames[p->offloadMode], p->offloadNow.c_str(), p->offloadWhy.c_str(), p->offloadMode == offload::kAuto ? phases[p->autoPhase] : "",
          p->remote ? p->remote->name().c_str() : "", p->remote ? p->remote->pci().c_str() : "", p->remoteOff.c_str(), p->pci.c_str(), p->homeLink.gen,
          p->homeLink.width, p->homeLink.down, p->homeLink.up, p->homeLink.measured ? 1 : 0, p->otherLink.gen, p->otherLink.width, p->otherLink.down,
          p->otherLink.up, p->otherLink.measured ? 1 : 0, est.outMb, est.backMb, est.homeMs, est.remoteMs, est.latencyMs, est.lagHolds, est.linkShare,
          p->tripSize[0], p->tripSize[1], p->tripApplyMs, p->tripSendMs, rn.inMs, rn.netMs, rn.outMs, rn.latencyMs, rn.done, rn.skipped + rn.loading, rn.torn,
          p->tripHolds, p->landedShare, p->lagShare[0], p->lagShare[1], p->lagShare[2], p->lagShare[3], p->lagShare[4], p->lagShare[5]);
  fclose(f);
  rename(tmp, path);
}

/* which holds the card has run: all of their timestamps are there. From present() and (0.5.4) from record() too, so the
   watchdog sees the card's progress even when the game's presents stop */
void readSlots(Plugin *p, double t) {
  for (uint32_t i = 0; i < kSlots; i++) {
    Plugin::Slot &s = p->slots[i];
    if (!s.pending) continue;
    uint64_t v[kStamps * 2] = {};
    const VkResult r = p->vk.GetQueryPoolResults(p->dev, p->queries, i * kStamps, kStamps, sizeof v, v, 16, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    bool all = r == VK_SUCCESS;
    for (uint32_t q = 0; q < kStamps; q++) all = all && v[q * 2 + 1];
    /* the queries are reset inside the hold's own command buffer: before the card gets to it they are still the ones of the
       hold that had this slot 64 holds ago, all available. Taking those for this hold's wrote its dump before the card had
       copied the pictures out (MEASURED in Raji: the «in» file black in its upper part) and gave it that hold's times */
    if (!all || v[0] == p->slotStamp[i]) continue;
    p->slotStamp[i] = v[0];
    s.pending = false;
    const double ms = (double)(v[(kStamps - 1) * 2] - v[0]) * p->nsPerTick * 1e-6;
    p->ran[s.stage]++;
    p->lastRanAt = t, p->lastStage = s.stage;
    p->gpuSum[s.stage] += ms, p->gpuN[s.stage]++, p->gpuMax[s.stage] = std::max(p->gpuMax[s.stage], ms);
    p->gpuLast[s.stage] = ms;
    const auto stamp = [&](uint32_t q) { return (double)v[q * 2] * p->nsPerTick * 1e-6; };
    if (s.trip) {
      /* (0.5.0) a round-trip hold: the landing, the carry and the picture; then the send */
      p->tripApplySum += stamp(2) - stamp(1), p->tripSendSum += stamp(3) - stamp(2), p->tripN++;
      const uint32_t *counted = (const uint32_t *)p->countersHost.mapped + i * 2;
      p->droppedLast = counted[1] ? (double)counted[0] / (double)counted[1] : 0.0;
    } else if (s.network && s.cached) {
      /* (0.3.0) a hold that carried the edit: what it took, and how much of the picture it had to drop. Many dropped pixels
         (a cut, a fast turn) and the next hold runs the network */
      const double cached = (double)(v[(1 + kPasses) * 2] - v[2]) * p->nsPerTick * 1e-6;
      p->cacheSum += cached, p->cacheN++, p->cacheLast = cached;
      const uint32_t *counted = (const uint32_t *)p->countersHost.mapped + i * 2;
      p->droppedLast = counted[1] ? (double)counted[0] / (double)counted[1] : 0.0;
      p->droppedSum += p->droppedLast;
      if (p->droppedLast > p->cacheDropLimit) p->forceRun = true, p->cacheRefused++;
    } else if (s.network) {
      /* each pass with its two small passes around it; the network is nearly all of it */
      const double net = (double)(v[(1 + kPasses) * 2] - v[2]) * p->nsPerTick * 1e-6;
      for (int k = 0; k < kPasses; k++) p->passLast[k] = (double)(v[(2 + k) * 2] - v[(1 + k) * 2]) * p->nsPerTick * 1e-6;
      p->netSum += net, p->netN++, p->netMax = std::max(p->netMax, net), p->netMin = std::min(p->netMin, net), p->netLast = net;
      if (p->autoPhase == Plugin::kMeasure && s.hold != p->uploadHold) p->gameNetSum += net, p->gameNetN++;   /* (0.5.0) Automatic */
      p->netRan++;
      /* the hold that carried the weights is not a frame's cost */
      if (s.hold != p->uploadHold) p->netAllSum += net, p->netAllN++;
    }
    if (p->uploadHold && s.hold == p->uploadHold) p->uploadRan = true, p->uploadHold = 0;
    for (Dump &d : p->dumps)
      if (d.pending && d.slot == i && d.hold == s.hold) {
        writeDump(p, d);
        d.pending = false;   /* its buffers are freed with the next dump, or at the end */
      }
  }
}

void present(void *self, uint64_t frame) {
  Plugin *p = (Plugin *)self;
  p->frame = frame;
  const double t = now();
  /* (0.4.0) the game's frames a second, over the last two seconds: what the foveation's saving is worth */
  p->presents++;
  p->phasePresents++;   /* (0.5.0) Automatic's own count */
  if (t - p->presentsSince >= 2.0) {
    if (p->presentsSince > 0.0) p->fps = (double)p->presents / (t - p->presentsSince);
    p->presents = 0, p->presentsSince = t;
  }
  readSlots(p, t);
  /* «holding»: this plugin has work in a command buffer that has not run, or recorded some a moment ago. Whoever switches
     renderers while the game runs waits for this to be 0 before the other one is switched on */
  bool pending = false;
  for (uint32_t i = 0; i < kSlots; i++) pending = pending || p->slots[i].pending;
  const bool holding = p->enabled && (pending || t - p->lastRecordedAt < 0.12);
  /* (0.5.0) the game's card's network, out of use: it goes once no hold that may use it is waiting to run */
  if (p->netRetired && !pending && t - p->retiredAt > 0.1) {
    p->netRetired.reset();
    /* (0.5.4) and the sets made for its entries: they name its buffers, which are gone */
    for (auto &wk : p->works) {
      for (NetSets &n : wk->netSets) {
        if (n.pool) p->vk.DestroyDescriptorPool(p->dev, n.pool, nullptr);
        freeImage(p, &n.history[0]), freeImage(p, &n.history[1]);
        freeImage(p, &n.proxy[0]), freeImage(p, &n.proxy[1]);
      }
      wk->netSets.clear();
    }
    p->log("offload: the game's card's network is gone; the other card's starts");
  }
  const bool flipped = holding != p->wasHolding;
  p->wasHolding = holding;
  if (p->net) {
    p->net->present(frame, p->uploadRan);
    p->uploadRan = false;
    if (const uint32_t waits = p->net->chainTimeouts(); waits && p->chain) {
      /* a chained wait gave up (the kernels' own watchdog): that frame was wrong. Not again in this game */
      p->chain = false;
      p->log("%u chained wait(s) of the network timed out: that frame was wrong · back to a barrier between launches", waits);
    }
  }
  for (Dump &d : p->dumps)
    if (d.pending && t - d.at > 10.0) {
      d.pending = false;
      p->log("the dump of hold %llu was dropped: its command buffer did not run within 10 s", (unsigned long long)d.hold);
    }
  if (t - p->statusWritten >= 1.0) {
    /* (0.5.0) a second of the round trip: the other card's numbers, this card's, and how old what landed was */
    if (p->remote) {
      p->remoteNumbers = p->remote->take();
      if (p->remoteNumbers.done) p->otherNetMs = p->remoteNumbers.netMs;
      if (p->onRemote) p->netLast = p->remoteNumbers.netMs;
      if (p->remoteNumbers.upRate > 0.0) p->otherLink.up = p->remoteNumbers.upRate, p->otherLink.measured = true;
      if (p->remoteNumbers.downRate > 0.0) p->otherLink.down = p->remoteNumbers.downRate, p->otherLink.measured = true;
    }
    if (p->tripN) {
      p->tripApplyMs = p->tripApplySum / (double)p->tripN, p->tripSendMs = p->tripSendSum / (double)p->tripN;
      const double pixels = (double)p->tripSize[0] * p->tripSize[1];
      if (p->tripSendMs > 0.0) p->homeLink.down = pixels * offload::kBytesOut / (p->tripSendMs * 1e-3), p->homeLink.measured = true;
      p->tripApplySum = p->tripSendSum = 0.0, p->tripN = 0;
    }
    uint32_t seen[6] = {}, total = 0;
    for (auto &w : p->works)
      for (auto &tr : w->trips) {
        const remote::State *st = (const remote::State *)tr->state.mapped;
        for (int k = 0; k < 6; k++) {
          const uint32_t now_ = __atomic_load_n(&st->lagCounts[k], __ATOMIC_ACQUIRE);
          seen[k] += now_ - tr->lagSeen[k], tr->lagSeen[k] = now_;
        }
      }
    for (int k = 0; k < 6; k++) total += seen[k];
    if (total) {
      for (int k = 0; k < 6; k++) p->lagShare[k] = (uint32_t)(1000.0 * seen[k] / total);
      p->landedShare = 1.0 - (double)seen[0] / total;
    } else if (!p->onRemote) {
      p->landedShare = 0.0;
      for (int k = 0; k < 6; k++) p->lagShare[k] = 0;
    }
  }
  if (flipped || t - p->statusWritten >= 1.0) p->statusWritten = t, writeStatus(p, false);
  if (t - p->dumpLooked >= 1.0) {
    p->dumpLooked = t;
    const std::string trigger = p->stateDir + "/neural-dump";
    if (access(trigger.c_str(), F_OK) == 0) {
      /* the file may say how many holds in a row (for looking at two frames that follow each other) */
      int count = 1;
      if (FILE *f = fopen(trigger.c_str(), "r")) {
        if (fscanf(f, "%d", &count) != 1) count = 1;
        fclose(f);
      }
      count = std::max(1, std::min(kDumps, count));
      unlink(trigger.c_str());
      p->dumpArmed[0] = p->dumpArmed[1] = count;
      p->log("dump asked for (%s): the next %d hold(s) of each stage", trigger.c_str(), count);
    }
    /* what no frame has used for a long while (another render size) goes; never anything a command buffer may still use */
    for (auto &wk : p->works)
      for (size_t k = 0; k < wk->trips.size();) {
        Trip *tr = wk->trips[k].get();
        if (tr->usedFrame && frame > tr->usedFrame + 600 && t - tr->usedAt > 5.0) {
          freeTrip(p, tr);
          wk->trips.erase(wk->trips.begin() + (long)k);
        } else {
          k++;
        }
      }
    for (size_t i = 0; i < p->works.size();) {
      Work *w = p->works[i].get();
      if (w->usedFrame && frame > w->usedFrame + 600 && t - w->usedAt > 5.0) {
        freeWork(p, w);
        p->works.erase(p->works.begin() + (long)i);
      } else {
        i++;
      }
    }
  }
}

int status(void *self, char *out, size_t size) {
  Plugin *p = (Plugin *)self;
  char net[700] = "network: off (the test pass)";
  if (p->network) {
    if (!p->netOff.empty()) snprintf(net, sizeof net, "network: unavailable (%s)", p->netOff.c_str());
    else if (!p->net) snprintf(net, sizeof net, "network: not asked for yet");
    else if (p->net->failed()) snprintf(net, sizeof net, "network: failed (%s)", p->net->failure().c_str());
    else
      snprintf(net, sizeof net,
               "network: %s · ran in %ld holds, on the GPU mean %.2f ms, min %.2f, max %.2f · with its history %ld, without %ld · untouched while not ready %ld%s%s",
               p->net->said().c_str(), p->netN, p->netN ? p->netSum / (double)p->netN : 0.0, p->netN ? p->netMin : 0.0, p->netMax, p->historyHolds, p->freshHolds,
               p->netSkipped, p->autoPlacement ? (p->actingAfter ? " · placement auto: AFTER the upscaler: " : " · placement auto: before the upscaler") : "",
               p->autoPlacement && p->actingAfter ? p->beforeWhy.c_str() : "");
  p->historyHolds = p->freshHolds = 0;
    if (p->guidedHolds) {
      const size_t used = std::strlen(net);
      snprintf(net + used, sizeof net - used, " · Ray Reconstruction's input %ld (its history without the game's vectors %ld)", p->guidedHolds, p->guidedStill);
      p->guidedHolds = p->guidedStill = 0;
    }
    if (p->cacheN) {
      const size_t used = std::strlen(net);
      snprintf(net + used, sizeof net - used, " · edit cache: %ld holds carried, mean %.2f ms, %.1f %% of the picture dropped, the network forced %ld times", p->cacheN,
               p->cacheSum / (double)p->cacheN, 100.0 * p->droppedSum / (double)p->cacheN, p->cacheRefused);
      p->cacheSum = 0.0, p->cacheN = 0, p->droppedSum = 0.0, p->cacheRefused = 0;
    }
  }
  const int n = snprintf(out, size,
                         "plugin: held before %ld (the card ran %ld; hold on the GPU mean %.3f ms, max %.3f ms), after %ld (ran %ld; mean %.3f ms, max %.3f ms) · "
                         "lost %ld · refused %ld · dumps %d · %s",
                         p->held[0], p->ran[0], p->gpuN[0] ? p->gpuSum[0] / (double)p->gpuN[0] : 0.0, p->gpuMax[0], p->held[1], p->ran[1],
                         p->gpuN[1] ? p->gpuSum[1] / (double)p->gpuN[1] : 0.0, p->gpuMax[1], p->lost, p->refused, p->dumpsWritten, net);
  for (int k = 0; k < 2; k++) p->gpuSum[k] = 0.0, p->gpuN[k] = 0, p->gpuMax[k] = 0.0;
  p->netSum = 0.0, p->netN = 0, p->netMax = 0.0, p->netMin = 1e9;
  return n;
}

const ShnPlugin kPlugin = {sizeof(ShnPlugin), SHN_ABI_VERSION, "SpatialHub Neural", SHN_VERSION_TEXT, queryDevice, create, destroy, configure, record, present, status};

}  // namespace

extern "C" __attribute__((visibility("default"))) const ShnPlugin *shn_plugin_entry(uint32_t host_abi) {
  if (host_abi == SHN_ABI_VERSION) return &kPlugin;
  /* the layer logs the refusal too; this line is for a host that does not */
  std::fprintf(stderr, "[spatialhub-neural] this SpatialHub speaks plugin interface %u and this plugin %u: not loaded (it needs SpatialHub 2.7.5 or newer)\n",
               host_abi, SHN_ABI_VERSION);
  return nullptr;
}
