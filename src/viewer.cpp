/* viewer.cpp — SpatialHub Neural's viewer module: the network on the FINISHED frame, inside SpatialHub's viewer
   (include/spatialhub/neural_viewer.h). `viewer.so` in the plugin's folder, next to the layer's `layer.so`.

   The layer's module (plugin.cpp) holds a game's frame at its upscaler. This one gets what the viewer has captured: the
   desktop (Full 3D), a video, or a game's window, whatever drew it. Once per source frame the viewer hands over a command
   buffer of its own and the frame's images, and this file records, into that command buffer:
       the captured colour  → `in`   (ours, RGBA16F; a blit, which converts the capture's 8 bits)
       the flow, the depth  → images of ours (a copy and a blit)
       the network          in → `out`: nr_pre, the graph's tape, nr_blend, nr_post, as in a game (docs/DESIGN.md, 13)
       `out`                → the viewer's own image, which it then shows, weaves and hands to its frame generation
   The viewer's images are only touched with transfer commands, as a game's are.

   WHAT DIFFERS FROM A GAME'S FRAME, and why this is a module of its own and not a mode of the other:
     - the device is the viewer's, made with what the network needs because this module asked for it (query_device), and
       the command buffer is one the viewer submits on its own queue: nothing of a game's state to keep or put back;
     - an SDR capture is display-referred: it is its own proxy. No exposure, no shoulder, and no tone to carry back
       (SHN_VIEWER in shaders/nr_frame.glsl). An HDR capture goes through the proxy a game's frame goes through;
     - there are no motion vectors and no jitter. The history is carried by the viewer's optical flow (Weft's) when it
       hands one over; with `history = still` and no flow it is read where the pixel is, which is right for whatever
       does not move (a desktop); else the network runs without one. A single-frame model never gets one;
     - the settings are the content's own: [desktop], [video], [viewer] (neural_viewer.h). Nothing of a game's section;
     - the compare line comes with each frame (the viewer's preview line), not from the settings.

   (0.3.1) UP TO THREE PASSES, as the layer's module has them (`passes`, `pass2_scale`, `pass2_intensity`, `pass2_preset`,
   `pass2_style`, `pass2_local_tone`…, and the same for pass 3): the network again on its own answer. Each pass at a size of
   its own (0: the first's), with a history of its own, reading what the pass before it wrote (`out` copied back to `in`);
   the grade only with the last. The edit cache acts on the whole chain: on a frame every pass runs the network, or every
   pass carries its own last edit along the flow; never some of each. The compare line holds: on its other side each pass
   writes back what it read, which is the picture as it came.

   NEVER TWICE ON ONE PICTURE: when a renderer inside the game is acting (this plugin's layer module, or Neural Forge), the
   viewer says so with an `aside = <reason>` line after the settings and this module records nothing until the line goes.
   The decision is the viewer's (it sees the game's status); this file obeys it and says it in its status file.

   The status file, for SpatialHub's menu: <state>/neural-viewer-status-<pid>, `key = value` lines, written once a second
   and whenever what it says changes.

   (0.5.6) WHEN A RECORD HAS RUN. The viewer submits the command buffer and never says when it ran, so the record ends with
   a small fill of its own number into host-visible memory (`marks`); `tick` reads it. Until 0.5.4 the timestamps' availability
   said it, and that was wrong: a slot's stamps from sixteen records before were still there, available, until the card got
   to the new record's reset. A record was taken as run right after it was recorded, and what it used was freed under it:
   MEASURED on 7 Dec 2026, a video with the compare on, the model changed in the panel twice: at 07:48:32 the weights' staging
   freed 5 ms after the frame that copies from it was handed over (Xid 31, a copy engine reading an unmapped page), at
   07:49:35 the old model's buffers freed while a frame still used them (Xid 13, MMU faults on every SM). Both lost the device.

   CHANGING THE MODEL. One network holds every model (the compare already had two): the one asked for is read and built on
   the loader's thread while the frames go on with the model they had, its weights go out a part with each frame, and the
   frames change to it once it is all on the card. The model left behind goes once the card has run the last frame that used
   it. Nothing waits on the viewer's queue and nothing is freed under a frame. */
#include "spatialhub/neural_viewer.h"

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

#include "compare.h"   /* (0.4.2) two models side by side */
#include "fovea.h"                  /* (0.4.0) foveation steered by the head */
#include "near_contrast.h"
#include "fov_contrast_viewer_spv.h"
#include "passes.h"                 /* (0.4.7) where each pass runs while the area is on */
#include "nr/network.h"
#include "offload.h"   /* (0.5.0) the network on the other card */
#include "remote.h"
#include "nr_blend_viewer_spv.h"   /* generated from shaders/nr_blend.comp with SHN_VIEWER */
#include "nr_blend_cache_viewer_spv.h"   /* the same with SHN_CACHE */
#include "nr_cache_viewer_spv.h"   /* generated from shaders/nr_cache.comp with SHN_VIEWER */
#include "nr_post_viewer_spv.h"    /* generated from shaders/nr_post.comp with SHN_VIEWER */
#include "nr_pre_viewer_spv.h"     /* generated from shaders/nr_pre.comp with SHN_VIEWER */
#include "fov_saliency_viewer_spv.h"   /* generated from shaders/fov_saliency.comp with SHN_VIEWER */
#include "presets.h"

#ifndef SHN_VERSION_TEXT
#define SHN_VERSION_TEXT "unknown"
#endif

namespace {

double now() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

#define SHV_FUNCTIONS(F) \
  F(CreateImage) F(DestroyImage) F(GetImageMemoryRequirements) F(BindImageMemory) F(CreateImageView) F(DestroyImageView) \
  F(CreateBuffer) F(DestroyBuffer) F(GetBufferMemoryRequirements) F(BindBufferMemory) F(AllocateMemory) F(FreeMemory) \
  F(CreateSampler) F(DestroySampler) F(CreateShaderModule) F(DestroyShaderModule) F(CreateDescriptorSetLayout) \
  F(DestroyDescriptorSetLayout) F(CreatePipelineLayout) F(DestroyPipelineLayout) F(CreateComputePipelines) F(DestroyPipeline) \
  F(CreateDescriptorPool) F(DestroyDescriptorPool) F(AllocateDescriptorSets) F(UpdateDescriptorSets) F(CreateQueryPool) \
  F(DestroyQueryPool) F(GetQueryPoolResults) F(CmdPipelineBarrier) F(CmdCopyImage) F(CmdBlitImage) F(CmdUpdateBuffer) \
  F(CmdBindPipeline) F(CmdBindDescriptorSets) F(CmdDispatch) F(CmdResetQueryPool) F(CmdWriteTimestamp) F(CmdFillBuffer) F(CmdCopyBuffer) \
  F(MapMemory) F(CmdCopyImageToBuffer)

struct Vk {
#define F(name) PFN_vk##name name = nullptr;
  SHV_FUNCTIONS(F)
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
};

/* the passes' parameters, as shaders/nr_frame.glsl reads them with SHN_VIEWER (std140) */
struct Params {
  int32_t size[2];
  int32_t depthSize[2];
  int32_t stage, depthMode, hasMotion, debug;
  float strength, split, white, side;
  uint32_t fullWidth, fullHeight, validWidth, validHeight;
  uint32_t seed;
  float autoMask, paperWhite, colorStrength;
  float intensity, localTone, localStructure, skinStructure;
  float style;
  uint32_t scaled, historyValid;
  float blendScale, motionScaleX, motionScaleY;
  float gradeShadows, gradeContrast, gradeSaturation, gradeWarmth;   /* the grade after the style's (nr_post.comp); all zero: none */
  float motionLanes, displayReferred;
  float farMask, farSoft, hasDepth, stillHistory;
  uint32_t keepOther;                     /* (0.3.0) nr_post.comp leaves the other side of the line as it is: (0.4.2) the other side's model is there */
  float cacheLow, cacheHigh;              /* (0.3.0) the edit cache's test (nr_cache.comp) */
  uint32_t cacheSlot;
  float cropLo, cropSpan;                 /* (0.4.2) the compare's crop of the grid (src/compare.h); 0 and 1: all of it */
  fovea::Params fov;                      /* (0.4.0) the foveation's warp, this frame's and the previous one's (src/fovea.h) */
  remote::Params remote;                  /* (0.5.0) the offload to the other card (src/remote.h) */
  nearfield::Mask nearRows, prevNearRows;
  uint32_t contrastLimit;
};
static_assert(offsetof(Params, contrastLimit) == offsetof(Params, prevNearRows) + sizeof(nearfield::Mask));

enum History { kNoHistory = 0, kFlowHistory = 1, kStillHistory = 2 };
constexpr int kPasses = 3;   /* (0.3.1) the network at most this many times on one frame */
const char *const kContentNames[SHV_CONTENT_COUNT] = {"desktop", "video", "game"};

/* one kind of content's settings (configure) */
struct Settings {
  bool enabled = false;
  int strengthPreset = presets::kReference, style = 0;
  float intensity = 1.0f, localTone = 1.0f, localStructure = 1.0f, skinStructure = -1.0f;
  /* (0.3.0) half the picture by default: a 4K frame at full size took 28 ms on the RTX 4090 (docs/DESIGN.md, 14.10) */
  float modelResolution = 0.5f, exposure = 1.0f, colorStrength = 1.0f;
  /* (0.3.0) the edit cache: the network on one frame of N, its edit carried along the viewer's flow in between (nr_cache.comp) */
  int modelInterval = 1;
  float cacheLow = 0.03f, cacheHigh = 0.10f, cacheDropLimit = 0.20f;
  float gradeShadows = 0.0f, gradeContrast = 0.0f, gradeSaturation = 0.0f, gradeWarmth = 0.0f;   /* as the layer's module: -1..1, 0 none */
  int history = kFlowHistory;
  bool autoMask = true, movingNoise = false, chain = false;
  float farMask = 0.0f, farSoft = 0.05f;
  /* (0.3.1) the network again on its own answer, up to three times, as the layer's module: a later pass at a size of its own
     (0: the first's) and a strength multiplier; its own look where it says one (passN_preset, passN_style, passN_local_tone…),
     else the first pass's. kAsFirst: not said */
  int passes = 1;
  float passFeedback = 1.0f;
  float passScale[kPasses] = {0, 0, 0}, passIntensity[kPasses] = {1, 1, 1};
  static constexpr float kAsFirst = -100.0f;
  float passBase[kPasses] = {kAsFirst, kAsFirst, kAsFirst}, passTone[kPasses] = {kAsFirst, kAsFirst, kAsFirst},
        passStructure[kPasses] = {kAsFirst, kAsFirst, kAsFirst}, passSkin[kPasses] = {kAsFirst, kAsFirst, kAsFirst};
  int passStyle[kPasses] = {-1, -1, -1};
  passes::Options later;   /* (0.4.7) where each pass runs while the area is on (src/passes.h) */
  std::string model = "official";
  std::string training, modelOff;   /* (0.5.6) how that model was trained (nrnet::Where), and why it cannot run (empty: it can) */
  /* (0.4.2) two models on the preview's line (compare.h): the other side's model, the sides swapped; how that model was trained,
     and why it cannot run (empty: it can). (0.5.9) Both sides wear the page's look */
  std::string compareModel, compareTraining, compareOff;
  bool compareSwap = false, compareCrop = true;   /* compareCrop: `compare_crop = 0` runs both on the whole grid (to measure) */
  fovea::Options fov{.follow = fovea::kDepth};
  bool contrast = false;
  std::string aside;   /* the viewer's own line: why it stands aside; empty when it does not */
};

/* what one shape of frame works with: made when a frame of that shape first comes */
struct Shape {
  VkFormat format = VK_FORMAT_UNDEFINED, outFormat = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{}, flowExtent{}, depthExtent{};
  VkFormat flowFormat = VK_FORMAT_UNDEFINED;
  bool same(const Shape &o) const {
    return format == o.format && outFormat == o.outFormat && extent.width == o.extent.width && extent.height == o.extent.height &&
           flowExtent.width == o.flowExtent.width && flowExtent.height == o.flowExtent.height && flowFormat == o.flowFormat &&
           depthExtent.width == o.depthExtent.width && depthExtent.height == o.depthExtent.height;
  }
};
struct NetSets {
  uint64_t serial = 0;   /* nrnet::Entry::serial */
  uint64_t lastRecord = 0;   /* (0.5.6) the last record that used these sets: they go with their entry once it has run */
  int pass = 0;          /* (0.3.1) which of the frame's passes: each has a history of its own, even at the same size */
  VkDescriptorPool pool = VK_NULL_HANDLE;
  Image history[2];      /* the network's answers kept from frame to frame: one is read while the other is written, by turns */
  VkDescriptorSet sets[2][3] = {};   /* [which history is read][before the network · the blend · back to the picture] */
  uint32_t turn = 0;
  bool fresh = true;
  bool cache = false;    /* (0.3.0) made for the edit cache: the proxies, and the blend's set has them */
  Image proxy[2];
  int carried = 0;
  uint64_t lastFrame = 0;
  double lastAt = 0.0;
  uint32_t lastCrop = 0;  /* (0.4.2) where the compare's crop started when the history was written */
  fovea::Zone lastZone;  /* (0.4.0) the warp the history was written with (off: none) */
  fovea::FaceHistory lastFaces;   /* (0.4.1) the faces' crops its tiles' history was written with */
  nearfield::History nearHistory;
  bool contrastHistory = false;  // the final band mask is in this work's GPU ring at lastRecord
};
struct Work {
  Shape shape;
  Image in, out, motion, depth;
  Buffer params;
  Buffer contrast;
  VkDescriptorPool contrastPool = VK_NULL_HANDLE;
  VkDescriptorSet contrastSet = VK_NULL_HANDLE;
  bool contrastTried = false;
  std::vector<NetSets> netSets;
  uint64_t usedTick = 0;
  double usedAt = 0.0;
};

constexpr uint32_t kSlots = 16;   /* records whose timestamps may be pending at once */
constexpr uint64_t kUploadBudget = 48ull << 20;   /* (0.5.6) bytes of uploads a frame carries beyond what it needs itself */
constexpr uint32_t kStamps = 2 + kPasses + 1;   /* start, before the network, after each pass (written for every pass, run or not), end */

struct NearMode {
  Image probe;
  Buffer samples;
  bool allocationFailed = false, probing = false;
  uint64_t epoch = 1, lastFrame = 0;
  uint32_t content = SHV_CONTENT_COUNT;
  Shape shape;
  VkFormat depthFormat = VK_FORMAT_UNDEFINED;
  double since = 0.0, lastAt = 0.0;
  nearfield::Sample sample;
  nearfield::Layout field;
  nearfield::Axis preferred = nearfield::Horizontal, applied = nearfield::Uniform;
  fovea::FaceReader reader;
  fovea::Faces faces, previousFaces;
  const char *status = "off";
  const char *contrastStatus = "waiting-depth";
  nearfield::ContrastReport contrastReport;

  void reset() {
    ++epoch;
    probing = false;
    sample = {};
    field = {};
    preferred = nearfield::Horizontal;
    applied = nearfield::Uniform;
    faces = previousFaces = {};
    status = "waiting-depth";
    contrastStatus = "waiting-depth";
    contrastReport = {};
    since = now();
  }
};

struct Module {
  ShvHost host{};
  Vk vk;
  VkDevice dev = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties memory{};
  PFN_vkGetPhysicalDeviceFormatProperties formatProps = nullptr;
  double nsPerTick = 1.0;
  uint32_t queueFamily = 0;
  std::string stateDir, deviceName;

  VkSampler sampler = VK_NULL_HANDLE, linearSampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline prePipeline = VK_NULL_HANDLE, blendPipeline = VK_NULL_HANDLE, postPipeline = VK_NULL_HANDLE;
  VkPipeline cachePipeline = VK_NULL_HANDLE, blendCachePipeline = VK_NULL_HANDLE;   /* (0.3.0) made when the cache is first on */
  /* (0.3.0) per slot: the pixels the cache pass dropped and the ones it saw. Counted on the card (atomics on host-visible memory
     cross the bus one by one: MEASURED 3.5 ms a pass in Raji) and copied to the host-visible one after the pass */
  Buffer counters, countersHost;
  bool forceRun = true;
  long cachedFrames = 0, cacheN = 0;
  double cacheSum = 0.0, cacheLast = 0.0, droppedLast = 0.0;
  VkQueryPool queries = VK_NULL_HANDLE;
  std::vector<std::unique_ptr<Work>> works;

  /* the network: made at the first frame that wants it */
  std::unique_ptr<nrnet::Network> net;
  std::string netModel, netTraining;   /* (0.5.6) the model the frames run with now, and how it was trained (empty: none yet) */
  std::string netTriedModel;           /* the model whose making failed: not tried again until another is asked for */
  std::string heldFor;                 /* (0.5.6) the model being made ready while the frames go on with netModel (said once) */
  std::string netOff;                  /* why there is no network on this device; empty while there may be one */
  std::string netSaid, cannot;         /* the last reason logged · why this card cannot run it at all (query_device's) */
  uint64_t uploadRecord = 0;
  bool uploadRan = false, toldWaiting = false, toldShape = false, toldFormat = false;
  uint32_t netSize[2] = {0, 0}, sourceSize[2] = {0, 0};
  int passesLast = 0;                  /* (0.3.1) how many passes the last frame that ran the network had, and what each took */
  double passLast[kPasses] = {0, 0, 0};

  Settings settings[SHV_CONTENT_COUNT];
  uint32_t content = SHV_CONTENT_DESKTOP;   /* of the last frame offered */
  int historyNow = kNoHistory;              /* what the last recorded frame ran with */
  std::string asideSaid;

  struct Slot {
    bool pending = false;
    uint64_t record = 0;
    bool cached = false;
    int passes = 1;
    double at = 0.0;   /* (0.5.6) when it was recorded */
    uint64_t nearEpoch = 0, sourceFrame = 0;
    const nearfield::ContrastFrame *contrast = nullptr;
    nearfield::Axis contrastAxis = nearfield::Uniform;
  } slots[kSlots];
  Buffer marks;        /* (0.5.6) per slot, the number of the last record of it the card has run (host-visible) */
  double lateWorst = 0.0, lateLast = 0.0;   /* (0.5.6) the longest a record waited to have run, since the start and in the last status */
  uint64_t records = 0, ticks = 0;
  long ran = 0, skipped = 0, lost = 0, asideFrames = 0;
  double netSum = 0, netMax = 0, netMin = 1e9, netLast = 0, allLast = 0, netAllSum = 0;
  long netN = 0, netAllN = 0, withHistory = 0, withoutHistory = 0;
  /* (0.4.0) foveation: the centre steered by the head, and what the last frame ran */
  fovea::Steer steer;
  NearMode near;
  VkPipeline contrastPipeline = VK_NULL_HANDLE;
  fovea::Zone fovZone;
  cmp::Sides sides;                    /* (0.4.2) the compare's crops as the line goes, and the last frame's widths */
  uint32_t compareWidths[2] = {0, 0};
  VkPipeline saliencyPipeline = VK_NULL_HANDLE;
  Buffer saliency;   /* where the picture moves, 32x18 cells (shaders/fov_saliency.comp), read on the host */
  bool fovActive = false, fovStoodDown = false;
  float fovShare = 1.0f;
  uint32_t fovUniform[2] = {0, 0};
  long fovHistoryKept = 0, fovFresh = 0;
  /* (0.4.1) faces: the boxes SpatialHub sees, followed, and where their tiles go in the field */
  fovea::FaceSteer faces;
  fovea::FaceLayout faceLayout;
  bool facesActive = false;
  double statusWritten = 0.0, lastRecordedAt = 0.0, lastRanAt = 0.0;
  std::string statusSaid;

  void log(const char *fmt, ...) __attribute__((format(printf, 2, 3))) {
    char line[900];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (host.log) host.log(host.context, line);
  }
};

uint32_t memoryType(Module *m, uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < m->memory.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (m->memory.memoryTypes[i].propertyFlags & want) == want) return i;
  return UINT32_MAX;
}
bool makeImage(Module *m, Image *im, VkFormat format, VkExtent2D e, VkImageUsageFlags usage) {
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D, ci.format = format, ci.extent = {e.width, e.height, 1};
  ci.mipLevels = 1, ci.arrayLayers = 1, ci.samples = VK_SAMPLE_COUNT_1_BIT, ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = usage, ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE, ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (m->vk.CreateImage(m->dev, &ci, nullptr, &im->image) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{};
  m->vk.GetImageMemoryRequirements(m->dev, im->image, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = memoryType(m, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (ai.memoryTypeIndex == UINT32_MAX || m->vk.AllocateMemory(m->dev, &ai, nullptr, &im->memory) != VK_SUCCESS) return false;
  if (m->vk.BindImageMemory(m->dev, im->image, im->memory, 0) != VK_SUCCESS) return false;
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = im->image, vi.viewType = VK_IMAGE_VIEW_TYPE_2D, vi.format = format;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  return m->vk.CreateImageView(m->dev, &vi, nullptr, &im->view) == VK_SUCCESS;
}
void freeImage(Module *m, Image *im) {
  if (im->view) m->vk.DestroyImageView(m->dev, im->view, nullptr);
  if (im->image) m->vk.DestroyImage(m->dev, im->image, nullptr);
  if (im->memory) m->vk.FreeMemory(m->dev, im->memory, nullptr);
  *im = Image{};
}
bool makeBuffer(Module *m, Buffer *b, VkDeviceSize size, VkBufferUsageFlags usage, bool host = false) {
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.size = size, ci.usage = usage, ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (m->vk.CreateBuffer(m->dev, &ci, nullptr, &b->buffer) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{};
  m->vk.GetBufferMemoryRequirements(m->dev, b->buffer, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = memoryType(m, mr.memoryTypeBits, host ? (VkMemoryPropertyFlags)(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                                            : (VkMemoryPropertyFlags)VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (ai.memoryTypeIndex == UINT32_MAX || m->vk.AllocateMemory(m->dev, &ai, nullptr, &b->memory) != VK_SUCCESS) return false;
  if (m->vk.BindBufferMemory(m->dev, b->buffer, b->memory, 0) != VK_SUCCESS) return false;
  return !host || m->vk.MapMemory(m->dev, b->memory, 0, VK_WHOLE_SIZE, 0, &b->mapped) == VK_SUCCESS;
}
void freeBuffer(Module *m, Buffer *b) {
  if (b->buffer) m->vk.DestroyBuffer(m->dev, b->buffer, nullptr);
  if (b->memory) m->vk.FreeMemory(m->dev, b->memory, nullptr);
  *b = Buffer{};
}
void freeWork(Module *m, Work *w) {
  if (w->contrastPool) m->vk.DestroyDescriptorPool(m->dev, w->contrastPool, nullptr);
  freeBuffer(m, &w->contrast);
  for (NetSets &n : w->netSets) {
    if (n.pool) m->vk.DestroyDescriptorPool(m->dev, n.pool, nullptr);
    freeImage(m, &n.history[0]), freeImage(m, &n.history[1]);
    freeImage(m, &n.proxy[0]), freeImage(m, &n.proxy[1]);
  }
  w->netSets.clear();
  freeImage(m, &w->in), freeImage(m, &w->out), freeImage(m, &w->motion), freeImage(m, &w->depth);
  freeBuffer(m, &w->params);
}

Work *workFor(Module *m, const Shape &s) {
  for (auto &w : m->works)
    if (w->shape.same(s)) return w.get();
  auto w = std::make_unique<Work>();
  w->shape = s;
  const VkExtent2D one{1, 1};
  const bool hasFlow = s.flowExtent.width > 0, hasDepth = s.depthExtent.width > 0;
  const VkImageUsageFlags moved = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  const bool ok = makeImage(m, &w->in, VK_FORMAT_R16G16B16A16_SFLOAT, s.extent, moved) &&
                  makeImage(m, &w->out, VK_FORMAT_R16G16B16A16_SFLOAT, s.extent,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
                  makeImage(m, &w->motion, VK_FORMAT_R16G16B16A16_SFLOAT, hasFlow ? s.flowExtent : one, moved) &&
                  makeImage(m, &w->depth, VK_FORMAT_R8G8B8A8_UNORM, hasDepth ? s.depthExtent : one, moved) &&
                  makeBuffer(m, &w->params, sizeof(Params), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  if (!ok) {
    m->log("no memory for a %ux%u frame: it is shown as it came", s.extent.width, s.extent.height);
    freeWork(m, w.get());
    return nullptr;
  }
  m->works.push_back(std::move(w));
  return m->works.back().get();
}

bool formatHas(Module *m, VkFormat f, VkFormatFeatureFlags want) {
  VkFormatProperties fp{};
  m->formatProps(m->pd, f, &fp);
  return (fp.optimalTilingFeatures & want) == want;
}

void sync(Module *m, VkCommandBuffer cb, VkPipelineStageFlags from, VkAccessFlags fromAccess, VkPipelineStageFlags to, VkAccessFlags toAccess) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = fromAccess, mb.dstAccessMask = toAccess;
  m->vk.CmdPipelineBarrier(cb, from, to, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
/* one of ours, whatever it held: it is written whole right after */
void fresh(Module *m, VkCommandBuffer cb, VkImage img) {
  VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  ib.srcAccessMask = 0, ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  ib.image = img;
  ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  m->vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                           nullptr, 1, &ib);
}
/* a copy when the two are the same bit for bit, else a blit, which converts and stretches */
void transfer(Module *m, VkCommandBuffer cb, VkImage from, VkImageLayout fromLayout, VkFormat fromFormat, VkExtent2D fromExtent, VkImage to,
              VkImageLayout toLayout, VkFormat toFormat, VkExtent2D toExtent, VkFilter filter = VK_FILTER_NEAREST) {
  if (fromFormat == toFormat && fromExtent.width == toExtent.width && fromExtent.height == toExtent.height) {
    VkImageCopy r{};
    r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.extent = {fromExtent.width, fromExtent.height, 1};
    m->vk.CmdCopyImage(cb, from, fromLayout, to, toLayout, 1, &r);
    return;
  }
  VkImageBlit r{};
  r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  r.srcOffsets[1] = {(int32_t)fromExtent.width, (int32_t)fromExtent.height, 1};
  r.dstOffsets[1] = {(int32_t)toExtent.width, (int32_t)toExtent.height, 1};
  m->vk.CmdBlitImage(cb, from, fromLayout, to, toLayout, 1, &r, filter);
}
VkImageLayout layoutOf(const ShvImage &im) { return im.layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : im.layout; }

/* what the network's passes use with one of its sizes: the two history images and the sets, made once and never written again */
NetSets *netSetsFor(Module *m, Work *w, const nrnet::Entry *e, int pass, bool cache) {
  for (NetSets &n : w->netSets)
    if (n.serial == e->serial && n.pass == pass && n.cache == cache) return &n;
  NetSets n;
  n.serial = e->serial, n.pass = pass, n.cache = cache;
  const VkExtent2D size{e->width, e->height};
  const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6 * 6},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3 * 6},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 6},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * 6}};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = 6, pi.poolSizeCount = 4, pi.pPoolSizes = sizes;
  const VkDescriptorSetLayout layouts[6] = {m->setLayout, m->setLayout, m->setLayout, m->setLayout, m->setLayout, m->setLayout};
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorSetCount = 6, ai.pSetLayouts = layouts;
  bool ok = makeImage(m, &n.history[0], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage) && makeImage(m, &n.history[1], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage) &&
            (!cache || (makeImage(m, &n.proxy[0], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage) &&
                        makeImage(m, &n.proxy[1], VK_FORMAT_R16G16B16A16_SFLOAT, size, usage) && m->counters.buffer)) &&
            m->vk.CreateDescriptorPool(m->dev, &pi, nullptr, &n.pool) == VK_SUCCESS;
  ai.descriptorPool = n.pool;
  ok = ok && m->vk.AllocateDescriptorSets(m->dev, &ai, &n.sets[0][0]) == VK_SUCCESS;
  if (!ok) {
    if (n.pool) m->vk.DestroyDescriptorPool(m->dev, n.pool, nullptr);
    freeImage(m, &n.history[0]), freeImage(m, &n.history[1]);
    freeImage(m, &n.proxy[0]), freeImage(m, &n.proxy[1]);
    return nullptr;
  }
  const VkDescriptorImageInfo in{m->sampler, w->in.view, VK_IMAGE_LAYOUT_GENERAL}, out{VK_NULL_HANDLE, w->out.view, VK_IMAGE_LAYOUT_GENERAL},
      motion{m->sampler, w->motion.view, VK_IMAGE_LAYOUT_GENERAL}, inLinear{m->linearSampler, w->in.view, VK_IMAGE_LAYOUT_GENERAL},
      depth{m->linearSampler, w->depth.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo params{w->params.buffer, 0, VK_WHOLE_SIZE}, features{e->features, 0, VK_WHOLE_SIZE}, answer{e->head, 0, VK_WHOLE_SIZE};
  for (int turn = 0; turn < 2; turn++) {
    /* before the network and in the blend, the history read is the previous frame's and the blend writes the other; back
       to the picture, what is read is what the blend has just written */
    const VkDescriptorImageInfo read{m->linearSampler, n.history[turn].view, VK_IMAGE_LAYOUT_GENERAL},
        written{m->linearSampler, n.history[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL}, write{VK_NULL_HANDLE, n.history[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL},
        other{VK_NULL_HANDLE, n.history[turn].view, VK_IMAGE_LAYOUT_GENERAL};
    for (int k = 0; k < 3; k++) {
      /* the layout's bindings, in its order: 0, 1, 2, 4, 5, 6, 7, 8, 9 */
      const uint32_t bindings[9] = {0, 1, 2, 4, 5, 6, 7, 8, 9};
      VkWriteDescriptorSet wr[9]{};
      for (int i = 0; i < 9; i++)
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr[i].dstSet = n.sets[turn][k], wr[i].dstBinding = bindings[i], wr[i].descriptorCount = 1;
      wr[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[0].pImageInfo = &in;
      wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, wr[1].pImageInfo = &out;
      wr[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, wr[2].pBufferInfo = &params;
      wr[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[3].pImageInfo = &motion;
      wr[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[4].pBufferInfo = k == 0 ? &features : &answer;
      wr[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[5].pImageInfo = &inLinear;
      wr[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[6].pImageInfo = k == 2 ? &written : &read;
      wr[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, wr[7].pImageInfo = k == 2 ? &other : &write;
      wr[8].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[8].pImageInfo = &depth;
      m->vk.UpdateDescriptorSets(m->dev, 9, wr, 0, nullptr);
      /* (0.4.0) the foveation's motion cells */
      const VkDescriptorBufferInfo cells{m->saliency.buffer, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet ws{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      ws.dstSet = n.sets[turn][k], ws.dstBinding = 13, ws.descriptorCount = 1, ws.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ws.pBufferInfo = &cells;
      m->vk.UpdateDescriptorSets(m->dev, 1, &ws, 0, nullptr);
    }
    if (cache) {
      /* the blend's set (the cache pass uses it too): the proxy the last answer stood on, the one this answer stands on, the counters */
      const VkDescriptorImageInfo proxyRead{m->linearSampler, n.proxy[turn].view, VK_IMAGE_LAYOUT_GENERAL},
          proxyWrite{VK_NULL_HANDLE, n.proxy[1 - turn].view, VK_IMAGE_LAYOUT_GENERAL};
      const VkDescriptorBufferInfo counted{m->counters.buffer, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet wr[3]{};
      for (int i = 0; i < 3; i++)
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr[i].dstSet = n.sets[turn][1], wr[i].dstBinding = (uint32_t)(10 + i), wr[i].descriptorCount = 1;
      wr[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, wr[0].pImageInfo = &proxyRead;
      wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, wr[1].pImageInfo = &proxyWrite;
      wr[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[2].pBufferInfo = &counted;
      m->vk.UpdateDescriptorSets(m->dev, 3, wr, 0, nullptr);
    }
  }
  w->netSets.push_back(n);
  return &w->netSets.back();
}

/* ---------- the interface ---------- */

/* what the network needs turned on in the viewer's device: upstream's own list (third_party/OpenDLSS-NR, src/vk_context.cpp,
   DeviceRequirements) without what only its tool uses. In a game the core ones come from the game itself; the viewer's
   device has none of them unless asked */
VkPhysicalDeviceFeatures2 g_core;
VkPhysicalDeviceVulkan11Features g_v11;
VkPhysicalDeviceVulkan12Features g_v12;
VkPhysicalDeviceVulkan13Features g_v13;
VkPhysicalDeviceCudaKernelLaunchFeaturesNV g_cuda;
VkPhysicalDeviceCooperativeMatrixFeaturesKHR g_matrix;
VkPhysicalDeviceCooperativeMatrix2FeaturesNV g_matrix2;
VkPhysicalDeviceShaderFloat8FeaturesEXT g_float8;
char g_refusal[400];
const char *const kWantExtensions[] = {VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
                                       VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME};

/* the chain, with `on` in every feature the network uses (the request) or cleared for the card to fill (what it has) */
void fillChain(VkBool32 on) {
  g_core = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  g_v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  g_v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  g_v13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  g_cuda = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
  g_matrix = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  g_matrix2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
  g_float8 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
  g_core.features.shaderInt16 = g_core.features.shaderInt64 = on;
  g_v11.storageBuffer16BitAccess = g_v11.uniformAndStorageBuffer16BitAccess = on;
  g_v12.storageBuffer8BitAccess = g_v12.uniformAndStorageBuffer8BitAccess = g_v12.shaderFloat16 = g_v12.shaderInt8 = on;
  g_v12.vulkanMemoryModel = g_v12.vulkanMemoryModelDeviceScope = g_v12.bufferDeviceAddress = on;
  g_v13.subgroupSizeControl = g_v13.computeFullSubgroups = g_v13.synchronization2 = g_v13.maintenance4 = on;
  g_cuda.cudaKernelLaunchFeatures = on;
  g_matrix.cooperativeMatrix = on;
  g_matrix2.cooperativeMatrixWorkgroupScope = g_matrix2.cooperativeMatrixFlexibleDimensions = g_matrix2.cooperativeMatrixReductions = on;
  g_matrix2.cooperativeMatrixConversions = g_matrix2.cooperativeMatrixPerElementOperations = g_matrix2.cooperativeMatrixTensorAddressing = on;
  g_matrix2.cooperativeMatrixBlockLoads = on;
  g_float8.shaderFloat8 = g_float8.shaderFloat8CooperativeMatrix = on;
  g_core.pNext = &g_v11, g_v11.pNext = &g_v12, g_v12.pNext = &g_v13, g_v13.pNext = &g_cuda;
  g_cuda.pNext = &g_matrix, g_matrix.pNext = &g_matrix2, g_matrix2.pNext = &g_float8, g_float8.pNext = nullptr;
}
bool chainHasAll() {
  return g_core.features.shaderInt16 && g_core.features.shaderInt64 && g_v11.storageBuffer16BitAccess && g_v11.uniformAndStorageBuffer16BitAccess &&
         g_v12.storageBuffer8BitAccess && g_v12.uniformAndStorageBuffer8BitAccess && g_v12.shaderFloat16 && g_v12.shaderInt8 && g_v12.vulkanMemoryModel &&
         g_v12.vulkanMemoryModelDeviceScope && g_v12.bufferDeviceAddress && g_v13.subgroupSizeControl && g_v13.computeFullSubgroups &&
         g_v13.synchronization2 && g_v13.maintenance4 && g_cuda.cudaKernelLaunchFeatures && g_matrix.cooperativeMatrix &&
         g_matrix2.cooperativeMatrixWorkgroupScope && g_matrix2.cooperativeMatrixFlexibleDimensions && g_matrix2.cooperativeMatrixReductions &&
         g_matrix2.cooperativeMatrixConversions && g_matrix2.cooperativeMatrixPerElementOperations && g_matrix2.cooperativeMatrixTensorAddressing &&
         g_matrix2.cooperativeMatrixBlockLoads && g_float8.shaderFloat8 && g_float8.shaderFloat8CooperativeMatrix;
}

void queryDevice(const ShvHost *host, VkPhysicalDevice pd, ShvDeviceRequest *request) {
  if (!host || !request || request->struct_size < sizeof(ShvDeviceRequest)) return;
  request->extension_count = 0, request->extensions = nullptr, request->features = nullptr, request->refusal = nullptr;
  g_refusal[0] = 0;
  const auto refuse = [&](const char *fmt, const char *a, const char *b) {
    std::snprintf(g_refusal, sizeof g_refusal, fmt, a, b);
    request->refusal = g_refusal;
    if (host->log) host->log(host->context, g_refusal);
  };
  auto props = (PFN_vkGetPhysicalDeviceProperties)host->instance_proc(host->context, "vkGetPhysicalDeviceProperties");
  auto extensions = (PFN_vkEnumerateDeviceExtensionProperties)host->instance_proc(host->context, "vkEnumerateDeviceExtensionProperties");
  auto features = (PFN_vkGetPhysicalDeviceFeatures2)host->instance_proc(host->context, "vkGetPhysicalDeviceFeatures2");
  if (!props || !extensions || !features) return refuse("%s%s", "the viewer's Vulkan instance cannot be asked what the card has", "");
  VkPhysicalDeviceProperties pp{};
  props(pd, &pp);
  if (pp.vendorID != 0x10DE)
    return refuse("%s is not an NVIDIA card: the network runs on NVIDIA's kernel launches (an RTX 40 or newer)%s", pp.deviceName, "");
  uint32_t n = 0;
  extensions(pd, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> has(n);
  extensions(pd, nullptr, &n, has.data());
  for (const char *want : kWantExtensions) {
    bool there = false;
    for (uint32_t i = 0; i < n; i++) there = there || !std::strcmp(has[i].extensionName, want);
    if (!there) return refuse("%s has no %s: the network needs an RTX 40 or newer", pp.deviceName, want);
  }
  fillChain(VK_FALSE);
  features(pd, &g_core);
  if (!chainHasAll()) return refuse("%s lacks a feature the network's kernels use (FP8 cooperative matrices, kernel launches, 8 and 16 bit storage)%s", pp.deviceName, "");
  fillChain(VK_TRUE);
  request->extension_count = 4, request->extensions = kWantExtensions;
  request->features = &g_core;
}

VkPipeline makePipeline(Module *m, const uint32_t *code, size_t bytes) {
  VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  mi.codeSize = bytes, mi.pCode = code;
  VkShaderModule module = VK_NULL_HANDLE;
  if (m->vk.CreateShaderModule(m->dev, &mi, nullptr, &module) != VK_SUCCESS) return VK_NULL_HANDLE;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, ci.stage.module = module, ci.stage.pName = "main";
  ci.layout = m->layout;
  VkPipeline pipeline = VK_NULL_HANDLE;
  if (m->vk.CreateComputePipelines(m->dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline) != VK_SUCCESS) pipeline = VK_NULL_HANDLE;
  m->vk.DestroyShaderModule(m->dev, module, nullptr);
  return pipeline;
}

void destroyModule(Module *m);
void writeStatus(Module *m, bool closing);

void *create(const ShvHost *host, const ShvDeviceInfo *info) {
  if (!host || !info || info->struct_size < sizeof(ShvDeviceInfo) || host->abi_version != SHV_ABI_VERSION) return nullptr;
  auto m = std::make_unique<Module>();
  m->host = *host;
  m->dev = info->device, m->pd = info->physical_device, m->instance = info->instance, m->queueFamily = info->queue_family;
  m->stateDir = info->state_dir ? info->state_dir : "/tmp";
  m->deviceName = info->device_name ? info->device_name : "?";
  /* a card that cannot, or a device made without what was asked for: the module stays, only to say why in its status file */
  if (g_refusal[0]) m->cannot = g_refusal;
  else if (!info->request_granted) m->cannot = "the viewer's device was made without what the network needs";
#define F(name) m->vk.name = (PFN_vk##name)host->device_proc(host->context, "vk" #name);
  SHV_FUNCTIONS(F)
#undef F
#define F(name) \
  if (!m->vk.name) { \
    m->log("the device lacks vk" #name ": staying out"); \
    return nullptr; \
  }
  SHV_FUNCTIONS(F)
#undef F
  auto memProps = (PFN_vkGetPhysicalDeviceMemoryProperties)host->instance_proc(host->context, "vkGetPhysicalDeviceMemoryProperties");
  auto props = (PFN_vkGetPhysicalDeviceProperties)host->instance_proc(host->context, "vkGetPhysicalDeviceProperties");
  m->formatProps = (PFN_vkGetPhysicalDeviceFormatProperties)host->instance_proc(host->context, "vkGetPhysicalDeviceFormatProperties");
  if (!memProps || !props || !m->formatProps) return nullptr;
  memProps(m->pd, &m->memory);
  VkPhysicalDeviceProperties pp{};
  props(m->pd, &pp);
  m->nsPerTick = pp.limits.timestampPeriod;
  if (!m->cannot.empty()) {
    m->netOff = m->cannot;
    m->log("SpatialHub Neural " SHN_VERSION_TEXT " (viewer) on %s: %s", m->deviceName.c_str(), m->cannot.c_str());
    writeStatus(m.get(), false);
    return m.release();
  }

  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = si.minFilter = VK_FILTER_NEAREST;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  VkSamplerCreateInfo sl = si;
  sl.magFilter = sl.minFilter = VK_FILTER_LINEAR;
  /* one layout for the three passes: 0 the captured colour, 1 what the last pass writes, 2 the parameters, 4 the motion,
     5 the network's features (before it) or its answer (after it), 6 the colour through a linear sampler, 7 the history
     read, 8 the history written, 9 the depth map. (3 is the layer module's depth buffer: not here) */
  const VkDescriptorSetLayoutBinding b[] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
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
  bool ok = m->vk.CreateSampler(m->dev, &si, nullptr, &m->sampler) == VK_SUCCESS && m->vk.CreateSampler(m->dev, &sl, nullptr, &m->linearSampler) == VK_SUCCESS &&
            m->vk.CreateDescriptorSetLayout(m->dev, &li, nullptr, &m->setLayout) == VK_SUCCESS;
  pl.setLayoutCount = 1, pl.pSetLayouts = &m->setLayout;
  ok = ok && m->vk.CreatePipelineLayout(m->dev, &pl, nullptr, &m->layout) == VK_SUCCESS && m->vk.CreateQueryPool(m->dev, &qi, nullptr, &m->queries) == VK_SUCCESS;
  if (ok) {
    m->prePipeline = makePipeline(m.get(), kNrPreViewerSpv, sizeof kNrPreViewerSpv);
    m->blendPipeline = makePipeline(m.get(), kNrBlendViewerSpv, sizeof kNrBlendViewerSpv);
    m->postPipeline = makePipeline(m.get(), kNrPostViewerSpv, sizeof kNrPostViewerSpv);
    m->saliencyPipeline = makePipeline(m.get(), kFovSaliencyViewerSpv, sizeof kFovSaliencyViewerSpv);
    ok = m->prePipeline && m->blendPipeline && m->postPipeline && m->saliencyPipeline &&
         makeBuffer(m.get(), &m->saliency, fovea::kCellsX * fovea::kCellsY * sizeof(fovea::Cell), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
         makeBuffer(m.get(), &m->marks, kSlots * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    if (ok) std::memset(m->saliency.mapped, 0, fovea::kCellsX * fovea::kCellsY * sizeof(fovea::Cell)), std::memset(m->marks.mapped, 0, kSlots * sizeof(uint32_t));
  }
  if (!ok) {
    m->log("could not make the passes on %s: staying out", m->deviceName.c_str());
    destroyModule(m.release());
    return nullptr;
  }
  m->log("SpatialHub Neural " SHN_VERSION_TEXT " (viewer) on %s: the network's kernel launches are on in the viewer's device", m->deviceName.c_str());
  writeStatus(m.get(), false);
  return m.release();
}

void destroyModule(Module *m) {
  if (!m) return;
  m->net.reset();   /* joins its thread; the device is idle */
  for (auto &w : m->works) freeWork(m, w.get());
  if (m->queries) m->vk.DestroyQueryPool(m->dev, m->queries, nullptr);
  freeImage(m, &m->near.probe);
  freeBuffer(m, &m->near.samples);
  if (m->contrastPipeline) m->vk.DestroyPipeline(m->dev, m->contrastPipeline, nullptr);
  freeBuffer(m, &m->counters), freeBuffer(m, &m->countersHost), freeBuffer(m, &m->saliency), freeBuffer(m, &m->marks);
  for (VkPipeline pipeline : {m->prePipeline, m->blendPipeline, m->postPipeline, m->cachePipeline, m->blendCachePipeline, m->saliencyPipeline})
    if (pipeline) m->vk.DestroyPipeline(m->dev, pipeline, nullptr);
  if (m->layout) m->vk.DestroyPipelineLayout(m->dev, m->layout, nullptr);
  if (m->setLayout) m->vk.DestroyDescriptorSetLayout(m->dev, m->setLayout, nullptr);
  if (m->sampler) m->vk.DestroySampler(m->dev, m->sampler, nullptr);
  if (m->linearSampler) m->vk.DestroySampler(m->dev, m->linearSampler, nullptr);
  delete m;
}

void destroy(void *self) {
  Module *m = (Module *)self;
  m->log("closing: the network ran on %ld frames, mean %.2f ms on the card · %ld shown as they came while it was not ready · %ld left to a renderer in the game · "
         "the slowest record ran %.0f ms after it was recorded",
         m->ran, m->netAllN ? m->netAllSum / (double)m->netAllN : 0.0, m->skipped, m->asideFrames, m->lateWorst * 1000.0);
  writeStatus(m, true);
  destroyModule(m);
}

std::string trim(const std::string &s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) a++;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) b--;
  return s.substr(a, b - a);
}

void configure(void *self, uint32_t content, const char *text) {
  Module *m = (Module *)self;
  if (content >= SHV_CONTENT_COUNT) return;
  Settings s;
  bool modelGiven = false;
  const auto preset = [&](int i) {
    const presets::Strength &k = presets::kStrengths[i];
    s.strengthPreset = i, s.intensity = k.intensity, s.localTone = k.localTone, s.localStructure = k.localStructure, s.skinStructure = k.skinStructure;
  };
  preset(presets::kReference);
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
    if (k == "enabled") s.enabled = yes(v);
    /* a preset sets the four values and the intensity; a line after it changes one of them */
    else if (k == "preset" && presets::strengthNamed(v) >= 0) preset(presets::strengthNamed(v));
    else if (k == "intensity") s.intensity = number(v, 0.0f, 4.0f);
    else if (k == "local_tone") s.localTone = number(v, 0.0f, 4.0f);
    else if (k == "local_structure") s.localStructure = number(v, 0.0f, 4.0f);
    else if (k == "skin_structure") s.skinStructure = number(v, -1.0f, 4.0f);
    else if (k == "style" && presets::styleNamed(v) >= 0) s.style = presets::styleNamed(v);
    else if (k == "model_resolution") s.modelResolution = number(v, 0.25f, 1.0f);
    else if (k == "model_interval") s.modelInterval = std::max(1, std::min(4, std::atoi(v.c_str())));
    else if (k == "edit_cache") s.modelInterval = yes(v) ? std::max(2, s.modelInterval) : 1;
    else if (k == "cache_low") s.cacheLow = number(v, 0.0f, 0.5f);
    else if (k == "cache_high") s.cacheHigh = number(v, 0.001f, 1.0f);
    else if (k == "cache_drop_limit") s.cacheDropLimit = number(v, 0.0f, 1.0f);
    else if (k == "history") s.history = v == "still" ? kStillHistory : yes(v) ? kFlowHistory : kNoHistory;
    else if (k == "exposure") s.exposure = number(v, 0.05f, 20.0f);
    else if (k == "color_strength") s.colorStrength = number(v, 0.0f, 1.0f);
    else if (k == "grade_shadows") s.gradeShadows = number(v, -1.0f, 1.0f);
    else if (k == "grade_contrast") s.gradeContrast = number(v, -1.0f, 1.0f);
    else if (k == "grade_saturation") s.gradeSaturation = number(v, -1.0f, 1.0f);
    else if (k == "grade_warmth") s.gradeWarmth = number(v, -1.0f, 1.0f);
    else if (k == "auto_mask") s.autoMask = yes(v);
    else if (k == "noise") s.movingNoise = v == "moving";
    else if (k == "chain") s.chain = yes(v);
    else if (k == "far_mask") s.farMask = number(v, 0.0f, 1.0f);
    else if (k == "far_soft") s.farSoft = number(v, 0.001f, 0.5f);
    else if (k == "model" && !v.empty()) s.model = v, modelGiven = true;
    else if (k == "compare_model") s.compareModel = v == "none" || v == "off" ? std::string() : v;
    else if (k == "compare_swap") s.compareSwap = yes(v);
    else if (k == "compare_crop") s.compareCrop = yes(v);
    else if (cmp::oldLookKey(k)) {}   /* (0.5.9) 0.4.2's look on the other side: both sides wear the page's now (compare.h) */
    else if (k == "foveated_contrast") s.contrast = v == "1";
    else if (fovea::parse(k, v, s.fov)) {}
    else if (passes::parse(k, v, s.later)) {}
    else if (k == "aside") s.aside = v;
    /* (0.3.1) the passes, with the layer module's keys, ranges and meaning (plugin.cpp) */
    else if (k == "passes") s.passes = std::max(1, std::min(kPasses, std::atoi(v.c_str())));
    else if (k == "pass_feedback") s.passFeedback = number(v, 0.0f, 1.0f);
    else if (k == "pass2_scale") s.passScale[1] = number(v, 0.0f, 1.0f);
    else if (k == "pass3_scale") s.passScale[2] = number(v, 0.0f, 1.0f);
    else if (k == "pass2_intensity") s.passIntensity[1] = number(v, 0.0f, 4.0f);
    else if (k == "pass3_intensity") s.passIntensity[2] = number(v, 0.0f, 4.0f);
    else if (k.size() > 6 && k.compare(0, 4, "pass") == 0 && (k[4] == '2' || k[4] == '3') && k[5] == '_') {
      /* a later pass's own look: a preset sets its four values, a line after it changes one */
      const int n = k[4] - '1';
      const std::string what = k.substr(6);
      if (what == "preset" && presets::strengthNamed(v) >= 0) {
        const presets::Strength &ps = presets::kStrengths[presets::strengthNamed(v)];
        s.passBase[n] = ps.intensity, s.passTone[n] = ps.localTone, s.passStructure[n] = ps.localStructure, s.passSkin[n] = ps.skinStructure;
      } else if (what == "style" && presets::styleNamed(v) >= 0) s.passStyle[n] = presets::styleNamed(v);
      else if (what == "local_tone") s.passTone[n] = number(v, 0.0f, 4.0f);
      else if (what == "local_structure") s.passStructure[n] = number(v, 0.0f, 4.0f);
      else if (what == "skin_structure") s.passSkin[n] = number(v, -1.0f, 4.0f);
    }
  }
  if (s.cacheHigh <= s.cacheLow) s.cacheHigh = s.cacheLow + 0.01f;
  /* (0.5.11) no `model` line: the Neural Re-Detailer where it is installed and fits; `official` named stays official */
  if (!modelGiven && !nrnet::find(nullptr, "neural-re-detailer").model.empty()) s.model = "neural-re-detailer";
  /* (0.5.6) the page's model: how it was trained, or why it cannot run. Read here, not at a frame */
  {
    std::string why;
    const nrnet::Where where = nrnet::find(&why, s.model);
    s.training = where.training;
    if (where.model.empty() || where.kernels.empty()) s.modelOff = why.empty() ? "the model «" + s.model + "» cannot be found" : why;
  }
  /* (0.4.2) a model that is not there leaves the line as it was */
  if (!s.compareModel.empty()) {
    std::string why;
    const nrnet::Where where = nrnet::find(&why, s.compareModel);
    s.compareTraining = where.training;
    if (where.model.empty()) s.compareOff = why, m->log("%s: the compare model «%s» cannot run: %s", kContentNames[content], s.compareModel.c_str(), why.c_str());
  }
  if (content == m->content && (s.fov.depthSelective() || m->settings[content].fov.depthSelective())) {
    m->near.reset();
    m->fovActive = false;
    m->fovStoodDown = false;
    m->statusSaid.clear();
  }
  m->settings[content] = s;
  m->forceRun = true;
  if (m->net) m->net->retry();   /* a build that failed is tried again with the new settings, not 30 s later */
  char passesSaid[200] = "";
  for (int k = 1; k < s.passes; k++) {
    const size_t used = std::strlen(passesSaid);
    snprintf(passesSaid + used, sizeof passesSaid - used, " · pass %d at %.0f %%, intensity ×%.2f", k + 1,
             (s.passScale[k] > 0.0f ? s.passScale[k] : s.modelResolution) * 100.0, s.passIntensity[k]);
  }
  m->log("%s: %s · the network %d time(s), at %.0f %% of the picture%s · strength «%s» (intensity %.2f, local tone %.2f, local structure %.2f, skin %.2f), style «%s» · history %s · "
         "model «%s»%s%s",
         kContentNames[content], s.enabled ? "on" : "off", s.passes, s.modelResolution * 100.0, passesSaid, presets::kStrengths[s.strengthPreset].name, s.intensity, s.localTone,
         s.localStructure, s.skinStructure, presets::kStyles[s.style].name,
         s.history == kFlowHistory ? "along the viewer's flow" : s.history == kStillHistory ? "along the flow, or in place without one" : "off", s.model.c_str(),
         s.aside.empty() ? "" : " · STANDING ASIDE: ", s.aside.c_str());
  m->toldWaiting = false;
}

/* why the network does not run now, said once per reason */
void sayNetwork(Module *m, const std::string &why) {
  if (why == m->netSaid) return;
  m->netSaid = why;
  m->log("the network is off, the frames are shown as they came: %s", why.c_str());
}

bool pendingSlots(const Module *m) {
  for (const Module::Slot &s : m->slots)
    if (s.pending) return true;
  return false;
}

/* the network: made once, at the first frame that wants it, with the model that frame asks for. (0.5.6) Never made again
   for another model: one network holds every model (record), so nothing has to be freed under a frame to change one.
   nullptr: there is none, and m->netOff says why */
nrnet::Network *networkOf(Module *m, const Settings &s) {
  if (!m->cannot.empty()) return nullptr;
  if (m->net) return m->net.get();
  if (!s.modelOff.empty()) {
    m->netOff = s.modelOff;
    return nullptr;
  }
  if (m->netTriedModel == s.model) return nullptr;
  m->netTriedModel = s.model;
  std::string why;
  const nrnet::Where where = nrnet::find(&why, s.model);
  if (where.kernels.empty() || where.model.empty()) {
    m->netOff = why;
    return nullptr;
  }
  try {
    nrhost::Owner owner;
    owner.context = m->host.context, owner.log = m->host.log, owner.device_proc = m->host.device_proc, owner.instance_proc = m->host.instance_proc;
    owner.whose = "the viewer's device";
    m->net = std::make_unique<nrnet::Network>(owner, m->instance, m->pd, m->dev, where);
  } catch (const std::exception &e) {
    m->netOff = e.what();
    return nullptr;
  }
  m->netOff.clear();
  m->log("the network: kernels from %s, the model «%s» from %s (%s; the user's own files, nothing of it is in this plugin)", where.kernels.c_str(), s.model.c_str(),
         where.model.c_str(), where.training.c_str());
  return m->net.get();
}

/* (0.5.6) every record up to this one has run on the card (or was never handed to it: a slot taken again while pending) */
uint64_t doneThrough(const Module *m) {
  uint64_t lo = m->records;
  for (const Module::Slot &s : m->slots)
    if (s.pending && s.record > 0) lo = std::min(lo, s.record - 1);
  return lo;
}

// These resources are created only for an opted-in, running compact grid. Keep its descriptors immutable in flight.
bool prepareContrast(Module *m, Work *w) {
  if (w->contrastTried) return w->contrastSet != VK_NULL_HANDLE;
  w->contrastTried = true;
  if (!m->contrastPipeline) m->contrastPipeline = makePipeline(m, kFovContrastViewerSpv, sizeof kFovContrastViewerSpv);
  if (!m->contrastPipeline || !makeBuffer(m, &w->contrast, kSlots * sizeof(nearfield::ContrastFrame),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)) return false;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = 1, pi.poolSizeCount = 4, pi.pPoolSizes = sizes;
  if (m->vk.CreateDescriptorPool(m->dev, &pi, nullptr, &w->contrastPool) != VK_SUCCESS) return false;
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = w->contrastPool, ai.descriptorSetCount = 1, ai.pSetLayouts = &m->setLayout;
  VkDescriptorSet set = VK_NULL_HANDLE;
  if (m->vk.AllocateDescriptorSets(m->dev, &ai, &set) != VK_SUCCESS) return false;
  const VkDescriptorImageInfo color{m->sampler, w->in.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo depth{m->linearSampler, w->depth.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo params{w->params.buffer, 0, sizeof(Params)}, output{w->contrast.buffer, 0, VK_WHOLE_SIZE};
  const VkWriteDescriptorSet writes[] = {
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &color},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &params},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &output}};
  m->vk.UpdateDescriptorSets(m->dev, 4, writes, 0, nullptr);
  w->contrastSet = set;
  return true;
}

bool prepareNearProbe(Module *m) {
  NearMode &n = m->near;
  if (n.samples.mapped) return true;
  if (n.allocationFailed) return false;
  const auto usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  if (formatHas(m, VK_FORMAT_R8_UNORM, VK_FORMAT_FEATURE_BLIT_DST_BIT) &&
      makeImage(m, &n.probe, VK_FORMAT_R8_UNORM, {nearfield::kWidth, nearfield::kHeight}, usage) &&
      makeBuffer(m, &n.samples, kSlots * nearfield::kBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true)) return true;
  freeImage(m, &n.probe);
  freeBuffer(m, &n.samples);
  n.allocationFailed = true;
  return false;
}

/* Use the same detector as the radial fovea. Include every detected box in the network grid. A short
   overlap with the last detection covers jitter without carrying boxes across sources or cuts. */
void protectNearFaces(NearMode &n, nearfield::Mask &cells, double t) {
  fovea::Faces seen;
  if (n.reader.read(seen, getpid()) && seen.content == n.content &&
      seen.at >= n.since && seen.at <= t && seen.at > n.faces.at) {
    n.previousFaces = n.faces;
    n.faces = seen;
  }
  const auto include = [&](const fovea::Faces &f, double maxAge) {
    if (t - f.at > maxAge) return;
    for (int i = 0; i < f.count; ++i) {
      const auto &b = f.face[i];
      const double box[] = {b.x + 0.5 * b.w, b.y + 0.5 * b.h, 0.65 * b.w, 0.65 * b.h};
      nearfield::protectBox(cells, box);
    }
  };
  include(n.faces, 0.5);
  include(n.previousFaces, 0.25);
}

bool selectNear(Module *m, const ShvFrame *f, const Shape &shape, VkExtent2D uniform, const Settings &s, bool comparing) {
  NearMode &n = m->near;
  n.contrastStatus = "base-uniform";
  const double t = now();
  n.field = {};
  const VkFormat format = f->depth.format;
  const char *why = nullptr;
  if (s.passes != 1 || !s.later.area[0] || comparing) why = "uniform-pass-settings";
  else if (s.farMask > 0.0f) why = "uniform-far-mask";
  else if (!shape.depthExtent.width || f->depth.extent.height < 2 ||
           !(f->depth.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
           (format != VK_FORMAT_R8G8_UNORM && format != VK_FORMAT_R8G8B8A8_UNORM && format != VK_FORMAT_R8_UNORM))
    why = "uniform-no-depth";
  else if (!prepareNearProbe(m)) why = "uniform-no-probe";
  if (why) {
    if (n.probing) n.reset();
    n.status = why;
    return false;
  }
  if (!n.probing || (f->flags & SHV_FRAME_RESET) || f->content != n.content || f->frame != n.lastFrame + 1 ||
      t - n.lastAt > 0.20 || shape.extent.width != n.shape.extent.width || shape.extent.height != n.shape.extent.height ||
      shape.depthExtent.width != n.shape.depthExtent.width || shape.depthExtent.height != n.shape.depthExtent.height ||
      shape.format != n.shape.format || format != n.depthFormat) n.reset();
  n.probing = true;
  n.shape = shape;
  n.content = f->content;
  n.depthFormat = format;
  n.lastFrame = f->frame;
  n.lastAt = t;
  n.status = "waiting-depth";
  if (!n.sample.recent(f->frame, t)) return false;
  n.status = n.sample.depth.reason;
  if (!n.sample.depth.usable) return false;
  if (n.sample.confirmations < 2) {
    n.status = "confirming-depth";
    return false;
  }
  nearfield::Mask cells = n.sample.depth.cells;
  if (s.fov.faces) protectNearFaces(n, cells, t);
  n.field = nearfield::layout(cells, uniform.width, uniform.height, n.preferred);
  if (n.field.axis == nearfield::Uniform) {
    n.status = "uniform-wide-near";
    return false;
  }
  n.status = "on";
  return true;
}

VkExtent2D modelExtent(VkExtent2D source, float scale) {
  if (scale >= 0.999f) return source;
  return {std::max(64u, uint32_t(std::lround(double(source.width) * scale))),
          std::max(64u, uint32_t(std::lround(double(source.height) * scale)))};
}

void recordNearProbe(Module *m, VkCommandBuffer cb, const ShvFrame *f, uint32_t slot) {
  NearMode &n = m->near;
  fresh(m, cb, n.probe.image);
  transfer(m, cb, f->depth.image, layoutOf(f->depth), f->depth.format, f->depth.extent, n.probe.image,
           VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R8_UNORM, {nearfield::kWidth, nearfield::kHeight});
  sync(m, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferImageCopy r{};
  r.bufferOffset = slot * nearfield::kBytes;
  r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  r.imageExtent = {nearfield::kWidth, nearfield::kHeight, 1};
  m->vk.CmdCopyImageToBuffer(cb, n.probe.image, VK_IMAGE_LAYOUT_GENERAL, n.samples.buffer, 1, &r);
  // The end-of-record host barrier and matching completion mark cover this slot too.
  m->slots[slot].nearEpoch = n.epoch;
  m->slots[slot].sourceFrame = f->frame;
}

uint32_t record(void *self, const ShvFrame *f) {
  Module *m = (Module *)self;
  if (!f || f->struct_size < sizeof(ShvFrame) || f->content >= SHV_CONTENT_COUNT || f->color.image == VK_NULL_HANDLE || f->out.image == VK_NULL_HANDLE)
    return SHV_RECORD_NOTHING;
  m->content = f->content;
  const Settings &s = m->settings[f->content];
  if (!s.enabled) return SHV_RECORD_NOTHING;
  /* never twice on one picture: a renderer inside the game acts on it already (the viewer's own word) */
  if (!s.aside.empty()) {
    m->asideFrames++;
    if (m->asideSaid != s.aside) m->asideSaid = s.aside, m->log("standing aside, the frames are shown as they came: %s", s.aside.c_str());
    return SHV_RECORD_NOTHING;
  }
  if (!m->asideSaid.empty()) m->asideSaid.clear(), m->log("acting again: no renderer inside a game is acting on this picture");
  const VkCommandBuffer cb = f->command_buffer;
  if (f->color.extent.width < 64 || f->color.extent.height < 64 || f->out.extent.width != f->color.extent.width || f->out.extent.height != f->color.extent.height)
    return SHV_RECORD_NOTHING;
  const bool sameFormats = f->color.format == VK_FORMAT_R16G16B16A16_SFLOAT && f->out.format == VK_FORMAT_R16G16B16A16_SFLOAT;
  if (!sameFormats && (!formatHas(m, f->color.format, VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !formatHas(m, f->out.format, VK_FORMAT_FEATURE_BLIT_DST_BIT))) {
    if (!m->toldFormat) m->toldFormat = true, m->log("the card cannot blit from format %d or to format %d: the frames are shown as they came", (int)f->color.format, (int)f->out.format);
    return SHV_RECORD_NOTHING;
  }

  nrnet::Network *net = networkOf(m, s);
  if (!net || !s.modelOff.empty()) {
    if (net) m->netOff = s.modelOff;   /* (0.5.6) a model asked for that is not there: the frames as they came, and why */
    sayNetwork(m, m->netOff);
    m->skipped++;
    return SHV_RECORD_NOTHING;
  }
  Shape shape;
  shape.format = f->color.format, shape.outFormat = f->out.format, shape.extent = f->color.extent;
  const bool nearRequested = s.fov.depthSelective();
  const bool flowGiven = f->flow.image != VK_NULL_HANDLE && f->flow.extent.width > 1 && formatHas(m, f->flow.format, VK_FORMAT_FEATURE_BLIT_SRC_BIT);
  const bool depthGiven = f->depth.image != VK_NULL_HANDLE && f->depth.extent.width > 1 &&
                          (!nearRequested || (f->depth.extent.height > 1 && (f->depth.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))) &&
                          formatHas(m, f->depth.format, VK_FORMAT_FEATURE_BLIT_SRC_BIT);
  if (flowGiven) shape.flowExtent = f->flow.extent, shape.flowFormat = f->flow.format;
  if (depthGiven) shape.depthExtent = f->depth.extent;
  /* (0.3.1) the network's size for every pass: a later pass at its own scale, or the first's. Until every one is ready the
     frame is shown as it came */
  const int passes = s.passes;
  nrnet::Entry *entries[kPasses] = {};
  /* (0.4.2) the other side of the line: another model, or the same one with another look, each on its side only (compare.h).
     The page's edit is right of the line, unless the sides are swapped */
  const bool comparing = f->compare_split >= 0.0f && !s.compareModel.empty() && s.compareOff.empty() && s.compareModel != s.model;
  const int mineSide = s.compareSwap ? 0 : 1;
  nrnet::Entry *against[kPasses] = {};
  cmp::Crop crops[2][kPasses] = {};
  uint32_t grids[kPasses] = {}, heights[kPasses] = {};
  /* (0.4.0) foveation: this frame's zones, and whether they save enough to be worth it (5 % of the pixels at least) */
  const VkExtent2D uniform = modelExtent(shape.extent, s.modelResolution);
  m->fovUniform[0] = uniform.width, m->fovUniform[1] = uniform.height;
  bool nearActive = nearRequested && selectNear(m, f, shape, uniform, s, comparing);
  if (!nearRequested && m->near.probing) m->near.reset();
  bool fovNow = nearActive;
  if (nearRequested) {
    m->fovZone = {};
    m->fovStoodDown = !nearActive;
  } else if (s.fov.on) {
    const bool moving = s.fov.follow != fovea::kMiddle && flowGiven;
    m->fovZone = m->steer.update(s.fov, shape.extent.width, shape.extent.height, moving ? (const fovea::Cell *)m->saliency.mapped : nullptr);
    const double share = fovea::span(m->steer.centred.x, s.fov.contour) * fovea::span(m->steer.centred.y, s.fov.contour);
    fovNow = share < 0.95;
    if (!fovNow && !m->fovStoodDown) m->log("foveation stands down: its zones cover %.0f %% of the picture, it would save under 5 %%", share * 100.0);
    m->fovStoodDown = !fovNow;
  }
  for (int k = 0; k < passes; k++) {
    const float scale = k > 0 && s.passScale[k] > 0.0f ? s.passScale[k] : s.modelResolution;
    const VkExtent2D size = k == 0 ? uniform : modelExtent(shape.extent, scale);
    uint32_t vw = size.width, vh = size.height;
    /* (0.4.7) each pass on the area or on the whole picture (src/passes.h) */
    const bool area = fovNow && s.later.area[k];
    if (nearActive) {
      if (m->near.field.axis == nearfield::Vertical) vh = nearfield::compact(vh);
      else vw = nearfield::compact(vw);
      m->fovShare = float(double(vw) * vh / (double(uniform.width) * uniform.height));
    } else if (area && k > 0 && s.later.wide) {
      /* a later pass on the wide area: the whole picture, thinner away from the first pass's full zone */
      const fovea::Zone wide = fovea::wideZone(m->steer.centred, s.later.density);
      vw = fovea::gridSize(vw, wide.x, wide.ratio), vh = fovea::gridSize(vh, wide.y, wide.ratio);
    } else if (area) {
      vw = fovea::gridSize(vw, m->steer.centred.x, s.fov.contour), vh = fovea::gridSize(vh, m->steer.centred.y, s.fov.contour);
      /* (0.4.1) the faces' column right of the grid: there while the option is on, faces or not (one size, one graph) */
      if (k == 0 && s.fov.faces) {
        m->faceLayout = fovea::faceLayout(vw, vh, m->fovUniform[0], m->fovUniform[1]);
        vw = m->faceLayout.width;
      }
      if (k == 0) m->fovShare = (float)((double)vw * vh / ((double)m->fovUniform[0] * m->fovUniform[1]));
    }
    grids[k] = vw;
    crops[0][k] = crops[1][k] = cmp::Crop{vw, 0};
    if (comparing && !fovNow && s.compareCrop) {
      if (k == 0) m->sides.update(std::min(1.0f, f->compare_split), now());
      crops[0][k] = cmp::cropOf(vw, m->sides.span[mineSide], mineSide), crops[1][k] = cmp::cropOf(vw, m->sides.span[1 - mineSide], 1 - mineSide);
    }
    heights[k] = vh;
  }
  /* every pass's entry for a model, and the other side's when comparing: asking the loader for what is missing (`ask`), or
     only taking what is built. The other model cannot be had: the line goes on against the picture as it came. Else both
     sides ready, or neither */
  const int chain = s.chain ? 1 : 0;
  const auto pick = [&](const std::string &name, bool ask, nrnet::Entry **page, nrnet::Entry **other) {
    for (int k = 0; k < passes; k++) {
      page[k] = ask ? net->want(crops[0][k].width, heights[k], chain, m->queueFamily, name) : nullptr;
      if (!page[k]) page[k] = net->ready(crops[0][k].width, heights[k], chain, name);
      other[k] = nullptr;
      if (page[k] && comparing) {
        other[k] = ask ? net->want(crops[1][k].width, heights[k], chain, m->queueFamily, s.compareModel) : nullptr;
        if (!other[k]) other[k] = net->ready(crops[1][k].width, heights[k], chain, s.compareModel);
        if (!other[k] && (net->busy() || !net->failedFor(s.compareModel))) page[k] = nullptr;
      }
      if (!page[k]) return false;
    }
    return true;
  };
  /* on the card: whatever each needs has gone out in a command buffer before this one (nrhost::flushedTicket) */
  const auto onCard = [&](nrnet::Entry *const *page, nrnet::Entry *const *other) {
    const uint64_t through = nrhost::flushedTicket();
    for (int k = 0; k < passes; k++)
      if (page[k]->ticket > through || (other[k] && other[k]->ticket > through)) return false;
    return true;
  };
  /* (0.5.6) another model asked for: the frames go on with the one they had until the new one is built and all on the card */
  bool have = pick(s.model, true, entries, against), holding = false;
  if (nearActive) {
    // Keep the uniform graph ready for a missing or ambiguous map. It can also cover construction of the compact graph.
    auto *bridge = net->ready(uniform.width, uniform.height, chain, s.model);
    if (bridge) {
      bridge->usedAt = now(), bridge->usedFrame = m->ticks + 1;
      if ((!have || !onCard(entries, against)) && bridge->ticket <= nrhost::flushedTicket()) {
        entries[0] = bridge;
        grids[0] = uniform.width, heights[0] = uniform.height;
        crops[0][0] = crops[1][0] = cmp::Crop{grids[0], 0};
        nearActive = fovNow = false;
        m->near.status = "warming-grid";
        have = true;
      }
    }
  }
  if (!m->netModel.empty() && m->netModel != s.model && (!have || !onCard(entries, against))) {
    nrnet::Entry *had[kPasses] = {}, *hadOther[kPasses] = {};
    if (pick(m->netModel, false, had, hadOther)) {
      for (int k = 0; k < passes; k++) entries[k] = had[k], against[k] = hadOther[k];
      have = holding = true;
      if (m->heldFor != s.model) m->heldFor = s.model, m->log("the model «%s» is being made ready: the frames go on with «%s» until it is on the card", s.model.c_str(), m->netModel.c_str());
      if (net->failed() && net->failedFor(s.model) && m->netSaid != net->failure())
        m->netSaid = net->failure(), m->log("the model «%s» could not be made ready (%s): the frames go on with «%s»", s.model.c_str(), m->netSaid.c_str(), m->netModel.c_str());
    }
  }
  if (!have) {
    if (nearActive) m->near.status = "warming-grid";
    if (net->failed()) sayNetwork(m, net->failure());
    else if (!m->toldWaiting) m->toldWaiting = true, m->log("the network is being made ready for %ux%u: the frames are shown as they came until it is", grids[0], heights[0]);
    m->skipped++;
    return SHV_RECORD_NOTHING;
  }
  for (int k = 0; k < passes; k++) {
    if (crops[0][k].width != grids[k]) entries[k]->linger = cmp::kLinger;
    if (against[k] && crops[1][k].width != grids[k]) against[k]->linger = cmp::kLinger;
  }
  const std::string training = holding ? m->netTraining : s.training;
  if (!holding && m->netModel != s.model) {
    /* the frames change model with this one; the one left goes once the card has run the last frame that used it */
    if (!m->netModel.empty()) {
      m->log("the model «%s» runs from this frame on; «%s» leaves the card once its last frame has run", s.model.c_str(), m->netModel.c_str());
      if (m->netModel != s.compareModel) net->retire(m->netModel, 0.5);
    }
    m->netModel = s.model, m->netTraining = training, m->heldFor.clear();
    net->setModel(s.model);
    m->forceRun = true, m->toldShape = false;
  }
  nrnet::Entry *e = entries[0];
  const nearfield::Axis axis = nearActive ? m->near.field.axis : nearfield::Uniform;
  m->fovActive = fovNow;
  m->facesActive = fovNow && !nearActive && s.later.area[0] && s.fov.faces;
  if (m->facesActive) m->faces.update(false, "", m->fovZone, m->faceLayout);
  if (!fovNow || !s.later.area[0]) m->fovShare = 1.0f;
  if (!holding) m->netSaid.clear();
  m->toldWaiting = false;
  /* (0.3.0) the edit cache, with the flow as the motion: its passes and counters are made the first time it is on */
  bool caching = s.modelInterval > 1 && training != "single-frame";
  if (caching && !m->cachePipeline) {
    if (!m->counters.buffer &&
        (!makeBuffer(m, &m->counters, kSlots * 2 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
         !makeBuffer(m, &m->countersHost, kSlots * 2 * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true)))
      freeBuffer(m, &m->counters), freeBuffer(m, &m->countersHost);
    m->cachePipeline = makePipeline(m, kNrCacheViewerSpv, sizeof kNrCacheViewerSpv);
    m->blendCachePipeline = makePipeline(m, kNrBlendCacheViewerSpv, sizeof kNrBlendCacheViewerSpv);
    if (m->cachePipeline && m->blendCachePipeline && m->counters.buffer) m->log("the edit cache is made: the network on 1 frame of %d, its edit carried along the flow in between", s.modelInterval);
    else m->log("the edit cache could not be made: the network runs on every frame");
  }
  caching = caching && m->cachePipeline && m->blendCachePipeline && m->counters.buffer;
  Work *w = workFor(m, shape);
  if (!w) return SHV_RECORD_NOTHING;
  const bool contrast = nearActive && s.contrast && prepareContrast(m, w);
  if (s.contrast && nearActive) m->near.contrastStatus = contrast ? "on" : "unavailable";
  /* every pass's sets made first, then found: making one may move the others (a vector) */
  NetSets *sets[kPasses] = {};
  bool againstAll = comparing;
  for (int k = 0; k < passes; k++) againstAll = againstAll && against[k];
  NetSets *setsVs[kPasses] = {};
  for (int k = 0; k < passes; k++)
    if (!netSetsFor(m, w, entries[k], k, caching) || (againstAll && !netSetsFor(m, w, against[k], kPasses + k, false))) return SHV_RECORD_NOTHING;
  for (int k = 0; k < passes; k++) sets[k] = netSetsFor(m, w, entries[k], k, caching), setsVs[k] = againstAll ? netSetsFor(m, w, against[k], kPasses + k, false) : nullptr;
  m->compareWidths[0] = againstAll ? crops[0][0].width : 0, m->compareWidths[1] = againstAll ? crops[1][0].width : 0;

  /* the history: what kind each pass can have. A single-frame model was trained without one */
  const bool temporal = training != "single-frame";
  int history[kPasses] = {kNoHistory, kNoHistory, kNoHistory};
  for (int k = 0; k < passes; k++) {
    const bool follows = !sets[k]->fresh && f->frame > sets[k]->lastFrame && !(f->flags & SHV_FRAME_RESET) && sets[k]->lastCrop == crops[0][k].offset;
    /* (0.4.0) measuring only: as FoveatedDLSS5, a moved centre starts the history again */
    const bool moved = s.fov.resetOnMove && fovNow && sets[k]->lastZone.on &&
                       (std::fabs(sets[k]->lastZone.x.c - m->fovZone.x.c) > 1e-5f || std::fabs(sets[k]->lastZone.y.c - m->fovZone.y.c) > 1e-5f);
    const bool nearHistory = sets[k]->nearHistory.matches(m->near.epoch, axis) &&
                             (!nearRequested || (sets[k]->lastRecord == m->records && sets[k]->lastFrame + 1 == f->frame));
    if (temporal && follows && nearHistory && !moved && s.history != kNoHistory) {
      if (flowGiven && (f->flags & SHV_FRAME_FLOW)) history[k] = kFlowHistory;
      else if (s.history == kStillHistory) history[k] = kStillHistory;
    }
  }
  /* (0.4.2) the other side's history, by the same rules with its own sets, crop and model */
  int historyVs[kPasses] = {kNoHistory, kNoHistory, kNoHistory};
  for (int k = 0; againstAll && k < passes; k++) {
    const bool follows = !setsVs[k]->fresh && f->frame > setsVs[k]->lastFrame && !(f->flags & SHV_FRAME_RESET) && setsVs[k]->lastCrop == crops[1][k].offset;
    if (s.compareTraining != "single-frame" && follows && s.history != kNoHistory) {
      if (flowGiven && (f->flags & SHV_FRAME_FLOW)) historyVs[k] = kFlowHistory;
      else if (s.history == kStillHistory) historyVs[k] = kStillHistory;
    }
  }
  const bool hdr = (f->flags & SHV_FRAME_HDR) != 0;
  const double t = now();
  if (!m->toldShape || w->usedTick == 0)
    m->toldShape = true, m->log("%s: %ux%u format %d, %s · the network on %ux%u of it%s · flow %s · depth map %s", kContentNames[f->content], shape.extent.width,
                                shape.extent.height, (int)shape.format, hdr ? "HDR through the game's proxy" : "display-referred (its own proxy)", e->width, e->height,
                                passes > 1 ? ", then again on its own answer" : "", flowGiven ? "given" : "none", depthGiven ? "given" : "none");
  w->usedTick = m->ticks + 1, w->usedAt = t;
  for (int k = 0; k < passes; k++) {
    entries[k]->usedFrame = m->ticks + 1, entries[k]->usedAt = t, entries[k]->usedRecord = m->records + 1;
    if (againstAll) against[k]->usedFrame = m->ticks + 1, against[k]->usedAt = t, against[k]->usedRecord = m->records + 1;
  }
  m->sourceSize[0] = shape.extent.width, m->sourceSize[1] = shape.extent.height, m->netSize[0] = e->width, m->netSize[1] = e->height;
  m->historyNow = history[0];

  const uint64_t rec = ++m->records;
  const uint32_t slot = (uint32_t)(rec % kSlots);
  if (m->slots[slot].pending) m->lost++;
  m->slots[slot] = {true, rec, false, passes, t};
  /* (0.3.0) carried, not run: only along a flow (or in place), with a history to carry from, while the interval allows it.
     (0.3.1) for the whole chain or not at all: every pass must have its history, and they run and carry together */
  bool carry = caching && !m->forceRun;
  if (nearActive && std::memcmp(&sets[0]->nearHistory.bands, &m->near.field.bands(), sizeof(nearfield::Mask)) != 0) carry = false;
  for (int k = 0; k < passes; k++) carry = carry && history[k] != kNoHistory && sets[k]->carried + 1 < s.modelInterval;
  m->lastRecordedAt = t;

  const VkPipelineStageFlags kAll = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, kCopy = VK_PIPELINE_STAGE_TRANSFER_BIT, kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const VkPipelineStageFlagBits kDone = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
  const VkAccessFlags kReadWrite = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  m->vk.CmdResetQueryPool(cb, m->queries, slot * kStamps, kStamps);
  m->vk.CmdWriteTimestamp(cb, kDone, m->queries, slot * kStamps);
  sync(m, cb, kAll, VK_ACCESS_MEMORY_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  fresh(m, cb, w->in.image), fresh(m, cb, w->out.image), fresh(m, cb, w->motion.image), fresh(m, cb, w->depth.image);
  transfer(m, cb, f->color.image, layoutOf(f->color), f->color.format, shape.extent, w->in.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, shape.extent);
  if (flowGiven)
    transfer(m, cb, f->flow.image, layoutOf(f->flow), f->flow.format, f->flow.extent, w->motion.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT,
             shape.flowExtent);
  if (depthGiven)
    transfer(m, cb, f->depth.image, layoutOf(f->depth), f->depth.format, f->depth.extent, w->depth.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R8G8B8A8_UNORM,
             shape.depthExtent);
  if (nearRequested && m->near.probing) recordNearProbe(m, cb, f, slot);
  /* the weights, the first time (and whatever a new size made): copies in this same command buffer, before anything reads them */
  /* (0.5.6) what this frame's entries need, whole; then a part of whatever else waits (the next model's weights while the
     frames go on with the one they had), so that no frame carries much more than the network's own work */
  uint64_t needed = 0;
  for (int k = 0; k < passes; k++) needed = std::max(needed, std::max(entries[k]->ticket, againstAll ? against[k]->ticket : 0));
  if (net->flush(cb, kUploadBudget, needed)) m->uploadRecord = rec, m->uploadRan = false;

  Params params{};
  params.size[0] = (int32_t)shape.extent.width, params.size[1] = (int32_t)shape.extent.height;
  params.depthSize[0] = (int32_t)shape.depthExtent.width, params.depthSize[1] = (int32_t)shape.depthExtent.height;
  params.strength = std::min(1.0f, s.intensity);
  /* no line: it is at the left edge with the edit on its right, which is the whole picture */
  params.split = f->compare_split >= 0.0f ? std::min(1.0f, f->compare_split) : 0.0f, params.side = f->compare_split >= 0.0f ? (float)mineSide : 1.0f;
  params.white = 1.0f;
  params.autoMask = s.autoMask ? 1.0f : 0.0f;
  params.paperWhite = hdr ? (f->paper_white > 0.0f ? f->paper_white : 1.0f) / s.exposure : 1.0f;
  params.colorStrength = s.colorStrength;
  params.blendScale = net->blendScale();
  params.motionScaleX = f->flow_scale[0], params.motionScaleY = f->flow_scale[1];
  params.motionLanes = f->flow_lanes ? 1.0f : 0.0f;
  params.displayReferred = hdr ? 0.0f : 1.0f;
  params.farMask = s.farMask, params.farSoft = s.farSoft, params.hasDepth = depthGiven ? 1.0f : 0.0f;
  params.cacheLow = s.cacheLow, params.cacheHigh = s.cacheHigh, params.cacheSlot = slot;
  (history[0] != kNoHistory ? m->withHistory : m->withoutHistory)++;
  if (carry) m->vk.CmdFillBuffer(cb, m->counters.buffer, slot * 2 * sizeof(uint32_t), 2 * sizeof(uint32_t), 0);
  /* (0.4.2) with the other side's model: the page's passes, then the other's over the other side of the line. In the second
     run the names below are that side's own (its entries, sets and history; (0.5.9) the page's settings and look, so that only
     the model differs), so the passes' code is the same for both; it never carries an edit, and its time is in the whole record's */
  const Settings &pageSettings = s;
  nrnet::Entry *const *pageEntries = entries;
  NetSets *const *pageSets = sets;
  const int *pageHistory = history;
  const bool pageCarry = carry, pageCaching = caching;
  for (int step = 0; step < passes * (againstAll ? 2 : 1); step++) {
    const int run = step / passes, k = step % passes;
    const Settings &s = pageSettings;
    nrnet::Entry *const *entries = run ? against : pageEntries;
    NetSets *const *sets = run ? setsVs : pageSets;
    const int *history = run ? historyVs : pageHistory;
    const bool carry = pageCarry && !run, caching = pageCaching && !run;
    const cmp::Crop &crop = crops[run][k];
    nrnet::Entry *pe = entries[k];
    NetSets *n = sets[k];
    if (run && k == 0) {
      /* the other side starts again from the picture as it came, and leaves this side as the page's passes wrote it */
      sync(m, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
      transfer(m, cb, f->color.image, layoutOf(f->color), f->color.format, shape.extent, w->in.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, shape.extent);
      params.side = 1.0f - params.side, params.keepOther = 1;
      params.autoMask = s.autoMask ? 1.0f : 0.0f, params.colorStrength = s.colorStrength, params.blendScale = pe->blendScale;
      params.paperWhite = hdr ? (f->paper_white > 0.0f ? f->paper_white : 1.0f) / s.exposure : 1.0f;
    }
    params.cropLo = (float)((double)crop.offset / grids[k]), params.cropSpan = (float)((double)crop.width / grids[k]);
    if (k > 0) {
      /* (0.3.1) the next pass reads what this one wrote; the parameters' buffer is written again once the last pass has read it */
      sync(m, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
      transfer(m, cb, w->out.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, shape.extent, w->in.image, VK_IMAGE_LAYOUT_GENERAL,
               VK_FORMAT_R16G16B16A16_SFLOAT, shape.extent);
    }
    params.hasMotion = history[k] == kFlowHistory ? 1 : 0;
    params.fullWidth = pe->fullWidth, params.fullHeight = pe->fullHeight, params.validWidth = pe->width, params.validHeight = pe->height;
    /* with a history the noise is new every frame, as the network's own runtime has it; without one the same noise each
       time keeps what the network invents still. Each pass its own */
    params.seed = history[k] != kNoHistory || s.movingNoise ? (uint32_t)rec + 0x9E3779B9u * (uint32_t)k : (uint32_t)k;
    /* the first pass's look, or a later one's own where it says one; a later pass's intensity times its multiplier */
    const auto own = [&](float mine, float first) { return k > 0 && mine != Settings::kAsFirst ? mine : first; };
    params.remote.retainPassInput = k + 1 < passes ? 1.0f - s.passFeedback : 0.0f;
    params.intensity = own(s.passBase[k], s.intensity) * (k > 0 ? s.passIntensity[k] : 1.0f);
    params.localTone = own(s.passTone[k], s.localTone), params.localStructure = own(s.passStructure[k], s.localStructure);
    params.skinStructure = own(s.passSkin[k], s.skinStructure);
    params.style = (float)(k > 0 && s.passStyle[k] >= 0 ? s.passStyle[k] : s.style);
    /* the grade goes on the picture once: with the last pass */
    const bool last = k == passes - 1;
    params.gradeShadows = last ? s.gradeShadows : 0.0f, params.gradeContrast = last ? s.gradeContrast : 0.0f;
    params.gradeSaturation = last ? s.gradeSaturation : 0.0f, params.gradeWarmth = last ? s.gradeWarmth : 0.0f;
    const bool area = m->fovActive && s.later.area[k];   /* (0.4.7) this pass on the area (src/passes.h) */
    params.scaled = pe->width != shape.extent.width || pe->height != shape.extent.height || area || crop.width != grids[k] ? 1u : 0u;
    params.historyValid = history[k] != kNoHistory ? 1u : 0u;
    params.stillHistory = history[k] == kStillHistory ? 1.0f : 0.0f;
    /* (0.4.0) the warp, and the one the history was written with: a moved centre keeps the history (nr_frame.glsl) */
    params.fov = fovea::Params{};
    /* (0.4.7) a later pass on the wide area: its own warp (src/passes.h) */
    const fovea::Zone zone = k > 0 && s.later.wide ? fovea::wideZone(m->fovZone, s.later.density) : m->fovZone;
    if (nearActive) {
      params.fov.on = axis;
      params.fov.ratio = axis == nearfield::Vertical ? float(heights[k]) / uniform.height : float(grids[k]) / uniform.width;
      params.fov.overlay = s.fov.overlay;
      params.nearRows = m->near.field.bands();
      if (history[k] != kNoHistory) {
        params.fov.prevOn = axis;
        params.prevNearRows = n->nearHistory.bands;
        ++m->fovHistoryKept;
      } else ++m->fovFresh;
      n->nearHistory.bands = params.nearRows;
    } else if (area) {
      params.fov.on = 1, params.fov.ratio = k > 0 && s.later.wide ? zone.ratio : s.fov.contour, params.fov.overlay = s.fov.overlay && k == passes - 1 ? 1u : 0u;   /* (0.4.7) once, on the last: an earlier pass's tint would be the next one's input */
      fovea::pack(zone, params.fov.now);
      if (n->lastZone.on) params.fov.prevOn = 1, fovea::pack(n->lastZone, params.fov.prev);
      if (k == 0) (history[0] != kNoHistory ? m->fovHistoryKept : m->fovFresh)++;
    }
    n->lastZone = area ? zone : fovea::Zone{};
    n->nearHistory.epoch = m->near.epoch;
    n->nearHistory.axis = axis;
    /* (0.4.1) the faces' tiles, in the first pass's field only */
    if (k == 0 && m->facesActive) {
      fovea::FaceHistory after;
      fovea::packFaces(m->faces, m->faceLayout, history[k] != kNoHistory ? n->lastFaces : fovea::FaceHistory{}, params.fov, after);
      n->lastFaces = after;
    } else {
      n->lastFaces = fovea::FaceHistory{};
    }
    const bool previousContrast = nearActive && history[k] != kNoHistory && n->contrastHistory;
    n->contrastHistory = contrast;
    const int bands = axis == nearfield::Vertical ? nearfield::kCols : nearfield::kRows;
    if (contrast) params.contrastLimit = nearfield::denseLimit(axis == nearfield::Vertical ? nearfield::kRows : nearfield::kCols,
                                                               axis == nearfield::Vertical ? uniform.height : uniform.width);
    const size_t paramBytes = contrast ? sizeof params : nearActive ? offsetof(Params, contrastLimit) : offsetof(Params, remote) + sizeof(params.remote);
    m->vk.CmdUpdateBuffer(cb, w->params.buffer, 0, paramBytes, &params);
    if (previousContrast) {
      // The CPU knows the base mask. The completed warp of the preceding submission is already on this queue.
      sync(m, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
      const VkBufferCopy prev{(n->lastRecord % kSlots) * sizeof(nearfield::ContrastFrame), offsetof(Params, prevNearRows), bands * sizeof(uint32_t)};
      m->vk.CmdCopyBuffer(cb, w->contrast.buffer, w->params.buffer, 1, &prev);
    }
    const uint32_t turn = n->turn;
    if (n->fresh) {
      fresh(m, cb, n->history[0].image), fresh(m, cb, n->history[1].image);
      if (caching) fresh(m, cb, n->proxy[0].image), fresh(m, cb, n->proxy[1].image);
      n->fresh = false;
    }
    sync(m, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kCompute, kReadWrite | VK_ACCESS_UNIFORM_READ_BIT);
    if (contrast) {
      m->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->contrastPipeline);
      m->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->layout, 0, 1, &w->contrastSet, 0, nullptr);
      m->vk.CmdDispatch(cb, bands, 1, 1);
      sync(m, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT, kCopy | VK_PIPELINE_STAGE_HOST_BIT,
           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
      const VkBufferCopy current{slot * sizeof(nearfield::ContrastFrame), offsetof(Params, nearRows), bands * sizeof(uint32_t)};
      m->vk.CmdCopyBuffer(cb, w->contrast.buffer, w->params.buffer, 1, &current);
      sync(m, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_UNIFORM_READ_BIT);
      m->slots[slot].contrast = static_cast<const nearfield::ContrastFrame *>(w->contrast.mapped) + slot;
      m->slots[slot].contrastAxis = axis;
    }
    if (k == 0 && !run) m->vk.CmdWriteTimestamp(cb, kDone, m->queries, slot * kStamps + 1);
    if (carry) {
      /* the last answer's edit, carried along the flow to this frame: the next frame's history too */
      m->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->cachePipeline);
      m->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->layout, 0, 1, &n->sets[turn][1], 0, nullptr);
      m->vk.CmdDispatch(cb, (pe->width + 7) / 8, (pe->height + 7) / 8, 1);
      n->carried++;
    } else {
      m->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->prePipeline);
      m->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->layout, 0, 1, &n->sets[turn][0], 0, nullptr);
      m->vk.CmdDispatch(cb, (pe->fullWidth + 7) / 8, (pe->fullHeight + 7) / 8, 1);
      sync(m, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, kReadWrite);
      net->play(pe, cb);
      sync(m, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, kReadWrite);
      /* the answer on the proxy, with the history: the next frame's history (and, with the cache, the proxy it stands on) */
      m->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, caching ? m->blendCachePipeline : m->blendPipeline);
      m->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->layout, 0, 1, &n->sets[turn][1], 0, nullptr);
      m->vk.CmdDispatch(cb, (pe->width + 7) / 8, (pe->height + 7) / 8, 1);
      n->carried = 0;
    }
    sync(m, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, kReadWrite);
    /* and back to the picture */
    m->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->postPipeline);
    m->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->layout, 0, 1, &n->sets[turn][2], 0, nullptr);
    m->vk.CmdDispatch(cb, (shape.extent.width + 7) / 8, (shape.extent.height + 7) / 8, 1);
    /* (0.4.0) where the picture moves, for the next frames' centre when no head steers it: one small dispatch, read on the host */
    if (k == 0 && m->fovActive && !nearActive && s.fov.follow != fovea::kMiddle && history[0] == kFlowHistory) {
      m->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, m->saliencyPipeline);
      m->vk.CmdDispatch(cb, (fovea::kCellsX + 7) / 8, (fovea::kCellsY + 7) / 8, 1);
      sync(m, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    }
    n->turn = 1 - turn, n->lastFrame = f->frame, n->lastAt = t, n->lastCrop = crop.offset, n->lastRecord = rec;
    if (!run) m->vk.CmdWriteTimestamp(cb, kDone, m->queries, slot * kStamps + 2 + (uint32_t)k);
  }
  /* the passes that did not run have their stamps too, all of them right after the last that did */
  for (int k = passes; k < kPasses; k++) m->vk.CmdWriteTimestamp(cb, kDone, m->queries, slot * kStamps + 2 + (uint32_t)k);
  if (carry) m->slots[slot].cached = true, m->cachedFrames++;
  else if (caching) m->forceRun = false;
  sync(m, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  /* into the viewer's own image, whole */
  transfer(m, cb, w->out.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, shape.extent, f->out.image, layoutOf(f->out), f->out.format, shape.extent);
  /* and whatever the viewer records next sees it */
  sync(m, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kAll, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
  if (carry) {
    sync(m, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy r{slot * 2 * sizeof(uint32_t), slot * 2 * sizeof(uint32_t), 2 * sizeof(uint32_t)};
    m->vk.CmdCopyBuffer(cb, m->counters.buffer, m->countersHost.buffer, 1, &r);
    sync(m, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
  }
  m->vk.CmdWriteTimestamp(cb, kDone, m->queries, slot * kStamps + kStamps - 1);
  /* (0.5.6) and last, this record's number where tick() reads it: the card has run all of it once it is there */
  sync(m, cb, kAll, VK_ACCESS_MEMORY_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT);
  m->vk.CmdFillBuffer(cb, m->marks.buffer, slot * sizeof(uint32_t), sizeof(uint32_t), (uint32_t)rec);
  sync(m, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
  m->near.applied = axis;
  if (nearActive) m->near.preferred = axis;
  return SHV_RECORD_DONE;
}

/* what runs now, for SpatialHub's menu: `key = value` lines, written whole and renamed into place */
void writeStatus(Module *m, bool closing) {
  const Settings &s = m->settings[m->content];
  std::string net = "idle", why;
  if (!m->cannot.empty()) net = "unavailable", why = m->cannot;
  else if (!m->netOff.empty()) net = "unavailable", why = m->netOff;
  else if (!m->net) net = "idle";
  else if (m->net->busy()) net = "loading";
  else if (m->net->failed()) net = "failed", why = m->net->failure();
  else net = "ready";
  const double t = now();
  /* (0.3.1) `pass_ms` stays one number, the whole record with all its passes (an older SpatialHub reads it so); each pass's
     own is in `pass_each_ms` */
  char each[80] = "";
  for (int k = 0; k < std::max(1, m->passesLast); k++) {
    const size_t used = std::strlen(each);
    snprintf(each + used, sizeof each - used, "%s%.3f", k ? "," : "", m->passLast[k]);
  }
  /* (0.4.2) what the preview's line divides: the page's side, the other side's model, and both crops' widths (0: none) */
  char compared[400];
  snprintf(compared, sizeof compared, "compare_model = %s\ncompare_side = %s\ncompare_widths = %u %u\n", s.compareModel.c_str(),
           s.compareSwap ? "left" : "right", m->compareWidths[0], m->compareWidths[1]);
  char text[2400];
  /* everything but the two ages, which change by themselves: the file is written at once when any of this changes */
  const int n = snprintf(text, sizeof text,
                         "pid = %d\ndevice = %s\nversion = " SHN_VERSION_TEXT "\nclosing = %d\ncapable = %d\ncontent = %s\nenabled = %d\nenabled_desktop = %d\n"
                         "enabled_video = %d\nenabled_game = %d\naside = %s\nnetwork = %s\nreason = %s\nmodel = %s\ntraining = %s\nsource_size = %ux%u\n"
                         "network_size = %ux%u\nnetwork_ms = %.3f\npass_ms = %.3f\npasses = %d\npass_each_ms = %s\nhistory = %s\nmodel_resolution = %.3f\n",
                         (int)getpid(), m->deviceName.c_str(), closing ? 1 : 0, m->cannot.empty() ? 1 : 0, kContentNames[m->content], s.enabled ? 1 : 0,
                         m->settings[SHV_CONTENT_DESKTOP].enabled ? 1 : 0, m->settings[SHV_CONTENT_VIDEO].enabled ? 1 : 0, m->settings[SHV_CONTENT_GAME].enabled ? 1 : 0,
                         s.aside.c_str(), net.c_str(), why.c_str(), !m->netModel.empty() ? m->netModel.c_str() : s.model.c_str(), m->netTraining.c_str(),
                         m->sourceSize[0], m->sourceSize[1], m->netSize[0], m->netSize[1], m->netLast, m->allLast, s.passes, each,
                         m->historyNow == kFlowHistory ? "flow" : m->historyNow == kStillHistory ? "still" : "off", (double)s.modelResolution);
  if (n <= 0) return;
  const bool changed = m->statusSaid != text;
  /* (0.4.1) with the foveation on, ten times a second: SpatialHub's debug view draws its zones from here, as they move */
  if (!closing && !changed && t - m->statusWritten < (m->fovActive ? 0.1 : 1.0)) return;
  m->statusSaid = text, m->statusWritten = t;
  char path[600], tmp[620];
  snprintf(path, sizeof path, "%s/neural-viewer-status-%d", m->stateDir.c_str(), (int)getpid());
  snprintf(tmp, sizeof tmp, "%s.tmp", path);
  FILE *out = fopen(tmp, "w");
  if (!out) return;
  fputs(text, out);
  fputs(compared, out);
  fprintf(out, "ran = %ld\nskipped = %ld\naside_frames = %ld\nlast_ran = %.2f\n", m->ran, m->skipped, m->asideFrames, m->lastRanAt > 0.0 ? t - m->lastRanAt : -1.0);
  fprintf(out, "model_interval = %d\ncached = %ld\ncache_ms = %.3f\ncache_dropped = %.3f\n", s.modelInterval, m->cachedFrames, m->cacheLast, m->droppedLast);
  /* (0.4.0) foveation: here, with the ages, because its centre moves by itself */
  const bool nearRequested = s.enabled && s.aside.empty() && s.fov.depthSelective();
  fprintf(out, "foveated_follow = %s\n", fovea::kFollowNames[s.fov.follow]);
  fprintf(out, "foveated = %s\nfoveated_size = %s\nfoveated_share = %.3f\nfoveated_uniform_size = %ux%u\nfoveated_center = %.3f %.3f\nfoveated_head = %s\n"
               "foveated_moves = %ld\nfoveated_history_kept = %ld\nfoveated_history_fresh = %ld\n",
          !s.fov.on ? "off" : m->fovActive ? "on" : m->fovStoodDown ? "standing-down" : "waiting", fovea::kSizeNames[s.fov.size], (double)m->fovShare,
          m->fovUniform[0], m->fovUniform[1], (double)m->fovZone.x.c, (double)m->fovZone.y.c,
          m->steer.sourceName(s.fov.follow),
          nearRequested ? 0L : m->steer.moves, m->fovHistoryKept, m->fovFresh);
  fprintf(out, "foveated_near = %s\n", nearRequested ? m->near.status : "off");
  fprintf(out, "foveated_contrast = %s\n", nearRequested && s.contrast ? m->near.contrastStatus : "off");
  if (nearRequested && s.contrast) {
    const auto &r = m->near.contrastReport;
    fprintf(out, "contrast_frame = %llu\ncontrast_axis = %s\ncontrast_candidates = %d\ncontrast_added = %d\ncontrast_limited = %d\n"
                 "contrast_color_candidates = %d\ncontrast_depth_candidates = %d\n",
            (unsigned long long)r.frame, nearfield::name(r.axis), r.candidates, r.added, r.candidates - r.added, r.color, r.depth);
    fputs("contrast_added_rows =", out);
    for (int y = 0; y < nearfield::kRows; ++y) fprintf(out, " %08x", r.addedRows.row[y]);
    fputc('\n', out);
  }
  if (nearRequested) {
    const NearMode &n = m->near;
    const bool applied = m->fovActive && std::strcmp(n.status, "on") == 0;
    const bool freshFaces = s.fov.faces && n.faces.at > 0.0 && t - n.faces.at <= 0.5;
    const int count = freshFaces ? n.faces.count : 0;
    fprintf(out, "near_threshold = %.3f\nnear_sample_frame = %llu\nnear_sample_age_ms = %.1f\n",
            n.sample.depth.threshold / 255.0, (unsigned long long)n.sample.frame, n.sample.frame ? 1000.0 * (t - n.sample.at) : -1.0);
    fprintf(out, "near_axis = %s\nnear_max_row = %d\nnear_max_column = %d\n", nearfield::name(n.applied), n.field.maxRow, n.field.maxColumn);
    fprintf(out, "foveated_faces = %s\nfaces_seen = %d\nfaces_shown = %d\nfaces_source = %s\n",
            !s.fov.faces ? "off" : applied ? "on" : "waiting", count, applied ? count : 0, freshFaces ? "spatialhub" : "none");
    if (applied) {
      fputs("near_rows =", out);
      for (int y = 0; y < nearfield::kRows; ++y) fprintf(out, " %08x", n.field.horizontal.row[y]);
      fputc('\n', out);
      for (int i = 0; i < count; ++i) {
        const auto &b = n.faces.face[i];
        fprintf(out, "face_box%d = %.4f %.4f %.4f %.4f 1.0\n", i, b.x + 0.5 * b.w, b.y + 0.5 * b.h, 0.65 * b.w, 0.65 * b.h);
      }
    }
  } else fovea::writeFaces(out, s.fov.faces, m->facesActive, m->faces, m->fovActive ? &m->fovZone : nullptr, &m->steer);
  fclose(out);
  rename(tmp, path);
}

void tick(void *self, uint64_t presented) {
  Module *m = (Module *)self;
  m->ticks = presented;
  const double t = now();
  if (m->queries)
    for (uint32_t i = 0; i < kSlots; i++) {
      Module::Slot &s = m->slots[i];
      if (!s.pending) continue;
      /* (0.5.6) run only once its own number is in the marks: the stamps' availability alone may be a record's sixteen before */
      if (((const volatile uint32_t *)m->marks.mapped)[i] != (uint32_t)s.record) continue;
      uint64_t v[kStamps * 2] = {};
      const VkResult r = m->vk.GetQueryPoolResults(m->dev, m->queries, i * kStamps, kStamps, sizeof v, v, 16, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
      bool all = r == VK_SUCCESS;
      for (uint32_t q = 0; q < kStamps; q++) all = all && v[q * 2 + 1];
      if (!all) continue;
      s.pending = false;
      if (s.nearEpoch == m->near.epoch && m->near.probing) {
        const auto *red = static_cast<const uint8_t *>(m->near.samples.mapped) + i * nearfield::kBytes;
        m->near.sample.accept(red, s.sourceFrame, s.at);
        if (s.contrast && s.sourceFrame > m->near.contrastReport.frame)
          m->near.contrastReport = nearfield::summarizeContrast(*s.contrast, s.contrastAxis, s.sourceFrame);
      }
      m->lateLast = std::max(m->lateLast, t - s.at), m->lateWorst = std::max(m->lateWorst, t - s.at);
      /* (0.3.1) the whole record · every pass from the first's start to the last's end (the stamps of passes that did not
         run are right after the last that did) */
      const double whole = (double)(v[(kStamps - 1) * 2] - v[0]) * m->nsPerTick * 1e-6,
                   net = (double)(v[(1 + kPasses) * 2] - v[1 * 2]) * m->nsPerTick * 1e-6;
      m->ran++, m->lastRanAt = t;
      if (s.cached) {
        /* (0.3.0) carried, not run: what it took, and how much it dropped. Many dropped pixels and the next frame runs the network */
        m->cacheSum += net, m->cacheN++, m->cacheLast = net, m->allLast = whole;
        const uint32_t *counted = (const uint32_t *)m->countersHost.mapped + i * 2;
        m->droppedLast = counted[1] ? (double)counted[0] / (double)counted[1] : 0.0;
        if (m->droppedLast > m->settings[m->content].cacheDropLimit) m->forceRun = true;
        continue;
      }
      m->netSum += net, m->netN++, m->netMax = std::max(m->netMax, net), m->netMin = std::min(m->netMin, net), m->netLast = net, m->allLast = whole;
      m->passesLast = s.passes;
      for (int k = 0; k < kPasses; k++) m->passLast[k] = k < s.passes ? (double)(v[(2 + k) * 2] - v[(1 + k) * 2]) * m->nsPerTick * 1e-6 : 0.0;
      /* the frame that carried the weights is not a frame's cost */
      if (s.record != m->uploadRecord) m->netAllSum += net, m->netAllN++;
      if (m->uploadRecord && s.record == m->uploadRecord) m->uploadRan = true, m->uploadRecord = 0;
    }
  const uint64_t done = doneThrough(m);
  if (m->net) {
    m->net->present(presented, m->uploadRan, done);
    m->uploadRan = false;
    /* (0.5.6) the sets of an entry that went, once the card has run the last record that used them */
    for (auto &w : m->works)
      for (size_t i = 0; i < w->netSets.size();) {
        NetSets &n = w->netSets[i];
        if (n.lastRecord <= done && !m->net->alive(n.serial)) {
          if (n.pool) m->vk.DestroyDescriptorPool(m->dev, n.pool, nullptr);
          freeImage(m, &n.history[0]), freeImage(m, &n.history[1]);
          freeImage(m, &n.proxy[0]), freeImage(m, &n.proxy[1]);
          w->netSets.erase(w->netSets.begin() + (long)i);
        } else {
          i++;
        }
      }
    if (const uint32_t waits = m->net->chainTimeouts(); waits)
      for (Settings &s : m->settings)
        if (s.chain) s.chain = false, m->log("%u chained wait(s) of the network timed out: that frame was wrong · back to a barrier between launches", waits);
  }
  /* what no frame has used for a long while (another size of window) goes; never anything a command buffer may still use */
  if (!pendingSlots(m))
    for (size_t i = 0; i < m->works.size();) {
      Work *w = m->works[i].get();
      if (w->usedTick && presented > w->usedTick + 600 && t - w->usedAt > 5.0 && m->works.size() > 1) {
        freeWork(m, w);
        m->works.erase(m->works.begin() + (long)i);
      } else {
        i++;
      }
    }
  writeStatus(m, false);
}

int status(void *self, char *out, size_t size) {
  Module *m = (Module *)self;
  char net[700];
  if (!m->cannot.empty()) snprintf(net, sizeof net, "network: this card cannot (%s)", m->cannot.c_str());
  else if (!m->netOff.empty()) snprintf(net, sizeof net, "network: unavailable (%s)", m->netOff.c_str());
  else if (!m->net) snprintf(net, sizeof net, "network: not asked for yet");
  else if (m->net->failed()) snprintf(net, sizeof net, "network: failed (%s)", m->net->failure().c_str());
  else
    snprintf(net, sizeof net, "network: %s · ran on %ld frames, on the GPU mean %.2f ms, min %.2f, max %.2f · with a history %ld, without %ld", m->net->said().c_str(),
             m->netN, m->netN ? m->netSum / (double)m->netN : 0.0, m->netN ? m->netMin : 0.0, m->netMax, m->withHistory, m->withoutHistory);
  const int n = snprintf(out, size, "viewer module: %s · %ld frames edited, %ld shown as they came while not ready, %ld left to a renderer in the game, %ld lost · %s · "
                         "the slowest record ran %.0f ms after it was recorded",
                         kContentNames[m->content], m->ran, m->skipped, m->asideFrames, m->lost, net, m->lateLast * 1000.0);
  m->netSum = 0.0, m->netN = 0, m->netMax = 0.0, m->netMin = 1e9, m->withHistory = m->withoutHistory = 0, m->lateLast = 0.0;
  return n;
}

const ShvPlugin kPlugin = {sizeof(ShvPlugin), SHV_ABI_VERSION, "SpatialHub Neural", SHN_VERSION_TEXT, queryDevice, create, destroy, configure, record, tick, status};

}  // namespace

extern "C" __attribute__((visibility("default"))) const ShvPlugin *shv_plugin_entry(uint32_t host_abi) {
  return host_abi == SHV_ABI_VERSION ? &kPlugin : nullptr;
}
