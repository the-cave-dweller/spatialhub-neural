/* plugin.cpp — SpatialHub Neural: the plugin SpatialHub's Vulkan layer loads inside a game (include/spatialhub/neural_plugin.h).

   Milestone 1: the hold. At the upscaler's evaluate the layer hands over the game's command buffer and the frame's
   images; this file records, into that command buffer:
       the game's colour  → `in`   (ours, RGBA16F; a copy, or a blit when the game's format is another)
       its depth          → a buffer of ours (the depth aspect, raw)
       its motion vectors → `motion` (ours, RG16F, at the colour's size)
       a compute pass     in + depth + motion → `out`   (the test pass for now; the network goes here)
       `out`              → the game's colour, in place
   so the upscaler reads what the pass wrote. The game's images are only ever touched with transfer commands: nothing of
   ours is bound to them, and no view of them is made.

   What is not here yet: the network (third_party/OpenDLSS-NR), the HDR encode around it, the edit cache. See docs/DESIGN.md.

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

#include "presets.h"
#include "test_pass_spv.h"   /* generated from shaders/test_pass.comp */

#define SHN_VERSION_TEXT "0.1.0"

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
  F(CmdDispatch) F(CmdResetQueryPool) F(CmdWriteTimestamp)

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

/* the pass's parameters, as the shader reads them (std140) */
struct Params {
  int32_t size[2];
  int32_t depthSize[2];
  int32_t stage, depthMode, hasMotion, debug;
  float strength, split, white, side;   /* side: 0 the edit left of the compare line · 1 right of it */
};

/* what one stage works with at one size: made when a frame of that shape first comes, kept while they keep coming */
struct Shape {
  uint32_t stage = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{}, depthExtent{};
  int depthMode = 0;
  bool hasMotion = false;
  bool same(const Shape &o) const {
    return stage == o.stage && format == o.format && extent.width == o.extent.width && extent.height == o.extent.height &&
           depthExtent.width == o.depthExtent.width && depthExtent.height == o.depthExtent.height && depthMode == o.depthMode && hasMotion == o.hasMotion;
  }
};
struct Work {
  Shape shape;
  Image in, out, motion;
  Buffer depth, params;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  uint64_t usedFrame = 0;
  double usedAt = 0.0;
};

struct Dump {
  bool pending = false;
  uint32_t stage = 0, slot = 0;
  uint64_t hold = 0;
  VkExtent2D extent{};
  VkFormat format = VK_FORMAT_UNDEFINED;
  Buffer in, out;
  double at = 0.0;
};

constexpr uint32_t kSlots = 64;   /* holds whose timestamps may be pending at once */

struct Plugin {
  ShnHost host{};
  Vk vk;
  VkDevice dev = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties memory{};
  PFN_vkGetPhysicalDeviceFormatProperties formatProps = nullptr;
  double nsPerTick = 1.0;
  std::string stateDir, dumpDir;

  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkQueryPool queries = VK_NULL_HANDLE;
  std::vector<std::unique_ptr<Work>> works;

  /* settings (configure) */
  bool enabled = true;
  int debug = 1;
  /* the compare: off, the whole picture is edited; on, only one side of the line at `split` (the left one, unless
     `compare_side = right`). SpatialHub's panel puts its own preview line here while it is over the game, with the edit
     on the right: its lines come after the game's own */
  bool compare = true, editRight = false;
  float split = 0.5f;
  /* what the network will be conditioned with (presets.h): a strength preset, each of its values changeable by its own
     line, and a style. Without a network only the intensity acts, as the test pass's strength */
  int strengthPreset = presets::kReference, style = 0;
  float intensity = 1.0f, localTone = 1.0f, localStructure = 1.0f, skinStructure = -1.0f;

  /* each hold's two timestamps: when both are there, the card ran it */
  struct Slot {
    bool pending = false;
    uint32_t stage = 0;
    uint64_t hold = 0;
  } slots[kSlots];
  uint64_t holds = 0, frame = 0;
  long held[2] = {0, 0}, ran[2] = {0, 0}, lost = 0, refused = 0;
  double gpuSum[2] = {0, 0}, gpuMax[2] = {0, 0};
  long gpuN[2] = {0, 0};
  double gpuLast[2] = {0, 0};
  bool toldUsage = false, toldFormat = false, toldQueue = false, toldShape = false;

  /* a dump of one hold of each stage: SPATIALHUB_NEURAL_DUMP_AT=<hold>, or the file <state>/neural-dump */
  long dumpAt = -1;
  bool dumpArmed[2] = {false, false};
  Dump dumps[2];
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
void freeWork(Plugin *p, Work *w) {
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
            makeImage(p, &w->motion, VK_FORMAT_R16G16_SFLOAT, s.hasMotion ? s.extent : one, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) &&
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

/* ---------- the interface ---------- */
void destroyPlugin(void *self);

void *create(const ShnHost *host, const ShnDeviceInfo *info) {
  if (!host || !info || info->struct_size < sizeof(ShnDeviceInfo) || host->abi_version != SHN_ABI_VERSION) return nullptr;
  if (info->vendor_id != 0x10DE) return nullptr;   /* the network's kernels are NVIDIA's CUDA; and the hold leans on its driver */
  auto p = std::make_unique<Plugin>();
  p->host = *host;
  p->dev = info->device, p->pd = info->physical_device;
  p->stateDir = info->state_dir ? info->state_dir : "/tmp";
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
  const VkDescriptorSetLayoutBinding b[] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 5, li.pBindings = b;
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  mi.codeSize = sizeof kTestPassSpv, mi.pCode = kTestPassSpv;
  VkShaderModule module = VK_NULL_HANDLE;
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP, qi.queryCount = kSlots * 2;
  bool ok = p->vk.CreateSampler(p->dev, &si, nullptr, &p->sampler) == VK_SUCCESS &&
            p->vk.CreateDescriptorSetLayout(p->dev, &li, nullptr, &p->setLayout) == VK_SUCCESS;
  pl.setLayoutCount = 1, pl.pSetLayouts = &p->setLayout;
  ok = ok && p->vk.CreatePipelineLayout(p->dev, &pl, nullptr, &p->layout) == VK_SUCCESS &&
       p->vk.CreateShaderModule(p->dev, &mi, nullptr, &module) == VK_SUCCESS && p->vk.CreateQueryPool(p->dev, &qi, nullptr, &p->queries) == VK_SUCCESS;
  if (ok) {
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, ci.stage.module = module, ci.stage.pName = "main";
    ci.layout = p->layout;
    ok = p->vk.CreateComputePipelines(p->dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p->pipeline) == VK_SUCCESS;
  }
  if (module) p->vk.DestroyShaderModule(p->dev, module, nullptr);
  if (const char *e = std::getenv("SPATIALHUB_NEURAL_DUMP_AT")) p->dumpAt = std::atol(e);
  if (const char *e = std::getenv("SPATIALHUB_NEURAL_DUMP_DIR"); e && e[0]) p->dumpDir = e;
  else p->dumpDir = p->stateDir;
  if (!ok) {
    p->log("could not make the test pass on %s: staying out", info->device_name ? info->device_name : "this card");
    destroyPlugin(p.release());
    return nullptr;
  }
  p->log("SpatialHub Neural " SHN_VERSION_TEXT " on %s: the hold with its test pass (no network yet) · dumps go to %s", info->device_name ? info->device_name : "?",
         p->dumpDir.c_str());
  return p.release();
}

void destroyPlugin(void *self) {
  Plugin *p = (Plugin *)self;
  if (!p) return;
  for (auto &w : p->works) freeWork(p, w.get());
  for (Dump &d : p->dumps) freeBuffer(p, &d.in), freeBuffer(p, &d.out);
  if (p->queries) p->vk.DestroyQueryPool(p->dev, p->queries, nullptr);
  if (p->pipeline) p->vk.DestroyPipeline(p->dev, p->pipeline, nullptr);
  if (p->layout) p->vk.DestroyPipelineLayout(p->dev, p->layout, nullptr);
  if (p->setLayout) p->vk.DestroyDescriptorSetLayout(p->dev, p->setLayout, nullptr);
  if (p->sampler) p->vk.DestroySampler(p->dev, p->sampler, nullptr);
  delete p;
}

void destroy(void *self) {
  Plugin *p = (Plugin *)self;
  p->log("closing: held before the upscaler %ld (the card ran %ld), after %ld (ran %ld)", p->held[0], p->ran[0], p->held[1], p->ran[1]);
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
  p->enabled = true, p->debug = 1, p->split = 0.5f, p->compare = true, p->editRight = false;
  const auto preset = [&](int i) {
    const presets::Strength &k = presets::kStrengths[i];
    p->strengthPreset = i, p->intensity = k.intensity, p->localTone = k.localTone, p->localStructure = k.localStructure, p->skinStructure = k.skinStructure;
  };
  preset(presets::kReference);
  p->style = 0;
  const std::string all = text ? text : "";
  size_t at = 0;
  while (at < all.size()) {
    size_t end = all.find('\n', at);
    if (end == std::string::npos) end = all.size();
    const std::string line = all.substr(at, end - at);
    at = end + 1;
    const size_t eq = line.find('=');
    if (eq == std::string::npos || trim(line)[0] == '#') continue;
    const std::string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
    if (k == "enabled") p->enabled = !(v == "0" || v == "no" || v == "off");
    /* a preset sets the four values and the intensity; a line after it changes one of them */
    else if (k == "preset" && presets::strengthNamed(v) >= 0) preset(presets::strengthNamed(v));
    else if (k == "intensity") p->intensity = std::min(4.0f, std::max(0.0f, (float)std::atof(v.c_str())));
    else if (k == "local_tone") p->localTone = std::min(4.0f, std::max(0.0f, (float)std::atof(v.c_str())));
    else if (k == "local_structure") p->localStructure = std::min(4.0f, std::max(0.0f, (float)std::atof(v.c_str())));
    else if (k == "skin_structure") p->skinStructure = std::min(4.0f, std::max(-1.0f, (float)std::atof(v.c_str())));
    else if (k == "style" && presets::styleNamed(v) >= 0) p->style = presets::styleNamed(v);
    else if (k == "compare") p->compare = v != "off";
    else if (k == "compare_split") p->split = std::min(1.0f, std::max(0.0f, (float)std::atof(v.c_str())));
    else if (k == "compare_side") p->editRight = v == "right";
    else if (k == "debug") p->debug = v == "identity" || v == "off" ? 0 : v == "insets" ? 2 : 1;
  }
  char line[64] = "compare off";
  if (p->compare) std::snprintf(line, sizeof line, "compare line at %.2f, the edit %s of it", p->split, p->editRight ? "right" : "left");
  p->log("settings: %s · test pass %s · %s · for the network: strength «%s» (intensity %.2f, local tone %.2f, local structure %.2f, skin "
         "%.2f), style «%s»",
         p->enabled ? "on" : "off", p->debug == 0 ? "identity" : p->debug == 2 ? "tint and insets" : "tint", line,
         presets::kStrengths[p->strengthPreset].name, p->intensity, p->localTone, p->localStructure, p->skinStructure, presets::kStyles[p->style].name);
}

uint32_t record(void *self, const ShnFrame *f) {
  Plugin *p = (Plugin *)self;
  if (!p->enabled || !f || f->struct_size < sizeof(ShnFrame) || f->color.image == VK_NULL_HANDLE) return SHN_RECORD_NOTHING;
  const uint32_t si = f->stage == SHN_STAGE_AFTER_UPSCALER ? 1 : 0;
  const VkCommandBuffer cb = f->command_buffer;
  const VkImageUsageFlags both = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  if ((f->color.usage & both) != both || f->color.samples != VK_SAMPLE_COUNT_1_BIT) {
    p->refused++;
    if (!p->toldUsage) p->toldUsage = true, p->log("refused: the game's colour (format %d, usage 0x%x, %d samples) cannot be copied both ways", (int)f->color.format,
                                                   (unsigned)f->color.usage, (int)f->color.samples);
    return SHN_RECORD_NOTHING;
  }
  const bool sameFormat = f->color.format == VK_FORMAT_R16G16B16A16_SFLOAT;
  if (!sameFormat) {
    /* a blit converts, and wants a queue that draws and a format that takes it */
    if (f->queue_flags && !(f->queue_flags & VK_QUEUE_GRAPHICS_BIT)) {
      p->refused++;
      if (!p->toldQueue) p->toldQueue = true, p->log("refused: the colour is format %d and this command buffer's queue cannot blit", (int)f->color.format);
      return SHN_RECORD_NOTHING;
    }
    if (!formatHas(p, f->color.format, VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
      p->refused++;
      if (!p->toldFormat) p->toldFormat = true, p->log("refused: the card cannot blit to and from the colour's format %d", (int)f->color.format);
      return SHN_RECORD_NOTHING;
    }
  }
  Shape s;
  s.stage = f->stage, s.format = f->color.format, s.extent = f->color.extent;
  const bool depthOk = f->depth.image != VK_NULL_HANDLE && (f->depth.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) && f->depth.samples == VK_SAMPLE_COUNT_1_BIT &&
                       depthModeOf(f->depth.format) != 0;
  if (depthOk) s.depthMode = depthModeOf(f->depth.format), s.depthExtent = f->depth.extent;
  s.hasMotion = f->motion.image != VK_NULL_HANDLE && (f->motion.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) && f->motion.samples == VK_SAMPLE_COUNT_1_BIT &&
                (!f->queue_flags || (f->queue_flags & VK_QUEUE_GRAPHICS_BIT)) &&
                formatHas(p, f->motion.format, VK_FORMAT_FEATURE_BLIT_SRC_BIT) && f->motion.extent.width > 1;
  Work *w = workFor(p, s);
  if (!w) return SHN_RECORD_NOTHING;
  if (!p->toldShape || w->usedFrame == 0)
    p->toldShape = true, p->log("%s the upscaler: colour %ux%u format %d (%s) · depth %s · motion vectors %s",
                                si ? "after" : "before", s.extent.width, s.extent.height, (int)s.format, sameFormat ? "copied" : "blitted to RGBA16F and back",
                                s.depthMode ? "held" : "none", s.hasMotion ? "held" : "none");
  w->usedFrame = f->frame + 1, w->usedAt = now();

  const uint64_t hold = ++p->holds;
  const uint32_t slot = (uint32_t)(hold % kSlots);
  if (p->slots[slot].pending) p->lost++;   /* its command buffer never ran, or 64 holds later it still has not */
  p->slots[slot] = {true, si, hold};

  /* a dump of this hold? */
  Dump &dump = p->dumps[si];
  bool dumping = false;
  if (!dump.pending && (p->dumpArmed[si] || (p->dumpAt >= 0 && p->held[si] == p->dumpAt))) {
    freeBuffer(p, &dump.in), freeBuffer(p, &dump.out);
    const VkDeviceSize bytes = (VkDeviceSize)s.extent.width * s.extent.height * 8;
    if (makeBuffer(p, &dump.in, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true) && makeBuffer(p, &dump.out, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true)) {
      dumping = true;
      dump.pending = true, dump.stage = f->stage, dump.slot = slot, dump.hold = hold, dump.extent = s.extent, dump.format = s.format, dump.at = now();
    }
    p->dumpArmed[si] = false;
  }

  const VkPipelineStageFlags kAll = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, kCopy = VK_PIPELINE_STAGE_TRANSFER_BIT, kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  p->vk.CmdResetQueryPool(cb, p->queries, slot * 2, 2);
  p->vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, p->queries, slot * 2);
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
  /* compare off: the line at the right edge with the edit on its left, which is the whole picture */
  params.split = p->compare ? p->split : 1.0f, params.side = p->compare && p->editRight ? 1.0f : 0.0f;
  params.white = s.format == VK_FORMAT_R16G16B16A16_SFLOAT || s.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || s.format == VK_FORMAT_R32G32B32A32_SFLOAT ? 2.0f : 1.0f;
  p->vk.CmdUpdateBuffer(cb, w->params.buffer, 0, sizeof params, &params);
  sync(p, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT);
  p->vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
  p->vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &w->set, 0, nullptr);
  p->vk.CmdDispatch(cb, (s.extent.width + 7) / 8, (s.extent.height + 7) / 8, 1);
  sync(p, cb, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCopy, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  /* back over the game's colour, in place */
  transfer(p, cb, w->out.image, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R16G16B16A16_SFLOAT, f->color.image, layoutOf(f->color), f->color.format, s.extent, s.extent);
  if (dumping) {
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {s.extent.width, s.extent.height, 1};
    p->vk.CmdCopyImageToBuffer(cb, w->in.image, VK_IMAGE_LAYOUT_GENERAL, dump.in.buffer, 1, &r);
    p->vk.CmdCopyImageToBuffer(cb, w->out.image, VK_IMAGE_LAYOUT_GENERAL, dump.out.buffer, 1, &r);
  }
  /* and what comes next, the upscaler's kernels first, sees it */
  sync(p, cb, kCopy, VK_ACCESS_TRANSFER_WRITE_BIT, kAll, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
  p->vk.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, p->queries, slot * 2 + 1);
  p->held[si]++;
  return SHN_RECORD_DONE | SHN_RECORD_COMPUTE_STATE;
}

void writeDump(Plugin *p, Dump &d) {
  char base[600];
  snprintf(base, sizeof base, "%s/neural-%d-%s-%llu", p->dumpDir.c_str(), (int)getpid(), d.stage == SHN_STAGE_AFTER_UPSCALER ? "after" : "before",
           (unsigned long long)d.hold);
  const size_t bytes = (size_t)d.extent.width * d.extent.height * 8;
  bool ok = true;
  for (int k = 0; k < 2; k++) {
    const std::string path = std::string(base) + (k ? "-out.rgba16f" : "-in.rgba16f");
    FILE *f = fopen(path.c_str(), "wb");
    ok = ok && f && fwrite(k ? d.out.mapped : d.in.mapped, 1, bytes, f) == bytes;
    if (f) fclose(f);
  }
  if (FILE *f = fopen((std::string(base) + ".json").c_str(), "w")) {
    fprintf(f, "{\"format\": \"spatialhub-neural-dump\", \"version\": 1, \"stage\": \"%s\", \"hold\": %llu, \"width\": %u, \"height\": %u, "
               "\"game_format\": %d, \"files\": {\"in\": \"in.rgba16f\", \"out\": \"out.rgba16f\"}}\n",
            d.stage == SHN_STAGE_AFTER_UPSCALER ? "after" : "before", (unsigned long long)d.hold, d.extent.width, d.extent.height, (int)d.format);
    fclose(f);
  }
  p->dumpsWritten++;
  p->log("dump of hold %llu %s the upscaler (%ux%u): %s-{in,out}.rgba16f%s", (unsigned long long)d.hold, d.stage == SHN_STAGE_AFTER_UPSCALER ? "after" : "before",
         d.extent.width, d.extent.height, base, ok ? "" : " (INCOMPLETE: could not write)");
}

void present(void *self, uint64_t frame) {
  Plugin *p = (Plugin *)self;
  p->frame = frame;
  /* which holds the card has run: both of their timestamps are there */
  for (uint32_t i = 0; i < kSlots; i++) {
    Plugin::Slot &s = p->slots[i];
    if (!s.pending) continue;
    uint64_t v[4] = {};
    const VkResult r = p->vk.GetQueryPoolResults(p->dev, p->queries, i * 2, 2, sizeof v, v, 16, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (r != VK_SUCCESS || !v[1] || !v[3]) continue;
    s.pending = false;
    const double ms = (double)(v[2] - v[0]) * p->nsPerTick * 1e-6;
    p->ran[s.stage]++;
    p->gpuSum[s.stage] += ms, p->gpuN[s.stage]++, p->gpuMax[s.stage] = std::max(p->gpuMax[s.stage], ms);
    p->gpuLast[s.stage] = ms;
    for (Dump &d : p->dumps)
      if (d.pending && d.slot == i && d.hold == s.hold) {
        writeDump(p, d);
        d.pending = false;   /* its buffers are freed with the next dump, or at the end */
      }
  }
  const double t = now();
  for (Dump &d : p->dumps)
    if (d.pending && t - d.at > 10.0) {
      d.pending = false;
      p->log("the dump of hold %llu was dropped: its command buffer did not run within 10 s", (unsigned long long)d.hold);
    }
  if (t - p->dumpLooked >= 1.0) {
    p->dumpLooked = t;
    const std::string trigger = p->stateDir + "/neural-dump";
    if (access(trigger.c_str(), F_OK) == 0) {
      unlink(trigger.c_str());
      p->dumpArmed[0] = p->dumpArmed[1] = true;
      p->log("dump asked for (%s): the next hold of each stage", trigger.c_str());
    }
    /* what no frame has used for a long while (another render size) goes; never anything a command buffer may still use */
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
  const int n = snprintf(out, size,
                         "plugin: held before %ld (the card ran %ld; pass on the GPU mean %.3f ms, max %.3f ms), after %ld (ran %ld; mean %.3f ms, max %.3f ms) · "
                         "lost %ld · refused %ld · dumps %d",
                         p->held[0], p->ran[0], p->gpuN[0] ? p->gpuSum[0] / (double)p->gpuN[0] : 0.0, p->gpuMax[0], p->held[1], p->ran[1],
                         p->gpuN[1] ? p->gpuSum[1] / (double)p->gpuN[1] : 0.0, p->gpuMax[1], p->lost, p->refused, p->dumpsWritten);
  for (int k = 0; k < 2; k++) p->gpuSum[k] = 0.0, p->gpuN[k] = 0, p->gpuMax[k] = 0.0;
  return n;
}

const ShnPlugin kPlugin = {sizeof(ShnPlugin), SHN_ABI_VERSION, "SpatialHub Neural", SHN_VERSION_TEXT, nullptr, create, destroy, configure, record, present, status};

}  // namespace

extern "C" __attribute__((visibility("default"))) const ShnPlugin *shn_plugin_entry(uint32_t host_abi) {
  return host_abi == SHN_ABI_VERSION ? &kPlugin : nullptr;
}
