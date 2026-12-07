/* remote.cpp — see remote.h. */
#include "remote.h"

#include <dlfcn.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>

namespace remote {

namespace {

double now() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
uint64_t alignUp(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

#define REMOTE_FUNCTIONS(F)                                                                                                          \
  F(DestroyDevice) F(GetDeviceQueue) F(CreateCommandPool) F(DestroyCommandPool) F(AllocateCommandBuffers) F(ResetCommandBuffer)     \
  F(BeginCommandBuffer) F(EndCommandBuffer) F(QueueSubmit) F(DeviceWaitIdle) F(CreateSemaphore) F(DestroySemaphore)               \
  F(GetSemaphoreCounterValue) F(CreateBuffer) F(DestroyBuffer) F(GetBufferMemoryRequirements) F(BindBufferMemory) F(AllocateMemory) \
  F(FreeMemory) F(GetMemoryHostPointerPropertiesEXT) F(CreateDescriptorSetLayout) F(DestroyDescriptorSetLayout)                    \
  F(CreatePipelineLayout) F(DestroyPipelineLayout) F(CreateShaderModule) F(DestroyShaderModule) F(CreateComputePipelines)          \
  F(DestroyPipeline) F(CreateDescriptorPool) F(DestroyDescriptorPool) F(AllocateDescriptorSets) F(UpdateDescriptorSets)            \
  F(CreateQueryPool) F(DestroyQueryPool) F(GetQueryPoolResults) F(CmdResetQueryPool) F(CmdWriteTimestamp) F(CmdCopyBuffer)         \
  F(CmdFillBuffer) F(CmdUpdateBuffer) F(CmdPipelineBarrier) F(CmdBindPipeline) F(CmdBindDescriptorSets) F(CmdDispatch)

struct Fn {
#define F(name) PFN_vk##name name = nullptr;
  REMOTE_FUNCTIONS(F)
#undef F
};

struct Buf {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  uint64_t size = 0;
};

/* the network needs these on (upstream's DeviceRequirements without its tool's, as viewer.cpp asks the viewer for them),
   and the ring needs host memory imported and timeline semaphores */
struct Chain {
  VkPhysicalDeviceFeatures2 core{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceCudaKernelLaunchFeaturesNV cuda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceCooperativeMatrix2FeaturesNV matrix2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
  VkPhysicalDeviceShaderFloat8FeaturesEXT float8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
  void link() {
    core.pNext = &v11, v11.pNext = &v12, v12.pNext = &v13, v13.pNext = &cuda;
    cuda.pNext = &matrix, matrix.pNext = &matrix2, matrix2.pNext = &float8, float8.pNext = nullptr;
  }
  void want() {
    core.features.shaderInt16 = core.features.shaderInt64 = VK_TRUE;
    v11.storageBuffer16BitAccess = v11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    v12.storageBuffer8BitAccess = v12.uniformAndStorageBuffer8BitAccess = v12.shaderFloat16 = v12.shaderInt8 = VK_TRUE;
    v12.vulkanMemoryModel = v12.vulkanMemoryModelDeviceScope = v12.bufferDeviceAddress = v12.timelineSemaphore = VK_TRUE;
    v13.subgroupSizeControl = v13.computeFullSubgroups = v13.synchronization2 = v13.maintenance4 = VK_TRUE;
    cuda.cudaKernelLaunchFeatures = VK_TRUE;
    matrix.cooperativeMatrix = VK_TRUE;
    matrix2.cooperativeMatrixWorkgroupScope = matrix2.cooperativeMatrixFlexibleDimensions = matrix2.cooperativeMatrixReductions = VK_TRUE;
    matrix2.cooperativeMatrixConversions = matrix2.cooperativeMatrixPerElementOperations = matrix2.cooperativeMatrixTensorAddressing = VK_TRUE;
    matrix2.cooperativeMatrixBlockLoads = VK_TRUE;
    float8.shaderFloat8 = float8.shaderFloat8CooperativeMatrix = VK_TRUE;
  }
  bool hasAll() const {
    return core.features.shaderInt16 && core.features.shaderInt64 && v11.storageBuffer16BitAccess && v11.uniformAndStorageBuffer16BitAccess &&
           v12.storageBuffer8BitAccess && v12.uniformAndStorageBuffer8BitAccess && v12.shaderFloat16 && v12.shaderInt8 && v12.vulkanMemoryModel &&
           v12.vulkanMemoryModelDeviceScope && v12.bufferDeviceAddress && v12.timelineSemaphore && v13.subgroupSizeControl && v13.computeFullSubgroups &&
           v13.synchronization2 && v13.maintenance4 && cuda.cudaKernelLaunchFeatures && matrix.cooperativeMatrix && matrix2.cooperativeMatrixWorkgroupScope &&
           matrix2.cooperativeMatrixFlexibleDimensions && matrix2.cooperativeMatrixReductions && matrix2.cooperativeMatrixConversions &&
           matrix2.cooperativeMatrixPerElementOperations && matrix2.cooperativeMatrixTensorAddressing && matrix2.cooperativeMatrixBlockLoads &&
           float8.shaderFloat8 && float8.shaderFloat8CooperativeMatrix;
  }
};
const char *const kExtensions[] = {VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME,
                                   VK_EXT_SHADER_FLOAT8_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};

}  // namespace

Layout layoutFor(uint32_t width, uint32_t height, uint64_t align) {
  Layout l;
  l.width = width, l.height = height;
  const uint64_t pixels = (uint64_t)width * height;
  l.inputHeads = 0;
  l.resultHeads = kRing * 16;
  l.input = 65536;
  l.inputStride = alignUp(pixels * kSentWords * 4, 65536);
  l.result = l.input + kRing * l.inputStride;
  l.resultStride = alignUp(pixels * kBackWords * 4, 65536);
  l.size = alignUp(l.result + kRing * l.resultStride, std::max<uint64_t>(align, 4096));
  return l;
}
Ring::~Ring() { std::free(pages); }

offload::Link readLink(const std::string &pci) {
  const auto read = [](const std::string &path) {
    std::string v;
    if (FILE *f = std::fopen(path.c_str(), "r")) {
      char b[64] = {};
      if (std::fgets(b, sizeof b, f)) v = b;
      std::fclose(f);
    }
    return v;
  };
  const auto gen = [](const std::string &speed) {
    const double gts = std::atof(speed.c_str());
    return gts >= 60 ? 6 : gts >= 30 ? 5 : gts >= 15 ? 4 : gts >= 7 ? 3 : gts >= 4 ? 2 : gts > 0 ? 1 : 0;
  };
  const std::string dev = "/sys/bus/pci/devices/" + pci;
  int g = gen(read(dev + "/max_link_speed"));
  /* the slot: the bridge above the card */
  if (char *real = realpath(dev.c_str(), nullptr)) {
    std::string up = real;
    std::free(real);
    up = up.substr(0, up.rfind('/'));
    const int slot = gen(read(up + "/max_link_speed"));
    if (slot > 0 && (g == 0 || slot < g)) g = slot;
  }
  const int width = std::atoi(read(dev + "/current_link_width").c_str());
  return offload::linkOf(g, width);
}
std::shared_ptr<Ring> makeRing(uint32_t width, uint32_t height, uint64_t align) {
  static std::atomic<uint64_t> serials{0};
  auto r = std::make_shared<Ring>();
  r->layout = layoutFor(width, height, align);
  r->pages = std::aligned_alloc(std::max<uint64_t>(align, 4096), r->layout.size);
  if (!r->pages) return nullptr;
  std::memset(r->pages, 0, r->layout.size);
  r->serial = ++serials;
  return r;
}

/* ---------------------------------------------------------------------------------------------------------------- */

struct Remote::Impl {
  Options o;
  void *driver = nullptr;
  bool viaLoader = false;
  PFN_vkGetInstanceProcAddr gipa = nullptr;
  PFN_vkGetDeviceProcAddr gdpa = nullptr;
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties memory{};
  double nsPerTick = 1.0;
  Fn fn;
  uint32_t computeFamily = 0, transferFamily = 0;
  VkQueue compute = VK_NULL_HANDLE, transfer = VK_NULL_HANDLE;
  VkCommandPool computePool = VK_NULL_HANDLE, transferPool = VK_NULL_HANDLE;
  VkCommandBuffer runCb[2] = {}, inCb[2] = {};
  VkSemaphore inSem = VK_NULL_HANDLE, runSem = VK_NULL_HANDLE;
  uint64_t inValue = 0, runValue = 0;
  VkQueryPool runQueries = VK_NULL_HANDLE, inQueries = VK_NULL_HANDLE;
  bool transferTimed = true;
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pre = VK_NULL_HANDLE, blend = VK_NULL_HANDLE;

  /* the ring as this card sees it */
  struct Imported {
    std::shared_ptr<Ring> ring;
    Buf buf;
  };
  std::mutex ringMutex;
  std::shared_ptr<Ring> wantRing;   /* attach()'s, taken by the worker */
  Imported ring;                    /* the worker's */
  std::vector<Imported> oldRings;   /* let go once idle */

  /* one field size's buffers: the input copied in, the answer before it goes back, the parameters; two of each */
  struct Size {
    uint32_t width = 0, height = 0;
    Buf sent[2], back[2], params[2];
    VkDescriptorPool pool = VK_NULL_HANDLE;
    struct Sets {
      uint64_t serial = 0;
      VkDescriptorSet set[2][2] = {};   /* [buffer][pre · blend] */
    };
    std::vector<Sets> sets;
  } size;

  /* the network */
  std::mutex netMutex;
  std::unique_ptr<nrnet::Network> net;
  std::string model = "official";
  int chain = 0;
  uint64_t runs = 0;
  bool uploadsInRun = false;

  /* the holds' parameters */
  std::mutex jobsMutex;
  struct Job {
    uint32_t seq = 0;
    std::vector<uint8_t> params;
  };
  std::deque<Job> jobs;

  /* the worker */
  std::thread worker;
  std::atomic<bool> stop{false};
  uint32_t lastTaken = 0;
  struct InFlight {
    bool active = false;
    uint32_t seq = 0, slot = 0, idx = 0;
    uint64_t value = 0;
    nrnet::Entry *entry = nullptr;
    std::vector<uint8_t> params;
    double seenAt = 0.0;
    bool uploads = false;
  } in, run;

  /* numbers */
  std::mutex numbersMutex;
  Numbers sum;
  long inN = 0, runN = 0;
  double lastUp = 0.0, lastDown = 0.0;
  long totalDone = 0;

  void log(const char *fmt, ...) __attribute__((format(printf, 2, 3))) {
    if (!o.log) return;
    char line[700];
    int n = std::snprintf(line, sizeof line, "[remote] ");
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line + n, sizeof line - (size_t)n, fmt, ap);
    va_end(ap);
    o.log(o.logContext, line);
  }

  uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < memory.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & want) == want) return i;
    return UINT32_MAX;
  }
  bool makeBuf(Buf *b, uint64_t bytes, VkBufferUsageFlags usage) {
    const uint32_t families[2] = {computeFamily, transferFamily};
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = std::max<uint64_t>(bytes, 16), ci.usage = usage;
    ci.sharingMode = computeFamily != transferFamily ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    ci.queueFamilyIndexCount = computeFamily != transferFamily ? 2 : 0, ci.pQueueFamilyIndices = families;
    if (fn.CreateBuffer(dev, &ci, nullptr, &b->buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements mr{};
    fn.GetBufferMemoryRequirements(dev, b->buffer, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size, ai.memoryTypeIndex = memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX || fn.AllocateMemory(dev, &ai, nullptr, &b->memory) != VK_SUCCESS) return false;
    b->size = bytes;
    return fn.BindBufferMemory(dev, b->buffer, b->memory, 0) == VK_SUCCESS;
  }
  void freeBuf(Buf *b) {
    if (b->buffer) fn.DestroyBuffer(dev, b->buffer, nullptr);
    if (b->memory) fn.FreeMemory(dev, b->memory, nullptr);
    *b = Buf{};
  }
  bool importRing(Imported *out, const std::shared_ptr<Ring> &r) {
    const uint32_t families[2] = {computeFamily, transferFamily};
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.pNext = &ext, ci.size = r->layout.size, ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = computeFamily != transferFamily ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    ci.queueFamilyIndexCount = computeFamily != transferFamily ? 2 : 0, ci.pQueueFamilyIndices = families;
    Buf b;
    if (fn.CreateBuffer(dev, &ci, nullptr, &b.buffer) != VK_SUCCESS) return false;
    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VkMemoryRequirements mr{};
    fn.GetBufferMemoryRequirements(dev, b.buffer, &mr);
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, imp.pHostPointer = r->pages;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &imp, ai.allocationSize = r->layout.size;
    if (fn.GetMemoryHostPointerPropertiesEXT(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, r->pages, &hp) != VK_SUCCESS ||
        (ai.memoryTypeIndex = memoryType(mr.memoryTypeBits & hp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) == UINT32_MAX ||
        fn.AllocateMemory(dev, &ai, nullptr, &b.memory) != VK_SUCCESS || fn.BindBufferMemory(dev, b.buffer, b.memory, 0) != VK_SUCCESS) {
      freeBuf(&b);
      return false;
    }
    b.size = r->layout.size;
    out->ring = r, out->buf = b;
    return true;
  }

  void barrier(VkCommandBuffer cb, VkPipelineStageFlags from, VkAccessFlags fromAccess, VkPipelineStageFlags to, VkAccessFlags toAccess) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = fromAccess, mb.dstAccessMask = toAccess;
    fn.CmdPipelineBarrier(cb, from, to, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  bool shapeFor(uint32_t w, uint32_t h) {
    if (size.width == w && size.height == h) return true;
    fn.DeviceWaitIdle(dev);
    freeSize();
    const uint64_t pixels = (uint64_t)w * h;
    bool ok = true;
    for (int i = 0; i < 2 && ok; i++)
      ok = makeBuf(&size.sent[i], pixels * kSentWords * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) &&
           makeBuf(&size.back[i], pixels * kBackWords * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT) &&
           makeBuf(&size.params[i], alignUp(o.paramsBytes, 16), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * 64}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 64, pi.poolSizeCount = 2, pi.pPoolSizes = sizes;
    ok = ok && fn.CreateDescriptorPool(dev, &pi, nullptr, &size.pool) == VK_SUCCESS;
    if (!ok) {
      log("no memory on this card for a %ux%u field", w, h);
      freeSize();
      return false;
    }
    size.width = w, size.height = h;
    return true;
  }
  void freeSize() {
    for (int i = 0; i < 2; i++) freeBuf(&size.sent[i]), freeBuf(&size.back[i]), freeBuf(&size.params[i]);
    if (size.pool) fn.DestroyDescriptorPool(dev, size.pool, nullptr);
    size = Size{};
  }
  /* the two sets an entry of the network uses with buffer `idx`; made once (16 entries at most: then made again) */
  VkDescriptorSet *setsFor(nrnet::Entry *e, uint32_t idx) {
    for (auto &s : size.sets)
      if (s.serial == e->serial) return s.set[idx];
    if (size.sets.size() >= 16) return nullptr;
    Size::Sets s;
    s.serial = e->serial;
    const VkDescriptorSetLayout layouts[4] = {setLayout, setLayout, setLayout, setLayout};
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = size.pool, ai.descriptorSetCount = 4, ai.pSetLayouts = layouts;
    if (fn.AllocateDescriptorSets(dev, &ai, &s.set[0][0]) != VK_SUCCESS) return nullptr;
    for (uint32_t i = 0; i < 2; i++)
      for (int k = 0; k < 2; k++) {
        const VkDescriptorBufferInfo params{size.params[i].buffer, 0, VK_WHOLE_SIZE}, net{k == 0 ? e->features : e->head, 0, VK_WHOLE_SIZE},
            sent{size.sent[i].buffer, 0, VK_WHOLE_SIZE}, back{size.back[i].buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wr[4]{};
        for (int j = 0; j < 4; j++) wr[j].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr[j].dstSet = s.set[i][k], wr[j].descriptorCount = 1;
        wr[0].dstBinding = 2, wr[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, wr[0].pBufferInfo = &params;
        wr[1].dstBinding = 5, wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[1].pBufferInfo = &net;
        wr[2].dstBinding = 14, wr[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[2].pBufferInfo = &sent;
        wr[3].dstBinding = 15, wr[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[3].pBufferInfo = &back;
        fn.UpdateDescriptorSets(dev, 4, wr, 0, nullptr);
      }
    size.sets.push_back(s);
    return size.sets.back().set[idx];
  }

  VkPipeline pipeline(const uint32_t *code, size_t bytes) {
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = bytes, mi.pCode = code;
    VkShaderModule module = VK_NULL_HANDLE;
    if (fn.CreateShaderModule(dev, &mi, nullptr, &module) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, ci.stage.module = module, ci.stage.pName = "main";
    ci.layout = layout;
    VkPipeline p = VK_NULL_HANDLE;
    if (fn.CreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p) != VK_SUCCESS) p = VK_NULL_HANDLE;
    fn.DestroyShaderModule(dev, module, nullptr);
    return p;
  }

  uint64_t semValue(VkSemaphore s) {
    uint64_t v = 0;
    fn.GetSemaphoreCounterValue(dev, s, &v);
    return v;
  }

  /* the newest input slot whose numbers agree and that has not been taken */
  bool newest(uint32_t *seq, uint32_t *slot) {
    if (!ring.ring) return false;
    uint32_t best = 0, at = 0;
    for (uint32_t s = 0; s < kRing; s++) {
      const uint32_t begin = ring.ring->word(ring.ring->layout.inputHeads + s * 16), end = ring.ring->word(ring.ring->layout.inputHeads + s * 16 + 4);
      if (begin && begin == end && begin > lastTaken && begin % kRing == s && begin > best) best = begin, at = s;
    }
    if (!best) return false;
    *seq = best, *slot = at;
    return true;
  }
  bool jobOf(uint32_t seq, std::vector<uint8_t> *params) {
    std::lock_guard<std::mutex> lock(jobsMutex);
    for (auto &j : jobs)
      if (j.seq == seq) {
        *params = j.params;
        return true;
      }
    return false;
  }

  void submit(VkQueue q, VkCommandBuffer cb, VkSemaphore signal, uint64_t value, VkSemaphore wait, uint64_t waitValue) {
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.signalSemaphoreValueCount = 1, ti.pSignalSemaphoreValues = &value;
    ti.waitSemaphoreValueCount = wait ? 1 : 0, ti.pWaitSemaphoreValues = &waitValue;
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &ti;
    si.commandBufferCount = 1, si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1, si.pSignalSemaphores = &signal;
    si.waitSemaphoreCount = wait ? 1 : 0, si.pWaitSemaphores = &wait, si.pWaitDstStageMask = &stage;
    if (fn.QueueSubmit(q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) log("a submit failed");
  }

  /* the copy of an input slot from the computer's memory, on the transfer queue */
  void startIn(uint32_t seq, uint32_t slot, uint32_t idx, nrnet::Entry *e, std::vector<uint8_t> &&params, double seenAt) {
    VkCommandBuffer cb = inCb[idx];
    fn.ResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    fn.BeginCommandBuffer(cb, &bi);
    if (transferTimed) fn.CmdResetQueryPool(cb, inQueries, idx * 2, 2), fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, inQueries, idx * 2);
    const uint64_t bytes = (uint64_t)size.width * size.height * kSentWords * 4;
    const VkBufferCopy r{ring.ring->layout.input + slot * ring.ring->layout.inputStride, 0, bytes};
    fn.CmdCopyBuffer(cb, ring.buf.buffer, size.sent[idx].buffer, 1, &r);
    if (transferTimed) fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, inQueries, idx * 2 + 1);
    fn.EndCommandBuffer(cb);
    submit(transfer, cb, inSem, ++inValue, VK_NULL_HANDLE, 0);
    in = InFlight{true, seq, slot, idx, inValue, e, std::move(params), seenAt, false};
  }

  /* the network on what came in, and its answer back into the ring */
  void startRun() {
    run = in;
    in.active = false;
    VkCommandBuffer cb = runCb[run.idx];
    fn.ResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    fn.BeginCommandBuffer(cb, &bi);
    const uint32_t q0 = run.idx * 4;
    fn.CmdResetQueryPool(cb, runQueries, q0, 4);
    fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, runQueries, q0);
    nrnet::Entry *e = run.entry;
    /* this card's padded field */
    std::vector<uint8_t> &params = run.params;
    if (o.fullWidthAt + 4 <= params.size()) std::memcpy(params.data() + o.fullWidthAt, &e->fullWidth, 4);
    if (o.fullHeightAt + 4 <= params.size()) std::memcpy(params.data() + o.fullHeightAt, &e->fullHeight, 4);
    if (o.blendScaleAt + 4 <= params.size()) std::memcpy(params.data() + o.blendScaleAt, &e->blendScale, 4);
    fn.CmdUpdateBuffer(cb, size.params[run.idx].buffer, 0, alignUp(std::min<size_t>(params.size(), size.params[run.idx].size), 4), params.data());
    run.uploads = net->flush(cb);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    VkDescriptorSet *sets = setsFor(e, run.idx);
    fn.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pre);
    fn.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[0], 0, nullptr);
    fn.CmdDispatch(cb, (e->fullWidth + 7) / 8, (e->fullHeight + 7) / 8, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    net->play(e, cb);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    fn.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, blend);
    fn.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[1], 0, nullptr);
    fn.CmdDispatch(cb, (size.width + 7) / 8, (size.height + 7) / 8, 1);
    fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, runQueries, q0 + 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, runQueries, q0 + 2);
    const Layout &l = ring.ring->layout;
    const uint64_t bytes = (uint64_t)size.width * size.height * kBackWords * 4;
    const VkBufferCopy r{0, l.result + run.slot * l.resultStride, bytes};
    fn.CmdCopyBuffer(cb, size.back[run.idx].buffer, ring.buf.buffer, 1, &r);
    const uint64_t head = l.resultHeads + run.slot * 16;
    fn.CmdFillBuffer(cb, ring.buf.buffer, head + 4, 4, size.width);
    fn.CmdFillBuffer(cb, ring.buf.buffer, head + 8, 4, size.height);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    /* the hold's number last: the card that shows the frame takes the answer by it */
    fn.CmdFillBuffer(cb, ring.buf.buffer, head, 4, run.seq);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, runQueries, q0 + 3);
    fn.EndCommandBuffer(cb);
    submit(compute, cb, runSem, ++runValue, inSem, run.value);
    run.value = runValue;
    run.active = true;
    e->usedFrame = runs + 1, e->usedAt = now();
  }

  void finishRun() {
    run.active = false;
    uint64_t t[4]{};
    double netMs = 0.0, outMs = 0.0;
    if (fn.GetQueryPoolResults(dev, runQueries, run.idx * 4, 4, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
      netMs = (double)(t[1] - t[0]) * nsPerTick * 1e-6, outMs = (double)(t[3] - t[2]) * nsPerTick * 1e-6;
    double inMs = 0.0;
    uint64_t u[2]{};
    if (transferTimed && fn.GetQueryPoolResults(dev, inQueries, run.idx * 2, 2, sizeof u, u, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
      inMs = (double)(u[1] - u[0]) * nsPerTick * 1e-6;
    const double pixels = (double)size.width * size.height;
    std::lock_guard<std::mutex> lock(numbersMutex);
    sum.done++, totalDone++;
    sum.inMs += inMs, sum.netMs += netMs, sum.outMs += outMs, sum.latencyMs += (now() - run.seenAt) * 1000.0;
    if (inMs > 0.0) lastUp = pixels * kSentWords * 4 / (inMs * 1e-3);
    if (outMs > 0.0) lastDown = pixels * kBackWords * 4 / (outMs * 1e-3);
    runs++;
    net->present(runs, run.uploads);
  }

  void loop() {
    while (!stop.load()) {
      bool moved = false;
      {
        std::lock_guard<std::mutex> netLock(netMutex);
        /* a new ring: once nothing of this card is in flight */
        {
          std::lock_guard<std::mutex> lock(ringMutex);
          if (wantRing && wantRing != ring.ring && !in.active && !run.active) {
            Imported next;
            if (importRing(&next, wantRing)) {
              if (ring.ring) oldRings.push_back(ring);
              ring = next;
              wantRing.reset();
              for (auto &old : oldRings) freeBuf(&old.buf);
              oldRings.clear();
            } else {
              log("this card cannot import the ring's %llu MB of the computer's memory", (unsigned long long)(wantRing->layout.size >> 20));
              wantRing.reset();
            }
          }
        }
        if (run.active && semValue(runSem) >= run.value) finishRun(), moved = true;
        if (in.active && !run.active && semValue(inSem) >= in.value) {
          /* written over while it was copied: dropped */
          const uint32_t begin = ring.ring->word(ring.ring->layout.inputHeads + in.slot * 16);
          if (begin != in.seq) {
            in.active = false;
            std::lock_guard<std::mutex> lock(numbersMutex);
            sum.torn++;
          } else {
            startRun();
          }
          moved = true;
        }
        uint32_t seq = 0, slot = 0;
        if (!in.active && net && newest(&seq, &slot)) {
          const double seenAt = now();
          lastTaken = seq;
          std::vector<uint8_t> params;
          nrnet::Entry *e = nullptr;
          const Layout &l = ring.ring->layout;
          if (jobOf(seq, &params) && shapeFor(l.width, l.height)) e = net->want(l.width, l.height, chain, computeFamily, model);
          const uint32_t idx = run.active ? 1 - run.idx : 0;
          if (e && setsFor(e, idx)) {
            startIn(seq, slot, idx, e, std::move(params), seenAt);
          } else {
            std::lock_guard<std::mutex> lock(numbersMutex);
            (e ? sum.skipped : sum.loading)++;
          }
          moved = true;
        }
      }
      if (!moved) usleep(120);
    }
  }
};

/* ---------------------------------------------------------------------------------------------------------------- */

namespace {
PFN_vkVoidFunction deviceProc(void *context, const char *name) {
  auto *m = (Remote::Impl *)context;
  return m->gdpa(m->dev, name);
}
PFN_vkVoidFunction instanceProc(void *context, const char *name) {
  auto *m = (Remote::Impl *)context;
  return m->gipa(m->inst, name);
}
void netLog(void *context, const char *line) {
  auto *m = (Remote::Impl *)context;
  if (m->o.log) {
    std::string s = std::string("[remote] ") + line;
    m->o.log(m->o.logContext, s.c_str());
  }
}
}  // namespace

std::unique_ptr<Remote> Remote::open(const Options &options, std::string *why) {
  const auto fail = [&](const std::string &w) -> std::unique_ptr<Remote> {
    if (why) *why = w;
    return nullptr;
  };
  auto r = std::unique_ptr<Remote>(new Remote());
  r->impl_ = std::make_unique<Impl>();
  Impl &m = *r->impl_;
  m.o = options;
  /* NVIDIA's driver itself, as the game's loader already has it: no layer of the game's sees this device. Without it
     (another driver's name in this container), the loader, whose implicit layers would then wrap it */
  m.driver = dlopen("libGLX_nvidia.so.0", RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
  if (!m.driver) m.driver = dlopen("libGLX_nvidia.so.0", RTLD_NOW | RTLD_LOCAL);
  if (m.driver) m.gipa = (PFN_vkGetInstanceProcAddr)dlsym(m.driver, "vk_icdGetInstanceProcAddr");
  if (!m.gipa) {
    if (m.driver) dlclose(m.driver);
    m.driver = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (m.driver) m.gipa = (PFN_vkGetInstanceProcAddr)dlsym(m.driver, "vkGetInstanceProcAddr");
    m.viaLoader = true;
  }
  if (!m.gipa) return fail("neither NVIDIA's Vulkan driver nor the Vulkan loader could be opened here");
  auto createInstance = (PFN_vkCreateInstance)m.gipa(VK_NULL_HANDLE, "vkCreateInstance");
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "SpatialHub Neural offload", app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ii.pApplicationInfo = &app;
  if (!createInstance || createInstance(&ii, nullptr, &m.inst) != VK_SUCCESS) return fail("the other card's Vulkan instance could not be made");
  const auto ip = [&](const char *name) { return m.gipa(m.inst, name); };
  auto enumerate = (PFN_vkEnumeratePhysicalDevices)ip("vkEnumeratePhysicalDevices");
  auto props2 = (PFN_vkGetPhysicalDeviceProperties2)ip("vkGetPhysicalDeviceProperties2");
  auto features2 = (PFN_vkGetPhysicalDeviceFeatures2)ip("vkGetPhysicalDeviceFeatures2");
  auto extensions = (PFN_vkEnumerateDeviceExtensionProperties)ip("vkEnumerateDeviceExtensionProperties");
  auto families = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)ip("vkGetPhysicalDeviceQueueFamilyProperties");
  auto memProps = (PFN_vkGetPhysicalDeviceMemoryProperties)ip("vkGetPhysicalDeviceMemoryProperties");
  auto createDevice = (PFN_vkCreateDevice)ip("vkCreateDevice");
  m.gdpa = (PFN_vkGetDeviceProcAddr)ip("vkGetDeviceProcAddr");
  if (!enumerate || !props2 || !features2 || !extensions || !families || !memProps || !createDevice || !m.gdpa) return fail("the driver lacks a function");
  uint32_t n = 0;
  enumerate(m.inst, &n, nullptr);
  std::vector<VkPhysicalDevice> pds(n);
  enumerate(m.inst, &n, pds.data());
  std::string refused;
  for (VkPhysicalDevice pd : pds) {
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDevicePCIBusInfoPropertiesEXT bus{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &id, id.pNext = &bus, bus.pNext = &host;
    props2(pd, &p2);
    if (p2.properties.vendorID != 0x10DE || !std::memcmp(id.deviceUUID, options.homeUuid, 16)) continue;
    char pci[32];
    std::snprintf(pci, sizeof pci, "%04x:%02x:%02x.%x", bus.pciDomain, bus.pciBus, bus.pciDevice, bus.pciFunction);
    if (!options.wantPci.empty() && options.wantPci != pci) continue;
    uint32_t ne = 0;
    extensions(pd, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> has(ne);
    extensions(pd, nullptr, &ne, has.data());
    std::string lacks;
    for (const char *want : kExtensions) {
      bool there = false;
      for (auto &e : has) there = there || !std::strcmp(e.extensionName, want);
      if (!there) lacks = want;
    }
    Chain c;
    c.link();
    features2(pd, &c.core);
    if (!lacks.empty() || !c.hasAll()) {
      refused = std::string(p2.properties.deviceName) + (lacks.empty() ? " lacks a feature the network uses" : " has no " + lacks) + ": an RTX 40 or newer is needed";
      continue;
    }
    m.pd = pd, r->name_ = p2.properties.deviceName, r->pci_ = pci;
    r->hostAlign_ = std::max<uint64_t>(4096, host.minImportedHostPointerAlignment);
    m.nsPerTick = p2.properties.limits.timestampPeriod;
    break;
  }
  if (!m.pd)
    return fail(!refused.empty() ? refused : options.wantPci.empty() ? "there is no other NVIDIA card" : "the card " + options.wantPci + " is not here");
  memProps(m.pd, &m.memory);
  uint32_t nf = 0;
  families(m.pd, &nf, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nf);
  families(m.pd, &nf, qf.data());
  m.computeFamily = m.transferFamily = UINT32_MAX;
  for (uint32_t i = 0; i < nf; i++)
    if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits && m.computeFamily == UINT32_MAX) m.computeFamily = i;
  for (uint32_t i = 0; i < nf; i++)
    if ((qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qf[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) && m.transferFamily == UINT32_MAX)
      m.transferFamily = i;
  if (m.computeFamily == UINT32_MAX) return fail("the other card has no compute queue with timestamps");
  if (m.transferFamily == UINT32_MAX) m.transferFamily = m.computeFamily;
  m.transferTimed = qf[m.transferFamily].timestampValidBits > 0;
  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qi[2]{};
  for (int i = 0; i < 2; i++) qi[i].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, qi[i].queueCount = 1, qi[i].pQueuePriorities = &prio;
  qi[0].queueFamilyIndex = m.computeFamily, qi[1].queueFamilyIndex = m.transferFamily;
  Chain c;
  c.link(), c.want();
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  di.pNext = &c.core;
  di.queueCreateInfoCount = m.transferFamily != m.computeFamily ? 2 : 1, di.pQueueCreateInfos = qi;
  di.enabledExtensionCount = (uint32_t)(sizeof kExtensions / sizeof kExtensions[0]), di.ppEnabledExtensionNames = kExtensions;
  if (createDevice(m.pd, &di, nullptr, &m.dev) != VK_SUCCESS) return fail("the device on " + r->name_ + " could not be made");
#define F(name) m.fn.name = (PFN_vk##name)m.gdpa(m.dev, "vk" #name);
  REMOTE_FUNCTIONS(F)
#undef F
#define F(name) \
  if (!m.fn.name) return fail("the device on " + r->name_ + " lacks vk" #name);
  REMOTE_FUNCTIONS(F)
#undef F
  m.fn.GetDeviceQueue(m.dev, m.computeFamily, 0, &m.compute);
  m.fn.GetDeviceQueue(m.dev, m.transferFamily, 0, &m.transfer);
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pi.queueFamilyIndex = m.computeFamily;
  bool ok = m.fn.CreateCommandPool(m.dev, &pi, nullptr, &m.computePool) == VK_SUCCESS;
  pi.queueFamilyIndex = m.transferFamily;
  ok = ok && m.fn.CreateCommandPool(m.dev, &pi, nullptr, &m.transferPool) == VK_SUCCESS;
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, ai.commandBufferCount = 2;
  ai.commandPool = m.computePool;
  ok = ok && m.fn.AllocateCommandBuffers(m.dev, &ai, m.runCb) == VK_SUCCESS;
  ai.commandPool = m.transferPool;
  ok = ok && m.fn.AllocateCommandBuffers(m.dev, &ai, m.inCb) == VK_SUCCESS;
  VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  si.pNext = &st;
  ok = ok && m.fn.CreateSemaphore(m.dev, &si, nullptr, &m.inSem) == VK_SUCCESS && m.fn.CreateSemaphore(m.dev, &si, nullptr, &m.runSem) == VK_SUCCESS;
  VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qp.queryType = VK_QUERY_TYPE_TIMESTAMP, qp.queryCount = 8;
  ok = ok && m.fn.CreateQueryPool(m.dev, &qp, nullptr, &m.runQueries) == VK_SUCCESS && m.fn.CreateQueryPool(m.dev, &qp, nullptr, &m.inQueries) == VK_SUCCESS;
  const VkDescriptorSetLayoutBinding b[] = {{2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                            {15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 4, li.pBindings = b;
  ok = ok && m.fn.CreateDescriptorSetLayout(m.dev, &li, nullptr, &m.setLayout) == VK_SUCCESS;
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1, pl.pSetLayouts = &m.setLayout;
  ok = ok && m.fn.CreatePipelineLayout(m.dev, &pl, nullptr, &m.layout) == VK_SUCCESS;
  if (ok) m.pre = m.pipeline(options.preSpv, options.preBytes), m.blend = m.pipeline(options.blendSpv, options.blendBytes);
  if (!ok || !m.pre || !m.blend) return fail("the passes could not be made on " + r->name_);
  m.log("%s (%s) ready: its own device through %s, a compute queue (family %u) and a copy queue (family %u)", r->name_.c_str(), r->pci_.c_str(),
        m.viaLoader ? "the Vulkan loader" : "NVIDIA's driver directly", m.computeFamily, m.transferFamily);
  m.worker = std::thread([&m] { m.loop(); });
  return r;
}

Remote::~Remote() {
  if (!impl_) return;
  Impl &m = *impl_;
  m.stop = true;
  if (m.worker.joinable()) m.worker.join();
  if (m.dev) {
    m.fn.DeviceWaitIdle(m.dev);
    m.net.reset();
    m.freeSize();
    m.freeBuf(&m.ring.buf);
    for (auto &old : m.oldRings) m.freeBuf(&old.buf);
    if (m.pre) m.fn.DestroyPipeline(m.dev, m.pre, nullptr);
    if (m.blend) m.fn.DestroyPipeline(m.dev, m.blend, nullptr);
    if (m.layout) m.fn.DestroyPipelineLayout(m.dev, m.layout, nullptr);
    if (m.setLayout) m.fn.DestroyDescriptorSetLayout(m.dev, m.setLayout, nullptr);
    if (m.runQueries) m.fn.DestroyQueryPool(m.dev, m.runQueries, nullptr);
    if (m.inQueries) m.fn.DestroyQueryPool(m.dev, m.inQueries, nullptr);
    if (m.inSem) m.fn.DestroySemaphore(m.dev, m.inSem, nullptr);
    if (m.runSem) m.fn.DestroySemaphore(m.dev, m.runSem, nullptr);
    if (m.computePool) m.fn.DestroyCommandPool(m.dev, m.computePool, nullptr);
    if (m.transferPool) m.fn.DestroyCommandPool(m.dev, m.transferPool, nullptr);
    m.fn.DestroyDevice(m.dev, nullptr);
  }
  if (m.inst) {
    auto destroy = (PFN_vkDestroyInstance)m.gipa(m.inst, "vkDestroyInstance");
    if (destroy) destroy(m.inst, nullptr);
  }
  /* the driver stays loaded: the game's loader holds it too */
}

bool Remote::startNetwork(const nrnet::Where &where, std::string *why) {
  Impl &m = *impl_;
  std::lock_guard<std::mutex> lock(m.netMutex);
  if (m.net) return true;
  try {
    nrhost::Owner owner;
    owner.context = &m, owner.log = netLog, owner.device_proc = deviceProc, owner.instance_proc = instanceProc;
    owner.whose = "the other card's device";
    m.net = std::make_unique<nrnet::Network>(owner, m.inst, m.pd, m.dev, where);
  } catch (const std::exception &e) {
    if (why) *why = e.what();
    return false;
  }
  m.model = where.name.empty() ? "official" : where.name;
  started_ = true;
  m.log("the network is on %s now: kernels from %s, the model «%s»", name_.c_str(), where.kernels.c_str(), m.model.c_str());
  return true;
}

void Remote::stopNetwork() {
  Impl &m = *impl_;
  std::lock_guard<std::mutex> lock(m.netMutex);
  if (!m.net) return;
  m.fn.DeviceWaitIdle(m.dev);
  m.in.active = m.run.active = false;
  m.size.sets.clear();   /* their entries go with the network; the pool is freed with its size */
  m.freeSize();
  m.net.reset();
  started_ = false;
  m.log("the network left %s", name_.c_str());
}

std::string Remote::networkState() {
  Impl &m = *impl_;
  std::lock_guard<std::mutex> lock(m.netMutex);
  if (!m.net) return "idle";
  if (m.net->busy()) return "loading";
  if (m.net->failed()) return "failed: " + m.net->failure();
  return "ready";
}

void Remote::setModel(const std::string &model, int chain) {
  Impl &m = *impl_;
  std::lock_guard<std::mutex> lock(m.netMutex);
  m.model = model.empty() ? "official" : model, m.chain = chain;
}

void Remote::attach(std::shared_ptr<Ring> ring) {
  Impl &m = *impl_;
  std::lock_guard<std::mutex> lock(m.ringMutex);
  if (ring != m.ring.ring) m.wantRing = std::move(ring);
}

void Remote::post(uint32_t seq, const void *params, size_t bytes) {
  Impl &m = *impl_;
  std::lock_guard<std::mutex> lock(m.jobsMutex);
  Impl::Job j;
  j.seq = seq;
  j.params.assign((const uint8_t *)params, (const uint8_t *)params + bytes);
  m.jobs.push_back(std::move(j));
  while (m.jobs.size() > 16) m.jobs.pop_front();
}

Numbers Remote::take() {
  Impl &m = *impl_;
  std::lock_guard<std::mutex> lock(m.numbersMutex);
  Numbers n = m.sum;
  if (n.done) n.inMs /= (double)n.done, n.netMs /= (double)n.done, n.outMs /= (double)n.done, n.latencyMs /= (double)n.done;
  n.upRate = m.lastUp, n.downRate = m.lastDown;
  m.sum = Numbers{};
  return n;
}

std::string Remote::said() {
  Impl &m = *impl_;
  char t[200];
  std::snprintf(t, sizeof t, "%s (%s): %ld answers", name_.c_str(), pci_.c_str(), m.totalDone);
  return t;
}

}  // namespace remote
