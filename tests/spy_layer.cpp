/* spy_layer.cpp — a Vulkan layer that only looks: what goes into the driver around the upscaler's evaluate.

   It is an EXPLICIT layer, turned on with VK_INSTANCE_LAYERS, so the loader puts it below every implicit layer: below
   SpatialHub's layer and below Neural Forge's. What it sees is what the card will run, whoever recorded it. For each
   command buffer that carries DLSS's kernel launches (vkCmdCuLaunchKernelNVX) it writes the buffer's commands, from a
   little before the first launch to a little after the last one, as a string of letters, and counts how many buffers of
   each shape went by. That answers, without reading anybody's code:

     - what Neural Forge records around the evaluate with its model on, and with its model switched off;
     - what this plugin records there; and, with both loaded, whether a frame ever carries both.

   Letters: L one of DLSS's launches (NVX) · K a launch through VK_NV_cuda_kernel_launch (a network's) · c image copy ·
   b blit · i image to buffer · u buffer to image · y buffer copy · d dispatch · P compute pipeline bound · S descriptor
   sets bound for compute · | barrier · U buffer update · F buffer fill · t timestamp · q query reset · C clear ·
   D draw · R render pass · X secondary buffers run. A count follows a letter that repeats; (K|)216 is a pair repeated.
   The part before the first L is in brackets.

   Use:   VK_ADD_LAYER_PATH=<folder with spy_layer.json> VK_INSTANCE_LAYERS=VK_LAYER_SHN_spy <game>
   Log:   $SHN_SPY_LOG, or /tmp/shn-spy-<pid>.log. A summary line every five seconds.
   It changes nothing, adds no command and takes no lock the driver could wait on. Not part of the plugin. */
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>

#ifndef VK_LAYER_EXPORT
#define VK_LAYER_EXPORT __attribute__((visibility("default")))
#endif

namespace {

double now() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

FILE *g_log = nullptr;
std::mutex g_mutex;
void say(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void say(const char *fmt, ...) {
  if (!g_log) {
    char path[300];
    const char *e = std::getenv("SHN_SPY_LOG");
    if (e && e[0]) snprintf(path, sizeof path, "%s", e);
    else snprintf(path, sizeof path, "/tmp/shn-spy-%d.log", (int)getpid());
    g_log = fopen(path, "a");
    if (!g_log) return;
  }
  timespec t{};
  clock_gettime(CLOCK_REALTIME, &t);
  tm tmv{};
  localtime_r(&t.tv_sec, &tmv);
  fprintf(g_log, "%02d:%02d:%02d.%03ld ", tmv.tm_hour, tmv.tm_min, tmv.tm_sec, t.tv_nsec / 1000000);
  va_list ap;
  va_start(ap, fmt);
  vfprintf(g_log, fmt, ap);
  va_end(ap);
  fputc('\n', g_log);
  fflush(g_log);
}

#define SPY_DEVICE_FUNCTIONS(F) \
  F(BeginCommandBuffer) F(EndCommandBuffer) F(CmdCuLaunchKernelNVX) F(CmdCudaLaunchKernelNV) F(CmdCopyImage) F(CmdCopyImage2) F(CmdBlitImage) F(CmdBlitImage2) \
  F(CmdCopyImageToBuffer) F(CmdCopyImageToBuffer2) F(CmdCopyBufferToImage) F(CmdCopyBufferToImage2) F(CmdCopyBuffer) F(CmdCopyBuffer2) F(CmdDispatch) \
  F(CmdDispatchIndirect) F(CmdBindPipeline) F(CmdBindDescriptorSets) F(CmdPipelineBarrier) F(CmdPipelineBarrier2) F(CmdUpdateBuffer) F(CmdFillBuffer) \
  F(CmdWriteTimestamp) F(CmdWriteTimestamp2) F(CmdResetQueryPool) F(CmdClearColorImage) F(CmdDraw) F(CmdDrawIndexed) F(CmdDrawIndirect) \
  F(CmdDrawIndexedIndirect) F(CmdBeginRenderPass) F(CmdBeginRenderPass2) F(CmdBeginRendering) F(CmdExecuteCommands) F(DestroyDevice) F(QueuePresentKHR)

struct Device {
  VkDevice device = VK_NULL_HANDLE;
  PFN_vkGetDeviceProcAddr next = nullptr;
#define F(name) PFN_vk##name name = nullptr;
  SPY_DEVICE_FUNCTIONS(F)
#undef F
};
struct Instance {
  VkInstance instance = VK_NULL_HANDLE;
  PFN_vkGetInstanceProcAddr next = nullptr;
  PFN_vkDestroyInstance destroy = nullptr;
};
std::unordered_map<void *, Device *> g_devices;      /* by dispatch key */
std::unordered_map<void *, Instance *> g_instances;
std::atomic<uint64_t> g_generation{1};               /* moves when a device is made or closed: a thread's last lookup is then stale */
void *keyOf(void *handle) { return *(void **)handle; }
Device *deviceOf(void *handle) {
  static thread_local void *lastKey = nullptr;
  static thread_local Device *last = nullptr;
  static thread_local uint64_t lastGeneration = 0;
  void *key = keyOf(handle);
  const uint64_t generation = g_generation.load(std::memory_order_acquire);
  if (key == lastKey && last && generation == lastGeneration) return last;
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_devices.find(key);
  if (it == g_devices.end()) return nullptr;
  lastKey = key, last = it->second, lastGeneration = generation;
  return last;
}

/* a command buffer being recorded */
constexpr size_t kBefore = 1400, kAfter = 48, kMost = 6000;   /* a network's hold ahead of the evaluate is some 900 commands */
struct Recording {
  std::string before;   /* the last commands ahead of the first launch */
  std::string from;     /* from the first launch on */
  int launches = 0, network = 0, sinceLast = 0;
};
std::unordered_map<VkCommandBuffer, Recording> g_recordings;
std::map<std::string, long> g_shapes;
std::map<std::string, int> g_shapeIds;
double g_summaryAt = 0.0;
long g_presents = 0, g_buffers = 0, g_networkOnly = 0;

void note(VkCommandBuffer cb, char letter) {
  std::lock_guard<std::mutex> lock(g_mutex);
  Recording &r = g_recordings[cb];
  if (letter == 'L') r.launches++, r.sinceLast = 0;
  if (letter == 'K') r.network++;
  if (r.launches == 0) {
    r.before.push_back(letter);
    if (r.before.size() > kBefore * 4) r.before.erase(0, r.before.size() - kBefore);
  } else if (letter == 'L' || (r.sinceLast++ < (int)kAfter && r.from.size() < kMost)) {
    r.from.push_back(letter);
  }
}

/* "K|K|K|ccc" -> "(K|)3c3" */
std::string shorter(const std::string &s) {
  std::string out;
  size_t i = 0;
  while (i < s.size()) {
    /* a pair repeated */
    if (i + 3 < s.size() && s[i] != s[i + 1] && s[i + 2] == s[i] && s[i + 3] == s[i + 1]) {
      size_t n = 0;
      while (i + 2 * n + 1 < s.size() && s[i + 2 * n] == s[i] && s[i + 2 * n + 1] == s[i + 1]) n++;
      out += '(';
      out += s[i];
      out += s[i + 1];
      out += ')';
      out += std::to_string(n);
      i += 2 * n;
      continue;
    }
    size_t n = 1;
    while (i + n < s.size() && s[i + n] == s[i]) n++;
    out += s[i];
    if (n > 1) out += std::to_string(n);
    i += n;
  }
  return out;
}

void summary(bool force) {
  const double t = now();
  if (!force && t - g_summaryAt < 5.0) return;
  g_summaryAt = t;
  std::string line;
  for (const auto &[shape, id] : g_shapeIds) {
    long &n = g_shapes[shape];
    if (!n) continue;
    line += " #" + std::to_string(id) + " x" + std::to_string(n);
    n = 0;
  }
  say("in the last 5 s: presents %ld · command buffers with DLSS's launches %ld (by shape:%s) · buffers with a network's launches and none of DLSS's %ld", g_presents,
      g_buffers, line.empty() ? " none" : line.c_str(), g_networkOnly);
  g_presents = 0, g_buffers = 0, g_networkOnly = 0;
}

void ended(VkCommandBuffer cb) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto it = g_recordings.find(cb);
  if (it == g_recordings.end()) return;
  Recording &r = it->second;
  if (r.launches > 0) {
    const std::string tail = r.before.size() > kBefore ? r.before.substr(r.before.size() - kBefore) : r.before;
    const std::string shape = "[" + shorter(tail) + "] " + shorter(r.from);
    auto id = g_shapeIds.find(shape);
    if (id == g_shapeIds.end()) {
      const int n = (int)g_shapeIds.size() + 1;
      g_shapeIds[shape] = n;
      say("shape #%d (DLSS launches %d, a network's launches %d): %s", n, r.launches, r.network, shape.c_str());
    }
    g_shapes[shape]++;
    g_buffers++;
  } else if (r.network > 0) {
    g_networkOnly++;
  }
  g_recordings.erase(it);
}

/* ---- the hooks: note the letter, call down ---- */
#define SPY_CMD(name, letter, params, args) \
  VKAPI_ATTR void VKAPI_CALL spy_##name params { \
    note(cb, letter); \
    deviceOf(cb)->name args; \
  }
SPY_CMD(CmdCuLaunchKernelNVX, 'L', (VkCommandBuffer cb, const VkCuLaunchInfoNVX *i), (cb, i))
SPY_CMD(CmdCudaLaunchKernelNV, 'K', (VkCommandBuffer cb, const VkCudaLaunchInfoNV *i), (cb, i))
SPY_CMD(CmdCopyImage, 'c', (VkCommandBuffer cb, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageCopy *r), (cb, a, al, b, bl, n, r))
SPY_CMD(CmdCopyImage2, 'c', (VkCommandBuffer cb, const VkCopyImageInfo2 *i), (cb, i))
SPY_CMD(CmdBlitImage, 'b', (VkCommandBuffer cb, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageBlit *r, VkFilter f),
        (cb, a, al, b, bl, n, r, f))
SPY_CMD(CmdBlitImage2, 'b', (VkCommandBuffer cb, const VkBlitImageInfo2 *i), (cb, i))
SPY_CMD(CmdCopyImageToBuffer, 'i', (VkCommandBuffer cb, VkImage a, VkImageLayout al, VkBuffer b, uint32_t n, const VkBufferImageCopy *r), (cb, a, al, b, n, r))
SPY_CMD(CmdCopyImageToBuffer2, 'i', (VkCommandBuffer cb, const VkCopyImageToBufferInfo2 *i), (cb, i))
SPY_CMD(CmdCopyBufferToImage, 'u', (VkCommandBuffer cb, VkBuffer a, VkImage b, VkImageLayout bl, uint32_t n, const VkBufferImageCopy *r), (cb, a, b, bl, n, r))
SPY_CMD(CmdCopyBufferToImage2, 'u', (VkCommandBuffer cb, const VkCopyBufferToImageInfo2 *i), (cb, i))
SPY_CMD(CmdCopyBuffer, 'y', (VkCommandBuffer cb, VkBuffer a, VkBuffer b, uint32_t n, const VkBufferCopy *r), (cb, a, b, n, r))
SPY_CMD(CmdCopyBuffer2, 'y', (VkCommandBuffer cb, const VkCopyBufferInfo2 *i), (cb, i))
SPY_CMD(CmdDispatch, 'd', (VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z), (cb, x, y, z))
SPY_CMD(CmdDispatchIndirect, 'd', (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o), (cb, b, o))
SPY_CMD(CmdPipelineBarrier, '|',
        (VkCommandBuffer cb, VkPipelineStageFlags s, VkPipelineStageFlags d, VkDependencyFlags f, uint32_t mn, const VkMemoryBarrier *m, uint32_t bn,
         const VkBufferMemoryBarrier *b, uint32_t in, const VkImageMemoryBarrier *i),
        (cb, s, d, f, mn, m, bn, b, in, i))
SPY_CMD(CmdPipelineBarrier2, '|', (VkCommandBuffer cb, const VkDependencyInfo *i), (cb, i))
SPY_CMD(CmdUpdateBuffer, 'U', (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, const void *d), (cb, b, o, s, d))
SPY_CMD(CmdFillBuffer, 'F', (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t d), (cb, b, o, s, d))
SPY_CMD(CmdWriteTimestamp, 't', (VkCommandBuffer cb, VkPipelineStageFlagBits s, VkQueryPool p, uint32_t q), (cb, s, p, q))
SPY_CMD(CmdWriteTimestamp2, 't', (VkCommandBuffer cb, VkPipelineStageFlags2 s, VkQueryPool p, uint32_t q), (cb, s, p, q))
SPY_CMD(CmdResetQueryPool, 'q', (VkCommandBuffer cb, VkQueryPool p, uint32_t f, uint32_t n), (cb, p, f, n))
SPY_CMD(CmdClearColorImage, 'C', (VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue *c, uint32_t n, const VkImageSubresourceRange *r),
        (cb, i, l, c, n, r))
SPY_CMD(CmdDraw, 'D', (VkCommandBuffer cb, uint32_t a, uint32_t b, uint32_t c, uint32_t d), (cb, a, b, c, d))
SPY_CMD(CmdDrawIndexed, 'D', (VkCommandBuffer cb, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e), (cb, a, b, c, d, e))
SPY_CMD(CmdDrawIndirect, 'D', (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (cb, b, o, n, s))
SPY_CMD(CmdDrawIndexedIndirect, 'D', (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (cb, b, o, n, s))
SPY_CMD(CmdBeginRenderPass, 'R', (VkCommandBuffer cb, const VkRenderPassBeginInfo *i, VkSubpassContents c), (cb, i, c))
SPY_CMD(CmdBeginRenderPass2, 'R', (VkCommandBuffer cb, const VkRenderPassBeginInfo *i, const VkSubpassBeginInfo *s), (cb, i, s))
SPY_CMD(CmdBeginRendering, 'R', (VkCommandBuffer cb, const VkRenderingInfo *i), (cb, i))
SPY_CMD(CmdExecuteCommands, 'X', (VkCommandBuffer cb, uint32_t n, const VkCommandBuffer *b), (cb, n, b))

VKAPI_ATTR void VKAPI_CALL spy_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipeline pipeline) {
  if (point == VK_PIPELINE_BIND_POINT_COMPUTE) note(cb, 'P');
  deviceOf(cb)->CmdBindPipeline(cb, point, pipeline);
}
VKAPI_ATTR void VKAPI_CALL spy_CmdBindDescriptorSets(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count,
                                                     const VkDescriptorSet *sets, uint32_t dn, const uint32_t *d) {
  if (point == VK_PIPELINE_BIND_POINT_COMPUTE) note(cb, 'S');
  deviceOf(cb)->CmdBindDescriptorSets(cb, point, layout, first, count, sets, dn, d);
}
VKAPI_ATTR VkResult VKAPI_CALL spy_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *info) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_recordings.erase(cb);
  }
  return deviceOf(cb)->BeginCommandBuffer(cb, info);
}
VKAPI_ATTR VkResult VKAPI_CALL spy_EndCommandBuffer(VkCommandBuffer cb) {
  ended(cb);
  return deviceOf(cb)->EndCommandBuffer(cb);
}
VKAPI_ATTR VkResult VKAPI_CALL spy_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *info) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_presents++;
    summary(false);
  }
  return deviceOf(queue)->QueuePresentKHR(queue, info);
}
VKAPI_ATTR void VKAPI_CALL spy_DestroyDevice(VkDevice device, const VkAllocationCallbacks *allocator) {
  Device *d = deviceOf(device);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    summary(true);
    g_devices.erase(keyOf(device));
    g_generation++;
  }
  say("device %p closed", (void *)device);
  d->DestroyDevice(device, allocator);
  /* the table is left: another thread may still be inside a call of it */
}

VKAPI_ATTR VkResult VKAPI_CALL spy_CreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo *info, const VkAllocationCallbacks *allocator, VkDevice *device) {
  VkLayerDeviceCreateInfo *link = (VkLayerDeviceCreateInfo *)info->pNext;
  while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && link->function == VK_LAYER_LINK_INFO)) link = (VkLayerDeviceCreateInfo *)link->pNext;
  if (!link) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  link->u.pLayerInfo = link->u.pLayerInfo->pNext;
  Instance *inst = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_instances.find(keyOf(physical));
    if (it != g_instances.end()) inst = it->second;
  }
  auto create = (PFN_vkCreateDevice)gipa(inst ? inst->instance : VK_NULL_HANDLE, "vkCreateDevice");
  if (!create) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult r = create(physical, info, allocator, device);
  if (r != VK_SUCCESS) return r;
  Device *d = new Device;
  d->device = *device, d->next = gdpa;
#define F(name) d->name = (PFN_vk##name)gdpa(*device, "vk" #name);
  SPY_DEVICE_FUNCTIONS(F)
#undef F
  std::string exts;
  for (uint32_t i = 0; i < info->enabledExtensionCount; i++)
    if (std::strstr(info->ppEnabledExtensionNames[i], "NVX") || std::strstr(info->ppEnabledExtensionNames[i], "cuda")) exts += std::string(" ") + info->ppEnabledExtensionNames[i];
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_devices[keyOf(*device)] = d;
    g_generation++;
  }
  say("device %p made · kernel launch extensions:%s", (void *)*device, exts.empty() ? " none" : exts.c_str());
  return r;
}

VKAPI_ATTR void VKAPI_CALL spy_DestroyInstance(VkInstance instance, const VkAllocationCallbacks *allocator) {
  Instance *inst = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_instances.find(keyOf(instance));
    if (it != g_instances.end()) inst = it->second, g_instances.erase(it);
  }
  if (inst) inst->destroy(instance, allocator), delete inst;
}

VKAPI_ATTR VkResult VKAPI_CALL spy_CreateInstance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *allocator, VkInstance *instance) {
  VkLayerInstanceCreateInfo *link = (VkLayerInstanceCreateInfo *)info->pNext;
  while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && link->function == VK_LAYER_LINK_INFO)) link = (VkLayerInstanceCreateInfo *)link->pNext;
  if (!link) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  link->u.pLayerInfo = link->u.pLayerInfo->pNext;
  auto create = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
  if (!create) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult r = create(info, allocator, instance);
  if (r != VK_SUCCESS) return r;
  Instance *inst = new Instance;
  inst->instance = *instance, inst->next = gipa;
  inst->destroy = (PFN_vkDestroyInstance)gipa(*instance, "vkDestroyInstance");
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_instances[keyOf(*instance)] = inst;
  }
  say("instance made in process %d (%s)", (int)getpid(), info->pApplicationInfo && info->pApplicationInfo->pApplicationName ? info->pApplicationInfo->pApplicationName : "?");
  return r;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL spy_GetDeviceProcAddr(VkDevice device, const char *name);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL spy_GetInstanceProcAddr(VkInstance instance, const char *name);

PFN_vkVoidFunction ours(const char *name, Device *d) {
#define F(fn) \
  if (!std::strcmp(name, "vk" #fn)) return (!d || d->fn) ? (PFN_vkVoidFunction)spy_##fn : nullptr;
  SPY_DEVICE_FUNCTIONS(F)
#undef F
  return nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL spy_GetDeviceProcAddr(VkDevice device, const char *name) {
  if (!std::strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)spy_GetDeviceProcAddr;
  Device *d = deviceOf(device);
  if (!d) return nullptr;
  /* only what the device has below is offered: a function the driver lacks stays missing */
#define F(fn) \
  if (!std::strcmp(name, "vk" #fn)) return d->fn ? (PFN_vkVoidFunction)spy_##fn : nullptr;
  SPY_DEVICE_FUNCTIONS(F)
#undef F
  return d->next(device, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL spy_GetInstanceProcAddr(VkInstance instance, const char *name) {
  if (!std::strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)spy_GetInstanceProcAddr;
  if (!std::strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)spy_CreateInstance;
  if (!std::strcmp(name, "vkDestroyInstance")) return (PFN_vkVoidFunction)spy_DestroyInstance;
  if (!std::strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)spy_CreateDevice;
  if (!std::strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)spy_GetDeviceProcAddr;
  if (PFN_vkVoidFunction f = ours(name, nullptr)) return f;
  if (!instance) return nullptr;
  Instance *inst = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_instances.find(keyOf(instance));
    if (it != g_instances.end()) inst = it->second;
  }
  return inst ? inst->next(instance, name) : nullptr;
}

}  // namespace

extern "C" VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *version) {
  if (!version || version->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) return VK_ERROR_INITIALIZATION_FAILED;
  if (version->loaderLayerInterfaceVersion > 2) version->loaderLayerInterfaceVersion = 2;
  version->pfnGetInstanceProcAddr = spy_GetInstanceProcAddr;
  version->pfnGetDeviceProcAddr = spy_GetDeviceProcAddr;
  version->pfnGetPhysicalDeviceProcAddr = nullptr;
  return VK_SUCCESS;
}
