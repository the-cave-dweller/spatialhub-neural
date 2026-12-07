/* nr_host.cpp — third_party/OpenDLSS-NR's Vulkan host, for a device that is somebody else's: a game's (the layer's module) or
   SpatialHub's viewer's (the viewer's module). What follows is written for the game, the stricter of the two; nr_host.h
   says why the viewer uses it as it is.

   Upstream's vk_context.cpp makes its own device, uploads through a queue of its own and waits for it, pushes constants,
   and records the graph into a command buffer every frame. None of that fits inside a game:

     - there is NO QUEUE of ours. The game's queue is the game's (a submit of ours from another thread would race its
       own). So an upload is a copy into staging memory that waits here, and the next hold records it, as a buffer
       copy, into the game's command buffer in front of the network (flushUploads). A zero fill waits the same way;
     - NO PUSH CONSTANTS (include/spatialhub/neural_plugin.h says why). The GLSL kernels are compiled with their
       parameter block as a uniform block (tools/build-kernels.sh), and what the sources «push» is written once into a
       slot of one host-visible buffer and bound with a dynamic offset;
     - the graph is recorded ONCE per render size, on the loader thread, into a TAPE: the commands the network's
       sources record (volk.h declares them; they are implemented below) and the launches and barriers they ask the
       Context for. play() writes a tape into the game's command buffer at every hold: a loop over some six hundred
       commands, with no string, map or file in it. Upstream's own demo avoids the per-frame recording with secondary
       command buffers, which a plugin may not use;
     - the device's functions come from the layer (below it), never from a loader.

   Nothing of upstream's sources is changed for this: they are compiled against src/nr/volk.h, and this file implements
   vk::Context as their vk_context.h declares it. One device at a time: the state below is the process's.

   Derived from third_party/OpenDLSS-NR/src/vk_context.cpp (MIT, Copyright (c) 2026 maan; see its LICENSE and NOTICE). */
#include "nr_host.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <deque>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "vk_context.h"

namespace nrhost {
namespace {

#define NRHOST_FUNCTIONS(F) \
  F(CreateBuffer) F(DestroyBuffer) F(GetBufferMemoryRequirements) F(AllocateMemory) F(FreeMemory) F(BindBufferMemory) F(MapMemory) \
  F(CreateShaderModule) F(DestroyShaderModule) F(CreateComputePipelines) F(DestroyPipeline) F(CreateDescriptorSetLayout) \
  F(DestroyDescriptorSetLayout) F(CreatePipelineLayout) F(DestroyPipelineLayout) F(CreateDescriptorPool) F(DestroyDescriptorPool) \
  F(AllocateDescriptorSets) F(UpdateDescriptorSets) F(GetBufferDeviceAddress) F(CreateCudaModuleNV) F(DestroyCudaModuleNV) \
  F(CreateCudaFunctionNV) F(DestroyCudaFunctionNV) F(CmdCudaLaunchKernelNV) F(CmdBindPipeline) F(CmdBindDescriptorSets) F(CmdDispatch) \
  F(CmdFillBuffer) F(CmdCopyBuffer) F(CmdPipelineBarrier)

struct Functions {
#define F(name) PFN_vk##name name = nullptr;
  NRHOST_FUNCTIONS(F)
#undef F
};

constexpr VkDeviceSize kStagingChunk = 32ull << 20;
constexpr VkDeviceSize kParamSlots = 4096;   /* GLSL dispatches of every graph made on this device (about 24 each) */

struct Staging {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  uint8_t *mapped = nullptr;
  VkDeviceSize size = 0, used = 0;
};
struct Upload {
  VkBuffer source = VK_NULL_HANDLE;   /* VK_NULL_HANDLE: a zero fill of the whole target */
  VkDeviceSize sourceOffset = 0;
  VkBuffer target = VK_NULL_HANDLE;
  VkDeviceSize targetOffset = 0, size = 0;
};
/* (0.5.6) one build's uploads, handed over whole (publishUploads) */
struct Batch {
  uint64_t ticket = 0;
  std::vector<Staging> staging;
  std::deque<Upload> pending;
};

struct State {
  bool bound = false;
  Owner host{};
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  Functions fn;
  PFN_vkGetPhysicalDeviceProperties2 properties2 = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties memoryProperties = nullptr;

  std::mutex mutex;                 /* the lists below: the loader thread adds, the game's thread flushes */
  std::vector<Staging> staging;     /* being filled by the build in progress: the loader's alone until it publishes */
  std::vector<Upload> pending;      /* the same build's copies and fills */
  std::deque<Batch> batches;        /* (0.5.6) published, oldest first: what a flush takes */
  uint64_t published = 0;           /* the last ticket handed out */
  std::vector<Staging> flushed;     /* named by copies in a command buffer that may not have run yet */
  bool inFlight = false;            /* (0.5.6) something was flushed and releaseStaging has not been called since */

  /* the kernels' parameter blocks, one slot each, never rewritten */
  VkBuffer params = VK_NULL_HANDLE;
  VkDeviceMemory paramsMemory = VK_NULL_HANDLE;
  uint8_t *paramsMapped = nullptr;
  VkDeviceSize paramStride = 256, paramsUsed = 0;
  /* (0.5.6) slots of tapes that were freed, to be taken again: the viewer keeps one network for every model it changes to,
     so the 4096 slots would run out after some 170 graphs (each new size or model is one). Under `mutex` */
  std::vector<uint32_t> paramsFree;
  VkDescriptorSetLayout paramLayout = VK_NULL_HANDLE;
  VkDescriptorPool paramPool = VK_NULL_HANDLE;
  VkDescriptorSet paramSet = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;

  std::vector<VkDescriptorPool> setPools;
  uint32_t setsLeft = 0;

  std::unordered_map<uint64_t, std::string> moduleText;               /* a CUDA module's PTX, for its functions' signatures */
  std::unordered_map<uint64_t, std::vector<uint8_t>> signatures;      /* a CUDA function's parameter sizes, in bytes */
  std::atomic<uint64_t> deviceBytes{0};
};
State g;

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error(what); }
void check(VkResult r, const char *what) {
  if (r != VK_SUCCESS) fail(std::string(what) + " failed: " + std::to_string((int)r));
}

uint32_t memoryType(const VkPhysicalDeviceMemoryProperties &mp, uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  fail("no suitable memory type");
}

Staging makeStaging(VkDeviceSize size) {
  Staging s;
  s.size = size;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.size = size, ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT, ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  check(g.fn.CreateBuffer(g.device, &ci, nullptr, &s.buffer), "vkCreateBuffer (staging)");
  VkMemoryRequirements mr{};
  g.fn.GetBufferMemoryRequirements(g.device, s.buffer, &mr);
  VkPhysicalDeviceMemoryProperties mp{};
  g.memoryProperties(g.physical, &mp);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = memoryType(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  VkResult r = g.fn.AllocateMemory(g.device, &ai, nullptr, &s.memory);
  if (r == VK_SUCCESS) r = g.fn.BindBufferMemory(g.device, s.buffer, s.memory, 0);
  void *at = nullptr;
  if (r == VK_SUCCESS) r = g.fn.MapMemory(g.device, s.memory, 0, VK_WHOLE_SIZE, 0, &at);
  if (r != VK_SUCCESS) {
    g.fn.DestroyBuffer(g.device, s.buffer, nullptr);
    if (s.memory) g.fn.FreeMemory(g.device, s.memory, nullptr);
    check(r, "staging memory");
  }
  s.mapped = (uint8_t *)at;
  return s;
}
void freeStaging(std::vector<Staging> &list) {
  for (Staging &s : list) {
    if (s.buffer) g.fn.DestroyBuffer(g.device, s.buffer, nullptr);
    if (s.memory) g.fn.FreeMemory(g.device, s.memory, nullptr);   /* unmaps it */
  }
  list.clear();
}

/* ---- the tape ---- */
enum Kind : uint8_t { kLaunch, kBarrier, kTransferBarrier, kPipeline, kSet, kParams, kDispatch, kFill, kCopy };
struct Op {
  Kind kind;
  uint8_t count = 0;        /* a launch's parameters */
  uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
  uint64_t h0 = 0, h1 = 0;
  uint64_t v0 = 0, v1 = 0, v2 = 0;
};
constexpr uint32_t kMaxParams = 48;

}  // namespace

struct Tape {
  std::vector<Op> ops;
  std::vector<uint64_t> values;   /* each launch parameter in a slot of its own: its 4 or 8 bytes, low end first */
};

namespace {
Tape *tapeOf(VkCommandBuffer handle) { return reinterpret_cast<Tape *>(handle); }
void put(VkCommandBuffer handle, const Op &op) { tapeOf(handle)->ops.push_back(op); }

/* the sizes of an entry's parameters, read from its PTX: `.visible .entry name(.param .u64 a, .param .u32 b, …)` */
std::vector<uint8_t> signatureOf(const std::string &ptx, const std::string &name) {
  std::vector<uint8_t> sizes;
  const std::string key = ".entry " + name + "(";
  size_t at = ptx.find(key);
  if (at == std::string::npos) fail("PTX entry " + name + " not found");
  at += key.size();
  const size_t end = ptx.find(')', at);
  if (end == std::string::npos) fail("PTX entry " + name + " has no end");
  while (true) {
    const size_t p = ptx.find(".param", at);
    if (p == std::string::npos || p >= end) break;
    size_t t = ptx.find('.', p + 6);
    if (t == std::string::npos || t >= end) fail("PTX entry " + name + ": a parameter without a type");
    size_t digits = t + 1;
    while (digits < end && (ptx[digits] < '0' || ptx[digits] > '9')) digits++;
    const int bits = std::atoi(ptx.c_str() + digits);
    if (bits != 8 && bits != 16 && bits != 32 && bits != 64) fail("PTX entry " + name + ": a parameter of " + std::to_string(bits) + " bits");
    sizes.push_back((uint8_t)(bits / 8));
    at = digits;
  }
  return sizes;
}
}  // namespace

bool bind(const Owner &owner, VkInstance instance, VkPhysicalDevice physical, VkDevice device, std::string *why) {
  const Owner *host = &owner;
  if (g.bound) {
    if (why) *why = "another device of this process already runs the network";
    return false;
  }
  Functions fn;
#define F(name) fn.name = (PFN_vk##name)host->device_proc(host->context, "vk" #name);
  NRHOST_FUNCTIONS(F)
#undef F
  if (!fn.CmdCudaLaunchKernelNV || !fn.CreateCudaModuleNV || !fn.CreateCudaFunctionNV) {
    if (why)
      *why = std::string("VK_NV_cuda_kernel_launch is not on in ") + host->whose +
             " (an RTX 40 or newer is needed, and whoever makes the device has to take the plugin's device request)";
    return false;
  }
#define F(name) \
  if (!fn.name) { \
    if (why) *why = "the device lacks vk" #name; \
    return false; \
  }
  NRHOST_FUNCTIONS(F)
#undef F
  g.properties2 = (PFN_vkGetPhysicalDeviceProperties2)host->instance_proc(host->context, "vkGetPhysicalDeviceProperties2");
  g.memoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)host->instance_proc(host->context, "vkGetPhysicalDeviceMemoryProperties");
  if (!g.properties2 || !g.memoryProperties) {
    if (why) *why = "the instance lacks vkGetPhysicalDeviceProperties2";
    return false;
  }
  g.fn = fn;
  g.host = *host, g.instance = instance, g.physical = physical, g.device = device;
  g.paramsUsed = 0, g.setsLeft = 0, g.deviceBytes = 0;
  g.paramsFree.clear();
  g.bound = true;
  return true;
}

void unbind() {
  if (!g.bound) return;
  {
    std::lock_guard<std::mutex> lock(g.mutex);
    freeStaging(g.staging), freeStaging(g.flushed);
    for (Batch &b : g.batches) freeStaging(b.staging);
    g.batches.clear();
    g.pending.clear();
  }
  g.moduleText.clear(), g.signatures.clear();
  g.bound = false;
  g.device = VK_NULL_HANDLE;
}
bool bound() { return g.bound; }
uint64_t deviceBytes() { return g.deviceBytes.load(); }

Tape *newTape() { return new Tape; }
/* a tape goes once no command buffer can still play it: its parameter slots may be written again */
void freeTape(Tape *tape) {
  if (!tape) return;
  {
    std::lock_guard<std::mutex> lock(g.mutex);
    for (const Op &op : tape->ops)
      if (op.kind == kParams) g.paramsFree.push_back(op.a);
  }
  delete tape;
}
VkCommandBuffer handleOf(Tape *tape) { return reinterpret_cast<VkCommandBuffer>(tape); }

TapeCount count(const Tape *tape) {
  TapeCount n;
  for (const Op &op : tape->ops) {
    if (op.kind == kLaunch) n.launches++;
    else if (op.kind == kDispatch) n.dispatches++;
    else if (op.kind == kBarrier || op.kind == kTransferBarrier) n.barriers++;
    else if (op.kind == kFill) n.fills++;
  }
  return n;
}

void play(const Tape *tape, VkCommandBuffer cb) {
  const Functions &fn = g.fn;
  const VkPipelineStageFlags compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, both = compute | VK_PIPELINE_STAGE_TRANSFER_BIT;
  for (const Op &op : tape->ops) {
    switch (op.kind) {
      case kLaunch: {
        const void *params[kMaxParams];
        for (uint32_t i = 0; i < op.count; i++) params[i] = &tape->values[op.v0 + i];
        VkCudaLaunchInfoNV li{VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV};
        li.function = (VkCudaFunctionNV)op.h0;
        li.gridDimX = op.a, li.gridDimY = op.b, li.gridDimZ = op.c;
        li.blockDimX = op.d, li.blockDimY = 1, li.blockDimZ = 1;
        li.sharedMemBytes = op.e;
        li.paramCount = op.count, li.pParams = params;
        fn.CmdCudaLaunchKernelNV(cb, &li);
        break;
      }
      case kBarrier: {
        /* compute to compute only, as upstream: with the transfer stages in it the driver flushes between every launch */
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        fn.CmdPipelineBarrier(cb, compute, compute, 0, 1, &mb, 0, nullptr, 0, nullptr);
        break;
      }
      case kTransferBarrier: {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        fn.CmdPipelineBarrier(cb, both, both, 0, 1, &mb, 0, nullptr, 0, nullptr);
        break;
      }
      case kPipeline:
        fn.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)op.h0);
        break;
      case kSet: {
        const VkDescriptorSet set = (VkDescriptorSet)op.h0;
        fn.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.layout, 0, 1, &set, 0, nullptr);
        break;
      }
      case kParams:
        fn.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.layout, 1, 1, &g.paramSet, 1, &op.a);
        break;
      case kDispatch:
        fn.CmdDispatch(cb, op.a, op.b, op.c);
        break;
      case kFill:
        fn.CmdFillBuffer(cb, (VkBuffer)op.h0, op.v0, op.v1, op.a);
        break;
      case kCopy: {
        const VkBufferCopy region{op.v0, op.v1, op.v2};
        fn.CmdCopyBuffer(cb, (VkBuffer)op.h0, (VkBuffer)op.h1, 1, &region);
        break;
      }
    }
  }
}

bool uploadsPending() {
  std::lock_guard<std::mutex> lock(g.mutex);
  return !g.batches.empty();
}

/* (0.5.6) Until 0.5.4 the flush took whatever the loader had queued, a build in progress included: half a build that could
   still fail (its buffers then destroyed under a copy already recorded), and the staging chunk the loader was still
   writing into. Now only published batches go, in order, and as much of them as the budget lets through */
uint64_t flushUploads(VkCommandBuffer cb, uint64_t maxBytes, uint64_t throughTicket) {
  std::lock_guard<std::mutex> lock(g.mutex);
  if (g.batches.empty()) return 0;
  uint64_t bytes = 0, budgeted = 0;
  bool any = false;
  while (!g.batches.empty()) {
    Batch &b = g.batches.front();
    const bool must = b.ticket <= throughTicket;
    /* in the order asked: a zero fill of a buffer comes before an upload into it */
    while (!b.pending.empty()) {
      Upload &u = b.pending.front();
      if (u.source == VK_NULL_HANDLE) {
        g.fn.CmdFillBuffer(cb, u.target, 0, VK_WHOLE_SIZE, 0);
        any = true;
        b.pending.pop_front();
        continue;
      }
      if (!must && budgeted >= maxBytes) break;
      const VkDeviceSize part = must ? u.size : std::min<VkDeviceSize>(u.size, maxBytes - budgeted);
      const VkBufferCopy region{u.sourceOffset, u.targetOffset, part};
      g.fn.CmdCopyBuffer(cb, u.source, u.target, 1, &region);
      bytes += part, any = true;
      if (!must) budgeted += part;
      if (part == u.size) b.pending.pop_front();
      else u.sourceOffset += part, u.targetOffset += part, u.size -= part;
    }
    if (!b.pending.empty()) break;
    /* the whole batch is in command buffers: its staging goes once the last of them has run (releaseStaging) */
    for (Staging &s : b.staging) g.flushed.push_back(s);
    g.batches.pop_front();
  }
  if (!any) return 0;
  g.inFlight = true;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  g.fn.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0,
                          nullptr);
  return std::max<uint64_t>(bytes, 1);   /* something went in: the caller waits for this command buffer before releaseStaging */
}

void releaseStaging() {
  std::vector<Staging> done;
  {
    std::lock_guard<std::mutex> lock(g.mutex);
    done.swap(g.flushed);
    g.inFlight = false;
  }
  freeStaging(done);
}

uint64_t publishUploads() {
  std::lock_guard<std::mutex> lock(g.mutex);
  const uint64_t ticket = ++g.published;
  if (g.pending.empty()) {
    freeStaging(g.staging);   /* nothing names it */
    return ticket;
  }
  Batch b;
  b.ticket = ticket;
  b.staging.swap(g.staging);
  b.pending.assign(g.pending.begin(), g.pending.end());
  g.pending.clear();
  g.batches.push_back(std::move(b));
  return ticket;
}

void discardUploads() {
  std::lock_guard<std::mutex> lock(g.mutex);
  freeStaging(g.staging);
  g.pending.clear();
}

uint64_t flushedTicket() {
  std::lock_guard<std::mutex> lock(g.mutex);
  return g.batches.empty() ? g.published : g.batches.front().ticket - 1;
}

bool uploadsSettled() {
  std::lock_guard<std::mutex> lock(g.mutex);
  return g.batches.empty() && g.flushed.empty() && !g.inFlight;
}

}  // namespace nrhost

/* ---------- the commands the network's sources record: onto the tape ---------- */
using nrhost::g;
using nrhost::Op;

void vkCmdBindPipeline(VkCommandBuffer tape, VkPipelineBindPoint, VkPipeline pipeline) {
  Op op{nrhost::kPipeline};
  op.h0 = (uint64_t)pipeline;
  nrhost::put(tape, op);
}
void vkCmdBindDescriptorSets(VkCommandBuffer tape, VkPipelineBindPoint, VkPipelineLayout, uint32_t first, uint32_t count, const VkDescriptorSet *sets, uint32_t,
                             const uint32_t *) {
  if (first != 0 || count != 1) nrhost::fail("a kernel binds more than its one descriptor set");
  Op op{nrhost::kSet};
  op.h0 = (uint64_t)sets[0];
  nrhost::put(tape, op);
}
void vkCmdPushConstants(VkCommandBuffer tape, VkPipelineLayout, VkShaderStageFlags, uint32_t offset, uint32_t size, const void *values) {
  if (offset != 0 || size > vk::kPushConstantBytes) nrhost::fail("a kernel's parameter block is not one block of at most 128 bytes");
  uint32_t at = 0;
  {
    std::lock_guard<std::mutex> lock(g.mutex);
    if (!g.paramsFree.empty()) {
      at = g.paramsFree.back();
      g.paramsFree.pop_back();
    } else {
      if (g.paramsUsed + g.paramStride > nrhost::kParamSlots * g.paramStride) nrhost::fail("out of kernel parameter slots");
      at = (uint32_t)g.paramsUsed;
      g.paramsUsed += g.paramStride;
    }
  }
  std::memset(g.paramsMapped + at, 0, vk::kPushConstantBytes);
  std::memcpy(g.paramsMapped + at, values, size);
  Op op{nrhost::kParams};
  op.a = at;
  nrhost::put(tape, op);
}
void vkCmdDispatch(VkCommandBuffer tape, uint32_t x, uint32_t y, uint32_t z) {
  Op op{nrhost::kDispatch};
  op.a = x, op.b = y, op.c = z;
  nrhost::put(tape, op);
}
void vkCmdFillBuffer(VkCommandBuffer tape, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, uint32_t data) {
  Op op{nrhost::kFill};
  op.h0 = (uint64_t)buffer, op.v0 = offset, op.v1 = size, op.a = data;
  nrhost::put(tape, op);
}
void vkCmdCopyBuffer(VkCommandBuffer tape, VkBuffer from, VkBuffer to, uint32_t count, const VkBufferCopy *regions) {
  for (uint32_t i = 0; i < count; i++) {
    Op op{nrhost::kCopy};
    op.h0 = (uint64_t)from, op.h1 = (uint64_t)to, op.v0 = regions[i].srcOffset, op.v1 = regions[i].dstOffset, op.v2 = regions[i].size;
    nrhost::put(tape, op);
  }
}
/* the sources' per-dispatch profile is not used here (the plugin times the whole hold): nothing to record */
void vkCmdResetQueryPool(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {}
void vkCmdWriteTimestamp(VkCommandBuffer, VkPipelineStageFlagBits, VkQueryPool, uint32_t) {}
void vkDestroyQueryPool(VkDevice, VkQueryPool, const VkAllocationCallbacks *) {}
VkResult vkQueueWaitIdle(VkQueue) { return VK_ERROR_FEATURE_NOT_PRESENT; }

/* ---------- vk::Context, as third_party/OpenDLSS-NR/src/vk_context.h declares it ---------- */
namespace vk {

uint32_t Context::validationErrors() { return 0; }

DeviceRequirements::DeviceRequirements() {}   /* the plugin asks the layer for what it needs (plugin.cpp, query_device) */

Context::Context() { nrhost::fail("the network has no device of its own inside a game"); }

Context::Context(VkInstance instance, VkPhysicalDevice physical, VkDevice device, uint32_t queueFamily, uint32_t queueIndex) {
  if (!g.bound || device != g.device) nrhost::fail("the network's host is not bound to this device");
  instance_ = instance, physical_ = physical, device_ = device, queueFamily_ = queueFamily, queueIndex_ = queueIndex, owned_ = false;
  VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceShaderSMBuiltinsPropertiesNV smBuiltins{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
  properties.pNext = &subgroup;
  subgroup.pNext = &smBuiltins;
  g.properties2(physical_, &properties);
  smCount_ = smBuiltins.shaderSMCount;
  if (smCount_ == 0) nrhost::fail("the card does not say how many SMs it has (VK_NV_shader_sm_builtins)");
  if (subgroup.subgroupSize != 32) nrhost::fail("the card's subgroups are not 32 wide");
  deviceName_ = properties.properties.deviceName;
  timestampPeriod_ = properties.properties.limits.timestampPeriod;
  maxSharedMemory_ = properties.properties.limits.maxComputeSharedMemorySize;
  g.paramStride = std::max<VkDeviceSize>(256, properties.properties.limits.minUniformBufferOffsetAlignment);
  g.memoryProperties(physical_, &memoryProperties_);
  initCommon();
}

void Context::initCommon() {
  const nrhost::Functions &fn = g.fn;
  VkDescriptorSetLayoutBinding bindings[kGenericBindings];
  for (uint32_t i = 0; i < kGenericBindings; i++) bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = kGenericBindings, li.pBindings = bindings;
  nrhost::check(fn.CreateDescriptorSetLayout(device_, &li, nullptr, &setLayout_), "vkCreateDescriptorSetLayout");
  /* set 1: the kernel's parameter block, where upstream has push constants */
  const VkDescriptorSetLayoutBinding paramBinding{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  li.bindingCount = 1, li.pBindings = &paramBinding;
  nrhost::check(fn.CreateDescriptorSetLayout(device_, &li, nullptr, &g.paramLayout), "vkCreateDescriptorSetLayout (parameters)");
  const VkDescriptorSetLayout sets[2] = {setLayout_, g.paramLayout};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 2, pl.pSetLayouts = sets;
  nrhost::check(fn.CreatePipelineLayout(device_, &pl, nullptr, &pipelineLayout_), "vkCreatePipelineLayout");
  g.layout = pipelineLayout_;

  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = nrhost::kParamSlots * g.paramStride, bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  nrhost::check(fn.CreateBuffer(device_, &bi, nullptr, &g.params), "vkCreateBuffer (parameters)");
  VkMemoryRequirements mr{};
  fn.GetBufferMemoryRequirements(device_, g.params, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  nrhost::check(fn.AllocateMemory(device_, &ai, nullptr, &g.paramsMemory), "vkAllocateMemory (parameters)");
  nrhost::check(fn.BindBufferMemory(device_, g.params, g.paramsMemory, 0), "vkBindBufferMemory (parameters)");
  void *at = nullptr;
  nrhost::check(fn.MapMemory(device_, g.paramsMemory, 0, VK_WHOLE_SIZE, 0, &at), "vkMapMemory (parameters)");
  g.paramsMapped = (uint8_t *)at, g.paramsUsed = 0;
  const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = 1, pi.poolSizeCount = 1, pi.pPoolSizes = &size;
  nrhost::check(fn.CreateDescriptorPool(device_, &pi, nullptr, &g.paramPool), "vkCreateDescriptorPool (parameters)");
  VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  sa.descriptorPool = g.paramPool, sa.descriptorSetCount = 1, sa.pSetLayouts = &g.paramLayout;
  nrhost::check(fn.AllocateDescriptorSets(device_, &sa, &g.paramSet), "vkAllocateDescriptorSets (parameters)");
  const VkDescriptorBufferInfo info{g.params, 0, kPushConstantBytes};
  VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  wr.dstSet = g.paramSet, wr.dstBinding = 0, wr.descriptorCount = 1, wr.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, wr.pBufferInfo = &info;
  fn.UpdateDescriptorSets(device_, 1, &wr, 0, nullptr);

  dummy_ = createBuffer(256, false, "dummy binding");
  fillZero(dummy_);
}

Context::~Context() {
  if (!device_ || !g.bound) return;
  const nrhost::Functions &fn = g.fn;
  for (VkShaderModule module : modules_) fn.DestroyShaderModule(device_, module, nullptr);
  destroyBuffer(dummy_);
  for (VkDescriptorPool pool : g.setPools) fn.DestroyDescriptorPool(device_, pool, nullptr);
  g.setPools.clear(), g.setsLeft = 0;
  if (g.paramPool) fn.DestroyDescriptorPool(device_, g.paramPool, nullptr);
  if (g.params) fn.DestroyBuffer(device_, g.params, nullptr);
  if (g.paramsMemory) fn.FreeMemory(device_, g.paramsMemory, nullptr);
  if (pipelineLayout_) fn.DestroyPipelineLayout(device_, pipelineLayout_, nullptr);
  if (g.paramLayout) fn.DestroyDescriptorSetLayout(device_, g.paramLayout, nullptr);
  if (setLayout_) fn.DestroyDescriptorSetLayout(device_, setLayout_, nullptr);
  g.paramPool = VK_NULL_HANDLE, g.params = VK_NULL_HANDLE, g.paramsMemory = VK_NULL_HANDLE, g.paramsMapped = nullptr;
  g.paramLayout = VK_NULL_HANDLE, g.layout = VK_NULL_HANDLE, g.paramSet = VK_NULL_HANDLE;
}

uint32_t Context::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required) { return nrhost::memoryType(memoryProperties_, typeBits, required); }

Buffer Context::createBuffer(VkDeviceSize size, bool hostVisible, const char *label, VkBufferUsageFlags extra) {
  const nrhost::Functions &fn = g.fn;
  Buffer result;
  result.size = std::max<VkDeviceSize>(size, 16);
  result.hostVisible = hostVisible;
  result.label = label;
  VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  info.size = result.size;
  info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | extra;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  nrhost::check(fn.CreateBuffer(device_, &info, nullptr, &result.buffer), "vkCreateBuffer");
  VkMemoryRequirements requirements{};
  fn.GetBufferMemoryRequirements(device_, result.buffer, &requirements);
  VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  allocate.pNext = &flags;
  allocate.allocationSize = requirements.size;
  VkResult r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
  try {
    allocate.memoryTypeIndex = findMemoryType(requirements.memoryTypeBits,
                                              hostVisible ? (VkMemoryPropertyFlags)(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                                          : (VkMemoryPropertyFlags)VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    r = fn.AllocateMemory(device_, &allocate, nullptr, &result.memory);
    if (r == VK_SUCCESS) r = fn.BindBufferMemory(device_, result.buffer, result.memory, 0);
    if (r == VK_SUCCESS && hostVisible) r = fn.MapMemory(device_, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped);
  } catch (...) {
  }
  if (r != VK_SUCCESS) {
    fn.DestroyBuffer(device_, result.buffer, nullptr);
    if (result.memory) fn.FreeMemory(device_, result.memory, nullptr);
    nrhost::fail(std::string("no memory for «") + label + "» (" + std::to_string(result.size >> 20) + " MiB): " + std::to_string((int)r));
  }
  if (!hostVisible) g.deviceBytes += requirements.size;
  return result;
}

void Context::destroyBuffer(Buffer &buffer) {
  if (buffer.buffer) {
    /* a copy or a zero fill still waiting for a command buffer must not name a buffer that is gone: a graph whose build
       failed is destroyed before its uploads were flushed, and the next frame would record them into a dead handle (the
       viewer froze so, 0.3.0 on a 4K video: its fence never signalled) */
    std::lock_guard<std::mutex> lock(g.mutex);
    const auto names = [&](const nrhost::Upload &u) { return u.target == buffer.buffer; };
    g.pending.erase(std::remove_if(g.pending.begin(), g.pending.end(), names), g.pending.end());
    for (nrhost::Batch &b : g.batches) b.pending.erase(std::remove_if(b.pending.begin(), b.pending.end(), names), b.pending.end());
  }
  if (buffer.buffer) g.fn.DestroyBuffer(device_, buffer.buffer, nullptr);
  if (buffer.memory) g.fn.FreeMemory(device_, buffer.memory, nullptr);   /* unmaps it */
  if (buffer.buffer && !buffer.hostVisible) g.deviceBytes -= std::min<uint64_t>(g.deviceBytes.load(), buffer.size);
  buffer = Buffer{};
}

/* no queue: the bytes wait in staging memory for the next hold's command buffer (nrhost::flushUploads) */
void Context::upload(const Buffer &target, const void *data, VkDeviceSize size, VkDeviceSize offset) {
  if (offset + size > target.size) nrhost::fail(std::string("upload overflows ") + target.label);
  if (!size) return;
  std::lock_guard<std::mutex> lock(g.mutex);
  const VkDeviceSize aligned = (size + 15) & ~(VkDeviceSize)15;
  if (g.staging.empty() || g.staging.back().used + aligned > g.staging.back().size)
    g.staging.push_back(nrhost::makeStaging(std::max(nrhost::kStagingChunk, aligned)));
  nrhost::Staging &s = g.staging.back();
  std::memcpy(s.mapped + s.used, data, size);
  g.pending.push_back({s.buffer, s.used, target.buffer, offset, size});
  s.used += aligned;
}

void Context::fillZero(const Buffer &target) {
  std::lock_guard<std::mutex> lock(g.mutex);
  g.pending.push_back({VK_NULL_HANDLE, 0, target.buffer, 0, target.size});
}

std::vector<uint8_t> Context::download(const Buffer &, VkDeviceSize, VkDeviceSize) { nrhost::fail("nothing is read back from the card inside a game"); }

VkShaderModule Context::loadShaderModule(const std::string &spvPath) {
  std::ifstream file(spvPath, std::ios::binary | std::ios::ate);
  if (!file) nrhost::fail("missing kernel " + spvPath);
  const std::streamsize size = file.tellg();
  file.seekg(0);
  std::vector<uint32_t> words((size_t)(size + 3) / 4);
  file.read(reinterpret_cast<char *>(words.data()), size);
  VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  info.codeSize = (size_t)size, info.pCode = words.data();
  VkShaderModule module = VK_NULL_HANDLE;
  nrhost::check(g.fn.CreateShaderModule(device_, &info, nullptr, &module), "vkCreateShaderModule");
  modules_.push_back(module);
  return module;
}

Pipeline Context::createComputePipeline(VkShaderModule module, const SpecConstants &constants, const char *label, uint32_t requiredSubgroupSize) {
  VkSpecializationInfo specialization{};
  specialization.mapEntryCount = (uint32_t)constants.entries.size(), specialization.pMapEntries = constants.entries.data();
  specialization.dataSize = constants.data.size() * 4, specialization.pData = constants.data.data();
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  subgroupInfo.requiredSubgroupSize = requiredSubgroupSize;
  VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stage.pNext = requiredSubgroupSize ? &subgroupInfo : nullptr;
  stage.flags = requiredSubgroupSize ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
  stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, stage.module = module, stage.pName = "main";
  stage.pSpecializationInfo = constants.entries.empty() ? nullptr : &specialization;
  VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  info.stage = stage, info.layout = pipelineLayout_;
  Pipeline result;
  result.label = label;
  nrhost::check(g.fn.CreateComputePipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr, &result.pipeline), (std::string("the kernel «") + label + "»").c_str());
  return result;
}

std::string Context::pipelineStatistics(const Pipeline &, bool) { return "n/a"; }

void Context::destroyPipeline(Pipeline &pipeline) {
  if (pipeline.pipeline) g.fn.DestroyPipeline(device_, pipeline.pipeline, nullptr);
  pipeline = Pipeline{};
}

/* a set per GLSL dispatch of a tape, made when the tape is and kept for the device's life: a tape's sets are never
   written again, so a command buffer that still names one is never left with another's */
VkDescriptorSet Context::allocateSet(const Buffer *const bindings[kGenericBindings], const VkDeviceSize offsets[kGenericBindings],
                                     const VkDeviceSize ranges[kGenericBindings]) {
  const nrhost::Functions &fn = g.fn;
  if (g.setsLeft == 0) {
    const uint32_t sets = 256;
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sets * kGenericBindings};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = sets, pi.poolSizeCount = 1, pi.pPoolSizes = &size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    nrhost::check(fn.CreateDescriptorPool(device_, &pi, nullptr, &pool), "vkCreateDescriptorPool");
    g.setPools.push_back(pool), g.setsLeft = sets;
  }
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = g.setPools.back(), ai.descriptorSetCount = 1, ai.pSetLayouts = &setLayout_;
  VkDescriptorSet set = VK_NULL_HANDLE;
  nrhost::check(fn.AllocateDescriptorSets(device_, &ai, &set), "vkAllocateDescriptorSets");
  g.setsLeft--;
  VkDescriptorBufferInfo infos[kGenericBindings];
  VkWriteDescriptorSet writes[kGenericBindings];
  for (uint32_t i = 0; i < kGenericBindings; i++) {
    const Buffer *buffer = bindings[i] ? bindings[i] : &dummy_;
    infos[i] = {buffer->buffer, offsets ? offsets[i] : 0, ranges && ranges[i] ? ranges[i] : VK_WHOLE_SIZE};
    writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[i].dstSet = set, writes[i].dstBinding = i, writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, writes[i].pBufferInfo = &infos[i];
  }
  fn.UpdateDescriptorSets(device_, kGenericBindings, writes, 0, nullptr);
  return set;
}
void Context::resetDescriptorPool() {}
void Context::resetDescriptorPool(uint32_t) {}

VkCommandBuffer Context::beginCommands() { nrhost::fail("the network has no command buffers of its own inside a game"); }
void Context::endAndSubmit(VkCommandBuffer, bool) { nrhost::fail("the network has no queue of its own inside a game"); }

void Context::computeBarrier(VkCommandBuffer tape) { nrhost::put(tape, Op{nrhost::kBarrier}); }
void Context::transferBarrier(VkCommandBuffer tape) { nrhost::put(tape, Op{nrhost::kTransferBarrier}); }

VkQueryPool Context::createTimestampPool(uint32_t) { nrhost::fail("the sources' own profile is not used inside a game"); }
std::vector<double> Context::readTimestampsMs(VkQueryPool, uint32_t) { return {}; }

VkDeviceAddress Context::deviceAddress(const Buffer &buffer) const {
  VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  info.buffer = buffer.buffer;
  const VkDeviceAddress address = g.fn.GetBufferDeviceAddress(device_, &info);
  if (!address) nrhost::fail(std::string("the game's device gives no address for «") + buffer.label + "» (bufferDeviceAddress is off in it)");
  return address;
}

VkCudaModuleNV Context::createCudaModule(const std::string &ptx) {
  VkCudaModuleCreateInfoNV info{VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV};
  info.dataSize = ptx.size() + 1, info.pData = ptx.c_str();
  VkCudaModuleNV module = VK_NULL_HANDLE;
  nrhost::check(g.fn.CreateCudaModuleNV(device_, &info, nullptr, &module), "vkCreateCudaModuleNV");
  g.moduleText[(uint64_t)module] = ptx;
  return module;
}

VkCudaFunctionNV Context::createCudaFunction(VkCudaModuleNV module, const char *name) {
  const auto text = g.moduleText.find((uint64_t)module);
  if (text == g.moduleText.end()) nrhost::fail(std::string("no PTX kept for the module of ") + name);
  std::vector<uint8_t> signature = nrhost::signatureOf(text->second, name);
  if (signature.size() > nrhost::kMaxParams) nrhost::fail(std::string(name) + " has too many parameters");
  VkCudaFunctionCreateInfoNV info{VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV};
  info.module = module, info.pName = name;
  VkCudaFunctionNV function = VK_NULL_HANDLE;
  nrhost::check(g.fn.CreateCudaFunctionNV(device_, &info, nullptr, &function), (std::string("vkCreateCudaFunctionNV ") + name).c_str());
  g.signatures[(uint64_t)function] = std::move(signature);
  g.moduleText.erase(text);   /* one function per module in these sources */
  return function;
}

void Context::destroyCudaFunction(VkCudaFunctionNV function) {
  if (function) g.fn.DestroyCudaFunctionNV(device_, function, nullptr), g.signatures.erase((uint64_t)function);
}
void Context::destroyCudaModule(VkCudaModuleNV module) {
  if (module) g.fn.DestroyCudaModuleNV(device_, module, nullptr), g.moduleText.erase((uint64_t)module);
}

/* onto the tape: each parameter's value is copied now (the sources hand pointers to their locals) */
void Context::cudaLaunch(VkCommandBuffer tape, VkCudaFunctionNV function, uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t blockX,
                         uint32_t sharedBytes, const void *const *params, size_t paramCount) {
  const auto signature = g.signatures.find((uint64_t)function);
  if (signature == g.signatures.end() || signature->second.size() != paramCount)
    nrhost::fail("a kernel is launched with " + std::to_string(paramCount) + " parameters, and its PTX says otherwise");
  nrhost::Tape *t = nrhost::tapeOf(tape);
  Op op{nrhost::kLaunch};
  op.h0 = (uint64_t)function;
  op.a = gridX, op.b = gridY, op.c = gridZ, op.d = blockX, op.e = sharedBytes;
  op.count = (uint8_t)paramCount, op.v0 = t->values.size();
  for (size_t i = 0; i < paramCount; i++) {
    uint64_t value = 0;
    std::memcpy(&value, params[i], signature->second[i]);
    t->values.push_back(value);
  }
  t->ops.push_back(op);
}

}  // namespace vk
