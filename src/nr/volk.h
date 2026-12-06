/* volk.h — what third_party/OpenDLSS-NR's sources get when they include <volk.h>.

   Upstream calls Vulkan through volk's global function pointers and submits on a queue of its own. Inside a game there
   is no queue to submit on (the game's is the game's) and nothing may be linked: the plugin gets the device's functions
   from the layer. So this header stands in for volk, with the network's sources unchanged:

     - the few commands those sources record with are declared here as plain functions, and nr_host.cpp implements them
       as writes to a TAPE: the «command buffer» the graph is recorded into is a list of our own, made once per render
       size on the loader thread and played into the game's command buffer at every hold;
     - everything else those sources need of Vulkan goes through vk::Context, whose implementation for a game's device
       is nr_host.cpp too (upstream's vk_context.cpp is not compiled). */
#pragma once
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef VK_ENABLE_BETA_EXTENSIONS
#define VK_ENABLE_BETA_EXTENSIONS   /* VK_NV_cuda_kernel_launch is declared in vulkan_beta.h */
#endif
#include <vulkan/vulkan.h>

#include <cstdlib>
#include <cstring>

void vkCmdBindPipeline(VkCommandBuffer tape, VkPipelineBindPoint point, VkPipeline pipeline);
void vkCmdBindDescriptorSets(VkCommandBuffer tape, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count,
                             const VkDescriptorSet *sets, uint32_t dynamicCount, const uint32_t *dynamicOffsets);
void vkCmdPushConstants(VkCommandBuffer tape, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void *values);
void vkCmdDispatch(VkCommandBuffer tape, uint32_t x, uint32_t y, uint32_t z);
void vkCmdFillBuffer(VkCommandBuffer tape, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, uint32_t data);
void vkCmdCopyBuffer(VkCommandBuffer tape, VkBuffer from, VkBuffer to, uint32_t count, const VkBufferCopy *regions);
void vkCmdResetQueryPool(VkCommandBuffer tape, VkQueryPool pool, uint32_t first, uint32_t count);
void vkCmdWriteTimestamp(VkCommandBuffer tape, VkPipelineStageFlagBits stage, VkQueryPool pool, uint32_t query);
void vkDestroyQueryPool(VkDevice device, VkQueryPool pool, const VkAllocationCallbacks *allocator);
/* named by an inline of vk_context.h that nothing here calls: there is no queue of ours to wait for */
VkResult vkQueueWaitIdle(VkQueue queue);
