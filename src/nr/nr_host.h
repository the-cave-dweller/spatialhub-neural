/* nr_host.h — the network's Vulkan host inside a game: what src/nr/network.cpp uses of nr_host.cpp.

   One device at a time (the state is the process's): bind() before the first vk::Context is made, unbind() after the
   last one is destroyed. */
#pragma once
#include <cstdint>
#include <string>

#include "volk.h"

#include "spatialhub/neural_plugin.h"

namespace nrhost {

/* the device's functions, from below the layer. False, with the reason, when the device cannot run the network */
bool bind(const ShnHost *host, VkInstance instance, VkPhysicalDevice physical, VkDevice device, std::string *why);
void unbind();
bool bound();

/* ---- the tape: what the graph records, kept to be played into the game's command buffers ---- */
struct Tape;
Tape *newTape();
void freeTape(Tape *tape);
VkCommandBuffer handleOf(Tape *tape);                 /* what the network's sources are handed as «the command buffer» */
/* barriers between launches (true), or as recorded (false: a chained graph has none between chained launches) */
void play(const Tape *tape, VkCommandBuffer commands);
struct TapeCount {
  uint32_t launches = 0, dispatches = 0, barriers = 0, fills = 0;
};
TapeCount count(const Tape *tape);

/* ---- uploads: there is no queue of ours, so what the model and the graph upload waits here and goes into the next
   hold's command buffer, in front of the network. Staging memory is freed some frames after that buffer ran ---- */
bool uploadsPending();
uint64_t flushUploads(VkCommandBuffer commands);       /* returns the bytes copied */
void releaseStaging();                                 /* the flushed copies have run: free their staging */

/* memory made through vk::Context since bind(), in bytes */
uint64_t deviceBytes();

}  // namespace nrhost
