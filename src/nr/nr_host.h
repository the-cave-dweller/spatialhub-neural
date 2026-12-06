/* nr_host.h — the network's Vulkan host on a device that is somebody else's: what src/nr/network.cpp uses of nr_host.cpp.

   Two owners use it, each from its own module (each module carries its own copy of this state):
     - the layer's module (src/plugin.cpp): the device is a GAME's, and what is recorded goes into the game's command buffers;
     - the viewer's module (src/viewer.cpp): the device is SpatialHub's viewer's, which turned on what the network needs when
       it made it, and what is recorded goes into a command buffer the viewer submits on its own queue right after.
   Both hand over a command buffer and submit it themselves, so the same host serves both: uploads wait for that command
   buffer, parameters are a uniform block, and the graph is a tape recorded once per size (nr_host.cpp says why each).

   One device at a time (the state is the module's): bind() before the first vk::Context is made, unbind() after the
   last one is destroyed. */
#pragma once
#include <cstdint>
#include <string>

#include "volk.h"

namespace nrhost {

/* whoever owns the device: a line for its log and the device's functions (from below the layer in a game; the viewer's
   own loader's in the viewer). `whose` names the device in what is said when it cannot run the network */
struct Owner {
  void *context = nullptr;
  void (*log)(void *context, const char *line) = nullptr;
  PFN_vkVoidFunction (*device_proc)(void *context, const char *name) = nullptr;
  PFN_vkVoidFunction (*instance_proc)(void *context, const char *name) = nullptr;
  const char *whose = "the game's device";
};

/* the device's functions. False, with the reason, when the device cannot run the network */
bool bind(const Owner &owner, VkInstance instance, VkPhysicalDevice physical, VkDevice device, std::string *why);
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
