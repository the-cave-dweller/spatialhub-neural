/* neural_plugin.h — the interface between SpatialHub's Vulkan layer (inside the game) and an optional neural rendering
   plugin. A C ABI, versioned: both sides include this file and neither links the other.

   WHERE THE PLUGIN LIVES (SpatialHub's layout for every plugin; this one's id is «neural»):
       ~/.local/share/spatialhub/plugins/neural/      the user's own, no root needed; seen inside Steam's container
       /usr/lib/spatialhub/plugins/neural/            the system's (and /usr/local/lib/…; under /run/host in the container)
   with, in that folder, a manifest `plugin.conf` of `key = value` lines and the module the layer opens:
       id = neural           must be this
       abi = 1               must be SHN_ABI_VERSION: another one is not even opened
       version = 0.1.0       the plugin's own, for the log
       layer = layer.so      the module's file in this folder; `layer.so` when the line is missing
       requires = layer      what it needs of the host, for packages and people; not read here
   SPATIALHUB_NEURAL_PLUGIN=/full/path/to/module.so names a module directly, without a manifest (for tests).

   ITS SETTINGS: ~/.config/spatialhub/plugins/neural.conf, `key = value` lines under `[default]` (or before any section)
   and under `[<Steam app id>]` for a game's own, which rule over the default ones. The layer hands the plugin the lines
   that hold for the running game, default ones first (see `configure`).

   This file is the model for SpatialHub's other plugin interfaces: C only, one version constant, `struct_size` first in
   every struct that may grow, and a table of host functions instead of symbols to link.

   What the layer does for the plugin: it finds the upscaler's evaluate in the game's command buffers (DLSS as CUDA
   kernels, capa/neural_hook.h) and, right before the first kernel that reads the colour input (SHN_STAGE_BEFORE_UPSCALER)
   or right after the last one that writes the output (SHN_STAGE_AFTER_UPSCALER), hands the plugin that command buffer
   with the frame's images. The plugin records its work there and the game's own commands go on after it, so the
   upscaler reads what the plugin wrote: no second queue, no wait on the host, no submit taken apart.

   What `record` may put in the command buffer (it is the GAME's, recording, primary, outside a render pass):
     - barriers, transfer commands (copy, blit, vkCmdUpdateBuffer), queries;
     - a compute pipeline, descriptor sets on the compute bind point and dispatches: say so with
       SHN_RECORD_COMPUTE_STATE and the layer binds the game's compute pipeline and descriptor sets again;
     - kernel launches, which touch no bound state.
   What it may not: push constants (they are shared with the game's graphics stages and cannot be put back), anything
   on the graphics bind point, dynamic state, render passes, vkCmdBindDescriptorBuffersEXT, secondary command buffers.
   The game's images come back in the layout they were in, with the plugin's writes visible to every later command.
   Whatever the recorded commands use stays alive until `destroy`, or for 120 presents after its last use.

   The layer calls into one plugin instance from one thread at a time. Calls are made with none of the layer's locks
   held. Nothing here blocks: a plugin that is not ready returns SHN_RECORD_NOTHING and the frame goes on untouched.

   Version 1 (2026-12-06). A plugin of another version is not loaded. New fields go at the end of a struct, behind
   `struct_size`; a reader checks the size before touching them. */
#ifndef SPATIALHUB_NEURAL_PLUGIN_H
#define SPATIALHUB_NEURAL_PLUGIN_H

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SHN_ABI_VERSION 1u
#define SHN_ENTRY_SYMBOL "shn_plugin_entry"
#define SHN_PLUGIN_ID "neural"
#define SHN_MANIFEST_NAME "plugin.conf"
#define SHN_DEFAULT_MODULE "layer.so"

/* where in the frame the plugin is called; also the bits of the user's choice */
#define SHN_STAGE_BEFORE_UPSCALER 1u   /* on the upscaler's colour input, render size */
#define SHN_STAGE_AFTER_UPSCALER 2u    /* on its output, before the game's post-processing and HUD */

/* a game's image. `image` is VK_NULL_HANDLE when the layer does not know it in this frame */
typedef struct ShnImage {
  VkImage image;
  VkFormat format;
  VkExtent2D extent;
  VkImageUsageFlags usage;       /* as the game created it, with what the layer added */
  VkImageLayout layout;          /* VK_IMAGE_LAYOUT_UNDEFINED: not tracked (NVIDIA's driver does not look at it; use GENERAL) */
  VkSampleCountFlagBits samples;
  uint32_t reserved[3];
} ShnImage;

#define SHN_FRAME_JITTER 1u         /* `jitter` is the game's */
#define SHN_FRAME_MOTION_SCALE 2u   /* `motion_scale` is the game's */
#define SHN_FRAME_RESET 4u          /* the game resets the upscaler's history on this frame */
#define SHN_FRAME_INFERRED 8u       /* the images' roles were worked out from the kernels' parameters, not told by the game */
#define SHN_FRAME_GUIDED 16u        /* the evaluate reads guide images of the input's size besides colour, depth and vectors (albedo, normals…), as
                                       Ray Reconstruction does: its colour input is the noisy frame, not a picture to edit before the upscaler */

typedef struct ShnFrame {
  uint32_t struct_size;
  uint32_t stage;                 /* one SHN_STAGE_* */
  uint64_t frame;                 /* presents seen on this device */
  uint64_t evaluate;              /* evaluates of the upscaler seen on this device */
  VkCommandBuffer command_buffer;
  uint32_t queue_family;          /* of the command buffer's pool; UINT32_MAX: not known */
  VkQueueFlags queue_flags;       /* of that family; 0: not known */
  ShnImage color;                 /* what to edit, in place */
  ShnImage depth;                 /* the frame's depth (a depth format, or R32 handed over as colour) */
  ShnImage motion;                /* motion vectors */
  ShnImage exposure;              /* the game's 1x1 exposure value */
  VkExtent2D render_extent;       /* the upscaler's input size; 0: not known */
  VkExtent2D output_extent;       /* its output size; 0: not known */
  uint32_t flags;                 /* SHN_FRAME_* */
  float jitter[2];                /* render pixels */
  float motion_scale[2];          /* stored vectors times this are render pixels */
  float pre_exposure;             /* 0: not known */
  uint32_t reserved[16];
} ShnFrame;

/* what `record` did */
#define SHN_RECORD_NOTHING 0u
#define SHN_RECORD_DONE 1u            /* commands went into the command buffer */
#define SHN_RECORD_COMPUTE_STATE 2u   /* they bound a compute pipeline or descriptor sets: the layer puts the game's back */

/* what the layer offers. One per device; `context` goes back in every call */
typedef struct ShnHost {
  uint32_t struct_size;
  uint32_t abi_version;
  void *context;
  /* one line for the layer's log (/tmp/odysseyvk-capa-<uid>/capa-<pid>.log), which puts «[neural-plugin] » in front
     and limits how many a second get through */
  void (*log)(void *context, const char *line);
  /* the functions BELOW this layer (the driver's, or the next layer's): what the plugin calls never comes back
     through the layer's own hooks. NULL when the device has no such function */
  PFN_vkVoidFunction (*device_proc)(void *context, const char *name);
  PFN_vkVoidFunction (*instance_proc)(void *context, const char *name);
} ShnHost;

/* asked before the game's device is created: what the plugin needs turned on in it */
typedef struct ShnDeviceRequest {
  uint32_t struct_size;
  uint32_t extension_count;
  const char *const *extensions;   /* added when the card has them and the game did not ask for them */
  const void *features;            /* a chain of feature structs to add; one whose sType the game already passes is left out */
} ShnDeviceRequest;

typedef struct ShnDeviceInfo {
  uint32_t struct_size;
  VkInstance instance;
  VkPhysicalDevice physical_device;
  VkDevice device;
  uint32_t vendor_id, device_id;
  const char *device_name;
  uint32_t extension_count;
  const char *const *extensions;   /* enabled on the device, the added ones included */
  uint32_t features_added;         /* 1: the request's feature chain went in whole */
  const char *app_id;              /* Steam's, or "" */
  const char *executable;          /* the process's name */
  const char *config_path;         /* the settings file (see `configure`) */
  const char *state_dir;           /* where the layer keeps its log: dumps go there */
} ShnDeviceInfo;

typedef struct ShnPlugin {
  uint32_t struct_size;
  uint32_t abi_version;
  const char *name;
  const char *version;
  /* optional (may be NULL). `host->context` has no device yet: only `log` and `instance_proc` work */
  void (*query_device)(const ShnHost *host, VkPhysicalDevice physical_device, ShnDeviceRequest *request);
  /* the device exists. NULL back: the plugin stays out of this device */
  void *(*create)(const ShnHost *host, const ShnDeviceInfo *info);
  /* the device is idle and about to be destroyed */
  void (*destroy)(void *self);
  /* the running game's settings, when the file is first read and whenever it changes (looked at once a second): lines
     of `key = value`, the default ones first and the game's own after them, so that a later line rules. The layer
     itself reads `enabled` (0, 1) and `placement` (before, after, both); the rest is the plugin's: strength, preset,
     model_resolution, compare, compare_split, debug... `placement = auto` offers the plugin BOTH stages: it does its work
     at one of them (before the upscaler where it can; see SHN_FRAME_GUIDED) and returns SHN_RECORD_NOTHING at the other */
  void (*configure)(void *self, const char *settings);
  /* see the top of this file. Returns SHN_RECORD_* */
  uint32_t (*record)(void *self, const ShnFrame *frame);
  /* once per vkQueuePresentKHR of the device, before it goes down */
  void (*present)(void *self, uint64_t frame);
  /* optional: one line for the layer's ten-second summary; returns its length */
  int (*status)(void *self, char *out, size_t size);
} ShnPlugin;

/* the library's only export. NULL back: this plugin does not speak `host_abi` */
typedef const ShnPlugin *(*ShnEntry)(uint32_t host_abi);

#ifdef __cplusplus
}
#endif
#endif
