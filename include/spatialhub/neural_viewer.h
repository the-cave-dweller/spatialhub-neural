/* neural_viewer.h — the interface between SpatialHub's viewer and the neural rendering plugin's viewer module. A C ABI,
   versioned, in the family of neural_plugin.h (the layer's): both sides include this file and neither links the other.

   WHAT IT IS FOR. The layer's module runs the network INSIDE a game, at the upscaler's evaluate. This one runs it in
   SpatialHub's viewer, on the FINISHED frame the viewer has captured: the desktop (Full 3D), a video, and any game, with
   or without an upscaler of its own. The pass goes first, on the captured 2D frame: before the shader effects, before
   frame generation and before the weave, so both eyes are made from the same edited picture.

   WHERE THE MODULE LIVES: in the plugin's folder (neural_plugin.h says where that is), named by the manifest:
       viewer = viewer.so    the module the viewer opens; no such line: the plugin has no viewer module
   SPATIALHUB_NEURAL_VIEWER=/full/path/to/module.so names a module directly, without a manifest (for tests).

   ITS SETTINGS: the same file as the layer's, ~/.config/spatialhub/plugins/neural.conf, in sections of their OWN:
       [desktop]             the desktop (Full 3D)
       [video]               a video
       [viewer]              a game through the viewer, for every game; [viewer:<Steam app id>] is a game's own
   Nothing is inherited from a game's in-game section or from [default]: those are the layer's. The viewer hands the
   module the lines that hold for what is in sight (see `configure`), and after them lines of its own:
       aside = <reason>      the viewer is standing aside: a renderer inside the game is acting on this picture already
                             (never two neural passes on one picture). The module records nothing and says so

   THE DEVICE IS THE VIEWER'S OWN, with a queue of its own. `query_device` says, before the viewer makes it, which
   extensions and feature structs the network needs turned on (RTX 40 and newer only); a card that cannot gets a reason
   instead, which the viewer shows. The viewer makes its device with them where the card has them.

   ONE CALL PER SOURCE FRAME. `record` gets a command buffer of the viewer's, recording, primary, outside a render pass,
   which the viewer submits on its own queue right after and before anything that reads `out`. The module may record
   anything a compute queue runs, its own bound state included: the viewer assumes none of its own survives the call.
   It reads `color` (never writes it: it may be the compositor's own buffer) and writes the whole of `out`. A module that
   is not ready, or is off, or standing aside, returns SHV_RECORD_NOTHING and the viewer shows `color` as it came.
   Nothing here blocks.

   What the recorded commands use stays alive until `destroy`. The viewer waits for its device to be idle before it.

   Version 1 (2026-12-06). A module of another version is not loaded. New fields go at the end of a struct, behind
   `struct_size`; a reader checks the size before touching them. */
#ifndef SPATIALHUB_NEURAL_VIEWER_H
#define SPATIALHUB_NEURAL_VIEWER_H

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SHV_ABI_VERSION 1u
#define SHV_ENTRY_SYMBOL "shv_plugin_entry"
#define SHV_PLUGIN_ID "neural"
#define SHV_MANIFEST_NAME "plugin.conf"
#define SHV_MANIFEST_KEY "viewer"

/* what the frame is: each has settings of its own */
#define SHV_CONTENT_DESKTOP 0u
#define SHV_CONTENT_VIDEO 1u
#define SHV_CONTENT_GAME 2u
#define SHV_CONTENT_COUNT 3u

/* an image of the viewer's. `image` is VK_NULL_HANDLE when the viewer has none for this frame */
typedef struct ShvImage {
  VkImage image;
  VkFormat format;
  VkExtent2D extent;
  VkImageUsageFlags usage;
  VkImageLayout layout;          /* the layout it is in, and is left in */
  uint32_t reserved[4];
} ShvImage;

#define SHV_FRAME_HDR 1u      /* `color` holds scene values (an HDR capture): `paper_white` is the value that is display white.
                                 Without it the colour is display-referred already (an SDR capture: sRGB code values) */
#define SHV_FRAME_RESET 2u    /* a cut: the frame before this one is not this picture (another window, another video) */
#define SHV_FRAME_FLOW 4u     /* `flow` is the motion from the frame of the call before this one to this frame */

typedef struct ShvFrame {
  uint32_t struct_size;
  uint32_t content;               /* one SHV_CONTENT_* */
  uint64_t frame;                 /* source frames handed over so far */
  VkCommandBuffer command_buffer;
  ShvImage color;                 /* the captured frame: to read (TRANSFER_SRC) */
  ShvImage out;                   /* where the edited picture goes: the colour's size, TRANSFER_DST */
  /* optional. Optical flow of the picture (Weft's, in the viewer): a two-channel vector per texel, at any size, which
     times `flow_scale` is the step from a pixel of this frame to where it was in the frame before, in parts of the
     picture (x right, y down). `flow_lanes`: 0, the image's first two channels hold it; 1, its last two */
  ShvImage flow;
  float flow_scale[2];
  uint32_t flow_lanes;
  /* optional. The viewer's depth map of the picture, at any size, possibly a frame or two old: its first channel is how
     near, 1 the nearest. For masks around the network; the network itself does not read it */
  ShvImage depth;
  uint32_t flags;                 /* SHV_FRAME_* */
  float paper_white;              /* with SHV_FRAME_HDR; 0: not known */
  /* the preview's compare line, in parts of the picture's width: the picture as it came left of it, the edit right of
     it. Below 0: no line, the whole picture is edited */
  float compare_split;
  uint32_t reserved[16];
} ShvFrame;

/* what `record` did */
#define SHV_RECORD_NOTHING 0u
#define SHV_RECORD_DONE 1u     /* `out` holds the picture to show in place of `color` */

/* what the viewer offers. One per device; `context` goes back in every call */
typedef struct ShvHost {
  uint32_t struct_size;
  uint32_t abi_version;
  void *context;
  void (*log)(void *context, const char *line);   /* one line for the viewer's log, behind «[neural-viewer] » */
  /* the device's and the instance's functions, by name. NULL when there is no such function */
  PFN_vkVoidFunction (*device_proc)(void *context, const char *name);
  PFN_vkVoidFunction (*instance_proc)(void *context, const char *name);
} ShvHost;

/* asked before the viewer's device is made: what the module needs turned on in it */
typedef struct ShvDeviceRequest {
  uint32_t struct_size;
  uint32_t extension_count;
  const char *const *extensions;   /* all of them, or the module cannot run on this card */
  /* a chain of feature structs, in two parts. First, in any order, those of the types the viewer passes itself
     (VkPhysicalDeviceFeatures2 and the Vulkan 1.1, 1.2 and 1.3 feature structs): each is merged into the viewer's own,
     every feature it sets turned on there. After them the module's own (an extension's feature structs): that tail is
     linked into the device's chain as it is. The viewer writes nothing into the chain, which the module owns and must
     leave as it is until `create`. A chain with one of the first kind after one of the second is not taken */
  const void *features;
  /* why this card cannot run the module, in English, for the viewer to show; NULL when it can. The module owns the text */
  const char *refusal;
} ShvDeviceRequest;

typedef struct ShvDeviceInfo {
  uint32_t struct_size;
  VkInstance instance;
  VkPhysicalDevice physical_device;
  VkDevice device;
  uint32_t queue_family;           /* of the queue the command buffers run on */
  uint32_t vendor_id, device_id;
  const char *device_name;
  uint32_t extension_count;
  const char *const *extensions;   /* enabled on the device */
  uint32_t request_granted;        /* 1: everything `query_device` asked for is on */
  const char *config_path;         /* the settings file */
  const char *state_dir;           /* where the status file goes (the layer's folder under /tmp, shared with the panel) */
} ShvDeviceInfo;

typedef struct ShvPlugin {
  uint32_t struct_size;
  uint32_t abi_version;
  const char *name;
  const char *version;
  /* `host->context` has no device yet: only `log` and `instance_proc` work */
  void (*query_device)(const ShvHost *host, VkPhysicalDevice physical_device, ShvDeviceRequest *request);
  /* the device exists. NULL back: the module stays out of this viewer */
  void *(*create)(const ShvHost *host, const ShvDeviceInfo *info);
  /* the device is idle and about to be destroyed */
  void (*destroy)(void *self);
  /* the settings that hold for one kind of content, at first and whenever they change: lines of `key = value`, a later
     line ruling over an earlier one. `enabled` (0, 1) is read by the viewer too */
  void (*configure)(void *self, uint32_t content, const char *settings);
  /* see the top of this file. Returns SHV_RECORD_* */
  uint32_t (*record)(void *self, const ShvFrame *frame);
  /* once per frame the viewer presents: timings, the status file, releasing what is no longer used */
  void (*tick)(void *self, uint64_t presented);
  /* optional: one line for the viewer's log; returns its length */
  int (*status)(void *self, char *out, size_t size);
} ShvPlugin;

/* the module's only export. NULL back: this module does not speak `host_abi` */
typedef const ShvPlugin *(*ShvEntry)(uint32_t host_abi);

#ifdef __cplusplus
}
#endif
#endif
