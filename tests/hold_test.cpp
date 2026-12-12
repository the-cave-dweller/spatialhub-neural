/* hold_test.cpp — the hold, without a game: a small Vulkan program that does around a kernel launch what a game does
   around a DLSS evaluate, run through SpatialHub's real layer with this plugin in it. No window, no swapchain.

   Each «frame» records ONE command buffer, as DXVK does:
       colour (render size), depth and motion vectors are filled
       the game's own compute pass is bound and dispatched (marker 0)           ← the game's compute state
       its push constant changes to 1
       launch 0: reads colour, depth, motion and its own history as textures     ← the plugin goes BEFORE this one
       colour is blitted, enlarged, into the output                              (what the upscaler does with what it read)
       launch 1: the output as a surface
       launch 2: reads the output as a texture, writes its history as a surface  ← the plugin goes AFTER this one
       the game's pass is dispatched again with NOTHING bound again (marker 1)
   which is the shape measured in a real game (Raji, DLSS through DXVK): the history is read first and written by the
   last launch, from the output; the output is written before anything reads it.
       colour, output and the markers are copied out
   and checks, once the card has run it:
     - the first frames, while the layer identifies the evaluate, come out untouched;
     - from then on the colour carries the test pass left of the compare line and is as it was right of it;
     - the output carries the enlarged EDITED colour (the «upscaler» read what the plugin wrote), and the after-pass over it;
     - both markers are right: the game's pipeline, descriptor set and push constants survived.

   The layer and the plugin come from the environment (tests/run_hold_test.sh sets it):
       VK_IMPLICIT_LAYER_PATH=<dir with the layer's manifest> ODYSSEYVK=1 SPATIALHUB_NEURAL=1
       SPATIALHUB_NEURAL_PLUGIN=<libspatialhub_neural.so> SPATIALHUB_NEURAL_CONFIG=<file>
   Without them it runs the same commands and expects every frame untouched (`--expect none`): the game's side alone.

   The layer counts frames, reads its settings and asks the plugin for its timings at each vkQueuePresentKHR. There is no
   window here, so each frame ends with a present of NO swapchain: not a valid call, but one the layer handles before the
   driver sees it and the driver answers at once. `--no-present` leaves it out (the hold itself does not need it).

   Frames are 6 ms apart: the layer does not edit one image twice within 4 ms (see capa/neural_hook.h in SpatialHub).

   `--network` is the same game with a real picture in its colour (`--image FILE`, raw RGBA16F of `--size WxH`; without
   it, one drawn here) and the plugin's network in the hold: the settings have the compare line in the middle, so the left
   half must come back changed, with every value finite, and the right half as it was. The network loads on a thread of
   its own, so the first frames go untouched; `--frames` must outlast that.

   Usage: hold_test [--gpu NAME] [--format rgba16f|r11g11b10] [--frames N] [--expect both|before|after|none]
                    [--descriptor-buffer] [--no-present] [--network [--size WxH] [--image FILE.rgba16f]]
                    [--guides N [--guides-until FRAME]]
   `--guides 3` makes the first launch name three more colour images of the input's size, as Ray Reconstruction's does
   (albedos, normals): with `placement = auto` the plugin must then leave the input alone and edit the output instead,
   and go back to the input from frame `--guides-until` on, when the launch stops naming them. `--expect after` then
   means: at the end, the output edited and the colour untouched.

   `--rr-pan N [--rr-noise A]` (0.5.29, with `--network --guides 3` and `placement = before`) is a path-traced game in motion,
   as Ray Reconstruction's input is in Cyberpunk 2077: every frame the whole picture is drawn again, squeezed, in both halves of the
   colour, moved N pixels to the left of the frame before, under noise that is new each frame (each value times exp(A·n), n
   near normal: 1-sample light); the motion vectors say so. In the top half a bright disc stands still on the screen, so the
   ground comes out from behind its left edge: that band has no history of its own, and the bottom half is the same picture
   under the same noise without the disc. Measured on the edited colour, from the gain the plugin left on each pixel (edited
   over drawn, in luminance), over the frames after the first 90 held:
     edit      the mean |log2 gain| in the bottom half: how much the plugin changes the light at all;
     flicker   the mean change of log2 gain from one frame to the next, at the place the vectors say each pixel was: what
               Ray Reconstruction would gather as light that keeps changing;
     behind / ahead  the mean difference of log2 gain between the top half and the bottom half, in the band the disc has just
               left (8 frames of motion wide) and in the band of the same width on its other side. What the disc itself
               does to the answers around it shows on both sides; a trail of the disc's own edit, only behind it.
   `--rr-dump FILE.pgm` writes the last frame's gain (grey 128 = 1, a stop either way = 64 levels).
   `--rr-still-vectors` hands over vectors that say nothing moves while the picture does (a layer that took the wrong image
   for them, a game that gives none for what moves): the kept gain is then read from the wrong place everywhere, and must
   still not be dragged along.
   `--rr-check` fails the test unless the trail is under 0.05 stops, the flicker is under the edit, and there is an edit at all
   (0.5.11 measured, at 8 px a frame and noise 0.6: trail 0.245, flicker 0.485 over an edit of 0.378). */
#include <vulkan/vulkan.h>

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "game_pass_spv.h"

#define CHECK(x) \
  do { \
    const VkResult r_ = (x); \
    if (r_ != VK_SUCCESS) { \
      std::fprintf(stderr, "hold_test: %s failed (%d) at line %d\n", #x, (int)r_, __LINE__); \
      std::exit(2); \
    } \
  } while (0)

static uint16_t floatToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int e = (int)((x >> 23) & 0xff) - 127 + 15;
  uint32_t m = x & 0x7fffffu;
  if (e <= 0) return (uint16_t)sign;
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);
  return (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
}
static float halfToFloat(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0) v = std::ldexp((float)m, -24);
  else if (e == 31) v = m ? NAN : INFINITY;
  else v = std::ldexp((float)(m | 1024), (int)e - 25);
  return s ? -v : v;
}

struct Img {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t w = 0, h = 0;
};
struct Buf {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void *mapped = nullptr;
};

static VkPhysicalDevice g_pd;
static VkDevice g_dev;
static VkPhysicalDeviceMemoryProperties g_mem;

static uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < g_mem.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (g_mem.memoryTypes[i].propertyFlags & want) == want) return i;
  std::fprintf(stderr, "hold_test: no memory type\n");
  std::exit(2);
}
static Img makeImage(VkFormat f, uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImageAspectFlags aspect) {
  Img im;
  im.format = f, im.w = w, im.h = h;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D, ci.format = f, ci.extent = {w, h, 1}, ci.mipLevels = 1, ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT, ci.tiling = VK_IMAGE_TILING_OPTIMAL, ci.usage = usage;
  CHECK(vkCreateImage(g_dev, &ci, nullptr, &im.image));
  VkMemoryRequirements mr{};
  vkGetImageMemoryRequirements(g_dev, im.image, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size, ai.memoryTypeIndex = memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  CHECK(vkAllocateMemory(g_dev, &ai, nullptr, &im.memory));
  CHECK(vkBindImageMemory(g_dev, im.image, im.memory, 0));
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = im.image, vi.viewType = VK_IMAGE_VIEW_TYPE_2D, vi.format = f, vi.subresourceRange = {aspect, 0, 1, 0, 1};
  CHECK(vkCreateImageView(g_dev, &vi, nullptr, &im.view));
  return im;
}
static Buf makeBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void *chain = nullptr) {
  Buf b;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.size = size, ci.usage = usage;
  CHECK(vkCreateBuffer(g_dev, &ci, nullptr, &b.buffer));
  VkMemoryRequirements mr{};
  vkGetBufferMemoryRequirements(g_dev, b.buffer, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = chain;
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  CHECK(vkAllocateMemory(g_dev, &ai, nullptr, &b.memory));
  CHECK(vkBindBufferMemory(g_dev, b.buffer, b.memory, 0));
  CHECK(vkMapMemory(g_dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
  return b;
}
static void toGeneral(VkCommandBuffer cb, const Img &im, VkImageAspectFlags aspect) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = im.image, b.subresourceRange = {aspect, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}
static void wait(VkCommandBuffer cb) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

int main(int argc, char **argv) {
  std::string gpu, expect = "both";
  VkFormat colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
  int frames = 8;
  bool descriptorBuffer = false, presents = true, network = false, both = false;
  uint32_t W = 320, H = 180;
  std::string imagePath;
  int guides = 0, guidesUntil = 1 << 30;   /* guide images the first launch names, as Ray Reconstruction's does, and until which frame */
  int rrPan = -1;            /* (0.5.29) the path-traced game in motion: pixels a frame; -1 = not that test */
  float rrNoise = 0.6f;
  std::string rrDump;
  bool rrStillVectors = false, rrCheck = false;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--gpu" && i + 1 < argc) gpu = argv[++i];
    else if (a == "--format" && i + 1 < argc) colorFormat = std::string(argv[++i]) == "r11g11b10" ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 : VK_FORMAT_R16G16B16A16_SFLOAT;
    else if (a == "--frames" && i + 1 < argc) frames = std::atoi(argv[++i]);
    else if (a == "--expect" && i + 1 < argc) expect = argv[++i];
    else if (a == "--descriptor-buffer") descriptorBuffer = true;
    else if (a == "--no-present") presents = false;
    else if (a == "--network") network = true;
    else if (a == "--both") both = true;   /* (0.4.2) another model right of the line (compare_model): both halves edited */
    else if (a == "--size" && i + 1 < argc && std::sscanf(argv[++i], "%ux%u", &W, &H) == 2 && W >= 64 && H >= 64) {
    } else if (a == "--image" && i + 1 < argc) imagePath = argv[++i];
    else if (a == "--guides" && i + 1 < argc) guides = std::max(0, std::min(3, std::atoi(argv[++i])));
    else if (a == "--guides-until" && i + 1 < argc) guidesUntil = std::atoi(argv[++i]);
    else if (a == "--rr-pan" && i + 1 < argc) rrPan = std::max(0, std::atoi(argv[++i]));
    else if (a == "--rr-noise" && i + 1 < argc) rrNoise = (float)std::atof(argv[++i]);
    else if (a == "--rr-dump" && i + 1 < argc) rrDump = argv[++i];
    else if (a == "--rr-still-vectors") rrStillVectors = true;
    else if (a == "--rr-check") rrCheck = true;
    else {
      std::fprintf(stderr, "usage: hold_test [--gpu NAME] [--format rgba16f|r11g11b10] [--frames N] [--expect both|before|after|none] [--descriptor-buffer] [--no-present] "
                           "[--network [--size WxH] [--image FILE.rgba16f] [--guides N [--guides-until FRAME]] [--rr-pan N [--rr-noise A] [--rr-dump FILE.pgm]]]\n");
      return 2;
    }
  }
  const bool expectBefore = expect == "both" || expect == "before", expectAfter = expect == "both" || expect == "after";
  const bool rr = rrPan >= 0 && network;

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "hold_test", app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  const char *const instanceExts[] = {VK_KHR_SURFACE_EXTENSION_NAME};   /* only so that the device may have vkQueuePresentKHR */
  if (presents) ici.enabledExtensionCount = 1, ici.ppEnabledExtensionNames = instanceExts;
  VkInstance inst;
  CHECK(vkCreateInstance(&ici, nullptr, &inst));
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> pds(n);
  vkEnumeratePhysicalDevices(inst, &n, pds.data());
  g_pd = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  for (VkPhysicalDevice pd : pds) {
    VkPhysicalDeviceProperties p{};
    vkGetPhysicalDeviceProperties(pd, &p);
    if (p.vendorID != 0x10DE || (!gpu.empty() && !std::strstr(p.deviceName, gpu.c_str()))) continue;
    g_pd = pd, props = p;
    break;
  }
  if (!g_pd) {
    std::fprintf(stderr, "hold_test: SKIP, no NVIDIA card%s%s\n", gpu.empty() ? "" : " named ", gpu.c_str());
    return 77;
  }
  vkGetPhysicalDeviceMemoryProperties(g_pd, &g_mem);
  uint32_t qn = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &qn, nullptr);
  std::vector<VkQueueFamilyProperties> qf(qn);
  vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &qn, qf.data());
  uint32_t family = 0;
  for (uint32_t i = 0; i < qn; i++)
    if ((qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
      family = i;
      break;
    }
  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = family, qci.queueCount = 1, qci.pQueuePriorities = &prio;
  std::vector<const char *> exts = {VK_NVX_BINARY_IMPORT_EXTENSION_NAME, VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME};
  if (presents) exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
  VkPhysicalDeviceDescriptorBufferFeaturesEXT dbf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};
  VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  if (descriptorBuffer) {
    exts.push_back(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
    dbf.descriptorBuffer = VK_TRUE, bda.bufferDeviceAddress = VK_TRUE;
    dbf.pNext = &bda, dci.pNext = &dbf;
  }
  dci.queueCreateInfoCount = 1, dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = (uint32_t)exts.size(), dci.ppEnabledExtensionNames = exts.data();
  CHECK(vkCreateDevice(g_pd, &dci, nullptr, &g_dev));
  VkQueue queue;
  vkGetDeviceQueue(g_dev, family, 0, &queue);
  auto handleOf = (PFN_vkGetImageViewHandleNVX)vkGetDeviceProcAddr(g_dev, "vkGetImageViewHandleNVX");
  auto createModule = (PFN_vkCreateCuModuleNVX)vkGetDeviceProcAddr(g_dev, "vkCreateCuModuleNVX");
  auto createFunction = (PFN_vkCreateCuFunctionNVX)vkGetDeviceProcAddr(g_dev, "vkCreateCuFunctionNVX");
  auto launch = (PFN_vkCmdCuLaunchKernelNVX)vkGetDeviceProcAddr(g_dev, "vkCmdCuLaunchKernelNVX");
  auto destroyFunction = (PFN_vkDestroyCuFunctionNVX)vkGetDeviceProcAddr(g_dev, "vkDestroyCuFunctionNVX");
  auto destroyModule = (PFN_vkDestroyCuModuleNVX)vkGetDeviceProcAddr(g_dev, "vkDestroyCuModuleNVX");
  auto present = presents ? (PFN_vkQueuePresentKHR)vkGetDeviceProcAddr(g_dev, "vkQueuePresentKHR") : nullptr;
  if (!handleOf || !createModule || !createFunction || !launch) {
    std::fprintf(stderr, "hold_test: SKIP, %s has no kernel launches (VK_NVX_binary_import)\n", props.deviceName);
    return 77;
  }
  std::printf("hold_test: %s · colour %s · %d frames · expecting %s%s\n", props.deviceName, colorFormat == VK_FORMAT_R16G16B16A16_SFLOAT ? "RGBA16F" : "R11G11B10F",
              frames, expect.c_str(), descriptorBuffer ? " · the game binds with descriptor buffers" : "");

  /* the «game's» images: render 320x180 and output 640x360, or with the network the size asked for and an output as large */
  const uint32_t OW = network ? W : W * 2, OH = network ? H : H * 2;
  const VkImageUsageFlags kCopy = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  Img color = makeImage(colorFormat, W, H, kCopy | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
  Img depth = makeImage(VK_FORMAT_D32_SFLOAT, W, H, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        VK_IMAGE_ASPECT_DEPTH_BIT);
  Img motion = makeImage(VK_FORMAT_R16G16_SFLOAT, W, H, kCopy | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
  Img history = makeImage(VK_FORMAT_R16G16B16A16_SFLOAT, OW, OH, kCopy | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
  Img output = makeImage(VK_FORMAT_R16G16B16A16_SFLOAT, OW, OH, kCopy | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
  Img readColor = makeImage(VK_FORMAT_R16G16B16A16_SFLOAT, W, H, kCopy, VK_IMAGE_ASPECT_COLOR_BIT);
  Img guide[3];
  for (int i = 0; i < 3; i++) guide[i] = makeImage(VK_FORMAT_R16G16B16A16_SFLOAT, W, H, kCopy | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
  /* with the network: the picture the «game» draws each frame, kept here as halves */
  Img source = makeImage(VK_FORMAT_R16G16B16A16_SFLOAT, network ? W : 8, network ? H : 8, kCopy, VK_IMAGE_ASPECT_COLOR_BIT);
  std::vector<uint16_t> picture;
  if (network) {
    picture.resize((size_t)W * H * 4);
    bool read = false;
    if (!imagePath.empty()) {
      std::ifstream in(imagePath, std::ios::binary);
      in.read((char *)picture.data(), (std::streamsize)(picture.size() * 2));
      read = (size_t)in.gcount() == picture.size() * 2;
      if (!read) std::fprintf(stderr, "hold_test: %s is not %ux%u of RGBA16F: drawing a picture instead\n", imagePath.c_str(), W, H);
    }
    if (!read) {
      /* a scene of sorts, in scene-linear values: a sky's gradient, a ground with a grid, three lit balls */
      for (uint32_t y = 0; y < H; y++)
        for (uint32_t x = 0; x < W; x++) {
          const float u = ((float)x + 0.5f) / (float)W, v = ((float)y + 0.5f) / (float)H;
          float c[3];
          if (v < 0.55f) {
            const float t = v / 0.55f;
            c[0] = 0.25f + 0.45f * t, c[1] = 0.45f + 0.35f * t, c[2] = 0.85f - 0.1f * t;
          } else {
            const float d = (v - 0.55f) / 0.45f, gx = std::fabs(std::fmod(u * 12.0f / (0.3f + d), 1.0f) - 0.5f), gy = std::fabs(std::fmod(8.0f / (0.25f + d), 1.0f) - 0.5f);
            const float line = (gx < 0.04f || gy < 0.06f) ? 0.5f : 1.0f;
            c[0] = 0.32f * line * (0.5f + d * 0.5f), c[1] = 0.26f * line * (0.5f + d * 0.5f), c[2] = 0.18f * line * (0.5f + d * 0.5f);
          }
          const float balls[3][5] = {{0.25f, 0.62f, 0.10f, 0.9f, 0.25f}, {0.52f, 0.55f, 0.14f, 0.2f, 0.7f}, {0.80f, 0.66f, 0.08f, 0.9f, 0.8f}};
          for (const auto &b : balls) {
            const float dx = (u - b[0]) * (float)W / (float)H, dy = v - b[1], r2 = dx * dx + dy * dy;
            if (r2 < b[2] * b[2]) {
              const float nz = std::sqrt(1.0f - r2 / (b[2] * b[2])), light = std::fmax(0.0f, 0.5f * nz - 0.5f * dy / b[2] - 0.3f * dx / b[2]) + 0.08f;
              const float spec = std::pow(std::fmax(0.0f, nz * 0.8f - dy / b[2] * 0.5f - dx / b[2] * 0.3f), 40.0f) * 3.0f;
              c[0] = b[3] * light + spec, c[1] = b[4] * light + spec, c[2] = (1.2f - b[3]) * 0.6f * light + spec;
            }
          }
          uint16_t *px = &picture[((size_t)y * W + x) * 4];
          for (int k = 0; k < 3; k++) px[k] = floatToHalf(c[k]);
          px[3] = floatToHalf(1.0f);
        }
    }
  }
  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
  sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  VkSampler sampler;
  CHECK(vkCreateSampler(g_dev, &sci, nullptr, &sampler));
  auto handle = [&](const Img &im, VkDescriptorType type) {
    VkImageViewHandleInfoNVX hi{VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX};
    hi.imageView = im.view, hi.descriptorType = type, hi.sampler = type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? VK_NULL_HANDLE : sampler;
    return (uint64_t)handleOf(g_dev, &hi);
  };
  /* as DLSS registers them: the game's inputs as textures; its own history and the output both ways */
  const uint64_t hColor = handle(color, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), hDepth = handle(depth, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                 hMotion = handle(motion, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), hHistoryS = handle(history, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                 hHistoryT = handle(history, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), hOutput = handle(output, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                 hOutputT = handle(output, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
  std::printf("hold_test: handles: colour 0x%llx depth 0x%llx motion 0x%llx history 0x%llx/0x%llx output 0x%llx/0x%llx\n", (unsigned long long)hColor,
              (unsigned long long)hDepth, (unsigned long long)hMotion, (unsigned long long)hHistoryS, (unsigned long long)hHistoryT, (unsigned long long)hOutput,
              (unsigned long long)hOutputT);

  /* the kernel */
  std::ifstream pf(SHN_TEST_PTX);
  std::stringstream ps;
  ps << pf.rdbuf();
  std::string ptx = ps.str();
  if (ptx.empty()) {
    std::fprintf(stderr, "hold_test: cannot read %s\n", SHN_TEST_PTX);
    return 2;
  }
  VkCuModuleCreateInfoNVX mci{VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX};
  mci.dataSize = ptx.size() + 1, mci.pData = ptx.c_str();
  VkCuModuleNVX module;
  CHECK(createModule(g_dev, &mci, nullptr, &module));
  VkCuFunctionCreateInfoNVX fci{VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX};
  fci.module = module, fci.pName = "mock_upscaler";
  VkCuFunctionNVX function;
  CHECK(createFunction(g_dev, &fci, nullptr, &function));

  /* the game's own compute pass, with its descriptor set (or descriptor buffer) and a push constant */
  Buf marker = makeBuffer(16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | (descriptorBuffer ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0), nullptr);
  VkMemoryAllocateFlagsInfo addressable{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  addressable.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  if (descriptorBuffer) {   /* buffers named by address need memory made for it */
    vkDestroyBuffer(g_dev, marker.buffer, nullptr), vkFreeMemory(g_dev, marker.memory, nullptr);
    marker = makeBuffer(16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, &addressable);
  }
  Buf probe = makeBuffer(32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                 (descriptorBuffer ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0),
                         descriptorBuffer ? &addressable : nullptr);
  *(uint32_t *)marker.mapped = 0xC0DE0000u;
  const VkDescriptorSetLayoutBinding bind[] = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                               {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lci.flags = descriptorBuffer ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT : 0;
  lci.bindingCount = 2, lci.pBindings = bind;
  VkDescriptorSetLayout setLayout;
  CHECK(vkCreateDescriptorSetLayout(g_dev, &lci, nullptr, &setLayout));
  const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1, plci.pSetLayouts = &setLayout, plci.pushConstantRangeCount = 1, plci.pPushConstantRanges = &range;
  VkPipelineLayout layout;
  CHECK(vkCreatePipelineLayout(g_dev, &plci, nullptr, &layout));
  VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smci.codeSize = sizeof kGamePassSpv, smci.pCode = kGamePassSpv;
  VkShaderModule shader;
  CHECK(vkCreateShaderModule(g_dev, &smci, nullptr, &shader));
  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.flags = descriptorBuffer ? VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT : 0;
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, cpci.stage.module = shader, cpci.stage.pName = "main";
  cpci.layout = layout;
  VkPipeline pipeline;
  CHECK(vkCreateComputePipelines(g_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline));
  VkDescriptorSet set = VK_NULL_HANDLE;
  Buf descriptors;
  VkDeviceAddress descriptorsAt = 0;
  auto bindBuffers = (PFN_vkCmdBindDescriptorBuffersEXT)vkGetDeviceProcAddr(g_dev, "vkCmdBindDescriptorBuffersEXT");
  auto setOffsets = (PFN_vkCmdSetDescriptorBufferOffsetsEXT)vkGetDeviceProcAddr(g_dev, "vkCmdSetDescriptorBufferOffsetsEXT");
  if (!descriptorBuffer) {
    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1, dpci.poolSizeCount = 2, dpci.pPoolSizes = sizes;
    VkDescriptorPool pool;
    CHECK(vkCreateDescriptorPool(g_dev, &dpci, nullptr, &pool));
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = pool, dai.descriptorSetCount = 1, dai.pSetLayouts = &setLayout;
    CHECK(vkAllocateDescriptorSets(g_dev, &dai, &set));
    const VkDescriptorBufferInfo bi0{marker.buffer, 0, VK_WHOLE_SIZE}, bi1{probe.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[2]{};
    wr[0].sType = wr[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[0].dstSet = wr[1].dstSet = set, wr[0].descriptorCount = wr[1].descriptorCount = 1;
    wr[0].dstBinding = 0, wr[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, wr[0].pBufferInfo = &bi0;
    wr[1].dstBinding = 1, wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, wr[1].pBufferInfo = &bi1;
    vkUpdateDescriptorSets(g_dev, 2, wr, 0, nullptr);
  } else {
    auto layoutSize = (PFN_vkGetDescriptorSetLayoutSizeEXT)vkGetDeviceProcAddr(g_dev, "vkGetDescriptorSetLayoutSizeEXT");
    auto bindingOffset = (PFN_vkGetDescriptorSetLayoutBindingOffsetEXT)vkGetDeviceProcAddr(g_dev, "vkGetDescriptorSetLayoutBindingOffsetEXT");
    auto getDescriptor = (PFN_vkGetDescriptorEXT)vkGetDeviceProcAddr(g_dev, "vkGetDescriptorEXT");
    auto addressOf = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(g_dev, "vkGetBufferDeviceAddress");
    VkPhysicalDeviceDescriptorBufferPropertiesEXT dbp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &dbp;
    vkGetPhysicalDeviceProperties2(g_pd, &p2);
    VkDeviceSize size = 0, off0 = 0, off1 = 0;
    layoutSize(g_dev, setLayout, &size);
    bindingOffset(g_dev, setLayout, 0, &off0), bindingOffset(g_dev, setLayout, 1, &off1);
    descriptors = makeBuffer(size + 256, VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, &addressable);
    VkBufferDeviceAddressInfo ba{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    ba.buffer = descriptors.buffer;
    descriptorsAt = addressOf(g_dev, &ba);
    VkDescriptorAddressInfoEXT a0{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT}, a1{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT};
    ba.buffer = marker.buffer;
    a0.address = addressOf(g_dev, &ba), a0.range = 16;
    ba.buffer = probe.buffer;
    a1.address = addressOf(g_dev, &ba), a1.range = 32;
    VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT};
    gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, gi.data.pUniformBuffer = &a0;
    getDescriptor(g_dev, &gi, dbp.uniformBufferDescriptorSize, (uint8_t *)descriptors.mapped + off0);
    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, gi.data.pStorageBuffer = &a1;
    getDescriptor(g_dev, &gi, dbp.storageBufferDescriptorSize, (uint8_t *)descriptors.mapped + off1);
  }

  Buf outColor = makeBuffer((VkDeviceSize)W * H * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT), outOutput = makeBuffer((VkDeviceSize)OW * OH * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, pci.queueFamilyIndex = family;
  VkCommandPool pool;
  CHECK(vkCreateCommandPool(g_dev, &pci, nullptr, &pool));
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool, cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, cai.commandBufferCount = 1;
  VkCommandBuffer cb;
  CHECK(vkAllocateCommandBuffers(g_dev, &cai, &cb));

  if (network) {
    Buf stage = makeBuffer((VkDeviceSize)W * H * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    std::memcpy(stage.mapped, picture.data(), picture.size() * 2);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(cb, &bi));
    toGeneral(cb, source, VK_IMAGE_ASPECT_COLOR_BIT);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {W, H, 1};
    vkCmdCopyBufferToImage(cb, stage.buffer, source.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1, si.pCommandBuffers = &cb;
    CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(queue));
  }

  /* (0.5.29) the path-traced game in motion (see the top): each frame's colour and the vectors come from here */
  Buf rrColor, rrMotion;
  std::vector<float> rrIn, rrGain, rrGainBefore;   /* the drawn luminance; log2 of the gain left on each pixel, now and the frame before */
  const uint32_t rrHalf = H / 2, rrLeft = W / 2 - 16;        /* the compare line is in the middle: the left half is edited */
  const float rrCx = (float)(W / 4), rrCy = (float)(H / 4), rrRadius = (float)H / 9.0f;
  auto rrInDisc = [&](uint32_t x, uint32_t y) {
    const float dx = (float)x + 0.5f - rrCx, dy = (float)y + 0.5f - rrCy;
    return y < rrHalf && dx * dx + dy * dy < rrRadius * rrRadius;
  };
  if (rr) {
    rrColor = makeBuffer((VkDeviceSize)W * H * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    rrMotion = makeBuffer((VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    rrIn.assign((size_t)W * H, 0.0f), rrGain.assign((size_t)W * H, 0.0f), rrGainBefore.assign((size_t)W * H, 0.0f);
    /* stored times 1/size is the step to where the pixel was: the ground was N pixels to the right, the disc where it is */
    uint16_t *mv = (uint16_t *)rrMotion.mapped;
    for (uint32_t y = 0; y < H; y++)
      for (uint32_t x = 0; x < W; x++) mv[((size_t)y * W + x) * 2] = floatToHalf(rrInDisc(x, y) || rrStillVectors ? 0.0f : (float)rrPan), mv[((size_t)y * W + x) * 2 + 1] = floatToHalf(0.0f);
  }
  auto rrDraw = [&](int frame) {
    uint16_t *px = (uint16_t *)rrColor.mapped;
    for (uint32_t y = 0; y < H; y++) {
      const uint32_t yy = y % rrHalf;
      for (uint32_t x = 0; x < W; x++) {
        const uint32_t sx = (x + (uint32_t)frame * (uint32_t)rrPan) % W;
        const uint16_t *src = &picture[((size_t)std::min(H - 1, yy * 2) * W + sx) * 4];   /* the whole picture, squeezed into each half */
        float c[3] = {halfToFloat(src[0]), halfToFloat(src[1]), halfToFloat(src[2])};
        if (rrInDisc(x, y)) {
          const float dx = ((float)x + 0.5f - rrCx) / rrRadius, dy = ((float)y + 0.5f - rrCy) / rrRadius;
          const float nz = std::sqrt(std::fmax(0.0f, 1.0f - dx * dx - dy * dy)), light = 0.25f + 1.6f * std::fmax(0.0f, 0.6f * nz - 0.5f * dy - 0.4f * dx);
          c[0] = 1.00f * light, c[1] = 0.55f * light, c[2] = 0.15f * light;
        }
        /* the same noise in both halves, new each frame: three hashes summed are near enough to a normal draw */
        uint32_t h = (x * 73856093u) ^ (yy * 19349663u) ^ ((uint32_t)frame * 83492791u);
        float n = 0.0f;
        for (int k = 0; k < 3; k++) {
          h ^= h >> 16, h *= 0x7feb352du, h ^= h >> 15, h *= 0x846ca68bu, h ^= h >> 16;
          n += (float)(h & 0xffffffu) / 16777216.0f - 0.5f;
        }
        const float m = std::exp(rrNoise * n * 2.0f);
        uint16_t *out = &px[((size_t)y * W + x) * 4];
        for (int k = 0; k < 3; k++) c[k] *= m, out[k] = floatToHalf(c[k]);
        out[3] = floatToHalf(1.0f);
        /* as the half keeps it: what the plugin read */
        rrIn[(size_t)y * W + x] = 0.2126f * halfToFloat(out[0]) + 0.7152f * halfToFloat(out[1]) + 0.0722f * halfToFloat(out[2]);
      }
    }
  };
  double rrEdit = 0.0, rrFlicker = 0.0, rrBehind = 0.0, rrAhead = 0.0;
  int rrFrames = 0, rrHeld = 0;

  /* what a launch looks like through DXVK and vkd3d-proton: CUDA's parameter buffer in the «extras» list, extraCount 1 */
  struct KernelParams {
    uint64_t a, b, c, d;
    int32_t width, height;
    uint64_t e, f, g;   /* guide images, when the «game» has them */
  };
  uint64_t hGuide[3] = {0, 0, 0};
  for (int i = 0; i < guides; i++) hGuide[i] = handle(guide[i], VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
  KernelParams k0{hColor, hDepth, hMotion, hHistoryT, (int32_t)W, (int32_t)H, hGuide[0], hGuide[1], hGuide[2]}, k1{hOutput, 0, 0, 0, (int32_t)OW, (int32_t)OH, 0, 0, 0},
      k2{hOutputT, hHistoryS, 0, 0, (int32_t)OW, (int32_t)OH, 0, 0, 0};
  const KernelParams k0Plain{hColor, hDepth, hMotion, hHistoryT, (int32_t)W, (int32_t)H, 0, 0, 0};
  size_t ksize = sizeof(KernelParams);
  const void *extras0[5] = {(void *)1, &k0, (void *)2, &ksize, nullptr}, *extras1[5] = {(void *)1, &k1, (void *)2, &ksize, nullptr},
             *extras2[5] = {(void *)1, &k2, (void *)2, &ksize, nullptr};
  VkCuLaunchInfoNVX li{VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX};
  li.function = function;
  li.gridDimX = li.gridDimY = li.gridDimZ = 1, li.blockDimX = li.blockDimY = li.blockDimZ = 1;
  li.extraCount = 1;

  const float base[3] = {0.50f, 0.25f, 0.75f};
  const float luma = 0.2126f * base[0] + 0.7152f * base[1] + 0.0722f * base[2];
  const float before[3] = {luma * 1.45f, luma * 0.45f, luma * 1.35f};
  auto near = [&](const float *got, const float *want) {
    for (int c = 0; c < 3; c++)
      if (std::fabs(got[c] - want[c]) > 0.02f + 0.03f * std::fabs(want[c])) return false;
    return true;
  };
  auto pixel = [&](const Buf &b, uint32_t w, uint32_t x, uint32_t y, float *out) {
    const uint16_t *h = (const uint16_t *)b.mapped + ((size_t)y * w + x) * 4;
    for (int c = 0; c < 3; c++) out[c] = halfToFloat(h[c]);
  };
  int failures = 0, held = 0;
  for (int frame = 0; frame < frames; frame++) {
    std::memset(probe.mapped, 0, 32);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(cb, &bi));
    toGeneral(cb, color, VK_IMAGE_ASPECT_COLOR_BIT), toGeneral(cb, depth, VK_IMAGE_ASPECT_DEPTH_BIT), toGeneral(cb, motion, VK_IMAGE_ASPECT_COLOR_BIT);
    toGeneral(cb, history, VK_IMAGE_ASPECT_COLOR_BIT), toGeneral(cb, output, VK_IMAGE_ASPECT_COLOR_BIT), toGeneral(cb, readColor, VK_IMAGE_ASPECT_COLOR_BIT);
    const VkImageSubresourceRange whole{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, wholeDepth{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    const VkClearColorValue cc{{base[0], base[1], base[2], 1.0f}}, cm{{0.5f, -0.5f, 0.0f, 0.0f}}, zero{{0, 0, 0, 0}};
    const VkClearDepthStencilValue cd{0.25f, 0};
    if (rr) {
      rrDraw(frame);
      VkBufferImageCopy up{};
      up.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      up.imageExtent = {W, H, 1};
      vkCmdCopyBufferToImage(cb, rrColor.buffer, color.image, VK_IMAGE_LAYOUT_GENERAL, 1, &up);
      vkCmdCopyBufferToImage(cb, rrMotion.buffer, motion.image, VK_IMAGE_LAYOUT_GENERAL, 1, &up);
    } else if (network) {
      VkImageBlit draw{};
      draw.srcSubresource = draw.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      draw.srcOffsets[1] = draw.dstOffsets[1] = {(int32_t)W, (int32_t)H, 1};
      vkCmdBlitImage(cb, source.image, VK_IMAGE_LAYOUT_GENERAL, color.image, VK_IMAGE_LAYOUT_GENERAL, 1, &draw, VK_FILTER_NEAREST);
    } else {
      vkCmdClearColorImage(cb, color.image, VK_IMAGE_LAYOUT_GENERAL, &cc, 1, &whole);
    }
    if (!rr) vkCmdClearColorImage(cb, motion.image, VK_IMAGE_LAYOUT_GENERAL, &cm, 1, &whole);
    vkCmdClearColorImage(cb, history.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &whole);
    vkCmdClearColorImage(cb, output.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &whole);
    vkCmdClearDepthStencilImage(cb, depth.image, VK_IMAGE_LAYOUT_GENERAL, &cd, 1, &wholeDepth);
    wait(cb);
    /* the game's compute state, bound once */
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    if (descriptorBuffer) {
      VkDescriptorBufferBindingInfoEXT dbi{VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT};
      dbi.address = descriptorsAt, dbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
      bindBuffers(cb, 1, &dbi);
      const uint32_t index = 0;
      const VkDeviceSize offset = 0;
      setOffsets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &index, &offset);
    } else {
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    }
    uint32_t index = 0;
    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &index);
    vkCmdDispatch(cb, 1, 1, 1);
    index = 1;
    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &index);
    wait(cb);
    /* the «evaluate» */
    if (frame == guidesUntil) k0 = k0Plain;
    for (int i = 0; i < 3; i++) toGeneral(cb, guide[i], VK_IMAGE_ASPECT_COLOR_BIT);
    li.pExtras = extras0;
    launch(cb, &li);
    wait(cb);
    VkImageBlit up{};
    up.srcSubresource = up.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    up.srcOffsets[1] = {(int32_t)W, (int32_t)H, 1}, up.dstOffsets[1] = {(int32_t)OW, (int32_t)OH, 1};
    vkCmdBlitImage(cb, color.image, VK_IMAGE_LAYOUT_GENERAL, output.image, VK_IMAGE_LAYOUT_GENERAL, 1, &up, VK_FILTER_NEAREST);
    wait(cb);
    li.pExtras = extras1;
    launch(cb, &li);
    wait(cb);
    li.pExtras = extras2;
    launch(cb, &li);
    /* the game goes on: nothing is bound again */
    vkCmdDispatch(cb, 1, 1, 1);
    wait(cb);
    VkImageBlit same{};
    same.srcSubresource = same.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    same.srcOffsets[1] = same.dstOffsets[1] = {(int32_t)W, (int32_t)H, 1};
    vkCmdBlitImage(cb, color.image, VK_IMAGE_LAYOUT_GENERAL, readColor.image, VK_IMAGE_LAYOUT_GENERAL, 1, &same, VK_FILTER_NEAREST);
    wait(cb);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {W, H, 1};
    vkCmdCopyImageToBuffer(cb, readColor.image, VK_IMAGE_LAYOUT_GENERAL, outColor.buffer, 1, &r);
    r.imageExtent = {OW, OH, 1};
    vkCmdCopyImageToBuffer(cb, output.image, VK_IMAGE_LAYOUT_GENERAL, outOutput.buffer, 1, &r);
    wait(cb);
    CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1, si.pCommandBuffers = &cb;
    CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(queue));

    const uint32_t *pr = (const uint32_t *)probe.mapped;
    if (rr) {
      /* the gain the plugin left on each pixel of the edited half */
      const uint16_t *got = (const uint16_t *)outColor.mapped;
      double change = 0.0;
      size_t bad = 0;
      rrGain.swap(rrGainBefore);
      for (uint32_t y = 0; y < H; y++)
        for (uint32_t x = 0; x < rrLeft; x++) {
          const uint16_t *g = &got[((size_t)y * W + x) * 4];
          const float a = 0.2126f * halfToFloat(g[0]) + 0.7152f * halfToFloat(g[1]) + 0.0722f * halfToFloat(g[2]), b = rrIn[(size_t)y * W + x];
          if (!(a == a) || a > 60000.0f) bad++;
          const float lg = a > 1e-6f && b > 1e-6f ? std::log2(a / b) : 0.0f;
          rrGain[(size_t)y * W + x] = lg;
          change += std::fabs(lg);
        }
      const bool edited = change / ((double)H * rrLeft) > 1e-4;
      const bool stateOk = pr[0] == 0xC0DE0000u && pr[1] == 0xC0DE0001u;
      if (edited) held++, rrHeld++;
      else rrHeld = 0;
      if (!stateOk || bad) failures++, std::printf("hold_test: frame %d: values not finite %zu · game's markers %s\n", frame, bad, stateOk ? "ok" : "WRONG");
      if (rrHeld > 90) {
        /* the bottom half: how much, and how much it changes along the motion */
        double edit = 0.0, flicker = 0.0;
        size_t n = 0, nf = 0;
        for (uint32_t y = rrHalf + 8; y + 8 < H; y += 2)
          for (uint32_t x = 8; x + 8 + (uint32_t)rrPan < rrLeft; x += 2) {
            edit += std::fabs(rrGain[(size_t)y * W + x]), n++;
            flicker += std::fabs(rrGain[(size_t)y * W + x] - rrGainBefore[(size_t)y * W + x + (uint32_t)rrPan]), nf++;
          }
        /* around the disc, through its middle rows: the band it has just left (to its left: the ground comes out there) and
           the band of the same width on its other side, each against the same pixels of the half without a disc */
        const uint32_t band = (uint32_t)std::max(16, rrPan * 8), y0 = (uint32_t)(rrCy - rrRadius * 0.6f), y1 = (uint32_t)(rrCy + rrRadius * 0.6f);
        double behind = 0.0, ahead = 0.0;
        size_t nb = 0, na = 0;
        for (uint32_t y = y0; y < y1; y++) {
          const float dy = (float)y + 0.5f - rrCy, reach = std::sqrt(rrRadius * rrRadius - dy * dy);
          const int left = (int)std::floor(rrCx - reach) - 1, right = (int)std::ceil(rrCx + reach) + 1;
          for (uint32_t k = 0; k < band; k++) {
            const int xb = left - (int)k, xa = right + (int)k;
            if (xb >= 8) behind += std::fabs(rrGain[(size_t)y * W + (size_t)xb] - rrGain[(size_t)(y + rrHalf) * W + (size_t)xb]), nb++;
            if (xa < (int)rrLeft) ahead += std::fabs(rrGain[(size_t)y * W + (size_t)xa] - rrGain[(size_t)(y + rrHalf) * W + (size_t)xa]), na++;
          }
        }
        rrEdit += n ? edit / (double)n : 0.0, rrFlicker += nf ? flicker / (double)nf : 0.0;
        rrBehind += nb ? behind / (double)nb : 0.0, rrAhead += na ? ahead / (double)na : 0.0;
        rrFrames++;
      }
      if (frame == frames - 1) {
        if (!rrFrames) failures++, std::printf("hold_test:   the plugin never held Ray Reconstruction's input for 90 frames in a row (%d frames)\n", frames);
        else
          std::printf("hold_test: rr: %d px a frame, noise %.2f, %d frames measured: edit %.4f · flicker %.4f · behind the disc %.4f, ahead of it %.4f (trail %.4f) "
                      "[mean |log2 gain|]\n",
                      rrPan, rrNoise, rrFrames, rrEdit / rrFrames, rrFlicker / rrFrames, rrBehind / rrFrames, rrAhead / rrFrames, (rrBehind - rrAhead) / rrFrames);
        if (rrCheck && rrFrames) {
          const double edit = rrEdit / rrFrames, flicker = rrFlicker / rrFrames, trail = (rrBehind - rrAhead) / rrFrames;
          if (trail > 0.05) failures++, std::printf("hold_test:   what stood still left a trail on what moves behind it: %.4f stops (0.05 at most)\n", trail);
          if (flicker > edit) failures++, std::printf("hold_test:   the gain changes more from frame to frame (%.4f) than it edits (%.4f): it is following the noise\n", flicker, edit);
          if (edit < 0.01) failures++, std::printf("hold_test:   no edit to speak of (%.4f stops): nothing was measured\n", edit);
        }
        if (!rrDump.empty()) {
          std::ofstream out(rrDump, std::ios::binary);
          out << "P5\n" << rrLeft << " " << H << "\n255\n";
          std::vector<uint8_t> row(rrLeft);
          for (uint32_t y = 0; y < H; y++) {
            for (uint32_t x = 0; x < rrLeft; x++) row[x] = (uint8_t)std::fmax(0.0f, std::fmin(255.0f, 128.0f + 64.0f * rrGain[(size_t)y * W + x]));
            out.write((const char *)row.data(), (std::streamsize)row.size());
          }
        }
      }
      if (present) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        present(queue, &pi);
      }
      usleep(6000);
      continue;
    }
    if (network) {
      /* the left half against the picture: changed and finite, or (while the network loads) as it was; the right half as it
         was. In the colour (edited before the «upscaler») and in the output (which carries that edit, or its own) */
      const float tolerance = colorFormat == VK_FORMAT_R16G16B16A16_SFLOAT ? 0.002f : 0.03f;
      struct Half {
        double leftMean = 0.0, rightMax = 0.0, rightMean = 0.0;   /* (0.4.2) rightMean: with --both, another model's edit */
        size_t bad = 0;
      } seen[2];
      for (int which = 0; which < 2; which++) {
        const uint16_t *got = (const uint16_t *)(which ? outOutput.mapped : outColor.mapped);
        double leftSum = 0.0, rightSum = 0.0;
        size_t leftN = 0, rightN = 0;
        for (uint32_t y = 0; y < H; y += 3)
          for (uint32_t x = 0; x < W; x += 3) {
            const bool isLeft = x + 8 < W / 2, isRight = x > W / 2 + 8;
            if (!isLeft && !isRight) continue;
            for (int c = 0; c < 3; c++) {
              const float a = halfToFloat(got[((size_t)y * W + x) * 4 + c]), b = halfToFloat(picture[((size_t)y * W + x) * 4 + c]);
              if (!(a == a) || std::fabs(a) > 60000.0f) seen[which].bad++;
              const double d = std::fabs((double)a - (double)b) / (1.0 + std::fabs((double)b));
              if (isLeft) leftSum += d, leftN++;
              else seen[which].rightMax = std::fmax(seen[which].rightMax, d), rightSum += d, rightN++;
            }
          }
        seen[which].leftMean = leftN ? leftSum / (double)leftN : 0.0;
        seen[which].rightMean = rightN ? rightSum / (double)rightN : 0.0;
      }
      /* a change the format's own rounding cannot make: R11G11B10 keeps six bits of each value, a quarter of this */
      const double changed = colorFormat == VK_FORMAT_R16G16B16A16_SFLOAT ? 0.004 : 0.010;
      const bool edited = seen[0].leftMean > changed, editedOut = seen[1].leftMean > changed;
      const bool stateOk = pr[0] == 0xC0DE0000u && pr[1] == 0xC0DE0001u, rightOk = both ? !(edited || editedOut) || std::fmax(seen[0].rightMean, seen[1].rightMean) > changed * 0.25   /* a faint model (Neural Re-Detailer: 0.0035) is still one */
                                                                              : seen[0].rightMax <= tolerance * 4.0 && seen[1].rightMax <= tolerance * 4.0;
      const size_t bad = seen[0].bad + seen[1].bad;
      static int shown = 0;
      static int was = -1;
      const int now = (edited ? 1 : 0) | (editedOut ? 2 : 0);
      if (now) held++;
      if (frame < 2 || now != was || !stateOk || !rightOk || bad || shown++ % 100 == 0)
        std::printf("hold_test: frame %d: colour's left half %s (mean change %.4f) · output's %s (%.4f) · right halves %s (%s change %.4f) · values not finite "
                    "%zu · game's markers %s\n",
                    frame, edited ? "EDITED before the upscaler" : "untouched", seen[0].leftMean,
                    editedOut ? (edited ? "carries it" : "EDITED after the upscaler") : "untouched", seen[1].leftMean,
                    both ? (rightOk ? "edited by the other model" : "NOT EDITED") : rightOk ? "untouched" : "CHANGED", both ? "mean" : "largest",
                    both ? std::fmax(seen[0].rightMean, seen[1].rightMean) : std::fmax(seen[0].rightMax, seen[1].rightMax), bad, stateOk ? "ok" : "WRONG");
      was = now;
      if (!stateOk || !rightOk || bad) failures++;
      if (frame == 0 && now) failures++, std::printf("hold_test:   the first evaluate must go untouched\n");
      if (frame == frames - 1) {
        if (expect != "none" && !held) failures++, std::printf("hold_test:   the network never ran in %d frames\n", frames);
        if (expect == "before" && !edited) failures++, std::printf("hold_test:   at the end the colour should be edited before the upscaler\n");
        if (expect == "after" && (edited || !editedOut)) failures++, std::printf("hold_test:   at the end the output should be edited after the upscaler, and the colour untouched\n");
      }
      if (present) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        present(queue, &pi);
      }
      usleep(6000);
      continue;
    }
    float left[3], right[3], outLow[3], outTop[3], outRight[3];
    pixel(outColor, W, W / 4, H * 2 / 3, left), pixel(outColor, W, W * 3 / 4, H * 2 / 3, right);
    /* in the output, clear of the before-pass's badge, which the «upscaler» enlarged with the rest */
    pixel(outOutput, OW, OW / 4, OH * 2 / 3, outLow), pixel(outOutput, OW, OW * 2 / 5, OH / 6, outTop), pixel(outOutput, OW, OW * 3 / 4, OH * 2 / 3, outRight);
    const bool edited = near(left, before), untouched = near(left, base);
    /* the after-pass: cyan over the top third of whatever the output held */
    const float *under = edited ? before : base;
    const float lumaOut = 0.2126f * under[0] + 0.7152f * under[1] + 0.0722f * under[2];
    const float after[3] = {lumaOut * 0.40f, lumaOut * 1.30f, lumaOut * 1.45f};
    const bool afterDone = near(outTop, after), afterNot = near(outTop, under);
    const bool stateOk = pr[0] == 0xC0DE0000u && pr[1] == 0xC0DE0001u;
    const bool rightOk = near(right, base) && near(outRight, base);
    const bool upscaledOk = near(outLow, under);   /* the «upscaler» read what was in the colour when it ran */
    if (edited || afterDone) held++;
    std::printf("hold_test: frame %d: colour left (%.3f %.3f %.3f) %s · right %s · output below the third %s, top third %s · game's markers %08x %08x %s\n",
                frame, left[0], left[1], left[2], edited ? "EDITED before the upscaler" : untouched ? "untouched" : "UNEXPECTED",
                rightOk ? "untouched" : "CHANGED", upscaledOk ? "is the enlarged colour" : "DIFFERS from the colour",
                afterDone ? "EDITED after the upscaler" : afterNot ? "untouched" : "UNEXPECTED", pr[0], pr[1], stateOk ? "ok" : "WRONG");
    if (!stateOk || !rightOk || !upscaledOk || !(edited || untouched) || !(afterDone || afterNot)) failures++;
    /* two evaluates to identify, then every frame */
    const bool late = frame >= 3;
    if (late && expectBefore != edited) failures++, std::printf("hold_test:   expected the colour %s\n", expectBefore ? "edited" : "untouched");
    if (late && expectAfter != afterDone) failures++, std::printf("hold_test:   expected the output %s\n", expectAfter ? "edited" : "untouched");
    if (frame == 0 && (edited || afterDone)) failures++, std::printf("hold_test:   the first evaluate must go untouched\n");
    if (present) {
      VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
      present(queue, &pi);
    }
    usleep(6000);
  }
  vkDeviceWaitIdle(g_dev);
  if (destroyFunction) destroyFunction(g_dev, function, nullptr);
  if (destroyModule) destroyModule(g_dev, module, nullptr);
  vkDestroyDevice(g_dev, nullptr);
  vkDestroyInstance(inst, nullptr);
  std::printf("hold_test: %s (%d of %d frames held, %d failures)\n", failures ? "FAILED" : "passed", held, frames, failures);
  return failures ? 1 : 0;
}
