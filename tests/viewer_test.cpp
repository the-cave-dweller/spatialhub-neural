/* viewer_test.cpp — the viewer's module without a viewer: a small Vulkan program that does around a captured frame what
   SpatialHub's viewer does (include/spatialhub/neural_viewer.h), on the card named, with no window and no swapchain.

   It makes its device the way the viewer makes its own: a few features of its own, the module's request merged into
   them (a struct of a type it passes itself is OR'ed in, the others are linked), one queue. Then, frame after frame:
       a command buffer of its own; the module's `record` with the «captured» colour (8 bits, BGRA, as a capture is, or
       RGBA16F with --hdr), a flow image and a depth map; submit; wait; `tick`
   and, once the module has edited some frames (the network loads on a thread of its own first), it reads the output
   back and checks it:
     - right of the compare line the picture changed, and every value is a byte in range;
     - left of the line it is the captured picture, bit for bit;
     - with --aside, with the content switched off, or on a card that cannot, nothing is recorded at all.
   It also times each frame's command buffer on the card, with its own timestamps around the module's commands: that is
   the cost a viewer pays per source frame, the copies in and out included (the module's own figure for the network
   alone is in its status line, printed at the end).

   Usage: viewer_test MODULE.so [--gpu INDEX|NAME] [--size WxH] [--image FILE.ppm] [--frames N] [--content desktop|video|game]
                      [--set "key = value"]... [--split 0..1] [--flow none|zero|shift] [--hdr] [--aside REASON]
                      [--out FILE.ppm] [--expect edit|both|nothing|refusal] [--state DIR] [--quiet] [--then N "key = value"]... [--every]
   --image is a binary PPM (P6, 8 bits); without it a picture is drawn here (blocks, ramps and a grid of fine lines).
   --flow shift moves the picture four pixels a frame and hands over the flow that says so, as Weft's last two channels.
   (0.4.0) --flow object hands over a flow where only a box right of the middle moves (the picture itself stays).
   --set lines are the content's settings, as the viewer would hand them; `enabled = 1` comes first by itself.
   --then N "key = value": after the N-th frame offered the line is added to the settings and they are handed over again, as
   the panel does when the user changes one (a size, off and on). Every frame must come back from the card within 5 s, or
   the run fails as a freeze.
   --every reads back every edited frame (an 8-bit capture) and counts specks, a measure and not a check (the network's own
   sharpening makes a few at full size): a pixel at an edge of the capture that the edit takes more than 16 past
   the darkest or brightest of the capture around it (7x7), as a dark rim outside a bright button or a bright dash on a line.
   (0.4.0) --head none|still|sweep writes a head of its own for the foveation (`foveated = 1`), in a headshare of the test's
   (never the user's): none writes nothing (the centre stays in the middle), still a head looking at the middle, sweep a head
   that turns left, holds, turns right and holds, every 40 frames. --shimmer reads back every edited frame and says how
   much it changed from the one before (mean of 255, over the whole picture and over its middle tenth), a measure of
   flicker on a still picture (use --flow zero). (0.4.7) --shimmer-map FILE also writes each pixel's mean change (raw
   32-bit floats, width x height), to tell the change inside the foveation's area from the change outside it.
   (0.4.1) --faces none|still|move|blink writes faces of its own for «Caras con detalle» (`foveated_faces = 1`), in a
   faceshare of the test's (never the user's): still two faces, one left and high, one right and low, both outside the
   area's full zone; move the left one crossing the picture over 160 frames; blink both there for 30 frames and gone for
   30; file:PATH the boxes in PATH, one a line, «x y w h score» in parts of the picture (as YuNet gives them), still. With
   --shimmer it also says the change frame to frame inside the still right face's box.
   (0.5.6) --expect-model NAME: the status file names that model at the end (with --late). --late N keeps up to N frames on the card as the viewer does (its ring of command buffers), and holds each one back
   until N frames more have been offered: each submit waits on a timeline semaphore that the test signals later, and `tick`
   comes after every submit, not after the frame ran. The module must never count a frame as run, nor free anything a held
   frame names, before the card has run it. A frame counted early is said and the run ends there, with the held frames never
   let go (so nothing freed is ever read). With --late, --then N counts edited frames; with --then N "model = NAME" this is the
   model switch of 7 Dec 2026. */
#include <vulkan/vulkan.h>

#include <dlfcn.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "spatialhub/neural_viewer.h"
#include "../src/fovea.h"

#include <fcntl.h>
#include <sys/mman.h>

#define CHECK(x) \
  do { \
    const VkResult r_ = (x); \
    if (r_ != VK_SUCCESS) { \
      std::fprintf(stderr, "viewer_test: %s failed (%d) at line %d\n", #x, (int)r_, __LINE__); \
      std::exit(2); \
    } \
  } while (0)

static bool g_quiet = false;
static VkInstance g_instance = VK_NULL_HANDLE;
static VkDevice g_device = VK_NULL_HANDLE;
static void hostLog(void *, const char *line) {
  if (!g_quiet) std::printf("[neural-viewer] %s\n", line), std::fflush(stdout);
}
static PFN_vkVoidFunction deviceProc(void *, const char *name) { return g_device ? vkGetDeviceProcAddr(g_device, name) : nullptr; }
static PFN_vkVoidFunction instanceProc(void *, const char *name) { return vkGetInstanceProcAddr(g_instance, name); }
static double now() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static uint16_t floatToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int e = (int)((x >> 23) & 0xff) - 127 + 15;
  const uint32_t m = x & 0x7fffffu;
  if (e <= 0) return (uint16_t)sign;
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);
  return (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
}
static float halfToFloat(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  if (e == 0) return (s ? -1.0f : 1.0f) * std::ldexp((float)m, -24);
  if (e == 31) return m ? NAN : (s ? -INFINITY : INFINITY);
  return (s ? -1.0f : 1.0f) * std::ldexp((float)(m | 1024), (int)e - 25);
}

/* ---- the merge the viewer does with the module's feature chain (neural_viewer.h, ShvDeviceRequest) ---- */
struct AnyFeatures {
  VkStructureType sType;
  void *pNext;
};
/* every VkBool32 the module set, turned on in ours: both structs are an sType, a pNext and then nothing but VkBool32 */
static void orInto(void *ours, const void *theirs, size_t size) {
  const size_t head = offsetof(VkPhysicalDeviceVulkan11Features, storageBuffer16BitAccess);
  VkBool32 *a = (VkBool32 *)((char *)ours + head);
  const VkBool32 *b = (const VkBool32 *)((const char *)theirs + head);
  for (size_t i = 0; i < (size - head) / sizeof(VkBool32); i++) a[i] = a[i] || b[i];
}

struct Target {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{};
};
static VkPhysicalDevice g_physical = VK_NULL_HANDLE;
static uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties mp{};
  vkGetPhysicalDeviceMemoryProperties(g_physical, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  std::fprintf(stderr, "viewer_test: no memory type\n");
  std::exit(2);
}
static Target makeTarget(VkFormat format, uint32_t w, uint32_t h) {
  Target t;
  t.format = format, t.extent = {w, h};
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D, ci.format = format, ci.extent = {w, h, 1}, ci.mipLevels = 1, ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT, ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  CHECK(vkCreateImage(g_device, &ci, nullptr, &t.image));
  VkMemoryRequirements mr{};
  vkGetImageMemoryRequirements(g_device, t.image, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size, ai.memoryTypeIndex = memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  CHECK(vkAllocateMemory(g_device, &ai, nullptr, &t.memory));
  CHECK(vkBindImageMemory(g_device, t.image, t.memory, 0));
  return t;
}
struct Staging {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void *mapped = nullptr;
};
static Staging makeStaging(VkDeviceSize size) {
  Staging s;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.size = size, ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  CHECK(vkCreateBuffer(g_device, &ci, nullptr, &s.buffer));
  VkMemoryRequirements mr{};
  vkGetBufferMemoryRequirements(g_device, s.buffer, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  CHECK(vkAllocateMemory(g_device, &ai, nullptr, &s.memory));
  CHECK(vkBindBufferMemory(g_device, s.buffer, s.memory, 0));
  CHECK(vkMapMemory(g_device, s.memory, 0, VK_WHOLE_SIZE, 0, &s.mapped));
  return s;
}
static void layout(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.oldLayout = from, b.newLayout = to, b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, b.image = image;
  b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}

/* a picture with what a desktop has: flat panels, ramps, edges and fine lines */
static void drawPicture(std::vector<uint8_t> &rgb, uint32_t w, uint32_t h, int shift) {
  rgb.resize((size_t)w * h * 3);
  for (uint32_t y = 0; y < h; y++)
    for (uint32_t x = 0; x < w; x++) {
      const uint32_t sx = (x + (uint32_t)shift) % w;
      const float u = (float)sx / (float)w, v = (float)y / (float)h;
      float r = 0.15f + 0.5f * u, g = 0.2f + 0.4f * v, b = 0.35f;
      if (((sx / 96) + (y / 96)) % 2 == 0) r *= 0.6f, g *= 0.8f, b += 0.25f;
      if (v > 0.7f && (sx % 8) < 1) r = g = b = 0.95f;   /* fine lines, as text has */
      if (v < 0.12f) r = g = b = u;                       /* a grey ramp */
      uint8_t *p = &rgb[((size_t)y * w + x) * 3];
      p[0] = (uint8_t)std::lround(std::min(1.0f, r) * 255.0f), p[1] = (uint8_t)std::lround(std::min(1.0f, g) * 255.0f), p[2] = (uint8_t)std::lround(std::min(1.0f, b) * 255.0f);
    }
}
static bool readPpm(const char *path, std::vector<uint8_t> &rgb, uint32_t *w, uint32_t *h) {
  FILE *f = std::fopen(path, "rb");
  if (!f) return false;
  char magic[3] = {};
  int maxv = 0;
  unsigned ww = 0, hh = 0;
  const bool ok = std::fscanf(f, "%2s %u %u %d", magic, &ww, &hh, &maxv) == 4 && std::string(magic) == "P6" && maxv == 255 && ww > 0 && hh > 0;
  if (ok) {
    std::fgetc(f);
    rgb.resize((size_t)ww * hh * 3);
    if (std::fread(rgb.data(), 1, rgb.size(), f) != rgb.size()) rgb.clear();
  }
  std::fclose(f);
  *w = ww, *h = hh;
  return ok && !rgb.empty();
}
static void writePpm(const std::string &path, const std::vector<uint8_t> &rgb, uint32_t w, uint32_t h) {
  if (FILE *f = std::fopen(path.c_str(), "wb")) {
    std::fprintf(f, "P6\n%u %u\n255\n", w, h);
    std::fwrite(rgb.data(), 1, rgb.size(), f);
    std::fclose(f);
  }
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: viewer_test MODULE.so [options] (see the top of tests/viewer_test.cpp)\n");
    return 2;
  }
  const char *modulePath = argv[1];
  std::string shimmerMapPath;
  std::string gpu, imagePath, outPath, contentName = "desktop", flowMode = "zero", expect = "edit", aside, stateDir = "/tmp", settings = "enabled = 1\n";
  uint32_t width = 1920, height = 1080;
  int frames = 30;
  float split = 0.5f;
  bool hdr = false, every = false, shimmer = false;
  std::string headMode, facesMode;
  int late = 0;   /* (0.5.6) --late */
  std::string expectModel;   /* (0.5.6) --expect-model: the model the status file names at the end */
  std::vector<std::pair<int, std::string>> later;   /* --then */
  for (int i = 2; i < argc; i++) {
    const std::string a = argv[i];
    const auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--gpu") gpu = next();
    else if (a == "--size") std::sscanf(next(), "%ux%u", &width, &height);
    else if (a == "--image") imagePath = next();
    else if (a == "--frames") frames = std::atoi(next());
    else if (a == "--content") contentName = next();
    else if (a == "--set") settings += std::string(next()) + "\n";
    else if (a == "--split") split = (float)std::atof(next());
    else if (a == "--flow") flowMode = next();
    else if (a == "--hdr") hdr = true;
    else if (a == "--aside") aside = next();
    else if (a == "--out") outPath = next();
    else if (a == "--expect") expect = next();
    else if (a == "--state") stateDir = next();
    else if (a == "--quiet") g_quiet = true;
    else if (a == "--every") every = true;
    else if (a == "--shimmer") shimmer = true;
    else if (a == "--shimmer-map") shimmer = true, shimmerMapPath = next();
    else if (a == "--head") headMode = next();
    else if (a == "--faces") facesMode = next();
    else if (a == "--late") late = std::max(1, std::min(8, std::atoi(next())));
    else if (a == "--expect-model") expectModel = next();
    else if (a == "--then") {
      const int at = std::atoi(next());
      later.emplace_back(at, std::string(next()) + "\n");
    }
    else {
      std::fprintf(stderr, "viewer_test: unknown option %s\n", a.c_str());
      return 2;
    }
  }
  /* (0.4.0) the test's own headshare, so that a session's real head never steers this run */
  fovea::share::Shared *head = nullptr;
  static std::string headName;
  {
    const std::string name = headName = "/shn-viewer-test-head-" + std::to_string((int)getpid());
    std::atexit([] { shm_unlink(headName.c_str()); });
    setenv("SPATIALHUB_HEADSHARE", name.c_str(), 1);
    if (headMode == "still" || headMode == "sweep") {
      const int fd = shm_open(name.c_str(), O_RDWR | O_CREAT, 0600);
      if (fd >= 0 && ftruncate(fd, sizeof(fovea::share::Shared)) == 0) {
        void *m = mmap(nullptr, sizeof(fovea::share::Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m != MAP_FAILED) head = (fovea::share::Shared *)m;
      }
      if (fd >= 0) close(fd);
    }
  }
  /* (0.4.1) the test's own faceshare, so that a session's real faces never come into this run */
  fovea::faceshare::Shared *faces = nullptr;
  static std::string facesName;
  {
    const std::string name = facesName = "/shn-viewer-test-faces-" + std::to_string((int)getpid());
    std::atexit([] { shm_unlink(facesName.c_str()); });
    setenv("SPATIALHUB_FACESHARE", name.c_str(), 1);
    if (!facesMode.empty() && facesMode != "none") {
      const int fd = shm_open(name.c_str(), O_RDWR | O_CREAT, 0600);
      if (fd >= 0 && ftruncate(fd, sizeof(fovea::faceshare::Shared)) == 0) {
        void *m = mmap(nullptr, sizeof(fovea::faceshare::Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m != MAP_FAILED) faces = (fovea::faceshare::Shared *)m;
      }
      if (fd >= 0) close(fd);
    }
  }
  /* the still right face's box (top left, size), in parts of the picture */
  const float rightFace[4] = {0.80f, 0.55f, 0.06f, 0.11f};
  std::vector<fovea::faceshare::Face> fromFile;
  if (facesMode.rfind("file:", 0) == 0)
    if (FILE *ff = std::fopen(facesMode.c_str() + 5, "r")) {
      fovea::faceshare::Face f{};
      while (fromFile.size() < (size_t)fovea::faceshare::kMax && std::fscanf(ff, "%f %f %f %f %f", &f.x, &f.y, &f.w, &f.h, &f.score) == 5)
        f.id = (uint32_t)fromFile.size() + 1, fromFile.push_back(f);
      std::fclose(ff);
    }
  const auto writeFaces = [&](int index) {
    if (!faces) return;
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    const uint32_t q = faces->seq;
    __atomic_store_n(&faces->seq, q | 1u, __ATOMIC_RELEASE);
    faces->magic = fovea::faceshare::kMagic, faces->pid = (int32_t)getpid(), faces->at = (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
    faces->content = 0, faces->width = width, faces->height = height, faces->serial = (uint32_t)index + 1, faces->app[0] = 0;
    const bool there = facesMode != "blink" || (index / 30) % 2 == 0;
    faces->count = there ? 2 : 0;
    const float x = facesMode == "move" ? 0.05f + 0.85f * (float)(index % 160) / 160.0f : 0.12f;
    faces->faces[0] = {x, 0.20f, 0.06f, 0.11f, 0.9f, 1};
    faces->faces[1] = {rightFace[0], rightFace[1], rightFace[2], rightFace[3], 0.9f, 2};
    if (!fromFile.empty()) {
      faces->count = (uint32_t)fromFile.size();
      for (size_t i = 0; i < fromFile.size(); i++) faces->faces[i] = fromFile[i];
    }
    __atomic_store_n(&faces->seq, (q | 1u) + 1u, __ATOMIC_RELEASE);
  };
  long shimmerN = 0;
  double shimmerSum = 0.0, shimmerMax = 0.0, shimmerMiddleSum = 0.0, shimmerFaceSum = 0.0;
  std::vector<uint8_t> shimmerLast;
  int shimmerLastOffered = 0;
  std::vector<float> shimmerMap;   /* (0.4.7) each pixel's frame to frame change, summed: --shimmer-map */
  const auto writeHead = [&](int index) {
    if (!head) return;
    double x = 0.0;
    if (headMode == "sweep") {
      const int phase = (index / 40) % 4;   /* middle, left, middle, right: a turn every 40 frames */
      x = phase == 1 ? -22.0 : phase == 3 ? 22.0 : 0.0;
    }
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    const uint32_t q = head->seq;
    __atomic_store_n(&head->seq, q | 1u, __ATOMIC_RELEASE);
    head->magic = fovea::share::kMagic, head->pid = (int32_t)getpid(), head->seen = 1, head->at = (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
    head->cm[0] = x * 0.3, head->cm[1] = 0.0, head->cm[2] = 60.0;
    head->more = fovea::share::kMoreMagic, head->lookKind = 2, head->look[0] = x, head->look[1] = 0.0;
    head->panelCm[0] = 70.8, head->panelCm[1] = 39.8;
    __atomic_store_n(&head->seq, (q | 1u) + 1u, __ATOMIC_RELEASE);
  };
  const uint32_t content = contentName == "video" ? SHV_CONTENT_VIDEO : contentName == "game" ? SHV_CONTENT_GAME : SHV_CONTENT_DESKTOP;
  if (!aside.empty()) settings += "aside = " + aside + "\n";
  std::vector<uint8_t> picture;
  if (!imagePath.empty() && !readPpm(imagePath.c_str(), picture, &width, &height)) {
    std::fprintf(stderr, "viewer_test: %s is not a binary 8-bit PPM\n", imagePath.c_str());
    return 2;
  }

  void *library = dlopen(modulePath, RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    std::fprintf(stderr, "viewer_test: %s\n", dlerror());
    return 2;
  }
  const ShvEntry entry = (ShvEntry)dlsym(library, SHV_ENTRY_SYMBOL);
  const ShvPlugin *plugin = entry ? entry(SHV_ABI_VERSION) : nullptr;
  if (!plugin || plugin->abi_version != SHV_ABI_VERSION) {
    std::fprintf(stderr, "viewer_test: the module does not speak interface version %u\n", SHV_ABI_VERSION);
    return 2;
  }
  if (entry(SHV_ABI_VERSION + 1) != nullptr) {
    std::fprintf(stderr, "viewer_test: FAILED: the module answered another interface version\n");
    return 1;
  }

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  CHECK(vkCreateInstance(&ici, nullptr, &g_instance));
  uint32_t count = 0;
  vkEnumeratePhysicalDevices(g_instance, &count, nullptr);
  std::vector<VkPhysicalDevice> cards(count);
  vkEnumeratePhysicalDevices(g_instance, &count, cards.data());
  VkPhysicalDeviceProperties pp{};
  for (uint32_t i = 0; i < count && !g_physical; i++) {
    vkGetPhysicalDeviceProperties(cards[i], &pp);
    /* (0.5.6) a number below the count is an index; «4090» or «5080» is a part of the name */
    const bool byIndex = !gpu.empty() && gpu.size() < 3 && gpu.find_first_not_of("0123456789") == std::string::npos;
    if (gpu.empty() ? pp.vendorID == 0x10DE : byIndex ? (uint32_t)std::atoi(gpu.c_str()) == i : std::strstr(pp.deviceName, gpu.c_str()) != nullptr) g_physical = cards[i];
  }
  if (!g_physical) {
    std::fprintf(stderr, "viewer_test: no card matches «%s»\n", gpu.c_str());
    return 2;
  }
  vkGetPhysicalDeviceProperties(g_physical, &pp);

  ShvHost host{sizeof(ShvHost), SHV_ABI_VERSION, nullptr, hostLog, deviceProc, instanceProc};
  ShvDeviceRequest request{};
  request.struct_size = sizeof request;
  plugin->query_device(&host, g_physical, &request);
  const bool granted = request.refusal == nullptr && request.extension_count > 0;
  std::printf("viewer_test: %s · %s\n", pp.deviceName, granted ? "the module's request goes into the device" : request.refusal ? request.refusal : "the module asked for nothing");

  /* the device, as the viewer makes its own: its features, with the module's merged in */
  uint32_t families = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(g_physical, &families, nullptr);
  std::vector<VkQueueFamilyProperties> family(families);
  vkGetPhysicalDeviceQueueFamilyProperties(g_physical, &families, family.data());
  uint32_t queueFamily = 0;
  for (uint32_t i = 0; i < families; i++)
    if ((family[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (family[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
      queueFamily = i;
      break;
    }
  VkPhysicalDeviceFeatures2 core{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  core.features.shaderStorageImageExtendedFormats = VK_TRUE;
  f12.timelineSemaphore = VK_TRUE;
  f13.dynamicRendering = f13.synchronization2 = VK_TRUE;
  core.pNext = &f11, f11.pNext = &f12, f12.pNext = &f13;
  std::vector<const char *> extensions;
  if (granted) {
    /* first the structs of the types this device passes itself, merged; then the module's own, linked as they are */
    const AnyFeatures *s = (const AnyFeatures *)request.features;
    for (; s; s = (const AnyFeatures *)s->pNext) {
      if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
        const VkBool32 *theirs = (const VkBool32 *)&((const VkPhysicalDeviceFeatures2 *)s)->features;
        VkBool32 *ours = (VkBool32 *)&core.features;
        for (size_t i = 0; i < sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32); i++) ours[i] = ours[i] || theirs[i];
      } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) orInto(&f11, s, sizeof f11);
      else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) orInto(&f12, s, sizeof f12);
      else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) orInto(&f13, s, sizeof f13);
      else break;
    }
    f13.pNext = (void *)s;
    for (uint32_t i = 0; i < request.extension_count; i++) extensions.push_back(request.extensions[i]);
  }
  const float priority = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = queueFamily, qci.queueCount = 1, qci.pQueuePriorities = &priority;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &core, dci.queueCreateInfoCount = 1, dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = (uint32_t)extensions.size(), dci.ppEnabledExtensionNames = extensions.data();
  CHECK(vkCreateDevice(g_physical, &dci, nullptr, &g_device));
  VkQueue queue = VK_NULL_HANDLE;
  vkGetDeviceQueue(g_device, queueFamily, 0, &queue);

  ShvDeviceInfo info{};
  info.struct_size = sizeof info, info.instance = g_instance, info.physical_device = g_physical, info.device = g_device, info.queue_family = queueFamily;
  info.vendor_id = pp.vendorID, info.device_id = pp.deviceID, info.device_name = pp.deviceName;
  info.extension_count = (uint32_t)extensions.size(), info.extensions = extensions.data(), info.request_granted = granted ? 1 : 0;
  info.config_path = "", info.state_dir = stateDir.c_str();
  void *self = plugin->create(&host, &info);
  if (!self) {
    std::fprintf(stderr, "viewer_test: FAILED: the module stayed out of the device\n");
    return 1;
  }
  plugin->configure(self, content, settings.c_str());

  /* the frame's images. The capture is 8 bits, B first; with --hdr, halves holding scene values (display white at 1) */
  const VkFormat colourFormat = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_B8G8R8A8_UNORM;
  const uint32_t texel = hdr ? 8 : 4;
  Target colour = makeTarget(colourFormat, width, height), out = makeTarget(colourFormat, width, height);
  const uint32_t flowW = std::max(64u, width * 540 / std::max(540u, height)), flowH = std::min(height, 540u);
  Target flow = makeTarget(VK_FORMAT_R16G16B16A16_SFLOAT, flowW, flowH), depth = makeTarget(VK_FORMAT_R8G8_UNORM, 512, 288);
  const VkDeviceSize pixels = (VkDeviceSize)width * height;
  Staging up = makeStaging(pixels * texel), down = makeStaging(pixels * texel), flowUp = makeStaging((VkDeviceSize)flowW * flowH * 8),
          depthUp = makeStaging(512 * 288 * 2);
  {
    uint16_t *fp = (uint16_t *)flowUp.mapped;
    /* Weft's flow: xy where a texel of the previous frame went, zw where a texel of this one came from, in flow texels */
    const float cameFrom = flowMode == "shift" ? 4.0f * (float)flowW / (float)width : 0.0f;
    for (size_t i = 0; i < (size_t)flowW * flowH; i++) {
      /* (0.4.0) --flow object: only a box at (0.8, 0.35) moves, ten flow texels a frame, for the foveation's motion steering */
      const float fx = (float)(i % flowW) / (float)flowW, fy = (float)(i / flowW) / (float)flowH;
      const float here = flowMode == "object" && std::fabs(fx - 0.8f) < 0.08f && std::fabs(fy - 0.35f) < 0.1f ? 10.0f : cameFrom;
      fp[i * 4 + 0] = floatToHalf(-here), fp[i * 4 + 1] = 0, fp[i * 4 + 2] = floatToHalf(here), fp[i * 4 + 3] = 0;
    }
    uint8_t *dp = (uint8_t *)depthUp.mapped;
    for (uint32_t y = 0; y < 288; y++)
      for (uint32_t x = 0; x < 512; x++) dp[(y * 512 + x) * 2] = (uint8_t)(x / 2), dp[(y * 512 + x) * 2 + 1] = 0;   /* far on the left, near on the right */
  }
  const auto fillColour = [&](int shift) {
    std::vector<uint8_t> rgb = picture;
    if (rgb.empty()) drawPicture(rgb, width, height, shift);
    else if (shift)
      for (uint32_t y = 0; y < height; y++) std::rotate(rgb.begin() + (size_t)y * width * 3, rgb.begin() + ((size_t)y * width + (size_t)shift % width) * 3, rgb.begin() + (size_t)(y + 1) * width * 3);
    for (size_t i = 0; i < (size_t)pixels; i++) {
      if (hdr) {
        uint16_t *p = (uint16_t *)up.mapped + i * 4;
        for (int c = 0; c < 3; c++) {
          const float code = (float)rgb[i * 3 + (size_t)c] / 255.0f;
          p[c] = floatToHalf(code <= 0.04045f ? code / 12.92f : std::pow((code + 0.055f) / 1.055f, 2.4f));   /* linear, display white at 1 */
        }
        p[3] = floatToHalf(1.0f);
      } else {
        uint8_t *p = (uint8_t *)up.mapped + i * 4;
        p[0] = rgb[i * 3 + 2], p[1] = rgb[i * 3 + 1], p[2] = rgb[i * 3], p[3] = 255;
      }
    }
  };

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.queueFamilyIndex = queueFamily, cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool pool = VK_NULL_HANDLE;
  CHECK(vkCreateCommandPool(g_device, &cpi, nullptr, &pool));
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool, cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, cai.commandBufferCount = 1;
  VkCommandBuffer cb = VK_NULL_HANDLE;
  CHECK(vkAllocateCommandBuffers(g_device, &cai, &cb));
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence = VK_NULL_HANDLE;
  CHECK(vkCreateFence(g_device, &fci, nullptr, &fence));
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP, qpi.queryCount = 2;
  VkQueryPool stamps = VK_NULL_HANDLE;
  CHECK(vkCreateQueryPool(g_device, &qpi, nullptr, &stamps));
  const auto submit = [&] {
    CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1, si.pCommandBuffers = &cb;
    CHECK(vkQueueSubmit(queue, 1, &si, fence));
    /* a frame that does not come back is the video freezing in the viewer: said, and the run ends there */
    if (vkWaitForFences(g_device, 1, &fence, VK_TRUE, 5000000000ull) != VK_SUCCESS) {
      std::printf("viewer_test: FAILED: a frame did not come back from the card in 5 s: the video would freeze\n");
      std::fflush(stdout);
      _exit(1);
    }
    CHECK(vkResetFences(g_device, 1, &fence));
  };
  const auto begin = [&] {
    CHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CHECK(vkBeginCommandBuffer(cb, &bi));
  };
  const auto upload = [&](const Staging &from, const Target &to, bool first) {
    layout(cb, to.image, first ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, r.imageExtent = {to.extent.width, to.extent.height, 1};
    vkCmdCopyBufferToImage(cb, from.buffer, to.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    layout(cb, to.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
  };
  fillColour(0);
  begin();
  upload(up, colour, true), upload(flowUp, flow, true), upload(depthUp, depth, true);
  layout(cb, out.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  submit();

  const auto image = [](const Target &t) {
    ShvImage im{};
    im.image = t.image, im.format = t.format, im.extent = t.extent, im.layout = VK_IMAGE_LAYOUT_GENERAL;
    im.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return im;
  };
  /* (0.5.6) --late: frames held on the card, `tick` after each submit (see the head of this file) */
  if (late > 0) {
    VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, sti.initialValue = 0;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &sti;
    VkSemaphore gate = VK_NULL_HANDLE;
    CHECK(vkCreateSemaphore(g_device, &sci, nullptr, &gate));
    const int ring = late + 1;
    std::vector<VkCommandBuffer> cbs((size_t)ring);
    cai.commandBufferCount = (uint32_t)ring;
    CHECK(vkAllocateCommandBuffers(g_device, &cai, cbs.data()));
    std::vector<VkFence> fences((size_t)ring);
    std::vector<int> edits((size_t)ring, 0);   /* 1: that ring slot's frame was edited by the module */
    for (VkFence &f : fences) CHECK(vkCreateFence(g_device, &fci, nullptr, &f));
    std::vector<bool> used((size_t)ring, false);
    long ranDone = 0;   /* edited frames the card has run (waited for) */
    std::vector<char> editedAt(1, 0);   /* per frame offered (from 1): the module edited it */
    uint64_t released = 0;
    int lateEdited = 0, lateOffered = 0, worstSkipRun = 0, skipRun = 0;
    int failed = 0;
    const auto ranSaid = [&]() -> long {
      char said[1800] = "";
      if (plugin->status) plugin->status(self, said, sizeof said);
      const char *at = std::strstr(said, " · ");
      return at ? std::atol(at + std::strlen(" · ")) : -1;
    };
    const auto release = [&](uint64_t upTo) {
      if (upTo <= released) return;
      VkSemaphoreSignalInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
      si.semaphore = gate, si.value = upTo;
      CHECK(vkSignalSemaphore(g_device, &si));
      released = upTo;
    };
    const auto settle = [&](int i) {
      if (!used[(size_t)i]) return;
      if (vkWaitForFences(g_device, 1, &fences[(size_t)i], VK_TRUE, 5000000000ull) != VK_SUCCESS) {
        std::printf("viewer_test: FAILED: a frame did not come back from the card in 5 s: the video would freeze\n");
        std::fflush(stdout);
        _exit(1);
      }
      CHECK(vkResetFences(g_device, 1, &fences[(size_t)i]));
      ranDone += edits[(size_t)i];
      used[(size_t)i] = false;
    };
    const double lateStarted = now();
    std::string modelNow;   /* as the status file says it */
    const auto readModel = [&] {
      const std::string path = stateDir + "/neural-viewer-status-" + std::to_string((int)getpid());
      if (FILE *sf = std::fopen(path.c_str(), "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, sf))
          if (std::strncmp(line, "model = ", 8) == 0) modelNow = std::string(line + 8, std::strcspn(line + 8, "\n"));
        std::fclose(sf);
      }
    };
    /* with --expect-model, on until the frames run with it (the switch waits for the new model to be on the card) */
    while ((lateEdited < frames || (!expectModel.empty() && modelNow != expectModel)) && now() - lateStarted < 180.0) {
      const int i = lateOffered % ring;
      /* the ring slot comes round again: its frame is let go and waited for, as the viewer waits for its fence */
      release((uint64_t)lateOffered + 1 > (uint64_t)late ? (uint64_t)(lateOffered + 1 - late) : 0);
      settle(i);
      const VkCommandBuffer c = cbs[(size_t)i];
      CHECK(vkResetCommandBuffer(c, 0));
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      CHECK(vkBeginCommandBuffer(c, &bi));
      ShvFrame frame{};
      frame.struct_size = sizeof frame, frame.content = content, frame.frame = (uint64_t)++lateOffered, frame.command_buffer = c;
      frame.color = image(colour), frame.out = image(out);
      if (flowMode != "none") {
        frame.flow = image(flow), frame.flow_scale[0] = 1.0f / (float)flowW, frame.flow_scale[1] = 1.0f / (float)flowH, frame.flow_lanes = 1;
        if (lateOffered > 1) frame.flags |= SHV_FRAME_FLOW;
      }
      frame.depth = image(depth);
      if (hdr) frame.flags |= SHV_FRAME_HDR, frame.paper_white = 1.0f;
      frame.compare_split = split;
      const uint32_t did = plugin->record(self, &frame);
      CHECK(vkEndCommandBuffer(c));
      edits[(size_t)i] = did == SHV_RECORD_DONE ? 1 : 0;
      editedAt.push_back(did == SHV_RECORD_DONE ? 1 : 0);
      if (did == SHV_RECORD_DONE) lateEdited++, skipRun = 0;
      else if (lateEdited > 0) worstSkipRun = std::max(worstSkipRun, ++skipRun);
      /* held until the frame N later is offered */
      const uint64_t waitValue = (uint64_t)lateOffered;
      const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
      ti.waitSemaphoreValueCount = 1, ti.pWaitSemaphoreValues = &waitValue;
      VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      si.pNext = &ti, si.waitSemaphoreCount = 1, si.pWaitSemaphores = &gate, si.pWaitDstStageMask = &waitStage;
      si.commandBufferCount = 1, si.pCommandBuffers = &c;
      CHECK(vkQueueSubmit(queue, 1, &si, fences[(size_t)i]));
      used[(size_t)i] = true;
      plugin->tick(self, (uint64_t)lateOffered);
      /* with --late, --then counts edited frames: the change comes while the network runs, not while it loads */
      for (auto &[at, line] : later)
        if (at > 0 && lateEdited >= at) {
          settings += line;
          plugin->configure(self, content, settings.c_str());
          at = -at;
        }
      readModel();
      /* the check: frames counted as run never more than the card may have run, the frames let go (a held frame cannot have) */
      long mayHaveRun = 0;
      for (uint64_t k = 1; k <= released && k < editedAt.size(); k++) mayHaveRun += editedAt[k];
      const long ran = ranSaid();
      if (ran > mayHaveRun) {
        std::printf("viewer_test: FAILED: the module counts %ld frames as run and the card may have run %ld (frame %d offered, %d held): it would free what "
                    "the held frames still use\n", ran, mayHaveRun, lateOffered, late);
        std::fflush(stdout);
        failed = 1;
        break;
      }
    }
    if (failed) _exit(1);   /* the held frames are never let go: nothing freed is read */
    release((uint64_t)lateOffered);
    for (int i = 0; i < ring; i++) settle(i);
    char said[1800] = "";
    if (plugin->status) plugin->status(self, said, sizeof said);
    std::printf("viewer_test: %s\n", said);
    int status = 0;
    plugin->tick(self, (uint64_t)lateOffered + 1);
    readModel();
    if (lateEdited < frames) std::printf("viewer_test: FAILED: %d of %d frames edited with %d held (%d offered)\n", lateEdited, frames, late, lateOffered), status = 1;
    else if (!expectModel.empty() && modelNow != expectModel)
      std::printf("viewer_test: FAILED: the frames ended with the model «%s», not «%s»\n", modelNow.c_str(), expectModel.c_str()), status = 1;
    else
      std::printf("viewer_test: OK: %d frames edited (%d offered, up to %d held on the card, at most %d in a row shown as they came once it ran, model «%s» at the end)\n",
                  lateEdited, lateOffered, late, worstSkipRun, modelNow.c_str());
    vkDeviceWaitIdle(g_device);
    plugin->destroy(self);
    for (VkFence f : fences) vkDestroyFence(g_device, f, nullptr);
    vkDestroySemaphore(g_device, gate, nullptr);
    return status;
  }
  int edited = 0, offered = 0;
  double sum = 0.0, lowest = 1e9, highest = 0.0;
  std::vector<double> times;
  long holesWorst = 0, holesFrames = 0;   /* --every */
  int holesAt = 0;
  const double started = now();
  const double patience = expect == "edit" ? 180.0 : 6.0;
  while (edited < frames && now() - started < patience) {
    writeHead(offered);
    writeFaces(offered);
    const int shift = flowMode == "shift" ? 4 * offered : 0;
    if (shift) fillColour(shift);
    begin();
    if (shift) upload(up, colour, false);
    vkCmdResetQueryPool(cb, stamps, 0, 2);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps, 0);
    ShvFrame frame{};
    frame.struct_size = sizeof frame, frame.content = content, frame.frame = (uint64_t)++offered, frame.command_buffer = cb;
    frame.color = image(colour), frame.out = image(out);
    if (flowMode != "none") {
      frame.flow = image(flow), frame.flow_scale[0] = 1.0f / (float)flowW, frame.flow_scale[1] = 1.0f / (float)flowH, frame.flow_lanes = 1;
      if (offered > 1) frame.flags |= SHV_FRAME_FLOW;
    }
    frame.depth = image(depth);
    if (hdr) frame.flags |= SHV_FRAME_HDR, frame.paper_white = 1.0f;
    frame.compare_split = split;
    const uint32_t did = plugin->record(self, &frame);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps, 1);
    submit();
    plugin->tick(self, (uint64_t)offered);
    for (const auto &[at, line] : later)
      if (at == offered) {
        settings += line;
        plugin->configure(self, content, settings.c_str());
      }
    if (did == SHV_RECORD_DONE) {
      uint64_t v[2] = {};
      CHECK(vkGetQueryPoolResults(g_device, stamps, 0, 2, sizeof v, v, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      const double ms = (double)(v[1] - v[0]) * pp.limits.timestampPeriod * 1e-6;
      /* the first one carries the weights' upload: not a frame's cost */
      if (++edited > 1) sum += ms, lowest = std::min(lowest, ms), highest = std::max(highest, ms), times.push_back(ms);
      if (shimmer && !hdr) {
        /* how much this frame differs from the last edited one */
        begin();
        layout(cb, out.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, r.imageExtent = {width, height, 1};
        vkCmdCopyImageToBuffer(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, down.buffer, 1, &r);
        layout(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        submit();
        std::vector<uint8_t> got((size_t)width * height * 4);
        std::memcpy(got.data(), down.mapped, got.size());
        if (shimmerLast.size() == got.size() && edited > 2) {
          if (!shimmerMapPath.empty() && shimmerMap.empty()) shimmerMap.assign((size_t)width * height, 0.0f);
          double all = 0.0, middle = 0.0, face = 0.0;
          long middleN = 0, faceN = 0;
          /* (0.4.7) with --flow shift the picture moved left by 4 pixels a frame: the change is read against where each pixel
             was (the motion taken out), so what is left is what the network invents differently frame to frame */
          const uint32_t moved = flowMode == "shift" ? (uint32_t)(4 * (offered - shimmerLastOffered)) : 0u;
          long counted = 0;
          for (uint32_t y = 0; y < height; y++)
            for (uint32_t x = 0; x + moved < width; x++) {
              const size_t i = ((size_t)y * width + x) * 4, j = ((size_t)y * width + x + moved) * 4;
              const double d = (std::abs((int)got[i] - (int)shimmerLast[j]) + std::abs((int)got[i + 1] - (int)shimmerLast[j + 1]) +
                                std::abs((int)got[i + 2] - (int)shimmerLast[j + 2])) / 3.0;
              counted++;
              all += d;
              if (!shimmerMapPath.empty()) shimmerMap[(size_t)y * width + x] += (float)d;
              if (std::abs((int)x - (int)width / 2) < (int)width / 20 && std::abs((int)y - (int)height / 2) < (int)height / 20) middle += d, middleN++;
              const float fx = ((float)x + 0.5f) / (float)width, fy = ((float)y + 0.5f) / (float)height;
              if (fx >= rightFace[0] && fx < rightFace[0] + rightFace[2] && fy >= rightFace[1] && fy < rightFace[1] + rightFace[3]) face += d, faceN++;
            }
          all /= (double)std::max(1L, counted);
          shimmerSum += all, shimmerMax = std::max(shimmerMax, all), shimmerMiddleSum += middleN ? middle / (double)middleN : 0.0, shimmerN++;
          shimmerFaceSum += faceN ? face / (double)faceN : 0.0;
        }
        shimmerLast.swap(got);
        shimmerLastOffered = offered;
      }
      if (every && !hdr) {
        /* every edited frame read back, its specks counted */
        begin();
        layout(cb, out.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, r.imageExtent = {width, height, 1};
        vkCmdCopyImageToBuffer(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, down.buffer, 1, &r);
        layout(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        submit();
        long holes = 0;
        uint32_t x0 = width, y0 = height, x1 = 0, y1 = 0;
        /* the mapped memory is read once, in order: it may be uncached */
        static std::vector<uint8_t> gotAll, wasAll;
        gotAll.resize((size_t)width * height * 4), wasAll.resize((size_t)width * height * 4);
        std::memcpy(gotAll.data(), down.mapped, gotAll.size()), std::memcpy(wasAll.data(), up.mapped, wasAll.size());
        /* the capture's range around each pixel (7x7, per channel; min and max separably): a speck is an edit that
           overshoots that range by more than 16 where the capture has an edge (a range of 64 or more). A flat area the
           look darkens or brightens as a whole is not one; a dark rim outside a bright button, or a bright dash on a
           thin line, is */
        const int reach = 3;
        static std::vector<uint8_t> lowRow, highRow;
        lowRow.resize(wasAll.size()), highRow.resize(wasAll.size());
        for (uint32_t y = 0; y < height; y++)
          for (uint32_t x = 0; x < width; x++)
            for (int c = 0; c < 3; c++) {
              uint8_t lo = 255, hi = 0;
              for (int dx = -reach; dx <= reach; dx++) {
                const int xx = std::min((int)width - 1, std::max(0, (int)x + dx));
                const uint8_t v = wasAll[((size_t)y * width + (size_t)xx) * 4 + (size_t)c];
                lo = std::min(lo, v), hi = std::max(hi, v);
              }
              lowRow[((size_t)y * width + x) * 4 + (size_t)c] = lo, highRow[((size_t)y * width + x) * 4 + (size_t)c] = hi;
            }
        for (uint32_t y = 0; y < height; y++)
          for (uint32_t x = 0; x < width; x++) {
            const size_t i = ((size_t)y * width + x) * 4;
            bool speck = false;
            for (int c = 0; c < 3 && !speck; c++) {
              int lo = 255, hi = 0;
              for (int dy = -reach; dy <= reach; dy++) {
                const int yy = std::min((int)height - 1, std::max(0, (int)y + dy));
                const size_t j = ((size_t)yy * width + x) * 4 + (size_t)c;
                lo = std::min(lo, (int)lowRow[j]), hi = std::max(hi, (int)highRow[j]);
              }
              const int v = gotAll[i + (size_t)c];
              speck = hi - lo >= 64 && (v < lo - 16 || v > hi + 16);
            }
            if (speck) holes++, x0 = std::min(x0, x), y0 = std::min(y0, y), x1 = std::max(x1, x), y1 = std::max(y1, y);
          }
        if (holes) {
          holesFrames++;
          std::printf("viewer_test: frame %d: %ld specks (the edit past the capture's own range at an edge), in (%u,%u)-(%u,%u)\n", offered, holes, x0, y0, x1, y1);
          if (holes > holesWorst && !outPath.empty()) {
            std::vector<uint8_t> rgb((size_t)width * height * 3);
            for (size_t k = 0; k < (size_t)width * height; k++)
              for (int c = 0; c < 3; c++) rgb[k * 3 + (size_t)c] = ((const uint8_t *)down.mapped)[k * 4 + (size_t)(2 - c)];
            writePpm(outPath + ".worst.ppm", rgb, width, height);
          }
          if (holes > holesWorst) holesWorst = holes, holesAt = offered;
        }
      }
    } else {
      usleep(20000);
    }
  }
  plugin->tick(self, (uint64_t)offered + 1);
  char said[1600] = "";
  if (plugin->status) plugin->status(self, said, sizeof said);
  std::printf("viewer_test: %s\n", said);
  if (shimmerN)
    std::printf("viewer_test: shimmer, frame to frame: mean %.3f of 255 over the picture (worst frame %.3f), %.3f in its middle, over %ld frames\n",
                shimmerSum / (double)shimmerN, shimmerMax, shimmerMiddleSum / (double)shimmerN, shimmerN);
  if (shimmerN && !shimmerMapPath.empty()) {
    /* raw floats, width x height, each pixel's mean change of 255 frame to frame */
    for (float &v : shimmerMap) v /= (float)shimmerN;
    if (FILE *o = std::fopen(shimmerMapPath.c_str(), "wb")) std::fwrite(shimmerMap.data(), sizeof(float), shimmerMap.size(), o), std::fclose(o);
  }
  if (shimmerN)
    std::printf("viewer_test: shimmer inside the right face's box: mean %.3f of 255\n", shimmerFaceSum / (double)shimmerN);

  int status = 0;
  if (expect == "nothing" || expect == "refusal") {
    if (edited) std::printf("viewer_test: FAILED: %d frames were edited and none was expected\n", edited), status = 1;
    else if (expect == "refusal" && granted) std::printf("viewer_test: FAILED: a refusal was expected and the module asked for its device\n"), status = 1;
    else std::printf("viewer_test: OK: nothing was recorded in %d frames offered (%s)\n", offered, expect.c_str());
  } else if (edited < frames) {
    std::printf("viewer_test: FAILED: %d of %d frames edited in %.0f s (%d offered)\n", edited, frames, now() - started, offered), status = 1;
  } else {
    /* the last output, read back */
    begin();
    layout(cb, out.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, r.imageExtent = {width, height, 1};
    vkCmdCopyImageToBuffer(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, down.buffer, 1, &r);
    layout(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    submit();
    std::vector<uint8_t> rgb((size_t)pixels * 3);
    double changed[2] = {0, 0};
    long n[2] = {0, 0}, untouched = 0, bad = 0;
    const uint32_t line = split < 0.0f ? 0 : (uint32_t)std::lround(split * (float)width);
    for (uint32_t y = 0; y < height; y++)
      for (uint32_t x = 0; x < width; x++) {
        const size_t i = (size_t)y * width + x;
        float got[3], was[3];
        if (hdr) {
          const uint16_t *a = (const uint16_t *)down.mapped + i * 4, *b = (const uint16_t *)up.mapped + i * 4;
          for (int c = 0; c < 3; c++) {
            got[c] = halfToFloat(a[c]), was[c] = halfToFloat(b[c]);
            if (!(got[c] >= 0.0f && got[c] < 64.0f)) bad++;
            const float lin = std::min(1.0f, std::max(0.0f, got[c]));
            rgb[i * 3 + (size_t)c] = (uint8_t)std::lround((lin <= 0.0031308f ? 12.92f * lin : 1.055f * std::pow(lin, 1.0f / 2.4f) - 0.055f) * 255.0f);
          }
        } else {
          const uint8_t *a = (const uint8_t *)down.mapped + i * 4, *b = (const uint8_t *)up.mapped + i * 4;
          for (int c = 0; c < 3; c++) got[c] = (float)a[2 - c], was[c] = (float)b[2 - c], rgb[i * 3 + (size_t)c] = a[2 - c];
        }
        const int side = x >= line ? 1 : 0;
        const double d = (std::fabs(got[0] - was[0]) + std::fabs(got[1] - was[1]) + std::fabs(got[2] - was[2])) / 3.0;
        changed[side] += d, n[side]++;
        if (side == 0 && d == 0.0) untouched++;
      }
    if (!outPath.empty()) writePpm(outPath, rgb, width, height);
    const double left = n[0] ? changed[0] / (double)n[0] : 0.0, right = n[1] ? changed[1] / (double)n[1] : 0.0;
    std::sort(times.begin(), times.end());
    const double median = times.empty() ? 0.0 : times[times.size() / 2];
    std::printf("viewer_test: %ux%u %s on %s · %d frames edited (%d offered, ready after %.1f s) · each frame's commands on the card: median %.2f ms, mean %.2f, min %.2f, max %.2f\n",
                width, height, hdr ? "HDR halves" : "8-bit capture", pp.deviceName, edited, offered, now() - started, median, times.empty() ? 0.0 : sum / (double)times.size(),
                times.empty() ? 0.0 : lowest, highest);
    std::printf("viewer_test: mean change %s: left of the line %.4f (%ld of %ld pixels untouched), right of it %.4f%s\n", hdr ? "(scene values)" : "(of 255)", left, untouched,
                n[0], right, flowMode == "shift" ? " · the picture moved 4 pixels a frame" : "");
    if (bad) std::printf("viewer_test: FAILED: %ld values out of range\n", bad), status = 1;
    if (every) std::printf("viewer_test: specks (the edit past the capture's own range at an edge): on %ld frames, the most %ld on frame %d\n", holesFrames, holesWorst, holesAt);
    /* (0.4.2) --expect both: another model on the line's left (compare_model), so both sides are edited */
    if (expect == "both" && n[0] && left <= 0.0) std::printf("viewer_test: FAILED: left of the compare line the other model changed nothing\n"), status = 1;
    if (expect != "both" && n[0] && untouched != n[0] && flowMode != "shift") std::printf("viewer_test: FAILED: left of the compare line the picture is not as it came\n"), status = 1;
    if (n[1] && right <= 0.0) std::printf("viewer_test: FAILED: right of the compare line nothing changed\n"), status = 1;
    if (!status) std::printf("viewer_test: OK\n");
  }

  vkDeviceWaitIdle(g_device);
  plugin->destroy(self);
  vkDestroyQueryPool(g_device, stamps, nullptr);
  vkDestroyFence(g_device, fence, nullptr);
  vkDestroyCommandPool(g_device, pool, nullptr);
  for (Staging *s : {&up, &down, &flowUp, &depthUp}) vkDestroyBuffer(g_device, s->buffer, nullptr), vkFreeMemory(g_device, s->memory, nullptr);
  for (Target *t : {&colour, &out, &flow, &depth}) vkDestroyImage(g_device, t->image, nullptr), vkFreeMemory(g_device, t->memory, nullptr);
  vkDestroyDevice(g_device, nullptr);
  vkDestroyInstance(g_instance, nullptr);
  return status;
}
