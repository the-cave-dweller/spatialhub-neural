/* offload_bench.cpp — what the link of each card really carries, for the offload (docs/DESIGN.md, section 20).

   The offload moves the network's inputs from the card that draws the game to the other one and its edit back. Two NVIDIA
   GeForce cards share no memory and (MEASURED here, `nvidia-smi topo -p2p`) cannot copy peer to peer, so every crossing is
   a write into the computer's memory on one card's link and a read from it on the other's. This program measures exactly
   that, with what the plugin uses: one set of host pages imported into both devices (VK_EXT_external_memory_host), a
   device-local buffer on each, and vkCmdCopyBuffer timed by the card's own timestamps.

     offload_bench [--reps N] [--sizes 4,8,16,33,66] [--json FILE]

   For each NVIDIA card: device → host and host → device at each size (median of N). Then the two at once, as the round
   trip has them: the game's card writing while the other reads, and the other writing while the game's card reads. It also
   says whether the driver offers any way across that is not the computer's memory: a device group with both cards (peer to
   peer), and a dma-buf exported from one card's own memory and imported into the other's.

   No window, no swapchain. Run it with the bench lock held: it loads both links for a few seconds. */
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

#define CHECK(x)                                                                    \
  do {                                                                              \
    VkResult r_ = (x);                                                              \
    if (r_ != VK_SUCCESS) {                                                         \
      std::fprintf(stderr, "%s:%d: %s failed: %d\n", __FILE__, __LINE__, #x, (int)r_); \
      std::exit(1);                                                                 \
    }                                                                               \
  } while (0)

struct Card {
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties mem{};
  std::string pci;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t family = 0;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkQueryPool queries = VK_NULL_HANDLE;
  VkDeviceSize hostAlign = 4096;
  bool dmaBuf = false;
  PFN_vkGetMemoryHostPointerPropertiesEXT hostPointerProps = nullptr;
  PFN_vkGetMemoryFdKHR getFd = nullptr;
  PFN_vkGetMemoryFdPropertiesKHR fdProps = nullptr;
};

uint32_t memoryType(const Card &c, uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < c.mem.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & want) == want) return i;
  return UINT32_MAX;
}

bool has(VkPhysicalDevice pd, const char *name) {
  uint32_t n = 0;
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> e(n);
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, e.data());
  for (auto &x : e)
    if (!std::strcmp(x.extensionName, name)) return true;
  return false;
}

void makeDevice(Card &c) {
  uint32_t n = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &n, nullptr);
  std::vector<VkQueueFamilyProperties> q(n);
  vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &n, q.data());
  c.family = UINT32_MAX;
  for (uint32_t i = 0; i < n; i++)
    if ((q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && q[i].timestampValidBits) {
      c.family = i;
      break;
    }
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueFamilyIndex = c.family, qi.queueCount = 1, qi.pQueuePriorities = &prio;
  std::vector<const char *> exts = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
  c.dmaBuf = has(c.pd, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) && has(c.pd, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
  if (c.dmaBuf) exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME), exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  di.queueCreateInfoCount = 1, di.pQueueCreateInfos = &qi;
  di.enabledExtensionCount = (uint32_t)exts.size(), di.ppEnabledExtensionNames = exts.data();
  CHECK(vkCreateDevice(c.pd, &di, nullptr, &c.dev));
  vkGetDeviceQueue(c.dev, c.family, 0, &c.queue);
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, pi.queueFamilyIndex = c.family;
  CHECK(vkCreateCommandPool(c.dev, &pi, nullptr, &c.pool));
  VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qp.queryType = VK_QUERY_TYPE_TIMESTAMP, qp.queryCount = 2;
  CHECK(vkCreateQueryPool(c.dev, &qp, nullptr, &c.queries));
  c.hostPointerProps = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(c.dev, "vkGetMemoryHostPointerPropertiesEXT");
  c.getFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(c.dev, "vkGetMemoryFdKHR");
  c.fdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(c.dev, "vkGetMemoryFdPropertiesKHR");
}

struct Buf {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
};
Buf deviceBuffer(Card &c, VkDeviceSize size) {
  Buf b;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size, bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  CHECK(vkCreateBuffer(c.dev, &bi, nullptr, &b.buffer));
  VkMemoryRequirements mr{};
  vkGetBufferMemoryRequirements(c.dev, b.buffer, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size, ai.memoryTypeIndex = memoryType(c, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  CHECK(vkAllocateMemory(c.dev, &ai, nullptr, &b.memory));
  CHECK(vkBindBufferMemory(c.dev, b.buffer, b.memory, 0));
  return b;
}
/* the same host pages in this card: what both cards of the offload import */
Buf hostBuffer(Card &c, void *pages, VkDeviceSize size) {
  Buf b;
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.pNext = &ext, bi.size = size, bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  CHECK(vkCreateBuffer(c.dev, &bi, nullptr, &b.buffer));
  VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
  CHECK(c.hostPointerProps(c.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, pages, &hp));
  VkMemoryRequirements mr{};
  vkGetBufferMemoryRequirements(c.dev, b.buffer, &mr);
  VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, imp.pHostPointer = pages;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &imp, ai.allocationSize = size;
  ai.memoryTypeIndex = memoryType(c, mr.memoryTypeBits & hp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  CHECK(vkAllocateMemory(c.dev, &ai, nullptr, &b.memory));
  CHECK(vkBindBufferMemory(c.dev, b.buffer, b.memory, 0));
  return b;
}
void freeBuf(Card &c, Buf &b) {
  vkDestroyBuffer(c.dev, b.buffer, nullptr);
  vkFreeMemory(c.dev, b.memory, nullptr);
  b = Buf{};
}

/* one copy, timed on the card: milliseconds */
double timedCopy(Card &c, VkBuffer from, VkBuffer to, VkDeviceSize size) {
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = c.pool, ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, ai.commandBufferCount = 1;
  VkCommandBuffer cb;
  CHECK(vkAllocateCommandBuffers(c.dev, &ai, &cb));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cb, &bi);
  vkCmdResetQueryPool(cb, c.queries, 0, 2);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.queries, 0);
  const VkBufferCopy r{0, 0, size};
  vkCmdCopyBuffer(cb, from, to, 1, &r);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.queries, 1);
  vkEndCommandBuffer(cb);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1, si.pCommandBuffers = &cb;
  CHECK(vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE));
  CHECK(vkQueueWaitIdle(c.queue));
  uint64_t t[2]{};
  CHECK(vkGetQueryPoolResults(c.dev, c.queries, 0, 2, sizeof t, t, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
  return (double)(t[1] - t[0]) * c.props.limits.timestampPeriod * 1e-6;
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

std::string pciOf(VkPhysicalDevice pd) {
  VkPhysicalDevicePCIBusInfoPropertiesEXT bus{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  p2.pNext = &bus;
  vkGetPhysicalDeviceProperties2(pd, &p2);
  char t[32];
  std::snprintf(t, sizeof t, "%04x:%02x:%02x.%x", bus.pciDomain, bus.pciBus, bus.pciDevice, bus.pciFunction);
  return t;
}
std::string sysfs(const std::string &pci, const char *file) {
  std::ifstream f("/sys/bus/pci/devices/" + pci + "/" + file);
  std::string s;
  std::getline(f, s);
  return s;
}

}  // namespace

int main(int argc, char **argv) {
  int reps = 15;
  std::vector<double> sizesMb = {4, 8, 16, 25, 33, 66};
  std::string json;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (a == "--json" && i + 1 < argc) json = argv[++i];
    else if (a == "--sizes" && i + 1 < argc) {
      sizesMb.clear();
      std::string s = argv[++i];
      for (size_t at = 0; at < s.size();) {
        size_t c = s.find(',', at);
        sizesMb.push_back(std::atof(s.substr(at, c - at).c_str()));
        at = c == std::string::npos ? s.size() : c + 1;
      }
    }
  }
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3, app.pApplicationName = "offload_bench";
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ii.pApplicationInfo = &app;
  VkInstance inst;
  CHECK(vkCreateInstance(&ii, nullptr, &inst));
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> pds(n);
  vkEnumeratePhysicalDevices(inst, &n, pds.data());
  std::vector<Card> cards;
  for (VkPhysicalDevice pd : pds) {
    Card c;
    c.pd = pd;
    vkGetPhysicalDeviceProperties(pd, &c.props);
    if (c.props.vendorID != 0x10DE) continue;
    vkGetPhysicalDeviceMemoryProperties(pd, &c.mem);
    c.pci = pciOf(pd);
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &hp;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    c.hostAlign = std::max<VkDeviceSize>(4096, hp.minImportedHostPointerAlignment);
    makeDevice(c);
    cards.push_back(c);
  }
  std::printf("NVIDIA cards: %zu\n", cards.size());
  for (auto &c : cards)
    std::printf("  %s  %s  link now %s x%s (max %s x%s)\n", c.pci.c_str(), c.props.deviceName, sysfs(c.pci, "current_link_speed").c_str(),
                sysfs(c.pci, "current_link_width").c_str(), sysfs(c.pci, "max_link_speed").c_str(), sysfs(c.pci, "max_link_width").c_str());

  /* peer to peer: a device group with more than one card */
  uint32_t groups = 0;
  vkEnumeratePhysicalDeviceGroups(inst, &groups, nullptr);
  std::vector<VkPhysicalDeviceGroupProperties> gp(groups, {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES});
  vkEnumeratePhysicalDeviceGroups(inst, &groups, gp.data());
  uint32_t widest = 0;
  for (auto &g : gp) widest = std::max(widest, g.physicalDeviceCount);
  std::printf("device groups: %u, the largest with %u card(s): %s\n", groups, widest,
              widest > 1 ? "peer to peer between them is possible" : "no peer to peer between the cards in Vulkan");

  /* a dma-buf of one card's own memory, imported into the other */
  if (cards.size() >= 2) {
    Card &a = cards[0], &b = cards[1];
    std::string said;
    if (!a.dmaBuf || !b.dmaBuf) said = "no VK_EXT_external_memory_dma_buf on both";
    else {
      VkExportMemoryAllocateInfo ex{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
      ex.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      ai.pNext = &ex, ai.allocationSize = 16 << 20;
      ai.memoryTypeIndex = memoryType(a, ~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      VkDeviceMemory m = VK_NULL_HANDLE;
      VkResult r = vkAllocateMemory(a.dev, &ai, nullptr, &m);
      if (r != VK_SUCCESS) said = "the first card cannot export its own memory as a dma-buf (" + std::to_string(r) + ")";
      else {
        VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        gi.memory = m, gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        int fd = -1;
        r = a.getFd(a.dev, &gi, &fd);
        if (r != VK_SUCCESS) said = "vkGetMemoryFdKHR refused (" + std::to_string(r) + ")";
        else {
          VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
          r = b.fdProps(b.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fp);
          if (r != VK_SUCCESS) said = "the second card refuses the first one's dma-buf (vkGetMemoryFdPropertiesKHR " + std::to_string(r) + ")";
          else {
            VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, imp.fd = fd;
            VkMemoryAllocateInfo bi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            bi.pNext = &imp, bi.allocationSize = 16 << 20, bi.memoryTypeIndex = memoryType(b, fp.memoryTypeBits, 0);
            VkDeviceMemory mb = VK_NULL_HANDLE;
            r = bi.memoryTypeIndex == UINT32_MAX ? VK_ERROR_FORMAT_NOT_SUPPORTED : vkAllocateMemory(b.dev, &bi, nullptr, &mb);
            if (r == VK_SUCCESS) said = "imported (memory types 0x" + std::to_string(fp.memoryTypeBits) + ")", fd = -1, vkFreeMemory(b.dev, mb, nullptr);
            else said = "the second card cannot import it (" + std::to_string(r) + ")";
          }
          if (fd >= 0) close(fd);
        }
        vkFreeMemory(a.dev, m, nullptr);
      }
    }
    std::printf("dma-buf from %s's memory into %s: %s\n", a.props.deviceName, b.props.deviceName, said.c_str());
  }

  const VkDeviceSize most = (VkDeviceSize)(*std::max_element(sizesMb.begin(), sizesMb.end()) * 1e6);
  struct Row {
    std::string card;
    double mb, down, up;   /* ms device → host, host → device */
  };
  std::vector<Row> rows;
  std::vector<void *> pages;
  std::vector<Buf> host, dev;
  for (auto &c : cards) {
    const VkDeviceSize size = (most + c.hostAlign - 1) / c.hostAlign * c.hostAlign;
    void *p = std::aligned_alloc(c.hostAlign, size);
    std::memset(p, 1, size);
    pages.push_back(p);
    host.push_back(hostBuffer(c, p, size));
    dev.push_back(deviceBuffer(c, size));
  }
  std::printf("\none card at a time (median of %d; GB/s = 1e9 bytes a second)\n", reps);
  std::printf("  %-22s %8s %12s %10s %12s %10s\n", "card", "MB", "dev→host ms", "GB/s", "host→dev ms", "GB/s");
  for (size_t i = 0; i < cards.size(); i++) {
    Card &c = cards[i];
    timedCopy(c, dev[i].buffer, host[i].buffer, most);   /* warm */
    for (double mb : sizesMb) {
      const VkDeviceSize size = (VkDeviceSize)(mb * 1e6);
      std::vector<double> down, up;
      for (int r = 0; r < reps; r++) down.push_back(timedCopy(c, dev[i].buffer, host[i].buffer, size)), up.push_back(timedCopy(c, host[i].buffer, dev[i].buffer, size));
      Row row{c.props.deviceName, mb, median(down), median(up)};
      rows.push_back(row);
      std::printf("  %-22s %8.1f %12.3f %10.2f %12.3f %10.2f\n", c.props.deviceName, mb, row.down, mb / row.down, row.up, mb / row.up);
    }
  }

  /* the round trip's two crossings at once: one card writes into the computer's memory while the other reads */
  if (cards.size() >= 2) {
    std::printf("\nboth cards at once (the round trip's pattern; 33 MB each)\n");
    const VkDeviceSize size = (VkDeviceSize)(33 * 1e6);
    for (int way = 0; way < 2; way++) {
      std::vector<double> ta, tb;
      for (int r = 0; r < reps; r++) {
        double a = 0, b = 0;
        std::thread t1([&] { a = way == 0 ? timedCopy(cards[0], dev[0].buffer, host[0].buffer, size) : timedCopy(cards[0], host[0].buffer, dev[0].buffer, size); });
        std::thread t2([&] { b = way == 0 ? timedCopy(cards[1], host[1].buffer, dev[1].buffer, size) : timedCopy(cards[1], dev[1].buffer, host[1].buffer, size); });
        t1.join(), t2.join();
        ta.push_back(a), tb.push_back(b);
      }
      std::printf("  %s %s %.3f ms (%.2f GB/s) while %s %s %.3f ms (%.2f GB/s)\n", cards[0].props.deviceName, way == 0 ? "dev→host" : "host→dev", median(ta),
                  33.0 / median(ta), cards[1].props.deviceName, way == 0 ? "host→dev" : "dev→host", median(tb), 33.0 / median(tb));
    }
  }
  if (!json.empty()) {
    FILE *f = std::fopen(json.c_str(), "w");
    if (f) {
      std::fprintf(f, "[\n");
      for (size_t i = 0; i < rows.size(); i++)
        std::fprintf(f, "  {\"card\": \"%s\", \"mb\": %.1f, \"down_ms\": %.4f, \"up_ms\": %.4f}%s\n", rows[i].card.c_str(), rows[i].mb, rows[i].down, rows[i].up,
                     i + 1 < rows.size() ? "," : "");
      std::fprintf(f, "]\n");
      std::fclose(f);
    }
  }
  for (size_t i = 0; i < cards.size(); i++) {
    vkDeviceWaitIdle(cards[i].dev);
    freeBuf(cards[i], host[i]), freeBuf(cards[i], dev[i]);
    std::free(pages[i]);
    vkDestroyQueryPool(cards[i].dev, cards[i].queries, nullptr);
    vkDestroyCommandPool(cards[i].dev, cards[i].pool, nullptr);
    vkDestroyDevice(cards[i].dev, nullptr);
  }
  vkDestroyInstance(inst, nullptr);
  return 0;
}
