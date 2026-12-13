// Exercise the real configure callback and status file without creating a Vulkan device or submitting a frame.
#ifdef SHN_TEST_VIEWER
#include "../src/viewer.cpp"
using TestModule = Module;
constexpr bool viewer = true;
constexpr char statusPrefix[] = "/neural-viewer-status-";
const fovea::Options &configureProfile(TestModule &m, const std::string &lines) {
  shv_plugin_entry(SHV_ABI_VERSION)->configure(&m, m.content, lines.c_str());
  return m.settings[m.content].fov;
}
#else
#include "../src/plugin.cpp"
using TestModule = Plugin;
constexpr bool viewer = false;
constexpr char statusPrefix[] = "/neural-status-";
const fovea::Options &configureProfile(TestModule &m, const std::string &lines) {
  shn_plugin_entry(SHN_ABI_VERSION)->configure(&m, lines.c_str());
  return m.fov;
}
#endif

#include <fstream>
#include <iterator>
#include <stdexcept>

std::string readFile(const std::string &path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Could not read " + path);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

#ifdef SHN_TEST_VIEWER
// Supply completed depth probes in host memory. selectNear only inspects their pixels and metadata.
static void checkDepthPasses() {
  Module module;
  std::array<uint8_t, nearfield::kBytes> red{};
  for (int y = nearfield::kHeight / 3; y < 2 * nearfield::kHeight / 3; ++y)
    for (int x = nearfield::kWidth / 3; x < nearfield::kWidth / 2; ++x)
      red[y * nearfield::kWidth + x] = 240;
  module.near.samples.mapped = red.data();
  Shape shape{};
  shape.extent = {1920, 1080};
  shape.depthExtent = {518, 518};
  ShvFrame frame{};
  frame.depth.format = VK_FORMAT_R8_UNORM;
  frame.depth.extent = shape.depthExtent;
  frame.depth.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  Settings settings;
  frame.content = SHV_CONTENT_GAME;
  for (int count : {1, 2, 3}) {
    settings.passes = count;
    for (int bits = 0; bits < (1 << count); ++bits) {
      for (int pass = 0; pass < count; ++pass) settings.later.area[pass] = (bits & (1 << pass)) != 0;
      module.near.reset();
      frame.frame = 1;
      selectNear(&module, &frame, shape, shape.extent, settings, false);
      module.near.sample.accept(red.data(), frame.frame++, now());
      if (selectNear(&module, &frame, shape, shape.extent, settings, false))
        throw std::runtime_error("A single unconfirmed depth probe compacted a pass");
      module.near.sample.accept(red.data(), frame.frame++, now());
      const bool compact = selectNear(&module, &frame, shape, shape.extent, settings, false);
      if (compact != (bits != 0))
        throw std::runtime_error("Wrong depth admission for passes=" + std::to_string(count) + " area bits=" + std::to_string(bits));
    }
  }
  module.near.samples.mapped = nullptr;
}
#endif

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s STATE_DIR PROFILE.conf ...\n", argv[0]);
    return 2;
  }
  TestModule m{};
  m.stateDir = argv[1];
  const std::string path = m.stateDir + statusPrefix + std::to_string(getpid());
  const std::string enabled = "enabled = 1\nfoveated = 1\n";
  const std::string nearOn = "foveated_near = 1\n", nearOff = "foveated_near = 0\n";
  const auto follow = [](const std::string &mode) { return "foveated_follow = " + mode + "\n"; };
  int cases = 0;
  const auto check = [&](const std::string &lines, const std::string &choice, bool on = true, bool contrast = false) {
    const fovea::Options &opt = configureProfile(m, lines);
    const bool depthChoice = choice == "depth" || choice == "motion";
    const std::string effective = depthChoice ? (viewer ? "depth" : "middle") : choice;
    const auto require = [&](bool ok, const std::string &expected) {
      if (!ok) throw std::runtime_error("Expected " + expected + " with settings:\n" + lines);
    };
    require(opt.on == on && opt.faces, "the selected area switch and automatic face protection");
    require(opt.depthSelective() == (on && effective == "depth"), "the effective depth selection");
    require(fovea::kFollowNames[opt.follow] == effective, "follow = " + effective);
    // A direction or obsolete motion sample may still be stored when the user switches modes.
    for (int sample : {2, 3}) {
      m.steer.kind = sample;
      writeStatus(&m, true);
      const std::string status = readFile(path);
      const auto field = [&](const std::string &key, const std::string &value) {
        require(status.find("\n" + key + " = " + value + "\n") != std::string::npos, key + " = " + value);
      };
      field("foveated_follow", effective);
      if (effective == "depth") field("foveated_head", "none");
      else if (sample == 2 && effective == "head") field("foveated_head", "direction");
      else field("foveated_head", "middle");
      if (!on) field("foveated", "off");
#ifdef SHN_TEST_VIEWER
      const Settings &settings = m.settings[m.content];
      require(settings.contrast == contrast, "the viewer contrast switch to match the profile");
      const bool awaitingDepth = on && effective == "depth" && settings.enabled && settings.aside.empty();
      field("foveated_near", awaitingDepth ? "waiting-depth" : "off");
      field("foveated_contrast", awaitingDepth && contrast ? "waiting-depth" : "off");
      if (awaitingDepth) field("foveated", "waiting");
#else
      if (contrast) require(status.find("\nfoveated_contrast = ") == std::string::npos, "the game layer to ignore the contrast switch");
#endif
    }
    ++cases;
  };

  const auto firstArea = [&]() {
#ifdef SHN_TEST_VIEWER
    return m.settings[m.content].later.area[0];
#else
    return m.later.area[0];
#endif
  };
  configureProfile(m, "enabled = 1");
  if (!firstArea()) throw std::runtime_error("A new first pass must use the area");
  configureProfile(m, "enabled = 1\npass1_coverage = whole\n");
  if (firstArea()) throw std::runtime_error("An explicit whole-frame first pass was ignored");
  check("", "depth");
  check(enabled, "depth");
  check("foveated_follow = depth\n", "depth");
  check(nearOn, "depth");
  check(enabled + nearOn, "depth");
  check(enabled + nearOff, "motion");
  check(enabled + follow("middle") + nearOn, "depth");
  check(enabled + follow("head") + nearOn + nearOff, "motion");
  check(enabled + follow("motion") + nearOn, "depth");
  check(enabled + nearOn + follow("motion"), "motion");
  check(enabled + nearOn + "foveated = 0\n", "depth", false);
  check(enabled + "enabled = 0\n", "depth");
  check(enabled + "foveated_faces = 0\n", "depth");
  const std::string contrastOn = "foveated_contrast = 1\n", contrastOff = "foveated_contrast = 0\n";
  check(contrastOn, "depth", true, true);
  check(enabled + contrastOn, "depth", true, true);
  check(enabled + contrastOn + contrastOff, "depth");
  check(enabled + contrastOff + contrastOn + "foveated_faces = 0\n", "depth", true, true);
  check(enabled + contrastOn + follow("motion"), "motion", true, true);
  check(enabled + contrastOn + "enabled = 0\n", "depth", true, true);
  check(enabled + "foveated_follow = head   # old profile\r\n", "head");
  check(enabled + follow("unknown"), "motion");

  for (const std::string mode : {"depth", "motion", "middle", "head"}) {
    const std::string flag = mode == "depth" ? nearOn : nearOff;
    check(enabled + follow(mode), mode);
    for (const std::string &pair : {follow(mode) + flag, flag + follow(mode)}) {
      check(enabled + pair, mode);
      for (const std::string base : {"depth", "motion", "middle", "head"}) {
        const std::string baseFlag = base == "depth" ? nearOn : nearOff;
        check(enabled + follow(base) + baseFlag + pair, mode);
      }
    }
    for (int i = 2; i < argc; ++i) check(enabled + follow(mode) + readFile(argv[i]), mode);
  }

#ifdef SHN_TEST_VIEWER
  const std::string faceShare = "/spatialhub-profile-faces-missing-" + std::to_string(getpid());
  setenv("SPATIALHUB_FACESHARE", faceShare.c_str(), 1);
  checkDepthPasses();
  check(enabled + contrastOn, "depth", true, true);
  const nearfield::History oldWarp{m.near.epoch, nearfield::Horizontal, {}};
  m.near.contrastReport.frame = 42;
  check(enabled + contrastOff, "depth");
  if (oldWarp.matches(m.near.epoch, nearfield::Horizontal) || m.near.contrastReport.frame != 0)
    throw std::runtime_error("Disabling contrast retained a GPU mask or a diagnostic from the previous epoch");
  // Reload a page while its previous compact grid was in use.
  m.near.status = "on";
  m.fovActive = true;
  check(enabled + follow("depth"), "depth");
  check(enabled + "aside = in-game renderer\n", "depth");
  m.content = SHV_CONTENT_GAME;
  check(enabled + follow("middle"), "middle");
  m.content = SHV_CONTENT_VIDEO;
  check(enabled + follow("head"), "head");
  m.content = SHV_CONTENT_DESKTOP;
  check(enabled, "depth");
  if (m.settings[SHV_CONTENT_GAME].fov.follow != fovea::kMiddle || m.settings[SHV_CONTENT_VIDEO].fov.follow != fovea::kHead)
    throw std::runtime_error("Reloading the desktop profile changed another viewer page");
#endif
  std::printf("%s: %d profile cases passed, including %d shipped looks\n", viewer ? "viewer" : "layer", cases, argc - 2);
}
