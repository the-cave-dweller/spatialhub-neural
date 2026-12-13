/* Single-pass viewer depth field. Compress one axis, keeping the configured density on near cells and faces.
   The other axis keeps all its samples. */
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

namespace nearfield {

constexpr int kCols = 32, kRows = 18, kSamples = 4;
constexpr int kWidth = kCols * kSamples, kHeight = kRows * kSamples, kBytes = kWidth * kHeight;
enum Axis : uint32_t { Uniform = 0, Horizontal = 2, Vertical = 3 };  // 1 is the radial fovea in the shaders
inline const char *name(Axis axis) {
  return axis == Horizontal ? "horizontal" : axis == Vertical ? "vertical" : "uniform";
}

struct alignas(16) Mask {
  uint32_t row[kCols]{};  // eight uvec4s in std140; 18 horizontal bands or 32 vertical bands
};
static_assert(sizeof(Mask) == 128);

struct History {
  uint64_t epoch = 0;
  Axis axis = Uniform;
  Mask bands;
  bool matches(uint64_t currentEpoch, Axis currentAxis) const { return epoch == currentEpoch && axis == currentAxis; }
};

inline uint32_t compact(uint32_t uniform) {
  return std::max(64u, (uniform * 2 + 2) / 3);
}

struct Depth {
  Mask cells;
  int threshold = 0;
  const char *reason = "waiting-depth";
  bool usable = false;
};

/* The host supplies linear nearness in R (1 = near). G can be the other eye or guide colour. The ABI supplies
   neither a confidence channel nor a capture timestamp. Require contrast, a near tail and spatial support. */
inline Depth classify(const uint8_t *red, const Mask &previous) {
  std::array<int, 256> histogram{};
  for (int i = 0; i < kBytes; ++i) ++histogram[red[i]];
  const auto quantile = [&](int rank) {
    int sum = 0;
    for (int i = 0; i < 255; ++i)
      if ((sum += histogram[i]) >= rank) return i;
    return 255;
  };
  Depth d;
  const int low = quantile(kBytes / 100), high = quantile(kBytes - kBytes / 200);
  if (high - low < 24) {
    d.reason = "flat-depth";
    return d;
  }
  d.threshold = std::max({153, quantile(kBytes * 9 / 10), low + (high - low) * 4 / 5});
  int supported = 0;
  for (int y = 0; y < kRows; ++y) {
    for (int x = 0; x < kCols; ++x) {
      const uint32_t bit = uint32_t{1} << x;
      const bool held = (previous.row[y] & bit) != 0;
      const int threshold = d.threshold - (held ? 4 : 0);
      int n = 0;
      for (int j = 0; j < kSamples; ++j)
        for (int i = 0; i < kSamples; ++i)
          n += red[(y * kSamples + j) * kWidth + x * kSamples + i] >= threshold;
      if (n >= (held ? 2 : 3)) {
        d.cells.row[y] |= bit;
        ++supported;
      }
    }
  }
  d.usable = supported >= 2;
  d.reason = d.usable ? "ready" : "no-near-depth";
  return d;
}

inline void protectBox(Mask &mask, const double box[4]) {
  for (int a = 0; a < 4; ++a)
    if (!std::isfinite(box[a])) return;
  if (box[2] <= 0.0 || box[3] <= 0.0) return;
  const auto edge = [](double uv, int size) { return std::clamp(uv, 0.0, 1.0) * size; };
  const int left = int(edge(box[0] - box[2], kCols)), right = int(std::ceil(edge(box[0] + box[2], kCols)));
  const int top = int(edge(box[1] - box[3], kRows)), bottom = int(std::ceil(edge(box[1] + box[3], kRows)));
  uint32_t bits = 0;
  for (int x = left; x < right; ++x) bits |= uint32_t{1} << x;
  for (int y = top; y < bottom; ++y) mask.row[y] |= bits;
}

struct Layout {
  Mask horizontal, vertical;
  int maxRow = 0, maxColumn = 0;
  Axis axis = Uniform;
  const Mask &bands() const { return axis == Vertical ? vertical : horizontal; }
};

/* Keep at least 1/5 density on every background cell. Evaluate using the actual rounded graph dimension.
   In one band with N cells and D protected, the background's density is (N * compact / uniform - D) / (N - D). */
inline bool fits(int dense, int cells, uint32_t uniform) {
  const uint32_t reduced = compact(uniform);
  return reduced < uniform && uint64_t(5) * reduced * cells >= uint64_t(uniform) * (cells + 4 * dense);
}

inline Layout layout(const Mask &cells, uint32_t width, uint32_t height, Axis preferred) {
  Layout out;
  // One cell of margin for eye parallax, coarse depth sampling and interpolation between bands.
  for (int y = 0; y < kRows; ++y) {
    const uint32_t adjacent = cells.row[std::max(0, y - 1)] | cells.row[y] | cells.row[std::min(kRows - 1, y + 1)];
    uint32_t bits = out.horizontal.row[y] = adjacent | (adjacent << 1) | (adjacent >> 1);
    out.maxRow = std::max(out.maxRow, std::popcount(bits));
    while (bits) {
      out.vertical.row[std::countr_zero(bits)] |= uint32_t{1} << y;
      bits &= bits - 1;
    }
  }
  for (uint32_t column : out.vertical.row) out.maxColumn = std::max(out.maxColumn, std::popcount(column));
  const bool x = fits(out.maxRow, kCols, width), y = fits(out.maxColumn, kRows, height);
  if (y && (preferred == Vertical || !x)) out.axis = Vertical;
  else if (x) out.axis = Horizontal;
  return out;
}

struct Sample {
  Depth depth;
  uint64_t frame = 0;
  double at = 0.0;
  int confirmations = 0;

  bool recent(uint64_t next, double time) const {
    return frame && next >= frame && next - frame <= 4 && time >= at && time - at <= 0.20;
  }

  void accept(const uint8_t *red, uint64_t source, double time) {
    if (source <= frame) return;
    const bool continuous = recent(source, time);
    depth = classify(red, continuous ? depth.cells : Mask{});
    confirmations = depth.usable ? (continuous ? std::min(2, confirmations + 1) : 1) : 0;
    frame = source;
    at = time;
  }
};

}  // namespace nearfield
