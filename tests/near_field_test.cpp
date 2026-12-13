/* Run tests/run_near_field_test.sh. Exercise the viewer shader's coordinate functions and its CPU selection. */
#include "../src/near_contrast.h"

#include <glm/glm.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace shader {
using namespace glm;
struct {
  uint32_t fovOn, fovPrevOn;
  float fovRatio;
  uvec4 nearRows[8], prevNearRows[8];
} p;
#include "../shaders/nr_near.glsl"
}  // namespace shader

namespace edges {
using namespace glm;
constexpr ivec2 size{1280, 720}, cell{5, 9};
enum Pattern { Flat, Ramp, Text, Chroma, DepthStep, Speck };
Pattern pattern = Flat;
uvec2 evidence[32];

ivec2 local(vec2 uv) { return ivec2(uv * vec2(size)) - cell * 40; }
vec3 contrastColor(vec2 uv) {
  ivec2 xy = local(uv);
  if (pattern == Ramp) return vec3(uv.x, uv.y, 0.5f);
  if (pattern == Speck) return vec3(xy == ivec2(2, 3) ? 1.0f : 0.0f);
  if (pattern == Chroma) return xy.x < 19 ? vec3(0.9f, 0, 0) : vec3(0, 0.9f * 0.2126f / 0.7152f, 0);
  bool glyph = xy.y >= 6 && xy.y < 34 && xy.x >= 7 && xy.x < 33 &&
               (xy.x < 10 || xy.x >= 29 || (xy.y >= 18 && xy.y < 21));
  return vec3(pattern == Text && glyph ? 0.95f : 0.1f);
}
float contrastDepth(vec2 uv) {
  if (pattern == Ramp) return 0.15f + 0.70f * uv.x;
  return pattern == DepthStep && local(uv).x >= 19 ? 0.48f : 0.16f;
}
#include "../shaders/nr_contrast.glsl"
}  // namespace edges

namespace {
using namespace nearfield;
using Probe = std::array<uint8_t, kBytes>;
int checks = 0;
void check(bool ok, const char *what) {
  ++checks;
  if (!ok) {
    std::fprintf(stderr, "Failed: %s\n", what);
    std::exit(1);
  }
}
void fill(Probe &p, int x0, int y0, int x1, int y1, uint8_t value) {
  for (int y = y0 * kSamples; y < y1 * kSamples; ++y)
    for (int x = x0 * kSamples; x < x1 * kSamples; ++x) p[y * kWidth + x] = value;
}
Layout selected(const Probe &p, Axis last = Horizontal) {
  const Depth d = classify(p.data(), {});
  check(d.usable, "supported near depth");
  return layout(d.cells, 1920, 1080, last);
}
void loadShader(const Layout &now, const Layout &before, uint32_t width, uint32_t height) {
  auto &p = shader::p;
  p.fovOn = now.axis;
  p.fovPrevOn = before.axis;
  const uint32_t side = now.axis == Horizontal ? width : height;
  p.fovRatio = float(compact(side)) / side;
  for (int i = 0; i < kCols; ++i) {
    p.nearRows[i / 4][i % 4] = now.bands().row[i];
    p.prevNearRows[i / 4][i % 4] = before.bands().row[i];
  }
}
float maxError = 0.0f;
int pairs = 0;
void checkWarp(const Layout &field, const Layout &before, uint32_t width, uint32_t height) {
  loadShader(field, before, width, height);
  float leastDensity = 1.0f, greatestDensity = 0.0f;
  for (int y = 0; y <= 96; ++y) {
    for (int x = 0; x <= 160; ++x) {
      const glm::vec2 uv(float(x) / 160, float(y) / 96);
      const auto grid = shader::nearToGrid(uv, false), back = shader::nearToPicture(grid);
      check(glm::all(glm::greaterThanEqual(grid, glm::vec2(-1e-6f))) &&
            glm::all(glm::lessThanEqual(grid, glm::vec2(1.000001f))), "field covers the picture");
      maxError = std::max(maxError, glm::length(back - uv));
      const float density = shader::nearDensity(uv);
      leastDensity = std::min(leastDensity, density);
      greatestDensity = std::max(greatestDensity, density);
      ++pairs;
    }
  }
  check(maxError < 2e-6f, "forward and inverse agree at edges and between bands");
  check(leastDensity >= 0.19999f && leastDensity < 0.7f && greatestDensity == 1.0f, "background floor and full detail");
  for (const glm::vec2 uv : {glm::vec2(0, 0), glm::vec2(1, 0), glm::vec2(0, 1), glm::vec2(1, 1)})
    check(glm::length(shader::nearToGrid(uv, false) - uv) < 1e-6f, "corner maps to the field corner");
  std::array<glm::vec2, 16 * 12> previous;
  const auto source = [](int i) { return glm::vec2(((i % 16) + 0.5f) / 16, ((i / 16) + 0.5f) / 12); };
  float moved = 0.0f;
  for (int i = 0; i < int(previous.size()); ++i) {
    previous[i] = shader::nearToGrid(source(i), true);
    moved = std::max(moved, glm::length(previous[i] - shader::nearToGrid(source(i), false)));
  }
  check(moved > 1e-3f, "history fixture changes the warp");
  loadShader(before, before, width, height);
  for (int i = 0; i < int(previous.size()); ++i)
    check(glm::length(shader::nearToPicture(previous[i]) - source(i)) < 2e-6f, "history reprojects with its own warp");
}

void checkContrast() {
  using edges::contrastBand;
  const auto evidenceFor = [](edges::Pattern p) {
    edges::pattern = p;
    return edges::contrastEvidence(edges::cell, glm::vec2(edges::size));
  };
  for (auto quiet : {edges::Flat, edges::Ramp, edges::Speck})
    check(evidenceFor(quiet) == glm::uvec2(0), "flat fields, smooth gradients and an isolated pixel add no cells");
  for (auto color : {edges::Text, edges::Chroma}) {
    auto hits = evidenceFor(color);
    check(hits.x >= 2 && hits.y == 0, "high-contrast strokes and equal-luminance color edges with flat depth");
  }
  auto hits = evidenceFor(edges::DepthStep);
  check(hits.y >= 2 && hits.x == 0, "spatial depth discontinuity with flat color");

  for (const Axis axis : {Horizontal, Vertical}) {
    const int cells = axis == Horizontal ? kCols : kRows, bands = axis == Horizontal ? kRows : kCols;
    const uint32_t width = 1919, height = 1079, side = axis == Horizontal ? width : height;
    Mask core;
    core.row[7] = 7u << 6;
    const double face[] = {0.8, 0.7, 0.03, 0.045};
    protectBox(core, face);
    Layout base = layout(core, width, height, axis), enhanced = base;
    check(base.axis == axis, "both orientations of the base fixture fit");
    ContrastFrame gpu{};
    int added = 0;
    for (int b = 0; b < bands; ++b) {
      const uint32_t bits = base.bands().row[b];
      for (auto &e : edges::evidence) e = {3, 4};
      auto mask = contrastBand(bits, 0, cells, denseLimit(cells, side));
      check((mask.x & bits) == bits && (bits & (mask.y | mask.z)) == 0, "near objects and faces have first priority");
      const int extra = std::popcount(mask.x ^ bits);
      check(extra <= cells / 8 && fits(std::popcount(mask.x), cells, side), "even a fully textured band stays within both budgets");
      added += extra;
      gpu.bands.row[b] = mask.x;
      gpu.color.row[b] = mask.y;
      gpu.depth.row[b] = mask.z;
    }
    (axis == Vertical ? enhanced.vertical : enhanced.horizontal) = gpu.bands;
    checkWarp(enhanced, base, width, height);
    loadShader(enhanced, base, width, height);
    check(shader::nearDensity({0.8f, 0.7f}) == 1.0f, "an added contrast mask preserves the face density");
    check(shader::nearDensity({7.5f / kCols, 7.5f / kRows}) == 1.0f, "near foreground retains full density with all cells competing");
    const auto r = summarizeContrast(gpu, axis, 11);
    int reported = 0;
    for (int y = 0; y < kRows; ++y) {
      uint32_t bits = r.addedRows.row[y];
      reported += std::popcount(bits);
      while (bits) {
        const int x = std::countr_zero(bits);
        check(shader::nearDensity({(x + 0.5f) / kCols, (y + 0.5f) / kRows}) > 0.99999f,
              "each reported addition is fully dense at its source cell centre");
        bits &= bits - 1;
      }
    }
    check(r.frame == 11 && r.axis == axis && reported == added && r.added == added && added > 0, "completed-frame diagnostic mask counts each new cell once");
    check(r.color == r.depth && r.color == r.candidates && r.candidates > r.added, "overlapping signals and budget rejections are counted separately");

    for (uint32_t dimension : {65u, 80u, 97u, 277u, 1079u, 1920u, 3840u}) {
      const int limit = denseLimit(cells, dimension);
      const uint32_t full = (1u << limit) - 1u;
      check(fits(limit, cells, dimension) && !fits(limit + 1, cells, dimension), "integer budget matches the rounded graph dimension");
      check(contrastBand(full, 0, cells, limit).x == full, "a full band drops extra candidates and keeps the compact grid");
    }
  }
  for (auto &e : edges::evidence) e = {0, 0};
  edges::evidence[1] = {3, 0};
  edges::evidence[2] = {3, 0};
  edges::evidence[3] = {0, 8};
  check(contrastBand(0, 1u << 2, 18, 2).x == ((1u << 2) | (1u << 3)), "strongest wins and a still-supported previous edge wins a close tie");
  for (auto &e : edges::evidence) e = evidenceFor(edges::Flat);
  check(contrastBand(0, ~0u, 18, 2).x == 0u, "a past edge cannot promote a cell in a flat current picture");
}

void run() {
  Probe p{};
  for (uint8_t v : {0, 127, 255}) {
    p.fill(v);
    check(!classify(p.data(), {}).usable, "flat depth falls back");
  }
  p.fill(12);
  fill(p, 2, 5, 6, 10, 110);
  check(!classify(p.data(), {}).usable, "all depths below the absolute near floor");
  p.fill(200);
  fill(p, 2, 5, 6, 10, 214);
  check(!classify(p.data(), {}).usable, "low contrast falls back");
  p.fill(20);
  p[5] = 250;
  check(!classify(p.data(), {}).usable, "single bad sample");
  fill(p, 2, 5, 6, 10, 230);
  fill(p, 23, 3, 26, 7, 220);
  auto d = classify(p.data(), {});
  check(d.usable && (d.cells.row[6] & (1u << 3)) && (d.cells.row[5] & (1u << 24)), "disconnected off-centre near patches");
  check(!(d.cells.row[6] & (1u << 15)), "far centre stays background");
  const double face[4] = {0.58, 0.82, 0.04, 0.05};
  const auto noFace = layout(d.cells, 1920, 1080, Horizontal);
  loadShader(noFace, noFace, 1920, 1080);
  check(shader::nearDensity({0.58f, 0.82f}) < 1.0f, "face protection disabled leaves far cells reduced");
  protectBox(d.cells, face);
  auto withFace = layout(d.cells, 1920, 1080, Horizontal);
  check(withFace.axis == Horizontal && noFace.axis == Horizontal, "horizontal preferred when both axes fit");
  loadShader(withFace, noFace, 1920, 1080);
  check(shader::nearDensity({0.58f, 0.82f}) == 1.0f && shader::nearDensity({0.10f, 0.38f}) == 1.0f, "far face and near object keep density one");
  check(shader::nearDensity({0.5f, 0.38f}) < 1.0f, "background between objects still reduced");
  checkWarp(withFace, noFace, 1919, 1079);
  check(layout(d.cells, 1920, 1080, Vertical).axis == Vertical, "keep an already valid vertical axis");
  const double nanBox[4] = {0, std::numeric_limits<double>::quiet_NaN(), 1, 1};
  const auto copy = d.cells;
  protectBox(d.cells, nanBox);
  check(std::equal(std::begin(d.cells.row), std::end(d.cells.row), std::begin(copy.row)), "reject malformed box");

  p.fill(20);
  fill(p, 0, 6, 32, 10, 224);
  const auto stripe = selected(p);
  check(stripe.maxRow == 32 && stripe.maxColumn == 6 && stripe.axis == Vertical, "full-width near stripe compresses vertically");
  auto stripeCells = classify(p.data(), {}).cells;
  const double distant[4] = {0.13, 0.18, 0.01, 0.012};
  protectBox(stripeCells, distant);
  const auto stripeFace = layout(stripeCells, 1920, 1080, Vertical);
  check(stripeFace.axis == Vertical, "stripe and distant face fit vertically");
  loadShader(stripeFace, stripe, 1920, 1080);
  check(shader::nearDensity({0.13f, 0.18f}) == 1.0f && shader::nearDensity({0.99f, 0.43f}) == 1.0f, "vertical field protects the face and the far end of a near stripe");
  checkWarp(stripeFace, stripe, 1920, 1080);
  p.fill(20);
  fill(p, 2, 0, 6, 18, 230);
  const auto pillar = selected(p, Vertical);
  check(pillar.maxRow == 6 && pillar.maxColumn == 18 && pillar.axis == Horizontal, "switch back when only horizontal fits");
  p.fill(20);
  fill(p, 4, 3, 27, 15, 230);
  const auto block = selected(p, Vertical);
  check(block.axis == Uniform && block.maxRow == 25 && block.maxColumn == 14, "large block exceeds both budgets");
  check(compact(1920) == 1280 && compact(1080) == 720 && compact(1919) == 1280, "actual rounded network dimensions");
  check(!fits(19, 32, 1920) && fits(18, 32, 1920) && fits(10, 18, 1080) && !fits(11, 18, 1080), "20 percent background floor on each axis");
  check(fits(11, 18, 80) && !fits(0, 18, 64), "minimum graph dimension used in budget calculation");

  Sample sample;
  sample.accept(p.data(), 1, 3.00);
  check(sample.confirmations == 1, "first observation waits");
  sample.accept(p.data(), 2, 3.02);
  check(sample.confirmations == 2 && sample.recent(4, 3.05), "confirmed recent depth");
  sample.accept(p.data(), 1, 3.01);
  check(sample.frame == 2, "ignore out-of-order completion");
  check(!sample.recent(7, 3.04) && !sample.recent(3, 3.23), "discard aged probes by frame and by clock");
  p.fill(33);
  sample.accept(p.data(), 3, 3.04);
  check(!sample.depth.usable && sample.confirmations == 0, "invalid depth immediately clears confirmation");
  History history{7, Horizontal, withFace.bands()};
  check(history.matches(7, Horizontal) && !history.matches(7, Vertical) && !history.matches(7, Uniform) &&
        !history.matches(8, Horizontal), "axis changes, fallback and cuts invalidate history");
}
}  // namespace

int main() {
  run();
  checkContrast();
  std::printf("Passed %d checks, %d forward/inverse pairs. Maximum UV round-trip error %.9g.\n", checks, pairs, maxError);
}
