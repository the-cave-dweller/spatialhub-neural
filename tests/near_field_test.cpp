/* Run tests/run_near_field_test.sh. Exercise the viewer shader's coordinate functions and its CPU selection. */
#include "../src/near_field.h"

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
  std::printf("Passed %d checks, %d forward/inverse pairs. Maximum UV round-trip error %.9g.\n", checks, pairs, maxError);
}
