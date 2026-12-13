/* Depth field in source-cell coordinates. Each band is monotone and covers the full axis. Interpolate the two
   adjacent bands before inverting, so preprocess, publish and history all address the same place. */
struct NearRow {
  uvec2 bits;
  vec2 farStep;
  float blend;
  int cells;
};
vec2 nearAxes(vec2 v, bool vertical) { return vertical ? vec2(v.y, v.x) : v; }

NearRow nearRow(float across, bool previous, bool vertical) {
  int bands = vertical ? 32 : 18;
  float row = clamp(across * float(bands) - 0.5f, 0.0f, float(bands - 1));
  int a = int(row), b = min(bands - 1, a + 1);
  NearRow r;
  r.cells = vertical ? 18 : 32;
  r.bits = previous ? uvec2(p.prevNearRows[a / 4][a % 4], p.prevNearRows[b / 4][b % 4])
                    : uvec2(p.nearRows[a / 4][a % 4], p.nearRows[b / 4][b % 4]);
  vec2 dense = vec2(bitCount(r.bits));
  r.farStep = (float(r.cells) * p.fovRatio - dense) / (float(r.cells) - dense);
  r.blend = smoothstep(0.0f, 1.0f, fract(row));
  return r;
}
float nearPrefix(NearRow r, int cell) {
  vec2 dense = vec2(bitCount(r.bits & ((1u << cell) - 1u)));
  vec2 distance = dense + (float(cell) - dense) * r.farStep;
  return mix(distance.x, distance.y, r.blend);
}
float nearStep(NearRow r, int cell) {
  vec2 stepSize = mix(r.farStep, vec2(1.0f), notEqual(r.bits & (1u << cell), uvec2(0)));
  return mix(stepSize.x, stepSize.y, r.blend);
}
float nearDensity(vec2 s) {
  bool vertical = p.fovOn == 3u;
  vec2 uv = nearAxes(s, vertical);
  NearRow r = nearRow(uv.y, false, vertical);
  return nearStep(r, clamp(int(uv.x * float(r.cells)), 0, r.cells - 1));
}
vec2 nearToGrid(vec2 s, bool previous) {
  bool vertical = (previous ? p.fovPrevOn : p.fovOn) == 3u;
  vec2 uv = nearAxes(s, vertical);
  NearRow r = nearRow(uv.y, previous, vertical);
  float x = uv.x * float(r.cells);
  int cell = clamp(int(x), 0, r.cells - 1);
  uv.x = (nearPrefix(r, cell) + (x - float(cell)) * nearStep(r, cell)) / (float(r.cells) * p.fovRatio);
  return nearAxes(uv, vertical);
}
vec2 nearToPicture(vec2 g) {
  bool vertical = p.fovOn == 3u;
  vec2 uv = nearAxes(g, vertical);
  NearRow r = nearRow(uv.y, false, vertical);
  float target = uv.x * (float(r.cells) * p.fovRatio);
  int cell = 0;
  for (int stride = 16; stride > 0; stride >>= 1) {
    int test = cell + stride;
    if (test < r.cells && nearPrefix(r, test) <= target) cell = test;
  }
  uv.x = (float(cell) + (target - nearPrefix(r, cell)) / nearStep(r, cell)) / float(r.cells);
  return nearAxes(uv, vertical);
}
