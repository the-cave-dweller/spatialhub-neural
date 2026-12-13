/* The current source picture is sampled in screen coordinates. The CPU fixtures run these same functions. */
float colorEdge(vec3 a, vec3 b) {
  vec3 d = abs(a - b);
  return max(d.r, max(d.g, d.b));
}

uvec2 contrastEvidence(ivec2 cell, vec2 sourceSize) {
  const ivec2 probes = ivec2(8, 6);
  vec2 stepUV = 1.0f / vec2(ivec2(32, 18) * probes);
  vec2 stroke = min(3.0f / sourceSize, 0.5f * stepUV);
  vec2 contour = 0.5f * stepUV;
  uvec2 hits = uvec2(0u);
  for (int y = 0; y < probes.y; ++y) {
    for (int x = 0; x < probes.x; ++x) {
      vec2 uv = (vec2(cell * probes + ivec2(x, y)) + 0.5f) * stepUV;
      vec3 rgb = contrastColor(uv);
      float color = max(colorEdge(rgb, contrastColor(uv + vec2(stroke.x, 0))),
                        colorEdge(rgb, contrastColor(uv + vec2(0, stroke.y))));
      float z = contrastDepth(uv);
      float depth = max(abs(z - contrastDepth(uv + vec2(contour.x, 0))),
                        abs(z - contrastDepth(uv + vec2(0, contour.y))));
      if (color >= 0.24f) ++hits.x;
      if (depth >= 0.10f) ++hits.y;
    }
  }
  return uvec2(hits.x >= 2u ? hits.x : 0u, hits.y >= 2u ? hits.y : 0u);
}

// One band already contains the near/face mask and its full margin. Rank only additional cells.
// Return the final band and the two candidate masks. A retained cell still needs current evidence.
uvec3 contrastBand(uint base, uint previous, int cells, int maxDense) {
  uint color = 0u, depth = 0u;
  for (int i = 0; i < cells; ++i) {
    uint bit = 1u << i;
    if ((base & bit) != 0u) continue;
    if (evidence[i].x > 0u) color |= bit;
    if (evidence[i].y > 0u) depth |= bit;
  }
  uint dense = base, available = color | depth;
  int budget = min(cells / 8, maxDense - bitCount(base));
  for (int n = 0; n < budget && available != 0u; ++n) {
    uint bestScore = 0u, bestBit = 0u;
    for (int i = 0; i < cells; ++i) {
      uint bit = 1u << i;
      if ((available & bit) == 0u) continue;
      uvec2 hits = evidence[i];
      uint score = 2u * max(hits.x, hits.y) + min(hits.x, hits.y) + ((previous & bit) != 0u ? 3u : 0u);
      if (score > bestScore) { bestScore = score; bestBit = bit; }
    }
    dense |= bestBit;
    available &= ~bestBit;
  }
  return uvec3(dense, color, depth);
}
