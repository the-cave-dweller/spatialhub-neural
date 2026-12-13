#pragma once
#include "near_field.h"

namespace nearfield {

// std430 layout of one completed shader dispatch. Only bands along the selected axis are read.
struct ContrastFrame {
  Mask bands, color, depth;
};
static_assert(sizeof(ContrastFrame) == 3 * sizeof(Mask));

inline int denseLimit(int cells, uint32_t uniform) {
  int limit = 0;
  while (limit < cells && fits(limit + 1, cells, uniform)) ++limit;
  return limit;
}

struct ContrastReport {
  uint64_t frame = 0;
  Axis axis = Uniform;
  int candidates = 0, added = 0, color = 0, depth = 0;
  Mask addedRows;
};

inline ContrastReport summarizeContrast(const ContrastFrame &f, Axis axis, uint64_t frame) {
  ContrastReport r;
  r.frame = frame;
  r.axis = axis;
  for (int b = 0; b < (axis == Vertical ? kCols : kRows); ++b) {
    const uint32_t candidates = f.color.row[b] | f.depth.row[b];
    uint32_t added = f.bands.row[b] & candidates;
    r.color += std::popcount(f.color.row[b]);
    r.depth += std::popcount(f.depth.row[b]);
    r.candidates += std::popcount(candidates);
    r.added += std::popcount(added);
    if (axis == Horizontal) r.addedRows.row[b] = added;
    else while (added) {
      r.addedRows.row[std::countr_zero(added)] |= 1u << b;
      added &= added - 1;
    }
  }
  return r;
}

}  // namespace nearfield
