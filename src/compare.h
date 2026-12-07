/* compare.h — (0.4.2) two models side by side on the compare line. Both modules (plugin.cpp, viewer.cpp).

   Rodolfo: «no puedo poner el modelo oficial a la izquierda y el descargado a la derecha». 0.3.0 had `compare_model`: the
   other side of the line showed that model's edit instead of the picture as it came, but both models ran over the WHOLE
   picture (13.5 ms against 6.7 at 1920x1080), and its side was fixed. Now:

     compare_model = <name>   the model on the line's other side (as before)
     compare_swap = 1         the two sides change places (whichever side the line's owner put the edit on)
     compare_crop = 0         both on the whole grid, as 0.3.0 did: only to measure what the crop saves

   (0.5.9) Both sides wear the page's look, passes and grade, so that only the model differs. Rodolfo: «ambos deben tener los
   mismos efectos; también debe solo ofrecer modelos en el selector». 0.4.2's `compare_look = <name>` and `vs.<key>` lines (a
   look of its own for the other side) are read and ignored (oldLookKey), so an older SpatialHub's file does no harm.

   THE COST. Each model runs only on its side of the line, plus a margin: a crop of the network's grid, anchored at the
   picture's edge, whose width goes by eighths (each width is a graph of its own, built once and kept while it is used).
   At the middle each side is 5/8 of the grid: the two together cost about 1.25 of one model, not 2. While the line moves
   the widths stay as they were (no graph is built at every step); once it has rested for kRest they follow it. A side the
   crop does not reach yet keeps the picture as it came until then. With foveation on the crop is not used: the warped
   grid is already the cheaper one, and both models run on all of it.

   Each side has its own history (the passes' sets are the model's and the side's own), so neither model sees the other's
   answer, and a crop that moves starts its history again. */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace cmp {

/* (0.5.9) the keys 0.4.2 read for a look of the other side's own: ignored now */
inline bool oldLookKey(const std::string &k) { return k == "compare_look" || k.rfind("vs.", 0) == 0; }

/* ---- the crop ---- */
constexpr int kSteps = 8;          /* the widths go by eighths of the grid */
constexpr float kMargin = 0.04f;   /* past the line, so that the network's own edge (its mirrored padding) is never in sight */
constexpr double kRest = 0.3;      /* seconds the line must stay before the widths follow it */
constexpr double kLinger = 1.5;    /* seconds a crop's graph stays on the card once no frame uses it (a whole one: 5) */

/* the part of the grid's width a side needs (0 the left of the line, 1 the right), in eighths */
inline float spanFor(float split, int side) {
  const float need = (side ? 1.0f - split : split) + kMargin;
  return std::min(1.0f, std::max(1.0f / kSteps, std::ceil(need * kSteps - 1e-4f) / kSteps));
}
/* a crop of the grid, in its pixels: `width` from `offset`. The left side's starts at 0, the right side's ends at the edge */
struct Crop {
  uint32_t width = 0, offset = 0;
};
inline Crop cropOf(uint32_t grid, float span, int side) {
  Crop c;
  c.width = span >= 0.999f ? grid : std::min(grid, std::max(64u, (uint32_t)std::ceil((double)grid * span)));
  c.offset = side ? grid - c.width : 0;
  return c;
}
/* the two sides' spans as the line goes: kept while it moves, its own once it rests */
struct Sides {
  float span[2] = {0.0f, 0.0f};
  float split = -1.0f;
  double movedAt = -10.0;
  void update(float now, double t) {
    if (std::fabs(now - split) > 1e-4f) split = now, movedAt = t;
    for (int s = 0; s < 2; s++)
      if (span[s] <= 0.0f || t - movedAt >= kRest) span[s] = spanFor(split, s);
  }
};

}  // namespace cmp
