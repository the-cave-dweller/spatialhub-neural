/* compare.h — (0.4.2) two models, or two looks, side by side on the compare line. Both modules (plugin.cpp, viewer.cpp).

   Rodolfo: «no puedo poner el modelo oficial a la izquierda y el descargado a la derecha». 0.3.0 had `compare_model`: the
   other side of the line showed that model's edit instead of the picture as it came, but both models ran over the WHOLE
   picture (13.5 ms against 6.7 at 1920x1080), and its side was fixed. Now:

     compare_model = <name>   the model on the line's other side (as before)
     compare_look = <name>    what SpatialHub calls the other side (a profile's name); said back in the status file only
     vs.<key> = <value>       the other side's own look: `preset`, `intensity`, `local_tone`, `local_structure`,
                              `skin_structure`, `style`, `grade_*`, `color_strength`, `exposure`, `auto_mask`, and `model`
                              (as `compare_model`). What it does not say is the page's own. With a look and no other model,
                              the other side is the page's model with that look
     compare_swap = 1         the two sides change places (whichever side the line's owner put the edit on)
     compare_crop = 0         both on the whole grid, as 0.3.0 did: only to measure what the crop saves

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

#include "presets.h"

namespace cmp {

/* a side's look: what the network is conditioned with and what is done to its answer, as the page's own keys say it */
struct Look {
  int preset = presets::kReference, style = 0;
  float intensity = 1.0f, localTone = 1.0f, localStructure = 1.0f, skinStructure = -1.0f;
  float gradeShadows = 0.0f, gradeContrast = 0.0f, gradeSaturation = 0.0f, gradeWarmth = 0.0f;
  float colorStrength = 1.0f, exposure = 1.0f;
  bool autoMask = true;
};

/* one key of a look (without `vs.`): true when it is one. `model` is not: the caller takes it as the compare model */
inline bool take(Look &l, const std::string &k, const std::string &v) {
  const auto number = [&](float lo, float hi) { return std::min(hi, std::max(lo, (float)std::atof(v.c_str()))); };
  if (k == "preset" && presets::strengthNamed(v) >= 0) {
    const presets::Strength &s = presets::kStrengths[presets::strengthNamed(v)];
    l.preset = presets::strengthNamed(v), l.intensity = s.intensity, l.localTone = s.localTone, l.localStructure = s.localStructure, l.skinStructure = s.skinStructure;
  } else if (k == "intensity") l.intensity = number(0.0f, 4.0f);
  else if (k == "local_tone") l.localTone = number(0.0f, 4.0f);
  else if (k == "local_structure") l.localStructure = number(0.0f, 4.0f);
  else if (k == "skin_structure") l.skinStructure = number(-1.0f, 4.0f);
  else if (k == "style" && presets::styleNamed(v) >= 0) l.style = presets::styleNamed(v);
  else if (k == "grade_shadows") l.gradeShadows = number(-1.0f, 1.0f);
  else if (k == "grade_contrast") l.gradeContrast = number(-1.0f, 1.0f);
  else if (k == "grade_saturation") l.gradeSaturation = number(-1.0f, 1.0f);
  else if (k == "grade_warmth") l.gradeWarmth = number(-1.0f, 1.0f);
  else if (k == "color_strength") l.colorStrength = number(0.0f, 1.0f);
  else if (k == "exposure") l.exposure = number(0.05f, 20.0f);
  else if (k == "auto_mask") l.autoMask = !(v == "0" || v == "no" || v == "off" || v.empty());
  else return false;
  return true;
}
using Lines = std::vector<std::pair<std::string, std::string>>;
/* the other side's look: the page's, with the `vs.` lines over it in their order */
inline Look over(Look l, const Lines &vs) {
  for (const auto &[k, v] : vs) take(l, k, v);
  return l;
}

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
