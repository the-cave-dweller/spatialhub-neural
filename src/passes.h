/* passes.h — (0.4.7) where each pass runs when the foveation is on, in both modules (plugin.cpp, viewer.cpp).

   Rodolfo (6 Dec 2026): «se ve muy clara el área que se aplica cuando se excede 1», «se nota también mucho el movimiento del
   modelo en el área, cuando está así», and then «que a cada pase se le pueda decir si es completo o por área».

   Before 0.4.7 every pass ran on the first one's area and faded over its narrow contour (8 % of the axis at least), so with
   two or three passes the area's edge took two or three edits at once. MEASURED (docs/DESIGN.md 19; a 4K video frame moving
   4 px a frame, the RTX 5080, «Intenso» at half the size, three passes): the largest step between neighbouring 2.5 % columns
   of the edit's strength 3.18 of 255 (one pass: 1.17), of its tone 3.32 (1.22), and of the frame to frame change 0.556
   (0.238): inside the area the picture moved 0.95 a frame, right outside it nothing.

   Each pass now says where it runs (`passN_coverage`):
   - `area` (the default): the first pass on the foveation's area, as before. A later pass on the WIDE area
     (fovea::wideZone): the same centre and full zone, so it follows the same head or motion, and from there its density
     falls to `passes_density` and its edit fades by the same quintic step all the way to the picture's farther edge. Its
     added edit has no edge of its own anywhere in the picture. MEASURED the same way: steps 1.32, 1.33 and 0.114, as one
     pass (or better: the frame to frame change now fades out over the screen instead of stopping at the area's edge).
   - `whole`: the whole picture at the pass's size, as without foveation.
   Without foveation every pass is whole.

   Tried and left out (MEASURED, same section): a temporal blend of a later pass's own last answer held inside its
   neighbours' range (a TAA clamp): the change inside the area went from 0.75 to 0.74, and the clamp drew bands of change
   on the low-density part of the grid (steps up to 0.70); the network's noise lanes turned off for the later passes: 0.75
   to 0.71. `passes_area = shared` puts the later passes on the first one's area again, to measure. */
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>

namespace passes {

constexpr int kMax = 3;

struct Options {
  bool area[kMax] = {true, true, true};   /* `passN_coverage`: area (default) or whole */
  bool wide = true;                       /* `passes_area`: wide (default) or shared (to measure) */
  float density = 0.4f;                   /* `passes_density`, 0.25..0.9: the wide area's grid density at its thinnest */
};

inline bool parse(const std::string &k, const std::string &v, Options &o) {
  if (k.size() == 14 && k.compare(0, 4, "pass") == 0 && k[4] >= '1' && k[4] <= '3' && k.compare(5, 9, "_coverage") == 0) o.area[k[4] - '1'] = v != "whole";
  else if (k == "passes_area") o.wide = v != "shared";
  else if (k == "passes_density") o.density = std::min(0.9f, std::max(0.25f, (float)std::atof(v.c_str())));
  else return false;
  return true;
}

}  // namespace passes
