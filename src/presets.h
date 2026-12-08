/* presets.h — the model's strength presets and styles, by the names Neural Forge gives them, so that a game can be
   compared with one and with the other at the same settings. Numbers and meanings are in docs/DESIGN.md, section 9.

   A strength preset is four of the network's conditioning values at once (third_party/OpenDLSS-NR, docs/network.md:
   lane 11 is the local tone, lanes 12 to 14 the structure, the skin and the auto mask) and the intensity, which is how
   much of the network's change is blended back over the picture after it. A style is the network's lane 10 and, for
   Natural and Cinematic, a small grade after the network (OpenDLSS-NR's `nrStyle`): exposure, contrast and saturation
   offsets scaled by the local tone.

   Milestone 1 has no network: the values are read, kept and logged, and only the intensity acts (as the test pass's
   strength, up to 1).

   Two things are NOT here. The grade of our own after the style's (`grade_shadows`, `grade_contrast`,
   `grade_saturation`, `grade_warmth`: shaders/nr_post.comp, nrGrade) has no table: its four values are settings. And
   the looks that come with the plugin (the .conf files in profiles/: SpatialHub, Fiel, Luz cálida, Intenso, Rendimiento) are files
   of settings with every value said, which SpatialHub lists as profiles; they start from a strength preset of this
   table and say their own values after it. What each was measured to do is in docs/DESIGN.md, section 15. */
#pragma once

#include <string>

namespace presets {

struct Strength {
  const char *name;
  float intensity;        /* 0..4; NVIDIA's own runtime stops at 1 */
  float localTone;        /* the network's lane 11, and the scale of the style's grade */
  float localStructure;
  float skinStructure;    /* below 0: the skin follows the local structure */
};
/* Neural Forge's table (its user guide, «Strength presets»). Reference is NVIDIA's own defaults for the network */
inline constexpr Strength kStrengths[] = {{"light", 0.45f, 0.55f, 0.25f, 0.15f},
                                          {"moderate", 0.70f, 0.80f, 0.55f, 0.40f},
                                          {"reference", 1.00f, 1.00f, 1.00f, -1.0f},
                                          {"overdrive", 1.30f, 1.25f, 1.45f, 1.20f},
                                          {"remix", 1.00f, 0.30f, 0.70f, 0.50f}};
inline constexpr int kReference = 2;
inline constexpr int kRemix = 4;     /* (0.5.11) the factory look's */
inline constexpr int kNatural = 1;   /* the style's index */

struct Style {
  const char *name;
  float lane;             /* what the network's lane 10 gets: the style's number over 128 */
  /* the grade after the network, each times the local tone clamped to 0..1 (OpenDLSS-NR, demo/shaders/nr_composite.comp) */
  float exposure;         /* stops */
  float contrast;         /* a blend towards a smoothstep curve, -1..1 */
  float saturation;       /* added to the HSL saturation's multiplier */
};
inline constexpr Style kStyles[] = {{"default", 0.0f / 128.0f, 0.0f, 0.0f, 0.0f},
                                    {"natural", 1.0f / 128.0f, -0.10f, -0.25f, -0.10f},
                                    {"cinematic", 2.0f / 128.0f, 0.0f, 0.0f, -0.15f}};

/* -1: no such name. «overkill» is read as overdrive: Neural Forge has no preset of that name, and Overdrive is its
   strongest */
inline int strengthNamed(const std::string &v) {
  if (v == "overkill") return 3;
  for (int i = 0; i < 5; i++)
    if (v == kStrengths[i].name) return i;
  return -1;
}
inline int styleNamed(const std::string &v) {
  for (int i = 0; i < 3; i++)
    if (v == kStyles[i].name) return i;
  return -1;
}

}  // namespace presets
