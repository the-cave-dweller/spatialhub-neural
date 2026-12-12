/* nr_frame.glsl — what the network's two passes around it share: the parameters, the display proxy and the exact
   float-to-half steps. The proxy and the half steps are OpenDLSS-NR's (third_party/OpenDLSS-NR/demo/shaders/nr_common.glsl,
   MIT, Copyright (c) 2026 maan), kept as they are: they are part of what the network was made to see.

   Compiled twice. As it is, for the layer's module (the game's frame at the upscaler). With SHN_VIEWER defined, for the
   viewer's module (src/viewer.cpp: a captured frame in SpatialHub's viewer), which adds, and only there: a picture that is
   display-referred already (an SDR capture is its own proxy), motion that is an optical flow in an image's last two
   channels, a history that stays where it was when there is no motion at all, and the viewer's depth map as a mask. */

layout(set = 0, binding = 0) uniform sampler2D uColor;          /* the held colour, as the game drew it (nearest) */
layout(set = 0, binding = 2, std140) uniform Params {
  /* the test pass's (shaders/test_pass.comp) */
  ivec2 size;        /* of the colour */
  ivec2 depthSize;
  int stage;
  int depthMode;
  int hasMotion;
  int debug;
  float strength;
  float split;       /* the compare line, 0..1 */
  float white;
  float side;        /* 0: the edit is left of the line · 1: right of it */
  /* the network's */
  uint fullWidth;    /* the padded field the network runs on */
  uint fullHeight;
  uint validWidth;   /* the picture inside it: the colour's size, or smaller with model_resolution */
  uint validHeight;
  uint seed;
  float autoMask;    /* > 0: the network masks skin by itself */
  float paperWhite;  /* the scene value that is display white */
  float colorStrength;
  float intensity;
  float localTone;
  float localStructure;
  float skinStructure;
  float style;       /* 0 default · 1 natural · 2 cinematic */
  uint scaled;       /* 1: valid is smaller than the colour */
  uint historyValid; /* 1: the history image holds the previous frame's answer */
  float blendScale;  /* the model's own cap on how much history is kept */
  float motionScaleX;   /* the game's stored vector times this is where the pixel was, as a part of the picture (y down) */
  float motionScaleY;
  float gradeShadows;    /* the grade after the style's, each -1..1 and 0 for none (nr_post.comp) */
  float gradeContrast;
  float gradeSaturation;
  float gradeWarmth;
#ifdef SHN_VIEWER
  float motionLanes;       /* 0: the vector is the motion image's first two channels · 1: its last two (Weft's flow) */
  float displayReferred;   /* 1: the colour is display code values already (an SDR capture): it is its own proxy */
  float farMask;           /* > 0: what the depth map says is farther than this (0 the far plane, 1 the nearest) is left as it came */
  float farSoft;           /* the width of that edge, in the same units */
  float hasDepth;          /* 1: the depth map is this picture's */
  float stillHistory;      /* 1: no motion is known and the history is read where the pixel is */
#endif
  /* (0.3.0) both modules */
  uint keepOther;    /* 1: nr_post.comp leaves the other side of the compare line as the out image has it (a second model is there) */
  float cacheLow;    /* the edit cache (nr_cache.comp): a carried edit is kept whole where the previous proxy, carried, is this */
  float cacheHigh;   /* close to the new one, and dropped where it is this far (display code values) */
  uint cacheSlot;    /* where the cache pass counts the pixels it dropped and the ones it saw */
  /* (0.4.2) two models compared (src/compare.h): the network runs on a crop of its grid, from cropLo for cropSpan of its
     width (both in parts of the whole grid). 0 and 1: all of it */
  float cropLo;
  float cropSpan;
  /* (0.4.0) foveation (src/fovea.h): the network's grid warped per axis, this frame's and the previous frame's */
  uint fovOn;
  float fovRatio;    /* the contour's density */
  uint fovOverlay;   /* 1: nr_post.comp tints the zones */
  uint fovPrevOn;
  float fovCx, fovCy, fovAx, fovAy, fovTx, fovTy, fovBx, fovBy;
  float fovPrevCx, fovPrevCy, fovPrevAx, fovPrevAy, fovPrevTx, fovPrevTy, fovPrevBx, fovPrevBy;
  /* (0.4.1) faces (src/fovea.h, «faces»): a column of three tiles right of the warp's grid, each a crop around a face.
     Per tile: the crop (centre, half size), the face's box, how much shows, and the crop its history was written with */
  uint faceSlots;      /* 0: no tiles, the whole field is the grid */
  uint faceMainWidth;
  uint faceTileX;
  uint faceTileWidth;
  uint faceTileHeight;
  float faceGutter;
  float face0Rx, face0Ry, face0Rw, face0Rh, face0Bx, face0By, face0Bw, face0Bh, face0Alpha, face0PrevOn, face0Px, face0Py, face0Pw, face0Ph;
  float face1Rx, face1Ry, face1Rw, face1Rh, face1Bx, face1By, face1Bw, face1Bh, face1Alpha, face1PrevOn, face1Px, face1Py, face1Pw, face1Ph;
  float face2Rx, face2Ry, face2Rw, face2Rh, face2Bx, face2By, face2Bw, face2Bh, face2Alpha, face2PrevOn, face2Px, face2Py, face2Pw, face2Ph;
  /* (0.5.0) the offload to the other card (src/remote.h, docs/DESIGN.md section 20). All in 32-bit words of the shared ring:
     this hold's number and its slot, how many holds old an answer may be when it is put on, the ring's slots, where the
     inputs and the answers start and how far apart their slots are, where the answers' heads are, and the stride of the
     proxies kept on this card for the answers to land on */
  uint remoteSeq;
  uint remoteSlot;
  uint remoteLag;
  uint remoteRing;
  uint remoteInput;
  uint remoteInputStride;
  uint remoteResult;
  uint remoteResultStride;
  uint remoteResultHeads;
  uint remoteProxyStride;
  uint guided;       /* (0.5.11) Ray Reconstruction's input: 1 the history stays where the pixel is (no game vectors), 2 the edit
                        goes on as a gain kept in the history's fourth channel (nr_blend.comp, nr_post.comp; 0.5.29) */
  float retainPassInput;
#ifdef SHN_VIEWER
  uvec4 nearRows[8];
  uvec4 prevNearRows[8];
#ifdef SHN_CONTRAST
  uint contrastLimit;
#endif
#endif
} p;
layout(set = 0, binding = 4) uniform sampler2D uMotion;         /* the game's motion vectors, at the colour's size (nearest) */
#ifdef SHN_OFFLOAD
/* (0.5.0) the offload's choice for this hold (shaders/nr_choose.comp writes it, on the card that shows the frame): whether an
   answer of the other card lands now, and the warp and the history the carried edit is read with. Host-visible: the module
   reads its counts once a second */
layout(std430, set = 0, binding = 16) buffer OffloadState {
  uint applied;        /* the newest hold whose answer has landed */
  uint fresh;          /* 1: an answer lands in this hold */
  uint landedSeq;      /* which hold's */
  uint landedSlot;
  uint prevOn;         /* the warp the history read now was written with (the landed answer's hold's, or the last hold's) */
  float prev[8];
  uint historyValid;
  uint lagCounts[6];   /* holds by the age of what landed: 0 none, 1..4 holds old, 5 older (not used) */
  uint pad[2];
  float zones[8 * 9];  /* per ring slot: that hold's warp (on, cx, cy, ax, ay, tx, ty, bx, by) */
} st;
#define FOV_PREV_ON st.prevOn
#define FOV_PREV_CX st.prev[0]
#define FOV_PREV_CY st.prev[1]
#define FOV_PREV_AX st.prev[2]
#define FOV_PREV_AY st.prev[3]
#define FOV_PREV_TX st.prev[4]
#define FOV_PREV_TY st.prev[5]
#define FOV_PREV_BX st.prev[6]
#define FOV_PREV_BY st.prev[7]
#define HISTORY_VALID st.historyValid
#else
#define FOV_PREV_ON p.fovPrevOn
#define FOV_PREV_CX p.fovPrevCx
#define FOV_PREV_CY p.fovPrevCy
#define FOV_PREV_AX p.fovPrevAx
#define FOV_PREV_AY p.fovPrevAy
#define FOV_PREV_TX p.fovPrevTx
#define FOV_PREV_TY p.fovPrevTy
#define FOV_PREV_BX p.fovPrevBx
#define FOV_PREV_BY p.fovPrevBy
#define HISTORY_VALID p.historyValid
#endif
#ifdef SHN_REMOTE
/* (0.5.0) on the OTHER card: what the card that shows the frame sent, three words a pixel of the network's field
   (shaders/nr_send.comp): the display proxy as halves, and the previous answer carried to here (its red below zero: none) */
layout(std430, set = 0, binding = 14) readonly buffer Sent { uint sent[]; };
#endif
layout(set = 0, binding = 6) uniform sampler2D uColorLinear;    /* the same image through a linear sampler */
layout(set = 0, binding = 7) uniform sampler2D uHistory;        /* the network's answers kept from frame to frame, at its own size (linear) */
#ifdef SHN_VIEWER
layout(set = 0, binding = 9) uniform sampler2D uDepth;          /* the viewer's depth map: its first channel is how near (linear) */
#endif

/* float -> half round trips at the bit level: NVIDIA's GLSL compiler elides float(float16_t(x)) */
float roundF16(float value) {
  uint bits = floatBitsToUint(value);
  uint sign = bits & 0x80000000u;
  uint magnitude = bits & 0x7fffffffu;
  if (magnitude >= 0x7f800000u) return value;
  if (magnitude >= 0x477ff000u) return uintBitsToFloat(sign | 0x7f800000u);
  if (magnitude < 0x38800000u) {
    float scaled = roundEven(uintBitsToFloat(magnitude) * 16777216.0);
    return uintBitsToFloat(sign) + uintBitsToFloat(sign | floatBitsToUint(scaled * 0.000000059604644775390625));
  }
  uint lsb = (magnitude >> 13u) & 1u;
  uint rounded = (magnitude + 0xfffu + lsb) & ~0x1fffu;
  return uintBitsToFloat(sign | rounded);
}

/* truncation (toward zero) to the half grid */
float truncateHalf(float value) {
  uint bits = floatBitsToUint(value);
  uint signBit = (bits >> 16u) & 0x8000u;
  uint exponent = (bits >> 23u) & 0xffu;
  uint mantissa = bits & 0x7fffffu;
  uint halfBits;
  if (exponent == 0xffu) {
    halfBits = signBit | (mantissa != 0u ? 0x7e00u : 0x7c00u);
  } else {
    int halfExponent = int(exponent) - 112;
    if (halfExponent >= 31) halfBits = signBit | 0x7c00u;
    else if (halfExponent <= 0) {
      if (halfExponent < -10) halfBits = signBit;
      else halfBits = signBit | ((mantissa | 0x800000u) >> uint(14 - halfExponent));
    } else halfBits = signBit | (uint(halfExponent) << 10u) | (mantissa >> 13u);
  }
  return unpackHalf2x16(halfBits).x;
}

float finiteNonnegative(float value) { return (value == value && abs(value) <= 65504.0) ? max(value, 0.0) : 0.0; }
vec3 finiteNonnegative3(vec3 v) { return vec3(finiteNonnegative(v.r), finiteNonnegative(v.g), finiteNonnegative(v.b)); }

float srgbEncode(float value) {
  float bounded = clamp(value, 0.0, 1.0);
  return bounded <= 0.0031308 ? 12.92 * bounded : 1.055 * pow(bounded, 1.0 / 2.4) - 0.055;
}
float srgbDecode(float value) {
  float bounded = clamp(value, 0.0, 1.0);
  return bounded <= 0.04045 ? bounded / 12.92 : pow((bounded + 0.055) / 1.055, 2.4);
}

/* the display proxy: paper-white relative scene value with a soft shoulder, sRGB encoded, on the half grid */
float proxyComponent(float scene, float paperWhite) {
#ifdef SHN_VIEWER
  /* a captured SDR frame is what the screen shows: no exposure, no shoulder and no curve to put on it */
  if (p.displayReferred > 0.5) return roundF16(clamp(scene, 0.0, 1.0));
#endif
  float value = scene / max(paperWhite, 0.05);
  if (value > 0.75) value = 0.75 + 0.25 * (1.0 - exp(-5.770780 * (value - 0.75)));
  return roundF16(srgbEncode(value));
}
vec3 proxyOf(vec3 scene) { return vec3(proxyComponent(scene.r, p.paperWhite), proxyComponent(scene.g, p.paperWhite), proxyComponent(scene.b, p.paperWhite)); }

/* ---- (0.4.0) foveation: the warp between the network's grid and the picture, per axis (src/fovea.h says what it is) ----
   An axis is its centre c, the full zone's half width a, the fall-off's width t and the contour's outer half width b, all
   in parts of the axis; r is the contour's density. The grid is the density's integral over [c - b, c + b] (cut at the
   picture's edges), scaled to 0..1 */
float fovIntegral(float x, float a, float t, float r) {
  if (x <= a) return x;
  float u = t > 1e-6 ? min((x - a) / t, 1.0) : 1.0;
  return a + r * (x - a) + (1.0 - r) * t * (u - u * u * u + 0.5 * u * u * u * u);
}
float fovSigned(float s, float c, float a, float t, float r) {
  float d = s - c;
  return d < 0.0 ? -fovIntegral(-d, a, t, r) : fovIntegral(d, a, t, r);
}
/* picture → grid: closed form */
float fovToGrid(float s, float c, float a, float t, float b, float r) {
  float lo = fovSigned(max(0.0, c - b), c, a, t, r), hi = fovSigned(min(1.0, c + b), c, a, t, r);
  return (fovSigned(s, c, a, t, r) - lo) / max(hi - lo, 1e-6);
}
/* grid → picture: closed form on the full zone and the contour's plateau, four Newton steps on the fall-off */
float fovToPicture(float g, float c, float a, float t, float b, float r) {
  float lo = fovSigned(max(0.0, c - b), c, a, t, r), hi = fovSigned(min(1.0, c + b), c, a, t, r);
  float target = lo + g * (hi - lo);
  float y = abs(target), x;
  float plateau = fovIntegral(a + t, a, t, r);
  if (y <= a) x = y;
  else if (y >= plateau) x = a + t + (y - plateau) / r;
  else {
    x = a + (y - a) * 2.0 / (1.0 + r);
    for (int k = 0; k < 4; k++) {
      float u = clamp((x - a) / t, 0.0, 1.0);
      float density = r + (1.0 - r) * (1.0 - u * u * (3.0 - 2.0 * u));
      x = clamp(x - (fovIntegral(x, a, t, r) - y) / density, a, a + t);
    }
  }
  return c + (target < 0.0 ? -x : x);
}
/* (0.4.2) the compare's crop: from the network's grid (0..1 of the crop) to the whole grid, and back */
float cropSpan() { return p.cropSpan > 0.0 ? p.cropSpan : 1.0; }
float cropToWhole(float g) { return p.cropLo + g * cropSpan(); }
float wholeToCrop(float g) { return (g - p.cropLo) / cropSpan(); }
#ifdef SHN_VIEWER
#include "nr_near.glsl"
#endif
/* a point of the grid (0..1) in the picture, this frame */
vec2 gridToPicture(vec2 g) {
  g.x = cropToWhole(g.x);
  if (p.fovOn == 0u) return g;
#ifdef SHN_VIEWER
  if (p.fovOn >= 2u) return nearToPicture(g);
#endif
  return vec2(fovToPicture(g.x, p.fovCx, p.fovAx, p.fovTx, p.fovBx, p.fovRatio), fovToPicture(g.y, p.fovCy, p.fovAy, p.fovTy, p.fovBy, p.fovRatio));
}
/* a point of the picture on this frame's grid */
vec2 pictureToGrid(vec2 s) {
  if (p.fovOn == 0u) return vec2(wholeToCrop(s.x), s.y);
#ifdef SHN_VIEWER
  if (p.fovOn >= 2u) return nearToGrid(s, false);
#endif
  return vec2(wholeToCrop(fovToGrid(s.x, p.fovCx, p.fovAx, p.fovTx, p.fovBx, p.fovRatio)), fovToGrid(s.y, p.fovCy, p.fovAy, p.fovTy, p.fovBy, p.fovRatio));
}
/* a point of the picture on the PREVIOUS frame's grid: the history stays good when the centre moves. Off the previous grid
   (where the network did not run then) it falls outside 0..1, and hasHistory says no */
vec2 pictureToPreviousGrid(vec2 s) {
  /* (0.4.2) the crop the history was written with is this frame's (a crop that moves starts its history again) */
  if (FOV_PREV_ON == 0u) return vec2(wholeToCrop(s.x), s.y);
#ifdef SHN_VIEWER
  if (FOV_PREV_ON >= 2u) return nearToGrid(s, true);
#endif
  vec2 g = vec2(fovToGrid(s.x, FOV_PREV_CX, FOV_PREV_AX, FOV_PREV_TX, FOV_PREV_BX, p.fovRatio),
                fovToGrid(s.y, FOV_PREV_CY, FOV_PREV_AY, FOV_PREV_TY, FOV_PREV_BY, p.fovRatio));
  if (abs(s.x - FOV_PREV_CX) > FOV_PREV_BX || abs(s.y - FOV_PREV_CY) > FOV_PREV_BY) return vec2(-1.0);
  return vec2(wholeToCrop(g.x), g.y);
}
/* how much of the network's edit a pixel of the picture keeps: 1 in the full zone, then down to 0 at the contour's outer edge
   across the whole contour (at least 8 % of the axis: 16 % of a 16:9 screen's width at the medium size), by a quintic step whose slope and curvature
   are both zero at its ends. Rodolfo: «el borde no debe tener un corte tan seco, sería muy notorio». The edit's strength, not
   only the grid's density, fades: no line, no step of tone or sharpness, and nothing that crawls as the area moves (the
   fade moves with the centre, smoothly, as the warp does) */
float fovSmoother(float e0, float e1, float x) {
  float t = clamp((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0);
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}
float fovKeep(vec2 s) {
  /* (0.4.2) past the compare's crop the network did not run either (only while the line moves: the crop then follows it) */
  if (cropSpan() < 1.0) {
    float g = pictureToGrid(s).x;
    if (g < 0.0 || g > 1.0) return 0.0;
  }
  if (p.fovOn == 0u) return 1.0;
#ifdef SHN_VIEWER
  if (p.fovOn >= 2u) return 1.0;  // density changes, the edit covers the whole picture
#endif
  vec2 b = vec2(p.fovBx, p.fovBy), start = min(vec2(p.fovAx, p.fovAy), b - vec2(0.08));
  vec2 d = abs(s - vec2(p.fovCx, p.fovCy));
  return (1.0 - fovSmoother(start.x, b.x, d.x)) * (1.0 - fovSmoother(start.y, b.y, d.y));
}

/* ---- (0.4.1) the faces' tiles ---- */
vec4 faceRect(int k) { return k == 0 ? vec4(p.face0Rx, p.face0Ry, p.face0Rw, p.face0Rh) : k == 1 ? vec4(p.face1Rx, p.face1Ry, p.face1Rw, p.face1Rh) : vec4(p.face2Rx, p.face2Ry, p.face2Rw, p.face2Rh); }
vec4 faceBox(int k) { return k == 0 ? vec4(p.face0Bx, p.face0By, p.face0Bw, p.face0Bh) : k == 1 ? vec4(p.face1Bx, p.face1By, p.face1Bw, p.face1Bh) : vec4(p.face2Bx, p.face2By, p.face2Bw, p.face2Bh); }
vec4 facePrev(int k) { return k == 0 ? vec4(p.face0Px, p.face0Py, p.face0Pw, p.face0Ph) : k == 1 ? vec4(p.face1Px, p.face1Py, p.face1Pw, p.face1Ph) : vec4(p.face2Px, p.face2Py, p.face2Pw, p.face2Ph); }
float faceAlpha(int k) { return k == 0 ? p.face0Alpha : k == 1 ? p.face1Alpha : p.face2Alpha; }
bool facePrevOn(int k) { return (k == 0 ? p.face0PrevOn : k == 1 ? p.face1PrevOn : p.face2PrevOn) > 0.5; }
/* the field's regions: -1 the warp's grid (all of it without faces), -2 the gutter, 0..2 a tile */
int regionOf(ivec2 q) {
  if (p.faceSlots == 0u || q.x < int(p.faceMainWidth)) return -1;
  if (q.x < int(p.faceTileX)) return -2;
  return min(q.y / int(p.faceTileHeight), int(p.faceSlots) - 1);
}
/* a region's pixels: lo.xy, hi.zw (what the history's taps stay inside) */
vec4 regionBounds(int r) {
  if (p.faceSlots == 0u) return vec4(0.0, 0.0, float(p.validWidth), float(p.validHeight));
  if (r == -1) return vec4(0.0, 0.0, float(p.faceMainWidth), float(p.validHeight));
  if (r == -2) return vec4(float(p.faceMainWidth), 0.0, float(p.faceTileX), float(p.validHeight));
  return vec4(float(p.faceTileX), float(r * int(p.faceTileHeight)), float(p.faceTileX + p.faceTileWidth), float((r + 1) * int(p.faceTileHeight)));
}
/* the warp's grid in the field: its own size */
vec2 gridSize() { return vec2(p.faceSlots == 0u ? p.validWidth : p.faceMainWidth, p.validHeight); }
/* a tile's point (0..1) in the picture, and back */
vec2 tileToPicture(int k, vec2 t) { vec4 r = faceRect(k); return r.xy + (t * 2.0 - 1.0) * r.zw; }
/* a pixel of the field in the picture: the warp's grid, its mirror in the gutter, or a tile's crop */
vec2 fieldToPicture(ivec2 q) {
  int r = regionOf(q);
  if (r == -1) return gridToPicture((vec2(q) + 0.5) / gridSize());
  if (r == -2) return gridToPicture((vec2(2 * int(p.faceMainWidth) - q.x - 1, q.y) + 0.5) / gridSize());
  vec2 t = (vec2(q.x - int(p.faceTileX), q.y - r * int(p.faceTileHeight)) + 0.5) / vec2(p.faceTileWidth, p.faceTileHeight);
  return tileToPicture(r, t);
}
/* how much of a tile's edit a pixel of the picture takes: 1 in the face's box, down to 0 at the tile's context edge by the
   same quintic step as the area's, times how much the face shows */
float faceWeight(vec2 s, int k) {
  float alpha = faceAlpha(k);
  if (alpha <= 0.0) return 0.0;
  vec4 b = faceBox(k), r = faceRect(k);
  vec2 inner = r.zw * (1.0 - 2.0 * p.faceGutter);
  vec2 d = abs(s - b.xy), e = abs(s - r.xy);
  if (any(greaterThanEqual(e, inner))) return 0.0;
  /* the fade runs from the box's edge out to the tile's inner edge, measured from the box's centre */
  vec2 reach = max(inner - abs(b.xy - r.xy), b.zw + vec2(1e-4));
  float wx = 1.0 - fovSmoother(b.z, reach.x, d.x), wy = 1.0 - fovSmoother(b.w, reach.y, d.y);
  return alpha * wx * wy;
}

/* the scene at a pixel of the network's valid picture: the colour's own pixel, or the linear sample that makes it smaller
   (and, with foveation, the sample where the warp puts that grid pixel) */
vec3 sceneAt(ivec2 q) {
  vec3 raw = p.scaled != 0u ? textureLod(uColorLinear, fieldToPicture(q), 0.0).rgb : texelFetch(uColor, q, 0).rgb;
  return finiteNonnegative3(raw);
}

/* ---- the history: the previous frame's answer, where this pixel was then ----
   After OpenDLSS-NR's demo/shaders/nr_common.glsl. The game's vectors are not unpacked there but here: stored value times
   motionScale is the step from this pixel to its place in the previous frame, in parts of the picture. A pixel whose
   previous place is off the picture has no history. The camera's jitter is not known from here, so the sample is off by a
   part of a pixel: the five-tap filter and the network's own blend weight live with that. */
/* (0.4.1) the region the pixel whose history is being read is in: the history's taps stay inside it */
vec4 gRegion;
/* a point of the picture in the PREVIOUS frame's field, for a pixel of region r (outside 0..1: no history) */
vec2 pictureToPreviousField(vec2 s, int r) {
  if (r == -1) {
    vec2 g = pictureToPreviousGrid(s);
    if (p.faceSlots == 0u || g.x < 0.0) return g;
    return vec2(g.x * float(p.faceMainWidth) / float(p.validWidth), g.y);
  }
  if (r == -2 || !facePrevOn(r)) return vec2(-1.0);
  vec4 b = facePrev(r);
  vec2 t = (s - b.xy) / (2.0 * b.zw) + 0.5;
  if (any(lessThan(t, vec2(0.0))) || any(greaterThanEqual(t, vec2(1.0)))) return vec2(-1.0);
  return (vec2(float(p.faceTileX), float(r * int(p.faceTileHeight))) + t * vec2(p.faceTileWidth, p.faceTileHeight)) / vec2(p.validWidth, p.validHeight);
}
vec2 previousUv(ivec2 q) {
  /* (0.4.0) with foveation: the grid pixel's place in the picture by this frame's warp, the motion read there, and the place
     it was on the previous frame's grid by that frame's warp. Without it both warps are the identity. (0.4.1) A tile's pixel
     goes by its crop, this frame's and the previous one's */
  int r = regionOf(q);
  gRegion = regionBounds(r);
  vec2 uv = fieldToPicture(q);
#ifdef SHN_VIEWER
  if (p.stillHistory > 0.5) return pictureToPreviousField(uv, r);
  vec4 lanes = textureLod(uMotion, uv, 0.0);
  vec2 stored = p.motionLanes > 0.5 ? lanes.ba : lanes.rg;
#else
  if ((p.guided & 1u) != 0u) return pictureToPreviousField(uv, r);
  vec2 stored = textureLod(uMotion, uv, 0.0).rg;
#endif
  if (stored.x != stored.x || stored.y != stored.y || abs(stored.x) > 60000.0 || abs(stored.y) > 60000.0) return vec2(-1.0);
  return pictureToPreviousField(uv + stored * vec2(p.motionScaleX, p.motionScaleY), r);
}
bool hasHistory(vec2 uv) { return HISTORY_VALID != 0u && all(greaterThanEqual(uv, vec2(0.0))) && all(lessThan(uv, vec2(1.0))); }
/* five-tap Catmull-Rom (the four axis taps and the centre, with the bilinear-weight trick): a box or bilinear filter here
   softens the picture frame over frame, because the history goes back into the network */
vec3 historySample(vec2 uv) {
  vec2 valid = vec2(p.validWidth, p.validHeight);
  vec2 position = uv * valid;
  vec2 base = floor(position - 0.5) + 0.5;
  vec2 f = clamp(position - base, vec2(0.0), vec2(1.0));
  vec2 square = f * f;
  vec2 cube = f * square;
  vec2 w0 = fma(f + cube, vec2(-0.5), square);
  vec2 w1 = (cube * 1.5 - square * 2.5) + 1.0;
  vec2 w3 = (cube - square) * 0.5;
  vec2 w2 = ((1.0 - w0) - w1) - w3;
  vec2 middle = w1 + w2;
  vec2 lo = gRegion.xy + 0.5, hi = gRegion.zw - 0.5;   /* (0.4.1) inside the pixel's own region */
  vec2 low = clamp(base - 1.0, lo, hi) / valid;
  vec2 center = clamp(base + w2 / middle, lo, hi) / valid;
  vec2 high = clamp(base + 2.0, lo, hi) / valid;
  vec3 left = textureLod(uHistory, vec2(low.x, center.y), 0.0).rgb;
  vec3 top = textureLod(uHistory, vec2(center.x, low.y), 0.0).rgb;
  vec3 mid = textureLod(uHistory, center, 0.0).rgb;
  vec3 bottom = textureLod(uHistory, vec2(center.x, high.y), 0.0).rgb;
  vec3 right = textureLod(uHistory, vec2(high.x, center.y), 0.0).rgb;
  float a = w0.x * middle.y;
  float b = w0.y * middle.x;
  float c = middle.x * middle.y;
  float d = w3.y * middle.x;
  float e = w3.x * middle.y;
  vec3 value = fma(left, vec3(a), top * b);
  value = fma(mid, vec3(c), value);
  value = fma(bottom, vec3(d), value);
  value = fma(right, vec3(e), value);
  return clamp(value * (1.0 / (e + (d + (c + (a + b))))), vec3(0.0), vec3(1.0));
}

/* ---- (0.5.0) what the two passes around the network read, on either card ----
   On the card that shows the frame: the proxy of the held colour, and the previous answer where this pixel was. On the
   other card (SHN_REMOTE) both come in what was sent: the card that shows the frame carried the answer along its motion
   already (shaders/nr_send.comp). The same values either way, but for the history's filter (a half there, a float here) */
#ifdef SHN_REMOTE
vec3 proxyAtField(ivec2 q) {
  uint at = (uint(q.y) * p.validWidth + uint(q.x)) * 3u;
  vec2 rg = unpackHalf2x16(sent[at]), bh = unpackHalf2x16(sent[at + 1u]);
  return vec3(rg, bh.x);
}
bool historyAtField(ivec2 q, out vec3 h) {
  uint at = (uint(q.y) * p.validWidth + uint(q.x)) * 3u;
  vec2 bh = unpackHalf2x16(sent[at + 1u]), gb = unpackHalf2x16(sent[at + 2u]);
  h = vec3(bh.y, gb);
  return p.historyValid != 0u && bh.y >= 0.0;
}
#else
vec3 proxyAtField(ivec2 q) { return proxyOf(sceneAt(q)); }
bool historyAtField(ivec2 q, out vec3 h) {
  vec2 was = previousUv(q);
  h = vec3(0.0);
  if (!hasHistory(was)) return false;
  h = historySample(was);
  return true;
}
#endif

/* the edit the other card sends back, one word a pixel: answer minus proxy, -1..1, eleven bits for red and green and ten for
   blue (steps of 0.001 and 0.002 of the code range, a quarter of an 8-bit step and less) */
uint packEdit(vec3 e) {
  e = clamp(e * 0.5 + 0.5, vec3(0.0), vec3(1.0));
  return uint(round(e.r * 2047.0)) | (uint(round(e.g * 2047.0)) << 11u) | (uint(round(e.b * 1023.0)) << 22u);
}
vec3 unpackEdit(uint v) {
  return vec3(float(v & 2047u) / 2047.0, float((v >> 11u) & 2047u) / 2047.0, float(v >> 22u) / 1023.0) * 2.0 - 1.0;
}
