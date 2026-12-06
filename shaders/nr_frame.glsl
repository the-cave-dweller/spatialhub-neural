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
} p;
layout(set = 0, binding = 4) uniform sampler2D uMotion;         /* the game's motion vectors, at the colour's size (nearest) */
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
/* a point of the grid (0..1) in the picture, this frame */
vec2 gridToPicture(vec2 g) {
  g.x = cropToWhole(g.x);
  if (p.fovOn == 0u) return g;
  return vec2(fovToPicture(g.x, p.fovCx, p.fovAx, p.fovTx, p.fovBx, p.fovRatio), fovToPicture(g.y, p.fovCy, p.fovAy, p.fovTy, p.fovBy, p.fovRatio));
}
/* a point of the picture on this frame's grid */
vec2 pictureToGrid(vec2 s) {
  if (p.fovOn == 0u) return vec2(wholeToCrop(s.x), s.y);
  return vec2(wholeToCrop(fovToGrid(s.x, p.fovCx, p.fovAx, p.fovTx, p.fovBx, p.fovRatio)), fovToGrid(s.y, p.fovCy, p.fovAy, p.fovTy, p.fovBy, p.fovRatio));
}
/* a point of the picture on the PREVIOUS frame's grid: the history stays good when the centre moves. Off the previous grid
   (where the network did not run then) it falls outside 0..1, and hasHistory says no */
vec2 pictureToPreviousGrid(vec2 s) {
  /* (0.4.2) the crop the history was written with is this frame's (a crop that moves starts its history again) */
  if (p.fovPrevOn == 0u) return vec2(wholeToCrop(s.x), s.y);
  vec2 g = vec2(fovToGrid(s.x, p.fovPrevCx, p.fovPrevAx, p.fovPrevTx, p.fovPrevBx, p.fovRatio),
                fovToGrid(s.y, p.fovPrevCy, p.fovPrevAy, p.fovPrevTy, p.fovPrevBy, p.fovRatio));
  if (abs(s.x - p.fovPrevCx) > p.fovPrevBx || abs(s.y - p.fovPrevCy) > p.fovPrevBy) return vec2(-1.0);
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
  vec2 b = vec2(p.fovBx, p.fovBy), start = min(vec2(p.fovAx, p.fovAy), b - vec2(0.08));
  vec2 d = abs(s - vec2(p.fovCx, p.fovCy));
  return (1.0 - fovSmoother(start.x, b.x, d.x)) * (1.0 - fovSmoother(start.y, b.y, d.y));
}

/* the scene at a pixel of the network's valid picture: the colour's own pixel, or the linear sample that makes it smaller
   (and, with foveation, the sample where the warp puts that grid pixel) */
vec3 sceneAt(ivec2 q) {
  vec3 raw = p.scaled != 0u ? textureLod(uColorLinear, gridToPicture((vec2(q) + 0.5) / vec2(p.validWidth, p.validHeight)), 0.0).rgb : texelFetch(uColor, q, 0).rgb;
  return finiteNonnegative3(raw);
}

/* ---- the history: the previous frame's answer, where this pixel was then ----
   After OpenDLSS-NR's demo/shaders/nr_common.glsl. The game's vectors are not unpacked there but here: stored value times
   motionScale is the step from this pixel to its place in the previous frame, in parts of the picture. A pixel whose
   previous place is off the picture has no history. The camera's jitter is not known from here, so the sample is off by a
   part of a pixel: the five-tap filter and the network's own blend weight live with that. */
vec2 previousUv(ivec2 q) {
  /* (0.4.0) with foveation: the grid pixel's place in the picture by this frame's warp, the motion read there, and the place
     it was on the previous frame's grid by that frame's warp. Without it both warps are the identity */
  vec2 uv = gridToPicture((vec2(q) + 0.5) / vec2(p.validWidth, p.validHeight));
#ifdef SHN_VIEWER
  if (p.stillHistory > 0.5) return pictureToPreviousGrid(uv);
  vec4 lanes = textureLod(uMotion, uv, 0.0);
  vec2 stored = p.motionLanes > 0.5 ? lanes.ba : lanes.rg;
#else
  vec2 stored = textureLod(uMotion, uv, 0.0).rg;
#endif
  if (stored.x != stored.x || stored.y != stored.y || abs(stored.x) > 60000.0 || abs(stored.y) > 60000.0) return vec2(-1.0);
  return pictureToPreviousGrid(uv + stored * vec2(p.motionScaleX, p.motionScaleY));
}
bool hasHistory(vec2 uv) { return p.historyValid != 0u && all(greaterThanEqual(uv, vec2(0.0))) && all(lessThan(uv, vec2(1.0))); }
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
  vec2 low = clamp(base - 1.0, vec2(0.5), valid - 0.5) / valid;
  vec2 center = clamp(base + w2 / middle, vec2(0.5), valid - 0.5) / valid;
  vec2 high = clamp(base + 2.0, vec2(0.5), valid - 0.5) / valid;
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
