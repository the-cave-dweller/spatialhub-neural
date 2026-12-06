/* nr_frame.glsl — what the network's two passes around it share: the parameters, the display proxy and the exact
   float-to-half steps. The proxy and the half steps are OpenDLSS-NR's (third_party/OpenDLSS-NR/demo/shaders/nr_common.glsl,
   MIT, Copyright (c) 2026 maan), kept as they are: they are part of what the network was made to see. */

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
} p;
layout(set = 0, binding = 4) uniform sampler2D uMotion;         /* the game's motion vectors, at the colour's size (nearest) */
layout(set = 0, binding = 6) uniform sampler2D uColorLinear;    /* the same image through a linear sampler */
layout(set = 0, binding = 7) uniform sampler2D uHistory;        /* the network's answers kept from frame to frame, at its own size (linear) */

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
  float value = scene / max(paperWhite, 0.05);
  if (value > 0.75) value = 0.75 + 0.25 * (1.0 - exp(-5.770780 * (value - 0.75)));
  return roundF16(srgbEncode(value));
}
vec3 proxyOf(vec3 scene) { return vec3(proxyComponent(scene.r, p.paperWhite), proxyComponent(scene.g, p.paperWhite), proxyComponent(scene.b, p.paperWhite)); }

/* the scene at a pixel of the network's valid picture: the colour's own pixel, or the linear sample that makes it smaller */
vec3 sceneAt(ivec2 q) {
  vec3 raw = p.scaled != 0u ? textureLod(uColorLinear, (vec2(q) + 0.5) / vec2(p.validWidth, p.validHeight), 0.0).rgb : texelFetch(uColor, q, 0).rgb;
  return finiteNonnegative3(raw);
}

/* ---- the history: the previous frame's answer, where this pixel was then ----
   After OpenDLSS-NR's demo/shaders/nr_common.glsl. The game's vectors are not unpacked there but here: stored value times
   motionScale is the step from this pixel to its place in the previous frame, in parts of the picture. A pixel whose
   previous place is off the picture has no history. The camera's jitter is not known from here, so the sample is off by a
   part of a pixel: the five-tap filter and the network's own blend weight live with that. */
vec2 previousUv(ivec2 q) {
  vec2 uv = (vec2(q) + 0.5) / vec2(p.validWidth, p.validHeight);
  vec2 stored = textureLod(uMotion, uv, 0.0).rg;
  if (stored.x != stored.x || stored.y != stored.y || abs(stored.x) > 60000.0 || abs(stored.y) > 60000.0) return vec2(-1.0);
  return uv + stored * vec2(p.motionScaleX, p.motionScaleY);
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
