/* layout.h — the network's extraction layout, generated in code: its 11 stages and 153 weight records (docs/MODELS.md).

   An extraction is a folder with manifest.json and model/<stage>.e4m3. Each stage file holds its records end to end, every
   record starting on a 16-byte boundary, the bytes between them zero, the file ending where its last record ends. Which
   records there are and how long each is follows from the network's block plan and OpenDLSS-NR's fused layouts
   (third_party/OpenDLSS-NR/docs/weights.md and src/nr_graph.cpp, MIT); no weight is here, only shapes.

   Two users of it: the extractor (src/models/extract.cpp), which places what it reads from the user's nvngx_dlssnr.dll
   into these records, and `neural-models import` of MLX-DLSS's logical weights, which needs a layout to pack into and,
   with no official extraction installed, takes this one (all zero) instead of the official extraction's bytes.
   PROVEN (docs/MODELS.md): every stage id, record name, offset and length equals the official extraction's manifest. */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace shn::layout {

struct Record {
  std::string name, parameter, stage;
  int block = 0, layer = 0;
  uint32_t offset = 0, length = 0;   /* in its stage */
};
struct Stage {
  std::string id;
  uint32_t length = 0;
};

constexpr int kBlocks = 71;
constexpr size_t kRecords = 153;

inline uint32_t alignTo16(uint32_t v) { return (v + 15u) / 16u * 16u; }

/* the stage a block's records are stored in */
inline const char *stageOf(int b) {
  if (b <= 4) return "encoder32";
  if (b <= 8) return "encoder64";
  if (b <= 14) return "encoder128";
  if (b <= 22) return "encoder256";
  if (b <= 30) return "encoder512";
  if (b <= 38) return "vit";
  if (b <= 47) return "decoder512";
  if (b <= 55) return "decoder256";
  if (b <= 61) return "decoder128";
  if (b <= 65) return "decoder64";
  return "decoder32";
}
inline std::vector<std::string> stageIds() {
  return {"encoder32", "encoder64", "encoder128", "encoder256", "encoder512", "vit",
          "decoder512", "decoder256", "decoder128", "decoder64", "decoder32"};
}

/* a window block of C channels up to the end of its attention skip scale (OpenDLSS-NR's fusedLayout and
   upsampleFusedLayout): the FFN (dense at 32 channels, C/32 experts above), its skip scale, qkv, the per-head 64x64 f16
   attention priors and f32 scales, the projection and its skip scale */
inline uint32_t windowCore(uint32_t C, bool upsample) {
  const uint32_t heads = C / 32, experts = C >= 64 ? C / 32 : 0;
  const uint32_t expand = experts ? experts * C * 128 : C * 128;
  const uint32_t ffn = experts ? expand + experts * 128 * 32 + experts * 32 * C : expand + 128 * C;
  uint32_t qkv;
  if (upsample) {
    const uint32_t narrow = C == 32 ? 16 : 0;
    qkv = ffn + 2 * C * C + narrow + C * 2 + narrow + C * 2;   /* the 2C -> C upsample matrix and the second skip scale */
  } else {
    qkv = ffn + 16 + C * 2 + 16;
  }
  return qkv + C * C * 3 + heads * 8192 + alignTo16(heads * 4) + C * C + C * 2;
}
inline uint32_t channelsOf(int b) {
  if (b <= 4 || b >= 66) return 32;
  if (b <= 8 || b >= 62) return 64;
  if (b <= 14 || b >= 56) return 128;
  return 256;
}

/* the records in the manifest's order (block, layer, parameter), with their offsets in their stages */
inline std::vector<Record> records() {
  std::vector<Record> out;
  const auto add = [&](int b, int l, const char *parameter, uint32_t length) {
    Record r;
    r.block = b, r.layer = l, r.parameter = parameter, r.length = length, r.stage = stageOf(b);
    r.name = "block" + std::to_string(b) + ".layer" + std::to_string(l) + "." + parameter;
    out.push_back(r);
  };
  for (int b = 0; b < kBlocks; b++) {
    if (b <= 22 || b >= 48) {
      const uint32_t C = channelsOf(b);
      const bool down = b == 4 || b == 8 || b == 14 || b == 22, up = b == 48 || b == 56 || b == 62 || b == 66;
      const uint32_t core = windowCore(C, up);
      uint32_t length;
      if (b == 0) length = core + 16 * C * 2 + 16;                 /* the 16 -> 32 f16 input adapter, then the trailing pad */
      else if (b == 70) length = core + 4 * C - 16 + 16 + 2 * 512; /* two blend scales in place of a pad; the 32 -> 4 f16 head */
      else if (down) length = core + (C == 32 ? 16 : 0) + 2 * C * C; /* the C -> 2C matrix into the next stage */
      else length = core + 16;
      if (b == 70) add(b, 0, "blend_scale", 2);                   /* one f16, before the layer ("blend_scale" < "layer") */
      add(b, 0, "layer", length);
    } else if ((b >= 23 && b <= 30) || (b >= 40 && b <= 47)) {
      add(b, 0, "layer", 512 * 512 + 8 * 64 * 256 + 8 * 256 * 64);  /* the eight branch MLPs */
      add(b, 1, "layer", 512 * 512 + 512 * 2);                      /* the contraction and its skip scale */
      add(b, 2, "layer", 512 * 1536 + 16 * 8192 + 16 * 4);          /* qkv, the priors, the head scales */
      add(b, 3, "layer", 512 * 512 + 512 * 2);                      /* the projection and its skip scale */
      if (b == 30) add(b, 4, "layer", 512 * 1024 + 16);             /* the 512 -> 1024 matrix into the ViT */
    } else if (b >= 31 && b <= 38) {
      add(b, 0, "layer", 1024 * 4096 + 16);
      add(b, 1, "layer", 4096 * 1024 + 1024 * 2);
      add(b, 2, "layer", 32 * 4 + 1024 * 3072);                     /* head scales first, then qkv */
      add(b, 3, "layer", 2);
      add(b, 4, "layer", 1024 * 1024 + 1024 * 2);
    } else if (b == 39) {
      add(b, 0, "layer", 1024 * 512 + 512 * 2);                     /* the 1024 -> 512 matrix out of the ViT, and a skip scale */
    }
  }
  std::string stage;
  uint32_t end = 0;
  for (Record &r : out) {
    if (r.stage != stage) stage = r.stage, end = 0;
    r.offset = alignTo16(end);
    end = r.offset + r.length;
  }
  return out;
}
inline std::vector<Stage> stages(const std::vector<Record> &rs) {
  std::vector<Stage> out;
  for (const std::string &id : stageIds()) {
    Stage s{id, 0};
    for (const Record &r : rs)
      if (r.stage == id && r.offset + r.length > s.length) s.length = r.offset + r.length;
    out.push_back(s);
  }
  return out;
}

}  // namespace shn::layout
