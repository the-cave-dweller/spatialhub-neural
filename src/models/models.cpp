/* models.cpp — `neural-models`: the user's own models for the network, next to the official extraction (docs/MODELS.md).

   A model is a folder ~/.local/share/spatialhub/plugins/neural/models/<name>/ with the extraction's layout (manifest.json
   and model/<stage>.e4m3, the network's 153 weight records as OpenDLSS-NR reads them) and a model.conf that says what it is:

       schema = 1                      this file's version; the plugin refuses a newer one
       name = <name>
       format = extraction | lora | canonical | logical
       source = <where it came from: a page, or «imported from <file>»>
       author = <who made it, when known>
       licence = <its terms, as its author gives them>
       network = ht                    the 71-block network (musubi's profile dlss_nr_310_8_0); the 31-block «CC» one is refused
       training = temporal | single-frame | unknown
       base_sha256 = <hex>             a delta merged onto the official extraction: that extraction's identity at the merge
       adapter_base_sha256 = <hex>     what the adapter itself says it was trained on (musubi's base_weight_sha256; kept, not compared)
       nvidia_weights = yes | no       whether the folder holds NVIDIA's weights or a derivative of them (it always does once merged)
       imported = <date>

   What this program reads, from documented layouts only (third_party/OpenDLSS-NR/docs/weights.md, MIT, and musubi-tuner's
   published format descriptions, read for facts; no code of musubi is here, it is AGPL):
     - an EXTRACTION folder (manifest.json + model/): copied as it is;
     - a LoRA ADAPTER (musubi's adapter.safetensors, schema dlssnr_lora_v1/v2): FP32 low-rank factors lora_down [rank, in] and
       lora_up [out, rank] per target, a canonical weight named like `blocks.31.attn.qkv.weight`. Merged onto the user's own
       official extraction: W' = W + multiplier · alpha / rank · up · down, rounded to E4M3 (nearest, ties to even; a value out of
       E4M3's range is refused, never clipped). The adapter carries no NVIDIA weights and may be downloaded; the merged folder is
       the user's own, made on their computer;
     - a CANONICAL model (musubi's model.safetensors with its model_config.json beside it: a full fine-tune, or a merged model):
       every canonical tensor put back into its record, starting from the official extraction's bytes for what the canonical
       form leaves out (padding). Native storage is copied byte for byte; FP32 storage is rounded to the record's own type.
     - MLX-DLSS's LOGICAL weights (a .safetensors whose metadata says format = dlssnr-logical-v*, as Bambushu's «Neural
       Re-Detailer» fine-tune is published): its 649 tensors put back into their records (importLogical), matrices rounded to
       E4M3, f16 and f32 fields copied. With no official extraction installed, the network's layout generated in code
       (src/models/layout.h, all zero) is packed into instead: the same model byte for byte, since every byte the
       official extraction would have given is padding, and zero (docs/MODELS.md).
   The official extraction itself comes from the user's own nvngx_dlssnr.dll (`extract`, src/models/extract.cpp). A
   repacked DLL is not imported as a model: it is extracted like the original, if it is one, and replaces it.

   Commands (one line of output per fact, `key = value`; exit status 0 when it went well):
     list                        the official extraction and every model, a blank line between them
     check <name>                whether the plugin will run it, and why not
     import <path> [--name N] [--training T] [--source S] [--author A] [--licence L] [--multiplier M]
     remove <name> [--yes]       a model of the user's; `official` (the extraction the plugin keeps) needs --yes
     index                       the curated list (models/index.conf next to this program)
     download <id> [--accept]    an entry of that list: fetched with curl from its author's own address, its SHA-256 checked,
                                 then imported. An entry that holds a derivative of NVIDIA's weights (`download = notice`) is
                                 fetched only with --accept: the panel passes it once the user has read its notice
     layout                      the network's weight matrices as this program places them (for checking against a reference)
     records                     the network's records as layout.h generates them: stage, offset, length, name
     extract <dll> [--out DIR] [--replace] [--check]
                                 the official extraction, from the user's own nvngx_dlssnr.dll, into the plugin's model/full
                                 (or DIR); --check only says whether it can be. Then the DLL can be deleted */
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "extract.h"
#include "json.h"
#include "layout.h"
#include "sha256.h"

namespace {

[[noreturn]] void fail(const std::string &why) { throw std::runtime_error(why); }

/* ---------- files ---------- */
std::string readText(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}
std::vector<uint8_t> readBytes(const std::string &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) fail("cannot read " + path);
  const std::streamsize size = in.tellg();
  in.seekg(0);
  std::vector<uint8_t> b((size_t)size);
  in.read((char *)b.data(), size);
  return b;
}
void writeBytes(const std::string &path, const void *data, size_t size) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write((const char *)data, (std::streamsize)size);
  if (!out) fail("cannot write " + path);
}
bool isFile(const std::string &p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
bool isDir(const std::string &p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
void makeDirs(const std::string &p) {
  std::string at;
  for (size_t i = 0; i <= p.size(); i++)
    if (i == p.size() || p[i] == '/') {
      at = p.substr(0, i);
      if (!at.empty() && !isDir(at) && ::mkdir(at.c_str(), 0755) != 0) fail("cannot make " + at);
    }
}
std::vector<std::string> entries(const std::string &dir) {
  std::vector<std::string> out;
  if (DIR *d = ::opendir(dir.c_str())) {
    while (const dirent *e = ::readdir(d))
      if (std::strcmp(e->d_name, ".") && std::strcmp(e->d_name, "..")) out.push_back(e->d_name);
    ::closedir(d);
  }
  std::sort(out.begin(), out.end());
  return out;
}
uint64_t treeBytes(const std::string &p) {
  struct stat st {};
  if (::lstat(p.c_str(), &st) != 0) return 0;
  if (!S_ISDIR(st.st_mode)) return S_ISREG(st.st_mode) ? (uint64_t)st.st_size : 0;
  uint64_t n = 0;
  for (const std::string &e : entries(p)) n += treeBytes(p + "/" + e);
  return n;
}
void removeTree(const std::string &p) {
  struct stat st {};
  if (::lstat(p.c_str(), &st) != 0) return;
  if (S_ISDIR(st.st_mode)) {
    for (const std::string &e : entries(p)) removeTree(p + "/" + e);
    ::rmdir(p.c_str());
  } else {
    ::unlink(p.c_str());
  }
}
std::string baseName(const std::string &p) {
  const size_t s = p.find_last_of('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}
std::string dirName(const std::string &p) {
  const size_t s = p.find_last_of('/');
  return s == std::string::npos ? "." : p.substr(0, s);
}
std::string lower(std::string s) {
  for (char &c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}
std::string today() {
  char b[32];
  const time_t t = time(nullptr);
  strftime(b, sizeof b, "%Y-%m-%d", localtime(&t));
  return b;
}

/* ---------- where things are ---------- */
std::string dataHome() {
  const char *x = std::getenv("XDG_DATA_HOME");
  if (x && x[0] == '/') return x;
  const char *h = std::getenv("HOME");
  return std::string(h ? h : "") + "/.local/share";
}
std::string pluginHome() { return dataHome() + "/spatialhub/plugins/neural"; }
std::string modelsDir() { return pluginHome() + "/models"; }
/* the official extraction, where the plugin looks for it (src/nr/network.cpp, nrnet::find): the first found */
std::string officialDir() {
  std::vector<std::string> dirs;
  if (const char *e = std::getenv("SPATIALHUB_NEURAL_MODEL"); e && e[0]) dirs.push_back(e);
  dirs.push_back(pluginHome() + "/model/full");
  dirs.push_back(dataHome() + "/odysseyvk/models/neural-rendering/full");
  dirs.push_back(dataHome() + "/neural-forge/model/full");
  for (const std::string &d : dirs)
    if (isFile(d + "/manifest.json")) return d;
  return {};
}
bool plainName(const std::string &n) {
  if (n.empty() || n.size() > 64 || n[0] == '.' || n == "official") return false;
  for (char c : n)
    if (!(std::isalnum((unsigned char)c) || c == '.' || c == '-' || c == '_')) return false;
  return true;
}
std::string selfDir() {
  char b[4096];
  const ssize_t n = ::readlink("/proc/self/exe", b, sizeof b - 1);
  if (n <= 0) return ".";
  b[n] = 0;
  return dirName(b);
}

/* ---------- model.conf ---------- */
using Conf = std::map<std::string, std::string>;
Conf readConf(const std::string &path) {
  Conf c;
  std::istringstream in(readText(path));
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    auto trim = [](std::string s) {
      while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
      size_t a = 0;
      while (a < s.size() && std::isspace((unsigned char)s[a])) a++;
      return s.substr(a);
    };
    c[trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
  }
  return c;
}
void writeConf(const std::string &path, const std::vector<std::pair<std::string, std::string>> &lines) {
  std::string t = "# A model of the user's own for SpatialHub Neural (docs/MODELS.md). Written by neural-models.\n";
  for (const auto &[k, v] : lines)
    if (!v.empty()) {
      std::string one = v;
      std::replace(one.begin(), one.end(), '\n', ' ');
      t += k + " = " + one + "\n";
    }
  writeBytes(path, t.data(), t.size());
}

/* ---------- an extraction: its records ---------- */
struct Record {
  std::string name, stage;
  int64_t block = 0, layer = 0;
  std::string parameter;
  uint32_t offset = 0, length = 0;
};
struct Extraction {
  std::string dir;
  json::Value manifest;
  std::vector<std::pair<std::string, std::string>> stageFiles;   /* id, file */
  std::map<std::string, std::vector<uint8_t>> stages;
  std::vector<Record> records;
  std::map<std::string, size_t> byName;
  uint8_t *bytes(const Record &r) { return stages.at(r.stage).data() + r.offset; }
};
Extraction readExtraction(const std::string &dir, bool withBytes) {
  Extraction x;
  x.dir = dir;
  const std::string text = readText(dir + "/manifest.json");
  if (text.empty()) fail("no manifest.json in " + dir);
  x.manifest = json::parse(text);
  for (const json::Value &s : x.manifest["stages"].array) {
    x.stageFiles.push_back({s["id"].str(), s["file"].str()});
    if (withBytes) {
      x.stages[s["id"].str()] = readBytes(dir + "/model/" + s["file"].str());
      if (x.stages[s["id"].str()].size() != (size_t)s["packedByteLength"].integer()) fail("the stage " + s["id"].str() + " of " + dir + " is not its size");
    }
  }
  for (const json::Value &t : x.manifest["tensors"].array) {
    Record r;
    r.name = t["name"].str(), r.stage = t["stage"].str(), r.block = t["block"].integer(), r.layer = t["layer"].integer();
    r.parameter = t["parameter"].str();
    r.offset = (uint32_t)t["stageOffset"].integer(), r.length = (uint32_t)t["byteLength"].integer();
    if (withBytes && (size_t)r.offset + r.length > x.stages[r.stage].size()) fail("the record " + r.name + " is outside its stage");
    x.byName[r.name] = x.records.size();
    x.records.push_back(r);
  }
  return x;
}
/* the identity the plugin checks a merged model's base by (src/nr/network.cpp, baseIdentity): its stages by id and SHA-256 */
std::string baseIdentity(const Extraction &x) {
  std::vector<std::string> parts;
  for (const json::Value &s : x.manifest["stages"].array) parts.push_back(lower(s["id"].str() + ":" + s["sha256"].str()));
  std::sort(parts.begin(), parts.end());
  std::string all;
  for (auto &p : parts) all += p + "\n";
  return sha256Hex((const uint8_t *)all.data(), all.size());
}
/* the same records, the same sizes: the network's own layout */
void sameShape(const Extraction &official, const Extraction &other) {
  if (other.manifest["totals"]["blockCount"].integer() != 71 || other.records.size() != 153)
    fail("it does not have the network's 71 blocks and 153 weight records: it is not for this network (the 31-block «CC» one is not run here)");
  for (const Record &r : other.records) {
    const auto it = official.byName.find(r.name);
    if (it == official.byName.end() || official.records[it->second].length != r.length)
      fail("its record " + r.name + " is not the shape the network has: it is not for this network");
  }
}
/* the extraction `x` with its stage bytes as they are now, written as a new folder: a manifest of our own with the new SHA-256s */
void writeExtraction(Extraction &x, const std::string &dir, const std::string &note, const std::string &from = "the user's own official extraction") {
  makeDirs(dir + "/model");
  std::string m = "{\n  \"source\": {\n    \"derived\": \"" + note + "\",\n    \"from\": \"" + from + "\"\n  },\n";
  m += "  \"network\": \"full\",\n  \"totals\": {\n    \"blockCount\": 71,\n    \"tensorCount\": " + std::to_string(x.records.size()) + "\n  },\n  \"stages\": [\n";
  for (size_t i = 0; i < x.stageFiles.size(); i++) {
    const auto &[id, file] = x.stageFiles[i];
    const std::vector<uint8_t> &b = x.stages.at(id);
    writeBytes(dir + "/model/" + file, b.data(), b.size());
    m += "    {\n      \"id\": \"" + id + "\",\n      \"file\": \"" + file + "\",\n      \"packedByteLength\": " + std::to_string(b.size()) +
         ",\n      \"sha256\": \"" + sha256Hex(b.data(), b.size()) + "\"\n    }" + (i + 1 < x.stageFiles.size() ? "," : "") + "\n";
  }
  m += "  ],\n  \"tensors\": [\n";
  for (size_t i = 0; i < x.records.size(); i++) {
    const Record &r = x.records[i];
    m += "    {\"name\": \"" + r.name + "\", \"block\": " + std::to_string(r.block) + ", \"layer\": " + std::to_string(r.layer) + ", \"parameter\": \"" +
         r.parameter + "\", \"stage\": \"" + r.stage + "\", \"stageOffset\": " + std::to_string(r.offset) + ", \"byteLength\": " + std::to_string(r.length) + "}" +
         (i + 1 < x.records.size() ? "," : "") + "\n";
  }
  m += "  ]\n}\n";
  writeBytes(dir + "/manifest.json", m.data(), m.size());
}

/* ---------- the packed layouts (third_party/OpenDLSS-NR/src/nr_model.cpp and docs/weights.md, MIT) ---------- */
uint32_t inversePackedInputIndex(uint32_t k) {
  const uint32_t base = k & ~31u, within = k & 31u;
  return base + (within & 17u) + ((within & 2u) << 1) + ((within & 4u) << 1) + ((within & 8u) >> 2);
}
uint32_t packedWeightIndex(uint32_t k, uint32_t n, uint32_t N) {
  const uint32_t kTile = k >> 5, kIn = k & 31, nTile = n >> 7, nIn = n & 127, nHalf = nIn >> 6, nGroup = (nIn & 63) >> 4, nInGroup = nIn & 15;
  const uint32_t lane = ((nInGroup & 7) << 2) | ((kIn & 15) >> 2), byteInLane = ((nInGroup >> 3) << 3) | ((kIn >> 4) << 2) | (kIn & 3);
  return kTile * N * 32 + nTile * 4096 + nHalf * 2048 + nGroup * 512 + lane * 16 + byteInLane;
}
uint32_t packedF16WeightIndex(uint32_t k, uint32_t n, uint32_t N) {
  const uint32_t nTiles = (N + 15) / 16, tile = (k >> 4) * nTiles + (n >> 4), kk = k & 15, nn = n & 15;
  const uint32_t lane = ((nn & 7) << 2) | ((kk & 7) >> 1), fragment = (kk >= 8 ? 2 : 0) + (kk & 1);
  return tile * 256 + lane * 8 + ((nn >> 3) & 1) * 4 + fragment;
}
uint32_t tiledToken(uint32_t t) {
  const uint32_t x = t & 7, y = t >> 3;
  return (y >> 2) * 32 + (x >> 2) * 16 + (y & 3) * 4 + (x & 3);
}
/* the byte of canonical element [out n][in k] of a matrix stored at `offset` with N columns: its input rows are kept in the
   chained order (docs/weights.md), so natural input k is stored row inversePackedInputIndex(k). PROVEN: the canonical file
   musubi publishes the hash of is rebuilt bit for bit with this (docs/MODELS.md) */
uint32_t matrixByte(uint32_t offset, uint32_t k, uint32_t n, uint32_t N) { return offset + packedWeightIndex(inversePackedInputIndex(k), n, N); }
/* an attention prior's f16 [head][query][key], both natural: where it is in its record, in halves from `offset` */
uint32_t priorHalf(uint32_t head, uint32_t query, uint32_t key) {
  const uint32_t q = tiledToken(query), k = tiledToken(key), m = q & 15, n = k & 15;
  const uint32_t lane = ((m & 7) << 2) | ((n & 7) >> 1), fragment = (m >= 8 ? 2 : 0) + (n & 1);
  return head * 4096 + (q >> 4) * 1024 + (k >> 4) * 256 + lane * 8 + (n >> 3) * 4 + fragment;
}

/* E4M3FN: bias 7, no infinity, 448 the largest, 0x7f and 0xff not a number (read as 0, as the network's own reference does) */
float e4m3ToFloat(uint8_t c) {
  if ((c & 0x7f) == 0x7f) return 0.0f;
  const int sign = c >> 7, exponent = (c >> 3) & 15, mantissa = c & 7;
  const float v = exponent == 0 ? std::ldexp((float)mantissa / 8.0f, -6) : std::ldexp(1.0f + (float)mantissa / 8.0f, exponent - 7);
  return sign ? -v : v;
}
/* the nearest E4M3 value, ties to the even code; false when |v| is beyond 448 (refused, never clipped) */
bool floatToE4m3(float v, uint8_t *out) {
  if (!std::isfinite(v)) return false;
  const uint8_t sign = std::signbit(v) ? 0x80 : 0;
  const double a = std::fabs((double)v);
  if (a > 448.0) return false;
  int code;
  if (a < std::ldexp(1.0, -6)) {
    code = (int)std::nearbyint(a * 512.0);   /* subnormals: steps of 2^-9 (round to even: the default rounding mode); 8 is the first normal */
  } else {
    int e;
    const double m = std::frexp(a, &e);   /* a = m · 2^e, m in [0.5, 1) */
    const double steps = std::nearbyint((m * 2.0 - 1.0) * 8.0);   /* the mantissa's three bits */
    code = ((e - 1 + 7) << 3) + (int)steps;   /* a mantissa that rounds up to 8 carries into the exponent by itself */
  }
  if (code > 0x7e) return false;
  *out = (uint8_t)(code | sign);
  return true;
}
uint16_t floatToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000;
  int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
  uint32_t m = x & 0x7fffff;
  if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00 | (m ? 0x200 : 0));
  if (e >= 31) return (uint16_t)(sign | 0x7c00);
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    m |= 0x800000;
    const uint32_t shift = (uint32_t)(14 - e);
    uint32_t half = m >> shift;
    const uint32_t rest = m & ((1u << shift) - 1), mid = 1u << (shift - 1);
    if (rest > mid || (rest == mid && (half & 1))) half++;
    return (uint16_t)(sign | half);
  }
  uint32_t half = (uint32_t)(e << 10) | (m >> 13);
  const uint32_t rest = m & 0x1fff;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) half++;
  return (uint16_t)(sign | half);
}

/* ---------- the network's weight matrices, by their canonical names ----------
   Built from the network's block plan and OpenDLSS-NR's fused layouts (src/nr_graph.cpp: fusedLayout, preFusedLayout,
   upsampleFusedLayout, postFusedLayout; MIT), with the names musubi-tuner's documents give the canonical parameters. Checked
   against a published model_config.json (`neural-models layout`; docs/MODELS.md says how) */
struct Matrix {
  std::string name, record;
  uint32_t offset = 0, k0 = 0, k1 = 0, n0 = 0, n1 = 0, N = 0;
};
struct Fused {
  uint32_t expand = 0, contract = 0, fc3 = 0, qkv = 0, projection = 0, end = 0, upsample = 0;
};
uint32_t alignUp(uint32_t v, uint32_t a) { return (v + a - 1) / a * a; }
Fused fused(uint32_t C, bool upsample) {
  /* fusedLayout / upsampleFusedLayout */
  Fused l;
  const uint32_t heads = C / 32, experts = C >= 64 ? C / 32 : 0, hidden = 128;
  const uint32_t expandBytes = experts ? experts * C * 128 : C * hidden;
  const uint32_t ffnBytes = experts ? expandBytes + experts * 128 * 32 + experts * 32 * C : expandBytes + hidden * C;
  l.contract = expandBytes, l.fc3 = experts ? expandBytes + experts * 128 * 32 : 0;
  uint32_t skip;
  if (upsample) {
    const uint32_t narrow = C == 32 ? 16 : 0;
    l.upsample = ffnBytes;
    skip = l.upsample + 2 * C * C + narrow;
    l.qkv = skip + C * 2 + narrow + C * 2;
  } else {
    skip = ffnBytes + 16;
    l.qkv = skip + C * 2 + 16;
  }
  l.projection = l.qkv + C * C * 3 + heads * 8192 + alignUp(heads * 4, 16);
  l.end = l.projection + C * C + C * 2;
  return l;
}
std::vector<Matrix> matrices() {
  std::vector<Matrix> out;
  const auto add = [&](int b, const std::string &what, int layer, uint32_t offset, uint32_t k0, uint32_t k1, uint32_t n0, uint32_t n1, uint32_t N) {
    out.push_back({"blocks." + std::to_string(b) + "." + what, "block" + std::to_string(b) + ".layer" + std::to_string(layer) + ".layer", offset, k0, k1, n0, n1, N});
  };
  /* a window block of C channels: its FFN (dense at 32, experts above), its attention, and its stage's way out or in */
  const auto window = [&](int b, uint32_t C, const Fused &l) {
    if (C == 32) {
      add(b, "ffn.fc1.weight", 0, 0, 0, 32, 0, 128, 128);
      add(b, "ffn.fc2.weight", 0, l.contract, 0, 128, 0, 32, 32);
    } else {
      const uint32_t E = C / 32;
      for (uint32_t e = 0; e < E; e++) add(b, "ffn.experts." + std::to_string(e) + ".fc1.weight", 0, 0, e * C, (e + 1) * C, 0, 128, 128);
      for (uint32_t e = 0; e < E; e++) add(b, "ffn.experts." + std::to_string(e) + ".fc2.weight", 0, l.contract, e * 128, (e + 1) * 128, 0, 32, 32);
      add(b, "ffn.fc3.weight", 0, l.fc3, 0, C, 0, C, C);
    }
    if (l.upsample) add(b, "up.weight", 0, l.upsample, 0, 2 * C, 0, C, C);
    add(b, "attn.qkv.weight", 0, l.qkv, 0, C, 0, 3 * C, 3 * C);
    add(b, "attn.proj.weight", 0, l.projection, 0, C, 0, C, C);
  };
  const auto split512 = [&](int b) {
    for (uint32_t i = 0; i < 8; i++) add(b, "ffn.branches." + std::to_string(i) + ".in_proj.weight", 0, 0, 0, 512, i * 64, (i + 1) * 64, 512);
    for (uint32_t i = 0; i < 8; i++) add(b, "ffn.branches." + std::to_string(i) + ".fc1.weight", 0, 262144, i * 64, (i + 1) * 64, 0, 256, 256);
    for (uint32_t i = 0; i < 8; i++) add(b, "ffn.branches." + std::to_string(i) + ".fc2.weight", 0, 393216, i * 256, (i + 1) * 256, 0, 64, 64);
    add(b, "ffn.contract.weight", 1, 0, 0, 512, 0, 512, 512);
    add(b, "attn.qkv.weight", 2, 0, 0, 512, 0, 1536, 1536);
    add(b, "attn.proj.weight", 3, 0, 0, 512, 0, 512, 512);
  };
  /* block 0: the input adapter after W2 (preFusedLayout) */
  add(0, "ffn.fc1.weight", 0, 0, 0, 32, 0, 128, 128);
  add(0, "ffn.fc2.weight", 0, 4096, 0, 128, 0, 32, 32);
  add(0, "attn.qkv.weight", 0, 9312, 0, 32, 0, 96, 96);
  add(0, "attn.proj.weight", 0, 20592, 0, 32, 0, 32, 32);
  /* the encoder: 1-4 at 32, 5-8 at 64, 9-14 at 128, 15-22 at 256; the last block of each stage carries the way down */
  const struct { int first, last; uint32_t C; } enc[] = {{1, 4, 32}, {5, 8, 64}, {9, 14, 128}, {15, 22, 256}};
  for (const auto &s : enc)
    for (int b = s.first; b <= s.last; b++) {
      const Fused l = fused(s.C, false);
      window(b, s.C, l);
      if (b == s.last) add(b, "down.weight", 0, l.end, 0, s.C, 0, 2 * s.C, 2 * s.C);
    }
  for (int b = 23; b <= 30; b++) split512(b);
  add(30, "to_vit.weight", 4, 0, 0, 512, 0, 1024, 1024);
  for (int b = 31; b <= 38; b++) {   /* the ViT: head scales first in layer2 (32 heads · 4 bytes), then qkv */
    add(b, "ffn.fc1.weight", 0, 0, 0, 1024, 0, 4096, 4096);
    add(b, "ffn.fc2.weight", 1, 0, 0, 4096, 0, 1024, 1024);
    add(b, "attn.qkv.weight", 2, 128, 0, 1024, 0, 3072, 3072);
    add(b, "attn.proj.weight", 4, 0, 0, 1024, 0, 1024, 1024);
  }
  add(39, "proj.weight", 0, 0, 0, 1024, 0, 512, 512);
  for (int b = 40; b <= 47; b++) split512(b);
  /* the decoder: 48-55 at 256, 56-61 at 128, 62-65 at 64, 66-69 at 32; the first block of each takes the way up */
  const struct { int first, last; uint32_t C; } dec[] = {{48, 55, 256}, {56, 61, 128}, {62, 65, 64}, {66, 69, 32}};
  for (const auto &s : dec)
    for (int b = s.first; b <= s.last; b++) window(b, s.C, fused(s.C, b == s.first));
  /* block 70: the blend scales and the head after it (postFusedLayout) */
  add(70, "ffn.fc1.weight", 0, 0, 0, 32, 0, 128, 128);
  add(70, "ffn.fc2.weight", 0, 4096, 0, 128, 0, 32, 32);
  add(70, "attn.qkv.weight", 0, 8400, 0, 32, 0, 96, 96);
  add(70, "attn.proj.weight", 0, 19680, 0, 32, 0, 32, 32);
  return out;
}

/* ---------- safetensors ---------- */
struct Tensor {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;
};
struct SafeTensors {
  std::vector<uint8_t> bytes;
  size_t dataAt = 0;
  std::map<std::string, Tensor> tensors;
  std::map<std::string, std::string> metadata;
  const uint8_t *data(const Tensor &t) const { return bytes.data() + dataAt + t.begin; }
};
SafeTensors readSafeTensors(const std::string &path) {
  SafeTensors s;
  s.bytes = readBytes(path);
  if (s.bytes.size() < 8) fail(path + " is not a safetensors file");
  uint64_t n = 0;
  std::memcpy(&n, s.bytes.data(), 8);
  if (n > 100u << 20 || 8 + n > s.bytes.size()) fail(path + " is not a safetensors file");
  s.dataAt = 8 + n;
  const json::Value h = json::parse(std::string((const char *)s.bytes.data() + 8, n));
  for (const auto &[k, v] : h.object) {
    if (k == "__metadata__") {
      for (const auto &[mk, mv] : v.object) s.metadata[mk] = mv.str();
      continue;
    }
    Tensor t;
    t.dtype = v["dtype"].str();
    for (const json::Value &d : v["shape"].array) t.shape.push_back(d.integer());
    t.begin = (uint64_t)v["data_offsets"][0].integer(), t.end = (uint64_t)v["data_offsets"][1].integer();
    if (t.end < t.begin || s.dataAt + t.end > s.bytes.size()) fail(path + ": the tensor " + k + " is outside the file");
    s.tensors[k] = t;
  }
  return s;
}
std::vector<float> floats(const SafeTensors &s, const Tensor &t) {
  size_t count = 1;
  for (int64_t d : t.shape) count *= (size_t)d;
  std::vector<float> out(count);
  const uint8_t *p = s.data(t);
  if (t.dtype == "F32" && t.end - t.begin == count * 4) std::memcpy(out.data(), p, count * 4);
  else if (t.dtype == "F16" && t.end - t.begin == count * 2)
    for (size_t i = 0; i < count; i++) {
      const uint16_t h = (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8));
      const int e = (h >> 10) & 31, m = h & 1023;
      const float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1.0f + (float)m / 1024.0f, e - 15);
      out[i] = (h & 0x8000) ? -v : v;
    }
  else fail("the tensor's type " + t.dtype + " is not read here (F32 and F16 are)");
  return out;
}

/* ---------- importing ---------- */
struct Options {
  std::string name, training, source, author, licence;
  double multiplier = 1.0;
};
std::string nameFrom(const std::string &path) {
  std::string n = baseName(path);
  for (const char *ext : {".safetensors", ".tar.gz", ".tar.zst", ".tar", ".zip"})
    if (n.size() > std::strlen(ext) && n.compare(n.size() - std::strlen(ext), std::strlen(ext), ext) == 0) n.resize(n.size() - std::strlen(ext));
  std::string out;
  for (char c : n) out += std::isalnum((unsigned char)c) || c == '.' || c == '-' || c == '_' ? c : '-';
  return out.empty() || out == "official" || out[0] == '.' ? "model" : out.substr(0, 64);
}
Extraction officialOrFail(bool withBytes) {
  const std::string dir = officialDir();
  if (dir.empty())
    fail("the official extraction is not installed: a delta or a canonical model is made from it (extract it first: `neural-models extract nvngx_dlssnr.dll`)");
  return readExtraction(dir, withBytes);
}

/* a LoRA adapter merged onto the official extraction */
Conf mergeAdapter(const std::string &path, const std::string &into, const Options &o) {
  const SafeTensors a = readSafeTensors(path);
  const auto meta = [&](const char *k) {
    const auto it = a.metadata.find(k);
    return it == a.metadata.end() ? std::string() : it->second;
  };
  const std::string schema = meta("schema");
  if (schema != "dlssnr_lora_v2" && schema != "dlssnr_lora_v1") fail("it is not a DLSS-NR LoRA adapter (its schema is «" + schema + "»)");
  const std::string profile = lower(meta("base_profile") + " " + meta("profile"));
  if (profile.find("cc") != std::string::npos || profile.find("310_9_16") != std::string::npos)
    fail("it was trained for the 31-block «CC» network; this plugin runs the 71-block one (HT) only");
  if (!meta("qkv_mode").empty() && meta("qkv_mode") != "fused_head_major") fail("its attention layout «" + meta("qkv_mode") + "» is not the network's (fused_head_major)");
  if (!meta("forward_mode").empty() && meta("forward_mode") != "canonical_weight_plus_delta_v1")
    fail("its way of adding to the weights «" + meta("forward_mode") + "» is not known here");
  /* the targets with their rank and alpha */
  std::map<std::string, std::pair<double, double>> config;   /* rank, alpha */
  if (!meta("adapter_config").empty())
    for (const json::Value &c : json::parse(meta("adapter_config")).array)
      config[c["target"].str()] = {c["rank"].number, c["alpha"].number};
  std::vector<std::string> targets;
  for (const json::Value &t : json::parse(meta("targets")).array) targets.push_back(t.str());
  if (targets.empty()) fail("the adapter names no target");
  std::map<std::string, Matrix> byName;
  for (const Matrix &m : matrices()) byName[m.name] = m;
  Extraction x = officialOrFail(true);
  const std::string base = baseIdentity(x);
  size_t changed = 0, weights = 0;
  for (size_t i = 0; i < targets.size(); i++) {
    const std::string &target = targets[i];
    const auto m = byName.find(target);
    if (m == byName.end()) fail("its target «" + target + "» is not a weight matrix of this network");
    const std::string prefix = "adapters." + std::to_string(i) + ".";
    const auto down = a.tensors.find(prefix + "lora_down"), up = a.tensors.find(prefix + "lora_up");
    if (down == a.tensors.end() || up == a.tensors.end()) fail("the adapter has no " + prefix + "lora_down / lora_up for «" + target + "»");
    const Matrix &mx = m->second;
    const uint32_t outs = mx.n1 - mx.n0, ins = mx.k1 - mx.k0;
    const Tensor &d = down->second, &u = up->second;
    if (d.shape.size() != 2 || u.shape.size() != 2 || d.shape[1] != ins || u.shape[0] != outs || d.shape[0] != u.shape[1])
      fail("the adapter's factors for «" + target + "» are not the shape of that weight [" + std::to_string(outs) + ", " + std::to_string(ins) + "]");
    const uint32_t rank = (uint32_t)d.shape[0];
    double alpha = rank;
    if (const auto c = config.find(target); c != config.end()) {
      if ((uint32_t)c->second.first != rank) fail("the adapter's rank for «" + target + "» is not its factors' rank");
      alpha = c->second.second;
    }
    const double scale = o.multiplier * alpha / (double)rank;
    const std::vector<float> D = floats(a, d), U = floats(a, u);
    const auto rec = x.byName.find(mx.record);
    if (rec == x.byName.end()) fail("the official extraction has no record " + mx.record);
    uint8_t *bytes = x.bytes(x.records[rec->second]);
    const uint32_t length = x.records[rec->second].length;
    for (uint32_t n = 0; n < outs; n++)
      for (uint32_t k = 0; k < ins; k++) {
        double delta = 0.0;
        for (uint32_t r = 0; r < rank; r++) delta += (double)U[(size_t)n * rank + r] * (double)D[(size_t)r * ins + k];
        const uint32_t at = matrixByte(mx.offset, mx.k0 + k, mx.n0 + n, mx.N);
        if (at >= length) fail("the layout places «" + target + "» outside its record");
        uint8_t code;
        if (!floatToE4m3((float)((double)e4m3ToFloat(bytes[at]) + scale * delta), &code))
          fail("the change to «" + target + "» takes a weight beyond what E4M3 holds (448): refused, not clipped (a smaller --multiplier may do)");
        if (code != bytes[at]) changed++;
        bytes[at] = code;
        weights++;
      }
  }
  writeExtraction(x, into, "LoRA adapter " + baseName(path) + " merged");
  Conf c;
  c["format"] = "lora", c["base_sha256"] = base, c["adapter_base_sha256"] = meta("base_weight_sha256");
  c["merged"] = std::to_string(targets.size()) + " targets, " + std::to_string(weights) + " weights, " + std::to_string(changed) + " changed";
  c["training"] = meta("temporal_trained") == "true" || meta("training_mode") == "temporal" ? "temporal" : "";
  c["nvidia_weights"] = "yes";
  /* the adapter is kept next to the merged model: it can be merged again onto another extraction */
  const std::vector<uint8_t> raw = readBytes(path);
  writeBytes(into + "/adapter.safetensors", raw.data(), raw.size());
  return c;
}

/* a canonical model (musubi's model.safetensors + model_config.json): every tensor back into its record */
Conf importCanonical(const std::string &file, const std::string &configPath, const std::string &into) {
  const SafeTensors s = readSafeTensors(file);
  const json::Value cfg = json::parse(readText(configPath));
  if (cfg["schema"].str() != "dlssnr_canonical_v1") fail("its model_config.json is not a canonical DLSS-NR model (schema «" + cfg["schema"].str() + "»)");
  if (cfg["profile"].str() != "dlss_nr_310_8_0") fail("it is the «" + cfg["profile"].str() + "» network; this plugin runs the 71-block one (dlss_nr_310_8_0) only");
  if (cfg["parameter_layout"].str() != "pytorch_out_in" || cfg["prior_layout"].str() != "head_query_natural_key_natural")
    fail("its layout is not the documented one (pytorch_out_in, head_query_natural_key_natural)");
  Extraction x = officialOrFail(true);
  const std::string base = baseIdentity(x);
  std::map<std::pair<std::string, int64_t>, uint32_t> fullN;
  for (const json::Value &t : cfg["tensors"].array) {
    auto &n = fullN[{t["record"].str(), t["offset"].integer()}];
    n = std::max(n, (uint32_t)t["n1"].integer());
  }
  size_t put = 0;
  const auto tensorOf = [&](const std::string &name) -> const Tensor & {
    const auto it = s.tensors.find(name);
    if (it == s.tensors.end()) fail("the model has no tensor " + name);
    return it->second;
  };
  for (const json::Value &t : cfg["tensors"].array) {
    const std::string name = t["name"].str(), group = t["source_dtype"].str();
    const auto rec = x.byName.find(t["record"].str());
    if (rec == x.byName.end()) fail("no record " + t["record"].str() + " for " + name);
    uint8_t *r = x.bytes(x.records[rec->second]);
    const uint32_t length = x.records[rec->second].length, off = (uint32_t)t["offset"].integer();
    const uint32_t k0 = (uint32_t)t["k0"].integer(), k1 = (uint32_t)t["k1"].integer(), n0 = (uint32_t)t["n0"].integer(), n1 = (uint32_t)t["n1"].integer();
    const Tensor &ts = tensorOf(name);
    size_t count = 1;
    for (int64_t d : ts.shape) count *= (size_t)d;
    const bool native = ts.dtype != "F32" || group == "f32";
    const uint8_t *p = s.data(ts);
    const auto check = [&](uint64_t at, uint64_t bytes) {
      if (at + bytes > length) fail("the layout places " + name + " outside its record");
    };
    if (group == "e4") {
      const uint32_t N = fullN[{t["record"].str(), t["offset"].integer()}], outs = n1 - n0, ins = k1 - k0;
      if (count != (size_t)outs * ins) fail(name + " is not its shape");
      std::vector<float> f;
      if (!native) f = floats(s, ts);
      else if (ts.dtype != "F8_E4M3") fail(name + " is " + ts.dtype + ", not F8_E4M3 or F32");
      for (uint32_t n = 0; n < outs; n++)
        for (uint32_t k = 0; k < ins; k++) {
          const uint32_t at = matrixByte(off, k0 + k, n0 + n, N);
          check(at, 1);
          uint8_t code = native ? p[(size_t)n * ins + k] : 0;
          if (!native && !floatToE4m3(f[(size_t)n * ins + k], &code)) fail(name + " has a weight beyond what E4M3 holds (448)");
          r[at] = code;
        }
    } else if (group == "f16" || group == "f32") {
      const uint32_t width = group == "f16" ? 2 : 4;
      check(off, count * width);
      if (group == "f32") {
        if (ts.dtype != "F32") fail(name + " is not F32");
        std::memcpy(r + off, p, count * 4);
      } else {
        const std::vector<float> f = native ? std::vector<float>() : floats(s, ts);
        for (size_t i = 0; i < count; i++) {
          const uint16_t h = native ? (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8)) : floatToHalf(f[i]);
          r[off + 2 * i] = (uint8_t)h, r[off + 2 * i + 1] = (uint8_t)(h >> 8);
        }
      }
    } else if (group == "prior") {
      const uint32_t heads = (uint32_t)ts.shape[0];
      const std::vector<float> f = native ? std::vector<float>() : floats(s, ts);
      for (uint32_t h = 0; h < heads; h++)
        for (uint32_t q = 0; q < 64; q++)
          for (uint32_t k = 0; k < 64; k++) {
            const size_t i = ((size_t)h * 64 + q) * 64 + k;
            const uint32_t at = off + priorHalf(h, q, k) * 2;
            check(at, 2);
            const uint16_t v = native ? (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8)) : floatToHalf(f[i]);
            r[at] = (uint8_t)v, r[at + 1] = (uint8_t)(v >> 8);
          }
    } else if (group == "f16frag") {
      const uint32_t N = fullN[{t["record"].str(), t["offset"].integer()}], ins = k1 - k0;
      const std::vector<float> f = native ? std::vector<float>() : floats(s, ts);
      for (uint32_t n = n0; n < n1; n++)
        for (uint32_t k = 0; k < ins; k++) {
          const size_t i = (size_t)(n - n0) * ins + k;
          const uint32_t at = ((off >> 1) + packedF16WeightIndex(k, n, N)) * 2;
          check(at, 2);
          const uint16_t v = native ? (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8)) : floatToHalf(f[i]);
          r[at] = (uint8_t)v, r[at + 1] = (uint8_t)(v >> 8);
        }
    } else {
      fail(name + ": the group «" + group + "» is not known here");
    }
    put++;
  }
  for (const json::Value &o : cfg["opaque_vit_layer3"].array) {
    const Tensor &ts = tensorOf(o.str());
    const auto rec = x.byName.find("block" + o.str().substr(7, o.str().find('.', 7) - 7) + ".layer3.layer");
    if (rec != x.byName.end() && ts.end - ts.begin <= x.records[rec->second].length) std::memcpy(x.bytes(x.records[rec->second]), s.data(ts), ts.end - ts.begin);
  }
  writeExtraction(x, into, "canonical model " + baseName(file) + " packed");
  Conf c;
  c["format"] = "canonical", c["nvidia_weights"] = "yes", c["merged"] = std::to_string(put) + " canonical tensors";
  (void)base;   /* a canonical model is a whole model: the official extraction gave only the padding, so it does not tie it to that base */
  return c;
}

/* ---------- MLX-DLSS's «logical» weights (format dlssnr-logical-v*) ----------
   MLX-DLSS (github.com/iamwavecut/MLX-DLSS, Apache-2.0) decodes the extraction's packed records into ordinary tensors: K-by-N
   matrices (output = input @ weight) and f16/f32 vectors, 649 of them, named `blockN.layerM.<field>`; its fine-tunes (Bambushu's
   «Neural Re-Detailer») are published that way, in f16. Written from the facts its unpacker states (tools/unpack_dlssnr_weights.py,
   read for them, no code of it here): which field sits at which byte of a record, and how its matrices, f16 fragment matrices and
   attention biases are ordered. Each logical element is put back into its packed place, starting from the official extraction's
   bytes (the padding); matrices are rounded to E4M3 (nearest, ties to even; beyond 448 refused), f16 and f32 fields copied.
   PROVEN (docs/MODELS.md): tests/mlx_logical.py, a decoder of its own written the other way round (gathering), reads every one of
   the 649 tensors of the imported model back equal to the file's, and the official extraction decodes to the file's names and
   shapes with every tensor correlated above 0.995 with the fine-tune's. */
namespace logical {
enum Kind { E4, F16, F32 };
struct Field {
  std::string name;
  Kind kind = E4;
  std::vector<int64_t> shape;
  std::function<uint32_t(size_t)> at;   /* the byte in the record of the field's element i (row-major over `shape`) */
};
constexpr uint32_t kRowSource16[16] = {0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};
/* the byte of logical [k][n] of a K-by-N E4M3 matrix: QMMA B fragments in 32x32 tiles, k-major, or by 128 columns first */
uint32_t qmma(uint32_t k, uint32_t n, uint32_t K, uint32_t N, bool n128) {
  const uint32_t kf = k - k % 16 + kRowSource16[k % 16], kt = kf / 32, ki = kf % 32, nt = n / 32, ni = n % 32;
  const uint32_t tig = (ki % 16) / 4, e = ki % 4 + (ki >= 16 ? 4 : 0), group = ni % 8, t = ni / 8;
  const uint32_t within = e + 8 * (t % 2) + 16 * (group * 4 + tig) + 512 * (t / 2);
  const uint32_t tile = n128 ? ((nt / 4) * (K / 32) + kt) * 4 + nt % 4 : kt * (N / 32) + nt;
  return tile * 1024 + within;
}
/* the half of logical [k][n] of a 16-by-N f16 matrix (HMMA.16816 B fragments) */
uint32_t hmma(uint32_t k, uint32_t n) {
  const uint32_t nn = n % 16, lane = (nn % 8) * 4 + (k % 8) / 2, el = (nn / 8) * 4 + (k & 1) + (k >= 8 ? 2 : 0);
  return (n / 16) * 256 + lane * 8 + el;
}
struct Builder {
  std::vector<Field> fields;
  std::string prefix;
  void add(const std::string &n, Kind k, std::vector<int64_t> shape, std::function<uint32_t(size_t)> at) { fields.push_back({prefix + n, k, std::move(shape), std::move(at)}); }
  void matrix(const std::string &n, uint32_t off, uint32_t K, uint32_t N) {
    add(n, E4, {K, N}, [=](size_t i) { return off + qmma((uint32_t)(i / N), (uint32_t)(i % N), K, N, false); });
  }
  /* a qkv whose columns MLX-DLSS reorders from head-interleaved (head, q|k|v, channel) to (q|k|v, head, channel) */
  void qkv(const std::string &n, uint32_t off, uint32_t C, uint32_t heads) {
    const uint32_t hc = C / heads;
    add(n, E4, {C, 3 * C}, [=](size_t i) {
      const uint32_t c = (uint32_t)(i / (3 * C)), col = (uint32_t)(i % (3 * C)), t = col / C, h = (col % C) / hc, d = col % hc;
      return off + qmma(c, (h * 3 + t) * hc + d, C, 3 * C, false);
    });
  }
  void halves(const std::string &n, uint32_t off, std::vector<int64_t> shape) { add(n, F16, std::move(shape), [=](size_t i) { return off + (uint32_t)i * 2; }); }
  void f16(const std::string &n, uint32_t off, uint32_t count) { halves(n, off, {count}); }
  void f32(const std::string &n, uint32_t off, uint32_t count) { add(n, F32, {count}, [=](size_t i) { return off + (uint32_t)i * 4; }); }
};
struct Contract {
  uint32_t C = 0, hidden = 0, heads = 0;
};
/* the window blocks: channels, FFN width, heads */
bool contractOf(int b, Contract *c) {
  if ((b >= 0 && b <= 4) || (b >= 66 && b <= 70)) *c = {32, 128, 1};
  else if ((b >= 5 && b <= 8) || (b >= 62 && b <= 65)) *c = {64, 224, 2};
  else if ((b >= 9 && b <= 14) || (b >= 56 && b <= 61)) *c = {128, 384, 4};
  else if ((b >= 15 && b <= 22) || (b >= 48 && b <= 55)) *c = {256, 704, 8};
  else return false;
  return true;
}
void window(Builder &f, int block, const Contract &k) {
  const uint32_t C = k.C, hidden = k.hidden, heads = k.heads;
  const bool down = block == 4 || block == 8 || block == 14 || block == 22, up = block == 48 || block == 56 || block == 62 || block == 66;
  uint32_t off = 0;
  if (C >= 64) {
    /* the experts' expansion and their branch projections share one matrix of C rows and 4C+128 columns, by 128 columns first */
    const uint32_t G = C / 32, N = 4 * C + 128;
    f.add("ffn_expand_weight", E4, {G, 4, G, 32, 32}, [=](size_t i) {
      const uint32_t b = i % 32, a = (i / 32) % 32, in = (uint32_t)(i / 1024) % G, branch = (uint32_t)(i / (1024 * G)) % 4, head = (uint32_t)(i / (4096 * G));
      return qmma(in * 32 + a, (head * 4 + branch) * 32 + b, C, N, true);
    });
    f.add("ffn_branch_projection_weight", E4, {G, 4, 32, 32}, [=](size_t i) {
      const uint32_t b = i % 32, a = (i / 32) % 32, branch = (uint32_t)(i / 1024) % 4, head = (uint32_t)(i / 4096);
      return qmma(head * 32 + a, (4 * G + branch) * 32 + b, C, N, true);
    });
    off = C * N;
    f.matrix("ffn_output_projection_weight", off, C, C);
    off += C * C;
  } else {
    f.matrix("weight1", 0, C, hidden);
    off = C * hidden;
    f.matrix("weight2", off, hidden, C);
    off += hidden * C;
  }
  if (up) f.matrix("weight0", off, 2 * C, C), off += 2 * C * C;
  if (!up || C == 32) off += 16;
  if (block == 0) {
    const uint32_t at = off;
    f.add("input_adapter_weight", F16, {16, C}, [=](size_t i) { return at + hmma((uint32_t)(i / C), (uint32_t)(i % C)) * 2; });
    off += 16 * C * 2;
    f.f16("ffn_cos_skip", off, C);
    off += C * 2 + 16;
  } else {
    f.f16("ffn_cos_skip", off, C);
    off += C * 2;
  }
  if (block == 0) {
  } else if (up) {
    if (C == 32) off += 16;
    f.f16("sin", off, C);
    off += C * 2;
  } else if (block == 70) {
    f.f16("inp_merge_sin", off, C);
    f.f16("inp_merge_cos", off + C * 2, C);
    off += C * 4;
  } else {
    off += 16;
  }
  if (C >= 64) f.qkv("qkv_weight", off, C, heads);
  else f.matrix("qkv_weight", off, C, 3 * C);
  off += 3 * C * C;
  if (C >= 64) {
    const uint32_t at = off;
    f.add("attn_bias", F16, {heads, 64, 64}, [=](size_t i) { return at + priorHalf((uint32_t)(i / 4096), (uint32_t)(i / 64) % 64, (uint32_t)(i % 64)) * 2; });
  } else {
    f.halves("attn_bias", off, {heads, 64, 64});
  }
  off += heads * 4096 * 2;
  f.f32("attn_scale", off, heads);
  off = alignUp(off + heads * 4, 16);
  f.matrix("projection_weight", off, C, C);
  off += C * C;
  f.f16("attn_cos_skip", off, C);
  off += C * 2;
  if (down) {
    f.matrix("weight0", off, C, 2 * C);
  } else if (block == 70) {
    off += 16;
    for (const char *n : {"out_gain", "out_conv_weight"}) {   /* 16x16 fragments of which the first 4 output columns are used */
      const uint32_t at = off;
      f.add(n, F16, {16, 4}, [=](size_t i) { return at + hmma((uint32_t)(i / 4), (uint32_t)(i % 4)) * 2; });
      off += 512;
    }
  }
}
/* the fields of one record of the extraction */
std::vector<Field> fieldsOf(const Record &r) {
  Builder f;
  const int b = (int)r.block, l = (int)r.layer;
  f.prefix = "block" + std::to_string(b) + ".layer" + std::to_string(l) + ".";
  Contract k;
  if (r.parameter == "blend_scale") {
    f.f16("blend_scale", 0, 1);
  } else if (r.parameter != "layer") {
  } else if (l == 0 && contractOf(b, &k)) {
    window(f, b, k);
  } else if ((b >= 23 && b <= 30) || (b >= 40 && b <= 47)) {
    if (l == 0) {
      f.matrix("first_projection_weight", 0, 512, 512);
      f.add("group_expand_weight", E4, {8, 64, 256}, [](size_t i) { return 262144 + (uint32_t)(i / 16384) * 16384 + qmma((uint32_t)(i % 16384) / 256, (uint32_t)(i % 256), 64, 256, false); });
      f.add("group_project_weight", E4, {8, 256, 64}, [](size_t i) { return 393216 + (uint32_t)(i / 16384) * 16384 + qmma((uint32_t)(i % 16384) / 64, (uint32_t)(i % 64), 256, 64, false); });
    } else if (l == 1) {
      f.matrix("weight3", 0, 512, 512), f.f16("ffn_cos_skip", 262144, 512);
    } else if (l == 2) {
      f.qkv("qkv_weight", 0, 512, 16), f.halves("attn_bias", 786432, {16, 64, 64}), f.f32("attn_scale", 786432 + 131072, 16);
    } else if (l == 3) {
      f.matrix("projection_weight", 0, 512, 512), f.f16("attn_cos_skip", 262144, 512);
    } else if (l == 4 && b == 30) {
      f.matrix("weight", 0, 512, 1024);
    }
  } else if (b >= 31 && b <= 38) {
    if (l == 0) f.matrix("weight", 0, 1024, 4096);
    else if (l == 1) f.matrix("weight", 0, 4096, 1024), f.f16("ffn_cos_skip", 4096 * 1024, 1024);
    else if (l == 2) f.f32("attn_scale", 0, 32), f.qkv("qkv_weight", 128, 1024, 32);
    else if (l == 3) f.f16("attention_scalar", 0, 1);
    else if (l == 4) f.matrix("projection_weight", 0, 1024, 1024), f.f16("attn_cos_skip", 1024 * 1024, 1024);
  } else if (b == 39 && l == 0) {
    f.matrix("conv_weight", 0, 1024, 512), f.f16("inp_upsample_sin", 1024 * 512, 512);
  }
  return f.fields;
}
}  // namespace logical

/* MLX-DLSS's logical weights (a fine-tune of the network for macOS, Bambushu's «Neural Re-Detailer»): every tensor put back */
/* the network's layout with nothing in it (src/models/layout.h): what a model is packed into when there is no official
   extraction. Every byte of it that a logical model does not fill is padding, zero in the official extraction too */
Extraction templateExtraction() {
  Extraction x;
  x.dir = "(the network's layout)";
  const std::vector<shn::layout::Record> rs = shn::layout::records();
  for (const shn::layout::Stage &st : shn::layout::stages(rs)) {
    x.stageFiles.push_back({st.id, st.id + ".e4m3"});
    x.stages[st.id].assign(st.length, 0);
  }
  for (const shn::layout::Record &t : rs) {
    Record r;
    r.name = t.name, r.stage = t.stage, r.block = t.block, r.layer = t.layer, r.parameter = t.parameter, r.offset = t.offset, r.length = t.length;
    x.byName[r.name] = x.records.size();
    x.records.push_back(r);
  }
  return x;
}

Conf importLogical(const std::string &file, const std::string &into) {
  const SafeTensors s = readSafeTensors(file);
  const bool official = !officialDir().empty();
  Extraction x = official ? officialOrFail(true) : templateExtraction();
  std::vector<std::pair<const Record *, logical::Field>> all;
  for (const Record &r : x.records)
    for (logical::Field &f : logical::fieldsOf(r)) all.push_back({&r, std::move(f)});
  /* the file must be exactly the network's fields: no name missing, none more, every one its shape */
  std::map<std::string, bool> seen;
  for (const auto &[r, f] : all) {
    const auto t = s.tensors.find(f.name);
    if (t == s.tensors.end()) fail("it has no tensor " + f.name + ": it is not this network's logical weights (or another version of their layout)");
    if (t->second.shape != f.shape) fail("its tensor " + f.name + " is not the shape the network has");
    if (t->second.dtype != "F16" && t->second.dtype != "F32") fail("its tensor " + f.name + " is " + t->second.dtype + " (F16 and F32 are read)");
    seen[f.name] = true;
  }
  for (const auto &[name, t] : s.tensors)
    if (!seen.count(name)) fail("its tensor " + name + " is not one of the network's: another layout");
  size_t weights = 0, changed = 0;
  for (const auto &[r, f] : all) {
    const Tensor &t = s.tensors.at(f.name);
    uint8_t *bytes = x.bytes(*r);
    size_t count = 1;
    for (int64_t d : f.shape) count *= (size_t)d;
    const std::vector<float> v = floats(s, t);
    const uint8_t *raw = s.data(t);
    const uint32_t width = f.kind == logical::E4 ? 1 : f.kind == logical::F16 ? 2 : 4;
    for (size_t i = 0; i < count; i++) {
      const uint32_t at = f.at(i);
      if ((uint64_t)at + width > r->length) fail("the layout places " + f.name + " outside its record");
      if (f.kind == logical::E4) {
        uint8_t code;
        if (!floatToE4m3(v[i], &code)) fail(f.name + " has a weight beyond what E4M3 holds (448): refused, not clipped");
        if (code != bytes[at]) changed++;
        bytes[at] = code, weights++;
      } else if (f.kind == logical::F16) {
        const uint16_t h = t.dtype == "F16" ? (uint16_t)(raw[2 * i] | (raw[2 * i + 1] << 8)) : floatToHalf(v[i]);
        bytes[at] = (uint8_t)h, bytes[at + 1] = (uint8_t)(h >> 8);
      } else {
        std::memcpy(bytes + at, &v[i], 4);
      }
    }
  }
  writeExtraction(x, into, "MLX-DLSS logical weights " + baseName(file) + " packed",
                  official ? "the user's own official extraction" : "the network's layout, generated (no official extraction)");
  Conf c;
  c["format"] = "logical", c["nvidia_weights"] = "yes";
  c["merged"] = std::to_string(all.size()) + " tensors, " + std::to_string(weights) + " E4M3 weights" +
                (official ? ", " + std::to_string(changed) + " not the official ones" : ", packed into the network's layout (no official extraction)");
  return c;
}

int cmdImport(const std::vector<std::string> &args) {
  if (args.empty()) fail("import what? neural-models import <path> [--name N] [--training T] [--source S] [--author A] [--licence L] [--multiplier M]");
  Options o;
  std::string path = args[0];
  for (size_t i = 1; i + 1 < args.size(); i += 2) {
    const std::string &k = args[i], &v = args[i + 1];
    if (k == "--name") o.name = v;
    else if (k == "--training") o.training = v;
    else if (k == "--source") o.source = v;
    else if (k == "--author") o.author = v;
    else if (k == "--licence") o.licence = v;
    else if (k == "--multiplier") o.multiplier = std::atof(v.c_str());
    else fail("unknown option " + k);
  }
  if (o.name.empty()) o.name = nameFrom(path);
  if (!plainName(o.name)) fail("«" + o.name + "» will not do as a model's name (letters, digits, dot, dash and underscore; not «official»)");
  if (o.training != "" && o.training != "temporal" && o.training != "single-frame" && o.training != "unknown") fail("training is temporal, single-frame or unknown");
  if (o.multiplier <= 0.0 || o.multiplier > 4.0) fail("the multiplier goes from 0 to 4");
  const std::string into = modelsDir() + "/" + o.name, part = modelsDir() + "/." + o.name + ".importing";
  if (isDir(into)) fail("there is a model called «" + o.name + "» already: remove it first, or give another --name");
  removeTree(part);
  makeDirs(part);
  Conf c;
  try {
    std::string what = path;
    if (isDir(path) && isFile(path + "/manifest.json")) {
      /* an extraction: copied, after its shape is checked against the official one */
      Extraction other = readExtraction(path, true);
      const std::string dir = officialDir();
      if (!dir.empty()) sameShape(readExtraction(dir, false), other);
      else if (other.records.size() != 153) fail("it does not have the network's 153 weight records");
      writeExtraction(other, part, "an extraction imported from " + baseName(path));
      c["format"] = "extraction", c["nvidia_weights"] = "yes";
    } else if (isDir(path) && isFile(path + "/model.safetensors") && isFile(path + "/model_config.json")) {
      c = importCanonical(path + "/model.safetensors", path + "/model_config.json", part);
    } else if (isDir(path) && isFile(path + "/adapter.safetensors")) {
      c = mergeAdapter(path + "/adapter.safetensors", part, o);
    } else if (isFile(path) && path.size() > 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0) {
      const SafeTensors s = readSafeTensors(path);
      const auto schema = s.metadata.find("schema");
      const auto format = s.metadata.find("format");
      if (schema != s.metadata.end() && schema->second.rfind("dlssnr_lora", 0) == 0) c = mergeAdapter(path, part, o);
      else if (format != s.metadata.end() && format->second.rfind("dlssnr-logical-v", 0) == 0) c = importLogical(path, part);
      else if (isFile(dirName(path) + "/model_config.json")) c = importCanonical(path, dirName(path) + "/model_config.json", part);
      else fail("a .safetensors that is neither a DLSS-NR LoRA adapter, MLX-DLSS's logical weights nor a canonical model with its model_config.json beside it: its layout is not known here");
    } else if (isFile(path) && lower(baseName(path)).find(".dll") != std::string::npos) {
      fail("a nvngx_dlssnr.dll is not a model to import: `neural-models extract " + path + "` makes the official extraction from it");
    } else {
      fail("nothing to import there: a folder with manifest.json, a canonical model folder, or a .safetensors adapter");
    }
    /* the shape of what was written, as the plugin will check it */
    const std::string dir = officialDir();
    if (!dir.empty()) sameShape(readExtraction(dir, false), readExtraction(part, false));
    const Conf given = readConf(path + "/model.conf");   /* a folder may say what it is */
    const auto pick = [&](const std::string &mine, const char *key, const std::string &otherwise) {
      if (!mine.empty()) return mine;
      const auto it = given.find(key);
      return it != given.end() && !it->second.empty() ? it->second : otherwise;
    };
    std::string training = pick(o.training, "training", c["training"]);
    if (training.empty()) training = "unknown";
    writeConf(part + "/model.conf", {{"schema", "1"},
                                     {"name", o.name},
                                     {"format", c["format"]},
                                     {"source", pick(o.source, "source", "imported from " + baseName(what))},
                                     {"author", pick(o.author, "author", "")},
                                     {"licence", pick(o.licence, "licence", "")},
                                     {"network", "ht"},
                                     {"training", training},
                                     {"base_sha256", c["base_sha256"]},
                                     {"adapter_base_sha256", c["adapter_base_sha256"]},
                                     {"nvidia_weights", c["nvidia_weights"]},
                                     {"merged", c["merged"]},
                                     {"imported", today()}});
  } catch (...) {
    removeTree(part);
    throw;
  }
  if (::rename(part.c_str(), into.c_str()) != 0) {
    removeTree(part);
    fail("cannot put it in " + into);
  }
  std::printf("imported = %s\nformat = %s\nfolder = %s\nbytes = %llu\n%s", o.name.c_str(), c["format"].c_str(), into.c_str(), (unsigned long long)treeBytes(into),
              c["merged"].empty() ? "" : ("merged = " + c["merged"] + "\n").c_str());
  return 0;
}

/* whether the plugin will run it (the same checks as nrnet::compatible); empty: it will */
std::string refusalOf(const std::string &name) {
  const std::string dir = modelsDir() + "/" + name;
  const Conf c = readConf(dir + "/model.conf");
  if (c.empty()) return "it has no model.conf: import it again";
  if (c.count("schema") && c.at("schema") != "1") return "it was registered by a newer plugin: update the plugin";
  if (c.count("network") && c.at("network") != "ht") return "it is for another network than the 71-block one";
  try {
    const Extraction mine = readExtraction(dir, false);
    const std::string official = officialDir();
    if (official.empty()) {
      if (c.count("base_sha256") && !c.at("base_sha256").empty()) return "it is a change on the official model, which is not installed";
      return {};
    }
    const Extraction o = readExtraction(official, false);
    sameShape(o, mine);
    if (c.count("base_sha256") && !c.at("base_sha256").empty() && c.at("base_sha256") != baseIdentity(o))
      return "it was merged onto another official extraction than the one installed now: import it again";
    for (const auto &[id, file] : mine.stageFiles)
      if (!isFile(dir + "/model/" + file)) return "its stage file " + file + " is missing";
  } catch (const std::exception &e) {
    return e.what();
  }
  return {};
}

int cmdList() {
  const std::string official = officialDir();
  std::printf("model = official\n");
  if (official.empty()) {
    std::printf("installed = 0\n");
  } else {
    const Extraction o = readExtraction(official, false);
    std::string build, file;
    if (o.manifest.has("source")) {
      const json::Value &s = o.manifest["source"];
      if (s.has("build")) build = s["build"].str();
      if (s.has("file")) file = s["file"].str();
    }
    std::printf("installed = 1\nfolder = %s\nbytes = %llu\nsource = %s %s\nformat = extraction\ntraining = temporal\nnvidia_weights = yes\nremovable = %d\n",
                official.c_str(), (unsigned long long)treeBytes(official), file.c_str(), build.c_str(), official.rfind(pluginHome(), 0) == 0 ? 1 : 0);
  }
  for (const std::string &name : entries(modelsDir())) {
    if (name[0] == '.' || !isDir(modelsDir() + "/" + name)) continue;
    const Conf c = readConf(modelsDir() + "/" + name + "/model.conf");
    const std::string refusal = refusalOf(name);
    std::printf("\nmodel = %s\ninstalled = 1\nfolder = %s\nbytes = %llu\n", name.c_str(), (modelsDir() + "/" + name).c_str(),
                (unsigned long long)treeBytes(modelsDir() + "/" + name));
    for (const char *k : {"format", "source", "author", "licence", "training", "nvidia_weights", "merged", "imported"})
      if (c.count(k)) std::printf("%s = %s\n", k, c.at(k).c_str());
    std::printf("usable = %d\nrefusal = %s\nremovable = 1\n", refusal.empty() ? 1 : 0, refusal.c_str());
  }
  return 0;
}

int cmdRemove(const std::vector<std::string> &args) {
  if (args.empty()) fail("remove which model?");
  const std::string &name = args[0];
  const bool yes = std::find(args.begin(), args.end(), "--yes") != args.end();
  if (name == "official") {
    const std::string dir = officialDir();
    if (dir.empty()) fail("the official extraction is not installed");
    if (dir.rfind(pluginHome(), 0) != 0) fail("the official extraction in use is not the plugin's own (" + dir + "): it belongs to another program, remove it there");
    if (!yes) fail("the official extraction is removed only with --yes: the network has no model without it until it is extracted again");
    removeTree(dir);
    std::printf("removed = official\nfolder = %s\n", dir.c_str());
    return 0;
  }
  if (!plainName(name) || !isDir(modelsDir() + "/" + name)) fail("there is no model called «" + name + "»");
  removeTree(modelsDir() + "/" + name);
  std::printf("removed = %s\n", name.c_str());
  return 0;
}

/* ---------- the curated list ---------- */
struct Entry {
  std::string id;
  Conf c;
};
std::string indexPath() {
  if (const char *e = std::getenv("SPATIALHUB_NEURAL_MODEL_INDEX"); e && e[0]) return e;
  return selfDir() + "/models/index.conf";
}
std::vector<Entry> readIndex() {
  std::vector<Entry> out;
  std::istringstream in(readText(indexPath()));
  std::string line;
  while (std::getline(in, line)) {
    while (!line.empty() && std::isspace((unsigned char)line.back())) line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    if (line[0] == '[' && line.back() == ']') {
      out.push_back({line.substr(1, line.size() - 2), {}});
      continue;
    }
    const size_t eq = line.find('=');
    if (eq == std::string::npos || out.empty()) continue;
    std::string k = line.substr(0, eq), v = line.substr(eq + 1);
    while (!k.empty() && std::isspace((unsigned char)k.back())) k.pop_back();
    while (!v.empty() && std::isspace((unsigned char)v.front())) v.erase(v.begin());
    out.back().c[k] = v;
  }
  return out;
}
/* what may be fetched by this program, with its file and SHA-256 named and an https address:
     `download = auto`   an adapter that holds no NVIDIA weights (a LoRA): fetched on the user's click;
     `download = notice` a model derived from NVIDIA's weights that its author publishes himself (Rodolfo's decision, 6 Dec 2026):
                         never hosted or mirrored by SpatialHub, fetched from the author's own address only on the user's click,
                         after the panel has shown its notice (third party, derived from NVIDIA's DLSS weights, at the user's own
                         risk, and its author's terms); `download --accept` is what that click passes */
bool fetchable(const Conf &c) {
  const auto get = [&](const char *k) { return c.count(k) ? c.at(k) : std::string(); };
  if (get("url").rfind("https://", 0) != 0 || get("sha256").size() != 64) return false;
  if (get("download") == "auto") return get("nvidia_weights") == "no" && get("kind") == "lora";
  return get("download") == "notice";
}
bool withNotice(const Conf &c) { return c.count("download") && c.at("download") == "notice"; }
int cmdIndex() {
  for (const Entry &e : readIndex()) {
    std::printf("entry = %s\n", e.id.c_str());
    for (const auto &[k, v] : e.c) std::printf("%s = %s\n", k.c_str(), v.c_str());
    std::printf("fetchable = %d\nnotice = %d\n\n", fetchable(e.c) ? 1 : 0, fetchable(e.c) && withNotice(e.c) ? 1 : 0);
  }
  return 0;
}
/* a Civitai token of the user's, for an address on civitai.com that asks for one: CIVITAI_API_TOKEN, else
   ~/.config/spatialhub/civitai-token (one line). Never written by this program */
std::string civitaiToken() {
  if (const char *e = std::getenv("CIVITAI_API_TOKEN"); e && e[0]) return e;
  const char *xdg = std::getenv("XDG_CONFIG_HOME"), *home = std::getenv("HOME");
  const std::string dir = xdg && xdg[0] ? std::string(xdg) : std::string(home ? home : "") + "/.config";
  std::string t = readText(dir + "/spatialhub/civitai-token");
  while (!t.empty() && std::isspace((unsigned char)t.back())) t.pop_back();
  while (!t.empty() && std::isspace((unsigned char)t.front())) t.erase(t.begin());
  return t;
}
/* curl into `part`: https only (redirects too: Hugging Face and Civitai send the file from their storage), given up when slower
   than 10 kB/s for a minute. A header file (0600) carries a token, so that it is not on the command line */
bool fetch(const std::string &url, const std::string &part, const std::string &headerFile, int *status) {
  ::unlink(part.c_str());
  const pid_t pid = ::fork();
  if (pid == 0) {
    std::vector<const char *> a = {"curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https", "--retry", "2", "--connect-timeout", "20",
                                   "--speed-limit", "10000", "--speed-time", "60", "-A", "spatialhub-neural-models", "-o", part.c_str()};
    const std::string at = "@" + headerFile;
    if (!headerFile.empty()) a.push_back("-H"), a.push_back(at.c_str());
    a.push_back(url.c_str());
    a.push_back(nullptr);
    ::execvp("curl", (char *const *)a.data());
    ::_exit(127);
  }
  *status = 0;
  const bool ok = pid > 0 && ::waitpid(pid, status, 0) >= 0 && WIFEXITED(*status) && WEXITSTATUS(*status) == 0;
  if (!ok) ::unlink(part.c_str());
  return ok;
}
int cmdDownload(const std::vector<std::string> &args) {
  if (args.empty()) fail("download which entry of the list?");
  const bool accepted = std::find(args.begin(), args.end(), "--accept") != args.end();
  const std::vector<Entry> list = readIndex();
  const auto it = std::find_if(list.begin(), list.end(), [&](const Entry &e) { return e.id == args[0]; });
  if (it == list.end()) fail("the list has no entry «" + args[0] + "»");
  const Conf &c = it->c;
  const auto get = [&](const char *k) { return c.count(k) ? c.at(k) : std::string(); };
  if (!fetchable(c))
    fail(get("nvidia_weights") != "no" ? "it holds NVIDIA's weights (or a derivative of them) and its author does not publish a file this program can fetch. Its page: " +
                                             get("page") + "; put the file you get there in Descargas and use Importar" +
                                             (get("note").empty() ? std::string() : " (" + get("note") + ")")
                                       : "its author does not let it be downloaded by a program: get it from " + get("page") + " and use Importar" +
                                             (get("note").empty() ? std::string() : " (" + get("note") + ")"));
  if (withNotice(c) && !accepted)
    fail("it is a third party's model derived from NVIDIA's DLSS weights: it is fetched only once its notice has been accepted (download " + it->id + " --accept)");
  const std::string where = modelsDir() + "/.downloads", file = where + "/" + it->id + ".safetensors", part = file + ".part";
  makeDirs(where);
  /* the author's own address first; an address on Civitai that asks for a login only with the user's token */
  std::vector<std::string> urls = {get("url")};
  if (get("url_civitai").rfind("https://civitai.com/", 0) == 0) urls.push_back(get("url_civitai"));
  std::string why = "the download failed (is there a connection?)";
  bool got = false;
  for (const std::string &url : urls) {
    std::string header;
    if (url.rfind("https://civitai.com/", 0) == 0) {
      const std::string token = civitaiToken();
      if (token.empty()) {
        why += "; Civitai asks for a login to download it: put your Civitai API token in ~/.config/spatialhub/civitai-token";
        continue;
      }
      header = where + "/.civitai-header";
      const std::string line = "Authorization: Bearer " + token + "\n";
      const int fd = ::open(header.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (fd < 0 || ::write(fd, line.data(), line.size()) != (ssize_t)line.size()) {
        if (fd >= 0) ::close(fd);
        ::unlink(header.c_str());
        continue;
      }
      ::close(fd);
    }
    int status = 0;
    got = fetch(url, part, header, &status);
    if (!header.empty()) ::unlink(header.c_str());
    if (got) break;
    if (WIFEXITED(status) && WEXITSTATUS(status) == 127) fail("curl is not installed");
  }
  if (!got) fail(why);
  const std::vector<uint8_t> bytes = readBytes(part);
  const std::string sum = sha256Hex(bytes.data(), bytes.size());
  if (lower(sum) != lower(get("sha256"))) {
    ::unlink(part.c_str());
    fail("the file that came is not the one the list names (its SHA-256 is " + sum + "): it was not kept");
  }
  if (!get("bytes").empty() && std::to_string(bytes.size()) != get("bytes")) {
    ::unlink(part.c_str());
    fail("the file that came is not the size the list names: it was not kept");
  }
  ::rename(part.c_str(), file.c_str());
  std::vector<std::string> imp = {file, "--name", get("name").empty() ? it->id : get("name"), "--source", get("page").empty() ? get("url") : get("page")};
  for (const char *k : {"author", "licence", "training"})
    if (!get(k).empty()) imp.push_back(std::string("--") + k), imp.push_back(get(k));
  int r = 1;
  try {
    r = cmdImport(imp);
  } catch (...) {
    ::unlink(file.c_str());
    throw;
  }
  ::unlink(file.c_str());
  std::printf("sha256 = %s\n", sum.c_str());
  return r;
}

int cmdRecords() {
  for (const shn::layout::Record &r : shn::layout::records()) std::printf("%s %u %u %s\n", r.stage.c_str(), r.offset, r.length, r.name.c_str());
  return 0;
}

int cmdExtract(const std::vector<std::string> &args) {
  if (args.empty() || args[0].rfind("--", 0) == 0) fail("extract what? neural-models extract <nvngx_dlssnr.dll> [--out DIR] [--replace] [--check]");
  std::string out;
  bool replace = false, checkOnly = false;
  for (size_t i = 1; i < args.size(); i++) {
    if (args[i] == "--out" && i + 1 < args.size()) out = args[++i];
    else if (args[i] == "--replace") replace = true;
    else if (args[i] == "--check") checkOnly = true;
    else fail("unknown option " + args[i]);
  }
  if (checkOnly) {
    const shn::extract::Result r = shn::extract::check(args[0]);
    std::printf("build = %s\nverified = %d\nsha256 = %s\n", r.build.c_str(), r.verified ? 1 : 0, r.sha256.c_str());
    return 0;
  }
  const shn::extract::Result r = shn::extract::extract(args[0], out, replace);
  std::printf("state = %s\nfolder = %s\nbuild = %s\nverified = %d\nbytes = %llu\n", r.state.c_str(), r.folder.c_str(), r.build.c_str(), r.verified ? 1 : 0,
              (unsigned long long)r.bytes);
  return 0;
}

int cmdLayout() {
  for (const Matrix &m : matrices())
    std::printf("%s %s %u %u %u %u %u %u\n", m.name.c_str(), m.record.c_str(), m.offset, m.k0, m.k1, m.n0, m.n1, m.N);
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  if (args.empty()) {
    std::fprintf(stderr, "usage: neural-models list | check NAME | import PATH [options] | remove NAME [--yes] | index | download ID [--accept] | layout | records\n"
                         "                    | extract DLL [--out DIR] [--replace] [--check]\n");
    return 2;
  }
  const std::string cmd = args[0];
  args.erase(args.begin());
  try {
    if (cmd == "list") return cmdList();
    if (cmd == "check") {
      if (args.empty()) fail("check which model?");
      if (args[0] == "official") {
        std::printf(officialDir().empty() ? "usable = 0\nrefusal = the official extraction is not installed\n" : "usable = 1\n");
        return officialDir().empty() ? 1 : 0;
      }
      const std::string r = refusalOf(args[0]);
      std::printf("usable = %d\nrefusal = %s\n", r.empty() ? 1 : 0, r.c_str());
      return r.empty() ? 0 : 1;
    }
    if (cmd == "import") return cmdImport(args);
    if (cmd == "remove") return cmdRemove(args);
    if (cmd == "index") return cmdIndex();
    if (cmd == "download") return cmdDownload(args);
    if (cmd == "layout") return cmdLayout();
    if (cmd == "records") return cmdRecords();
    if (cmd == "extract") return cmdExtract(args);
    fail("unknown command «" + cmd + "»");
  } catch (const std::exception &e) {
    std::printf("error = %s\n", e.what());
    return 1;
  }
}
