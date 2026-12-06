/* extract.cpp — the official model, extracted from the user's own nvngx_dlssnr.dll (docs/MODELS.md, «The extractor»).

   Written from the file itself (a PE32+ DLL) and the documented extraction layout (src/models/layout.h); no code of any
   other extractor is here. What the DLL holds, MEASURED on build 310.8.0.0 (docs/MODELS.md says how):

     PE resource type 10 (RT_RCDATA), name "WEIGHTS_HT", language 1033: one container, little-endian,
       u64  total        the container's size in bytes, this field included (= the resource's size)
       then 153 entries, one per weight record, sorted by name as strings (block0, block1, block10, ...):
         u64  nameLength
         char name[nameLength]     `blockN.layerM.parameter`, as the extraction's manifest names it
         u64  size                 the bytes after this field to the next entry: dataLength + 40
         u64  size again
         u64  dataLength           the record's bytes, as they go into its stage file
         u32  1
         u8   data[dataLength]
         u64  0, u64 1, u32 dataLength / 2   (a one-dimensional shape in halves, as read)
   The record bytes are stored as they are run: an extraction is those bytes placed at their records' offsets in their
   stages, zero between them. Every field above is checked, and every name and length against the network's layout:
   another build that changed any of it is refused, not guessed at.

   The manifest is written as Neural Forge's `extract-model` writes it (the same keys, order, indentation and upper-case
   SHA-256s), so the folder is byte for byte that extraction and its identity (the stages' SHA-256s) is the same. */
#include "extract.h"

#include <ftw.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#include "layout.h"
#include "sha256.h"
#include "spatialhub/neural_extract.h"

namespace shn::extract {
namespace {

[[noreturn]] void fail(const std::string &why) { throw std::runtime_error(why); }

/* the builds whose extraction is known: the DLL's SHA-256 (no weight, only the file's identity) */
struct Known {
  const char *build, *sha256;
};
constexpr Known kKnown[] = {
    {"310.8.0.0", "e67dee209320cdafe0e93e45675d7aa34323a53acc57a72b2e40a181581c989a"},
};
/* the NGX exports a DLSS feature DLL has; all of them must be there */
constexpr const char *kExports[] = {"NVSDK_NGX_VULKAN_Init", "NVSDK_NGX_VULKAN_CreateFeature", "NVSDK_NGX_VULKAN_EvaluateFeature",
                                    "NVSDK_NGX_D3D12_CreateFeature", "NVSDK_NGX_GetSnippetVersion"};
constexpr uint64_t kMaxDll = 1ull << 30;

std::vector<uint8_t> readFile(const std::string &path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) fail("cannot read " + path + ": " + std::strerror(errno));
  if (!S_ISREG(st.st_mode)) fail(path + " is not a file");
  if ((uint64_t)st.st_size > kMaxDll) fail(path + " is larger than any nvngx_dlssnr.dll (1 GiB)");
  std::ifstream in(path, std::ios::binary);
  std::vector<uint8_t> b((size_t)st.st_size);
  if (!in.read((char *)b.data(), (std::streamsize)b.size())) fail("cannot read " + path);
  return b;
}
std::string upper(std::string s) {
  for (char &c : s) c = (char)std::toupper((unsigned char)c);
  return s;
}
std::string baseName(const std::string &p) {
  const size_t s = p.find_last_of('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}

/* ---------- the PE file ---------- */
struct Pe {
  const std::vector<uint8_t> &d;
  struct Section {
    uint32_t va, vsize, raw, rsize;
  };
  std::vector<Section> sections;
  uint32_t dirRva[16] = {}, dirSize[16] = {};

  explicit Pe(const std::vector<uint8_t> &bytes) : d(bytes) {}
  template <class T> T at(uint64_t off) const {
    if (off + sizeof(T) > d.size()) fail("it is cut short: not a whole DLL");
    T v;
    std::memcpy(&v, d.data() + off, sizeof(T));
    return v;
  }
  /* the file offset of `size` bytes at `rva`, all inside one section's file data */
  uint64_t offset(uint32_t rva, uint64_t size) const {
    for (const Section &s : sections)
      if (rva >= s.va && (uint64_t)rva + size <= (uint64_t)s.va + std::max(s.vsize, s.rsize)) {
        const uint64_t off = (uint64_t)s.raw + (rva - s.va);
        if (off + size > (uint64_t)s.raw + s.rsize || off + size > d.size()) fail("a part of it points outside the file");
        return off;
      }
    fail("a part of it points outside its sections");
  }
  std::string cString(uint32_t rva) const {
    const uint64_t off = offset(rva, 1);
    std::string s;
    for (uint64_t i = off; i < d.size() && d[i] && s.size() < 256; i++) s += (char)d[i];
    return s;
  }

  void parseHeaders() {
    if (d.size() < 0x200 || d[0] != 'M' || d[1] != 'Z') fail("it is not a Windows DLL (no MZ header)");
    const uint32_t pe = at<uint32_t>(0x3c);
    if (at<uint32_t>(pe) != 0x00004550u) fail("it is not a Windows DLL (no PE header)");
    const uint16_t machine = at<uint16_t>(pe + 4), count = at<uint16_t>(pe + 6), optSize = at<uint16_t>(pe + 20), flags = at<uint16_t>(pe + 22);
    if (machine != 0x8664) fail("it is not a 64-bit x86 DLL (machine 0x" + hex(machine) + ")");
    if (!(flags & 0x2000)) fail("it is a program, not a DLL");
    const uint64_t opt = pe + 24;
    if (at<uint16_t>(opt) != 0x20b) fail("it is not a PE32+ (64-bit) DLL");
    const uint32_t dirs = at<uint32_t>(opt + 108);
    for (uint32_t i = 0; i < 16 && i < dirs; i++) dirRva[i] = at<uint32_t>(opt + 112 + 8 * i), dirSize[i] = at<uint32_t>(opt + 116 + 8 * i);
    const uint64_t table = opt + optSize;
    for (uint16_t i = 0; i < count; i++) {
      const uint64_t s = table + 40ull * i;
      sections.push_back({at<uint32_t>(s + 12), at<uint32_t>(s + 8), at<uint32_t>(s + 20), at<uint32_t>(s + 16)});
    }
  }
  static std::string hex(uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof b, "%x", v);
    return b;
  }
  std::set<std::string> exports() const {
    std::set<std::string> out;
    if (!dirRva[0]) return out;
    const uint64_t e = offset(dirRva[0], 40);
    const uint32_t names = at<uint32_t>(e + 24), table = at<uint32_t>(e + 32);
    if (names > 100000) fail("its export table is not one");
    const uint64_t t = offset(table, 4ull * names);
    for (uint32_t i = 0; i < names; i++) out.insert(cString(at<uint32_t>(t + 4ull * i)));
    return out;
  }
  /* the first leaf of the resource tree under type `type` (an id, or a name when `name` is set), any language */
  struct Leaf {
    uint64_t off = 0;
    uint32_t size = 0;
    bool found = false;
  };
  std::u16string resName(uint64_t base, uint32_t o) const {
    const uint16_t n = at<uint16_t>(base + o);
    std::u16string s;
    for (uint16_t i = 0; i < n; i++) s += (char16_t)at<uint16_t>(base + o + 2 + 2ull * i);
    return s;
  }
  Leaf resource(uint32_t type, const char *name) const {
    Leaf leaf;
    if (!dirRva[2]) return leaf;
    const uint64_t base = offset(dirRva[2], 16);
    /* one level: the entry that matches `match` (an id, or a name); a directory offset, or 0 */
    const auto entry = [&](uint32_t dir, bool byName, uint32_t id, const std::u16string &want, uint32_t *out) {
      const uint16_t named = at<uint16_t>(base + dir + 12), ids = at<uint16_t>(base + dir + 14);
      for (uint32_t i = 0; i < (uint32_t)named + ids; i++) {
        const uint32_t key = at<uint32_t>(base + dir + 16 + 8ull * i), to = at<uint32_t>(base + dir + 20 + 8ull * i);
        const bool isName = key & 0x80000000u;
        if (byName ? (isName && resName(base, key & 0x7fffffffu) == want) : (!isName && key == id) || id == ~0u) {
          *out = to;
          return true;
        }
      }
      return false;
    };
    std::u16string want;
    for (const char *c = name ? name : ""; *c; c++) want += (char16_t)*c;
    uint32_t to = 0;
    if (!entry(0, false, type, {}, &to) || !(to & 0x80000000u)) return leaf;
    if (!entry(to & 0x7fffffffu, name != nullptr, ~0u, want, &to) || !(to & 0x80000000u)) return leaf;
    if (!entry(to & 0x7fffffffu, false, ~0u, {}, &to) || (to & 0x80000000u)) return leaf;   /* the first language */
    const uint32_t rva = at<uint32_t>(base + to), size = at<uint32_t>(base + to + 4);
    leaf.off = offset(rva, size), leaf.size = size, leaf.found = true;
    return leaf;
  }
};

/* ---------- what the DLL holds ---------- */
struct Read {
  std::string build, sha256;
  bool verified = false;
  std::map<std::string, std::pair<uint64_t, uint64_t>> records;   /* name: offset in the DLL, length */
};

std::string versionOf(const Pe &pe) {
  const Pe::Leaf v = pe.resource(16, nullptr);
  if (!v.found || v.size < 92) fail("it has no version resource: not one of NVIDIA's DLSS DLLs");
  std::u16string key;
  for (int i = 0; i < 15; i++) key += (char16_t)pe.at<uint16_t>(v.off + 6 + 2 * i);
  if (key != u"VS_VERSION_INFO" || pe.at<uint32_t>(v.off + 40) != 0xfeef04bdu) fail("its version resource is not one");
  const uint32_t ms = pe.at<uint32_t>(v.off + 48), ls = pe.at<uint32_t>(v.off + 52);
  /* InternalName DLSSNR, somewhere in its strings */
  const std::u16string want = u"DLSSNR";
  bool named = false;
  for (uint64_t o = v.off; o + 2 * want.size() <= v.off + v.size && !named; o += 2) {
    named = true;
    for (size_t i = 0; i < want.size() && named; i++) named = pe.at<uint16_t>(o + 2 * i) == want[i];
  }
  if (!named) fail("its version resource does not name DLSSNR: it is another NVIDIA DLL (nvngx_dlssnr.dll is the one)");
  return std::to_string(ms >> 16) + "." + std::to_string(ms & 0xffff) + "." + std::to_string(ls >> 16) + "." + std::to_string(ls & 0xffff);
}

Read readDll(const std::vector<uint8_t> &d) {
  Pe pe(d);
  pe.parseHeaders();
  const std::set<std::string> ex = pe.exports();
  for (const char *e : kExports)
    if (!ex.count(e)) fail(std::string("it does not export ") + e + ": not an NGX feature DLL");
  Read r;
  r.build = versionOf(pe);
  if (r.build.rfind("310.", 0) != 0) fail("it is build " + r.build + "; this extractor reads build 310.x, the network the plugin runs");
  r.sha256 = sha256Hex(d.data(), d.size());
  for (const Known &k : kKnown) r.verified = r.verified || (r.build == k.build && upper(r.sha256) == upper(k.sha256));

  const Pe::Leaf w = pe.resource(10, "WEIGHTS_HT");
  if (!w.found) fail("it has no WEIGHTS_HT resource: no weights of the network in it");
  const uint64_t end = w.off + w.size;
  if (pe.at<uint64_t>(w.off) != w.size) fail("its WEIGHTS_HT resource does not say its own size: a layout this extractor does not know");
  std::map<std::string, uint32_t> want;
  for (const layout::Record &rec : layout::records()) want[rec.name] = rec.length;
  uint64_t p = w.off + 8;
  while (p < end) {
    const uint64_t n = pe.at<uint64_t>(p);
    if (n == 0 || n > 128 || p + 8 + n > end) fail("an entry of WEIGHTS_HT has no name: a layout this extractor does not know");
    const std::string name((const char *)d.data() + p + 8, (size_t)n);
    p += 8 + n;
    const uint64_t size = pe.at<uint64_t>(p), again = pe.at<uint64_t>(p + 8), length = pe.at<uint64_t>(p + 16);
    const uint32_t one = pe.at<uint32_t>(p + 24);
    if (size != again || size != length + 40 || one != 1 || p + 8 + size > end)
      fail("the entry " + name + " of WEIGHTS_HT is not laid out as known: a layout this extractor does not know");
    const uint64_t tail = p + 28 + length;
    if (pe.at<uint64_t>(tail) != 0 || pe.at<uint64_t>(tail + 8) != 1 || (uint64_t)pe.at<uint32_t>(tail + 16) * 2 != length)
      fail("the entry " + name + " of WEIGHTS_HT does not end as known: a layout this extractor does not know");
    const auto it = want.find(name);
    if (it == want.end()) fail("WEIGHTS_HT has a record " + name + " that the network does not: another network or build");
    if (it->second != length) fail("the record " + name + " is " + std::to_string(length) + " bytes, the network's is " + std::to_string(it->second));
    if (!r.records.emplace(name, std::make_pair(p + 28, length)).second) fail("WEIGHTS_HT has the record " + name + " twice");
    p += 8 + size;
  }
  if (p != end) fail("WEIGHTS_HT does not end where it says");
  if (r.records.size() != want.size())
    fail("WEIGHTS_HT has " + std::to_string(r.records.size()) + " records, the network " + std::to_string(want.size()));
  return r;
}

/* JSON string: what Python's json.dumps writes (ASCII, \uXXXX for anything else) */
std::string jsonString(const std::string &s) {
  std::string o = "\"";
  for (size_t i = 0; i < s.size();) {
    uint32_t c = (unsigned char)s[i];
    int more = c < 0x80 ? 0 : (c >> 5) == 6 ? 1 : (c >> 4) == 14 ? 2 : (c >> 3) == 30 ? 3 : -1;
    if (more < 0 || i + more >= s.size() + (more ? 0 : 1)) more = 0, c = 0xfffd;
    else if (more) {
      c &= 0x3f >> more;
      for (int k = 1; k <= more; k++) c = (c << 6) | ((unsigned char)s[i + k] & 0x3f);
    }
    i += 1 + more;
    char b[16];
    if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (c == '\b') o += "\\b";
    else if (c == '\f') o += "\\f";
    else if (c >= 0x20 && c < 0x80) o += (char)c;
    else if (c < 0x10000) std::snprintf(b, sizeof b, "\\u%04x", c), o += b;
    else {
      c -= 0x10000;
      std::snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xd800 + (c >> 10), 0xdc00 + (c & 0x3ff)), o += b;
    }
  }
  return o + "\"";
}

void writeAll(const std::string &path, const std::vector<uint8_t> &b) {
  FILE *f = std::fopen(path.c_str(), "wb");
  if (!f) fail("cannot write " + path + ": " + std::strerror(errno));
  const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
  if (std::fclose(f) != 0 || !ok) fail("cannot write " + path + " (is the disk full?)");
}
bool isFile(const std::string &p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
bool exists(const std::string &p) {
  struct stat st {};
  return ::lstat(p.c_str(), &st) == 0;
}
void makeDirs(const std::string &p) {
  std::string cur;
  for (size_t i = 0; i <= p.size(); i++)
    if (i == p.size() || p[i] == '/') {
      if (!cur.empty() && ::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) fail("cannot make " + cur + ": " + std::strerror(errno));
      if (i < p.size()) cur += '/';
    } else {
      cur += p[i];
    }
}
void removeTree(const std::string &p) {
  if (!exists(p)) return;
  const auto one = [](const char *path, const struct stat *, int, struct FTW *) { return ::remove(path); };
  if (::nftw(p.c_str(), one, 16, FTW_DEPTH | FTW_PHYS) != 0) fail("cannot remove " + p + ": " + std::strerror(errno));
}
std::string readText(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}

}  // namespace

std::string defaultOut() {
  const char *x = std::getenv("XDG_DATA_HOME");
  const char *h = std::getenv("HOME");
  const std::string data = x && x[0] == '/' ? std::string(x) : std::string(h ? h : "") + "/.local/share";
  return data + "/spatialhub/plugins/neural/model/full";
}

Result check(const std::string &dll) {
  const std::vector<uint8_t> d = readFile(dll);
  const Read r = readDll(d);
  Result out;
  out.build = r.build, out.sha256 = r.sha256, out.verified = r.verified;
  return out;
}

Result extract(const std::string &dll, const std::string &outDir, bool replace) {
  const std::string out = outDir.empty() ? defaultOut() : outDir;
  if (out.empty() || out == "/") fail("no folder to extract into");
  const std::vector<uint8_t> d = readFile(dll);
  const Read r = readDll(d);

  /* the stages: every record's bytes at its offset, zero between */
  const std::vector<layout::Record> recs = layout::records();
  const std::vector<layout::Stage> stages = layout::stages(recs);
  std::map<std::string, std::vector<uint8_t>> bytes;
  for (const layout::Stage &s : stages) bytes[s.id].assign(s.length, 0);
  uint64_t total = 0;
  for (const layout::Record &rec : recs) {
    const auto &[off, length] = r.records.at(rec.name);
    std::memcpy(bytes[rec.stage].data() + rec.offset, d.data() + off, (size_t)length);
    total += length;
  }

  /* the manifest, as Neural Forge writes it */
  std::string m = "{\n  \"source\": {\n    \"file\": " + jsonString(baseName(dll)) + ",\n    \"build\": " + jsonString(r.build) +
                  ",\n    \"sha256\": \"" + upper(r.sha256) + "\",\n    \"resource\": \"WEIGHTS_HT\",\n    \"verified\": " +
                  (r.verified ? "true" : "false") + "\n  },\n  \"network\": \"full\",\n  \"totals\": {\n    \"blockCount\": " +
                  std::to_string(layout::kBlocks) + ",\n    \"tensorCount\": " + std::to_string(recs.size()) + ",\n    \"byteLength\": " +
                  std::to_string(total) + "\n  },\n  \"stages\": [\n";
  for (size_t i = 0; i < stages.size(); i++) {
    const std::vector<uint8_t> &b = bytes[stages[i].id];
    m += "    {\n      \"id\": \"" + stages[i].id + "\",\n      \"file\": \"" + stages[i].id + ".e4m3\",\n      \"packedByteLength\": " +
         std::to_string(b.size()) + ",\n      \"sha256\": \"" + upper(sha256Hex(b.data(), b.size())) + "\"\n    }" + (i + 1 < stages.size() ? "," : "") + "\n";
  }
  m += "  ],\n  \"tensors\": [\n";
  for (size_t i = 0; i < recs.size(); i++) {
    const layout::Record &t = recs[i];
    m += "    {\n      \"name\": \"" + t.name + "\",\n      \"block\": " + std::to_string(t.block) + ",\n      \"layer\": " + std::to_string(t.layer) +
         ",\n      \"parameter\": \"" + t.parameter + "\",\n      \"stage\": \"" + t.stage + "\",\n      \"stageOffset\": " + std::to_string(t.offset) +
         ",\n      \"byteLength\": " + std::to_string(t.length) + "\n    }" + (i + 1 < recs.size() ? "," : "") + "\n";
  }
  m += "  ]\n}\n";

  Result res;
  res.build = r.build, res.sha256 = r.sha256, res.verified = r.verified, res.folder = out;
  res.bytes = m.size();
  for (const auto &[id, b] : bytes) res.bytes += b.size();

  /* the same extraction already there: nothing to do. Another one: kept unless replace */
  if (exists(out)) {
    bool same = readText(out + "/manifest.json") == m;
    for (const layout::Stage &s : stages) same = same && isFile(out + "/model/" + s.id + ".e4m3");
    if (same) {
      res.state = "unchanged";
      return res;
    }
    if (!replace) fail("there is another extraction in " + out + " already: replace it with --replace");
  }
  const std::string part = out + ".extracting", old = out + ".old";
  removeTree(part);
  try {
    makeDirs(part + "/model");
    for (const layout::Stage &s : stages) writeAll(part + "/model/" + s.id + ".e4m3", bytes[s.id]);
    writeAll(part + "/manifest.json", std::vector<uint8_t>(m.begin(), m.end()));
    removeTree(old);
    if (exists(out) && ::rename(out.c_str(), old.c_str()) != 0) fail("cannot move the old extraction aside: " + std::string(std::strerror(errno)));
    if (::rename(part.c_str(), out.c_str()) != 0) {
      const std::string why = std::strerror(errno);
      if (exists(old)) ::rename(old.c_str(), out.c_str());
      fail("cannot put it in " + out + ": " + why);
    }
    removeTree(old);
  } catch (...) {
    try {
      removeTree(part);
    } catch (...) {
    }
    throw;
  }
  res.state = "extracted";
  return res;
}

}  // namespace shn::extract

/* ---------- the C entry points (include/spatialhub/neural_extract.h) ---------- */
namespace {
void put(char *message, size_t size, const std::string &text) {
  if (!message || !size) return;
  const size_t n = std::min(size - 1, text.size());
  std::memcpy(message, text.data(), n);
  message[n] = 0;
}
}  // namespace

extern "C" {
SHN_EXTRACT_EXPORT int shn_extract_abi(void) { return SHN_EXTRACT_ABI; }

SHN_EXTRACT_EXPORT int shn_extract_dlssnr(const char *dll_path, const char *out_dir, int replace, char *message, size_t message_size) {
  try {
    if (!dll_path || !dll_path[0]) throw std::runtime_error("no DLL named");
    const shn::extract::Result r = shn::extract::extract(dll_path, out_dir ? out_dir : "", replace != 0);
    put(message, message_size,
        "state = " + r.state + "\nfolder = " + r.folder + "\nbuild = " + r.build + "\nverified = " + (r.verified ? "1" : "0") + "\nbytes = " + std::to_string(r.bytes) + "\n");
    return 0;
  } catch (const std::exception &e) {
    put(message, message_size, std::string("error = ") + e.what() + "\n");
  } catch (...) {
    put(message, message_size, "error = out of memory\n");
  }
  return 1;
}

SHN_EXTRACT_EXPORT int shn_check_dlssnr(const char *dll_path, char *message, size_t message_size) {
  try {
    if (!dll_path || !dll_path[0]) throw std::runtime_error("no DLL named");
    const shn::extract::Result r = shn::extract::check(dll_path);
    put(message, message_size, "build = " + r.build + "\nverified = " + (r.verified ? "1" : "0") + "\nsha256 = " + r.sha256 + "\n");
    return 0;
  } catch (const std::exception &e) {
    put(message, message_size, std::string("error = ") + e.what() + "\n");
  } catch (...) {
    put(message, message_size, "error = out of memory\n");
  }
  return 1;
}
}
