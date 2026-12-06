#!/usr/bin/env python3
"""mlx_logical.py — a reader of MLX-DLSS's «logical» weights (safetensors, format `dlssnr-logical-v18`), for checking
`neural-models import` of such a file (src/models/models.cpp, importLogical) against an implementation of its own.

MLX-DLSS (github.com/iamwavecut/MLX-DLSS, Apache-2.0) turns the packed records of an extraction into ordinary K-by-N matrices
(output = input @ weight) and vectors; Bambushu's «Neural Re-Detailer» is a fine-tune published in that form. The layout
below was written from the facts its unpacker states (tools/unpack_dlssnr_weights.py, read for them; no code of it is here):
record by record, which tensor sits at which byte, and how each packed matrix, f16 fragment matrix and attention bias is
ordered. This program decodes an EXTRACTION folder (manifest.json + model/) into those logical tensors, gathering each element
from its packed place (the C++ importer does the opposite: it scatters each logical element into its place), and compares
them with a logical .safetensors file.

    tests/mlx_logical.py names EXTRACTION                      the tensors the extraction decodes to, with shape and dtype
    tests/mlx_logical.py compare EXTRACTION FILE.safetensors   every tensor of FILE against the extraction's: E4M3 matrices
                                                               rounded to E4M3 first (as the importer does), the rest exact
    tests/mlx_logical.py near EXTRACTION FILE.safetensors      how far FILE is from the extraction (a fine-tune of it is near)

Needs numpy. Run it with python3 -I."""
import json, struct, sys
import numpy as np

SRC16 = np.array([0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15])
CONTRACT = {}
for b in (*range(0, 5), *range(66, 71)): CONTRACT[b] = (32, 128, 1)
for b in (*range(5, 9), *range(62, 66)): CONTRACT[b] = (64, 224, 2)
for b in (*range(9, 15), *range(56, 62)): CONTRACT[b] = (128, 384, 4)
for b in (*range(15, 23), *range(48, 56)): CONTRACT[b] = (256, 704, 8)
DOWN, UP = {4, 8, 14, 22}, {48, 56, 62, 66}


def e4m3_table():
    t = np.zeros(256, np.float32)
    for c in range(256):
        e, m = (c >> 3) & 15, c & 7
        v = 0.0 if (c & 0x7F) == 0x7F else (m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
        t[c] = -v if c & 0x80 else v
    return t


E4 = e4m3_table()
E4_POS = np.array(sorted(set(abs(float(v)) for v in E4)), np.float64)


def round_e4m3(x):
    """the nearest E4M3 value, ties to the even code (the importer's rule); NaN beyond 448"""
    a = np.abs(x.astype(np.float64))
    i = np.searchsorted(E4_POS, a).clip(1, len(E4_POS) - 1)
    lo, hi = E4_POS[i - 1], E4_POS[i]
    # the even code: codes go up with the magnitude, so the even one is the one whose index in E4_POS is even
    pick_hi = (hi - a < a - lo) | ((hi - a == a - lo) & (i % 2 == 0))
    r = np.where(pick_hi, hi, lo)
    r = np.where(a <= E4_POS[0], 0.0, r)
    r = np.where(a > 448.0, np.nan, r)
    return (np.sign(x) * r).astype(np.float32)


# ---- where one element of each kind of field is ----
def qmma_index(K, N, n128):
    """byte of logical [k, n] of a K-by-N E4M3 matrix (QMMA B fragments; rows in the chained order)"""
    k = np.arange(K)[:, None]
    n = np.arange(N)[None, :]
    kf = k - k % 16 + SRC16[k % 16]
    kt, ki = kf // 32, kf % 32
    nt, ni = n // 32, n % 32
    tig, e = (ki % 16) // 4, ki % 4 + 4 * (ki >= 16)
    gid, t = ni % 8, ni // 8
    p = e + 8 * (t % 2) + 16 * (gid * 4 + tig) + 512 * (t // 2)
    KT, NT = K // 32, N // 32
    tile = ((nt // 4) * KT + kt) * 4 + nt % 4 if n128 else kt * NT + nt
    return tile * 1024 + p


def hmma_index(N):
    """half of logical [k, n] of a 16-by-N f16 matrix (HMMA.16816 B fragments)"""
    k = np.arange(16)[:, None]
    n = np.arange(N)[None, :]
    nn = n % 16
    lane = (nn % 8) * 4 + (k % 8) // 2
    el = (nn // 8) * 4 + (k & 1) + 2 * (k >= 8)
    return (n // 16) * 256 + lane * 8 + el


def token_tiled(t):
    x, y = t % 8, t // 8
    return (y // 4) * 32 + (x // 4) * 16 + (y % 4) * 4 + (x % 4)


def bias_index(H):
    """half of logical [h, query, key] (both row-major tokens) of a tiled attention bias"""
    h = np.arange(H)[:, None, None]
    q = token_tiled(np.arange(64))[None, :, None]
    kk = token_tiled(np.arange(64))[None, None, :]
    m, n = q % 16, kk % 16
    lane = (m % 8) * 4 + (n % 8) // 2
    el = (n // 8) * 4 + (m >= 8) * 2 + (n & 1)
    return h * 4096 + (q // 16) * 1024 + (kk // 16) * 256 + lane * 8 + el


# ---- a record as its fields ----
class Rec:
    def __init__(self, raw):
        self.raw = raw

    def mat(self, off, K, N, n128=False):
        return E4[self.raw[off + qmma_index(K, N, n128)]]

    def f16(self, off, count):
        return np.frombuffer(self.raw[off:off + 2 * count].tobytes(), "<f2").astype(np.float32)

    def f32(self, off, count):
        return np.frombuffer(self.raw[off:off + 4 * count].tobytes(), "<f4").copy()

    def halves(self, off, idx):
        return np.frombuffer(self.raw[off:].tobytes()[: (idx.max() + 1) * 2], "<f2")[idx].astype(np.float32)


def semantic_qkv(w, heads):
    C = w.shape[0]
    return w.reshape(C, heads, 3, C // heads).transpose(0, 2, 1, 3).reshape(C, 3 * C)


def standard(r, block, p, out, kinds):
    C, hidden, heads = CONTRACT[block]
    kind = "down" if block in DOWN else "up" if block in UP else "regular"
    off = 0
    def put(name, v, e4):
        out[p + name] = v
        kinds[p + name] = "e4" if e4 else "native"
    if C >= 64:
        G = C // 32
        g = r.mat(0, C, 4 * C + 128, True).reshape(C, 4 * G + 4, 32)
        put("ffn_expand_weight", np.stack([np.stack([np.stack([g[i * 32:(i + 1) * 32, o * 4 + b] for i in range(G)]) for b in range(4)]) for o in range(G)]), True)
        put("ffn_branch_projection_weight", np.stack([np.stack([g[o * 32:(o + 1) * 32, 4 * G + b] for b in range(4)]) for o in range(G)]), True)
        off = C * (4 * C + 128)
        put("ffn_output_projection_weight", r.mat(off, C, C), True)
        off += C * C
    else:
        put("weight1", r.mat(0, C, hidden), True)
        off = C * hidden
        put("weight2", r.mat(off, hidden, C), True)
        off += hidden * C
    if kind == "up":
        put("weight0", r.mat(off, 2 * C, C), True)
        off += 2 * C * C
    if kind != "up" or C == 32:
        off += 16
    if block == 0:
        put("input_adapter_weight", r.halves(off, hmma_index(C)), False)
        off += 16 * C * 2
        put("ffn_cos_skip", r.f16(off, C), False)
        off += C * 2 + 16
    else:
        put("ffn_cos_skip", r.f16(off, C), False)
        off += C * 2
    if block == 0:
        pass
    elif kind == "up":
        if C == 32:
            off += 16
        put("sin", r.f16(off, C), False)
        off += C * 2
    elif block == 70:
        put("inp_merge_sin", r.f16(off, C), False)
        put("inp_merge_cos", r.f16(off + 2 * C, C), False)
        off += 4 * C
    else:
        off += 16
    q = r.mat(off, C, 3 * C)
    put("qkv_weight", semantic_qkv(q, heads) if C >= 64 else q, True)
    off += 3 * C * C
    put("attn_bias", r.halves(off, bias_index(heads)) if C >= 64 else r.f16(off, heads * 4096).reshape(heads, 64, 64), False)
    off += heads * 4096 * 2
    put("attn_scale", r.f32(off, heads), False)
    off += heads * 4
    off = (off + 15) // 16 * 16
    put("projection_weight", r.mat(off, C, C), True)
    off += C * C
    put("attn_cos_skip", r.f16(off, C), False)
    off += C * 2
    if kind == "down":
        put("weight0", r.mat(off, C, 2 * C), True)
    elif block == 70:
        off += 16
        for name in ("out_gain", "out_conv_weight"):
            put(name, r.halves(off, hmma_index(16))[:, :4], False)
            off += 512


def decode(extraction):
    m = json.load(open(extraction + "/manifest.json"))
    stages = {s["id"]: np.fromfile(extraction + "/model/" + s["file"], np.uint8) for s in m["stages"]}
    out, kinds = {}, {}
    for t in m["tensors"]:
        raw = stages[t["stage"]][t["stageOffset"]:t["stageOffset"] + t["byteLength"]]
        r, b, l = Rec(raw), t["block"], t["layer"]
        p = "block%d.layer%d." % (b, l)
        def put(name, v, e4):
            out[p + name] = v
            kinds[p + name] = "e4" if e4 else "native"
        if t["parameter"] == "blend_scale":
            put("blend_scale", r.f16(0, 1), False)
        elif l == 0 and b in CONTRACT:
            standard(r, b, p, out, kinds)
        elif 23 <= b <= 30 or 40 <= b <= 47:
            if l == 0:
                put("first_projection_weight", r.mat(0, 512, 512), True)
                put("group_expand_weight", np.stack([r.mat(262144 + g * 16384, 64, 256) for g in range(8)]), True)
                put("group_project_weight", np.stack([r.mat(262144 + 8 * 16384 + g * 16384, 256, 64) for g in range(8)]), True)
            elif l == 1:
                put("weight3", r.mat(0, 512, 512), True)
                put("ffn_cos_skip", r.f16(262144, 512), False)
            elif l == 2:
                put("qkv_weight", semantic_qkv(r.mat(0, 512, 1536), 16), True)
                put("attn_bias", r.f16(786432, 16 * 4096).reshape(16, 64, 64), False)
                put("attn_scale", r.f32(786432 + 131072, 16), False)
            elif l == 3:
                put("projection_weight", r.mat(0, 512, 512), True)
                put("attn_cos_skip", r.f16(262144, 512), False)
            elif l == 4 and b == 30:
                put("weight", r.mat(0, 512, 1024), True)
        elif 31 <= b <= 38:
            if l == 0:
                put("weight", r.mat(0, 1024, 4096), True)
            elif l == 1:
                put("weight", r.mat(0, 4096, 1024), True)
                put("ffn_cos_skip", r.f16(4096 * 1024, 1024), False)
            elif l == 2:
                put("attn_scale", r.f32(0, 32), False)
                put("qkv_weight", semantic_qkv(r.mat(128, 1024, 3072), 32), True)
            elif l == 3:
                put("attention_scalar", r.f16(0, 1), False)
            elif l == 4:
                put("projection_weight", r.mat(0, 1024, 1024), True)
                put("attn_cos_skip", r.f16(1024 * 1024, 1024), False)
        elif b == 39 and l == 0:
            put("conv_weight", r.mat(0, 1024, 512), True)
            put("inp_upsample_sin", r.f16(1024 * 512, 512), False)
    return out, kinds


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = np.fromfile(f, np.uint8)
    meta = header.pop("__metadata__", {})
    out = {}
    for k, v in header.items():
        a, b = v["data_offsets"]
        dt = {"F16": "<f2", "F32": "<f4"}[v["dtype"]]
        out[k] = np.frombuffer(data[a:b].tobytes(), dt).reshape(v["shape"]).astype(np.float32)
    return out, meta


def main():
    cmd, extraction = sys.argv[1], sys.argv[2]
    mine, kinds = decode(extraction)
    if cmd == "names":
        for k in sorted(mine):
            print(k, list(mine[k].shape), kinds[k])
        print("tensors", len(mine))
        return 0
    theirs, meta = read_safetensors(sys.argv[3])
    print("format", meta.get("format"), "tensors", len(theirs), "decoded", len(mine))
    missing, extra = sorted(set(mine) - set(theirs)), sorted(set(theirs) - set(mine))
    shapes = [k for k in mine if k in theirs and list(mine[k].shape) != list(theirs[k].shape)]
    print("missing", missing[:5], len(missing), "extra", extra[:5], len(extra), "shape_mismatch", shapes[:5], len(shapes))
    bad = len(missing) + len(extra) + len(shapes)
    if cmd == "compare":
        for k in sorted(mine):
            if k not in theirs or k in shapes:
                continue
            want = round_e4m3(theirs[k]) if kinds[k] == "e4" else theirs[k]
            diff = int(np.count_nonzero(~np.isclose(mine[k], want, rtol=0, atol=0, equal_nan=True)))
            if diff:
                bad += 1
                print("DIFFERS", k, diff, "of", mine[k].size)
        print("result", "equal" if bad == 0 else "DIFFERENT")
        return 0 if bad == 0 else 1
    # near: how much of FILE is the extraction's
    tot = same = 0
    worst = []
    for k in sorted(mine):
        if k not in theirs or k in shapes:
            continue
        a, b = mine[k].ravel().astype(np.float64), theirs[k].ravel().astype(np.float64)
        if kinds[k] == "e4":
            rb = round_e4m3(theirs[k]).ravel()
            eq = int(np.count_nonzero(rb == a))
            tot += a.size
            same += eq
        c = float(np.corrcoef(a, b)[0, 1]) if a.size > 1 and a.std() > 0 and b.std() > 0 else float("nan")
        rel = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))
        worst.append((c, rel, k, kinds[k]))
    worst.sort(key=lambda w: (2.0 if w[0] != w[0] else w[0], -w[1]))
    for c, rel, k, kind in worst[:12]:
        print("least alike %-52s corr %.4f rel_diff %.4f %s" % (k, c, rel, kind))
    print("e4m3 weights equal to the extraction's after rounding: %d of %d (%.2f %%)" % (same, tot, 100.0 * same / max(tot, 1)))
    print("lowest corr %.5f, median rel_diff %.5f, largest rel_diff %.5f" % (np.nanmin([w[0] for w in worst]), np.median([w[1] for w in worst]), max(w[1] for w in worst)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
