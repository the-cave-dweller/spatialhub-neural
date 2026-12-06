#!/usr/bin/env python3
"""make_lora.py — a synthetic DLSS-NR LoRA adapter, in the layout musubi-tuner documents for its adapter.safetensors (schema
dlssnr_lora_v2: FP32 `adapters.<i>.lora_down` [rank, in] and `adapters.<i>.lora_up` [out, rank], targets and their rank and
alpha in the metadata). For tests of `neural-models import` only: its values are random, small, and mean nothing.

    tests/make_lora.py OUT.safetensors [--profile vit_only|small] [--rank 4] [--scale 0.02] [--seed 1] [--cc]

--profile small: two targets (block 31's qkv and block 66's attention projection); vit_only: musubi's own first profile
(blocks 31-38: qkv, attention projection, FFN expand and contract). --cc writes a «CC» network's adapter (to be refused).
Needs numpy. Written from the documented layout; no code of musubi-tuner is here."""
import argparse, json, struct
import numpy as np

SHAPES = {"attn.qkv.weight": (3072, 1024), "attn.proj.weight": (1024, 1024), "ffn.fc1.weight": (4096, 1024), "ffn.fc2.weight": (1024, 4096)}

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--profile", default="small")
ap.add_argument("--rank", type=int, default=4)
ap.add_argument("--scale", type=float, default=0.02)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--cc", action="store_true")
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
targets = []
if a.profile == "vit_only":
    for b in range(31, 39):
        for k, s in SHAPES.items():
            targets.append(("blocks.%d.%s" % (b, k), s))
else:
    targets = [("blocks.31.attn.qkv.weight", SHAPES["attn.qkv.weight"]), ("blocks.66.attn.proj.weight", (32, 32))]
tensors, config = {}, []
for i, (name, (out, inp)) in enumerate(targets):
    tensors["adapters.%d.lora_down" % i] = (rng.standard_normal((a.rank, inp)) * a.scale).astype(np.float32)
    tensors["adapters.%d.lora_up" % i] = (rng.standard_normal((out, a.rank)) * a.scale).astype(np.float32)
    config.append({"target": name, "rank": a.rank, "alpha": a.rank * 2})
meta = {"schema": "dlssnr_lora_v2", "profile": a.profile, "base_profile": "dlss_nr_310_9_16_cc" if a.cc else "dlss_nr_310_8_0",
        "forward_mode": "canonical_weight_plus_delta_v1", "qkv_mode": "fused_head_major", "targets": json.dumps([t[0] for t in targets]),
        "adapter_config": json.dumps(config), "base_weight_sha256": "0" * 64, "training_mode": "single_frame"}
header, data, at = {"__metadata__": meta}, b"", 0
for k in sorted(tensors):
    raw = tensors[k].tobytes()
    header[k] = {"dtype": "F32", "shape": list(tensors[k].shape), "data_offsets": [at, at + len(raw)]}
    data += raw
    at += len(raw)
h = json.dumps(header).encode()
h += b" " * ((8 - len(h) % 8) % 8)
open(a.out, "wb").write(struct.pack("<Q", len(h)) + h + data)
print("%s: %d targets, rank %d" % (a.out, len(targets), a.rank))
