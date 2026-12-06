# Models of the user's own (plugin 0.3.0)

The network runs on NVIDIA's weights, extracted by the user from their own `nvngx_dlssnr.dll` («the official
extraction»). Since 0.3.0 it can run on other weights too: a fine-tune, a LoRA adapter on top of the official weights,
or a renamed copy for comparing. This page says where they live, what is read, what is checked and what is refused.
Every claim is marked MEASURED (run on the development machine on 6 Dec 2026), READ (from a named document) or ASSUMED.

## Where, and what a model is

    ~/.local/share/spatialhub/plugins/neural/models/<name>/
        model.conf        what it is (below)
        manifest.json     the extraction's own layout: 11 stages, 153 weight records `blockN.layerM.parameter`
        model/*.e4m3      the stages
        adapter.safetensors   a LoRA adapter's own file, kept beside what was merged from it

`<name>` is letters, digits, dot, dash and underscore; `official` is the extraction found where SpatialHub looks for it
(`SPATIALHUB_NEURAL_MODEL`, the plugin's `model/full`, SpatialHub's, Neural Forge's).

`model.conf`:

| Key | Values |
|---|---|
| `schema` | 1. A newer one is refused («update the plugin») |
| `name`, `source`, `author`, `licence` | where it came from and on what terms, as its author says |
| `format` | `extraction`, `lora`, `canonical` |
| `network` | `ht`: the 71-block network. musubi's «CC» (31 blocks) is refused: this plugin's network code is HT only |
| `training` | `temporal`, `single-frame`, `unknown`. A single-frame model gets no history in the viewer |
| `base_sha256` | a LoRA merged onto the official extraction: that extraction's identity (the SHA-256 of its stages' ids and SHA-256s) |
| `adapter_base_sha256` | what the adapter says it was trained on (musubi's `base_weight_sha256`): kept, NOT compared (below) |
| `nvidia_weights` | `yes` for everything in this folder: once merged, it is a derivative of NVIDIA's weights |

## The settings

`model = <name>` in any section (a game's, `[default]`, `[desktop]`, `[video]`, `[viewer]`): live, within a second;
profiles carry it. `compare_model = <name>` (in a game): with the compare line on (the panel's trigger line), that
model's edit is on the other side of the line instead of the picture as it came, so two models are compared on the
same frame; both run while the line is there. A name that is not installed, or is refused, leaves the frames untouched
and the status file says why (`model_reason`); no name falls back to another model.

Several models live on one network (`nrnet::Network`): they share the kernels, each has its weights on the card
(286 MiB), and a model no graph has used for 600 frames and 5 seconds is freed.

## `neural-models`

A program next to the modules (`src/models/models.cpp`), which SpatialHub's «Modelos» section runs: `list`, `check`,
`import`, `remove`, `index`, `download`, `layout`. What it reads, written from documented layouts only:

- **An extraction folder** (`manifest.json` + `model/`): copied, after every record is checked to be the size the
  official extraction has.
- **A LoRA adapter** (`adapter.safetensors`, schema `dlssnr_lora_v1`/`v2`, READ in musubi-tuner's spec §12 and §15 and
  its guide): FP32 `adapters.<i>.lora_down [rank, in]` and `lora_up [out, rank]`, `targets` and `adapter_config`
  (rank, alpha) in the metadata. Merged onto the user's own official extraction: `W' = W + m · alpha/rank · up · down`
  on the canonical `[out, in]` weight, rounded to E4M3 (nearest, ties to even). A weight beyond E4M3's range (448) is
  refused, never clipped. Refused too: a «CC» adapter, another `qkv_mode` or `forward_mode`, a target that is not one
  of the network's matrices, factors that are not the target's shape.
- **A canonical model** (musubi's `model.safetensors` with its `model_config.json`: a full fine-tune or a merged
  model): every tensor put back into its record; what the canonical form leaves out (padding) comes from the official
  extraction. Native storage is copied byte for byte; FP32 storage is rounded to the record's own type.
- **A repacked `nvngx_dlssnr.dll`**: refused. The inside of its weights resource is not documented in anything read.

**How the layouts were proven, without any published canonical file** (MEASURED):
1. The packed → canonical mapping (OpenDLSS-NR's `packedWeightIndex`, the chained input order undone with
   `inversePackedInputIndex`, the attention priors' tiled tokens, the f16 fragment matrices) was used to build musubi's
   canonical `model.safetensors` of the HT weights from Rodolfo's own extraction, with the header musubi publishes
   for it. Its SHA-256 is `4cc7a1ec1d9a3ea1…3ded07`, the `canonical_sha256` of musubi's own conversion report: equal,
   bit for bit, at the first try. So every group's mapping, and the direction of the input permutation, are right.
2. `neural-models import` of that canonical file gives back the extraction's 11 stages byte for byte.
3. The table of the network's 1,006 weight matrices that the LoRA merge uses is built from OpenDLSS-NR's fused layouts
   and the block plan (`matrices()` in `models.cpp`), not taken from anyone's file; `neural-models layout` printed it
   and it equals every one of the 1,006 matrix entries of musubi's published `model_config.json` (record, offset, input
   and output ranges, full width).
4. A synthetic adapter (`tests/make_lora.py`, two targets, rank 4) merged by the program was checked against an
   independent computation in numpy (decode, add `alpha/rank · up@down`, round to E4M3 with ties to even): block 66's
   attention projection all 1,024 weights equal, block 31's qkv 3,000 sampled weights equal; only those two records
   changed. A 32-target, rank-16 adapter (musubi's `vit_only` profile) merges in 2.5 s.

NOT VERIFIED: musubi's `base_weight_sha256` (the adapter's own claim of its base) is not recomputed here, because it
hashes every canonical parameter in a format whose exact parameter set was not checked against a real adapter. The base
the plugin checks is its own: the official extraction the adapter was merged onto (`base_sha256`). If the user's
official extraction changes, the merged model is refused («import it again»).

## Downloads

`models/index.conf` in this repository, shipped with the plugin, is the curated list. The program fetches an entry
only when `download = auto`, `nvidia_weights = no`, `kind = lora`, its `url` is https and its `sha256` is named; with
curl (https only, redirects too), into `models/.downloads/`, checks the SHA-256 (and the size when named), imports it
and deletes the download. Anything else (a full fine-tune, a merged model, a repacked DLL, a re-host of NVIDIA's
weights) is never fetched: the menu shows its author, its licence in the author's words, its page, and how to import
what the user gets there.

As of 6 Dec 2026 no LoRA adapter for this network is published anywhere searched (Hugging Face, GitHub, Civitai), so
the list has nothing that can be fetched; its one entry is Bambushu's «Neural Re-Detailer», a full fine-tune for
MLX-DLSS in that program's own layout, which this plugin cannot read yet (listed for its page). The download path was
MEASURED with a synthetic adapter served over https on this machine: fetched, checked, imported; with a wrong SHA-256
it was refused and nothing was kept.

## Tested, in a temporary home (MEASURED)

| What | Result |
|---|---|
| A «CC» adapter | refused: «trained for the 31-block CC network» |
| The synthetic 2-target and 32-target adapters | merged; `usable = 1` |
| A renamed copy of the official extraction | imported; in the game test its frame is bit for bit the official one's |
| The canonical round trip | imported; its frame is bit for bit the official one's |
| `model = test-vit` (the 32-target adapter) | runs; the frame differs from the official one's |
| `model = official`, `compare_model = test-vit`, the line in the middle | left of the line = the adapter's frame, right = the official's, both bit for bit |
| `model = nothing-here` | frames untouched; the log says «the model «nothing-here» is not installed» |
| The official extraction changed after a merge | `check`: «merged onto another official extraction … import it again»; a plain copy stays usable |
| A record of the wrong size | refused at import |
| `remove official` without `--yes` | refused |

The frame tests are `tools/control-scan.py` with a points file of models (`HOLD_TEST_MODELS` puts a folder of models
in the plugin's `models/`), on Raji's kept frame A, on the RTX 5080: `/var/tmp/spatialhub-neural-030/models-scan/`.
NOT TESTED: a real third-party adapter or fine-tune (none is published), a model in a running game switched live (the
same code path as a settings change, but not run in Raji), FP32-storage canonical files (only native storage was run).
