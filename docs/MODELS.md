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
| `format` | `extraction`, `lora`, `canonical`, `logical` (MLX-DLSS's layout) |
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

(0.4.2) The compare is in the viewer's sections too, and each model now runs only on its side of the line (`src/compare.h`):
a crop of the grid by eighths of its width, plus a margin past the line, so the two cost about 1.25 of one model at the
middle instead of 2. `compare_swap = 1` puts each model on the other side; `compare_look = <name>` and `vs.<key>` lines
(`vs.preset`, `vs.style`, `vs.intensity`, `vs.grade_*`…) give the other side a look of its own, over the page's, so two
looks of one model can be compared too. Each side keeps its own history. `compare_crop = 0` runs both whole (to measure).
MEASURED on the RTX 5080 at 1920x1080 (viewer_test, the line in the middle, 60 frames): one model 6.75 ms a frame, the
official and Neural Re-Detailer each on its side 10.17 ms, both whole 13.45 ms, swapped 10.50 ms, the line at 0.8
9.18 ms; in the game's hold (hold_test) 7.73, 11.18 and 14.96 ms. On a still picture the flicker from frame to frame
stays as low as with one model (0.08–0.12 of 255 against 0.13). A side run on its crop is not the whole picture's
answer bit for bit (the network sees less around it): 1.7 of 255 on average on the hold test's picture, the same look.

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
- **MLX-DLSS's logical weights** (a `.safetensors` whose metadata says `format = dlssnr-logical-v*`; MLX-DLSS, Apache-2.0,
  is the macOS port of the network, and Bambushu's «Neural Re-Detailer» fine-tune is published in its layout): 649 tensors,
  `blockN.layerM.<field>`, K-by-N matrices (`output = input @ weight`), f16 vectors and fragment matrices, f32 head scales.
  Each is put back into its record (`importLogical`), from the official extraction's bytes for the padding: matrices
  rounded to E4M3 (nearest, ties to even, beyond 448 refused), f16 and f32 fields copied bit for bit. Written from the
  facts MLX-DLSS's unpacker states (`tools/unpack_dlssnr_weights.py`, v18: each field's byte in its record, the QMMA tile
  order — k-major, or by 128 columns for the experts' shared matrix —, the chained row order, the head-interleaved qkv
  columns it reorders, the tiled attention biases of the 64+ channel blocks, the HMMA fragments of the input adapter and
  the head); no code of it is here. The file must have exactly the network's 649 names and shapes, or it is refused.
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

`models/index.conf` in this repository, shipped with the plugin, is the curated list. The program fetches an entry only on
the user's click, from an https `url` with its `sha256` named, in two cases:

- `download = auto`: a LoRA adapter that holds no NVIDIA weights (`nvidia_weights = no`, `kind = lora`).
- `download = notice` (Rodolfo's decision, 6 Dec 2026): a model derived from NVIDIA's weights **that its author publishes
  himself**. SpatialHub never hosts or mirrors it; the program fetches it from the author's own address, and only with
  `download ID --accept`, which the panel passes on the second click, after the first has shown the notice under the row:
  a third party's model derived from NVIDIA's DLSS weights, used at the user's own risk, and its author's terms.

With curl (https only, redirects too, given up below 10 kB/s for a minute), into `models/.downloads/`; the SHA-256 and the
size are checked, it is imported and the download deleted. An entry may name `url_civitai`, a second address on
civitai.com, tried only when the first fails and only with the user's Civitai API token (`CIVITAI_API_TOKEN`, or one line
in `~/.config/spatialhub/civitai-token`), sent in a header file of mode 0600, never on the command line. Anything else (a
repacked DLL, a re-host by someone who is not the author, a file behind a login) is never fetched: the menu shows its
author, its licence in the author's words, its page, and how to import what the user gets there.

### Bambushu's «Neural Re-Detailer» (the list's one entry, MEASURED 6 Dec 2026)

| | |
|---|---|
| What | a full fine-tune of the network for soft sources (AI video, phone footage, upscaled frames), v1.0, file `dlssnr-ft-real-v2.safetensors`, made with MLX-DLSS |
| Pages | civitai.com/models/2925631 (version 3310533; download needs a login: HTTP 401 «The creator of this asset requires you to be logged in»), huggingface.co/bambushu/neural-re-detailer (public, not gated: the address the author's own program fetches it from) |
| File | 291,576,218 bytes, SHA-256 `1bcee6ef…084c2e1e` on both (Civitai's API and Hugging Face's LFS id agree); the URL is pinned to the repository's commit `634a922e` |
| Format | safetensors, metadata `format = dlssnr-logical-v18`, `fully_logical = true`; 579 F16 tensors and 70 F32 (the head scales) |
| Terms | Civitai: use, derivatives and commercial use allowed, no credit required; the author: «The weights carry the vendor's original terms, so don't redistribute them» (we do not: the user fetches it from him) |
| Training | from single frames (the first-frame features of one picture), with an optional consistency loss: `training = single-frame` |

Converted (`neural-models download neural-re-detailer --accept`, 8.6 s with the download): 649 tensors, 143,831,040 E4M3
weights, of which 4,856,387 (3.4 %) take another value than the official extraction's; the folder is 148 MB.
**What E4M3 keeps of the fine-tune**: its changes are mostly smaller than half an E4M3 step, so the rounded change is 0.78
of the fine-tune's in size and its direction agrees with it at a cosine of 0.48. The network here runs FP8 matrices; MLX-DLSS
runs the same weights in f16, so this is an approximation of the author's model, not his model bit for bit.

**How the layout was proven** (`tests/mlx_logical.py`, a decoder of its own that gathers each element from its packed
place, where the importer scatters): the official extraction decodes to exactly the file's 649 names and shapes, and every
one of its tensors is correlated above 0.995 with the fine-tune's (median relative difference 0.45 %: a misplaced tensor
would be uncorrelated); the imported model decodes back to every one of the file's 649 tensors (matrices rounded to E4M3
first), equal.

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
NOT TESTED: a real third-party adapter (none is published), a model in a running game switched live (the
same code path as a settings change, but not run in Raji), FP32-storage canonical files (only native storage was run).
