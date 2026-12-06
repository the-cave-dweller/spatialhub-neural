# Models of the user's own (plugin 0.3.0; the extractor 0.4.3)

The network runs on NVIDIA's weights, extracted by the user from their own `nvngx_dlssnr.dll` («the official
extraction»). Since 0.3.0 it can run on other weights too: a fine-tune, a LoRA adapter on top of the official weights,
or a renamed copy for comparing. Since 0.4.3 the plugin extracts the official model itself ([The extractor](#the-extractor-043)),
and a full third-party model such as the Neural Re-Detailer runs with no official extraction at all
([Without the official extraction](#the-neural-re-detailer-without-the-official-extraction-043)).
This page says where they live, what is read, what is checked and what is refused.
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
`import`, `remove`, `index`, `download`, `layout`, `records`, `extract`. What it reads, written from documented layouts only:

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
  Each is put back into its record (`importLogical`), from the official extraction's bytes for the padding (with no
  official extraction installed, from the network's layout generated in code, all zero: the same bytes, below): matrices
  rounded to E4M3 (nearest, ties to even, beyond 448 refused), f16 and f32 fields copied bit for bit. Written from the
  facts MLX-DLSS's unpacker states (`tools/unpack_dlssnr_weights.py`, v18: each field's byte in its record, the QMMA tile
  order — k-major, or by 128 columns for the experts' shared matrix —, the chained row order, the head-interleaved qkv
  columns it reorders, the tiled attention biases of the 64+ channel blocks, the HMMA fragments of the input adapter and
  the head); no code of it is here. The file must have exactly the network's 649 names and shapes, or it is refused.
- **A `nvngx_dlssnr.dll`** is not imported as a model: `neural-models extract` makes the official extraction from it
  (below). A repacked DLL that keeps the original's layout would be extracted like it (and is `verified = false`).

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

## The extractor (0.4.3)

The official extraction, made by the plugin from the user's own `nvngx_dlssnr.dll`, with no other program
(`src/models/extract.cpp`, written from the file itself; no code of Neural Forge, which is AGPL, is in it):

    neural-models extract <nvngx_dlssnr.dll> [--out DIR] [--replace] [--check]

Into `<data>/spatialhub/plugins/neural/model/full` (the first place the plugin looks after `SPATIALHUB_NEURAL_MODEL`), or
DIR. `--check` only says whether the file can be extracted (`build`, `verified`, `sha256`). The folder is written under
another name and renamed when whole; an extraction already there is left alone (`state = unchanged` if it is the same,
refused if it is another, unless `--replace`). Once it says `state = extracted`, the DLL is no longer needed.
`tools/find-model.sh` (run by the installer) uses it when it finds the DLL in the plugin's `import/` folder or the
downloads folder.

For SpatialHub, the same in `extract.so` in the plugin folder, a C entry point opened with `dlopen` (only these three
symbols are exported; `include/spatialhub/neural_extract.h`):

    int shn_extract_abi(void);                                  /* 1 */
    int shn_check_dlssnr(const char *dll, char *message, size_t size);
    int shn_extract_dlssnr(const char *dll, const char *out_dir /* NULL: model/full */, int replace, char *message, size_t size);

Both return 0 on success and write `key = value` lines into `message` (`state`, `folder`, `build`, `verified`, `bytes`; or
`error`). It takes 0.8 s and 302 MB of memory at its peak for the 166 MB DLL (MEASURED).

**What the DLL holds** (MEASURED on build 310.8.0.0, 165,840,496 bytes, SHA-256 `e67dee20…581c989a`): a PE32+ x86-64 DLL
exporting NGX's entry points (`NVSDK_NGX_VULKAN_CreateFeature` and the rest) with a version resource naming DLSSNR
310.8.0.0. The weights are one resource, type 10 (RT_RCDATA), name `WEIGHTS_HT`, 147,695,410 bytes, not compressed:

| Bytes | What |
|---|---|
| u64 | the container's size, this field included |
| then 153 entries, sorted by name as strings (`block0`, `block1`, `block10`, …): | |
| u64, chars | the record's name, `blockN.layerM.parameter`, as the manifest names it |
| u64, u64 | the bytes after the first of them to the next entry (data + 40), twice |
| u64, u32 | the data's length, then 1 |
| data | the record's bytes, exactly as they go into its stage file |
| u64, u64, u32 | 0, 1, and the data's length in halves |

An extraction places each record at its offset in its stage, 16-byte aligned, zero between records; the manifest is
written as Neural Forge writes it (keys, order, indentation, upper-case SHA-256s). Which records there are and their
lengths come from the network's block plan (`src/models/layout.h`, also printed by `neural-models records`).

**What is checked before anything is written**: the MZ and PE headers, x86-64, PE32+, the DLL flag; the five NGX exports;
the version resource (VS_VERSION_INFO, the DLSSNR name, build 310.x, the network family the plugin runs); the
`WEIGHTS_HT` resource, its size field, every entry's fields as above, every name one of the network's 153 and every
length the network's, none twice, none missing, nothing after the last. Anything else is refused with the reason, never
guessed at. `verified = 1` when the DLL's SHA-256 is that of a build whose extraction is known (today 310.8.0.0); another
310.x build whose layout passes every check is extracted with `verified = 0`.

**Verified** (MEASURED, `tests/run_extract_test.sh build DLL REFERENCE`, a temporary home, no GPU):

| What | Result |
|---|---|
| `neural-models records` against Neural Forge's manifest | all 153 names, stages, offsets and lengths equal |
| Rodolfo's DLL (310.8.0.0), extracted, against Neural Forge's extraction of the same DLL | `diff -r`: the manifest and the 11 stages byte for byte; so the same model identity |
| `extract.so` by `dlopen` against `neural-models extract` | the same folder |
| A second run | `state = unchanged` |
| An empty file, a text file, a missing file, the DLL cut in half, the DLL with one record's length changed | refused, each with its reason |

No file of NVIDIA's is in this repository, in the tests or in the package: the test is given the user's own DLL and
reference, and deletes every copy it makes.

## The Neural Re-Detailer without the official extraction (0.4.3)

A logical model fills every byte of every record except padding, so the official extraction gave `importLogical` nothing
but its layout and zeros. That layout is now generated in code (`src/models/layout.h`: 11 stages, 153 records, the
offsets 16-byte aligned, zero between and inside the unused places), and with no official extraction installed it is what
the model is packed into. A new user gets neural rendering from the Re-Detailer's download alone: no DLL, no Neural Forge.
With an official extraction installed, that is used as before; the result is the same.

**Verified** (MEASURED, a temporary home, the Re-Detailer as imported on 6 Dec 2026 written back to its logical file
with `tests/mlx_logical.py`'s decoder):

| What | Result |
|---|---|
| The official extraction written as logical weights, imported with no official extraction | its 11 stages are the official extraction's, byte for byte: every byte the fields leave out is zero in the official extraction too |
| The Re-Detailer imported with no official extraction, against it imported onto the official extraction | the 11 stages byte for byte |
| The same, against the model installed on 6 Dec from the author's file | the 11 stages byte for byte; the manifest differs only in its `source.from` line |
| `neural-models check` of it, no official extraction | `usable = 1` (the plugin runs a model with no `base_sha256` without the official one) |

**Licence.** The Re-Detailer is a derivative of NVIDIA's DLSS weights: a fine-tune of them, which runs here with no
official extraction but is not free of NVIDIA's terms. The user accepts its notice in SpatialHub (a third party's model,
derived from NVIDIA's weights, used at the user's own risk, and its author's terms) before it is fetched, and it is
fetched only from its author's own page (`download = notice`, `needs_official = no` in `models/index.conf`). This
project never hosts, mirrors or ships it.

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
