# SpatialHub Neural

An optional plugin for [SpatialHub](https://github.com/the-cave-dweller/SpatialHub) that runs a neural rendering pass
inside the game, on the picture DLSS is about to read ("before DLSS") or on the one it has just written ("after
DLSS"). SpatialHub's Vulkan layer finds DLSS's evaluate in the game's command buffers and calls this plugin there; the
plugin records its work into that same command buffer.

Status: early development. **Milestone 2:** the network runs in the hold. NVIDIA's DLSS 5 Neural Rendering
network, as [OpenDLSS-NR](third_party/OpenDLSS-NR) (MIT) implements it, on the model the user extracted from their own
files: before DLSS at the render size (and after it), with its history, at a model resolution of its own, up to three
passes, and a placement that moves after DLSS by itself where it cannot work before. Measured in one real game (Raji,
DLSS through DXVK, RTX 4090): 9.6 ms a frame on a 1920x1080 input. It can share a game with Neural Forge, one of the
two acting, switched while the game runs. The design, what is measured and what is not are in
[docs/DESIGN.md](docs/DESIGN.md) (section 13 for this milestone).

**Since 0.3.0, also in the viewer.** A second module, `viewer.so`, runs the same network in SpatialHub's viewer on the
finished frame it has captured: the desktop (Full 3D), videos, and any game, with DLSS or without. It has settings and
profiles of its own (`[desktop]`, `[video]`, `[viewer]`), and stands aside while a renderer inside the game acts on the
same picture. Section 14 of the design says how it works, what it costs and what was not tested.

**Also in 0.3.0:** the edit cache (`model_interval = 2`: the network on one frame of two, its edit carried along the
motion in between; in Raji 47 → 57 frames a second at full size), and models of your own (`model = <name>`, a LoRA
adapter merged onto your own extraction, a fine-tune, compared with the official one across the compare line): see
[docs/MODELS.md](docs/MODELS.md) and section 16 of the design.

**In 0.3.1:** the viewer runs up to three passes too (`passes`, `pass2_scale`, `pass2_intensity`, `pass2_preset`… as
in a game), each at its own size and with its own history; its status file says each pass's time (`pass_each_ms`).
Section 14.14 of the design.

**In 0.3.2:** no more specks on a desktop at a small network size: the viewer enlarges the edit joint-bilaterally, so a
button's edge, a thin line or a small glyph no longer gets a dark rim or a bright dash that flickers (section 14.9).

- The network code is OpenDLSS-NR (MIT), kept under `third_party/OpenDLSS-NR` with its own licence and one line
  changed (`UPSTREAM.md`). It needs an RTX 40 or newer (`VK_NV_cuda_kernel_launch`).
- The model weights are not part of this project. The user extracts them from their own NVIDIA files; nothing is
  shipped or downloaded. Running NVIDIA's weights outside NVIDIA's own runtime is not covered by NVIDIA's licence and
  is at the user's own risk.
- Our own code is under CC BY-NC-SA 4.0, as SpatialHub is (`LICENSE`).

## Install

Needs SpatialHub 2.7.5 or newer, an x86_64 computer and an NVIDIA RTX 40 or newer. One command, for your user only (no
root):

```sh
curl -fsSL https://raw.githubusercontent.com/the-cave-dweller/spatialhub-neural/main/install.sh | sh
```

It downloads the latest [release](https://github.com/the-cave-dweller/spatialhub-neural/releases), checks its SHA-256,
puts the plugin in `~/.local/share/spatialhub/plugins/neural/` and looks for the model: an extraction already on the
computer (Neural Forge's, for example), or your own `nvngx_dlssnr.dll` to extract. If there is none, it says in one
sentence where to put the DLL. A downloaded release works the same: unpack it and run `sh install.sh` inside.

**Remove:** `sh ~/.local/share/spatialhub/plugins/neural/install.sh --remove` (your settings and your model stay). To only
switch it off, set `enabled = 0` in the settings below.

## Build (developers)

Needs a C++20 compiler, CMake, the Vulkan headers and loader, `glslc`, `glslangValidator` 16 or newer (the network's
kernels use FP8 cooperative matrices) and Python 3 (its PTX kernels are generated).

```sh
cmake -S . -B build -G Ninja
ninja -C build
tools/install-user.sh            # copies build/plugin to ~/.local/share/spatialhub/plugins/neural/
tools/install-user.sh --remove
```

`build/plugin/` is the plugin as SpatialHub looks for it: `plugin.conf` (its manifest), `layer.so` (the module
SpatialHub's Vulkan layer opens), `viewer.so` (the module its viewer opens), `nr/` (the network's kernels), `profiles/`
(the looks that come with it) and `neural-models` with `models/index.conf` (the user's own models, docs/MODELS.md).
`tools/install-user.sh` also looks for the model once (`tools/find-model.sh`). System-wide: `cmake --install build --prefix /usr`
(to `/usr/lib/spatialhub/plugins/neural/`). `tools/make-release.sh` makes the release package
(`dist/spatialhub-neural-<version>-x86_64.tar.zst` and its `.sha256`); `.github/workflows/release.yml` builds it on
each `v*` tag. No NVIDIA file is involved in any of it.

The plugin talks to SpatialHub's layer through a versioned C interface (`include/spatialhub/neural_plugin.h`, version
1): a SpatialHub without the hook, or with another version, does not load it and says so in its log.
`tools/dev-layer.sh install /path/to/VkLayer_odysseyvk_capa.so` makes this user's games load a development build of
SpatialHub's layer instead of the installed one (`tools/dev-layer.sh status` and `remove`).

## Try it

With the plugin installed, Effects › Neural rendering › «Where it runs» offers «In the game · SpatialHub». Chosen for
a game, the next launch of that game through SpatialHub carries it, and Neural Forge stays out of that game. The
settings are a small text file, `~/.config/spatialhub/plugins/neural.conf`, read again within a second while the game
runs: `[default]` for every game, `[<Steam app id>]` for a game's own.

```
[default]
enabled = 0

[730390]
enabled = 1
placement = both        # before | after | both
preset = reference      # light | moderate | reference | overdrive | remix: Neural Forge's names and numbers
intensity = 1.0         # 0..2, over the preset's own
style = default         # default | natural | cinematic
compare = split         # the edit only on one side of the line
compare_split = 0.5
compare_side = left     # left | right: the side the edit is on
debug = tint            # tint | insets (adds the held depth and motion vectors) | identity
```

The layer's log, `/tmp/odysseyvk-capa-<uid>/capa-<pid>.log`, says what happens in `[neural-plugin]` lines: what each
evaluate named, when it was identified, the first hold of each stage, and every ten seconds how many were held, how
many the card ran and how long they took. `touch /tmp/odysseyvk-capa-<uid>/neural-dump` writes the next hold of each
stage to disk, before and after the pass; `tools/rgba16f_to_png.py DUMP.json` turns it into two PNGs.

## Test

```sh
tests/run_hold_test.sh /path/to/SpatialHub/build/capa/VkLayer_odysseyvk_capa.so -- --gpu 4090
```

A small Vulkan program does what a game does around a DLSS evaluate, through SpatialHub's real layer with this plugin
in it, and checks the pixels and the game's own compute state afterwards. No window; about a second; a temporary home.
`-- --format r11g11b10`, `-- --descriptor-buffer`, `HOLD_TEST_PLACEMENT=before|after|none` cover the other paths.
`tools/check_interface.sh SPATIALHUB_TREE` checks that both sides carry the same interface files.

```sh
tests/run_viewer_test.sh 4090        # or 5080, or any part of a card's name
```

The viewer's module on a device made the way SpatialHub's viewer makes its own, with no window: an SDR and an HDR
capture, the compare line, the three kinds of history, standing aside, a model that is not installed, and (with
`VIEWER_TEST_REFUSAL=<a card that cannot>`) the refusal. `build/viewer_test MODULE.so --image FILE.ppm --out OUT.ppm`
runs one picture through it and times each frame on the card.

## In the viewer

With 0.3.0 or newer installed (several passes from 0.3.1) and a SpatialHub that has the viewer's side (2.7.5 on, branch `claude/neural-viewer` for now),
Efectos › Renderizado neuronal has «En el visor» as a place to run for a game, and pages of their own for the videos
and the desktop. The same settings file, sections of their own:

```
[desktop]
enabled = 1
preset = light
model_resolution = 0.5  # the network on half the picture; its edit is enlarged over the whole of it
history = still         # 0 | 1 (along the viewer's optical flow) | still (that, or in place where there is no flow)

[video]
enabled = 1
model_resolution = 0.5
passes = 2              # (0.3.1) the network again on its own answer, up to 3
pass2_scale = 0.333     # the second pass's own size (0: the first's)
pass2_intensity = 0.5   # and its strength, times the intensity

[viewer]                # any game through the viewer; [viewer:730390] is a game's own
enabled = 0
```

The viewer's log says what happens in `[neural-viewer]` lines, and the module writes what it does once a second to
`/tmp/odysseyvk-capa-<uid>/neural-viewer-status-<pid>`, which the menu's «Ahora» row shows.
