<div align="center">

# SpatialHub Neural

**Neural rendering inside your games on Linux, before or after DLSS, and on any picture SpatialHub shows.**

NVIDIA's DLSS 5 Neural Rendering network, run by [OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR) on your own
card, as an optional plugin for [SpatialHub](https://github.com/the-cave-dweller/SpatialHub).

![A desktop with a game window split down the middle: DLSS only on the left, DLSS plus SpatialHub Neural on the right](docs/img/hero.jpg)

<sub>A painted desktop around a real in-game crop: Raji: An Ancient Epic, DLSS 1920x1080 → 3840x2160, the network
before DLSS. Left of the line: DLSS only. Right: DLSS + SpatialHub Neural. HUD figures measured on an RTX 5080.</sub>

**[Install](#install)** · [What you get](#what-you-get) · [Performance](#performance) · [Models](#models) ·
[Settings](#settings) · [Every feature](docs/FEATURES.md) · [Changes](docs/CHANGES.md)

</div>

## What you get

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/img/pipeline.svg" alt="Where it runs: two holds inside the game around DLSS, and one in SpatialHub's viewer">
<b>The real network, in the game.</b> Before or after DLSS in the game's own command buffer, and on the finished frame in the viewer.
<a href="docs/FEATURES.md#the-real-network-in-the-game">More</a>
</td>
<td width="50%" valign="top">
<img src="docs/img/foveation-zones.jpg" alt="A desktop tinted to show the foveation zones: full detail around where you look, a fall-off and untouched edges">
<b>Detail where you look.</b> Full strength where you look, lighter at the sides: up to 49 % less network time.
<a href="docs/FEATURES.md#detail-where-you-look">More</a>
</td>
</tr>
<tr>
<td valign="top">
<img src="docs/img/faces.jpg" alt="A painted desktop tinted by the debug view: the area in green, the fall-off in yellow and three faces in cyan">
<b>Faces with detail.</b> Up to three faces keep full detail, even far from where you look.
<a href="docs/CHANGES.md#new-in-050">More</a>
</td>
<td valign="top">
<img src="docs/img/looks.jpg" alt="The same Raji crop with no model and with the five looks that come with the plugin">
<b>Looks, and two models compared.</b> Five looks included; put another model or look on the other side of the line.
<a href="docs/FEATURES.md#looks">More</a>
</td>
</tr>
<tr>
<td valign="top">
<img src="docs/img/chart-offload-roundtrip.svg" alt="The RTX 4090 draws the game and sends 12 bytes a pixel over PCIe 4.0 x4; the RTX 5080 runs the network and sends 4 bytes back; Raji goes from 47.8 to 67.6 fps">
<b>The network on your second card.</b> Raji: 47.8 → 67.6 fps with the round trip (80.3 with no model).
<a href="docs/CHANGES.md#new-in-051-the-network-on-your-second-card">More</a>
</td>
<td valign="top">
<img src="docs/img/passes-wide-area.jpg" alt="An ultrawide frame's edit three ways: one pass, three passes before (a hard box) and three passes after (fading to the edge)">
<b>Up to three passes, no edge.</b> Each pass covers the area or the whole picture; later passes fade to the screen's edge.
<a href="docs/FEATURES.md#detail-where-you-look">More</a>
</td>
</tr>
<tr>
<td valign="top">
<img src="docs/img/live-switch.svg" alt="Timeline of 20 live switches between SpatialHub Neural and Neural Forge in Raji">
<b>Live switch with Neural Forge.</b> Both in one game, one acting: switch with F9 or X on the controller.
<a href="docs/FEATURES.md#live-switch-with-neural-forge">More</a>
</td>
<td valign="top">
<img src="docs/img/offload-panel.png" alt="SpatialHub's Settings › Offload with the neural network on the RTX 5080, round trip">
<b>Installed and updated from SpatialHub.</b> Tick it in the first-run picker; it updates itself and keeps your models.
<a href="#install">Install</a>
</td>
</tr>
</table>

## Performance

Everything below was **measured** on the development machine (RTX 4090 and RTX 5080, driver 620.85.02). Game figures
come from Raji: An Ancient Epic running through Proton. Nothing here is a prediction. The method and the raw tables are
in [docs/DESIGN.md](docs/DESIGN.md) (sections 13.4, 14.10, 16.2 and 17.4).

### Against Neural Forge: same game, same frame

![Frames per second in Raji before DLSS on an RTX 5080: SpatialHub Neural every frame, with the edit cache, and Neural Forge](docs/img/chart-vs-neural-forge-5080.svg)

Both run the same kernels, so the network costs the same in each. The difference is the work around it: our hold adds
only two image copies and three small passes. That leaves the game 4 to 6 fps more at every size, and 12 to 13 fps
more with the edit cache. Below about 3 ms, a smaller network size stops saving time, because each of the 224 launches
needs a barrier.

<details>
<summary>The earlier run on the RTX 4090, with several passes (plugin 0.2.0)</summary>

![Raji before DLSS on an RTX 4090: frames per second and network time, SpatialHub Neural against Neural Forge, one to three passes](docs/img/chart-vs-neural-forge-4090.svg)

</details>

### In the viewer, by size

![Network time in the viewer at 3840x2160 per model resolution on the RTX 5080 and RTX 4090](docs/img/chart-viewer-cost.svg)

The cost depends only on the size. A desktop, a video frame and a game frame all cost the same. A page switched on for
the first time starts at 0.5, which keeps 60 Hz even when the picture changes every frame.

### Foveation

Foveation starts off. When enabled, the viewer defaults to depth-selective sampling and the in-game layer defaults
to motion. The viewer keeps near surfaces and detected faces at the configured model density and samples the whole
background. If the depth field cannot guide sampling, the viewer uses the uniform grid. The Raji chart below
measures the fixed-centre mode. [Depth-selective sampling](docs/FEATURES.md#depth-selective-sampling-in-the-viewer)

![What foveation saves: network time and frames per second, Off against Light, Moderate and Intense](docs/img/chart-foveation.svg)

Before DLSS (0.5.10), at the 1920x1080 picture DLSS reads, Raji on an RTX 4090: 10.2 ms of network per frame off,
9.5 ms Light, 8.3 ms Moderate and 7.6 ms Intense (−25 %). [The chart and the table](docs/FEATURES.md#detail-where-you-look).

## Install

Requirements:

- **SpatialHub 2.7.5 or newer**, and **3.0** for everything in 0.5.x. Its Vulkan layer carries the plugin hook
  (interface version 1). Passes in the viewer need 2.7.7, *Detail where you look* 2.7.9, faces and comparing models
  2.7.17, per-pass coverage 2.7.23, and the first-run picker and the DLL from Downloads 3.0. 0.5.29 is released with
  SpatialHub 3.5, and its Ray Reconstruction fix needs SpatialHub 3.1.2 or newer.
- **An NVIDIA RTX 40 series card or newer.** The network's kernels need `VK_NV_cuda_kernel_launch`, cooperative
  matrices and FP8. On any other card, the plugin leaves frames untouched and says why.
- **An x86_64 Linux computer** and **a model** (see [Models](#models)).

**From SpatialHub (the easy way).** In SpatialHub 3.0 or newer, tick **Neural rendering** in the first-run picker,
or open **Settings › Plugins** and press **Download** on its row. It is installed for your user, with no root.

**With one command**, for your user only (no root):

```sh
curl -fsSL https://raw.githubusercontent.com/the-cave-dweller/spatialhub-neural/main/install.sh | sh
```

The installer downloads the latest [release](https://github.com/the-cave-dweller/spatialhub-neural/releases), checks
its SHA-256, puts the plugin in `~/.local/share/spatialhub/plugins/neural/` and looks for a model.

**From the release tarball.** Download `spatialhub-neural-0.5.29-x86_64.tar.zst` and its `.sha256` from the
[release page](https://github.com/the-cave-dweller/spatialhub-neural/releases/latest), then:

```sh
sha256sum -c spatialhub-neural-0.5.29-x86_64.tar.zst.sha256
tar -xf spatialhub-neural-0.5.29-x86_64.tar.zst
sh spatialhub-neural-0.5.29/install.sh
```

**Direct downloads.** The [latest release](https://github.com/the-cave-dweller/spatialhub-neural/releases/latest)
has `spatialhub-neural-<version>-x86_64.tar.zst` and its `.sha256` (0.5.29:
[tarball](https://github.com/the-cave-dweller/spatialhub-neural/releases/download/v0.5.29/spatialhub-neural-0.5.29-x86_64.tar.zst),
[checksum](https://github.com/the-cave-dweller/spatialhub-neural/releases/download/v0.5.29/spatialhub-neural-0.5.29-x86_64.tar.zst.sha256)).
The same tarball works on every distribution SpatialHub supports (Arch, Debian 13, Ubuntu 24.04 and 26.04, Fedora 44
and 45, openSUSE Tumbleweed): it is built against the oldest glibc among them and installs into your home folder.
It needs SpatialHub 3.0 or newer: [its README](https://github.com/the-cave-dweller/SpatialHub#install).

**Updating.** With SpatialHub 3.0.2 or newer there is nothing to do: it installs each new release by itself (or asks
first, as set in **Settings › Plugins › Updates**), keeps your `neural.conf`, looks and models, and **Go back** returns
to the previous version. On SpatialHub 3.0, or to update right away, run the installer again or
`spatialhub plugin update neural` (3.0.2). The viewer pass, faces, comparing models and the DLL from Downloads need 0.5.0
or newer (0.5.1 adds the second card).

Then, in SpatialHub, go to **Effects › Neural rendering › Where it runs** and choose **In the game · SpatialHub** (or
*In the viewer*).

**Update:** run the one-line installer again. Your settings and models are kept.

**Uninstall:** `sh ~/.local/share/spatialhub/plugins/neural/install.sh --remove`. Your settings and models are kept.
To switch it off without uninstalling, set `enabled = 0` in its settings.

## Models

The network needs weights. **This project doesn't ship or download NVIDIA's weights.** You can get a model in two ways.

**1. The official model, from your own files.** It is extracted from your own copy of `nvngx_dlssnr.dll`. Since 0.4.3
the plugin has an extractor of its own: `neural-models extract` (in the plugin folder) reads your DLL and writes the
official model next to your other models, with no third-party tool needed. The installer uses an extraction already on
the computer (Neural Forge's, for example) if there is one; otherwise it looks for your DLL in the plugin's `import/`
folder and your downloads folder and runs the extraction. If it finds nothing, it tells you where to put the DLL.
The Neural Re-Detailer also works without the official extraction (its layout is generated in code), so you can use
it on its own.

**2. Third-party models**, from SpatialHub's **Models** section or `neural-models` in the plugin folder:

- **[Neural Re-Detailer](https://huggingface.co/bambushu/neural-re-detailer)** by bambushu, a fine-tune for soft
  sources (AI video, phone footage, upscaled frames). Clicking **I accept: download** fetches it from its author's own
  page (pinned to a commit and checked against its SHA-256), converts it and installs it. SpatialHub never hosts or
  mirrors it. It is derived from NVIDIA's weights, so its author's terms and the warning below apply.
- **LoRA adapters** (musubi-tuner's `dlssnr_lora_v1`/`v2`) are merged onto your own official extraction.
  **Fine-tunes** can be imported in musubi's canonical layout or MLX-DLSS's logical layout. A weight outside the
  supported range is refused, never clipped.

You can choose a model for each game or page (`model = <name>`), switch it while running, or put two models on either
side of the split line (`compare_model`). Formats, checks and what was verified: [docs/MODELS.md](docs/MODELS.md).

> [!WARNING]
> NVIDIA's licences don't give you the right to run its DLSS weights outside NVIDIA's own runtime. Running them here,
> whether extracted from your own files or in a third party's derivative, is your decision and **at your own risk**.
> This is not legal advice.

## Settings

Everything is in SpatialHub's panel, under Effects › Neural rendering, over the game or on the desktop. The panel
writes one small text file, `~/.config/spatialhub/plugins/neural.conf`. Changes are picked up within a second while
the game runs:

```ini
[default]                 # every game
enabled = 0

[730390]                  # one game, by its Steam app id
enabled = 1
placement = before        # before | after | both | auto
preset = remix            # light | moderate | reference | overdrive | remix
style = natural           # default | natural | cinematic
model_resolution = 1      # the network on a fraction of the picture
model_interval = 2        # the edit cache: the network on 1 frame of 2
passes = 1                # up to 3
pass2_coverage = area     # area | whole: where a pass runs while foveated (0.4.7)
foveated = 1
foveated_follow = motion  # depth | motion | middle | head (depth uses motion in the game layer)
foveated_size = medium    # large (Light) | medium (Moderate) | small (Intense)
compare = split           # the edit on one side of the line

[desktop]                 # viewer pages: [desktop], [video], [viewer], [viewer:<app id>]
enabled = 1
model_resolution = 0.5
foveated = 1
foveated_follow = depth   # the viewer default when foveation is enabled
```

Every key and what it does: [docs/DESIGN.md](docs/DESIGN.md), sections 9 and 13 to 17.

## Build and test (developers)

You need a C++20 compiler, CMake, the Vulkan headers and loader, `glslc`, `glslangValidator` 16 or newer (for FP8
cooperative matrices) and Python 3 (the PTX kernels are generated).

```sh
cmake -S . -B build -G Ninja && ninja -C build
tools/install-user.sh                                    # build/plugin → ~/.local/share/spatialhub/plugins/neural/
tests/run_hold_test.sh /path/to/VkLayer_odysseyvk_capa.so -- --gpu 4090   # the in-game hold, through the real layer
tests/run_viewer_test.sh 5080                            # the viewer module, no window
```

`tools/make-release.sh` builds the release package, and `.github/workflows/release.yml` builds it for each `v*` tag.
No NVIDIA file is involved. The plugin talks to SpatialHub through a versioned C interface
(`include/spatialhub/neural_plugin.h` and `neural_viewer.h`). `tools/check_interface.sh` checks that both sides carry
the same interface files. The design, with what is measured and what isn't tested yet, is in
[docs/DESIGN.md](docs/DESIGN.md).

## Licences

| Part | Licence |
|---|---|
| This project's own code | [PolyForm Noncommercial 1.0.0](LICENSE) (free for noncommercial use; the author keeps commercial use, so ask first), like SpatialHub. Versions before 0.5.7 stay under CC BY-NC-SA 4.0. See [LICENSES/README](LICENSES/README) |
| [OpenDLSS-NR](third_party/OpenDLSS-NR), the network's code, in `third_party/` | MIT, Copyright (c) 2026 maan. Its `LICENSE` and `NOTICE` are unchanged; the one changed line is listed in `UPSTREAM.md` |
| The foveation algorithm, ported from [FoveatedDLSS5](https://github.com/maximedgoulet/FoveatedDLSS5) | MIT, Copyright (c) 2025 Carlos Lopez Jr. No code was copied; its notice is kept in [third_party/FoveatedDLSS5/NOTICE.md](third_party/FoveatedDLSS5/NOTICE.md) and in the release package |
| NVIDIA's weights | **Not part of this project.** See the warning under [Models](#models) |

Neural Forge (AGPL-3.0) was read for understanding only. None of its code, shaders, tables or file formats are here.
"DLSS" is a trademark of NVIDIA, used only to name what the plugin sits next to.

## Credits

- **[OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR)** by maan, the open implementation of the network this
  plugin runs.
- **Neural Forge**, whose hold before the upscaler inspired this design, and which shares games with this plugin.
- **[FoveatedDLSS5](https://github.com/maximedgoulet/FoveatedDLSS5)**, for the foveation's warp.
- **bambushu**, for the [Neural Re-Detailer](https://huggingface.co/bambushu/neural-re-detailer) fine-tune.
- **[GITC Uplift](https://github.com/ghostinthecamera/GITC-Uplift)**, whose On Present stage was the reference for
  the viewer pass.
- **musubi-tuner** and **MLX-DLSS**, whose published layouts made LoRA and fine-tune imports possible.
