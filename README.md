<div align="center">

# SpatialHub Neural

**Neural rendering inside your games on Linux, before or after DLSS, and on any picture SpatialHub shows.**

NVIDIA's DLSS 5 Neural Rendering network, run by [OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR) on your own
card, as an optional plugin for [SpatialHub](https://github.com/the-cave-dweller/SpatialHub).

![A desktop with a game window split down the middle: DLSS only on the left, DLSS plus SpatialHub Neural on the right](docs/img/hero.jpg)

<sub>A painted desktop around a real in-game crop: Raji: An Ancient Epic, DLSS 1920x1080 → 3840x2160, the network
before DLSS. Left of the line: DLSS only. Right: DLSS + SpatialHub Neural. HUD figures measured on an RTX 5080.</sub>

</div>

---

[New in 0.5.6](#new-in-056-changing-the-model-in-the-viewer-no-longer-crashes-it) · [New in 0.5.4](#new-in-054-no-more-hangs-when-the-network-changes-card) · [New in 0.5.2](#new-in-052-it-updates-itself) · [New in 0.5.1](#new-in-051-the-network-on-your-second-card) · [New in 0.5.0](#new-in-050) · [What it does](#what-it-does) · [Performance](#performance) · [Install](#install) ·
[Models](#models) · [Settings](#settings) · [Build and test](#build-and-test-developers) · [Licences](#licences) ·
[Credits](#credits)

## New in 0.5.6: changing the model in the viewer no longer crashes it

- **Fixed a viewer crash when the model changed.** Changing the model in SpatialHub's panel while the viewer showed a
  video (most often with *Compare* on) could lose the GPU and end the 3D session. The viewer module decided that a frame had
  run on the card by looking at its timestamps, but a slot's timestamps from sixteen frames earlier were still there, so a
  frame counted as run as soon as it was recorded. The old model's buffers, or the staging memory of the new model's
  weights, were then freed while the card still had to use them. This was measured on 7 December 2026: the kernel logged
  an MMU fault on the RTX 4090 (Xid 31 from a copy, then Xid 13 on every SM) and the viewer lost its device. Each frame now
  writes its own number at its end, and nothing is freed until the card has written it.
- **The frames keep their edit while the new model loads.** The new model is read and built on the plugin's own thread, as
  before, but the frames go on with the model they had instead of showing the picture as it came. Its weights go to the
  card a part with each frame (about 48 MiB), so no frame carries the whole 286 MiB copy. The frames change to the new
  model once all of it is on the card, and the old model leaves the card after the last frame that used it has run.
- **Graphs can be built as often as needed.** Each graph took slots for its kernels' parameters that were never given back,
  which would have stopped the network after about 170 graphs (new sizes or models). Freed graphs now give them back.

## New in 0.5.4: no more hangs when the network changes card

- **Fixed a game hang after the network came back from the second card.** When the network moved back to the game's
  card (Automatic giving up on the round trip, or a settings change), the plugin reused descriptor sets that pointed at the
  first network's freed buffers. The GPU raised an MMU fault (Xid 13) and the game froze on its next fence. This was
  measured in NINJA GAIDEN 2. Each network size now has a serial that is never reused in the process, and the sets of a
  network that is gone are freed with it.
- **Automatic no longer tries the round trip by itself.** It still times the network and says in the status what the round
  trip would save, but the network stays on the game's card until the move has been proven in more games. *Round trip*
  chosen by hand works as before.
- **A watchdog.** If the card has run none of the plugin's holds for 1.5 s, the plugin stops adding work and the frames
  go on untouched. It tries again later, waiting longer each time, and says why in the log and in the status file
  (`watchdog`, `watchdog_times`, `watchdog_reason`). A hold never waits for anything, and turning the plugin off always
  applies at the next frame.
- **Known: a hang that is not the plugin's.** In Cyberpunk 2077 with MAKO's frame generation, minimizing the game (or
  anything that makes it recreate its swapchain, such as opening SpatialHub's Effects page over it) can freeze the
  picture while the sound goes on. The game's present thread waits forever in MAKO's `vkCreateSwapchainKHR`, on a fence.
  This also happens with the plugin off (1 time in 7 minimizes in our tests). The network's extra GPU time makes it more
  likely (about 1 time in 2).

## New in 0.5.2: it updates itself

SpatialHub 3.0.2 keeps the plugin up to date on its own: it checks this repository's latest release once a day, verifies
its SHA-256 and installs it when no game or viewer is using the plugin, keeping your models and the previous version
(**Settings › Plugins › Updates**: *Apply automatically*, *Ask* or *Don't check*). The plugin now needs SpatialHub 3.0
or newer.

## New in 0.5.1: the network on your second card

With two graphics cards, the network can run on the one that is not drawing the game. Choose it in SpatialHub 3.0's
**Settings › Offload** (per monitor) or on a game's own page, with Neural Forge's four modes:

| Mode | What runs where |
|---|---|
| **Automatic** (default) | Times the network on the game's card and estimates the round trip from each card's PCIe link. Since 0.5.4 it keeps the network on the game's card and only reports the estimate. If the game is drawn on one card and shown by the other, it picks *the other card shows it*. |
| **The game's card** | Everything on the card that draws the game, as before. |
| **Round trip** | The other card runs the network; the game's card only sends and lands. |
| **The other card shows it** | The game is drawn on one card and the monitor hangs from the other: SpatialHub's viewer there runs the network on the finished frame. |

![SpatialHub's Settings › Offload: the rendering card, Weft and ShaderBeam on the other card, and «Neural rendering: card: RTX 5080 · round trip»](docs/img/offload-panel.png)

**How the round trip works.** Two NVIDIA cards share no memory (not even a dma-buf of one imported into the other), so
everything crosses through pages of the computer's memory that both cards import. Only what the network needs crosses,
at the network's own size, never the picture: 12 bytes a pixel out (the display proxy and the previous answer) and a
4-byte packed edit back. The other card copies the next input in while it runs the current one, and the history stays on
the game's card, so the other card holds no state. The game's command buffer never waits: each answer lands one or two
frames late and is carried along the game's motion vectors. A second or third pass, the compare line and the faces'
tiles stay on the game's card.

**Measured in Raji: An Ancient Epic** (DLSS 1920x1080 → 3840x2160, the network on the 1080p field before DLSS; RTX 4090
on PCIe 4.0 x16, also driving a Full 3D session, and RTX 5080 on PCIe 4.0 x4):

| | Frames a second | Network | The RTX 4090's part |
|---|---|---|---|
| No model | 80.3 | | |
| The game's card | 47.8 | 9.2 ms on the 4090 | 9.8 ms |
| **Round trip** | **67.6** | 6.7 ms on the 5080 | 0.9 + 1.8 ms; answers 13.2 ms after the send |
| Automatic | 67.4 | | kept the round trip («69.4 frames a second against 47.3») |
| 4K field after DLSS, round trip | 50.8 | 24.0 ms on the 5080 | answers 60 ms late through x4: nothing landed, so Automatic keeps 4K on the game's card |

**At PCIe x8 (COMPUTED from the measured link rates, not measured: there is no x8 slot on the test machine).** Both cards
on 4.0 x8; the rule is answers within two frames and under 70 % of the busier link:

| Network field | Out + back | RTX 4090's part | Answers | 60 fps | 120 fps |
|---|---|---|---|---|---|
| 1920x1080 | 24.9 + 8.3 MB | 2.9 ms | 11 ms | fits | fits |
| 2560x1440 | 44.2 + 14.7 MB | 5.1 ms | 20 ms | fits | no |
| 5120x1440 | 88.5 + 29.5 MB | 10.1 ms | 35 ms | no | no |
| 3840x2160 | 99.5 + 33.2 MB | 11.3 ms | 42 ms (37 at 5.0 x8) | no | no |

So the round trip suits network fields up to about 1440p at 60 fps and 1080p at 120 (DLSS inputs, a smaller *model
resolution*, or foveation). SpatialHub's Offload section shows what would cross at your link and at x8 and warns about
x4. Settings: `offload = auto | game | roundtrip | second`, `offload_card = <PCI address>`, `offload_lag = 1..3`. Design
and every measurement: [docs/DESIGN.md §20](docs/DESIGN.md#20-plugin-050-the-network-on-the-other-card-6-dec-2026).

## New in 0.5.0

<table>
<tr>
<td width="50%" valign="top">

### 👀 Detail where you look, now with faces

Every face in the picture (up to three) gets a full-detail tile of its own beside the foveation's grid, in the same
pass, even when it is far from where you look. Each tile follows its face without jumps, has a soft edge, keeps its own
history and fades out when the face leaves. SpatialHub's viewer finds the faces (YuNet, ten times a second) and the
plugin reads them; the debug view draws the zones.

</td>
<td width="50%" valign="top">

### ⚖️ Compare two models

The other side of SpatialHub's split line can show another installed model (the official one against the Neural
Re-Detailer, say) or one of your looks, and *Swap sides* turns it round. Each model runs **only on its own side**, with
its own history: two models cost little more than one (6.75 ms alone, 10.17 ms compared, at 1080p on an RTX 5080).

</td>
</tr>
</table>

![A painted desktop with windows, tinted by the debug view: the full-detail area in green, the fall-off in yellow and each face's own full-detail box in cyan](docs/img/faces.jpg)

<sub>Painted on the CPU, no real people: the area (green), its fall-off (yellow), and three faces (cyan) with their
tiles (blue), two of them outside the area.</sub>

### 🧵 Every pass says where it runs, and the area has no edge

With two or three passes and *Detail where you look*, each pass now has its own **coverage**: `area` or `whole`
(`passN_coverage`). A later pass on the area runs on the **wide area**: the same full-detail zone as the first pass,
then fading slowly all the way to the far edge of the screen, so it adds no edge of its own.

![An ultrawide frame's edit, three ways: one pass, three passes before (a hard box) and three passes after (fading to the screen's edge)](docs/img/passes-wide-area.jpg)

Measured at 4K with three passes on a moving video (RTX 5080): the step in strength at the area's edge fell from
0.53 to 0.18, in tone from 3.16 to 2.08 (one pass: 1.18), and the model's frame-to-frame motion there from 0.56 to
0.13. It costs 16.9 ms instead of 10.4, against 33.8 ms for three whole-picture passes.

### 🔧 Our own DLSS model extractor

`neural-models extract` and `extract.so` read **your own** `nvngx_dlssnr.dll` and write the official model next to your
other models, byte for byte the same as Neural Forge's extraction, with no third-party tool. Since SpatialHub 3.0 the
whole flow is automatic: **leave the DLL in your Downloads folder**, and on the next start SpatialHub hands it to the
plugin, which checks it, extracts the model into `plugins/neural/model/full` and tells you that you can delete the
file. A file that is not the DLSS DLL is refused and left alone.

### 🎨 The Neural Re-Detailer without the official DLL

The [Neural Re-Detailer](https://huggingface.co/bambushu/neural-re-detailer) now installs **without** an official
extraction: its layout is generated in code. If you have no official model, SpatialHub uses the Re-Detailer as the
model instead of none.

### 🧩 Installed from SpatialHub

SpatialHub 3.0 lists this plugin in its **first-run picker** and in **Settings › Plugins**: tick it, and it is
downloaded and installed for your user, with no terminal. See [Install](#install) for the other ways.

## What it does

| | |
|---|---|
| **The real network, in the game** | DLSS 5's Neural Rendering network runs inside the game's own command buffer. It works on the picture DLSS is about to read, or on the one it has just written, and carries its history along the game's motion vectors. Up to three passes, each at its own size. |
| **Live switch with Neural Forge** | Both can share one game, with only one acting. Switch between them while the game runs (F9, or X on the controller). They never both run on the same frame. |
| **Looks** | Five looks come with the plugin. Save your own for every game or for a single game. |
| **The viewer pass** | The same network on the finished frame in SpatialHub's viewer: the desktop (Full 3D), videos and any game, with or without DLSS. |
| **Detail where you look** (0.4.0) | Foveation: the network runs at full strength where you look and lighter towards the sides. The area follows your head (through the 3D monitor's camera or a webcam) or follows what moves. Up to 49 % less network time. |
| **Edit cache** | The network runs on one frame out of two (or three), and its edit is carried along the motion in between: +9.6 fps in Raji at full size. |
| **Your own models** | LoRA adapters, fine-tunes and the Neural Re-Detailer, downloaded from its author's own page with one click. You can compare two models across the split line. |
| **4K fixed in the viewer** | «Full» at 4K works now (about 22 ms a frame on an RTX 5080). If the network fails, frames pass through untouched and the video keeps playing. |
| **One-line installer** | Prebuilt and checksum-verified, for your user only. No root. |

### The real network, in the game

![Where it runs: two holds inside the game around DLSS, and one in SpatialHub's viewer](docs/img/pipeline.svg)

SpatialHub's Vulkan layer finds DLSS's evaluate in the game's command buffers and calls the plugin there. The plugin
records the network into that same command buffer. The 224 kernel launches are recorded once per size and replayed each
frame, which takes 0.21 to 0.26 ms of the game's CPU time. **Before DLSS**, the network works at the render size, so
the upscaler sees its result. **After DLSS**, it works on the upscaled frame. **Auto** starts before DLSS and moves
after it by itself when a game's input can't be held (with Ray Reconstruction-style guide images, for example). It
says why when it moves.

### Live switch with Neural Forge

![Timeline of 20 live switches between SpatialHub Neural and Neural Forge in Raji](docs/img/live-switch.svg)

With both installed, a game opened through SpatialHub carries both, but only one acts. A hand-over takes under a
second. In 80 seconds of switching, no frame carried both networks. The panel has a switch to turn this off, which
brings back the old rule: never both in one game.

### Looks

![The same Raji crop with no model and with the five looks that come with the plugin](docs/img/looks.jpg)

The five looks are **SpatialHub** (Remix + Natural, the plugin's own), **Fiel** (faithful), **Luz cálida** (warm
light), **Intenso** (intense) and **Rendimiento** (performance). A look stores a value for every slider: strength,
intensity, local tone, local structure, skin, style, and the grade (shadows, contrast, saturation, warmth and the
model's colour). You can save profiles for one game, for all games, or for a viewer page (desktop, videos, or a game
through the viewer).

### Detail where you look

![A desktop with windows, tinted to show the foveation zones: full detail around where you look, a fall-off, and the untouched edges](docs/img/foveation-zones.jpg)

The network's grid is warped on each axis. It is dense where you look and sparser towards the sides. Past the outer
edge of the area, the picture stays exactly as it came. The edit fades out over a wide, smooth band, so you don't see a
line. The zones are sized as viewing angles, using your screen's real size (from its EDID) and your distance from it
(from the camera).

- **Follows:** *Your head* (the 3D monitor's camera, or a webcam if you allow it), *Motion* (whatever moves on its own
  in the picture; the default without a camera), or *Centre*.
- **Follows smoothly (0.5.10).** The area follows your head on a damped spring: no steps, no overshoot, 80 % of a turn
  in under a fifth of a second. With SpatialHub 3.0.22, a webcam follows the head the right way round.
- **History survives every move.** Each pixel is carried through both frames' warps, so the area can glide without
  resetting and flickering. During a sweeping head turn, 159 of 160 frames kept their history.
- **Show the zones** tints them on screen, as in the picture above, so you can tune the size.
- **Several passes, no extra edge (0.4.7).** Each pass can cover the area or the whole picture. A later pass on the area
  keeps the same full zone and then fades out over the rest of the screen, so its edit adds no edge of its own. With
  three passes, the step at the area's edge fell to a third, and the frame-to-frame change no longer stops at a line.

![Light, Moderate and Intense: three sizes of the full-detail area](docs/img/foveation-strengths.jpg)

| Saving | Network's pixels | Game after DLSS, RTX 4090, 4K | Viewer, RTX 5080, 4K at half size |
|---|---|---|---|
| Off | 100 % | 30.6 ms · 23.8 fps | 8.11 ms |
| Light | 72 % | 25.0 ms (−18 %) · 27.2 fps (+14 %) | 6.11 ms (−25 %) |
| Moderate | 53 % | 19.5 ms (−36 %) · 32.5 fps (+37 %) | 4.99 ms (−38 %) |
| Intense | 37 % | 15.5 ms (−49 %) · 36.6 fps (+54 %) | 4.06 ms (−50 %) |

<sub>Measured 6 Dec 2026 in Raji's menu, with the area in the middle and a 32" 16:9 screen at 60 cm. Steering by head
or by motion has no measurable cost. Not measured yet: before DLSS.</sub>

### The viewer pass: desktop, videos, any game

The second module, `viewer.so`, runs the same network inside SpatialHub's viewer, on the frame the viewer has
captured. The desktop, videos and games through the viewer each have their own page, settings and profiles. If an
in-game pass is already working on the same picture, the viewer pass stands aside, so the network never runs twice on
one image.

- **A still desktop costs nothing.** The network runs only when the screen changes: once in 12 seconds on a still 4K
  picture.
- **Videos run once per source frame.** A 24 fps film gets 24 runs a second, and frame generation (Weft) carries the
  edit onto the frames in between.
- **Small text and edges stay clean.** At small network sizes the edit is enlarged with a joint bilateral filter, so
  buttons, thin lines and small glyphs don't get dark rims or flickering specks.
- **Up to three passes**, each with its own size, strength and look.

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

![What foveation saves: network time and frames per second, Off against Light, Moderate and Intense](docs/img/chart-foveation.svg)

## Install

Requirements:

- **SpatialHub 2.7.5 or newer**, and **3.0** for everything in 0.5.x. Its Vulkan layer carries the plugin hook
  (interface version 1). Passes in the viewer need 2.7.7, *Detail where you look* 2.7.9, faces and comparing models
  2.7.17, per-pass coverage 2.7.23, and the first-run picker and the DLL from Downloads 3.0.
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

**From the release tarball.** Download `spatialhub-neural-0.5.4-x86_64.tar.zst` and its `.sha256` from the
[release page](https://github.com/the-cave-dweller/spatialhub-neural/releases/latest), then:

```sh
sha256sum -c spatialhub-neural-0.5.4-x86_64.tar.zst.sha256
tar -xf spatialhub-neural-0.5.4-x86_64.tar.zst
sh spatialhub-neural-0.5.4/install.sh
```

**Direct downloads.** The [latest release](https://github.com/the-cave-dweller/spatialhub-neural/releases/latest)
has `spatialhub-neural-<version>-x86_64.tar.zst` and its `.sha256` (0.5.4:
[tarball](https://github.com/the-cave-dweller/spatialhub-neural/releases/download/v0.5.4/spatialhub-neural-0.5.4-x86_64.tar.zst),
[checksum](https://github.com/the-cave-dweller/spatialhub-neural/releases/download/v0.5.4/spatialhub-neural-0.5.4-x86_64.tar.zst.sha256)).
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
foveated = 1              # detail where you look (0.4.0)
foveated_follow = head    # head | motion | middle
foveated_size = medium    # large (Light) | medium (Moderate) | small (Intense)
compare = split           # the edit on one side of the line

[desktop]                 # viewer pages: [desktop], [video], [viewer], [viewer:<app id>]
enabled = 1
model_resolution = 0.5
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
