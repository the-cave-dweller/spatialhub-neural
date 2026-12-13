# What SpatialHub Neural does, in detail

[Back to the README](../README.md)

## At a glance

| | |
|---|---|
| **The real network, in the game** | DLSS 5's Neural Rendering network runs inside the game's own command buffer. It works on the picture DLSS is about to read, or on the one it has just written, and carries its history along the game's motion vectors. Up to three passes, each at its own size. |
| **Live switch with Neural Forge** | Both can share one game, with only one acting. Switch between them while the game runs (F9, or X on the controller). They never both run on the same frame. |
| **Looks** | Five looks come with the plugin. Save your own for every game or for a single game. |
| **The viewer pass** | The same network on the finished frame in SpatialHub's viewer: the desktop (Full 3D), videos and any game, with or without DLSS. |
| **Foveation** | The viewer can preserve detail on nearby objects and faces while sampling the entire background. Both modules also support a full-detail area that follows motion, stays centred or follows your head. |
| **Edit cache** | The network runs on one frame out of two (or three), and its edit is carried along the motion in between: +9.6 fps in Raji at full size. |
| **Your own models** | LoRA adapters, fine-tunes and the Neural Re-Detailer, downloaded from its author's own page with one click. You can compare two models across the split line. |
| **4K fixed in the viewer** | «Full» at 4K works now (about 22 ms a frame on an RTX 5080). If the network fails, frames pass through untouched and the video keeps playing. |
| **One-line installer** | Prebuilt and checksum-verified, for your user only. No root. |

### The real network, in the game

![Where it runs: two holds inside the game around DLSS, and one in SpatialHub's viewer](img/pipeline.svg)

SpatialHub's Vulkan layer finds DLSS's evaluate in the game's command buffers and calls the plugin there. The plugin
records the network into that same command buffer. The 224 kernel launches are recorded once per size and replayed each
frame, which takes 0.21 to 0.26 ms of the game's CPU time. **Before DLSS**, the network works at the render size, so
the upscaler sees its result. **After DLSS**, it works on the upscaled frame. **Auto** starts before DLSS and moves
after it by itself when a game's input can't be held (with Ray Reconstruction-style guide images, for example). It
says why when it moves.

### Live switch with Neural Forge

![Timeline of 20 live switches between SpatialHub Neural and Neural Forge in Raji](img/live-switch.svg)

With both installed, a game opened through SpatialHub carries both, but only one acts. A hand-over takes under a
second. In 80 seconds of switching, no frame carried both networks. The panel has a switch to turn this off, which
brings back the old rule: never both in one game.

### Looks

![The same Raji crop with no model and with the five looks that come with the plugin](img/looks.jpg)

The five looks are **SpatialHub** (Remix + Natural, the plugin's own), **Fiel** (faithful), **Luz cálida** (warm
light), **Intenso** (intense) and **Rendimiento** (performance). A look stores a value for every slider: strength,
intensity, local tone, local structure, skin, style, and the grade (shadows, contrast, saturation, warmth and the
model's colour). You can save profiles for one game, for all games, or for a viewer page (desktop, videos, or a game
through the viewer).

### Detail where you look

![A desktop with windows, tinted to show the foveation zones: full detail around where you look, a fall-off, and the untouched edges](img/foveation-zones.jpg)

With motion, fixed centre or head tracking, the network's grid is warped on each axis. It is dense around the
selected point and sparser towards the sides. Past the outer
edge of the area, the picture stays exactly as it came. The edit fades out over a wide, smooth band, so you don't see a
line. The zones are sized as viewing angles, using your screen's real size (from its EDID) and your distance from it
(from the camera).

- **Tracking options.** The game layer defaults to motion within the picture. Both modules also support a fixed
  centre and head tracking from the 3D monitor's camera or a webcam. The viewer defaults to depth when foveation is
  enabled. [Depth-selective sampling](#depth-selective-sampling-in-the-viewer)
- **History survives every move.** Each pixel is carried through both frames' warps, so the area can glide without
  resetting and flickering. During a sweeping head turn, 159 of 160 frames kept their history.
- **Show the zones** tints them on screen, as in the picture above, so you can tune the size.
- **Several passes, no extra edge (0.4.7).** Each pass can cover the area or the whole picture. A later pass on the area
  keeps the same full zone and then fades out over the rest of the screen, so its edit adds no edge of its own. With
  three passes, the step at the area's edge fell to a third, and the frame-to-frame change no longer stops at a line.

![Light, Moderate and Intense: three sizes of the full-detail area](img/foveation-strengths.jpg)

| Saving | Network's pixels | Game after DLSS, RTX 4090, 4K | Viewer, RTX 5080, 4K at half size |
|---|---|---|---|
| Off | 100 % | 30.6 ms · 23.8 fps | 8.11 ms |
| Light | 72 % | 25.0 ms (−18 %) · 27.2 fps (+14 %) | 6.11 ms (−25 %) |
| Moderate | 53 % | 19.5 ms (−36 %) · 32.5 fps (+37 %) | 4.99 ms (−38 %) |
| Intense | 37 % | 15.5 ms (−49 %) · 36.6 fps (+54 %) | 4.06 ms (−50 %) |

<sub>Measured 6 Dec 2026 in Raji's menu, with the area in the middle and a 32" 16:9 screen at 60 cm. Steering by head
or by motion has no measurable cost.</sub>

**Before DLSS** (0.5.10), the network works on the 1920x1080 picture DLSS reads, so the zones take a larger share of it:

![Foveation before DLSS in Raji: network time and frames per second, Off against Light, Moderate and Intense](img/chart-foveation-before-dlss.svg)

| Saving | Network's pixels | Network per frame | Game |
|---|---|---|---|
| Off | 100 % | 10.2 ms | 37.5 fps |
| Light | 83 % | 9.5 ms (−7 %) | 38.2 fps (+2 %) |
| Moderate | 67 % | 8.3 ms (−19 %) | 39.4 fps (+5 %) |
| Intense | 47 % | 7.6 ms (−25 %) | 39.6 fps (+6 %) |

<sub>Measured 7 Dec 2026 in Raji, RTX 4090 at 99 %, the area in the middle, the mean of 20 one-second samples per size.
The game is limited by the card, so the saving shows more in the network's time than in the frame rate. A new size is
built in 0.01 s, and while it builds the frames keep the uniform edit.</sub>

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

#### Depth-selective sampling in the viewer

With SpatialHub Neural 0.5.19, enabling foveation in a viewer section of `neural.conf` selects depth by default.
These two switches enable the viewer pass and its foveation.

```ini
enabled = 1
foveated = 1
```

`foveated_follow = depth` selects it explicitly. The other choices are `motion`, `middle` (fixed centre) and
`head`. The in-game layer uses and reports `motion` for a depth selection. Face protection follows the independent
`foveated_faces` switch, which defaults to on. [Profile precedence](DESIGN.md#172-what-the-area-follows)

The depth mode uses the configured model resolution as full density. The viewer
provides left-eye nearness in the red channel, with 1 nearest. The module reads a completed 128 × 72 sample of that
channel and groups it into 32 × 18 cells. Two recent observations with depth contrast and a supported near tail are
needed. A cell enters on three of its sixteen samples over the near threshold and leaves at a slightly lower threshold.
Fresh face boxes from this viewer and a one-cell margin also receive full density. Thin objects between samples can be
missed. The viewer ABI carries neither a confidence channel nor the capture time of the depth map. The sample age in
the status measures the time since the module recorded its probe.

The network compresses one axis to two thirds of its configured size (rounded up, minimum 64). It keeps the other
axis at the configured resolution. Each band gives protected cells full density and spreads the remaining samples
over the entire background, down to a floor of 20% along the compressed axis. The horizontal axis has first choice.
Once an axis is running, it stays selected while its budget fits. At 3840 × 2160 and `model_resolution = 0.5`,
the network grids are 1280 × 1080 horizontally, 1920 × 720 vertically and 1920 × 1080 in uniform fallback.

A missing, stale or ambiguous probe, or a scene too dense in both directions, uses uniform inference. The depth mode
also uses the uniform path for multiple passes, whole-pass coverage, two-model comparisons or a positive far mask.
Cold startup follows the viewer's usual model load. Once available, its uniform graph continues editing while either
compact graph is being prepared. Consecutive frames on the same axis reproject history through both masks. An axis
change, cut or source gap starts fresh history.

The viewer status reports `foveated_near`, `near_axis` and the maximum number of protected cells in any row
(`near_max_row`, out of 32) and column (`near_max_column`, out of 18). `uniform-wide-near` means both
budgets were exceeded. With the overlay enabled, green marks full density and yellow marks reduced density.
Run `tests/run_near_field_test.sh` with a C++20 compiler and GLM headers to check selection, coverage and the
shader's forward, inverse and history coordinates on the CPU. With a CMake test build, `tests/run_fovea_profile_test.sh BUILD`
checks the profiles and reported modes of both modules without opening a graphics device.

##### Optional contrast experiment (0.5.21)

Set `foveated_contrast = 1` in an enabled depth-foveated viewer section. Use `0` for the control with the same
model, scene and settings. The default is 0. The game layer ignores this key.

Once the base depth grid fits, one compute pass reads the captured color and left-eye depth supplied for the
current frame, before the neural pass. It samples an 8 × 6 lattice per unprotected cell. At least two probes must
find a sharp local RGB difference (0.24 in display code) or a spatial depth step (0.10 in normalized nearness).
These cues can pick out text strokes, colored edges and depth boundaries. Thin strokes between probes can be missed,
and high-contrast texture can also qualify. Source depth can have its own capture lag.

Near objects and fresh faces reserve their cells first. Contrast can then add up to four cells per horizontal
band or two per vertical band, only while the remaining background keeps at least 20% of its configured density.
The base grid determines the axis and graph. The warp tapers between adjacent bands. Each frame uses its own
combined mask for sampling and the preceding mask for valid history, including edit-cache reprojection.

The viewer reports `foveated_contrast = on` when recording the pass. `base-uniform` and `waiting-depth` refer to
the base depth selection. `unavailable` means the optional resources could not be created and base sampling continues.
Counts come from the most recent completed contrast frame, identified by `contrast_frame` (0 until the first) and
`contrast_axis`. `contrast_candidates` counts unique cells outside the base mask, `contrast_added` counts those
admitted, and `contrast_limited` counts the rest. The color and depth candidate counts can overlap.
`contrast_added_rows` contains 18 hexadecimal row masks in picture coordinates. With `foveated_overlay = 1` the
tint shows the combined density. The command buffer applies the result directly and the CPU polls the existing
completion marks for diagnostics.

In the reported Cyberpunk 2077 sequence, a distant face and distant texture looked closer to uniform inference
with contrast enabled, while the foreground looked worse. The added cells redistribute a fixed sample budget.
The A/B measured 113–114 FPS with roughly 62–64 additional cells and 116.5–129.9 FPS with the option off.
Unedited frames appeared in both arms and varied between runs. These observations apply to that sequence.
