# What changed in each version

[Back to the README](../README.md) · the design and every measurement: [DESIGN.md](DESIGN.md)

## 0.5.29 — No ghosting on Ray Reconstruction's input

- **What stood still no longer trails over what moves.** With path tracing and Ray Reconstruction, 0.5.11 kept most of the
  previous frames' answer and divided it by this frame's light, so RR was handed the old frames themselves: strong
  ghosting in motion. Now only what the network does to the light (a gain) is kept from frame to frame, carried by the
  game's vectors and held to what this frame's answer allows; RR's own noisy light is multiplied by it.
- Measured with `tests/run_rr_test.sh` (a path-traced scene moving 8 px a frame): the trail behind an object went from
  0.245 stops to none, and the gain's change from frame to frame from 0.49 stops to 0.05. It holds with wrong vectors too.
- On Ray Reconstruction's input the network runs on the game's card on every frame (no edit cache, no other card).

## 0.5.27 — The automatic model prefers the complete official one

With no model chosen, the game and the viewer use the complete official model when its extraction is installed, and pick it up
when it appears later; until then they use Neural Re-Detailer. A partial extraction is skipped, and an explicit choice is kept.

## 0.5.25 — Depth and faces without motion steering

The first pass in the viewer uses depth and face coverage by default on conventional displays; faces are protected
automatically and profiles that followed the motion move to depth. Ultrawide displays keep head tracking.

## 0.5.23 — Blend between passes

With two or three passes, each intermediate pass is blended with its own input before the next one. SpatialHub's
«Pass feedback» sets how much of the result the next pass receives, in the game and in the viewer.

## 0.5.21 — Optional contrast experiment in the viewer

An enabled depth-foveated profile can protect additional high-contrast color and depth edges with
`foveated_contrast = 1`. The base grid reserves near objects, faces and the background sampling floor first.
The viewer reports the candidates and additions per completed frame. In the Cyberpunk comparison, distant detail
looked closer to uniform inference, foreground quality declined and enabling contrast cost frame rate. The option
defaults to off and applies only to the viewer.
[Configuration and counters](FEATURES.md#optional-contrast-experiment-0521)

## 0.5.19 — Depth-selective foveation in the viewer

- Enabling foveation in the viewer now selects depth by default. Near surfaces and detected faces keep full
  sampling density, with reduced density across the remaining picture. The viewer can compress horizontally or
  vertically and uses uniform inference when depth or the sampling budget is insufficient.
- `foveated_follow` accepts `depth`, `motion`, `middle` and `head`. Explicit tracking choices and the prototype
  `foveated_near` flag are supported. The in-game layer uses and reports motion for depth. Foveation starts off.
  [Profile precedence and compatibility](DESIGN.md#172-what-the-area-follows)

## New in 0.5.11: foveation follows the motion and the faces unless told otherwise

- **«Motion and faces» is the default.** When `foveated_follow` and `foveated_faces` are missing from the settings, the
  area follows what moves in the picture and a full-detail box goes on every face SpatialHub sees. Any value already
  saved is kept as it was.
- **It says when the layer gives no motion vectors.** In Cyberpunk 2077 the textures flickered with the model, and
  «Modelo cada» 1 changed nothing. The layer's log showed why: every hold said «motion vectors none: no history» (with
  its history 0, without 75201), because SpatialHub's layer took only two-channel vectors and Cyberpunk hands DLSS its
  vectors in RGBA16F. Without them the network starts afresh on every jittered frame and the edit cache cannot run.
  SpatialHub 3.1.2 now finds those vectors; the plugin says once when none come (`no motion vectors for this upscaler
  from the layer…`) and its status file has `motion = given | none`.
- **No ghost trail on Ray Reconstruction's input when the camera moves.** Rodolfo, with the history kept in place: «veo
  un trail fantasma de los objetos moviendo la cámara». SpatialHub's layer now hands over RR's own motion vectors (the
  first RGBA16F guide of the launch that packs RR's inputs, matched by handle against Neural Forge's journal in both of
  Cyberpunk's RR variants), so the history is carried as with Super Resolution. On a guided input the kept answer is also
  clamped to the range of this frame's answers in the pixel's 3x3, as a temporal upscaler clamps its history, and a
  history left in place (an older layer, no vectors) keeps at least 60 % instead of 85 %.
- **Ray Reconstruction's input is edited steadily, and «auto» no longer leaves path tracing untouched.** Cyberpunk 2077
  with path tracing flickered with the model held before DLSS. The layer's log showed why: on RR's evaluate every hold
  said «with its history 0, without 490», because the layer cannot tell RR's vectors from its normals (they are read in
  the same launch with the same format), and each frame the network answered new path-tracing noise; RR, which splits
  its input by the albedos and gathers the light over many frames, gathered an edit that changed every frame. On an
  input the layer marks as guided (`SHN_FRAME_GUIDED`) the plugin now keeps its own history for it (apart from Super
  Resolution's), which stays where each pixel is when no vectors come, keeps at least 85 % of the previous answer, and
  puts the edit on as a smooth gain on RR's own noisy light (the ratio of answer to proxy over 3x3 of the network's
  grid): RR sees its own noise on light that changes slowly. Detail finer than that is what RR takes for noise anyway.
  The status line says `Ray Reconstruction's input N (its history without the game's vectors M)`. «After the upscaler»
  never ran in Cyberpunk (held after 0): RR writes three images of the output's size in its last launch and the layer
  cannot tell which is the picture, so `placement = auto` now refuses RR's input only while the layer offers an
  «after»; otherwise it edits RR's input this guided way instead of leaving every frame untouched.
- **The look a game has when the settings say nothing is SpatialHub's factory look.** Without `preset`, `intensity` and
  `style` lines the plugin now runs Remix (local tone 0.30, local structure 0.70, skin 0.50) at intensity 2.00 in the
  «natural» style, instead of Reference at 1.00 in the default style. Any line the settings carry still wins, and the
  viewer module keeps its own defaults.
- **The Neural Re-Detailer is the default model.** When the settings carry no `model` line, the plugin uses the
  Re-Detailer if it is installed and fits this network, even when you have extracted NVIDIA's model; without it, it
  falls back to NVIDIA's extraction if there is one, and else leaves the frames untouched as before. `model = official`
  written in the settings stays NVIDIA's model, and any other name is taken as it is. It logs the default once.
- **The game's log and status say the right version.** The layer's own version stayed «0.5.6» from 0.5.6 to 0.5.10; it
  now comes from the project, as the viewer's did.
- **The game's module says its real version.** From 0.5.7 to 0.5.10 `layer.so` reported itself as 0.5.6 in SpatialHub's
  layer log and in its status file, although the files installed were the new ones (`plugin.conf` and the viewer said
  0.5.10). Its version now comes from the build, like the viewer's.

## New in 0.5.10: foveation changes live without a gap, and follows the head smoothly

- **What looked like a stalled foveation was SpatialHub switching the plugin off.** In Raji, turning foveation on or
  changing its size seemed to leave it «waiting» for good, with the network's time frozen. The layer's log showed the
  real cause: SpatialHub's Smoke guard (3.0.24) measured the network's own cost (18.1 ms a frame with it, 3.9 ms without
  it) and switched the plugin's hook off for that game, so no frame reached the plugin any more. SpatialHub 3.0.54 no
  longer judges a chosen effect by its price, only by sinking the game under 30 FPS. The plugin was building every new
  size in 0.01 s.
- **The status says when no frames come.** `foveated` now reads `no-holds`, and `last_hold_s` says how long ago the
  plugin last edited a frame, instead of a misleading `waiting`.
- **No untouched frames while a new size builds.** Turning foveation on or changing its size asks for a graph of a new
  size. Until it is ready, the frames run the uniform graph they ran before (`foveated = building`,
  `foveated_bridged` counts them) instead of passing through untouched.
- **The head is followed on a spring.** The area follows your head continuously, with no steps and no overshoot: 80 % of
  a quarter-width turn in 0.18 s. With SpatialHub 3.0.54 a webcam follows the head the right way round.
- **No rebuilds when the head is lost.** Without a head in sight, the viewing distance stays where it was instead of
  dropping to 60 cm, which used to build two new graphs per loss. The plugin only reads SpatialHub's shared head data: it
  never opens a camera, so the viewer's parallax keeps it.
- **Measured before DLSS.** Raji, 1920x1080 before DLSS on an RTX 4090: the network's time per frame goes from 10.2 ms
  to 9.5 (Light), 8.3 (Moderate) and 7.6 ms (Intense). See [FEATURES](FEATURES.md#detail-where-you-look).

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

![SpatialHub's Settings › Offload: the rendering card, Weft and ShaderBeam on the other card, and «Neural rendering: card: RTX 5080 · round trip»](img/offload-panel.png)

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
and every measurement: [docs/DESIGN.md §20](DESIGN.md#20-plugin-050-the-network-on-the-other-card-6-dec-2026).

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

![A painted desktop with windows, tinted by the debug view: the full-detail area in green, the fall-off in yellow and each face's own full-detail box in cyan](img/faces.jpg)

<sub>Painted on the CPU, no real people: the area (green), its fall-off (yellow), and three faces (cyan) with their
tiles (blue), two of them outside the area.</sub>

### 🧵 Every pass says where it runs, and the area has no edge

With two or three passes and *Detail where you look*, each pass now has its own **coverage**: `area` or `whole`
(`passN_coverage`). A later pass on the area runs on the **wide area**: the same full-detail zone as the first pass,
then fading slowly all the way to the far edge of the screen, so it adds no edge of its own.

![An ultrawide frame's edit, three ways: one pass, three passes before (a hard box) and three passes after (fading to the screen's edge)](img/passes-wide-area.jpg)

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
downloaded and installed for your user, with no terminal. See [Install](../README.md#install) for the other ways.
