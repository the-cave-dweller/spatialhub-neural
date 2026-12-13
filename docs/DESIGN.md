# SpatialHub Neural: design

Rodolfo: «No veo por qué no podrías tener un modo before DLSS … si obtienes la profundidad DLSS directamente del juego.»

SpatialHub's Vulkan layer already sits inside the game and already records a copy of the game's depth into the game's
own command buffer right before DLSS's kernels. This project puts a neural rendering pass at that same point: on the
colour DLSS is about to read ("before DLSS"), and on what it has just written ("after DLSS"). It is an optional plugin;
SpatialHub runs the same without it.

Status: milestone 2, and the viewer's module. The network runs in the hold, before the upscaler (and after it), on the
user's own extracted model, with its history, up to three passes, each at its own size, and a placement that moves by
itself. It runs in a game next to Neural Forge, with one of the two acting and a switch between them while the game runs.
Section 13 is what was built and measured for it on 6 Dec 2026; sections 1 to 12 are the design it grew from, kept as
written except where marked. Since 0.3.0 the plugin has a second module, `viewer.so`, which runs the same network in
SpatialHub's viewer on the finished frame: the desktop, videos and any game. Section 14 is that. Also in 0.3.0: the
edit cache, models of the user's own and what each costs against Neural Forge (section 16, docs/MODELS.md). Since
0.4.0, foveation: the network whole where the viewer looks and lighter towards the sides, steered by the head or by what
moves (section 17). Since 0.5.0, the network on the other card: the round trip, the other card showing the frame, and an
automatic choice between them (section 20).

## 1. The two halves

| | Where | What it holds |
|---|---|---|
| SpatialHub | `capa/neural_plugin.h` | The interface: a C ABI, version 1. |
| | `capa/neural_hook.h` (inside `capa/spatialhub_layer.cpp`) | Finds DLSS's evaluate, calls the plugin, puts the game's compute state back. |
| | `src/neural_plugin_ctl.h`, `src/launch_decision.h` (`ownNeural`) | Is the plugin installed, each game's settings file, and the launch rule. |
| | `src/preferencias.cpp` (Efectos › Renderizado neuronal) | «Dónde corre» → «En el juego · SpatialHub», with its rows. |
| | `src/neural_viewer.h`, `src/neural_stage.*`, `src/neural_viewer_host.h` (0.3.0, section 14) | The viewer's interface, the stage that calls the module on each captured frame, and its settings and status. |
| This repository | `include/spatialhub/neural_plugin.h` | The same interface file, copied (`tools/check_interface.sh` compares them). |
| | `src/plugin.cpp`, `shaders/test_pass.comp` | The plugin: the hold's commands and the pass. |
| | `include/spatialhub/neural_viewer.h`, `src/viewer.cpp` (0.3.0, section 14) | The viewer's module, `viewer.so`: the network on the finished frame. |
| | `tests/` | The hold without a game: a Vulkan program that does what a game does around a DLSS evaluate. |
| | `third_party/OpenDLSS-NR/` | The network's implementation (MIT), unchanged so far. |

The layer is small and is meant to stay still: it knows nothing about networks, models or shaders. Everything that will
change often is on this side.

**Install: SpatialHub's layout for every plugin.** SpatialHub is adopting one layout for all its plugins (its
architecture audit of 2026-12-06), and this is the first one in it. A plugin is a folder named by its id, here
`neural`, in one of the plugin roots:

    ~/.local/share/spatialhub/plugins/neural/      the user's own: no root, and visible inside Steam's container
    /usr/lib/spatialhub/plugins/neural/            the system's (also /usr/local/lib/…, and both under /run/host,
                                                   where Steam's container shows the system's /usr)

with a manifest and the modules it brings:

    plugin.conf       id = neural · abi = 1 · version = 0.1.0 · layer = layer.so · requires = layer
    layer.so          the module SpatialHub's Vulkan layer opens
    viewer.so         (0.3.0) the module SpatialHub's viewer opens, named by `viewer = viewer.so` (section 14)

The layer reads `plugin.conf` first and opens nothing unless `id` is `neural` and `abi` is the interface's version.
**The module's name is `layer.so`**, the family's name for "what the Vulkan layer loads" (next to `panel.so`,
`viewer.so` in other plugins); `layer =` in the manifest can name another file of the same folder, never a path. The
build makes that folder ready in `build/plugin/`; `tools/install-user.sh` copies it to the user's root, and
`cmake --install` to `<prefix>/lib/spatialhub/plugins/neural/`. `SPATIALHUB_NEURAL_PLUGIN=/full/path/module.so` names
a module outright, without a manifest: for tests. The module carries its own C++ runtime and exports one symbol.

`neural_plugin.h` is also the model for the interfaces of SpatialHub's other plugins: C only, one version constant,
`struct_size` first in every struct that may grow, and a table of host functions instead of symbols to link.

**Install, switch off, uninstall.**

| | |
|---|---|
| Install the plugin (this user, no root) | `tools/install-user.sh` |
| Until the installed SpatialHub's layer has the hook | `tools/dev-layer.sh install /path/to/VkLayer_odysseyvk_capa.so` (a build of the hook's branch). It keeps a copy under `~/.local/share/spatialhub/neural-dev-layer/` and makes the user's two layer manifests name it; the user's manifest comes before the system's of the same layer name, so one layer is loaded, never two. The copy does not follow SpatialHub's updates: `tools/dev-layer.sh status` says when the installed layer is newer. |
| Switch it off for a game, while it runs | `enabled = 0` in that game's section of `~/.config/spatialhub/plugins/neural.conf`, or the menu. Within a second. |
| Switch it off everywhere | `enabled = 0` under `[default]` and no game section with `enabled = 1`. A game without `SPATIALHUB_NEURAL=1` in its environment never loads the plugin at all. |
| **Uninstall, one command** | `tools/install-user.sh --remove`: the plugin's folder, the layer copy, and the two manifests back as they were. The settings file stays. |

As installed on the development machine on 2026-12-06: the plugin in `~/.local/share/spatialhub/plugins/neural/`, the
layer copy (SpatialHub 2.6.32's layer plus the hook) through `dev-layer.sh`, and the settings with `[default]` off and
Raji (`[730390]`) on, before DLSS, with the test tint left of the compare line. Checked there without a game: a
process with `ODYSSEYVK=1` loads that one layer, once; with `SPATIALHUB_NEURAL=1` and Raji's id the plugin loads from
its folder and holds; with another game's id, or with Neural Forge's variable, it does not. The installed 2.6.32
launcher does not set `SPATIALHUB_NEURAL=1` yet (the hook's branch does), so until the next package a game needs that
variable in its own launch options, and Neural Forge off for it.

**On for a game** when both hold: the game's environment has `SPATIALHUB_NEURAL=1`, and the library loads and speaks
the interface's version. `spatialhub game`, the launcher every SpatialHub launch line already goes through, sets the
variable from the game's settings at each launch (the Steam line does not have to be rewritten). Without both, the
layer hands the game none of this project's hooks and its kernel-launch hook pays one null check. Verified: with the
layer alone, the test's frames come out as drawn and the log has no `[neural-plugin]` line.

## 2. The interface (version 1)

`neural_plugin.h` is the contract; this is its summary.

- One export, `shn_plugin_entry(host_abi)`, returns the plugin's table or NULL. Another version is not loaded.
- `query_device` (optional), before the game's device is created: device extensions and a chain of feature structs the
  plugin needs. The layer adds the extensions the card has and the game did not ask for, and the chain unless the game
  already passes one of its struct types; if the device cannot be created that way it is created as before and the
  plugin is told (`features_added`). The network needs this (section 8); milestone 1 asks for nothing, so this path is
  written but has not run with a request.
- `create(host, info)` once the device exists: the device, its enabled extensions, the game's Steam id, the settings
  file's path, a folder for dumps. NULL back keeps the plugin out of that device (a game creates several; only NVIDIA
  ones with kernel launches are offered).
- `configure(text)`: the running game's settings lines, at first and whenever the file changes. The layer looks once a
  second.
- `record(frame)`: the call that matters. The game's command buffer, the stage, and the frame's images (colour, depth,
  motion vectors, exposure) with format, extent, usage and, when tracked, layout. The plugin records its commands and
  says what it did: nothing, done, done and compute state disturbed.
- `present(frame)`: once per `vkQueuePresentKHR`. Timings, dumps, releasing what is no longer used.
- `status()`: one line for the layer's ten-second summary.
- `destroy()`: the layer has waited for the device to be idle.

The host gives the plugin `log` (lines go to the layer's log behind `[neural-plugin]`, rate-limited there) and
`device_proc` / `instance_proc`, which return the functions *below* the layer. The plugin never links Vulkan and its
calls never come back through the layer's hooks.

**What `record` may put in the game's command buffer:** barriers, transfer commands, queries, a compute pipeline with
descriptor sets and dispatches, kernel launches. **What it may not:** push constants, anything on the graphics bind
point, dynamic state, render passes, descriptor-buffer binds, secondary command buffers. The reasons are in section 4.

The layer calls one plugin instance from one thread at a time and holds none of its own locks while it does. Nothing
blocks: a plugin that is not ready returns "nothing" and the frame goes on untouched.

## 3. Finding the evaluate

Under Proton, DLSS reaches Vulkan as CUDA kernels: `vkCmdCuLaunchKernelNVX`, on image views it first registers with
`vkGetImageViewHandleNVX`, as a texture (read with a sampler) or as a surface (storage). DXVK and vkd3d-proton pass
each kernel's arguments as CUDA's parameter buffer, in the `pExtras` list `{1, buffer, 2, &size, 0}` with
`extraCount = 1`. The layer reads that buffer (never writes it; at most 4 KiB) and looks its words up among the
registered handles. A handle is a 32-bit number and sits wherever four bytes fit: measured in Raji, the colour's
handles are at multiples of eight, the depth's and the vectors' are not, and reading only 8-byte words found no depth
at all. That gives, per launch, the images it names and how.

No NGX parameters are visible from a Vulkan layer, so the roles are **inferred** (the frame carries
`SHN_FRAME_INFERRED`). Every launch of a command buffer is noted with what it names, and when the buffer ends its
launches say what the evaluate works on:

- The **colour input** is a colour-format image read as a texture that DLSS never registered as a surface (the game's
  own: DLSS's internal images are surfaces) **and** that comes with a **depth** of its own size, also read as a
  texture. The depth is what tells Super Resolution, also as DLAA, from Frame Generation, whose colour is the output's
  size.
- The **output** is the colour surface at least as large that the evaluate **writes before it reads it**. DLSS keeps
  its own history at the output's size, and the history is the other way round: read first, as a texture, and written
  at the end. Measured in Raji: two 4K RGBA16F images, both read and written within one evaluate and both created
  with the same usage; the last launch reads the output and writes the history. Two simpler rules were tried there
  and are wrong: "a surface nothing reads as a texture" matches neither image, and "what the last launch writes" is
  the history, whose edit never reaches the screen (the after-pass ran 4,646 times on it and the picture did not
  change). Among several written before read, the one written latest; two that cannot be told apart leave the output
  unknown, and nothing is done after the upscaler. The plugin goes after the evaluate's **last** launch, whichever
  launch wrote the output.
- **Motion vectors** (RG16F, texture only; in Raji they are at the output's size) and **exposure** (1x1 R16F/R32F,
  texture only).
- A buffer that says the same as an earlier one is an **identification**. Up to four are kept, because **an evaluate
  comes in variants**: measured in Raji, 17 launches, or 22 when five launches that measure the exposure come first,
  alternating. What the first launch names besides the colour tells the variants apart at once, which matters for
  the stage after the upscaler: the evaluate ends 16 launches after the colour is first read in one variant and 21 in
  the other. Before this was told apart, each variant kept undoing the other's identification and under half of the
  evaluates were held. Frame Generation's evaluates get their own identifications and do not undo Super Resolution's.
- Nothing is held on the buffers that identify (two evaluates per variant).
- From then on: the plugin goes **before** the first launch that reads a colour of an identified shape, with that
  very image (a game may hand DLSS its input in one of several images of one shape), whatever the variant; and
  **after** its variant's last launch, only when the variant is known by its first launch.
  A buffer held as a known variant that ends differently takes that identification back and says so in the log.
- One image is not edited twice within a millisecond: Frame Generation reads Super Resolution's input again right
  after it. Presents cannot be used to tell them apart, because a game may record the next frame before the previous
  one is presented. (It was 4 ms, the layer's rule for its depth copy; Raji's menu runs at about 350 frames a second,
  and every other frame went unedited.) This guard is a stopgap: section 7 is the real answer.

The depth handed to the plugin is the one the layer already chooses for the viewer (the depth DLSS registered that
the game used as a depth target in the last three frames), when it has the colour's size; else the one the evaluate
named.

**What inference cannot give**, and what it costs:

| Missing | Needed for | Until then |
|---|---|---|
| Camera jitter | the network's history reprojection; the edit cache | history off, or reprojection without jitter (shimmer on still views) |
| Motion vector units (`MV.Scale`), low-res or not | history, edit cache | assumed from the vectors' size |
| `Reset` | dropping history on cuts | a scene-cut detector of our own |
| Sub-rectangles (Unreal hands DLSS larger images than it renders) | working on the right pixels | the whole image is edited; harmless for a pass without padding rules, wrong for the network's padding |
| The feature (SR, Ray Reconstruction, Frame Generation) by name | never holding RR's noisy input | the depth-size rule above; RR is not told apart from SR yet |
| Pre-exposure | the HDR encode | measured from the frame |

The answer to all of them is section 7.

Handles are small numbers (measured: textures `0x1200008…`, surfaces `0xc`, `0xe`, or `0x194a` on a device that had
made more views), and every 4-byte word of a parameter buffer is compared with them. A kernel argument that happens
to equal a surface's handle would name an image the launch does not use. The log shows, for the first buffers and for
every one that breaks an identification, each named image with the launches that read and write it, so a wrong
identification can be seen; none was seen so far.

## 4. The hold

"Hold" is the name of what Neural Forge does at this point; here it is an **insertion**: the layer is inside the
recording of `vkCmdCuLaunchKernelNVX`, so the plugin's commands simply go into the game's command buffer in front of
that launch (or behind it). Commands in a command buffer run in order. There is no second queue, no submit taken
apart, no fence and no wait on the host.

Neural Forge's first path is different: it splits the game's submit and puts command buffers of its own in between,
which leaves the game's buffers untouched but only works when DLSS's buffer does not also hold the frame's rendering,
and needs every watched image's layout at the submit. Its second path, for games that record frame and DLSS in one
buffer, is this one. DXVK puts whole stretches of a frame in one buffer, so the insertion is needed anyway, and it
covers both cases. A split hold is not planned.

**What is recorded** (`src/plugin.cpp`, `record`), per stage:

1. a timestamp;
2. a global memory barrier: everything that wrote the game's images has finished;
3. the game's colour → our `in` (RGBA16F): `vkCmdCopyImage` when the game's is RGBA16F, else a 1:1 nearest
   `vkCmdBlitImage`, which converts (Raji and other Unreal games hand DLSS `B10G11R11_UFLOAT`);
4. the game's depth → a buffer of ours (`vkCmdCopyImageToBuffer`, the depth aspect, raw; D32, D24 and D16, and R32
   handed over as colour); its motion vectors → our `motion` (a blit to the colour's size);
5. the pass's parameters, with `vkCmdUpdateBuffer` (in order with everything else, so two frames recorded ahead do
   not see each other's);
6. our compute pipeline, our descriptor set, a dispatch: `in`, depth, motion → `out`;
7. `out` → the game's colour, in place (copy or blit, as in 3);
8. a global barrier: every later command, the upscaler's kernels first, sees it; a timestamp.

**The game's images are only touched with transfer commands.** No view of them is made and nothing of ours is bound
to them, so they need only `TRANSFER_SRC` and `TRANSFER_DST`, which DXVK and vkd3d-proton give every image. A native
Vulkan game does not; adding the usage at image creation is safe only where it leaves the image's memory
requirements unchanged (engines that place images in their own heaps size them by those numbers). That check is not
built; the plugin refuses such a colour and says so.

**Layouts.** The layer does not track the game's layouts yet. The barriers in 2 and 8 are memory barriers, which
claim no layout, and the transfers name `GENERAL`. NVIDIA's driver does not look at layouts (the layer's depth copy
has relied on this since 1.13, in every game it runs in), and this project only runs where DLSS's kernels do, which is
NVIDIA. The interface carries a layout per image for the day the layer tracks them.

**The game's compute state** is the part that can go wrong silently. Step 6 binds a compute pipeline and a
descriptor set. A kernel launch touches no bound state, so neither DXVK nor vkd3d-proton binds its own again after
DLSS, and a later dispatch of the game would run with ours. The layer therefore keeps, per command buffer, every bind
the game makes on the compute bind point, **in the order made**: descriptor sets with their dynamic offsets,
descriptor-buffer offsets, embedded samplers, push descriptors (their writes copied), and the pipeline. After the
plugin returns it replays them in that order, so that a later bind disturbs an earlier one exactly as it did the first
time (layout compatibility is not modelled; the order makes it unnecessary). Only binds of the current recording are
kept, so every handle replayed is one the buffer already uses.

- **Push constants are not allowed** in the plugin: they are one block shared with the game's graphics stages and
  binding a pipeline does not disturb them, so not touching them is the whole solution. Parameters go in a uniform
  buffer written in the command buffer.
- **Graphics state is never touched.**
- **What cannot be replayed** marks the command buffer and the plugin is not called in it: a push descriptor with a
  `pNext` chain or of a type not kept, a push through a template (the bind point is the template's, which is not
  followed), a compute shader object, more than 8 sets or 32 dynamic offsets in one bind. Refusing is logged with its
  reason and counted.
- After `vkCmdExecuteCommands` the primary's state is undefined by the specification; the kept state is dropped.
- Not in a secondary command buffer, not inside a render pass (both tracked), not in a pool of a queue family that
  cannot compute.

Tested (`tests/hold_test.cpp`): the "game" binds its pipeline, a descriptor set or a descriptor buffer, and a push
constant, dispatches, launches the kernels, and dispatches again with nothing bound again. Both dispatches write the
right marker with the plugin in between, with descriptor sets and with descriptor buffers.

**Lifetime.** What the recorded commands use (our images, buffers, the descriptor set, which is written once and never
updated) is kept until the device is destroyed, or until no frame has used it for 600 presents and 5 seconds (another
render size). The layer waits for the device to be idle before `destroy`. And every game image the plugin is handed is
marked as read in the layer, whose existing rule then defers the game's own destruction of it by ten presents: a copy
recorded now runs later, and reading memory the game has freed meanwhile is an Xid 31.

**Did it run?** Each hold has two timestamp queries. When both are available the card ran it; the plugin counts
those (`the card ran N`) and their difference is the hold's time on the card. A hold whose slot comes round again 64
holds later without having run is counted as lost.

## 5. Failure modes

Everything fails open: the frame goes to the upscaler as the game drew it.

| What | What happens |
|---|---|
| Plugin missing, or another interface version | Not loaded; one log line; the game as without it. |
| Neural Forge on in the same game | The layer does not load the plugin; the launcher takes Neural Forge out first when ours is chosen (section 9). |
| A game with an anticheat | The layer is inert there, and so is this. |
| Not an NVIDIA card, or no kernel launches | The plugin is not offered the device. |
| Launch parameters that cannot be read | That launch is matched to nothing (counted). |
| Roles not identified, or the output not found | Nothing held before, or nothing after; the log says what each run named. |
| Inside a render pass, secondary buffer, compute state not replayable, queue cannot compute | Refused with its reason, counted, first time logged. |
| The colour cannot be copied both ways, or blitted | The plugin refuses and says which usage or format. |
| No memory for a frame of that size | The plugin records nothing. |
| The device cannot be created with what the plugin asked for | Created as before; the plugin is told. |
| The plugin's pass is wrong | The picture is wrong, the game is not: only our own images are bound to it. |

Not handled yet: a device lost while a hold is pending (the game is gone anyway); VRAM pressure (the network will
need a guard that steps the model resolution down and then off).

## 6. What Neural Forge handles that this must

Read from its documentation (`docs/ARCHITECTURE.md` 4.2–4.10, `PRE_UPSCALER_DESIGN.md`, `PROTON_NGX.md`,
`LESSONS.md`) for understanding. Neural Forge's layer is AGPL-3.0-or-later; none of its code is here and none was
copied. Each item is a fact about games and drivers that any implementation meets.

| Their finding | Here |
|---|---|
| The game's compute state must be bound again after work inside DLSS's buffer; a graphics-only push after a kept one must be replayed | State replayed in order (section 4). We never push constants, so there is nothing of the second kind. |
| Nothing into a secondary buffer, another queue family's pool, a buffer for simultaneous use | First two refused. Simultaneous use: not checked yet. |
| Chaining the network's launches through device counters faulted the GPU inside the game's buffer (Black Myth: Wukong); barriers instead | For milestone 2: barriers between launches when recording into the game's buffer. |
| Frame Generation's buffers were held too: three runs per frame, two on the wrong input | The depth-size rule, separate identifications, the one-millisecond rule. Not tested with Frame Generation; exact only with section 7. |
| Ray Reconstruction's input is the noisy frame: never before the upscaler | Not told apart yet. Needs section 7; until then RR games should use «after DLSS». |
| Inputs that cycle through images of one shape (Expedition 33) | Identified by shape; the image is the one the launch names. |
| A game hands DLSS a rectangle of a larger image (Unreal) | The whole image is edited. Needs section 7 for the network. |
| The depth DLSS is given may be a copy made in the launch buffer from one of two alternating images (GTA V) | The layer's own choice of depth already follows the game's alternating pair. |
| A depth image released while a copy of it is pending: Xid 31 | The layer's deferred release, extended to every image handed to the plugin. |
| Nothing freed under a frame in flight (closing the network under a timed-out frame: Xid 31) | Resources outlive their last use by 600 presents and 5 s; device idle before destroy. Milestone 2 must keep this when the network is rebuilt for another size. |
| Adding image usage can change memory requirements (id Tech) | Usage is not added; such a colour is refused. |
| The model wants a display-referred picture: an HDR encode around it, exposure from the game's 1x1 texture or measured | Milestone 2. The game's exposure image is already found and handed over. |
| Pause menus and loading screens: DLSS stops, nothing to hold | Nothing is held when nothing launches; no other path takes over. |
| A scene cut must drop the history | Milestone 2 (a luma thumbnail compared between holds, as there is no `Reset`). |
| One network frame in flight; a failed build retried with a back-off | Milestone 2. |

## 7. NGX's own words: Neural Forge's Proton, and ours

**What Neural Forge's "patched Proton" is** (read from its `PROTON_NGX.md` and from the copy on this machine,
`GE-Proton11-12-NeuralForge`): nothing of Proton is rebuilt. It is a hard-linked copy of an installed Proton with
three files of its own: a `compatibilitytool.vdf` with the new name; the `proton` script with seven added lines that
set two DLL overrides, `_nvngx=b` and the driver's own `Z:\…\nvidia\wine\_nvngx=n`; and
`files/lib/wine/x86_64-windows/_nvngx.dll`, a Wine builtin that forwards NVIDIA's NGX core export by export and
writes, around every `EvaluateFeature`, a record of what the game told NGX: which image is the colour input, depth,
motion vectors, output and exposure, the jitter, the vectors' units, pre-exposure, reset, the sub-rectangles, and the
feature (Super Resolution, Ray Reconstruction, Frame Generation). The records go to a ring in
`/dev/shm/neural-forge-ngx-<pid>.ring`, which its layer reads and unlinks.

**Why it exists.** Until its 4.0 Neural Forge inferred DLSS's inputs from the kernels, as section 3 does, "with rules
that every new engine needed changed". The wrapper replaced inference with the game's own words. That is the
per-game trouble it solved. It does **not** change how DLSS reaches Vulkan: no CUDA interop inside Wine, no queue or
memory sharing, nothing in DXVK, vkd3d-proton or dxvk-nvapi. The kernels are launched through Vulkan on the Linux
side either way, and a layer sees them on any Proton.

**SpatialHub does not use it.** Checked across every branch: no NGX wrapper, ring reader or Proton patch in
SpatialHub; the layer finds DLSS through the two NVX calls alone, in its own code (the approach Neural Forge started
with). On this machine Steam's default compatibility tool is `GE-Proton11-12-NeuralForge`, so Neural Forge's wrapper
is in fact loaded by every Proton game, but it only writes a ring when `NEURAL_FORGE_ENABLE=1`, and nothing of
SpatialHub's reads it. The hold test in section 10 ran the game on stock `GE-Proton11-12`.

**Which of those problems are ours:** all of the identification ones (the table in section 3). None of the
transport ones.

**What to do about it.** Three options were weighed:

1. *Reuse Neural Forge's Proton when present.* Not workable: its wrapper writes the ring only with
   `NEURAL_FORGE_ENABLE=1`, which also loads Neural Forge's layer, and the two renderers must never share a game; and
   its layer unlinks the ring once mapped. It would also tie us to another project's private, versioned format.
2. *Require it.* No: it would make an AGPL program's install a dependency of ours for no technical gain.
3. *A recorder of our own, written from scratch.* **This one**, as milestone 3. The mechanism is Wine's, not Neural
   Forge's: a builtin DLL named `_nvngx` found through `WINEDLLPATH`, selected with `WINEDLLOVERRIDES`, forwarding to
   NVIDIA's core loaded by full path from `NVIDIA_WINE_DLL_DIR`. Stock Proton needs **no copy and no patch** for it:
   its `proton` script appends the environment's `WINEDLLPATH` to its own (GE-Proton11-12, lines 2150–2152) and
   merges the environment's `WINEDLLOVERRIDES`. So `spatialhub game` can set both when ours is chosen, on any Proton
   the user has. On a Neural Forge copy, `PROTON_NO_NEURAL_FORGE_NGX=1` (its own switch) keeps its wrapper out of our
   games. The recorder is a small PE DLL (mingw-w64, no Wine code): forward every export, and around
   `NVSDK_NGX_{D3D11,D3D12,VULKAN}_EvaluateFeature` write our own record to our own ring, named by a token the
   launcher puts in the environment. The layer matches a record to a command buffer by the colour image's handle, as
   it matches by shape today, and fills `jitter`, `motion_scale`, `pre_exposure`, the reset flag and the exact images
   in `ShnFrame`; `SHN_FRAME_INFERRED` goes away. Without the recorder (a native Vulkan game outside Wine, an NGX
   core that refuses it) inference stays as the fallback. Open points: the D3D resource → `VkImage` lookups (public
   interop interfaces of DXVK and vkd3d-proton), NVIDIA's signature check on the system32 file (Wine keeps the
   requested path for a builtin, so the check reads NVIDIA's file), keeping the export list in step with the driver.

Milestones 1 and 2 do not wait for it: a pass without history needs none of the missing values.

## 8. The network (milestone 2)

`third_party/OpenDLSS-NR` (MIT) is an open implementation of the DLSS 5 Neural Rendering network: a 71-block Swin/ViT
U-net, FP8 activations, 141 MiB of weights, bit-exact against the original per its authors. Input and output are the
same size; it is not an upscaler. Its fast route launches PTX kernels through `VK_NV_cuda_kernel_launch`; its
reference route is GLSL with cooperative matrices. Their figures on an RTX 4070 SUPER: 7.8 ms at 1080p, 12.6 ms at
1440p, 29.3 ms at 4K.

What it takes to run it at the hold:

- **Device.** `VK_NV_cuda_kernel_launch` with its feature (and, for the GLSL route, `VK_KHR_cooperative_matrix`,
  `VK_NV_cooperative_matrix2`, `VK_EXT_shader_float8`) must be enabled on the *game's* device: `query_device`.
- **Recording.** The graph's launches go into the game's command buffer like the test pass does, with barriers
  between launches instead of counter chaining (section 6). Launches touch no bound state; the pre- and post-passes
  are compute shaders, which the layer's replay already covers.
- **Model.** The user's own extraction, a folder with `manifest.json` and stage files. SpatialHub already finds and
  verifies it (`spatialhub neural status`, `src/neural_model.h`: `SPATIALHUB_NEURAL_MODEL`, then
  `~/.local/share/odysseyvk/models/neural-rendering/full`, then Neural Forge's `~/.local/share/neural-forge/model/full`). The plugin reads the same places.
  Nothing extracts, ships or downloads weights here. On this machine the folder is there (11 stages, 153 tensors,
  147.7 MB) and its manifest names the SHA-256 of the user's own `nvngx_dlssnr.dll`, build 310.8.0.0, which matches
  the file he pointed to.
- **HDR.** The network expects a display-referred picture in [0, 1]. Around it: exposure (the game's 1x1 value, or
  measured), a shoulder, the sRGB curve, and the exact inverse on the way back, keeping the original where the encode
  clipped. Our own, from OpenDLSS-NR's documented proxy.
- **History.** The network's temporal lanes want the previous answer reprojected with motion vectors and jitter.
  First without history (what OpenDLSS-NR's own tool does), then with it once section 7 gives the jitter.
- **Loading** on a thread of its own; holds return "nothing" until it is ready; a rebuild for another render size
  never frees what a recorded buffer may still use.
- **Cost.** Before DLSS it runs at render size, the cheapest place. The settings' `model_resolution` scales it down
  further; `strength` is the composite's intensity.

Later: **the edit cache** (run the network every second frame and carry its edit along the motion vectors in
between; needs depth, vectors and jitter, so milestone 4) and **a second GPU** (milestone 5, detailed under the
milestones: «Ida y vuelta», where the edit comes back one frame late, and «La muestra ella», where the display card
runs the model on the finished frame and nothing returns).

## 9. Settings, the menu, the launch rule

`~/.config/spatialhub/plugins/neural.conf` (the layout's place for a plugin's settings): lines of `key = value` under
`[default]`, or before any section, for every game, and under `[<Steam app id>]` for a game's own, which rule over the
default ones. The layer hands the plugin the lines that hold for the running game, default ones first.

| Key | Values | Read by |
|---|---|---|
| `enabled` | 0, 1 | layer and plugin |
| `placement` | `before`, `after`, `both` | layer |
| `preset` | `light`, `moderate`, `reference`, `overdrive`, `remix` | plugin (below) |
| `intensity`, `local_tone`, `local_structure`, `skin_structure` | one value of the preset changed on its own | plugin |
| `style` | `default`, `natural`, `cinematic` | plugin |
| `compare`, `compare_split`, `compare_side` | `off` / `split`, 0..1, `left` / `right`: the edit only on that side of the line | plugin |
| `debug` | `tint`, `insets`, `identity` | plugin (the test pass, with `network = off`) |
| `network` | `full` (the default), `off`: the test pass in its place | plugin |
| `placement` | also `auto`: before the upscaler where its input can be held, after it by itself where not | layer and plugin |
| `model_resolution` | 1, 0.667, 0.58, 0.5, 0.333 (Neural Forge's steps; any value from 0.25): the network's own size, as a part of the picture held | plugin |
| `passes` | 1 to 3: the network again on its own answer | plugin |
| `foveated` | 0 (default) or 1 | both modules |
| `foveated_follow` | `depth`, `motion`, `middle`, `head`. The viewer defaults to depth and the game layer to motion. | both modules |
| `foveated_near` | 1 selects depth, 0 changes depth to motion. Compatibility with prototype profiles (section 17.2). | both modules |
| `pass2_scale`, `pass3_scale` | a later pass's own size (0: the first's) | plugin |
| `pass2_intensity`, `pass3_intensity` | a later pass's strength, times its intensity | plugin |
| `pass2_preset`, `pass2_style`, `pass2_local_tone`, `pass2_local_structure`, `pass2_skin_structure` (and `pass3_…`) | a later pass's own look; what it does not say is the first's | plugin |
| `history` | 1 (the default), 0 | plugin |
| `motion_units`, `motion_sign` | what the game's vectors are, when the default is wrong: `own` pixels of their image (default), `render`, `uv`, `clip`; 1 or −1 | plugin |
| `exposure`, `color_strength`, `auto_mask`, `noise`, `chain` | the scene value that is display white (1), how much of the model's colour (1), the network's own skin mask (1), `moving` noise without a history, launches chained by counters (0) | plugin |
| `grade_shadows`, `grade_contrast`, `grade_saturation`, `grade_warmth` | −1..1 each, 0 none: a grade on the network's answer, after the style's and before the intensity (section 15.4) | plugin |
| `neural_forge` | 1: Neural Forge is the one chosen where both go in the game (section 13) | SpatialHub's launcher |

The viewer's module (section 14) reads sections of its own in the same file, `[desktop]`, `[video]`, `[viewer]` and
`[viewer:<Steam app id>]`, with the look's keys above (not `placement`, `compare…`, `debug`, `network` or `motion_…`;
`passes…` since 0.3.1) and three of its own: `far_mask`, `far_soft` and `model`; its `history` also takes `still`.

Everything but the choice itself reaches a running game within a second. The comparison is drawn in the game's own
picture, so in 3D both eyes see the same split.

**One line for everything (SpatialHub 2.7.0).** Rodolfo: «el modo de pantalla dividida con los gatillos sirve bien para
los efectos del programa, pero para Neural Forge o nuestro modelo no funciona». With SpatialHub's panel over the game,
the viewer paints the game without its shader effects left of the preview's line (the controller's triggers move it)
and with them to its right. The same line divides this plugin's edit: while it is in sight the panel writes where it
is to `/tmp/odysseyvk-capa-<uid>/neural-line` (one number, 0..1 of the picture's width), when it moves and once a
second; the layer looks ten times a second and hands the plugin `compare = split`, `compare_split = <that>` and
`compare_side = right` AFTER the game's own lines, so they rule. The picture as it was is then left of the line and the
edit right of it, as the viewer's effects are. A file not written again for 2.5 s (the panel closed, or died) stops
counting and the game's own compare is back. The settings file is never written for it. `neural_compare_line = no` in
SpatialHub's `serve.conf` (the tab's «COMPARAR») leaves the line to the shader effects alone.
Neural Forge cannot follow that line where it holds DLSS's input or output: MEASURED on 6 Dec 2026 in Raji, its
`compare_mode` 1 and 2 reach its channel and change nothing in either hold (it paints its compare where it pastes its
edit over the presented frame). The edit on one side of a line inside the hold is this plugin's own.

**Presets and styles: Neural Forge's names and numbers.** Rodolfo wants to compare the two renderers side by side, so
ours take the same names and the same values. What Neural Forge has was read from its user guide, its
`DLSSNR_PARAMETERS.md` and `NATIVE_BACKEND.md`, its settings files on this machine (`~/.config/neural-forge/`), its
command line's help, and the strings of the installed 4.7.0 binaries; what each value does inside the network is
OpenDLSS-NR's (`docs/network.md`, `demo/shaders/nr_composite.comp`), which is MIT and kept here.

*Strength presets* set four of the network's inputs and the blend after it, together:

| Preset | Intensity | Local tone | Local structure | Skin structure | |
|---|---|---|---|---|---|
| Light | 0.45 | 0.55 | 0.25 | 0.15 | |
| Moderate | 0.70 | 0.80 | 0.55 | 0.40 | |
| Reference | 1.00 | 1.00 | 1.00 | follows the structure (−1) | NVIDIA's own defaults for the network; the default here too |
| Overdrive | 1.30 | 1.25 | 1.45 | 1.20 | NVIDIA's own runtime stops intensity at 1 |
| Remix | 1.00 | 0.30 | 0.70 | 0.50 | RTX Remix's defaults |

| Value | Where it goes |
|---|---|
| Local tone | the network's input lane 11; also scales the style's grade |
| Local structure, skin structure, auto mask | lanes 12–14: with the auto mask on `1, skin, structure` (a skin below 0 means "as the structure"); off, `structure, −1, −1` |
| Intensity | after the network: `picture + intensity × (network's answer − picture)`; above 1 it extrapolates |

*Style* is one setting with three values, **Default, Natural, Cinematic**: the network's lane 10 gets the style's
number over 128, and Natural and Cinematic add a small grade after the network, each term times the local tone
clamped to 0..1: Natural −0.10 stops of exposure, −0.25 contrast, −0.10 saturation; Cinematic −0.15 saturation only.

**"Overkill" is not a Neural Forge preset.** The name is in none of its documents, in no string of the installed
4.7.0 programs, and there are no saved profiles on this machine. The strongest preset it has is Overdrive, which
SpatialHub's menu calls «Intensa». `preset = overkill` is read as `overdrive`; if Rodolfo means something else (a
profile of his own, or another build), it needs its numbers.

Everything else in Neural Forge is a setting of its own, which no preset touches: the masks (`mask_sky`, on by
default; `mask_dark`, `mask_motion`, each with an intensity, a structure and a threshold; `auto_mask`), passes and
`pass_feedback`, the model's resolution (`preupscale_scale` before DLSS, `working_scale` after: 1, 0.667, 0.58, 0.5,
0.333), how often the model runs (`model_interval` after DLSS; before DLSS its edit cache decides), the network (full
or small), and the finishing after the model (`sharpen_cas`, `clarity_*`, the colour group `colour_mode` /
`edit_saturation` / `edit_contrast` / `edit_detail` / `edit_lut_strength` and its protections). Ours will take them
one at a time as their stage exists: model resolution and the network with milestone 2, the sky mask as soon as depth
is used (it is already held), the cadence with the edit cache, the finishing last.

In this milestone the plugin reads `preset`, the four values and `style`, keeps them, and says them in its log; only
the intensity acts, as the test pass's strength up to 1. The menu has the rows («Fuerza», «Intensidad», «Estilo»)
with the same labels Neural Forge's rows carry in SpatialHub. **Not done:** switching each preset on a running game
with Neural Forge and comparing captures; that comparison only means something once our side runs the network.

**Menu.** Efectos › Renderizado neuronal › «Dónde corre» gains «En el juego · SpatialHub» between «En el juego ·
Neural Forge» and the grey «En el visor», only when the plugin is installed. Chosen, the section shows our rows
(where it acts, strength, intensity, style, compare) in place of Neural Forge's, and keeps the model row and the two
notices: the
model is NVIDIA's and the user's own extraction, and NVIDIA gives no licence to run it outside its own program, so it
is at the user's own risk.

**Editing live, and profiles.** Rodolfo: «debe mostrarse una parte para editar en vivo y guardar perfiles por juego»,
«con tu pestaña en efectos», «con overlay también». All of it is the one section, Efectos › Renderizado neuronal, with
the same rows whoever runs the model:

- *Live.* Every row acts on the game that runs: ours through the settings file (within a second), Neural Forge's through
  its command line (`nfctl::change` in SpatialHub: saved, and put in the running game's channel).
- *Over the game.* The panel SpatialHub opens over a running game (the wheel's «Efectos», the pill, the shortcut) is
  this same tab as a column next to the game's picture, opened on that game's page, with the controller. The section,
  its compare rows and its profiles are there because they are the tab's rows; nothing separate was built.
- *Profiles.* «Perfiles de este juego» and «Perfiles generales»: a button per profile (load; its cross twice deletes)
  and a field that keeps what the page shows under a typed name. Files:
  `~/.config/spatialhub/plugins/neural/profiles/<backend>/<owner>/<name>.conf`, with `backend` `spatialhub` or
  `neural-forge` and `owner` a game's id or `default`. Ours hold our settings' look (placement, preset, intensity,
  style, compare, debug). Neural Forge's are a snapshot of the 23 settings the section edits, put back through its
  command line one change per value that differs: its own `profile` command keeps one list for the running game, not
  one per game. A profile never carries whether the model is on, nor where it runs.
- *Not there yet:* renaming from the menu (the store can); a Neural Forge profile does not hold its per-pass settings,
  colour group or HUD regions, which the section does not edit either; none of this was tried on a real panel over a
  game, only in the panel's CPU test (`tools/test_neural_section.sh` in SpatialHub: both backends, a game's page, the
  column over a game).

**Never both.** `launchdecision::ownNeural`: ours goes in where the plugin is installed, chosen, and the game has no
anticheat; exactly there `NEURAL_FORGE_ENABLE` is taken out of that game's launch, whatever Integraciones says.
`spatialhub game` applies it at each launch. The layer keeps the rule on its side too: with
`NEURAL_FORGE_ENABLE=1` in the game it does not load the plugin.

## 10. Tests and what is measured

`tests/run_hold_test.sh LAYER.so` runs `hold_test` through SpatialHub's real layer with this plugin installed, in a
temporary home, the way SpatialHub expects it (its folder with the manifest, the settings file with the test's game
on in a section of its own and every other game off), with no window: about a second on the card named. It checks pixel values read back from the card, the game's
markers, and that the card ran every hold recorded.

Measured on 2026-12-06 (RTX 4090 and RTX 5080, driver 620.85.02), layer from SpatialHub branch
`claude/neural-plugin-hook`:

| Run | Result |
|---|---|
| RGBA16F colour, 4090 and 5080 | 6 of 8 frames held before and after (the first two identify); left of the line edited to the expected values, right untouched; the output is the enlarged *edited* colour; markers right; the card ran 6 and 6. |
| `B10G11R11` colour (the blit path), both cards | Same; values within the format's precision. |
| The game binding with descriptor buffers, both cards | Same; markers right. |
| `placement = before`, `after` | Only that stage; the other picture untouched. |
| The layer without the plugin; no layer at all | Every frame untouched; no `[neural-plugin]` line. |
| The plugin found through its manifest, and named outright | Both load; a manifest of another id or interface version, or naming a file outside its folder, is left out (SpatialHub's `tools/test_neural_plugin.cpp`). |

**In a game.** Raji: An Ancient Epic (Unreal Engine 4, D3D11 through DXVK, DLSS Super Resolution, 3840x2160 output,
render 1920x1080 in its menu and 2564x1444 after), on the RTX 4090. Launched as SpatialHub launches it (`gamescope -f
-- env … spatialhub game <proton> Raji.exe`, the line Steam has for it), with the branch's `spatialhub game` and
layer, the plugin's build named by `SPATIALHUB_NEURAL_PLUGIN`, and **stock GE-Proton11-12**, not the Neural Forge
copy. The launch line still carried `NEURAL_FORGE_ENABLE=1`: the launcher took it out («Neural Forge stays out of
this game, never both»). Settings: `placement = both`, `debug = tint`, then `insets`, then `enabled = 0`, all
changed while the game ran. Five runs of about 80 seconds; the last one, with everything above in place:

| | |
|---|---|
| Evaluates seen while on | 6,643; held before DLSS 6,636, after DLSS 6,635 (the difference is the evaluates that identify) |
| Run by the card | every one (both timestamps of each hold); 0 lost, 0 refused |
| Identifications broken | 0 (two variants, 17 and 22 launches, each identified once per render size) |
| Recording, on the game's thread | mean 0.010–0.041 ms per hold; up to 22 ms on the three holds that also allocated a dump or a new size |
| The pass on the card, before DLSS | mean 0.34 ms at 1920x1080, 0.64–0.70 ms at 2564x1444, max 2.8 ms (blit in, depth copy, vectors blit from 4K, compute, blit back) |
| The pass on the card, after DLSS | mean 0.63–1.04 ms at 3840x2160, max 2.9 ms (7.4 ms once) |
| The game's compute state | put back on every hold: pipeline, 3 binds, descriptor buffers (DXVK uses them here) |
| Switched off while running | holds stop within a second; evaluates go on; the picture is the game's own again |

The window's picture, captured from the compositor (`spatialhub ctl capture`), shows the before-pass's magenta left
half and line under DLSS's upscaling, the after-pass's cyan top third and badge crisp at 4K, and the game's own HUD
icon drawn over both, untinted: after DLSS is before the HUD. The plugin's dumps of the same run show DLSS's input as
the game drew it and as written back, and DLSS's output with the magenta half in it, as DLSS left it and as written
back. With `insets` the held depth and motion vectors appear in the picture. The viewer kept receiving the layer's
depth and HUD mask throughout. Pictures and logs: `/var/tmp/spatialhub-neural-m1/raji/` on the development machine.

What the game runs changed in the code, each found by its log line: handles at every four bytes, not eight (no depth
was found at all); the two variants of the evaluate; the output told from the history by written-before-read; the
repeat guard from 4 ms to 1 ms.

One thing seen and not explained: in a dump taken during the intro's cutscene, DLSS's output carried the before-pass's
magenta only in patches of the left half, where the input of that same frame was magenta all over; the window
captured eleven seconds later, in a steady shot, was magenta all over the left half. Probably DLSS's own history
across a cut (there is no `Reset` to pass on yet), but it was not checked.

Not tested: any second game; a D3D12 game (vkd3d-proton: push descriptors in a real engine); Frame Generation; Ray
Reconstruction; DLAA; a native Vulkan NGX game; a game through Steam's own launch and container (the test started
Proton directly, with the same line); `query_device` with a request; a game on a non-default queue; a long session.

### Switching between Neural Forge and this plugin while the game runs: the plan, as written before it was measured

Built since: section 13 says what was measured and how it works. The plan below is kept as it was written.

Rodolfo (6 Dec 2026): «sería genial si se pudiera cambiar entre los 2 activamente». Today's rule is «never both in one
game» (`launchdecision::ownNeural` takes `NEURAL_FORGE_ENABLE` out of the launch, and the layer does not load the
plugin where that variable is set). Switching live needs both layers in the game with exactly one acting. Nothing of
it is written; this is what it needs, in order, and what must be measured before any of it ships.

1. **Does Neural Forge stand aside with its model off?** `shmctl set enabled 0` in the channel: whether its layer
   still records its hold (the copy of DLSS's input out and back) into the game's command buffer, or records
   nothing. NOT MEASURED. What was measured on 6 Dec in Raji: with `enabled 0` the picture is the game's own and the
   rate is the game's (55 frames a second against 28-31 with the model), which says the network does not run, not
   that nothing is recorded. To measure: its status while off (`preupscale_state`, `preupscale_hold_ms`, the
   `edit_cache` hold counters over ten seconds) and its layer's own log line for a skipped hold.
2. **Which layer is nearer the game.** If Neural Forge's is above SpatialHub's, what it records comes down through
   our hooks as if the game had recorded it (its kernel launches would be read as part of the evaluate, section 3);
   if below, we never see it. The loader's order for two implicit layers has to be read on this machine, and the
   identification checked with both loaded and Neural Forge's model off.
3. **The guard.** Ours must never act on a frame Neural Forge edits. Neural Forge's channel is its own binary
   format (AGPL: not read from here); its command line is the only way in, and it cannot be run from inside the
   game. So the guard is the panel's, with the layer as a second lock: to go to ours, the panel sends `enabled 0`,
   reads `shmctl status` until it says so, and only then writes a switch file the layer looks at (as the preview
   line's, section 9); to go back, it takes the file away, waits for the layer's own «not holding» in its status
   file, and only then sends `enabled 1`. A crash of the panel in between leaves both off, never both on.
4. **The launch rule.** A third outcome of `ownNeural`: both loaded, one named as the one that starts. Still never
   with an anticheat. The game's page says so when the running game was launched with only one («cambiar pide
   volver a abrir el juego»).
5. **The menu.** «Dónde corre» live between the two where the game has both, the shared compare line as it is, and
   a key or controller shortcut for A/B.
6. **Measured in a game before it ships:** twenty switches back and forth, no crash, no frame with both edits (a
   dump of each hold around every switch), the time each switch takes.

## 11. Milestones

1. **The hold** (this one): interface, hook, compute-state replay, identification by inference, the test pass, the
   menu's place and the launch rule.
2. **The network before DLSS** (done, with its history; section 13)**:** device extensions through `query_device`, model loading from the user's
   extraction, the HDR encode and decode, OpenDLSS-NR's graph recorded into the game's buffer with barriers, strength,
   model resolution, the compare line on the real picture, timings in the log and the menu's «Ahora» row.
3. **Our own NGX recorder** (section 7): exact roles, jitter, vector units, reset, sub-rectangles, the feature. Then
   the network's history, Ray Reconstruction handled, and «after DLSS» placed by NGX's output instead of by counting.
4. **The edit cache:** the network every second frame while the camera moves.
5. **A second GPU**, in the two ways Neural Forge has, with its names in the menu («Ida y vuelta», «La muestra ella»)
   and an automatic choice. Detailed below.
6. Hardening as games ask for it: layout tracking, image usage for native Vulkan games, the VRAM guard, more
   push-descriptor shapes.

### Milestone 5 in detail: the model on the second card

Rodolfo wants for our renderer the same two ways Neural Forge has, plus an automatic one where it makes sense. It
comes after the core renderer works (milestones 2 to 4). What is fixed already, by what was measured on his machine:

- **No image goes from one card to the other directly.** Two NVIDIA cards share no image; a crossing is a read-back
  into ordinary memory on one card's link and an upload on the other's. What worked for Weft's analysis on the other
  card (SpatialHub, `src/weft_remote.*`, branch `claude/gpu-offload`) is one set of host pages that both devices import
  with `VK_EXT_external_memory_host`, which spared 0.3 to 0.9 ms against a buffer each and a copy. The layer already
  turns that extension on in the game's device.
- **What a crossing costs.** A 3840x2160 frame is 33 MB in 8 bits and 66 MB in halves: measured at about 1.3 ms each
  way on the RTX 4090's x16 link, about 5 ms on an idle PCIe 4.0 x4 link and 18 to 20 ms on that link when the desktop
  is crossing it too. Weft's small round trip (1 MB out, 4 MB back) took 3.6 to 3.7 ms. So only render-size data may
  cross per frame, and the menu keeps SpatialHub's warning for a card on four lanes.
- **KWin has to composite on the card the monitor hangs from** (`/var/tmp/spatialhub-kwin-gpu/REPORT.md`): otherwise
  every shown frame crosses once more, whatever this plugin does.

| Mode | What runs where | What crosses | The catch |
|---|---|---|---|
| «En la tarjeta del juego» | everything on the game's card | nothing | the model's time comes out of the game's frame |
| **«Ida y vuelta»** | only the model on the second card; the game's card still shows the frame | out: the held input, depth and vectors at render size (about 8 MB each at 1080p). Back: the model's **edit**, not a picture | the game's command buffer cannot wait for another device, so the edit is one frame late: it is put on the next frame along the motion vectors. That is the edit cache, so milestone 4 comes first |
| **«La muestra ella»** (its network half is built: `viewer.so`, section 14) | the second card shows the frame and runs the model; nothing returns to the game's card and the model never moves back | the finished frame, once | the monitor has to hang from the second card and KWin composite there. In SpatialHub that is the Offload section's «Tarjeta de render» case: the game draws on one card and the viewer, on the display card, already receives its frames. So this mode is the model **in the viewer**, the grey «En el visor» of «Dónde corre», on the finished frame, with the layer's depth and HUD mask (which already reach the viewer) and the viewer's own flow for motion |
| «Automática» | a trial, as Neural Forge's: the game's card and «Ida y vuelta» measured for about a second each, the faster kept, tried again when the render size changes | | only between those two, which a running game can switch. «La muestra ella» is decided at launch (which card draws), so it is chosen, never tried. The default, as Rodolfo asked for Neural Forge's («que la automática sea la default») |

What it takes:

- **The plugin makes its own second device** on the other card (it has the instance through the interface) and the
  shared pages between the two. The interface needs no new call for «Ida y vuelta»: what goes out is recorded in
  `record` like the dump's copies are today, and `present` picks up what came back.
- **«La muestra ella» is not in the game at all.** It is a pass in SpatialHub's viewer, which needs the network to run
  outside a game's device: the same network code, another host. That is a second entry point of this library (the
  layout already has a name for it, `viewer.so`), not a change to the layer.
- **Settings and menu.** `offload = auto | game | roundtrip | second` and the card, per game, written by the menu with
  the rows and names SpatialHub already has for Neural Forge's second card (`launchdecision::NfMode`: Automática, la
  tarjeta del juego, «Ida y vuelta», «La muestra ella») and its notes: the four-lane warning, the desktop composited
  on the other card, and that the trial may leave the model on the game's card.
- **To measure before building:** the model's time on each card at the render sizes in use; the round trip of 24 MB
  out and 12 MB back on the four-lane link with a game filling the display card (Weft's figures were taken without
  one); whether an edit one frame late is visible with the cache, which Neural Forge reports as trailing in its own
  offload.

## 12. Licences

- **Our code** (this repository outside `third_party/`, and SpatialHub's side): PolyForm Noncommercial 1.0.0
  (from 0.5.7; CC BY-NC-SA 4.0 before), the same as SpatialHub (`LICENSE`). No reason was found for the plugin to differ: it is loaded only by SpatialHub's layer,
  through an interface file both carry.
- **OpenDLSS-NR**: MIT, under `third_party/OpenDLSS-NR` with its `LICENSE` and `NOTICE` unchanged and
  `UPSTREAM.md` naming the commit and what was left out. MIT code may be kept inside a noncommercial-licensed project; its
  notice stays with it.
- **FoveatedDLSS5** (0.4.0, section 17): MIT. Its foveation's algorithm is ported, none of its code;
  `third_party/FoveatedDLSS5/NOTICE.md` keeps its notice and says what came from it.
- **Neural Forge**: AGPL-3.0-or-later. Read for understanding only. No code, shader, table or file format of it is
  here. Its AGPL layer could not be combined with code under our license in one library, which is one reason this is a
  separate implementation and not a fork.
- **NVIDIA's weights** are not part of this project. Nothing ships, downloads or extracts them; the user points the
  plugin at a model directory made from their own files. NVIDIA's licences (RTX SDKs License §1(c), §4; NGX EULA
  §1.2(ii)) grant no right to run those weights outside NVIDIA's own runtime: doing so is the user's decision and at
  the user's own risk, and the menu says so. This is not legal advice.
- "DLSS" is NVIDIA's trademark, used to say what the hold sits next to.

## 13. Milestone 2: what was built and measured (6 Dec 2026)

Everything here was run on the development machine: RTX 4090 (the game's card) and RTX 5080, driver 620.85.02, Raji: An
Ancient Epic through Steam's runtime and `GE-Proton11-12-NeuralForge`, gamescope, DLSS Super Resolution with a 1920x1080
input and a 3840x2160 output. Evidence: `/var/tmp/spatialhub-neural-m2/` there (`runs/`, `motion/`, `ui/`, `ui2/`,
`changes.log`).

### 13.1 How the network runs inside a game (`src/nr/`)

OpenDLSS-NR's sources are compiled as they are (`kernels.cpp`, `nr_graph.cpp`, `nr_model.cpp`, `reference.cpp`; one line
changed, `UPSTREAM.md`). What differs is the host under them:

| Upstream | Here | Why |
|---|---|---|
| a device and a queue of its own; uploads submitted and waited for | no queue: an upload is a copy into staging memory that waits, and the next hold records it into the game's command buffer in front of the network (286 MiB of weights, once) | the game's queue is the game's |
| push constants for the GLSL kernels | the same GLSL compiled with `push_constant` defined as `set=1,binding=0`; each parameter block is written once into a slot of a host-visible buffer and bound with a dynamic offset | a plugin may not push constants (section 4) |
| the graph recorded every frame (their demo: secondary command buffers) | recorded ONCE per size on a loader thread into a tape (`nrhost::Tape`), played into the game's command buffer at every hold: 224 kernel launches, 25 dispatches and the barriers between them, 0.21 to 0.26 ms on the game's thread | no secondary buffers in a game's buffer; no strings, maps or files on the game's thread |
| volk | `src/nr/volk.h`: the handful of commands the sources record with are functions that write the tape | the device's functions come from the layer |
| barrier-free chaining by device counters | a barrier between launches by default (`chain = 1` tries the counters) | Neural Forge's lesson in section 6; and MEASURED: chaining gave nothing here (13.5 ms with barriers, 13.7 chained, 2564x1444 on the RTX 4090) |

Around the network, three small passes of ours, after OpenDLSS-NR's demo: `nr_pre.comp` (the display proxy and the 16
input lanes), `nr_blend.comp` (the answer on the proxy, blended with the history by the network's own weight; what it
writes is the next frame's history) and `nr_post.comp` (the style's grade, the intensity, and back to the game's scene
values by luminance ratios with the hue taken in Oklab; the compare line). `query_device` asks for
`VK_NV_cuda_kernel_launch`, `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2` and `VK_EXT_shader_float8` with
their feature structs; the layer (SpatialHub 2.7.2 on) links in those the game does not pass itself. The 2.7.0 layer
left the whole chain out over one clash and the launches still worked (the extension's name went in).

Failure: no RTX 40 (no kernel launches), no model, no memory, a size the graph refuses, a device lost while building:
each leaves the frames untouched, says why once in the layer's log and in the status file, and (but for a lost device)
is tried again after 30 s or when the size or the settings change. Not built: the VRAM guard, a scene-cut detector.

### 13.2 History, and the flicker Rodolfo saw

Rodolfo, watching the first build: «la sombra de la piedra parpadea al moverse». That build had no history: every frame
was invented afresh, on an input the game jitters, and what the network added changed from frame to frame. He was on
this plugin's network before DLSS, with Weft generating frames in the viewer. That it was ours and not Weft's was not
settled by an A/B in the same spot: it is what a network without a history does, and the history is the fix for it.

Now the previous answer goes back into the network (lanes 7 to 9) and into the blend, carried to where each pixel was by
the game's motion vectors. MEASURED in Raji from two frames that follow each other and their held vectors
(`motion/`): the vectors come at the OUTPUT's size (3840x2160), in pixels of their own image, and point from a pixel to
where it was (previous = current + vector): with that, carrying the previous frame leaves an error of 0.0067 to 0.011
against 0.0106 to 0.0136 without carrying; the opposite sign, or render pixels, are worse than not carrying at all. So
the default is «pixels of the vectors' own image»; `motion_units` and `motion_sign` are for a game where that is wrong,
until section 7 gives the game's own words. The camera's jitter is still unknown: the carried answer is off by a part
of a pixel. NOT MEASURED: a number for the flicker with and without the history (the comparison made was not a fair
one); it has to be looked at by Rodolfo in the game.

### 13.3 Placement by itself (`placement = auto`)

The layer offers both stages and the plugin works at one. Before the upscaler when its input can be held; when that has
not been possible for 30 evaluates in a row it moves after the upscaler by itself, says so once («placement: AFTER the
upscaler by itself: …») and in the status file (`placement_now`, `placement_reason`, which the menu's «Ahora» row
shows), and goes back when the input can be held again. «Cannot» is: the plugin refused the colour (it cannot be copied
both ways, or blitted), the layer refused the hold before the launch, or the evaluate reads three or more colour images
of the input's size besides it (`SHN_FRAME_GUIDED`: albedos, normals, as Ray Reconstruction does, whose colour input is
the noisy frame). This is Neural Forge's Auto (before with Super Resolution, after with Ray Reconstruction), by
inference instead of NGX's word.

Tested in `tests/hold_test` (RTX 5080): auto with no guides, before; with three guide images, after from frame 125 on
with the colour untouched; guides until frame 300, back before at once. In Raji: auto resolves to before.
NOT TESTED in a game: Ray Reconstruction (the guide rule has never seen one), Frame Generation, a D3D12 game. DLAA
(input as large as the output): the hold test's network mode is that case and is identified and held; Raji's own DLSS
mode could not be changed from outside the game (it is not in its settings files), so no DLAA run there. When no input
with a depth of its size is found at all, the layer calls neither stage: there is nothing to fall back to.

### 13.4 Sizes and passes

`model_resolution` runs the network on a smaller picture; its EDIT is enlarged and added to the full picture's proxy, so
the game's own detail stays. `passes` runs it again on its own answer; each pass has its size, its strength, its look
and its own history, and its time is in the status file (`pass_ms`).

MEASURED in Raji, before DLSS, RTX 4090, input 1920x1080, both renderers loaded, the same strength and style in both
(Remix, Natural), six readings a second apart each; the game with both standing aside: 73.8 frames a second in this
run (77.6 in an earlier one). Neural Forge's
figure is its own status (`preupscale_network_gpu_ms`), ours the plugin's timestamps around the network:

| Model resolution (network's size) | Ours: network ms | Ours: frames/s | Neural Forge: network ms | Neural Forge: frames/s |
|---|---|---|---|---|
| Full, 1 (1920x1080) | 9.55 | 41.0 | 10.75 | 36.4 |
| Quality, 0.667 (1281x720) | 6.01 | 52.2 | 5.85 | 43.8 |
| Balanced, 0.58 (1114x626) | 5.39 | 52.6 | 5.18 | 41.6 |
| Performance, 0.5 (960x540) | 4.03 | 54.4 | 3.80 | 45.8 |
| Ultra Performance, 0.333 (639x360) | 5.11 | 53.2 | 5.01 | 43.8 |
| 2 passes, Full + Full | 19.33 (10.05 + 9.09) | 31.8 | 21.44 | 27.2 |
| 2 passes, Full + Balanced | 15.39 (9.76 + 5.57) | 36.4 | 17.43 | 28.6 |
| 2 passes, Balanced + Balanced | 10.53 (5.36 + 5.10) | 41.6 | not measured | not measured |
| 3 passes, Full + Full + Full | 28.30 (10.49 + 8.10 + 10.23) | 24.2 | not measured | not measured |
| 3 passes, Full + Performance + Ultra Performance | 19.27 (10.07 + 3.86 + 5.22) | 31.8 | 20.05 | 27.2 |

All MEASURED, none estimated. Reading them: the two run the same kernels with a barrier between launches, so the
network's time is the same within the noise at every size; ours leaves the game more frames a second at each (its hold
is two image copies and three small passes around the network: 0.05 to 0.4 ms). Below about 5 ms the time stops falling
with the size (0.333 is no faster than 0.5 here): 224 launches with a barrier each have a floor, and the game takes the
card back in between. Neural Forge ran with its `model_interval` at 2 and its edit cache as it had them. Per-pass
times are Neural Forge's to give for its own passes; its status has one figure for the network.

The network alone, no game on the card (`tests/hold_test --network`, RTX 4090 with the desktop on it; mean of 100 to
484 holds): 8.44 ms at 1920x1080, 13.48 ms at 2564x1444 (13.71 chained), 6.57 ms at 1710x963 (0.667 of 2564x1444),
4.46 ms at 1282x722 (0.5 of it). Neural Forge's own figure in Rodolfo's session of the same day, in the game at
2564x1444: 13 to 16 ms.

### 13.5 Both in one game, one acting: the live switch

Rodolfo: «sería genial si se pudiera cambiar entre los 2 activamente», and, after he switched Neural Forge on from the
column in a game opened with only ours: «Neural Forge no se está ejecutando en vivo».

**What was measured first** (the gating question of section 10), with `tests/spy_layer.cpp`: an explicit Vulkan layer,
so the loader puts it below every implicit one, that writes down as letters what reaches the driver around each
command buffer that carries DLSS's launches.

| Question | Measured |
|---|---|
| With its model switched off live (`shmctl set enabled 0`), does Neural Forge still record anything in DLSS's command buffer? | **No.** In the five seconds after the change 388 of 390 evaluates carry nothing of its, and every one after that (390 of 390, 407 of 407…); the two exceptions are the first frames. With the model on, every evaluate carries its two blits, its copies, its passes and 224 network launches ahead of DLSS's first launch. Its status then says `preupscale_state=5 (DLSS input identified, not holding)`, `native_running=0`, and the game goes from 36–40 to 78 frames a second |
| Which layer is nearer the game? | **Ours.** `VK_LOADER_DEBUG=layer` in the game: Application → `VK_LAYER_odysseyvk_profundidad` → `VK_LAYER_neuralforge_neural` → Steam's layers → gamescope's → the driver. Inside Steam's container the manifests are numbered in the order found, and ours sorts first by its file's name. So what Neural Forge records never passes our hooks (our identification of the evaluate does not see it), and what this plugin records goes down through Neural Forge's as if the game had recorded it |
| Can both set the device up? | **No, and it showed.** With this plugin's feature structs linked in front of the game's chain, Neural Forge's layer refused its network on that device («the device create info chains a structure the network sets (sType 49) after one this build does not know») and, switched to, left the picture untouched. With both in the game the layer now leaves the plugin's structs out and Neural Forge's layer sets the device up for the same kernels; the plugin takes the launches from the device as it finds it |

**So it is safe, with a guard, and it is built.** SpatialHub 2.7.5:
- *Launch.* Where both are installed and the game uses either, both go in (`launchdecision::ownNeural`:
  `SPATIALHUB_NEURAL=1`, `SPATIALHUB_NEURAL_SWITCH=1`, `NEURAL_FORGE_ENABLE=1`), unless `neural_live_switch = no`, an
  anticheat, or Neural Forge was taken out of that game after a crash of the card. Then the old rule holds: never both.
- *The layer's lock.* With both in, the plugin is called only while `/tmp/odysseyvk-capa-<uid>/neural-switch` names
  this very process (`pid`, `active = ours`). An earlier run's file counts for nothing: ours starts every game standing
  aside.
- *The hand-overs* (`src/neural_switch.h` in SpatialHub; the menu, `spatialhub neural switch`, and the launcher when
  ours is the one chosen). To ours: Neural Forge's model off through its own command line → its status says off and
  not running → 150 ms for its frames in flight → ours on in its settings → the switch file. To Neural Forge: the file
  says so → the plugin's status file says `holding = 0` (nothing of its is recorded and not yet run; written the moment
  it changes) → ours off → Neural Forge's model on. Whoever dies half way leaves both off.
- *The menu.* «Dónde corre» switches live where the game has both; a row «Alternar Neural Forge ↔ SpatialHub» with F9
  on the keyboard and X on the controller while the panel is over the game; «Cambiar en vivo entre los dos» turns the
  whole thing off. A game opened with only one says «Se aplica al volver a abrir el juego».

**Tested in Raji.** Twenty switches in a row, 3.5 s apart: 0.17 to 0.26 s to Neural Forge, 0.68 to 0.72 s to ours (the
wait is Neural Forge saying it is off), no crash. From the spy's log over those 80 seconds: 1,677 evaluates with ours,
1,368 with Neural Forge's, 665 with neither (the hand-overs), **none with both** (no command buffer ever carried more
than one network's 224 launches). The launcher hands a game to ours 0.22 s after its plugin appears.
NOT TESTED: the menu's rows and the shortcut in the real panel (painted on the CPU only), another game, a game on
stock Proton (Neural Forge wants its own Proton copy for its NGX records), what happens if the loader ever puts Neural
Forge's layer above ours (another install order).

### 13.6 The look, and why it differs from Neural Forge's

Rodolfo, on our picture next to Neural Forge's at the same settings: «I liked the different shadows and contrast more
than on NF». What produced it, so that later work does not change it unnoticed:

- Settings: `preset = remix` (intensity 1.00, local tone 0.30, local structure 0.70, skin 0.50), `style = natural`,
  before DLSS, model resolution 1, one pass, `exposure = 1`, auto mask on, colour strength 1. Kept on his machine as
  the general profile «SpatialHub» (`profiles/spatialhub/default/SpatialHub.conf`).
- Build: plugin 0.2.0. He said it of commit `ad7d7cc` (no history, the same noise every frame); with the history
  (`256f702` on) the still picture is the same look. Reference captures, the same scene within seconds:
  `runs/F-both/compare-1-ours.png`, `compare-2-neural-forge.png`, `compare-3-no-model.png`, and
  `runs/G-final/look-spatialhub-reference.png`. Mean difference from the picture without a model, of 255 a channel:
  ours 5.3, Neural Forge 5.0; ours against Neural Forge 3.1.
- What differs from Neural Forge, as far as it can be said without reading its code: the same network and the same
  conditioning values, so the difference is around it. Ours takes the scene value 1.0 as display white, encodes with
  OpenDLSS-NR's proxy (a shoulder above 0.75, the sRGB curve) and comes back by luminance ratios with the hue in Oklab
  and nothing held back (the ratio may reach 4); Neural Forge has its own way back, with settings ours has no
  counterpart for (`transfer`, `transfer_strength = 1.05`, `max_ratio = 1`, `white_point…`). Ours runs the network on
  every frame; Neural Forge ran it with `model_interval = 2` and an edit cache. Ours carries its history without the
  camera's jitter. Which of these makes the deeper shadows was NOT MEASURED.
- A check that the look has not moved: `tools/control-scan.py` (section 15.3) runs the network on one kept frame at any
  settings, so two builds can be compared on the same picture. Done once, for the branch that added the grade: this
  look's result on a Raji frame is the same file bit for bit as 0.2.0's (section 15.5). It is not run by itself.

### 13.7 The model, looked for once

`tools/install-user.sh` runs `tools/find-model.sh`: an extraction already on the computer is used as it is (the
plugin's own folder, SpatialHub's, Neural Forge's); else the user's `nvngx_dlssnr.dll` is looked for (where Neural
Forge keeps the one it was given, the plugin's `import/` folder, the downloads folder) and, with Neural Forge's
command line installed, extracted with its `extract-model`; else it says which file is needed and where to put it.
Tested in a temporary home: nothing there (the instructions); the DLL in `Descargas` (extracted, 11 stage files,
found on the next run). Since 0.4.3 the extraction is the plugin's own (`neural-models extract`, and `extract.so` for
SpatialHub; docs/MODELS.md, «The extractor»), byte for byte Neural Forge's, so Neural Forge is not needed; its command
line is only the fallback of an install without `neural-models`. NOT BUILT: extracting by itself when the file appears
(SpatialHub's side). Nothing ships or downloads the DLL or the weights.

### 13.8 Not done in this milestone

- The menu on a real panel over a game: only painted on the CPU (SpatialHub's `tools/test_neural_section.sh`).
- A submenu per pass with its own look in the menu: the plugin reads `pass2_preset`, `pass2_style`, `pass2_local_tone`
  and the rest; the menu has each pass's size and strength only.
- Ray Reconstruction, Frame Generation, DLAA and a D3D12 game, in a real game.
- The VRAM guard, a scene-cut detector, the edit cache, the camera's jitter (section 7).
- A second render size was only run through the hold test (Raji stayed at 1920x1080 in these runs).

## 14. The desktop, videos and any game: the network in the viewer (built 6 Dec 2026, plugin 0.3.0)

Rodolfo: «revisa si hay forma de aplicarlo en el escritorio y los vídeos, puesto que ya tenemos depth»; and then: «correrlo
donde sea con el visor, aprovechando inyectarlo, en juegos o escritorio».

The plugin has a second module, `viewer.so`, next to `layer.so`. SpatialHub's viewer opens it and runs the same network on
the FINISHED frame it has captured: the desktop (Full 3D), a video, and any game, with or without an upscaler of its
own, including the ones where the hold cannot run. It is GITC Uplift's «On Present» stage (docs/REFERENCES.md) in
SpatialHub's own place for it, and the «La muestra ella» mode of milestone 5. No code of GITC Uplift was taken: nothing
of it is under `third_party/`.

What this section was before («assessed, not built») is kept where it still holds: the rules, and what was to be
measured first, which is now measured (14.10 to 14.12). Everything marked MEASURED was run on the development machine on
6 Dec 2026 (RTX 4090 and RTX 5080, driver 620.85.02); evidence in `/var/tmp/spatialhub-neural-viewer/` there.

### 14.1 Where it sits

The pass goes FIRST, on the captured 2D frame: before the shader effects, before frame generation and before the weave.
In SpatialHub (`src/neural_stage.*`, `VkWeave::neuralSource`): when a source frame arrives, the viewer records the
module's commands in a command buffer of its own and submits it on its own queue at once, and the edited picture takes
the source's place. Whatever the viewer records afterwards comes after it on that queue: the copy frame generation takes
of the real frame, the effects, the depth refinement, the weave. So:

- both eyes are made from the same edited picture, and cannot disagree;
- Weft (and MAKO FG) generate from the EDITED real frames and carry the edit along their own flow: one run of the network
  per SOURCE frame, none per generated frame;
- the frame as it came is kept until the card has run its pass, and the last one stays, for the re-runs of 14.9.

It is not asynchronous: the run is on the viewer's one queue, in front of the frame that shows it, so that frame is later
by the run's time. A second queue or a device of its own for the network is NOT BUILT (14.13).

### 14.2 The interface (version 1): `include/spatialhub/neural_viewer.h`

In the family of `neural_plugin.h`: C only, one version constant (`SHV_ABI_VERSION`), `struct_size` first in every
struct that may grow, a table of host functions (`log`, `device_proc`, `instance_proc`) instead of symbols to link, one
export (`shv_plugin_entry`). The same file is `src/neural_viewer.h` in SpatialHub; `tools/check_interface.sh` compares
both interfaces now.

- `query_device(host, physical_device, request)`, before the viewer makes its device: the extensions and the feature
  structs the network needs, or `refusal`, a sentence that says why this card cannot.
- `create(host, info)`: the device, its queue family, whether everything asked for went in, the settings file, the folder
  for the status file. A card that cannot still gets a module: one that only says why, in its status file.
- `configure(content, text)`: the settings lines of one kind of content (`SHV_CONTENT_DESKTOP`, `_VIDEO`, `_GAME`), at
  first and whenever they change; the viewer's own `aside = <who>` line comes after them (14.8).
- `record(frame)`: ONE CALL PER SOURCE FRAME. A command buffer of the viewer's, the captured `color` (read only: it may be
  the compositor's own buffer), `out` (the viewer's image the edited picture goes to), and optionally `flow` (with its
  scale and which two channels hold it) and `depth`; `SHV_FRAME_HDR` with `paper_white`, `SHV_FRAME_RESET` for a cut,
  `SHV_FRAME_FLOW` when the flow is this frame's; `compare_split`, the preview's line. `SHV_RECORD_NOTHING` back and
  the viewer shows the frame as it came.
- `tick(presented)` once per frame the viewer presents (timings, the status file, releasing), `status()`, `destroy()`.

The manifest gains `viewer = viewer.so`; a plugin without the line has no viewer module, and SpatialHub then shows «En el
visor» in grey («sin el módulo»). `SPATIALHUB_NEURAL_VIEWER=/path/module.so` names one outright, for tests;
`SPATIALHUB_NEURAL_VIEWER_OFF=1` keeps an installed one out of a viewer.

### 14.3 `src/nr/` under two owners

`nrhost::bind` took the layer's host struct; it takes a neutral `nrhost::Owner` now (a log line, the device's functions,
and how to name the device in what it says), which `plugin.cpp` and `viewer.cpp` each fill. `nrnet::Network` and
`nrnet::find` follow. Each module links its own copy of the network's sources and of this host: the two never share a
process, and each keeps its own state.

The viewer owns its device and its queue, so uploads and the graph COULD go the ordinary way there (upstream's
`vk_context.cpp`: a submit and a wait per upload, push constants, the graph recorded every frame). They do not, on
purpose, and the game's host is used as it is:
- the viewer hands over a command buffer and submits it itself, exactly as the layer hands over the game's: a tape played
  into it is the same work for both, and cheaper each frame than recording the graph again;
- the kernels are the SAME prebuilt ones (`nr/shaders`, `nr/ptx`), whose parameter blocks are uniform blocks because a
  game's command buffer may take no push constants: one set of kernels serves both modules;
- the weights' upload (286 MiB) goes into the first frame's command buffer, as in a game. A submit of the loader thread's
  own would need the viewer's queue under a lock with its render thread.
What IS different is in `viewer.cpp`, not in the host: the device's features (14.4), the proxy (14.5), the history's
motion (14.6), per-content settings (14.7) and the status file.

The layer's module is unchanged in what it does: MEASURED after the change, `tests/run_hold_test.sh` passes on the RTX
5080 with the test pass (6 of 8 held before and after, the card ran every one) and with the network (395 of 600 frames
held, 0 failures, left half edited, right half untouched, the game's markers right). The three passes around the network
are compiled a second time with `SHN_VIEWER` defined; without it the shaders' text is what it was.

### 14.4 The device, and the card it runs on

The module asks for `VK_NV_cuda_kernel_launch`, `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2` and
`VK_EXT_shader_float8` with their feature structs, and for the core features the kernels use, which a game's device has
from the game and the viewer's did not: buffer device addresses, 8 and 16 bit storage, half floats, 8, 16 and 64 bit
integers, the Vulkan memory model, subgroup size control and maintenance4 (upstream's `DeviceRequirements` without what
only its tool uses). SpatialHub's `VkDev::createDevice` asks the module once the card is chosen, merges the core structs
into its own (every feature the module sets is turned on) and links the module's own structs behind its chain; if the
device cannot be made that way it is made as always and the module is told. The viewer's device only changes where the
module is installed.

**Which card.** MEASURED on 6 Dec 2026, from the viewer's own log of Rodolfo's Full 3D session on DP-4 (the Odyssey):
«gpu 0: NVIDIA GeForce RTX 4090 … la del monitor 3D», and the viewer on it. The RTX 5080 held the depth network and
Weft's offloaded analysis. Both cards have all four extensions (vulkaninfo), and the module ran on both.
A card that cannot (no kernel launches before the RTX 40; any card that is not NVIDIA's) is refused cleanly: `refusal`
says why («… is not an NVIDIA card …», «… has no VK_NV_cuda_kernel_launch: the network needs an RTX 40 or newer»), the
device is made as always, the module's status file says `capable = 0` with the reason, and SpatialHub's menu shows «En
el visor» in grey with «la tarjeta no puede» and the reason in the «Ahora» row's help. MEASURED with `tests/viewer_test`
on this machine's AMD integrated card (the refusal, nothing recorded, the status file). NOT TESTED: the real viewer on
a card that cannot (no monitor hangs from one here), and an RTX 30.

### 14.5 The picture

- **An SDR capture is display-referred**: 8-bit code values. It is its own proxy: no exposure, no shoulder, no curve on
  the way in, and no tone upgrade on the way back (the network's answer, with the style and the intensity, IS the
  picture). The blit into the module's RGBA16F image and back converts the 8 bits.
- **An HDR capture** (`SHV_FRAME_HDR`) goes through the proxy a game's frame goes through, with `paper_white` over
  `exposure`. SpatialHub's captures are 8-bit today, so the viewer never sets the flag: MEASURED only in
  `tests/viewer_test --hdr` (halves holding scene values: edited, every value finite).
- **The compare line** comes with each frame (`compare_split`): the picture as it came left of it, the edit right of it,
  as the layer's module does with the panel's line in a game. In the viewer the line is the effects preview's own
  (`VkWeave::neuralLine`, the arithmetic of `pintarVista`), so the pass is divided like every other effect, and frame
  generation inherits it because it generates from the edited frames. MEASURED in `viewer_test`: left of the line every
  pixel is the captured one, bit for bit. NOT TESTED on a real panel with its preview open.
- **Depth is for masks, not for the network** (its lanes carry no depth). `far_mask` (0 off, up to 1): what the viewer's
  depth map says is farther than that is left as it came, with a soft edge (`far_soft`): the sky of a video, the
  wallpaper behind the windows. The map is the weave's own (how near in its first channel), the left eye's and possibly
  a frame or two old, so an edge is off by that eye's parallax. BUILT and run with a drawn map in `viewer_test`; how it
  looks on a real desktop was NOT LOOKED AT.

### 14.6 The history, and which model: the two options for the desktop and videos

The network is temporal: it expects its previous answer, carried to where each pixel was. A captured frame has no motion
vectors and no jitter. Two ways to live with that, both in place:

**(a) The official model, with Weft's optical flow as the motion vectors.** `NeuralStage` keeps a Weft of its own
(SpatialHub's `weft.h`, analysis only) on a copy of the last two frames about 540 rows high, in the same submit and
ahead of the module's commands; the flow's last two channels say where each texel of the new frame came from, in the
flow's own texels, which is the «previous = current + vector» the history wants. `history = 1` (the default) uses it;
`history = still` also keeps the history in place where there is no flow (right for what does not move: a desktop);
`history = 0` runs without one, with the same noise every frame so that what the network invents stays put.
MEASURED (`weft_test carry` in SpatialHub: the previous frame read where the flow says, against the new frame, mean
difference of 255, 24 pairs of consecutive frames at 960x540):

| Clip | Carried along the flow | Not carried | Texels the carry leaves worse (by more than 3) |
|---|---|---|---|
| A real 4K camera clip, waves from above, 30 frames a second | 3.75 | 6.58 | 11.4 % |
| A cartoon clip, 25 frames a second | 0.62 | 1.02 | 4.9 % |
| The first clip with heavy grain added (ffmpeg `noise=18`, new each frame) | 20.30 | 24.47 | 29.3 % |
| ONE pair across a cut (two different clips) | 46.19 | 63.68 | 21.8 %, with a mean «motion» of 129 texels |

So the flow carries a clean picture well (the difference falls by about 40 %), grain defeats much of it (the measure is
mostly the grain itself), and at a cut the flow is noise: nothing tells the module a cut today (`SHV_FRAME_RESET` is in
the interface, and the stage never sets it between two frames of the same size). The network's own blend weight is the
only thing between a cut and a ghost of the frame before. NOT MEASURED: what that looks like on screen; a cut detector
is not built. No jitter is missing here, which is the one thing section 13.2 cannot know in a game.

**(b) A single-frame model, supplied by the user.** musubi-tuner-scripts (docs/REFERENCES.md) can train DLSS-NR on single
frames, and such a model needs no motion vectors and no jitter: exactly what the viewer lacks. It is the better fit for
the desktop and videos, and the preference when one is installed. The viewer's model is a setting: `model = <name>`
(default `official`) in the content's section. Any other name is a folder the user made,
`~/.local/share/spatialhub/plugins/neural/models/<name>/`, with the extraction's own layout (`manifest.json`, `model/`)
and a `model.conf` whose `training = temporal | single-frame | unknown` says how it was trained. With `single-frame`
the module never gives it a history or a flow, whatever `history` says. A name that is not installed leaves the frames
untouched and says so («the model «x» is not installed (looked in …)»): no name falls back to another model. Changing
the name while the viewer runs retires the loaded model once nothing recorded can still use it.
BUILT: the setting, the folder, `model.conf`, the no-history rule. MEASURED: a name that is not installed (`viewer_test`).
The registry (listing, importing, downloading, deleting, choosing per page and per profile) is BUILT since: docs/MODELS.md. NOT TESTED: a real single-frame model; there is none on this machine, and nothing here
downloads weights.

### 14.7 Rule 1: the desktop and videos have their OWN settings and profiles

`~/.config/spatialhub/plugins/neural.conf`, sections of their own, read by the viewer once a second:

    [desktop]             the desktop (Full 3D)
    [video]               a video
    [viewer]              a game through the viewer, every game
    [viewer:<Steam id>]   a game's own, over [viewer]

Nothing is inherited from `[default]` or from a game's in-game section (SpatialHub's `tools/test_neural_viewer.cpp`
checks it both ways). Keys: `enabled`, `preset`, `intensity`, `local_tone`, `local_structure`, `skin_structure`,
`style`, `model_resolution`, `history` (0, 1, `still`), `far_mask`, `far_soft`, `model`, and `exposure`,
`color_strength`, `auto_mask`, `noise`, `chain` as in section 9. Since 0.3.0 also the grade of section 15 (`grade_shadows`, `grade_contrast`,
`grade_saturation`, `grade_warmth`), on the same parameter block: the grade's four values first, the viewer's own after them. Since 0.3.1 also `passes` and the later passes' keys
(`pass2_scale`, `pass2_intensity`, `pass2_preset`, `pass2_style`, `pass2_local_tone`, `pass2_local_structure`,
`pass2_skin_structure`, and `pass3_…`), with the layer module's ranges and meaning (14.14).
In the menu (Efectos › Renderizado neuronal): the videos' page and the desktop's page have the tab now, with their own
rows and «Perfiles de vídeos» / «Perfiles del escritorio»; on a game's page «Dónde corre» has «En el visor» as its
third place, which writes `[viewer]` or `[viewer:<id>]` and takes our in-game renderer off for that page. Profiles:
`profiles/viewer/<owner>/<name>.conf`, owner `desktop`, `video`, `default` or a game's id. A page switched on for the
first time starts on half the picture (`model_resolution = 0.5`), and the desktop on the Light preset with
`history = still`.

### 14.8 Rule 2: never twice on one picture

The decision is the viewer's, because it is the one that sees the game: before each source frame (at most ten times a
second) it reads the layer module's status files (`neural-status-<pid>`: `holding = 1`), and a thread that already
existed for the depth labels asks Neural Forge's own status once a second, only for a game that has its layer in it
(before DLSS, after it, both, or its finished frame). While either acts, the viewer hands the module `aside = ours:<game>`
or `aside = neural-forge` after the settings, runs nothing, and shows the frames as they came; when it stops (the game
ended, or its renderer was switched off), the line goes and the pass is back. On the desktop the game is one more window
of the picture, so the desktop's pass stands aside too. Each hand-off is logged once («standing aside: a renderer inside
the game acts on this picture (ours:730390)», «nobody acts inside a game any more: the viewer's pass is back») and the
module's status file carries `aside`, which the menu's «Ahora» row shows («En pausa: ya actúa el renderizado de
SpatialHub dentro del juego»).

MEASURED in SpatialHub's real viewer (the headless bench, a 4K video source at 24 frames a second, the pass running at
24 runs a second): a status file of a «game» holding appeared; two more frames ran (107 against 105), then none for the
seven seconds it held; two seconds after it said it held nothing the pass was running again (154, then 274). Both lines
were logged once. The stage looks ten times a second, so the overlap is under a tenth of a second plus the frames in
flight for our own renderer, and up to about a second for Neural Forge, whose status is a run of its command line.
NOT TESTED: with a real game (Raji with our layer module holding, or with Neural Forge); the Neural Forge side was only
checked as a function of what its status says.

### 14.9 Cost control

- **Run on change.** The capture of a whole screen already drops the buffers whose damage is empty (SpatialHub 2.0), so
  a frame arrives only when the desktop changed: one run per frame that arrives is run-on-change, and the last answer
  stays on screen otherwise. MEASURED in the real viewer on a still 3840x2160 picture: 1 run in 12 seconds. A frame that
  arrived while the network was loading, or before the pass was switched on, is taken as soon as the pass can (asked
  ten times a second), so a desktop that stands still is edited too.
- **A picture that stands still is made again** when the preview's line moves or its settings change, from the frame
  as it came (kept for that), and goes back to the frame as it came when the pass is switched off or stands aside.
- **Videos: one run per source frame.** MEASURED in the real viewer: a 24 frame source with Weft filling a 60 Hz screen:
  281 runs in 11.7 seconds, 24 a second, and the generated frames carry the edit.
- **`model_resolution`**: the network on a part of the picture, its edit enlarged over the whole of it, as in a game.
  (0.3.2) In the viewer the edit is enlarged JOINT-BILATERALLY: each of the four network pixels counts as much as what it
  saw is like the pixel being written (a Gaussian of 0.08 in display code values), and where none of them is alike the
  pixel keeps less of the edit. A desktop has detail below the network's grid at 0.333 (a button's edge, a 1-px line, a
  glyph): the network saw a blend of both sides there, and its edit put on a pixel that is all one side overshot it, a
  dark rim outside a bright button or a bright dash on a line, which flickered on the frames the network ran (every
  third with the edit cache). MEASURED with `viewer_test --every` on a capture of a real 4K desktop at 0.333: specks
  (a pixel at an edge taken more than 16 past the capture's own 7x7 range) 11619 → 6506, fewer than the network makes
  at full size (7229); on a moving picture 6000-14700 a frame, peaking on the network's frames → 4100-5100, steady; mean
  change 5.77 → 5.67 of 255. A network answer that is not a finite number is the proxy, and does not enter the history.
  The layer's module (games) keeps the plain bilinear edit.
- The edit cache with the viewer's flow (`model_interval`): BUILT since, section 16. NOT BUILT: a run on the changed region alone (per window, or the damage rounded up to the network's field); the
  VRAM guard.

### 14.10 What it costs: the module alone, per size (`viewer_test`, 40 frames each)

A 3840x2160 SDR picture (a drawn desktop, a frame of a real 4K video, a capture of Raji), no compare line, the flow at
zero. «Network» is the network's own time on the card; the whole pass (proxy, network, composite) is within 0.3 ms of it.
The RTX 4090 was the card of Rodolfo's Full 3D session at the time (about 40 % busy), the RTX 5080 was nearly idle.

| `model_resolution` | network size | RTX 5080, desktop / video / game | RTX 4090 (busy), desktop / video / game |
|---|---|---|---|
| 1 | 3840x2160 | 21.7 / 21.7 / 21.6 ms | 29.0 / 28.7 / 28.8 ms |
| 0.667 | 2561x1441 | 11.2 / 10.9 / 11.1 ms | 15.1 / 15.0 / 14.7 ms |
| 0.5 | 1920x1080 | 7.3 / 7.3 / 7.1 ms | 9.2 / 9.1 / 9.2 ms |
| 0.333 | 1279x719 | 4.1 / 4.3 / 4.1 ms | 5.6 / 5.2 / 5.2 ms |

The content does not change the cost: only the size does. Weft's analysis for the history (a 960x540 pair) adds 0.47 ms
a source frame (median; 0.70 at p95) on the RTX 4090.

### 14.11 In SpatialHub's real viewer (headless bench, `tools/prueba-aparte.sh`, RTX 4090)

The status file sampled for the last five seconds of each step, the settings changed while it ran (Reference, history
along the flow). The desktop and the Raji capture were offered on every frame (`SPATIALHUB_NEURAL_VIEWER_EVERY_FRAME=1`,
the worst case: a desktop that never stands still); the video is a 24 frames a second source with Weft filling 60 Hz.

| `model_resolution` | desktop: network / runs a second | video (24 fps) | Raji capture |
|---|---|---|---|
| 1 | 27.9 ms / 29 | 28.2 ms / 24 | 28.5 ms / 29 |
| 0.667 | 14.2 ms / 42 | 14.8 ms / 24 | 14.2 ms / 44 |
| 0.5 | 7.9 ms / 60 | 8.9 ms / 24 | 8.0 ms / 60 |
| 0.333 | 5.9 ms / 60 | 4.3 ms / 24 | 5.4 ms / 60 |

So on the RTX 4090 that drives the Odyssey: a 4K video takes the network at full size and still keeps its 24 frames;
a desktop or a game that changes on every frame keeps 60 Hz from 0.5 down, which is why a page switched on for the
first time starts at 0.5. A still desktop costs nothing between changes (14.9). Evidence:
`/var/tmp/spatialhub-neural-viewer/measure/` (`results.txt`, `results-b.txt` and each run's log).

### 14.12 Raji through the viewer, and the look

Raji's own frame (a 3840x2160 capture of the game from gamescope, no model) run through the module as a game's
content, on the RTX 5080: mean difference from the frame as it came, of 255, Light 0.5 / 1.0 (at 1 and 0.5 of the
picture), Reference 3.1 / 5.1, the SpatialHub look (Remix, Natural) 3.0 / 3.8; mean brightness unchanged within 0.8.
At half size the edit is larger and softer (the network sees a smaller picture, and its edit is enlarged). Captures and
a contact sheet: `/var/tmp/spatialhub-neural-viewer/measure/raji/`. NOT DONE: Raji running live through the viewer (the
bench measured its frame, not the game), and the look compared by eye against the in-game pass.

### 14.13 Not built, not tested

- A second queue or a device of its own for the network, so that a run does not delay the frame behind it; a cap on runs
  per second with the edit carried; a run on the changed region alone; a cut detector; the VRAM guard; a window class
  list (browsers and editors off by default); the models' registry.
- The real capture path with the pass: every run in SpatialHub's viewer here was through its test sources (a picture or
  a folder of frames uploaded by the viewer), not through KWin's DMA-BUF or memory frames. The code path is the same
  from the source image on; the import is not.
- A real panel: the menu's new rows were painted on the CPU only (`tools/test_neural_section.sh` in SpatialHub), and the
  preview's line with the pass was not looked at.
- A real game through the viewer, and the hand-off with a real game; a real single-frame model; an HDR capture; a card
  that cannot, in the real viewer; `far_mask` on a real desktop.

**Files.** This repository: `include/spatialhub/neural_viewer.h`, `src/viewer.cpp`, `src/nr/nr_host.*` and
`src/nr/network.*` (the neutral owner, named models), `shaders/nr_frame.glsl` and `nr_post.comp` (`SHN_VIEWER`),
`tests/viewer_test.cpp`, `tests/run_viewer_test.sh`. SpatialHub (branch `claude/neural-viewer`): `src/neural_viewer.h`,
`src/neural_viewer_host.h`, `src/neural_stage.*`, `src/vkdev.*` (the device's wish), `src/vkweave.*` (`neuralSource`),
`src/vkview.cpp`, `src/neural_where.h`, `src/preferencias.cpp`, `tools/test_neural_viewer.cpp`,
`tools/test_neural_section.cpp`, `tools/weft_test.cpp` (`carry`).

### 14.14 Several passes in the viewer (plugin 0.3.1)

`passes = 2` or `3` in a viewer section runs the network again on its own answer, as the layer's module does (13.4):
each pass at its own size (`passN_scale`, 0 the first's), with a history of its own (its own sets, even at the same
size), reading what the pass before it wrote (`out` copied back to `in`), its intensity times `passN_intensity` and its
own look where it says one; the grade only with the last. On the other side of the compare line each pass writes back
what it read, so the line still shows the picture as it came. The edit cache acts on the whole chain: a frame either
runs the network in every pass or carries every pass's last edit along the flow, never some of each, and the chain
runs whenever any pass has no history to carry from; the dropped part is counted over all the passes together. The
status file keeps `pass_ms` one number (the whole record, all passes: an older SpatialHub reads it so) and adds
`passes = N` and `pass_each_ms = a,b,c` (each pass with its small passes around it, from the last frame that ran the
network). NOT DONE: a later pass's history is not dropped when `passes` goes down and back up; it is read again on the
next frame that has it, as one size's history already was when `model_resolution` came back to it.

## 15. The look's controls, measured, and the looks that come with the plugin (6 Dec 2026)

Rodolfo showed a picture, «izquierda original, derecha con mejoras de musubi» (a snow scene: lifted shadows, light
shafts, warmer), and asked for better presets and better sliders for our own renderer, next to «SpatialHub», which
stays as it is. Every statement here is marked: MEASURED (run on his machine that day), READ (in a document or
source named) or ASSUMED.

Evidence: `/var/tmp/spatialhub-neural-presets/` on the development machine (`scan/` the still scans, `runs/S2-looks/`
the captures in the game, `numbers-S2-looks.md`, `contact-sheet-S2-looks.jpg`, `changes.log`).

### 15.1 What was read

- sdbds/musubi-tuner-scripts (AGPL-3.0) and its backend sdbds/musubi-tuner, branch qinglong: the DLSS-NR guide
  (`docs/dlssnr.md`: dataset conditions, «Optional Control Randomization», «Control Response Scan», «Data Contract»),
  the spec (`docs/dlssnr_310_8_0_musubi_tuner_spec_v0.2.md`, §7 and §9), the forward experiment against NVIDIA's DLL
  (`docs/dlssnr_forward_experiment_2026-09-24.md`), `src/musubi_tuner/dlssnr/controls.py`, the GUI's panel and its
  presets (`gui/components/dlssnr_panel.py`, `gui/presets/generate/dlssnr_*.toml`), the dataset templates. Read for
  facts (names, ranges, values, method); no code of it is here.
- huggingface.co/inarikami/dlss5-nr-reverse-engineering, `docs/nr-options-abi.md` and `nr-texture-contract.md`:
  NVIDIA's own options for the network, as its Streamline plugin takes them.
- `third_party/OpenDLSS-NR` (MIT, in this repository): `docs/frame.md`, `demo/nr_pass.h`, `demo/shaders/`.
- Neural Forge's settings on this machine (section 9).

**musubi has no look presets** (READ). It is a training tool: its «presets» are jobs (full or LoRA, single frame or
temporal; an image or a sequence to run), and its inference page has a size, a seed, a device and a numerics choice,
nothing of the look. A look in musubi is five numbers of a DATASET (what the training pairs were conditioned with)
and, above all, the weights it trains. So what it gives us is not a preset to copy but three things: what the
network's lanes mean and where they are valid, a method to measure them, and the fact that the «improvements» of that
picture are other weights (section 15.6).

### 15.2 Every control, side by side

| What | NVIDIA's options (READ, options ABI) | musubi (READ) | Neural Forge (READ, its files here) | Ours: key, range in the plugin, default | In SpatialHub's menu |
|---|---|---|---|---|---|
| On | `mode` 0, 1 | – | `enabled` | `enabled` | «Dónde corre» |
| How much reaches the picture | `intensity`, 0 pass-through, 1 full; a linear blend with the input (READ: 0.5 is the mean of both within 0.00003) | none at inference | `intensity`, over 1 allowed | `intensity`, 0..4, the preset's (1) | «Intensidad», 0..2 |
| Light and tone of each zone | `localToneStrength` (a float; its default is not known) | `nr_tone`, 0..1, default 1; lane 11 | `local_tone` | `local_tone`, 0..4, the preset's (1) | «Tono local», 0..2 (new) |
| Detail and relief | `localStructureStrength` | `nr_structure`, 0..1, default 1; lanes 12 to 14 | `local_structure` | `local_structure`, 0..4, the preset's (1) | «Estructura local», 0..2 (new) |
| The structure on skin | `skinStructureStrength` (1.0 for old callers) | `nr_skin`, 0..1, or −1: as the structure (default) | `skin_structure` | `skin_structure`, −1..4, the preset's (−1) | only through «Fuerza» and the profiles |
| The network masks skin itself | `useAutoMask` (false for old callers) | `nr_auto_mask`, default true: lanes `[tone, 1, skin, structure]`; off `[tone, structure, −1, −1]` | `auto_mask` | `auto_mask`, 1 | no |
| A mask from the game | a `ControlMask` texture, point sampled (READ, texture contract); «manual / semantic masks» in NVIDIA's report | a control file per sample may carry the five lanes per pixel (`[5,H,W]`) | `mask_sky`, `mask_dark`, `mask_motion`, each with a strength and a threshold | **none**: the lanes are one value for the whole picture | no |
| Style | `style`, ids 0, 1, 2 | `nr_style`, any id ≥ 0, lane 10 = id / 128; «output still excludes the DLL's postprocessing color grading» | `style` 0, 1, 2 | `style`: default, natural, cinematic (lane 10 and OpenDLSS-NR's grade for 1 and 2) | «Estilo» |
| The style's own knobs | – | – | `edit_saturation`, `edit_contrast`, `edit_detail`, a LUT, `sharpen_cas`, `clarity_*` | OpenDLSS-NR's demo has a custom style (exposure, contrast, gamma, saturation, hue, vibrance; READ). Ours, new: `grade_shadows`, `grade_contrast`, `grade_saturation`, `grade_warmth`, −1..1, 0; and `color_strength`, 0..1, 1 | «TONO Y COLOR», folded (new) |
| A deprecated global tone | `globalToneStrength` («deprecated in the current SDK») | – | – | – | – |
| A hint of the renderer | `renderPreset` (meaning not known) | – | – | – | – |
| The network's own size | `performanceMode` 1, 2, 3, 4, 6: DLSS's modes, a scaling ratio | a bucket per job | `preupscale_scale`, `working_scale`: 1, 0.667, 0.58, 0.5, 0.333 | `model_resolution`, 0.25..1, 1 | «Resolución del modelo» |
| Passes | – | – | `passes`, `pass_feedback`, per-pass overrides | `passes` 1..3, `passN_scale`, `passN_intensity`, `passN_preset`… | «Pases del modelo», each pass's size and strength |
| What the network takes as white | – (the game's exposure) | the proxy is given, `srgb_proxy` | `preupscale_exposure`, `preupscale_brightness`, `transfer`, `max_ratio` | `exposure`, 0.05..20, 1 | no |
| History | a counter; zero means no history (READ) | a sequence with a reset first frame; the blend's cap is a learned 0.7397 | `model_interval`, its edit cache | `history` 1; the layer's reset flag; no cut detector | «Historial» |
| Noise | a counter hashed with the pixel (READ) | a seed per frame; paired seeds in its scan | – | new every frame with a history; `noise = moving` without | no |
| In the weights, not at run time | – | `--mix` 0..1, `--strength`, `--lora_multiplier` when packing a DLL | – | – (the models milestone) | – |

What we lack, in order of what it would give: (1) a per-pixel mask (the lanes ARE per pixel: the sky, the HUD or a
dark zone can have less tone and structure than the rest; today `nr_pre.comp` writes one value everywhere), (2) the
skin and the auto mask judged on a game with faces, (3) the game's own exposure instead of a constant, (4) a look per
pass in the menu.

### 15.3 The scan, and what each control does (MEASURED)

`tools/control-scan.py` is this plugin's counterpart of musubi's control response scan (READ: a grid of tone and
structure, 0 / 0.5 / 1 each, on stills with no history and the same noise, measuring the change against the input and
its low and high bands under a Gaussian of 6 px). Ours runs `tests/hold_test` once per point on a kept frame, through
SpatialHub's layer, with no window, and writes a PNG and a row of numbers per point. The frame: Raji's own input to
DLSS at the place where the game starts (1920x1080, scene values; dumped with `network = off`, `debug = identity`),
and a second one a few steps away (sunlit stairs). Card: RTX 5080. Numbers are on the display proxy, of 255 a channel.

Local tone (rows) against local structure (columns), intensity 1, default style, frame A. First the change BELOW 6 px
(light and tone), then ABOVE it (detail):

| low | 0 | 0.25 | 0.5 | 0.75 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|---:|
| tone 0 | 0.19 | 0.61 | 1.31 | 1.91 | 2.54 | 2.90 |
| 0.25 | 1.02 | 1.30 | 1.88 | 2.36 | 2.92 | 3.26 |
| 0.5 | 1.90 | 2.11 | 2.62 | 3.03 | 3.56 | 3.78 |
| 0.75 | 2.90 | 3.08 | 3.49 | 3.75 | 4.23 | 4.57 |
| 1 | 3.76 | 3.96 | 4.34 | 4.55 | 4.98 | 5.21 |
| 1.5 | 5.18 | 5.35 | 5.53 | 5.80 | 5.83 | 5.98 |

| high | 0 | 0.25 | 0.5 | 0.75 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|---:|
| tone 0 | 0.15 | 0.52 | 1.05 | 1.52 | 2.03 | 2.21 |
| 0.5 | 0.28 | 0.58 | 1.09 | 1.55 | 2.00 | 2.19 |
| 1 | 0.48 | 0.70 | 1.17 | 1.61 | 2.07 | 2.27 |
| 1.5 | 0.66 | 0.82 | 1.25 | 1.69 | 2.10 | 2.29 |

- **Tone and structure are two different things, as musubi's randomisation assumes** (READ: its target scales the whole
  residual by the structure and the low-passed part by the tone). The detail answers to the structure alone, in a
  straight line up to 1 (0.15, 0.52, 1.05, 1.52, 2.03) and then hardly at all: 1.5 adds 9 %. The light answers to the
  tone, about 3.7 a unit up to 1, less beyond (5.18 at 1.5), and a little to the structure.
- **Both at zero is nearly the picture as it was** (0.20), as NVIDIA's own DLL does (READ: 0.0009 of 1 in musubi's
  experiment).
- **Beyond 1 is outside what NVIDIA and musubi take** (READ: both stop at 1). The structure has nothing there; the
  tone goes on, by extrapolation. Overdrive's 1.25 and 1.45 are Neural Forge's numbers and are kept for comparing with it.
- **Intensity is a straight line** through 0, 0.25 … 2: 0.02, 1.10, 2.21, 3.31, 4.41, 5.52, 6.62, 8.83. Above 1 it
  exaggerates the same edit; nothing new comes.
- **What the model does at Reference**: the dark quarter of the picture 1.0 darker, the middle 0.9 darker, the bright
  quarter 2.5 brighter (contrast), 6 % less chroma, a touch cooler.
- **Style**. Natural at tone 1: the dark quarter 3.6 DARKER, the middle 1.2 brighter, chroma 3 % up and warmer, although
  its grade alone (−0.10 stops, −0.25 contrast, −0.10 saturation) would do the opposite: lane 10 changes what the
  network answers, and the grade is made for that answer. Cinematic: flatter (the bright quarter 1.1 down, the dark 0.7
  up) and 12 % less chroma. This is the «different shadows and contrast» of section 13.6.
- **The skin and the auto mask do nothing here** (4.41 against 4.51, 4.52 and 4.49): Raji's girl is a few pixels tall.
  NOT JUDGED; it needs a game with faces.
- **`exposure` is a calibration, not a look**: from 0.25 to 4 the change goes from 4.66 to 3.73 at Reference. With a
  style it moves the picture more (the style's curve turns about the middle of whatever is called white).
- **`color_strength`**: at 0 the chroma is the frame's own (1.73 both) and red minus blue nearly (8.09 against 8.19),
  where Reference has 1.62 and 7.51; the light is still the model's. The game's palette kept. Used by «Fiel».
- **The model's size**: smaller is NOT gentler. At half size the low band is 7.74 against 4.98 on frame A, and the
  detail 1.83 against 2.07 (it is an enlarged edit); on frame B the half-size look is weaker instead (2.16 against
  3.27 for the SpatialHub look, where A gives 4.61 against 3.61). No compensation holds for both, so «Rendimiento»
  has none.
- **Passes**: a second pass doubles the edit (8.84, detail 4.28), a third triples it (12.85), each at its cost. An
  intensity of 2 gives almost the same numbers (8.83, 4.14) for nothing.

### 15.4 The grade (new)

What the conditioning cannot do is move the whole picture's tone or colour: the model is not asked for «warmer». So
the network's answer gets a grade of ours after the style's and before the intensity, in `nr_post.comp` (`nrGrade`),
on display code values; with more than one pass, on the last one only. All four at zero it is not run and the
picture is the same bit for bit (15.5).

| Key | −1..1, 0 none | MEASURED on frame A, over Remix |
|---|---|---|
| `grade_shadows` | `x + s·c·x(1−x)^8`: a lift that is largest a ninth of the way up and leaves black and the upper half; c 2.309 above zero (+0.10 at 1), 1 below (a toe) | +0.3: dark quarter +6.0, middle +2.9, bright +1.0 · +1: +20, +10, +3.3 · −1: −8.7, −4.3, −1.5 |
| `grade_contrast` | the style operator's own blend towards a smoothstep curve (Natural is −0.25 of it) | ±0.25: the dark quarter ∓5.7, the bright ∓2.3 (it turns about the middle of the range, and Raji is below it) |
| `grade_saturation` | the style operator's own HSL multiplier, added to one | ±0.2: chroma ±19 % |
| `grade_warmth` | red × (1 + 0.1 w), blue × (1 − 0.1 w), at the same luminance | ±0.5: red minus blue ±7.7, the luminance unchanged |

The first curve tried for the shadows, `x(1−x)^4`, lifted Raji's bright quarter 60 % as much as its dark one (a dark
game is all «shadows» to it); the eighth power gives a sixth. Cost, MEASURED in Raji on the RTX 5080 at 1920x1080:
the hold takes 6.86 and 6.88 ms without the grade and 6.94 and 6.85 ms with it: nothing that can be told from the noise.

### 15.5 The looks that come with the plugin

`profiles/*.conf`, copied next to the module (`<plugin folder>/profiles/`): lines of settings with a value for every
slider, and `order = N` for the list. SpatialHub lists them under «Perfiles generales» after the user's own (so
Rodolfo's «SpatialHub» stays first, and is his file), marks them «Incluido con el complemento», and cannot delete or
overwrite them; a profile of the user's with the same name hides the plugin's. A profile is put over the DEFAULTS,
not over what was loaded before: without that, a profile saved before the grade existed would keep the grade of the
one before it.

| | SpatialHub | Fiel | Luz cálida | Intenso | Rendimiento |
|---|---|---|---|---|---|
| `preset` (what «Fuerza» starts from) | remix | reference | remix | reference | remix |
| `intensity` | 1.00 | 1.00 | 1.00 | 1.30 | 1.00 |
| `local_tone` | 0.30 | 0.00 | 0.00 | 1.00 | 0.30 |
| `local_structure` | 0.70 | 0.75 | 0.70 | 1.00 | 0.70 |
| `skin_structure` | 0.50 | −1 | 0.50 | −1 | 0.50 |
| `style` | natural | default | default | natural | natural |
| `auto_mask`, `exposure` | 1, 1.00 | 1, 1.00 | 1, 1.00 | 1, 1.00 | 1, 1.00 |
| `color_strength` | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| `grade_shadows` / `contrast` / `saturation` / `warmth` | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0.50 / 0 / −0.10 / 0.40 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| `model_resolution`, `passes`, `history` | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 0.5, 1, 1 |

Why each:
- **SpatialHub**: Rodolfo's look of section 13.6, for every user. On his machine his own file of that name is the one
  listed and loaded.
- **Fiel** (faithful): the model's detail on the game's own light and colour. No tone (the lane that relights), three
  quarters of the structure (two thirds of Reference's detail), none of the model's colour.
- **Luz cálida** (warm light): what he liked in that picture, as far as a grade goes (15.6). No tone, so the game's own
  light, shafts included, is left alone (ASSUMED for shafts: there are none where it was measured; MEASURED is that
  tone 0 leaves the low band at 1.8 against 5.0 at Reference); Remix's structure; shadows lifted, a tenth less colour,
  warmer.
- **Intenso** (strong): Reference's lanes, which are the values the network takes (nothing above 1, where the
  structure answers no more), the intensity Overdrive has, and the Natural style for its deeper shadows.
- **Rendimiento** (performance): the SpatialHub look with the network on half the picture. MEASURED in Raji:
  3.0 ms against 6.75 ms on the RTX 5080 (4.0 against 9.6 on the RTX 4090 in section 13.4), 82 % of its detail, and
  a stronger light at that place (above).

**In the game** (MEASURED: Raji, 730390, one run, the same place and the game standing still; headless gamescope on
the RTX 5080, before DLSS, 1920x1080 into 3840x2160; three screenshots a look, averaged; numbers over the 75 % of the
picture that does not move, of 255; two captures without a model differ by 0.7 to 0.95 there):

| Look | Difference from no model | Dark quarter | Middle | Bright quarter | Chroma | Red − blue | The same frame's input to DLSS: difference · low · high |
|---|---:|---:|---:|---:|---:|---:|---|
| No model | 0 | 51.5 | 84.1 | 122.3 | 1.80 | 9.5 | – |
| Light | 1.36 | 51.1 | 83.7 | 122.8 | 1.77 | 9.7 | 0.85 · 1.01 · 0.26 |
| Moderate | 2.96 | 50.9 | 83.9 | 124.6 | 1.73 | 9.6 | 2.32 · 2.69 · 0.85 |
| Reference | 4.97 | 50.3 | 83.4 | 126.5 | 1.71 | 9.5 | 4.36 · 4.99 · 2.07 |
| Overdrive | 7.44 | 50.2 | 84.5 | 130.1 | 1.68 | 9.6 | 6.15 · 7.01 · 2.97 |
| Remix | 2.59 | 51.2 | 83.6 | 123.9 | 1.75 | 9.4 | 2.14 · 2.33 · 1.50 |
| SpatialHub, Rodolfo's own profile | 4.11 | 49.3 | 85.5 | 123.2 | 1.77 | 9.2 | 3.60 · 4.20 · 1.88 |
| SpatialHub, the plugin's | 4.00 | 49.4 | 85.5 | 123.0 | 1.77 | 9.3 | 3.56 · 4.16 · 1.88 |
| Fiel | 1.99 | 51.1 | 83.5 | 123.0 | 1.78 | 9.6 | 1.66 · 1.77 · 1.34 |
| Luz cálida | 6.47 | 62.9 | 90.2 | 126.0 | 1.72 | 14.9 | 5.18 · 6.05 · 1.49 |
| Intenso | 9.97 | 49.1 | 88.3 | 124.6 | 1.70 | 8.9 | 9.15 · 11.18 · 3.25 |
| Rendimiento | 5.69 | 48.8 | 87.2 | 125.1 | 1.76 | 9.1 | 4.83 · 5.71 · 1.54 |
| Neural Forge, Remix + Natural (its nearest to SpatialHub) | 3.89 | 49.8 | 83.9 | 118.6 | 1.73 | 9.2 | – |
| Neural Forge, Reference | 4.22 | 52.4 | 84.1 | 124.1 | 1.64 | 9.6 | – |
| Neural Forge, Reference + Natural at 1.3 (its nearest to Intenso) | 10.34 | 49.6 | 80.6 | 109.1 | 1.53 | 7.8 | – |

- **«SpatialHub» has not moved.** Against the reference capture of section 13.6 (another run, the RTX 4090, plugin
  0.2.0): 1.06 over the still part, where two captures of the same look three minutes apart differ by 0.83, and the
  same mean luminance (85.87, 85.88); Remix and the picture without a model are 3.6 and 4.1 away from it. And on a kept frame its result is
  the same file bit for bit as the 0.2.0 build's (`scan/regress/`, SHA-256 `c2d723f5…e527` both).
- **The stills predict the game**: the last column, taken from the plugin's own dump of one frame in the game, is
  within a tenth of the scan's row for the same look.
- **Ours against Neural Forge at the same numbers** (Remix, Natural): both deepen the dark quarter (−2.2 ours, −1.7
  theirs); ours lifts the middle (+1.4) and keeps the bright quarter (+0.9), theirs leaves the middle and takes the
  bright quarter down (−3.7). With the Natural style at tone 1 and 1.3 theirs darkens the bright quarter by 13; ours
  lifts it by 2. Its settings say why as far as they can: `max_ratio = 1` (never brighter than the game drew), a
  transfer of its own. That is the contrast Rodolfo preferred, in numbers.

### 15.6 How far «Luz cálida» goes towards that picture, honestly

The picture (a JPEG, its two halves measured the same way, not the same pixels): the dark quarter 21 brighter (74 to
95, +28 %), the middle +2, the bright quarter −5, a fifth less chroma, red minus blue +13. «Luz cálida» in Raji: the
dark quarter +11.4 (51.5 to 62.9, +22 %), the middle +6, the bright quarter +3.7, 4 % less chroma, red minus blue
+5.4. So the shadows and the warmth are there, in a darker game; the bright end is not pulled down, on purpose (a
negative contrast would do it; he did not ask for a flatter picture).

What no setting gives: light shafts where the game draws none, and surfaces drawn again (in his picture the tree's
snow is different snow). That is in the weights. The stock network was never asked for it, and a grade cannot invent
it. It needs the model that made the picture, which the user would have to bring (sections on models, later): no
such weights are published that we may fetch (the research notes of that day), and nothing here downloads any.

### 15.7 Sliders: done, and proposed

Done (plugin and SpatialHub 2.7.5's page): «Tono local» and «Estructura local» as sliders, as Neural Forge's page
has them; «Fuerza» sets the four values together and shows none when one was moved; the folded «TONO Y COLOR» with
«Sombras», «Contraste», «Saturación», «Calidez» (−1..1 around 0) and «Color del modelo» (0..1); profiles carry every
value; the plugin's looks in the list.

Proposed, not done:
1. **A sky mask** (and a dark-zone mask), as lanes per pixel from the depth the hold already has: `mask_sky = 1`,
   on by default as Neural Forge has it. The lanes are per pixel in the network; ours are constants.
2. **«Estructura local» up to 1.5 instead of 2**, with a mark at 1: MEASURED, nothing comes above 1. Kept at 2 for
   now so that the numbers can be compared with Neural Forge's page.
3. **«Piel»** (0..1, and «como la estructura») and **«Máscara automática»**: to be judged on a game with faces first.
4. **The game's own exposure** for the proxy where the upscaler is given one, instead of a constant; no slider.
5. **A look per pass** in the menu (the plugin reads `pass2_preset`, `pass2_style`…).
6. **The default for a new user**: Reference (NVIDIA's numbers) today. «SpatialHub» is the look that was chosen by
   eye; making it the default is Rodolfo's to say.

### 15.8 Found on the way: the dump of a hold was written too early

The timestamps that say «the card ran this hold» are reset inside the hold's own command buffer. Until the card gets
to it, the pool still holds the timestamps of the hold that used that slot 64 holds before, all available, and
`present` took them for the new hold's: its dump was written while the card was still copying the pictures out.
MEASURED in Raji with 0.2.0: the «in» file of a dump black in its upper part (a fifth to three quarters of it) and the
«out» file whole (the files are written one after the other, top down, while the copies land). Fixed: a slot's first timestamp must differ from the one it had when last
read. The times in the status file had the same flaw (a hold could be given the times of the hold 64 before it);
their means over many holds should be the same either way (ASSUMED: each hold still gives one reading).
**This touches section 13.2**: the vectors' units and sign were worked out from dumps of three holds in a row, and
those «in» files are black in their upper part too (`/var/tmp/spatialhub-neural-m2/motion/`). The conclusion may
well hold (the lower part was real), but it is NOT VERIFIED until it is measured again with whole files.

Not done here: nothing was looked at in motion (every number above is of a still view), no second game, no game with
faces, D3D12 or HDR; the menu's new rows were painted on the CPU only (`tools/test_neural_section.sh` in SpatialHub),
not seen on the real panel.

## 16. Plugin 0.3.0: the edit cache, models of the user's own, and what costs what (6 Dec 2026)

Rodolfo's points 3 and 4: models of the user's own (docs/MODELS.md has all of it), and the cost against Neural Forge.
Everything here MEASURED on the development machine on 6 Dec 2026 unless marked; evidence in
`/var/tmp/spatialhub-neural-030/` (`runs/R0-before`, `R1-new`, `R2-cache`: `perf.txt`, screenshots, logs; `viewer.txt`;
`models-scan/`; `regress-final/`; `changes.log`).

### 16.1 The edit cache (`model_interval = 1..4`, both modules)

Neural Forge's `model_interval = 2`, ours: the network runs on one frame of N; on the frames between, `nr_cache.comp`
reads the last answer and the proxy it stood on where each pixel was (the game's motion vectors; in the viewer, Weft's
flow), and puts their difference, the network's EDIT, on this frame's own proxy. Where the carried proxy is farther
than `cache_low`..`cache_high` (0.03..0.10 of the code range) from the new one, the edit fades out and the pixel is the
picture as it came; the pass counts those pixels, and above `cache_drop_limit` (20 %) the next frame runs the network.
What it writes is the next frame's history, as a run would. A settings change, a reset, a hold that does not follow
the last, or no motion vectors: the network runs. With `model_interval = 1` (the default) nothing of it is made: no
pipeline, no image, no buffer.

- **Byte-identical without it**: «SpatialHub» on Raji's kept frame A, the same file as 0.2.0's and 0.3.0's
  (`c2d723f5…`), before and after this work.
- **Equal to the eye with it** (Raji's title screen, the camera drifting slowly, 3840x2160 captures): two captures
  without the cache differ by 0.43; with it by 0.66; with against without 0.54 and 0.72 (of 255 a channel), where the
  network's edit itself is 1.34 to 1.60 away from no model. Dropped: 1 to 5 % of the picture. NOT LOOKED AT: fast
  motion, a cut, by Rodolfo's eye.
- A first build counted the dropped pixels with atomics on host-visible memory: 3.5 ms a cache pass at 1920x1080 (the
  atomics cross the bus). Counted on the card and copied after the pass: 0.13 ms.

### 16.2 What it costs, in Raji, against Neural Forge

Raji's title screen, before DLSS, input 1920x1080 into 3840x2160, RTX 5080 (the RTX 4090 had Rodolfo's Full 3D
session), headless gamescope, each line the mean of eight readings a second apart; frames a second from a layer below
both (`tests/spy_layer.cpp`). The game with no model: 71.6 to 71.8 frames a second.

| Model resolution | 0.3.0 before this work: network ms / fps | now, every frame | now, `model_interval = 2`: fps (a carried frame's pass) | Neural Forge, its own settings (`model_interval = 2`): network ms / fps |
|---|---|---|---|---|
| 1 (1920x1080) | 6.73 / 47.4 | 6.71 / 47.2 | **56.8** (0.13 ms) | 7.38 / 43.6 |
| 0.667 | 4.19 / 54.4 | 5.43 / 54.2 | **61.0** | 3.80 / 49.4 |
| 0.5 | 3.10 / 58.2 | 3.01 / 58.2 | **63.6** | 2.86 / 52.2 |
| 0.333 | 3.53 / 58.8 | 3.20 / 58.4 | **64.0** | 3.40 / 52.0 |
| 1, `model_interval = 3` | | | **60.4** | |

Reading it: the network itself costs the same in both (the same kernels); ours leaves the game 4 to 6 frames a second
more at every size without the cache, and 12 to 13 more with it. Neural Forge's edit cache before DLSS carried 3 holds
of about 1,500 per size here (`edit_cache: refresh_holds=… cached_holds=3`): on this screen it runs its network on
every frame, so its `model_interval = 2` is not halving its cost before DLSS. Below about 3 ms the network stops
getting cheaper with the size (0.333 is no cheaper than 0.5, for both).

### 16.3 The launches and barriers

The floor at small sizes is the 224 kernel launches and 25 dispatches with a barrier between each: in the hold test
on the RTX 5080, 7.64 ms at 1920x1080, 3.40 ms at 960x540, 2.92 ms at 640x360. Tried: leaving out every barrier
between two launches that name no buffer in common (the launches' parameters give their buffers' addresses). Not one
of the 224 could go: each launch reads what the one before wrote. The network is a chain, so the code was taken out
again. Chaining by device counters gave nothing either (section 13.1). FP8 paths: the network's matrices already run
on FP8 cooperative matrices (`block32_e4m3`); there is no other precision to move to. NOT BUILT: running the viewer's
network on a second queue so that it overlaps the viewer's own work (it is on the viewer's one queue, section 14.1).

### 16.4 The viewer

The module alone (`tests/viewer_test`, a 3840x2160 picture that moves with a flow, RTX 5080, 40 frames): the network at
full size 21.3 ms a frame on average; with `model_interval = 2` 10.4 (a carried frame 0.6 ms); at half size 7.4, and
3.9 with the cache. A page that has no `model_resolution` line now runs at half the picture (7.1 ms there; on the RTX
4090 that drives the Odyssey, 9.2 against 28.8 at full size, section 14.10), and SpatialHub's pages start there too.
Run on change was there already (14.9); the cache is what a video or a game through the viewer saves.

### 16.5 Models

docs/MODELS.md. In the game, measured in Raji with the user's models folder: switching `model` live (the official
extraction, a renamed copy, a synthetic adapter merged onto it) reads the new model in 0.09 s and frees the one no
graph uses; `compare_model` with the line in the middle runs both (13.5 ms at 1920x1080 against 6.7) and each side of
the line is its model's; a name that is not installed leaves the frames untouched and the status file says why.


## 17. Plugin 0.4.0: foveation steered by the head (6 Dec 2026)

Rodolfo: «sí, hazlo, y en usuarios con ultrawide que se use su cámara», «y mides el ahorro, y lo pones como opción»,
«que sea sencilla de entender», «el borde no debe tener un corte tan seco, sería muy notorio».

### 17.1 The warp

After FoveatedDLSS5's foveation (MIT, Copyright (c) 2025 Carlos Lopez Jr.; the algorithm, none of its code;
`third_party/FoveatedDLSS5/NOTICE.md`). Per axis and separable (`src/fovea.h`, `shaders/nr_frame.glsl`):

| Zone | Density of the network's grid | The edit |
|---|---|---|
| Full, half width `a` around the centre | 1 (the pass's own size: `model_resolution` still applies) | whole |
| Fall-off, the next `t = (b - a) / 2` | smoothstep from 1 down to `contour` (0.5) | fading |
| Plateau, out to `b` | `contour` | fading |
| Edge, past `b` | none: no grid there | none: the picture as it came |

The grid is the density's integral over `[c - b, c + b]` (cut at the picture's edges) scaled to 0..1. Picture to grid is
closed form (`nr_post.comp`: the stretch, and the edit enlarged joint-bilaterally as before); grid to picture is closed
form on the full zone and the plateau and four Newton steps on the fall-off (`nr_pre.comp`, `nr_blend.comp`,
`nr_cache.comp`: the squeeze). The motion vectors, Weft's flow and the depth are read through the same warp, so they land
on the grid. The edit's STRENGTH fades by a quintic step (zero slope and curvature at both ends) from the full zone's edge
to `b`: across the whole contour, at least 8 % of the axis (16 % of a 16:9 width at the medium size). There is no line or
step of tone: measured on a still test picture with a strong look, the edit kept per column goes 0, 0.07, 0.23, 0.44,
0.60, 0.69… over 2.5 % steps, and the largest step between neighbouring columns of the mean edit is smaller than the one
the uniform pass has from the picture's own content (5.8 against 7.5 of 255).

The zones are visual angles: cones of half angle 10°, 12.5° and 15° (small, medium, large) for the full zone and 18°, 22.5°
and 28° for the contour, times the user's scale (`foveated_scale`, 0.5..2, 1 the recommended), turned into parts of the
screen by the screen's size (`foveated_panel_cm`, which SpatialHub reads from the EDID; else the head's writer's; else a
guess by the picture's shape: 32" 16:9, 34" 21:9, 49" 32:9) and the distance (the camera's, in steps of 15 % held for two
seconds, else 60 cm). The full zone stays on the screen (its centre is held flush with the edge), is at least a tenth of
it, and the foveation stands down when it would save under 5 % of the pixels. The grid's size is that of the zones
CENTRED, the largest they can need: moving the centre never changes the size, so it never builds a new graph.

### 17.2 What the area follows

When foveation is enabled, `foveated_follow` selects one of four modes.

- `depth` is the viewer default. Nearby surfaces and fresh face boxes get the configured model density. The rest
  of the frame still receives the neural edit. Unusable depth or a mask that exceeds both axis budgets selects
  uniform inference. The in-game layer runs and reports `motion` for this setting. [Depth field and limits](FEATURES.md#depth-selective-sampling-in-the-viewer)
- `motion` is the in-game default. `shaders/fov_saliency.comp` measures the mean motion in 32 × 18 cells using
  16 samples per cell from the game's vectors or the viewer's flow. The host reads it a frame or two later,
  subtracts the cells' median to remove camera motion and follows the weighted centre of what moves independently.
  The target is smoothed over half a second and returns to the middle when nothing moves on its own.
  A moving box pulled the centre to x = 0.66. A whole-picture pan left it in the middle. The Raji measurements
  did not resolve a steering cost (18.5–21.8 ms at medium against 19.5 ms with a fixed centre).
- `middle` keeps the full-detail area centred.
- `head`: SpatialHub's headshare (`/spatialhub-head-UID`). SpatialHub 2.7.9 adds a second part to it, marked by its own
  word: where the head POINTS on the panel and the panel's size. A file of the first part alone (an older SpatialHub) is
  read as one and the head's place stands for where it points. The writer is the 3D session's viewer (the monitor's
  camera) or `spatialhub headstream --share` (any webcam, or the monitor's camera while no viewer has it). The plugin
  reads it without SpatialHub's code, inside Steam's container too, and does not look at the writer's pid (another
  process space there): a pose older than half a second is no pose. Lost for a second, the area follows the motion.

The modules read the effective lines from top to bottom, starting fresh on each configuration reload.
An explicit `foveated_follow` sets the mode. The prototype's `foveated_near = 1` selects depth.
`foveated_near = 0` changes depth to motion and preserves a selected motion, middle or head mode.
Neither key enables foveation. Each viewer page has its own selection.

The host resolves each viewer section before appending more specific settings. An old section containing both
`foveated_near = 1` and `foveated_follow = motion` selects depth in either order. The host sends a matching pair
of lines for that choice (depth with 1, the other modes with 0). A later game-specific selection overrides it.
When using the module interface directly, conflicting lines apply in the order supplied. The interface carries no
section boundaries.

Hysteresis for the centre-based modes (0.4.0 to 0.5.9): still until the target is a third of the full zone away, then a glide (time
constant 0.12 s) until it is a twentieth away. A clear turn of the head moves it; a sway does not. Since 0.5.10 a
critically damped spring follows instead (section 21).

### 17.3 The history through a move

FoveatedDLSS5 resets the history whenever the centre moves. Here a grid pixel goes to the picture by THIS frame's warp,
back along the motion, and onto the PREVIOUS frame's grid by THAT frame's warp (`previousUv`, with `fovPrev*` in the
parameters); a point that was outside the previous grid has no history, as a pixel that came in from off the picture.
Only a new grid size (another size or quality, a new distance step) starts it again.

Measured with `viewer_test --head sweep --shimmer` (a head turning 22 cm left, back, right, back over 160 frames, a still
picture, 1920x1080, RTX 5080): 4 moves; with the history carried 159 frames of 160 kept their history and the frame to
frame change was 0.252 of 255 (0.183 in the middle, worst frame 0.937); resetting on each move as FoveatedDLSS5 does, 57
frames went without history and the change was 0.264 (0.224 in the middle, worst 1.037). The area fixed: 0.154. In Raji,
3,269 holds kept their history and 4 started it (the four size changes of the run).

### 17.4 Measured

SpatialHub's menu offers the three sizes as three STRENGTHS of the saving (Rodolfo: «Ligero», «Moderado», «Intenso»):
Ligero is the large area, Moderado the medium one, Intenso the small one, all with the ring at 0.5 and the size
recommended for the screen as the base (the user's own scale on top). The tables below are per strength.

Summary, 4K, the network at full size in the game and at half size in the viewer (its default):

| Strength | Pixels | Game after DLSS (RTX 4090): network · frames a second | Viewer (RTX 5080): network |
|---|---|---|---|
| Off | 100 % | 30.6 ms · 23.8 | 8.11 ms |
| Ligero (large) | 72 % | 25.0 ms (−18 %) · 27.2 (+14 %) | 6.11 ms (−25 %) |
| Moderado (medium) | 53 % | 19.5 ms (−36 %) · 32.5 (+37 %) | 4.99 ms (−38 %) |
| Intenso (small) | 37 % | 15.5 ms (−49 %) · 36.6 (+54 %) | 4.06 ms (−50 %) |

With or without a camera the cost is the same: what steers the area is read on the host (the headshare), or is the
motion pass of 17.2, whose cost is below what the timestamps tell apart. Face boxes: not built (17.5), so not measured.
Before DLSS: not measured.

**In a game, after DLSS.** Raji (menu, 3840x2160 output, DLSS from 1920x1080), RTX 4090, 6 Dec 2026, model at full size,
area in the middle, a 32" 16:9 screen at 60 cm; 20 s per row after 10 s to settle:

| | Grid | Pixels | Network | Frames a second |
|---|---|---|---|---|
| Whole picture | 3840x2160 | 100 % | 30.6 ms (30.0 again at the end) | 23.8 (23.9) |
| Small | 1753x1754 | 37 % | 15.5 ms (−49 %) | 36.6 (+54 %) |
| Medium | 2227x1959 | 53 % | 19.5 ms (−36 %) | 32.5 (+37 %) |
| Large | 2817x2124 | 72 % | 25.0 ms (−18 %) | 27.2 (+14 %) |

**In the viewer.** `viewer_test` at 3840x2160 with the flow, RTX 5080 (no window; the 4090 had the user's 3D session):

| | `model_resolution` 0.5 (the viewer's default) | 1 |
|---|---|---|
| Whole picture | 1920x1080, 8.11 ms | 3840x2160, 20.77 ms |
| Small | 877x877, 4.06 ms (−50 %) | 1753x1754, 9.91 ms (−52 %) |
| Medium | 1114x980, 4.99 ms (−38 %) | 2227x1959, 12.11 ms (−42 %) |
| Large | 1409x1062, 6.11 ms (−25 %) | 2817x2124, 16.72 ms (−20 %) |

The network's time follows the grid's pixels closely; the warp's own cost (Newton on the fall-off, the fade) is inside
these numbers.

### 17.5 What it does not do yet

- **Faces.** Rodolfo asked for an extra full-detail box on every face. Not built: the plugin cannot run a face detector
  inside a game (no OpenCV in Steam's container, and the network's own skin mask is internal to it), and a separable warp
  has one plateau per axis: a face box needs either a band per axis (crossed bands make a grid of boxes: each 10 % band
  adds about 5 % to the grid per axis at contour 0.5) or a second small pass on a crop with its own history. Both are
  designs, not measured.
- **Before DLSS** the warp works the same on the render-size grid (nothing in it is placement-specific), but it was
  measured only after DLSS; the camera's jitter is still unknown from a layer (section 7).
- A webcam's head direction (the face model on a pinhole camera of the assumed field) was not tried on a real webcam.

## 18. Plugin 0.4.1: faces with detail (6 Dec 2026)

Rodolfo: «Caras con detalle»: whenever a face is seen, a full-detail box on it besides the area (whatever the area
follows), with a soft edge, followed smoothly, faded out when it is gone, at most three, with a camera or without, kept
per game like the other choices. `foveated_faces = 1` (`src/fovea.h`, «faces»).

### 18.1 Who sees the faces

Not the plugin: a game's container has no OpenCV and the network's skin mask is internal to it. SpatialHub's viewer has
the frame already (the small copy its depth and bar detectors read, 518² of the whole frame): it runs YuNet (the head
tracker's model) on it at 480 points wide, brought back to the frame's shape, on the CPU in a thread of its own, at most ten
times a second and only while a page asks for faces. It gives each face a number (the last look's box it overlaps most)
and writes the boxes to `/spatialhub-faces-UID` (SpatialHub's `src/faceshare.h`; 264 bytes, a sequence number around each
write like the headshare's). A file of its own: the headshare's writer is the camera's owner, which may be another process
(`headstream --share`), and two writers cannot share one sequence number. The layer's module takes only a game's boxes
(and only its own game's when both say which); the viewer's module takes what its viewer shows.

MEASURED (Ryzen 9 9950X3D, random content; YuNet's cost does not depend on what it sees): 2.9–3.0 ms a look on the CPU,
worst 5.6–7.2 ms; at ten looks a second about 3 % of one core. On a desktop scene drawn for the purpose (an editor, a video
call and a video player with three drawn faces) it found the three, scores 0.85–0.89. Not tried on real footage: there is
no video with real faces on this machine that is not someone's own.

On the plugin's side (`FaceSteer`): a box 1.3 times the detector's (hair, chin, ears), its centre carried along the face's
own velocity for the detection's age (at most 0.2 s), smoothed (0.08 s for the place, 0.25 s for the size); it fades in over
a quarter of a second, and out over half a second once it has not been seen for 0.35 s. A face inside the area's full zone
already has the detail: its box fades out, and its tile is free for another.

### 18.2 How they get detail: tiles in the same run

The two designs on the table (17.5) and what was measured:

- **(b) a second run on a crop per face.** The network has a floor: `viewer_test` on the RTX 5080, full size, 60 frames,
  median per frame: 128² 2.60 ms, 256² 2.60, 512² 2.76, 768² 2.94; 1114x980 4.44, 1920x1080 6.62. Three faces would add
  7.8 ms, more than the whole uniform pass at the viewer's default (8.1 ms at 4K) and far more than the area saves. Out.
- **(a) more full-density bands per axis.** No floor, but every face moves the whole warp: the area's history is then
  resampled through a moving warp every frame a face moves, and 17.3 measured what that costs (0.252 of 255 frame to frame
  against 0.154 with the warp still). And the grid's size changes with the faces (a new graph and a fresh history each
  time) unless the bands are reserved, which pays for them anyway. Crossed bands also give detail to the boxes where no
  face is, and a face out past the contour stretches the grid out to it.
- **(b') what was built: the crops as tiles beside the warp's grid, in the same run.** The field the network runs on is the
  warp's grid, a mirrored gutter (a twelfth of a tile, at least 8 px), and one column of three tiles, each a crop of the
  picture around a face at the pass's own density. A tile is a fifth of the picture's shorter side wide (at density 1:
  432 px of a 4K picture) and a third of the grid high; a face larger than that gets a larger crop at a lower density.
  Its outer 8 % on each side is context only; the edit fades from the face's box to there by the same quintic step as the
  area's contour, times the face's fade. In `nr_post.comp` a pixel takes the edit of the face whose box weighs most there
  on top of the area's: kept = area + max(0, face − area), each edit by its own weight, so a face in the contour gets its
  detail and nothing changes where the area is whole already. Each tile has its own history, through its crop of this
  frame and the crop of the previous one (`pictureToPreviousField`); a new face in a tile starts with none, and the history
  taps stay inside their own region (`gRegion`). The warp is never touched by the faces. The column is there while the
  option is on, faces or not: one size, one graph.

### 18.3 Measured

Cost, `viewer_test` at 3840x2160 on the RTX 5080 (no window; the 4090 had the user's Full 3D session), Moderado, the
flow moving the picture, 60 frames, median per frame:

| `model_resolution` | The area alone | With «Caras con detalle», two faces | The same, no face in sight |
|---|---|---|---|
| 0.5 (the viewer's default) | 1114x980, 5.22 ms | 1348x980, 5.53 ms (+0.31) | 5.57 ms |
| 1 (as in a game after DLSS) | 2227x1959, 12.63 ms | 2695x1959, 15.08 ms (+2.45, +19 %) | 15.04 ms |

The column costs what its pixels cost (+21 % of the grid's) whether faces are seen or not. Not measured in a game: the
user's Full 3D session was on the 4090 throughout. The same field through SpatialHub's layer (`run_hold_test.sh`, the
network on the 5080 at 1920x1080, half size, the faces from a test faceshare, the settings only in `[4242@TESTKEY]` with
`SPATIALHUB_SCREEN=TESTKEY`): 384 holds held and run, the status saying two faces seen and shown.

History, `viewer_test --shimmer` at 1920x1080, half size, Moderado, a still picture, 160 frames: frame to frame change in
the middle of the picture (of 255) and inside the right face's box:

| | Middle | Right face's box | History kept / fresh |
|---|---|---|---|
| The area alone | 0.155 | 0.007 (not edited: past the contour) | 159 / 1 |
| Faces on, none seen | 0.225 | 0.013 | 159 / 1 |
| Two faces, still | 0.240 | 0.217 | 159 / 1 |
| The left face crossing the picture | 0.216 | 0.205 | 159 / 1 |
| Both faces there 30 frames, gone 30 | 0.251 | 0.226 | 159 / 1 |

Faces coming, moving and going leave the area's history alone (159 of 160 frames kept it in every case) and its change
where it was (0.216–0.251 against 0.225 with the column and no face). The rise from 0.155 comes with the field's size, not
with the faces: the area alone at other ring qualities measured 0.138 (0.85, a 639x525 grid) to 0.229 (0.75, 616x515). A
face's box changes as little as the area's middle (0.205–0.226).

Picture: the zones over a 4K desktop drawn for it (`viewer_test --image … --faces file:…` with the boxes YuNet found on it),
green the area, cyan each face's box, blue where its fade ends.

### 18.4 The zones for SpatialHub's debug view

Rodolfo: «que el debug visor muestre el área de foveat, no se ve». The viewer module's status file says the zones as they
are now: `foveated_full` and `foveated_outer` (centre and half size of the full area and of where the fade ends),
`foveated_point` (where the area is going: what it follows) and `face_box0..2` (each face's box and how much of it shows).
While the foveation runs the module writes the file ten times a second instead of once, so SpatialHub's debug view draws
them as they move. The layer's module writes the same lines.

### 18.5 What it does not do yet

- Faces in a game come from SpatialHub's viewer, so only while a viewer shows that game (a 3D session, Full 3D's viewer
  with the game, the viewer's game pages). A game on a plain desktop gets no boxes and runs as without the option, the
  column included.
- With several passes (0.3.1), the tiles are in the first pass only.
- The detector was not tried on real footage.

## 19. Plugin 0.4.7: several passes with the foveation, and each pass's coverage (6 Dec 2026)

Rodolfo: «que el segundo y tercer pase no corran parciales en monitores no ultrawide … o checa cómo arreglarlos y que sigan en
un área moderada, porque se ve muy clara el área que se aplica cuando se excede 1», «se nota también mucho el movimiento del
modelo en el área, cuando está así», then «que a cada pase se le pueda decir si es completo o por área». His priority: keep
the extra passes on a moderate area if the edge can be made invisible; whole passes only if it cannot.

### 19.1 What was wrong

Every pass ran on the first one's area (17.1) and faded over the same narrow contour. Two or three passes put two or three
edits inside the area and none outside, over the same band: the edge took them all at once, in strength, in tone, and in
how much the picture moves frame to frame. With one pass the area's inside moved 0.41 of 255 a frame and the outside 0;
with three, 0.95 against 0. That is the «movement of the model in the area»: not the area sliding (it was in the middle in
every measurement) but the network's frame-to-frame change, amplified by each pass, stopping at a line.

### 19.2 How it was measured

`viewer_test --shimmer-map` (new): a 4K frame of a real video (waves from above; and a night scene with lights) moving 4 px
a frame with the flow that says so; each frame compared with the one before at the place each pixel came from, so what is
left is what the network invents differently. RTX 5080, Rodolfo's video page (Remix, the re-detailer model, a single-frame
model: no history), `model_resolution` 0.667, «Intenso» at half its size (his settings), the area in the middle; 40 frames.
The edge is read along the rows of the middle third, in bins of 2.5 % of the width, as the largest step between
neighbouring bins, each run against the same picture edited on the whole frame with the same passes so that the content
cancels: `keep` = the foveated run's edit over the uniform run's, `tone` = their mean luminance edit apart (of 255),
`moves` = their frame-to-frame change over each other. Scripts and every run: `/var/tmp/spatialhub-passes-zones/`
(`bench.sh`, `analyze.py`, `edge.py`, `runs/`, `pictures/`).

### 19.3 What was tried

| 3 passes, waves, 4K | edge: keep | tone | moves | moves inside / outside | frame on the card |
|---|---|---|---|---|---|
| 1 pass (for reference) | 0.56 | 1.18 | 0.57 | 0.41 / 0 | 3.5 ms |
| All passes on the first one's area (0.4.5; Rodolfo's «all passes share one area») | 0.53 | 3.16 | 0.56 | 0.95 / 0 | 10.4 ms |
| The same, plus a TAA blend of each later pass's last answer (0.6, clamped to its 3x3 neighbours) | | 3.48 | | 0.77 / 0 | 10.6 ms |
| The same, the later passes without their noise lanes | | 3.25 | | 0.92 / 0 | 10.5 ms |
| **Later passes on the wide area (built)** | **0.18** | **2.08** | **0.13** | 0.75 / 0.18 | 16.9 ms |
| Wide, plus the TAA blend on the later passes | | 1.36 (raw step) | | 0.74, with bands up to 1.3 | 17.5 ms |
| Wide, plus the TAA blend on the first pass too | | 1.39 (raw step) | | 0.55, with bands up to 1.3 | 17.5 ms |
| Later passes on the whole picture | 0.16 | 0.93 | 0.10 | 0.81 / 0.66 | 26.1 ms |
| All three on the whole picture | | | | 0.96 / 0.92 | 33.8 ms |

- The **shared area** is what 0.4.5 did: one rectangle, one falloff, one motion, and the worst edge.
- The **TAA blend** (`passes_steady`, taken out again) barely lowered the change inside, and on the grid's thin part, where a
  grid pixel covers several of the picture's, the clamped history drew bands of change (steps up to 0.70 against 0.11).
  It was also a stage of its own on every frame, which Rodolfo asked not to add. Not kept.
- The **noise lanes** are not where the change comes from: without them, 0.92 against 0.95.
- What makes the change is each later pass answering what the pass before it changed: the change grows with the passes on
  the whole picture too (0.39, 0.92 for one and three). What can be done about it is where it stops: on the wide area it
  fades out over the screen instead of stopping at the area's edge, so the area no longer shows as a box that moves.

### 19.4 What was built

`src/passes.h`, `fovea::wideZone`. Each pass says where it runs while the foveation is on, `passN_coverage = area | whole`
(default `area`; without foveation everything is whole):
- the first pass on `area` is the foveation as before (the one-pass runs measure the same within the noise);
- a later pass on `area` takes the WIDE area: the same centre and full zone as the first (so it follows the same head or
  motion, and its history is carried through moves as 17.3), its density falling over half the rest of each axis to
  `passes_density` (0.4) and its edit fading by the same quintic step to the picture's farther edge. Its grid is the whole
  picture at that density: centred is its largest, so the area's moves never build a new graph;
- `whole`: the pass's own size on the whole picture.
The zones' tint (`foveated_overlay`) is drawn once, by the last pass: drawn by an earlier one it was the next pass's input.
`passes_area = shared` puts the later passes on the first one's area again, to measure.

### 19.5 Measured

Edge (`edge.py`, 3 passes against 1, the same scene; lower is less visible):

| Scene, screen | 1 pass: keep · tone · moves | 3 before | 3 after |
|---|---|---|---|
| Waves, 16:9 4K, «Intenso» ×0.5 | 0.56 · 1.18 · 0.57 | 0.53 · 3.16 · 0.56 | **0.18 · 2.08 · 0.13** |
| Night street, 16:9 4K, «Intenso» ×0.5 | 0.50 · 1.37 · 0.80 | 0.51 · 4.48 · 0.37 | **0.22 · 1.88 · 0.19** |
| Night street, 32:9 5120x1440, «Moderado» ×1.25 | 0.39 · 0.84 · 0.95 | 0.48 · 2.95 · 0.29 | **0.22 · 1.63 · 0.28** |
| Waves, 16:9 4K, «Moderado» ×1, half size | 0.28 · 0.73 · 0.22 | 0.22 · 2.32 · 0.21 | **0.18 · 2.44 · 0.12** |

The tone step left is the first pass's own edge, where the later passes already put about two thirds of their edit: with
the later passes on the whole picture it is 0.93. With «Moderado» the first pass's contour is mostly past the screen's
edges already, so the wide area changes little there but the moves. The rule Rodolfo gave for the other way out («completo
fuera de ultrawide, zonas mucho más grandes en ultrawide») was not needed: the wide area is one rule for every screen, and it
is wide by construction on an ultrawide too.

Cost, the module alone (`viewer_test`, the frame's commands on the card, median of 40):

| RTX 5080, 4K | 1 pass | 2 passes | 3 passes |
|---|---|---|---|
| «Intenso» ×0.5 at 0.667, before | 3.5 ms | 7.1 ms | 10.4 ms |
| the same, after (later passes on the wide area) | 3.5 ms | 10.3 ms | 16.9 ms |
| the same, all on the whole picture | 11.4 ms | | 33.8 ms |
| 3 passes, mixed: area · whole · area / whole · area · area / area · whole · whole | | | 21.5 / 24.8 / 26.1 ms |
| «Moderado» ×1 at 0.5: before / after / whole | 6.3 ms | | 18.2 / 19.1 / 22.6 ms |
| 32:9 5120x1440, «Moderado» ×1.25 at 0.667: before / after / whole | 5.5 ms | | 16.4 / 21.8 / 29.8 ms |

A later pass on the wide area costs about 6.6 ms here against 3.4 on the narrow one and 11.2 on the whole picture. In a
game (`run_hold_test.sh` through SpatialHub's layer, the network on the RTX 5080, three passes before the upscaler, the
second on `area` and on `whole`): held and edited, no failures. Not measured: Raji live (the RTX 4090 had Rodolfo's Full
3D session), and the RTX 4090 figures below are from that busy card.

The RTX 4090 at the same time drove Rodolfo's Full 3D session at about 90 % of its time, so its figures are the session's
as much as ours: three passes before 23.6 and 48.6 ms a frame in two rounds, after 67.8 and 68.9, all whole 153.8 and
181.8 (`runs/G1-*`, `runs/G2-*`). Read them as an order (area < whole), not as costs.


## 20. Plugin 0.5.0: the network on the other card (6 Dec 2026)

Milestone 5 of section 11, built. Rodolfo wants it the way Neural Forge offloads, with its four choices, and tuned for the
PCIe x8 link his second card will have. Everything here was measured on the development machine on 6 Dec 2026: RTX 4090 on
PCIe 4.0 x16 (the game's card, which also ran Rodolfo's Full 3D session on the Odyssey the whole time), RTX 5080 on PCIe 4.0
x4 (its card can do 5.0 x16, its slot gives 4.0 x4), driver 620.85.02. Evidence in `/var/tmp/spatialhub-offload/` there
(`bench-1.txt`, `runs/`, `panel/`). Code: `src/offload.h` (modes, arithmetic, Automatic), `src/remote.{h,cpp}` (the other
card), `shaders/nr_choose.comp`, `nr_fetch.comp`, `nr_send.comp`, `nr_cache.comp` with `SHN_OFFLOAD`, `nr_pre.comp` and
`nr_blend.comp` with `SHN_REMOTE`, `tests/offload_bench.cpp`.

### 20.1 The links, measured (`tests/offload_bench`)

**No way across but the computer's memory.** `nvidia-smi topo -p2p r` and `w`: NS (not supported) both ways. Vulkan: three
device groups of one card each. A dma-buf exported from the RTX 4090's own memory is refused by the RTX 5080 (no memory type
takes it). So, as section 11 had it, a crossing is a write into pages of the computer's memory over one card's link and a
read from them over the other's. Those pages are imported into both devices with `VK_EXT_external_memory_host` (no copy on
the host) and copied with `vkCmdCopyBuffer`, timed by each card's own timestamps:

| Card, link | 4 to 25 MB, device → host | host → device | 33 MB | 66 MB |
|---|---|---|---|---|
| RTX 4090, 4.0 x16 | 26.3 GB/s (83 % of 31.5) | 26.4 to 26.8 | 21.0 / 23.6 | 20.7 / 16.8 |
| RTX 5080, 4.0 x4 | 6.8 GB/s (86 % of 7.9) | 6.4 (81 %) | 6.8 / 6.4 | 6.8 / 6.4 |

Both at once, as the round trip has them (33 MB each): the 4090 writing at 23.3 GB/s while the 5080 reads at 6.4, and the
other way 23.8 and 6.8: the two links do not slow each other. The 4090's larger copies were slower with its Full 3D session
on. `offload.h` takes 84 % down and 81 % up of PCIe's raw rate for a link not yet timed; once a card's copies run, their own
rate replaces it.

**x8, EMULATED (computed from these rates, not measured: no x8 slot here).** At the measured shares: PCIe 4.0 x8 is 13.2 GB/s
down and 12.8 up; 5.0 x8 (the RTX 5080 on a 5.0 board) 26.5 and 25.5. The RTX 4090 is a 4.0 card: on x8 it halves.

### 20.2 What crosses, and the pipeline

The design of section 11 held, with one change: the history moved to the card that shows the frame, so the other card holds
no state at all.

- **Out, 12 bytes a pixel of the network's field** (`nr_send.comp`): the display proxy, three halves, exactly what the
  network's lanes 4 to 6 are made from; and the previous answer carried to this frame (three halves; its red below zero when
  there is none), which is lanes 7 to 9 and the blend's history. Never the picture: the field is the network's own size
  (`model_resolution`, and with foveation the squeezed grid, about a third of the pixels at the medium size).
- **Back, 4 bytes a pixel** (`packEdit`): the answer minus the proxy, -1..1, 11/11/10 bits (steps of 0.001 and 0.002 of the
  code range, a quarter of an 8-bit step and less).
- **The ring** (`remote.h`): four slots of each, in pages both devices import, each slot with a head. The card that shows the
  frame writes a slot's `begin` = the hold's number, its input, then `end`; the other card takes the newest slot whose two
  numbers agree and checks `begin` again after copying it (written over meanwhile: «torn», dropped; none seen). Answers carry
  the hold they answer, written last.
- **On the card that shows the frame, every hold** (all in the game's command buffer, nothing waits): `nr_choose` (one
  invocation decides which answer lands: the newest of an earlier hold of this size, at most `offload_lag` = 2 holds old,
  not landed yet), `nr_fetch` (it lands: its edit on the proxy this card kept from that hold), the carry (`nr_cache` with
  `SHN_OFFLOAD`: from the landed answer, or from the last hold's carried one, along this frame's motion vectors, with the
  edit cache's own test fading what moved), `nr_post` as always, and the send. The send writes into a buffer of the card's
  own and a copy takes it into the ring: written from a shader straight into the computer's memory it crossed at 0.3 GB/s
  (79 ms a hold at 1920x1080), the copy at the link's rate. The send goes after the barrier the upscaler waits on.
- **On the other card** (`remote.cpp`): a device of the module's own, made through NVIDIA's driver directly
  (`vk_icdGetInstanceProcAddr` of the `libGLX_nvidia.so.0` the game's loader already has; the loader is the fallback), so
  no layer of the game's (SpatialHub's, gamescope's, Neural Forge's, an overlay) wraps it; made on a thread of its own the
  first time a mode may want it. A transfer queue copies an input in while the compute queue runs the network on the one
  before (two buffers each, timeline semaphores between the queues); `nr_pre` and `nr_blend` with `SHN_REMOTE` read what
  came instead of the picture, and the edit goes back with the hold's number last. The worker polls the ring's heads every
  0.12 ms when idle. The game's command buffer cannot signal a semaphore of ours (its submits are the game's), so the heads
  are the signal.
- **One device at a time** (`nr_host.h`): the network is on the game's card or on the other, never both. A move retires the
  game's card's network until every hold that used it has run, then starts the other card's (the model reads in 0.08 s
  from its cache; a few frames go untouched); back, the other card's stops idle first.

What the round trip does not carry: a second or third pass, the compare line's second model, faces' tiles (the field is
the first pass's grid). Forced, it says why and stays on the game's card; Automatic never offers it then.

### 20.3 Measured: the hold test (`tests/run_hold_test.sh`, SpatialHub's layer, network mode)

`hold_test` runs at about six frames a second here (it checks every frame), so only the per-hold costs mean something; its
4K round trip landed nothing, because its frames are further apart than the plugin's continuity rule (0.25 s).

| Field 1920x1080 | the network | the game's card's hold |
|---|---|---|
| on the RTX 4090 (Full 3D on it too) | 15.8 ms | 15.8 ms |
| on the RTX 5080 | 7.4 ms | 7.5 ms |
| round trip, game on the 4090 | 7.3 to 8.4 ms on the 5080 | 0.6 landing and carry + 1.6 send; answers in 13.1 to 14.5 ms, 100 % landed one hold late |
| 3840x2160: on the 4090 / on the 5080 / round trip | 38.9 / 25.3 / 24.5 ms | 39.1 / 25.3 / 0.5 + 7.0 ms; answers in 47 ms (in 16.8, out 5.0) |

### 20.4 Measured: Raji (in-game, the hold before and after DLSS)

Raji: An Ancient Epic, `GE-Proton11-12-NeuralForge`, gamescope, DLSS 1920x1080 → 3840x2160, the title screen; the RTX 4090
also driving the Full 3D session. Each line the plugin's own status, a few seconds after the change (`runs/raji-*.txt`).

| | frames a second | network | the 4090's part | answers | landed |
|---|---|---|---|---|---|
| no model | 80.3 | | | | |
| 1920x1080 field (before DLSS), the game's card | 47.8 | 9.2 ms on the 4090 | 9.8 ms | | |
| the same, round trip | **67.6** | 6.7 ms on the 5080 | 0.9 + 1.8 ms | in 4.3, out 1.5; 13.2 ms after the send | 87 %: 13 % one hold late, 73 % two |
| the same, Automatic | **67.4** | | | | kept the round trip: «69.4 frames a second against 47.3» |
| 3840x2160 field (after DLSS), the game's card | 25.1 | 27.7 ms | 28.3 ms | | |
| the same, round trip | 50.8 | 24.0 ms on the 5080 | 0.9 + 6.1 ms | in 16.1, out 5.5; 60 ms | **0 %**: always over two holds late, so nothing was edited |

Automatic's estimate for the 1080p field before it tried (`offload_estimate`): 24.9 MB out, 8.3 back, 1.6 ms on the game's
card, answers in 13.1 ms; measured 13.4. Added latency: the frame is never shown later; the EDIT on it is one or two frames
old (13 to 27 ms at these rates), carried along the motion. At 4K through an x4 link the answers cannot come back in time:
Automatic's rule (answers within two holds, under 70 % of either link) refuses it there. The 4K Automatic run itself could not
be read: with the Full 3D session, Raji and a 4K field the RTX 4090's 24 GB were full and the game slowed to a crawl.

**At x8 (EMULATED from 20.1, `offload::estimate`):** the 1080p field costs the RTX 4090 about 2.9 ms instead of 1.6 (its link
halves) and comes back in about 11 ms instead of 13 (the 5080's doubles); at 60 frames a second it lands one hold late. A 4K
field (99.5 MB out, 33 back): the 4090's part 11.3 ms, answers in about 42 ms with the 5080 at 4.0 x8 and 37 ms at 5.0 x8:
three holds at 60, so 4K stays on the game's card, or goes to «la muestra ella». What fits at x8, both cards on 4.0 x8, with
the network's time on the RTX 5080 (6.7 and 24 ms measured at 1080p and 4K; 11.5 and 19 ms estimated in between), the rule
being answers within two holds and under 70 % of the busier link:

| Field | out + back | 4090's part | answers | 60 fps | 120 fps |
|---|---|---|---|---|---|
| 1920x1080 | 24.9 + 8.3 MB | 2.9 ms | 11 ms | fits (1 hold, 16 % of a link) | fits (2 holds, 31 %) |
| 2560x1440 | 44.2 + 14.7 MB | 5.1 ms | 20 ms | fits (2 holds, 28 %) | no (3 holds) |
| 5120x1440 (the Odyssey's ultrawide, native) | 88.5 + 29.5 MB | 10.1 ms | 35 ms | no (3 holds) | no |
| 3840x2160 | 99.5 + 33.2 MB | 11.3 ms | 42 ms (37 at 5.0 x8) | no (3 holds) | no |

So at x8 the round trip is for network fields up to about 1440p at 60 and 1080p at 120 (DLSS inputs, or a smaller
`model_resolution`), and for larger ones with foveation (about a third of the pixels).

### 20.5 Automatic, and when it picks what

- **The game drawn on one card and shown by the other** («Tarjeta de render»; SpatialHub's launcher names the monitor's card
  in `SPATIALHUB_DISPLAY_PCI`, only where its viewer has this plugin's module): «la muestra ella» at once. The game's hold
  stands aside (`offload_now = second`) and SpatialHub's viewer on that card runs the network on the finished frame with the
  game's own look (its `neural_stage.cpp`): the frame crosses to that card anyway, and nothing comes back.
- **Otherwise:** the game's card first, for three seconds and 30 timed holds; then `offload::decide`: another card that can
  (an RTX 40 or newer), motion vectors, one pass, no compare line, answers within `offload_lag` holds at the game's frame
  rate, under 70 % of either link, and the game's card saving at least 1 ms and a quarter of the network's time. Then a trial
  of the round trip: kept unless the frames a second fall more than 3 % below the game's card's or under half the holds get
  an answer. Decided again when the render size or the settings change. In Raji: 1080p field, the round trip; 4K field
  through x4, the game's card.

### 20.6 The viewer's module

In the viewer the question is which card runs the network when the viewer runs on one card and the capture comes from the
other. The capture crosses to the viewer's card in any case (two NVIDIA cards share no image: through the computer's memory,
33 MB at 4K: 6.4 ms with the 5080 on x4, about 5.1 ms with both on 4.0 x8 and 3.8 with the 5080 on 5.0 x8; 14.7 MB at 1440p:
2.9, 2.3 ms), so the network runs where the viewer is: «la muestra ella» is the viewer on the second card (the monitor hangs
from it, or ShaderBeam's offload opens the viewer there). Measured with `viewer_test`, 40 frames, the network at the full
picture: 1920x1080 8.5 ms on the RTX 4090 (Full 3D on it) and 6.6 on the RTX 5080; 3840x2160 28.8 and 20.7 ms. NOT BUILT: a
round trip from the viewer to the other card (the viewer's device sending to a remote one); `remote.cpp` is compiled into
`viewer.so` for it, unused.

### 20.7 Settings and status

`offload = auto | game | roundtrip | second` (Automatic when absent), `offload_card = <PCI address>` (the first other NVIDIA
card when absent), `offload_lag = 1..3` (2). SpatialHub writes `offload` per monitor in `[default@KEY]` (Ajustes › Offload)
and per game in `[<appid>@KEY]` (the game's page). The status file adds `offload`, `offload_now` (game, roundtrip, second,
opening, moving), `offload_reason`, `offload_auto` (measuring, trying, kept-game, kept-other), the cards and their PCI
addresses, `offload_links` (each card's generation, lanes, bytes a second down and up, measured or not), `offload_estimate`,
`offload_measured` (the landing and carry, the send, the other card's in, network and out, the answers' time),
`offload_answers` and `offload_landed` (the share that landed, and per mille by age).

### 20.8 Not done

- A live test of «la muestra ella» with a game drawn on one card and shown by the other: the installed SpatialHub (2.7.19)
  has no viewer hand-over, and moving Raji to the other card needs its Steam line rewritten with Steam closed. The hand-over
  is built in SpatialHub's branch `claude/neural-offload` and not run against a game.
- The round trip from the viewer's module; several passes and the compare line on the other card; the faces' tiles.
- Pipelining deeper than one input copied while one runs: at 1080p the other card's in + network + out is 12.5 ms, so it
  keeps up to about 80 frames a second; beyond, it answers every other hold.
- Measured at x8: no x8 slot here. The figures above are computed from the measured rates.

## 21. Plugin 0.5.10: the area follows the head smoothly (7 Dec 2026)

Rodolfo: «se debe arreglar lo arreglable, especialmente seguir la cabeza», «y la webcam». The head path was tried on a
real webcam for the first time (an HP 320 FHD, 1280x720 MJPG at 30 frames a second, some 14 poses a second; the
Odyssey's own camera was out of service). What was wrong, and where it was fixed:

| Problem | Where | Fix |
|---|---|---|
| A webcam measured the head's side and its yaw mirrored: the head moving right was read moving left, so the area went the other way | SpatialHub `track.cpp` (3.0.22) | x and yaw turned over in the single-view path, as the stereo path's transform does. Checked on the webcam's own picture: printed text reads the right way round, the face at the picture's left is at the viewer's right |
| Leaning sideways while looking at the same place swung the point the other way (16 cm for a 15 cm lean) | SpatialHub `headlook.h` (3.0.22) | The face model's angles are the head's own direction, less a bias, not a turn from "the middle as seen from where the head is now" |
| The point jittered 1.5 cm at rest; its neutral was fixed in the first second | SpatialHub `headlook.h` (3.0.22) | A One Euro filter once per pose (0.5 Hz at rest, 0.05 speed term); the bias follows the head over 30 s while the point is on the panel; the point is held within the panel and a tenth |
| The area moved a step at a time and stopped short of the head | this plugin's `fovea.h` (0.5.10) | A critically damped spring, time constant 0.06 s, no dead zone |

**The spring.** Each axis of the centre follows `x'' = -w²(x - goal) - 2w x'` with `w = 1/0.06 s`, stepped exactly over the
frame's time: no overshoot, no kink at the start or the end. `tests/steer_test.cpp` (CPU, a headshare of its own, 60
reads a second):

| | 0.5.9 (hysteresis) | 0.5.10 (spring) |
|---|---|---|
| 80 % of a quarter-width turn | 0.200 s | 0.183 s |
| Largest move in one frame | 3.3 % of the width | 2.6 % |
| Where it rests (goal 0.751) | 0.742 (stops a twentieth of the zone short) | 0.751 |
| A 2 cm sway at 0.5 Hz, followed | 0 cm of 4 | 3.5 cm of 4 |
| Overshoot | none | none |

The history is carried through every move (17.3), so following all the time costs nothing more. `foveated_moves` still
counts each clear turn: the target a third of the full zone from where the last one ended.


## 22. Plugin 0.5.10: foveation changed live in a game, and what it saves before DLSS (7 Dec 2026)

Rodolfo, in Raji: turning foveation on, or changing its size, left the status at `foveated = waiting` for the whole
30 s of each size, and «ya no se carga nada».

**The cause was not in the plugin.** The layer's log of that run (`capa-1276581.log`) has, before the first foveation
change, SpatialHub's Smoke guard (3.0.24, `capa/feature_guard.h` there):

    [smoke] neural-hook slows the game (19.3 ms per frame with it, 6.6 ms without it): measured once more before acting
    [smoke] neural-hook SWITCHED OFF in this game: it slowed or broke it (18.1 ms per frame with it, 3.9 ms without it)

From then on the layer handed the plugin no frame (`evaluates` stopped at 884), and wrote `730390 neural-hook = off` in
`~/.config/spatialhub/smoke`, so Raji started without the plugin's edit from then on. The status file kept being
written: `foveated` came from the settings (on) and `fovActive` from the last hold (none), which read «waiting», and
`network_ms` stayed at the last hold's 6.17 ms. The frame rate rose from 49 to 70 because the network no longer ran.
The bench's own columns were also misread: its `placement_now` column was «before» all along, and «waiting» was
`foveated`. Smoke's effect rule (2.5 times and 8 ms more) judged the network's own price, 14 ms at 1080p on an RTX 4090
in a game that runs at 256 FPS by itself. SpatialHub 3.0.54 judges a chosen effect only by sinking the game (under 30
FPS from over 45) or a lost device, and no longer holds it off to measure it unless frames are slow.

**What the plugin does on a change, measured offline** (`tests/hold_test`, 1920x1080 before the upscaler, the network
on, the settings rewritten live: off, Light, Moderate, Intense, off; RTX 5080, about 5 holds a second):

| | 0.5.9 | 0.5.10 |
|---|---|---|
| Holds left untouched by the four changes | 3 (one per new size) | 0 |
| Holds that ran the uniform graph while a new size was built | — | 3 (`foveated_bridged`) |
| Build of each foveated size (weights already on the card) | 0.01–0.09 s | 0.01–0.09 s |
| Status with the hook switched off by the layer | `waiting`, `network_ms` frozen | `no-holds`, `last_hold_s` growing |

In the game (Raji, RTX 4090) each new size was built in 0.01 s (`the network is ready for 1602x1080 … built in
0.01 s`); the first 1920x1080 graph in 0.39 s.

**Changes in 0.5.10:**

- While a foveated graph is wanted and not ready (being built, or its build failed), the hold looks up the uniform
  graph it ran before (`Network::ready`, which never starts a build) and runs it without foveation. The edit stays on
  screen; nothing waits. `foveated = building` meanwhile.
- `last_hold_s` and `foveated = no-holds` when no hold for 1.5 s.
- With `foveated_follow = head` and no head (headshare not written, as in a gamescope session with no tracker, or the
  face lost), the viewing distance keeps its last step instead of returning to 60 cm. Before, each loss longer than two
  seconds built a graph for 60 cm and another when the head came back (`tests/steer_test.cpp`: 0.5.9 one extra step
  per loss, 0.5.10 none).
- The head is only ever read from SpatialHub's headshare (`/spatialhub-head-UID`, read only, no lock): the plugin opens
  no camera and starts no tracker, so the viewer's tracker serves the parallax and the foveation alike. Checked live:
  the game session's viewer tracked with the webcam (`/dev/video0`, 14.9 poses a second) and the plugin's status read
  `foveated_head = direction`, `foveated_moves = 15`.
- The zones overlay (`foveated_overlay`, with or without `debug = tint`), turned on live in Raji with the area
  following the head: the game ran on through 30 s of each, holds every second (`raji_overlay_check.sh`). The
  game that closed right after «Mostrar zonas» was turned on earlier was closed by the bench itself, by its PID, at the
  end of its run (12:43:55.4; the layer's last line, the settings with «zones shown», 12:43:55.2).

**Before DLSS, per size** (Raji, the network on the 1920x1080 picture DLSS reads, then 3840x2160 out; RTX 4090 at 99 %;
plugin 0.5.9 in the game with Smoke told to keep the hook; the area in the middle; the mean of 20 one-second samples
after 10 s; `/var/tmp/spatialhub-fovea-leftovers/raji/samples.txt`):

| Size | Grid | Network's pixels | Network per frame | Hold per frame | Game |
|---|---|---|---|---|---|
| Off | 1920x1080 | 100 % | 10.16 ms | 10.65 ms | 37.5 fps |
| Light | 1602x1080 | 83 % | 9.47 ms (−7 %) | 9.74 ms | 38.2 fps |
| Moderate | 1314x1050 | 67 % | 8.27 ms (−19 %) | 8.43 ms | 39.4 fps |
| Intense | 1034x950 | 47 % | 7.64 ms (−25 %) | 7.70 ms | 39.6 fps (first 9 samples; the scene changed after) |

The game is limited by the card, so most of what the network saves goes to the game's own work and shows little in the
frame rate. The grids' shares here are larger than after DLSS at 4K (72, 53 and 37 %; not looked into yet). The single-sample network time
varies 4–15 ms with the game's load on the same card. The last part of the run («off again») is left out: the
foveation was turned on again from the panel during it.
