# SpatialHub Neural: design

Rodolfo: «No veo por qué no podrías tener un modo before DLSS … si obtienes la profundidad DLSS directamente del juego.»

SpatialHub's Vulkan layer already sits inside the game and already records a copy of the game's depth into the game's
own command buffer right before DLSS's kernels. This project puts a neural rendering pass at that same point: on the
colour DLSS is about to read ("before DLSS"), and on what it has just written ("after DLSS"). It is an optional plugin;
SpatialHub runs the same without it.

Status: milestone 1. The interface, the hook in the layer and the hold are built and tested; the pass itself is a test
pass that marks the picture. The network is milestone 2. What is measured and what is not is in section 10.

## 1. The two halves

| | Where | What it holds |
|---|---|---|
| SpatialHub | `capa/neural_plugin.h` | The interface: a C ABI, version 1. |
| | `capa/neural_hook.h` (inside `capa/spatialhub_layer.cpp`) | Finds DLSS's evaluate, calls the plugin, puts the game's compute state back. |
| | `src/neural_plugin_ctl.h`, `src/launch_decision.h` (`ownNeural`) | Is the plugin installed, each game's settings file, and the launch rule. |
| | `src/preferencias.cpp` (Efectos › Renderizado neuronal) | «Dónde corre» → «En el juego · SpatialHub», with its rows. |
| This repository | `include/spatialhub/neural_plugin.h` | The same interface file, copied (`tools/check_interface.sh` compares them). |
| | `src/plugin.cpp`, `shaders/test_pass.comp` | The plugin: the hold's commands and the pass. |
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
| `debug` | `tint`, `insets`, `identity` | plugin (the test pass) |
| `model_resolution`, `network` | reserved for milestone 2 | plugin |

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

### Asked for, not built: switching between Neural Forge and this plugin while the game runs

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
2. **The network before DLSS, no history:** device extensions through `query_device`, model loading from the user's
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
| **«La muestra ella»** | the second card shows the frame and runs the model; nothing returns to the game's card and the model never moves back | the finished frame, once | the monitor has to hang from the second card and KWin composite there. In SpatialHub that is the Offload section's «Tarjeta de render» case: the game draws on one card and the viewer, on the display card, already receives its frames. So this mode is the model **in the viewer**, the grey «En el visor» of «Dónde corre», on the finished frame, with the layer's depth and HUD mask (which already reach the viewer) and the viewer's own flow for motion |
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

- **Our code** (this repository outside `third_party/`, and SpatialHub's side): CC BY-NC-SA 4.0, the same as
  SpatialHub (`LICENSE`). No reason was found for the plugin to differ: it is loaded only by SpatialHub's layer,
  through an interface file both carry.
- **OpenDLSS-NR**: MIT, under `third_party/OpenDLSS-NR` with its `LICENSE` and `NOTICE` unchanged and
  `UPSTREAM.md` naming the commit and what was left out. MIT code may be kept inside a CC BY-NC-SA project; its
  notice stays with it.
- **Neural Forge**: AGPL-3.0-or-later. Read for understanding only. No code, shader, table or file format of it is
  here. Its AGPL layer could not be combined with CC BY-NC-SA code in one library, which is one reason this is a
  separate implementation and not a fork.
- **NVIDIA's weights** are not part of this project. Nothing ships, downloads or extracts them; the user points the
  plugin at a model directory made from their own files. NVIDIA's licences (RTX SDKs License §1(c), §4; NGX EULA
  §1.2(ii)) grant no right to run those weights outside NVIDIA's own runtime: doing so is the user's decision and at
  the user's own risk, and the menu says so. This is not legal advice.
- "DLSS" is NVIDIA's trademark, used to say what the hold sits next to.
