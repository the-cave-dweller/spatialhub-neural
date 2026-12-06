# OpenDLSS-NR, as kept here

- Upstream: https://github.com/maanHimself/OpenDLSS-NR
- Commit: `9d08f41` («chore: fix network description»), taken on 2026-12-06.
- Licence: MIT (`LICENSE`, `NOTICE`, both unchanged). Copyright (c) 2026 maan.

What was taken: `src/` (the host: Vulkan context, model loading, kernel wrappers, the network graph, the CPU reference,
the `dlss5vk` tool), `shaders/` (the GLSL kernels), `scripts/ptx/` (the Python generators of the PTX kernels),
`scripts/build.ps1` and `scripts/build_shaders.ps1` (for the build's steps, which are written for Windows), `docs/*.md`
and the README.

Also taken, from `demo/`: `nr_pass.cpp`, `nr_pass.h` and `shaders/` (the network inside a frame: the proxy, the
reprojected history, the temporal blend, the style operator and the intensity), which is what the plugin's own pass
will be modelled on.

What was left out: the rest of `demo/` (the Filament demo and its patch), `ports/browser-webgpu/` (the WebGPU port),
`docs/images/` and the scene scripts. Nothing of them is needed to run the network in a game.

Nothing here has been changed yet. Changes made for SpatialHub Neural will be listed in this file, with the reason.
No weights are here or anywhere in this repository: the network runs on a model directory the user extracts from
their own files (see the README's «Model directory»).
