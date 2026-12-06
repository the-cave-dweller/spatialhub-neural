# SpatialHub Neural

An optional plugin for [SpatialHub](https://github.com/the-cave-dweller/SpatialHub) that runs a neural rendering
network inside the game, at DLSS's input ("before DLSS") or output ("after DLSS"), through SpatialHub's Vulkan layer.

Status: early development, private.

- The network code is based on OpenDLSS-NR (MIT), kept under `third_party/` with its own licence.
- The model weights are not part of this project. The user extracts them from their own NVIDIA files; nothing is
  shipped or downloaded. Running NVIDIA's weights outside NVIDIA's own runtime is not covered by NVIDIA's licence and
  is at the user's own risk.
