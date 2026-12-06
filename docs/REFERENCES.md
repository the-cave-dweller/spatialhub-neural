# External references (from Rodolfo, 2026-12-06)

## GITC Uplift — https://github.com/ghostinthecamera/GITC-Uplift (MIT, with THIRD_PARTY_NOTICES)
ReShade add-on (Windows) that runs NVIDIA's DLSS NR (user-supplied nvngx_dlssnr.dll) for virtual photography. D3D9–12,
Vulkan, OpenGL; NGX hooks (src/ngx_hooks/), a private D3D12 bridge device and a helper process; stages Pre-DLSS, After
DLSS, Before Framegen (Streamline present) and On Present (ReShade's present). Motion vectors from DLSS or ReShade
effects, exposure from DLSS with a meter fallback; NR mask texture (red channel), face mask; safety latches after
device removal, VRAM budget checks, game state restoration.
Useful for us:
- The "On Present" stage = our viewer-side pass for the desktop and videos (DESIGN.md §14): NR applied to the finished
  frame like a shader. Rodolfo: «ayudará a inyectarlo en el escritorio y vídeos como un shader».
- NGX input capture, motion-vector sign/scale handling, exposure fallback, state restoration, auto-disable after a crash.
- Windows port of SpatialHub (ReShade integration, Present-stage post-processing).
MIT: code may be reused with attribution (keep its notice in third_party/). It does not cover depth or jitter as NR inputs.

## musubi-tuner-scripts — https://github.com/sdbds/musubi-tuner-scripts (AGPL-3.0; upstream kohya-ss/musubi-tuner Apache-2.0)
PyTorch training/inference scripts for video/image diffusion models, plus a DLSS-NR workflow: unpack/pack of
nvngx_dlssnr.dll (HT/CC canonical weights, native FP8/FP16/FP32 layout), LoRA/full training with native-weight QAT,
runtime gate `dlssnr_runtime_v3`.
For runtime speed: essentially nothing (offline PyTorch training; block swap/offload/torch.compile/SageAttention do not
apply to per-frame CUDA kernels from Vulkan; ConvRot int8 targets GPUs without FP8).
Possibly useful: the DLL weight-layout parsing as a reference for our own extractor (read only — AGPL, do not copy), and
fine-tuning our own weights later (quality, not speed).
