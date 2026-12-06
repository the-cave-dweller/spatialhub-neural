#!/bin/sh
# build-kernels.sh OUT — the network's kernels, as third_party/OpenDLSS-NR's own build makes them (its
# scripts/build_shaders.ps1, which is written for Windows; this is the same list, for a POSIX shell):
#   OUT/shaders/*.spv   the GLSL kernels, compiled with glslang
#   OUT/ptx/*.ptx       the PTX kernels (VK_NV_cuda_kernel_launch), written by the Python generators
# One difference from upstream, and it is in how the GLSL is compiled, not in its text: `push_constant` is defined as
# `set=1,binding=0`, so each kernel's parameter block is a uniform block instead of push constants. A plugin may not push
# constants into a game's command buffer (include/spatialhub/neural_plugin.h); src/nr_host.cpp hands the parameters over
# in a uniform buffer. Every such block is scalars only, so its layout is the same either way.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
nr="$here/third_party/OpenDLSS-NR"
out=${1:?usage: build-kernels.sh OUT}
glslang=${GLSLANG:-glslangValidator}
python=${PYTHON:-python3}
mkdir -p "$out/shaders" "$out/ptx"

for f in "$nr"/shaders/*.comp; do
  name=$(basename "$f" .comp)
  "$glslang" -V --quiet --target-env vulkan1.3 "-Dpush_constant=set=1,binding=0" -I"$nr/shaders" "$f" -o "$out/shaders/$name.spv"
done

p="$nr/scripts/ptx"
gen() { "$python" "$@" >/dev/null; }
for k in 64 128 256; do gen "$p/mlp_e4m3.py" $k "$out/ptx/mlp_e4m3_K$k.ptx" 3 1 1; done
for c in 64 128 256 512; do gen "$p/qkv_e4m3.py" $c "$out/ptx/qkv_e4m3_K$c.ptx" 80; done
# GEMM + epilogue variants: residual-seeded E4 (5), residual dual (13), plain E4 (4), plain f16 (8), SiLU E4 (6)
for k in 32 64 128 256 512 1024; do
  for f in 5 13 4 8 6; do gen "$p/gemm2_e4m3.py" $k $f "$out/ptx/gemm2_e4m3_K${k}_f$f.ptx"; done
done
while read -r c r regs; do
  gen "$p/ffn_e4m3.py" $c $r "$out/ptx/ffn_e4m3_C${c}_R$r.ptx" $regs
  gen "$p/ffn_e4m3.py" $c $r "$out/ptx/ffn_e4m3_C${c}_R${r}_proj.ptx" $regs 1
done <<LIST
64 4 0
128 4 0
256 3 80
256 4 64
LIST
while read -r k f ps s; do gen "$p/gemmt_e4m3.py" $k $f $ps $s "$out/ptx/gemmt_e4m3_K${k}_f${f}_p${ps}_s$s.ptx"; done <<LIST
4096 1 32 4
1024 0 16 2
1024 1 8 4
1024 0 8 4
LIST
while read -r s f; do gen "$p/reduce_e4m3.py" $s $f "$out/ptx/reduce_e4m3_s${s}_f$f.ptx"; done <<LIST
4 4
2 8
4 8
LIST
while read -r k f s; do
  gen "$p/gemmv_e4m3.py" $k $f $s "$out/ptx/gemmv_e4m3_K${k}_f${f}_s$s.ptx"
  # 96-row tiles (two workgroups per SM)
  gen "$p/gemmv_e4m3.py" $k $f $s "$out/ptx/gemmv_e4m3_K${k}_f${f}_s${s}_m96.ptx" 4 6 0 0 0 96
done <<LIST
1024 6 1
4096 5 4
1024 8 2
1024 5 4
LIST
for padded in 64 128 192 256; do gen "$p/global_attention_e4m3.py" $padded "$out/ptx/global_attention_e4m3_p$padded.ptx"; done
# any token count (high resolutions): a normalize pass and streamed attention
gen "$p/global_attention_stream_e4m3.py" normalize "$out/ptx/global_normalize_e4m3.ptx"
gen "$p/global_attention_stream_e4m3.py" attention "$out/ptx/global_attention_stream_e4m3.ptx" 4
# split-512 GEMMs through gemmv, and the unsplit ViT shapes of high resolutions
while read -r k f; do gen "$p/gemmv_e4m3.py" $k $f 1 "$out/ptx/gemmv_e4m3_K${k}_f${f}_s1_m96.ptx" 4 6 0 0 0 96; done <<LIST
512 4
512 5
512 13
256 5
4096 5
1024 8
1024 5
LIST
# fused 32-channel block variants: E4 out; E4 + pool; pre + E4 + pool; upres + E4; post + head
for f in 2 66 74 130 48; do gen "$p/block32_e4m3.py" $f "$out/ptx/block32_e4m3_f$f.ptx"; done
echo "kernels: $(ls "$out/shaders" | wc -l) GLSL, $(ls "$out/ptx" | wc -l) PTX in $out"
