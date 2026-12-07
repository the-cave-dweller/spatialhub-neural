#!/bin/sh
# make-release.sh [OUT] — the release package: dist/spatialhub-neural-<version>-x86_64.tar.zst and its .sha256.
# Inside, one folder: plugin/ (plugin.conf, layer.so, viewer.so, neural-models, extract.so, nr/ — the network's kernels, made from
# OpenDLSS-NR's MIT sources —, profiles/ and models/index.conf),
# install.sh, tools/find-model.sh, README.md and the licences. Nothing of NVIDIA's goes in: no DLL, no weights, no model;
# the build stops if anything like that is in the folder.
# The CI builds in two places (.github/workflows/release.yml): the kernels where glslang is new enough, the module where
# glibc is as old as SpatialHub's oldest distribution. SHN_NR_DIR names kernels made already (tools/build-kernels.sh OUT)
# and then only the module is built; SHN_VULKAN_INCLUDE names newer Vulkan headers than the system's.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$here/dist}
build=$here/build-release
cmake -S "$here" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHN_BUILD_TESTS=OFF \
      ${SHN_VULKAN_INCLUDE:+-DVulkan_INCLUDE_DIR="$SHN_VULKAN_INCLUDE"} >/dev/null
if [ -n "${SHN_NR_DIR:-}" ]; then
  ninja -C "$build" spatialhub_neural spatialhub_neural_viewer neural_models spatialhub_neural_extract spatialhub_neural_profiles spatialhub_neural_model_index >/dev/null
  rm -rf "$build/plugin/nr" && cp -r "$SHN_NR_DIR" "$build/plugin/nr"
else
  ninja -C "$build" >/dev/null
fi
version=$(sed -n 's/^version = //p' "$build/plugin/plugin.conf")
name=spatialhub-neural-$version
stage=$(mktemp -d "${TMPDIR:-/tmp}/shn-release.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
d=$stage/$name
mkdir -p "$d/tools" "$d/licenses/OpenDLSS-NR" "$d/licenses/FoveatedDLSS5"
cp -r "$build/plugin" "$d/plugin"
rm -f "$d/plugin/nr/kernels.stamp" "$d/plugin/profiles/profiles.stamp"
cp "$here/install.sh" "$d/"
cp "$here/tools/find-model.sh" "$d/tools/"
cp "$here/README.md" "$here/LICENSE" "$d/"
mkdir -p "$d/LICENSES" && cp "$here/LICENSES/README" "$d/LICENSES/"
cp "$here/third_party/OpenDLSS-NR/LICENSE" "$here/third_party/OpenDLSS-NR/NOTICE" "$d/licenses/OpenDLSS-NR/"
cp "$here/third_party/FoveatedDLSS5/NOTICE.md" "$d/licenses/FoveatedDLSS5/"   # (0.4.0) the foveation's algorithm
chmod 755 "$d/install.sh" "$d/tools/find-model.sh"
# never NVIDIA's files: only the kinds of file the build makes
bad=$(find "$d" -type f ! \( -name '*.spv' -o -name '*.ptx' -o -name layer.so -o -name viewer.so -o -name neural-models -o -name extract.so -o -name '*.conf' -o -name '*.sh' -o -name '*.md' -o -name LICENSE -o -name README -o -name NOTICE \))
[ -z "$bad" ] || { echo "make-release: unexpected files: $bad" >&2; exit 1; }
mkdir -p "$out"
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@${SOURCE_DATE_EPOCH:-$(git -C "$here" log -1 --format=%ct)}" \
    -C "$stage" -cf - "$name" | zstd -q -19 -f -o "$out/$name-x86_64.tar.zst"
(cd "$out" && sha256sum "$name-x86_64.tar.zst" > "$name-x86_64.tar.zst.sha256")
echo "$out/$name-x86_64.tar.zst"
cat "$out/$name-x86_64.tar.zst.sha256"
