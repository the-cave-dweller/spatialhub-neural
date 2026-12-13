#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
build=${1:-$root/build}
cmake --build "$build" --target viewer_profile_test layer_profile_test
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
for module in viewer layer; do
  env HOME="$tmp" XDG_DATA_HOME="$tmp/data" SPATIALHUB_NEURAL_MODEL= SPATIALHUB_NEURAL_KERNELS= \
    "$build/${module}_profile_test" "$tmp" "$root"/profiles/*.conf
done
