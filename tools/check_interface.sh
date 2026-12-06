#!/bin/sh
# check_interface.sh — this repository's copy of the interface against SpatialHub's: they must be the same file.
#   tools/check_interface.sh SPATIALHUB_TREE        (prints «same» or the difference, and fails on one)
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
theirs=${1:?usage: check_interface.sh SPATIALHUB_TREE}/capa/neural_plugin.h
if cmp -s "$here/include/spatialhub/neural_plugin.h" "$theirs"; then
  echo "same"
else
  diff -u "$theirs" "$here/include/spatialhub/neural_plugin.h" || true
  echo "check_interface: include/spatialhub/neural_plugin.h differs from $theirs" >&2
  exit 1
fi
