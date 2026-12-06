#!/bin/sh
# check_interface.sh — this repository's copies of the two interfaces against SpatialHub's: they must be the same files.
#   tools/check_interface.sh SPATIALHUB_TREE        (prints «same» or the difference, and fails on one)
# The layer's is capa/neural_plugin.h there; the viewer's, src/neural_viewer.h.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
tree=${1:?usage: check_interface.sh SPATIALHUB_TREE}
status=0
for pair in "neural_plugin.h:capa/neural_plugin.h" "neural_viewer.h:src/neural_viewer.h"; do
  ours=$here/include/spatialhub/${pair%%:*}
  theirs=$tree/${pair#*:}
  if cmp -s "$ours" "$theirs"; then
    echo "same: ${pair%%:*}"
  else
    diff -u "$theirs" "$ours" || true
    echo "check_interface: include/spatialhub/${pair%%:*} differs from $theirs" >&2
    status=1
  fi
done
exit $status
