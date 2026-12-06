#!/bin/sh
# run_viewer_test.sh — tests/viewer_test through its cases: the viewer's module (build/plugin/viewer.so) on a device made the
# way SpatialHub's viewer makes its own, with no window. About half a minute on the card named; the status files go to a
# temporary folder. The network runs on the user's own model, found where the plugin finds it (SPATIALHUB_NEURAL_MODEL, or
# the user's folders); nothing is downloaded.
#
#   tests/run_viewer_test.sh [GPU] [BUILD]     GPU: an index or a part of the card's name (the first NVIDIA card by default)
#
# VIEWER_TEST_REFUSAL=<index or name of a card that cannot> also checks the refusal there (an AMD or Intel card, an RTX 30).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
gpu=${1:-}
build=${2:-$here/build}
test=$build/viewer_test
module=$build/plugin/viewer.so
[ -x "$test" ] && [ -f "$module" ] || { echo "run_viewer_test: build the plugin first ($module is not there)" >&2; exit 2; }
tmp=$(mktemp -d "${TMPDIR:-/tmp}/shn-viewer-test.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
failed=0
run() {   # NAME then viewer_test's options
  name=$1
  shift
  if [ -n "$gpu" ]; then set -- --gpu "$gpu" "$@"; fi
  if out=$("$test" "$module" --state "$tmp" --quiet "$@" 2>&1); then
    echo "ok      $name: $(printf '%s\n' "$out" | grep -E 'frames edited \(|nothing was recorded' | sed 's/^viewer_test: //' | cut -c1-200)"
  else
    echo "FAILED  $name"
    printf '%s\n' "$out" | tail -6
    failed=1
  fi
}
run "an SDR capture, the compare line in the middle" --size 1280x720 --frames 8
run "half the picture for the network, no line, as a video" --size 1280x720 --frames 6 --content video --set "model_resolution = 0.5" --split -1
run "a picture that moves, with the flow that says so" --size 1280x720 --frames 8 --flow shift --split -1
run "the edit cache: the network on one frame of two, its edit carried along the flow" --size 1280x720 --frames 10 --flow shift --split -1 --set "model_interval = 2"
run "no flow: the history in place" --size 1280x720 --frames 6 --flow none --set "history = still"
run "no flow and no history" --size 1280x720 --frames 6 --flow none --set "history = 0" --content game
run "an HDR capture, through the game's proxy" --size 1280x720 --frames 6 --hdr
run "standing aside for a renderer in the game" --size 640x360 --frames 3 --aside "SpatialHub's renderer acts inside game 4242" --expect nothing
run "switched off" --size 640x360 --frames 3 --set "enabled = 0" --expect nothing
run "a model that is not installed" --size 640x360 --frames 3 --set "model = not-there" --expect nothing
grep -q "the model «not-there» is not installed" "$tmp"/neural-viewer-status-* || { echo "FAILED  the status file does not say why the model is missing"; failed=1; }
if [ -n "${VIEWER_TEST_REFUSAL:-}" ]; then
  gpu=$VIEWER_TEST_REFUSAL
  run "a card that cannot" --size 640x360 --frames 3 --expect refusal
  grep -l "capable = 0" "$tmp"/neural-viewer-status-* >/dev/null || { echo "FAILED  the status file does not say the card cannot"; failed=1; }
fi
exit $failed
