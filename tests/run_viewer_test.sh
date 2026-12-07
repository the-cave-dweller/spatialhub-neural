#!/bin/sh
# run_viewer_test.sh — tests/viewer_test through its cases: the viewer's module (build/plugin/viewer.so) on a device made the
# way SpatialHub's viewer makes its own, with no window. About half a minute on the card named; the status files go to a
# temporary folder. The network runs on the user's own model, found where the plugin finds it (SPATIALHUB_NEURAL_MODEL, or
# the user's folders); nothing is downloaded.
#
#   tests/run_viewer_test.sh [GPU] [BUILD]     GPU: an index or a part of the card's name (the first NVIDIA card by default)
#
# VIEWER_TEST_REFUSAL=<index or name of a card that cannot> also checks the refusal there (an AMD or Intel card, an RTX 30).
# VIEWER_TEST_SECOND_MODEL=<a model of the user's own> also changes the model with frames held on the card.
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
# (0.3.1) several passes: each at its own size, with its own history, the next reading what the one before wrote. The status
# file keeps `pass_ms` one number and says each pass's time
passes() {   # N: the status file says N passes and N times
  grep -q "^passes = $1$" "$tmp"/neural-viewer-status-* &&
    grep -Eq "^pass_each_ms = [0-9.]+(,[0-9.]+){$(($1 - 1))}$" "$tmp"/neural-viewer-status-* &&
    grep -Eq "^pass_ms = [0-9.]+$" "$tmp"/neural-viewer-status-* ||
    { echo "FAILED  the status file does not say $1 passes and each one's time"; failed=1; }
  sed -n 's/^\(network_size\|network_ms\|pass_ms\|pass_each_ms\) = /        \1 = /p' "$tmp"/neural-viewer-status-*
}
rm -f -- "$tmp"/neural-viewer-status-*
run "two passes: the second at a quarter of the picture, half as strong, along the flow" --size 1280x720 --frames 8 --flow shift --split -1 \
  --set "model_resolution = 0.5" --set "passes = 2" --set "pass2_scale = 0.25" --set "pass2_intensity = 0.5"
passes 2
rm -f -- "$tmp"/neural-viewer-status-*
run "three passes, the compare line in the middle: the second at its own size and strength, the third with a look of its own" \
  --size 1280x720 --frames 8 --set "model_resolution = 0.5" --set "passes = 3" --set "pass2_scale = 0.333" --set "pass2_intensity = 1.5" \
  --set "pass3_preset = light" --set "pass3_intensity = 0.5" --set "grade_contrast = 0.2"
passes 3
rm -f -- "$tmp"/neural-viewer-status-*
run "two passes with the edit cache: the chain runs or carries as one" --size 1280x720 --frames 10 --flow shift --split -1 \
  --set "model_resolution = 0.5" --set "passes = 2" --set "pass2_scale = 0.25" --set "model_interval = 2"
grep -Eq "^cached = [1-9]" "$tmp"/neural-viewer-status-* || { echo "FAILED  two passes with the edit cache carried no frame"; failed=1; }
# (0.4.7) three passes with the foveation: the later ones on the wide area, then the second on the whole picture
rm -f -- "$tmp"/neural-viewer-status-*
run "three passes on the area: the later ones fade out over the whole picture" --size 1280x720 --frames 8 --flow shift --split -1 \
  --set "model_resolution = 0.5" --set "passes = 3" --set "foveated = 1" --set "foveated_follow = middle"
passes 3
rm -f -- "$tmp"/neural-viewer-status-*
run "three passes, the second on the whole picture" --size 1280x720 --frames 8 --flow shift --split -1 \
  --set "model_resolution = 0.5" --set "passes = 3" --set "foveated = 1" --set "foveated_follow = middle" --set "pass2_coverage = whole"
passes 3
# (0.5.9) the compare is of models only: 0.4.2's look of the other side's own (`compare_look`, `vs.` lines) is read and ignored. With
# the page's own model named there too, the line compares nothing, and the left of it stays as it came
run "an old look on the compare's other side is ignored" --size 1280x720 --frames 8 \
  --set "compare_model = official" --set "compare_look = Intenso" --set "vs.preset = overdrive" --set "vs.model = official" --set "vs.grade_contrast = 0.5"
grep -q "^compare_look" "$tmp"/neural-viewer-status-* && { echo "FAILED  the status file still says a look of the other side's own"; failed=1; }
run "no flow: the history in place" --size 1280x720 --frames 6 --flow none --set "history = still"
run "no flow and no history" --size 1280x720 --frames 6 --flow none --set "history = 0" --content game
run "an HDR capture, through the game's proxy" --size 1280x720 --frames 6 --hdr
run "standing aside for a renderer in the game" --size 640x360 --frames 3 --aside "SpatialHub's renderer acts inside game 4242" --expect nothing
run "switched off" --size 640x360 --frames 3 --set "enabled = 0" --expect nothing
run "a larger size after a smaller one, then off and on, then back" --size 1280x720 --frames 24 --content video --split -1 \
  --set "model_resolution = 0.5" --then 10 "model_resolution = 1.0" --then 18 "enabled = 0" --then 21 "enabled = 1" --then 30 "model_resolution = 0.5"
# a build that fails after its graph queued uploads: the frames flow, the reason is said, and nothing freezes going back
export SHN_TEST_FAIL_BUILD=1280x720
run "a build that fails, off and on, then back to a size that runs" --size 1280x720 --frames 24 --content video --split -1 \
  --set "model_resolution = 0.5" --then 10 "model_resolution = 1.0" --then 18 "enabled = 0" --then 21 "enabled = 1" --then 30 "model_resolution = 0.5"
rm -f -- "$tmp"/neural-viewer-status-*
run "a build that fails: the status file says why" --size 1280x720 --frames 3 --content video --set "model_resolution = 1.0" --expect nothing
grep -q "network = failed" "$tmp"/neural-viewer-status-* && grep -q "reason = a failure asked for" "$tmp"/neural-viewer-status-* ||
  { echo "FAILED  the status file does not say the build failed and why"; failed=1; }
unset SHN_TEST_FAIL_BUILD
run "a model that is not installed" --size 640x360 --frames 3 --set "model = not-there" --expect nothing
grep -q "the model «not-there» is not installed" "$tmp"/neural-viewer-status-* || { echo "FAILED  the status file does not say why the model is missing"; failed=1; }
# (0.5.6) frames held on the card as the viewer's ring holds them, `tick` after each submit: nothing counted as run or freed
# before the card has run it. With VIEWER_TEST_SECOND_MODEL (a model of the user's own), the model switch of 7 Dec 2026 too
run "three frames held on the card at a time" --size 1280x720 --frames 40 --content video --split -1 --flow shift --late 3
if [ -n "${VIEWER_TEST_SECOND_MODEL:-}" ]; then
  run "the model changed with frames held on the card, the compare on" --size 1280x720 --frames 60 --content video --split 0.5 --flow shift --late 3 \
    --set "compare_model = $VIEWER_TEST_SECOND_MODEL" --then 24 "model = $VIEWER_TEST_SECOND_MODEL" --then 24 "compare_model = official" \
    --expect-model "$VIEWER_TEST_SECOND_MODEL"
  run "two models on the line with an old look there: both sides edited, the look ignored" --size 1280x720 --frames 8 \
    --set "compare_model = $VIEWER_TEST_SECOND_MODEL" --set "compare_look = Intenso" --set "vs.preset = overdrive" --expect both
  run "and back, with no compare" --size 1280x720 --frames 60 --content video --split -1 --flow shift --late 3 \
    --then 20 "model = $VIEWER_TEST_SECOND_MODEL" --then 40 "model = official" --expect-model official
fi
if [ -n "${VIEWER_TEST_REFUSAL:-}" ]; then
  gpu=$VIEWER_TEST_REFUSAL
  run "a card that cannot" --size 640x360 --frames 3 --expect refusal
  grep -l "capable = 0" "$tmp"/neural-viewer-status-* >/dev/null || { echo "FAILED  the status file does not say the card cannot"; failed=1; }
fi
exit $failed
