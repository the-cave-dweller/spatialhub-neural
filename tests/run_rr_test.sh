#!/bin/sh
# run_rr_test.sh — (0.5.29) Ray Reconstruction's input in motion, without a game: tests/hold_test's path-traced scene
# (`--rr-pan`, see the top of tests/hold_test.cpp) through SpatialHub's layer and this plugin's network, with the limits of
# `--rr-check`: what stands still must leave no trail on what moves behind it, and the gain put on RR's light must not follow
# the path tracer's noise. Three runs: the picture still, moving 8 pixels a frame, and moving with vectors that say it is
# still (a layer that took the wrong image for them).
#
#   tests/run_rr_test.sh LAYER.so [GPU]
#
# LAYER.so is SpatialHub's VkLayer_odysseyvk_capa.so (3.1.2 or newer: it marks Ray Reconstruction's evaluate as guided).
# It needs an RTX 40 or newer and one of the user's own models: RR_TEST_MODELS=DIR (neural-models' layout; by default the
# installed plugin's models/). About a minute on the card named; no window, a temporary HOME, nothing of the user's touched.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
layer=${1:?usage: run_rr_test.sh LAYER.so [GPU]}
gpu=${2:-}
models=${RR_TEST_MODELS:-${XDG_DATA_HOME:-$HOME/.local/share}/spatialhub/plugins/neural/models}
[ -d "$models" ] || { echo "run_rr_test: SKIP, no models in $models (RR_TEST_MODELS=DIR)"; exit 77; }
status=0
for run in "0" "8" "8 --rr-still-vectors"; do
  # shellcheck disable=SC2086
  out=$(HOLD_TEST_NETWORK=1 HOLD_TEST_PLACEMENT=before HOLD_TEST_MODELS="$models" HOLD_TEST_SETTINGS='offload = game' \
    "$here/run_hold_test.sh" "$layer" -- --network --frames 260 --guides 3 --size 1280x720 ${gpu:+--gpu "$gpu"} --rr-check --rr-pan $run 2>&1) || status=1
  printf '%s\n' "$out" | grep -E '^hold_test: (rr:|  |passed|FAILED|SKIP)|^run_hold_test: FAILED' || true
  printf '%s\n' "$out" | grep -q 'gain from frame to frame' || { echo "run_rr_test: FAILED: the plugin did not take the input as Ray Reconstruction's"; status=1; }
done
[ $status -eq 0 ] && echo "run_rr_test: passed" || echo "run_rr_test: FAILED"
exit $status
