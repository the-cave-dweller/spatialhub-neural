#!/bin/sh
# run_hold_test.sh — tests/hold_test through SpatialHub's layer with this plugin in it, away from the user's own files:
# a temporary HOME, the layer's manifest in a folder of its own (no other implicit layer is loaded), its shared memory
# under another name. No window is opened; it runs for about a second on the card named.
#
#   tests/run_hold_test.sh LAYER.so [MODULE.so] [-- hold_test's options]
#
# LAYER.so is SpatialHub's VkLayer_odysseyvk_capa.so, built from a tree that has capa/neural_hook.h.
# Without MODULE.so the plugin is installed as SpatialHub expects it, in the temporary home: build/plugin copied to
# ~/.local/share/spatialhub/plugins/neural, and ~/.config/spatialhub/plugins/neural.conf with the test's «game» (Steam id
# 4242) on in a section of its own and every other game off. With MODULE.so, that module is named outright and the
# settings are a file of plain lines: the two shortcuts SPATIALHUB_NEURAL_PLUGIN and SPATIALHUB_NEURAL_CONFIG.
# Environment: HOLD_TEST_PLACEMENT=before|after|both|none (default both; none: the layer without the plugin) ·
# HOLD_TEST_MODELS=DIR puts the user models of DIR in the plugin's models/ ·
# HOLD_TEST_KEEP=1 keeps the folder, makes PNGs of the dumps and says where ·
# HOLD_TEST_NETWORK=1 runs the network in the hold instead of the test pass (pass `-- --network --frames 600 …` too):
# it needs an RTX 40 or newer and the user's own model, taken from HOLD_TEST_MODEL or from where the user has it
# (~/.local/share/neural-forge/model/full); HOLD_TEST_SETTINGS adds lines to the game's settings (\n between them);
# HOLD_TEST_EXPECT says what hold_test should find when that is not the placement's own name (with
# HOLD_TEST_PLACEMENT=auto: before, or after when the «game» names guide images).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
layer=${1:?usage: run_hold_test.sh LAYER.so [PLUGIN.so] [-- options]}
shift
plugin=
if [ $# -gt 0 ] && [ "$1" != "--" ]; then plugin=$1; shift; fi
[ "${1:-}" = "--" ] && shift
placement=${HOLD_TEST_PLACEMENT:-both}
model=${HOLD_TEST_MODEL:-${SPATIALHUB_NEURAL_MODEL:-${XDG_DATA_HOME:-$HOME/.local/share}/neural-forge/model/full}}
if [ "${HOLD_TEST_NETWORK:-0}" = 1 ]; then
  pass='network = full\ncompare = split\ncompare_split = 0.5'
else
  pass='network = off\ndebug = tint\ncompare = split\ncompare_split = 0.5'
fi
[ -n "${HOLD_TEST_SETTINGS:-}" ] && pass="$pass\n$HOLD_TEST_SETTINGS"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/shn-hold-test.XXXXXX")
[ "${HOLD_TEST_KEEP:-0}" = 1 ] || trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/home" "$tmp/layers"
cat > "$tmp/layers/layer.json" <<JSON
{
  "file_format_version": "1.2.0",
  "layer": {
    "name": "VK_LAYER_odysseyvk_profundidad",
    "type": "GLOBAL",
    "library_path": "$layer",
    "api_version": "1.3.0",
    "implementation_version": "1",
    "description": "SpatialHub's layer, for the hold test",
    "functions": { "vkNegotiateLoaderLayerInterfaceVersion": "vkNegotiateLoaderLayerInterfaceVersion" },
    "enable_environment": { "ODYSSEYVK": "1" },
    "disable_environment": { "ODYSSEYVK_DISABLE": "1" }
  }
}
JSON
if [ -n "$plugin" ]; then
  printf "enabled = 1\nplacement = %s\n$pass\n" "$placement" > "$tmp/neural.conf"
  named="SPATIALHUB_NEURAL_PLUGIN=$plugin SPATIALHUB_NEURAL_CONFIG=$tmp/neural.conf"
else
  mkdir -p "$tmp/home/.local/share/spatialhub/plugins" "$tmp/home/.config/spatialhub/plugins"
  cp -r "$here/../build/plugin" "$tmp/home/.local/share/spatialhub/plugins/neural"
  # HOLD_TEST_MODELS: a folder of the user's own models (neural-models' layout), seen by the plugin as its models/
  if [ -n "${HOLD_TEST_MODELS:-}" ]; then
    for m in "$HOLD_TEST_MODELS"/*/; do ln -s "${m%/}" "$tmp/home/.local/share/spatialhub/plugins/neural/models/$(basename "$m")"; done
  fi
  printf "[default]\nenabled = 0\nplacement = %s\n$pass\n\n[4242]\nenabled = 1\n\n[1]\nplacement = nowhere\n" "$placement" \
    > "$tmp/home/.config/spatialhub/plugins/neural.conf"
  named="SteamAppId=4242"
fi
status=0
neural=1
[ "$placement" = none ] && neural=0   # the layer alone: every frame must come out as the game drew it
# shellcheck disable=SC2086
env -u ODYSSEYVK_DISABLE -u NEURAL_FORGE_ENABLE -u SPATIALHUB_NEURAL_PLUGIN -u SPATIALHUB_NEURAL_CONFIG -u SteamAppId -u SteamGameId $named HOME="$tmp/home" XDG_CONFIG_HOME="$tmp/home/.config" XDG_DATA_HOME="$tmp/home/.local/share" \
  VK_IMPLICIT_LAYER_PATH="$tmp/layers" ODYSSEYVK=1 ODYSSEYVK_PROFUNDIDAD_SHM="/shn-hold-test-$$" \
  SPATIALHUB_NEURAL=$neural SPATIALHUB_NEURAL_DUMP_DIR="$tmp" SPATIALHUB_NEURAL_MODEL="$model" \
  SPATIALHUB_NEURAL_DUMP_AT="${HOLD_TEST_DUMP_AT:-1}" \
  "$here/../build/hold_test" --expect "${HOLD_TEST_EXPECT:-$placement}" "$@" &
pid=$!
wait "$pid" || status=$?
log=/tmp/odysseyvk-capa-$(id -u)/capa-$pid.log
if [ -e "$log" ]; then
  echo "--- the layer's log ($log), its [neural-plugin] lines:"
  grep -F '[neural-plugin]' "$log" | cut -c1-"${HOLD_TEST_LOG_WIDTH:-400}" || echo "(none)"
  # what the plugin held, the card must have run: its own count, from each hold's two timestamps
  closing=$(grep -F 'closing: held before the upscaler' "$log" | tail -1 || true)
  if [ -n "$closing" ] && [ "$status" = 0 ] && ! printf '%s' "$*" | grep -q -- --no-present; then
    set -- $(printf '%s\n' "$closing" | sed -E 's/.*upscaler ([0-9]+) \(the card ran ([0-9]+)\), after ([0-9]+) \(ran ([0-9]+)\).*/\1 \2 \3 \4/')
    if [ "$1" != "$2" ] || [ "$3" != "$4" ]; then
      echo "run_hold_test: FAILED: held $1 and $3, but the card ran $2 and $4"
      status=1
    else
      echo "run_hold_test: every hold recorded was run by the card ($1 before, $3 after)"
    fi
  fi
fi
for meta in "$tmp"/neural-*.json; do
  [ -e "$meta" ] || continue
  if [ "${HOLD_TEST_KEEP:-0}" = 1 ]; then python3 -I "$here/../tools/rgba16f_to_png.py" "$meta" || true; fi
  echo "run_hold_test: dump written: $(basename "$meta")"
done
rm -f "/dev/shm/shn-hold-test-$$"
[ "${HOLD_TEST_KEEP:-0}" = 1 ] && echo "kept: $tmp"
exit $status
