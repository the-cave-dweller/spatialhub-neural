#!/bin/sh
# find-model.sh — the model the network runs on, looked for once (tools/install-user.sh calls it; run it again any time).
#
# The model is NVIDIA's and is never part of this project: nothing here ships it or downloads it. It comes from the
# user's own `nvngx_dlssnr.dll`, extracted once into a folder with `manifest.json` and `model/*.e4m3`. Running it outside
# NVIDIA's own program is the user's decision and at the user's own risk (docs/DESIGN.md, section 12).
#
#   1. an extraction that is already there is used as it is, in the order the plugin looks (src/nr/network.cpp):
#        $SPATIALHUB_NEURAL_MODEL · <data>/spatialhub/plugins/neural/model/full ·
#        <data>/odysseyvk/models/neural-rendering/full · <data>/neural-forge/model/full   (Neural Forge's own)
#   2. else the user's nvngx_dlssnr.dll is looked for: where Neural Forge keeps the one it was given
#      (<data>/neural-forge/binaries), <data>/spatialhub/plugins/neural/import, and the downloads folder
#      (xdg-user-dir DOWNLOAD, ~/Descargas, ~/Downloads). If it is found and Neural Forge's command line is installed,
#      that does the extraction (`neural-forge-cli extract-model`, into Neural Forge's folder, which is in the list above);
#   3. else it says exactly what is missing and where to put it.
# NOT BUILT YET: an extractor of our own (for a computer without Neural Forge) and extracting by itself when the file
# appears in the import folder. Until then, without Neural Forge the DLL is found and nothing can be done with it.
# SHN_FIND_MODEL_SHORT=1 (install.sh): one sentence for each outcome instead of the whole explanation.
# Exit status: 0 a model is there · 1 none.
set -eu
short=${SHN_FIND_MODEL_SHORT:-0}
data=${XDG_DATA_HOME:-$HOME/.local/share}
import=$data/spatialhub/plugins/neural/import
whole() {   # a folder with a manifest and every stage file it names, at its size
  [ -f "$1/manifest.json" ] || return 1
  python3 -I - "$1" <<'PY'
import json, os, sys
d = sys.argv[1]
try:
    m = json.load(open(os.path.join(d, "manifest.json")))
    stages = m["stages"]
    ok = bool(stages) and all(os.path.getsize(os.path.join(d, "model", s["file"])) == s["packedByteLength"] for s in stages)
except Exception:
    ok = False
sys.exit(0 if ok else 1)
PY
}
for d in "${SPATIALHUB_NEURAL_MODEL:-}" "$data/spatialhub/plugins/neural/model/full" "$data/odysseyvk/models/neural-rendering/full" "$data/neural-forge/model/full"; do
  [ -n "$d" ] || continue
  if whole "$d"; then
    [ "$short" = 1 ] && { echo "Model found in $d."; exit 0; }
    echo "model: found, whole, in $d (extracted from your own nvngx_dlssnr.dll; \`spatialhub neural status --verify\` checks its SHA-256)"
    exit 0
  fi
done
downloads=$(xdg-user-dir DOWNLOAD 2>/dev/null || true)
dll=
for d in "$data/neural-forge/binaries" "$import" "$downloads" "$HOME/Descargas" "$HOME/Downloads"; do
  [ -n "$d" ] && [ -f "$d/nvngx_dlssnr.dll" ] && { dll=$d/nvngx_dlssnr.dll; break; }
done
cli=${NEURAL_FORGE_CLI:-$data/neural-forge/bin/neural-forge-cli}
[ -x "$cli" ] || cli=$(command -v neural-forge-cli 2>/dev/null || true)
if [ -n "$dll" ] && [ -n "$cli" ]; then
  [ "$short" = 1 ] || echo "model: none extracted yet · found your $dll · extracting it with Neural Forge's command line ($cli)"
  if "$cli" extract-model "$dll" --network full >/dev/null 2>&1 && whole "$data/neural-forge/model/full"; then
    [ "$short" = 1 ] && { echo "Model extracted from your $dll."; exit 0; }
    echo "model: extracted into $data/neural-forge/model/full (from $dll)"
    exit 0
  fi
  echo "model: the extraction did not give a whole model: run \`$cli extract-model $dll\` to see why" >&2
  exit 1
fi
if [ -n "$dll" ]; then
  [ "$short" = 1 ] && { echo "Found your $dll; install Neural Forge to extract the model from it, then run $0 again."; exit 1; }
  echo "model: none extracted yet · found your $dll, but there is nothing here yet to extract it with:"
  echo "       install Neural Forge and run this again (its \`extract-model\` does it), until this project has an extractor of its own."
  exit 1
fi
mkdir -p "$import" 2>/dev/null || true
if [ "$short" = 1 ]; then
  echo "No model yet: put your own nvngx_dlssnr.dll in $import/ and run $0 (the plugin leaves frames untouched until then)."
  exit 1
fi
cat <<TEXT
model: none found. The network needs NVIDIA's DLSS 5 Neural Rendering model, which this project does not carry:
       you provide it from a file of your own, at your own risk (NVIDIA gives no licence to run it outside its program).
       1. Get the file  nvngx_dlssnr.dll  (it comes with NVIDIA's driver/app or a game that has DLSS 5).
       2. Put it in     $import/     (or in your downloads folder).
       3. Run           $0     again: with Neural Forge installed it is extracted at once.
       Until then the plugin loads, says «no model was found» in the game's log, and leaves every frame untouched.
TEXT
exit 1
