#!/bin/sh
# install-user.sh — the built plugin into the user's own plugin folder, where SpatialHub's layer finds it. No root.
#   tools/install-user.sh [BUILD]        (BUILD: the CMake build folder, `build` by default)
#   tools/install-user.sh --remove       the plugin, and the layer copy of tools/dev-layer.sh if there is one
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
to=${XDG_DATA_HOME:-$HOME/.local/share}/spatialhub/plugins/neural
if [ "${1:-}" = "--remove" ]; then
  rm -f -- "$to/plugin.conf" "$to/layer.so" "$to/viewer.so" "$to/neural-models" "$to/models/index.conf"
  rm -rf -- "$to/nr" "$to/profiles"
  rmdir -- "$to/models" "$to" 2>/dev/null || true   # the user's own models stay
  echo "removed from $to"
  "$here/tools/dev-layer.sh" remove   # and the layer copy with the hook, if this user has one
  echo "the settings stay in ${XDG_CONFIG_HOME:-$HOME/.config}/spatialhub/plugins/neural.conf"
  exit 0
fi
from=${1:-$here/build}/plugin
[ -f "$from/plugin.conf" ] && [ -f "$from/layer.so" ] || { echo "install-user: build the plugin first ($from is not there)" >&2; exit 1; }
mkdir -p "$to"
# the module first under another name, then renamed: a running game never maps half a file
cp -f -- "$from/layer.so" "$to/layer.so.new"
mv -f -- "$to/layer.so.new" "$to/layer.so"
# the viewer's module, the same way (SpatialHub's viewer opens it when it starts)
if [ -f "$from/viewer.so" ]; then
  cp -f -- "$from/viewer.so" "$to/viewer.so.new"
  mv -f -- "$to/viewer.so.new" "$to/viewer.so"
fi
cp -f -- "$from/plugin.conf" "$to/plugin.conf"
# (0.3.0) the user's own models: the program that lists, imports and removes them, and the curated list (docs/MODELS.md)
if [ -f "$from/neural-models" ]; then
  cp -f -- "$from/neural-models" "$to/neural-models.new"
  mv -f -- "$to/neural-models.new" "$to/neural-models"
  mkdir -p "$to/models" && cp -f -- "$from/models/index.conf" "$to/models/index.conf"
fi
# the network's kernels (nr/shaders, nr/ptx): a new folder beside the old one, then swapped. No model goes with them:
# the network runs on the user's own extraction, found where SpatialHub's `spatialhub neural status` finds it
if [ -d "$from/nr" ]; then
  rm -rf -- "$to/nr.new"
  cp -r -- "$from/nr" "$to/nr.new"
  rm -f -- "$to/nr.new/kernels.stamp"
  rm -rf -- "$to/nr.old"
  [ -d "$to/nr" ] && mv -- "$to/nr" "$to/nr.old"
  mv -- "$to/nr.new" "$to/nr"
  rm -rf -- "$to/nr.old"
fi
# the looks that come with the plugin: the whole folder is the plugin's own (the user's profiles are in their settings
# folder, ~/.config/spatialhub/plugins/neural/profiles, and are never touched from here)
if [ -d "$from/profiles" ]; then
  rm -rf -- "$to/profiles.new"
  cp -r -- "$from/profiles" "$to/profiles.new"
  rm -f -- "$to/profiles.new/profiles.stamp"
  rm -rf -- "$to/profiles"
  mv -- "$to/profiles.new" "$to/profiles"
fi
echo "installed in $to"
sed -n 's/^version = /version /p' "$to/plugin.conf"
# the model, looked for once now (and extracted, if the user's DLL is at hand): the network does not run without it
"$here/tools/find-model.sh" || true
