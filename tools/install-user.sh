#!/bin/sh
# install-user.sh — the built plugin into the user's own plugin folder, where SpatialHub's layer finds it. No root.
#   tools/install-user.sh [BUILD]        (BUILD: the CMake build folder, `build` by default)
#   tools/install-user.sh --remove       the plugin, and the layer copy of tools/dev-layer.sh if there is one
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
to=${XDG_DATA_HOME:-$HOME/.local/share}/spatialhub/plugins/neural
if [ "${1:-}" = "--remove" ]; then
  rm -f -- "$to/plugin.conf" "$to/layer.so"
  rmdir -- "$to" 2>/dev/null || true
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
cp -f -- "$from/plugin.conf" "$to/plugin.conf"
echo "installed in $to"
sed -n 's/^version = /version /p' "$to/plugin.conf"
