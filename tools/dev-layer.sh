#!/bin/sh
# dev-layer.sh — until an installed SpatialHub carries the hook (capa/neural_hook.h), make this user's games load a build
# of SpatialHub's layer that has it. No root: only files under ~/.local/share.
#
#   tools/dev-layer.sh install LAYER.so     LAYER.so: VkLayer_odysseyvk_capa.so built from the hook's branch
#   tools/dev-layer.sh remove               back to the installed SpatialHub's own layer
#   tools/dev-layer.sh status
#
# How: SpatialHub's layer is found through a manifest, and a manifest in the user's own folder comes before the system's
# of the same layer name, so only one of the two is ever loaded. `install` keeps a copy of LAYER.so in
# ~/.local/share/spatialhub/neural-dev-layer/ and makes the user's two manifests (the layer, and its frame counter, which
# is the same library) name that copy; what they said before is kept next to the copy and `remove` puts it back.
#
# The copy does NOT follow SpatialHub's updates: it stays the layer games load until it is removed. Remove it when a
# SpatialHub with the hook is installed. `status` says when the installed layer is newer than the copy.
set -eu
data=${XDG_DATA_HOME:-$HOME/.local/share}
dir=$data/spatialhub/neural-dev-layer
copy=$dir/VkLayer_odysseyvk_capa.so
implicit=$data/vulkan/implicit_layer.d/VkLayer_odysseyvk_capa.json
explicit=$data/vulkan/explicit_layer.d/VkLayer_odysseyvk_contador.json
system_layer=/usr/lib/odysseyvk/VkLayer_odysseyvk_capa.so

# $1 the user's manifest · $2 the system's of the same name · $3 the name it is kept under
point() {
  if [ ! -e "$dir/$3" ] && [ ! -e "$dir/$3.none" ]; then
    if [ -e "$1" ]; then cp -p -- "$1" "$dir/$3"; else : > "$dir/$3.none"; fi
  fi
  if [ ! -e "$1" ]; then
    [ -e "$2" ] || { echo "dev-layer: neither $1 nor $2 is there: is SpatialHub installed?" >&2; return 1; }
    mkdir -p "$(dirname "$1")"
    cp -- "$2" "$1"
  fi
  sed -i -E "s#(\"library_path\"[[:space:]]*:[[:space:]]*\")[^\"]*(\")#\\1$copy\\2#" "$1"
  grep -q "\"library_path\": \"$copy\"" "$1" || { echo "dev-layer: could not set the library in $1" >&2; return 1; }
}
unpoint() {
  if [ -e "$dir/$2" ]; then cp -p -- "$dir/$2" "$1"
  elif [ -e "$dir/$2.none" ]; then rm -f -- "$1"
  fi
}

case "${1:-status}" in
  install)
    layer=${2:?usage: dev-layer.sh install LAYER.so}
    [ -r "$layer" ] || { echo "dev-layer: $layer is not there" >&2; exit 1; }
    grep -q 'neural-plugin' "$layer" || { echo "dev-layer: $layer has no neural hook in it (built from another branch?)" >&2; exit 1; }
    mkdir -p "$dir"
    cp -f -- "$layer" "$copy.new"
    mv -f -- "$copy.new" "$copy"
    point "$implicit" /usr/share/vulkan/implicit_layer.d/VkLayer_odysseyvk_capa.json layer-manifest-before.json
    point "$explicit" /usr/share/vulkan/explicit_layer.d/VkLayer_odysseyvk_contador.json counter-manifest-before.json
    echo "games of this user now load $copy"
    echo "undo: $0 remove"
    ;;
  remove)
    if [ -d "$dir" ]; then
      unpoint "$implicit" layer-manifest-before.json
      unpoint "$explicit" counter-manifest-before.json
      rm -f -- "$copy" "$dir"/layer-manifest-before.json* "$dir"/counter-manifest-before.json*
      rmdir -- "$dir" 2>/dev/null || true
      echo "removed: games load the installed SpatialHub's own layer again"
    else
      echo "nothing to remove"
    fi
    ;;
  status)
    if [ -e "$copy" ] && grep -q "\"library_path\": \"$copy\"" "$implicit" 2>/dev/null; then
      echo "in use: $copy"
      if [ -e "$system_layer" ] && [ "$system_layer" -nt "$copy" ]; then
        if grep -q 'neural-plugin' "$system_layer"; then echo "the installed SpatialHub's layer is newer and has the hook: run «$0 remove»"
        else echo "note: the installed SpatialHub's layer is newer than this copy (and has no hook): games load the copy, not it"; fi
      fi
    else
      echo "not in use: games load the installed SpatialHub's own layer"
      [ -e "$system_layer" ] && { grep -q 'neural-plugin' "$system_layer" && echo "which has the hook" || echo "which has no hook"; }
    fi
    ;;
  *) echo "usage: dev-layer.sh install LAYER.so | remove | status" >&2; exit 2 ;;
esac
