#!/bin/sh
# install.sh — SpatialHub Neural for this user, in one command: no root, no questions.
#
#   curl -fsSL https://raw.githubusercontent.com/the-cave-dweller/spatialhub-neural/main/install.sh | sh
#   sh install.sh             (also from an unpacked release: it uses the plugin/ next to it)
#   sh install.sh --remove    (your settings and your model stay)
#
# It takes the prebuilt plugin of the latest release (checked against its SHA-256), puts it in
# ~/.local/share/spatialhub/plugins/neural/, and looks for the model (tools/find-model.sh). It needs SpatialHub 3.0 or
# newer and an x86_64 computer. Building from source is for developers: README.md, «Build».
# NVIDIA's weights are never shipped or downloaded: they come from your own nvngx_dlssnr.dll, at your own risk.
set -eu
repo=the-cave-dweller/spatialhub-neural
min_host=3.0
data=${XDG_DATA_HOME:-$HOME/.local/share}
to=$data/spatialhub/plugins/neural
die() { printf 'SpatialHub Neural: %s\n' "$*" >&2; exit 1; }

if [ "${1:-}" = --remove ]; then
  rm -rf -- "$to/layer.so" "$to/viewer.so" "$to/neural-models" "$to/extract.so" "$to/plugin.conf" "$to/nr" "$to/profiles" "$to/tools" "$to/install.sh" "$to/licenses"
  rm -f -- "$to/models/index.conf"
  rmdir -- "$to/models" "$to/import" "$to" 2>/dev/null || true
  echo "SpatialHub Neural removed (your own models in $to/models, if any, stay)."
  exit 0
fi
[ $# -eq 0 ] || die "the only option is --remove"

# SpatialHub 3.0 or newer: its plugin folder and the plugin hook (interface version 1); the same as plugin.conf's min_spatialhub
host=$(spatialhub --version 2>/dev/null | sed -n '1s/^[^ ]* \([0-9][0-9.]*\).*/\1/p' || true)
[ -n "$host" ] || die "install SpatialHub $min_host or newer first."
[ "$(printf '%s\n%s\n' "$min_host" "$host" | sort -t. -k1,1n -k2,2n -k3,3n | head -n1)" = "$min_host" ] ||
  die "SpatialHub $host is too old: update to $min_host or newer first."

tmp=$(mktemp -d "${TMPDIR:-/tmp}/spatialhub-neural.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT INT TERM
here=
case "$0" in *install.sh) [ -f "$0" ] && here=$(cd "$(dirname "$0")" && pwd) ;; esac
if [ -n "$here" ] && [ -f "$here/plugin/layer.so" ]; then
  pkg=$here                                                  # an unpacked release
else
  [ "$(uname -m)" = x86_64 ] || die "the prebuilt plugin is x86_64 only."
  url=$(curl -fsSL "https://api.github.com/repos/$repo/releases/latest" |
        sed -n 's/.*"browser_download_url": *"\([^"]*-x86_64\.tar\.zst\)".*/\1/p' | head -n1)
  [ -n "$url" ] || die "could not find the latest release on GitHub."
  name=${url##*/}
  curl -fsSL -o "$tmp/$name" "$url" && curl -fsSL -o "$tmp/$name.sha256" "$url.sha256" || die "download failed."
  (cd "$tmp" && sha256sum -c --status "$name.sha256") || die "the download does not match its checksum."
  mkdir "$tmp/x" && tar -xf "$tmp/$name" -C "$tmp/x" || die "could not unpack $name (needs zstd)."
  pkg=$(find "$tmp/x" -mindepth 1 -maxdepth 1 -type d | head -n1)
  [ -f "$pkg/plugin/layer.so" ] || die "$name is not a SpatialHub Neural package."
fi
grep -q '^abi = 1$' "$pkg/plugin/plugin.conf" || die "this package is not for plugin interface version 1."

# each file under another name first, then renamed: a running game never maps half a file
mkdir -p "$to"
cp -f "$pkg/plugin/layer.so" "$to/layer.so.new" && mv -f "$to/layer.so.new" "$to/layer.so"
for f in viewer.so neural-models extract.so; do
  [ -f "$pkg/plugin/$f" ] && cp -f "$pkg/plugin/$f" "$to/$f.new" && mv -f "$to/$f.new" "$to/$f"
done
cp -f "$pkg/plugin/plugin.conf" "$to/plugin.conf"
rm -rf "$to/nr.new" && cp -r "$pkg/plugin/nr" "$to/nr.new" && rm -rf "$to/nr" && mv "$to/nr.new" "$to/nr"
# the looks that come with the plugin (the user's profiles are in ~/.config, never here) and the curated list of models
if [ -d "$pkg/plugin/profiles" ]; then
  rm -rf "$to/profiles.new" && cp -r "$pkg/plugin/profiles" "$to/profiles.new" && rm -f "$to/profiles.new/profiles.stamp" &&
    rm -rf "$to/profiles" && mv "$to/profiles.new" "$to/profiles"
fi
[ -f "$pkg/plugin/models/index.conf" ] && mkdir -p "$to/models" && cp -f "$pkg/plugin/models/index.conf" "$to/models/index.conf"
mkdir -p "$to/tools" && cp -f "$pkg/tools/find-model.sh" "$to/tools/" && cp -f "$pkg/install.sh" "$to/"
chmod +x "$to/tools/find-model.sh" "$to/install.sh"

SHN_FIND_MODEL_SHORT=1 "$to/tools/find-model.sh" || true
echo "Done: SpatialHub Neural $(sed -n 's/^version = //p' "$to/plugin.conf") is installed. In SpatialHub: Effects › Neural rendering › «In the game · SpatialHub»."
