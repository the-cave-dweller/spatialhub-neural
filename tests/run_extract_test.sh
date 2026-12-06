#!/bin/sh
# run_extract_test.sh — the extractor of the official model (src/models/extract.cpp), without a GPU and in a home of its own.
#   tests/run_extract_test.sh BUILD_DIR [DLL [REFERENCE_EXTRACTION]]
# Always: `neural-models records` equals the layout it was written from (153 records, 11 stages), and files that are not
# nvngx_dlssnr.dll are refused (made here, in a temporary folder). With the user's own DLL: it is checked and extracted by
# the command line and by extract.so, a second run says «unchanged», a cut or altered copy is refused, and with a
# reference extraction (Neural Forge's, say) both extractions are compared with it byte for byte. No file of NVIDIA's is
# part of this test: the DLL and the reference are the user's, and every copy made of them is deleted at the end.
set -u
build=${1:?usage: run_extract_test.sh BUILD_DIR [DLL [REFERENCE_EXTRACTION]]}
dll=${2:-}
ref=${3:-}
models=$build/plugin/neural-models
tmp=$(mktemp -d "${TMPDIR:-/tmp}/shn-extract-test.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT INT TERM
export HOME=$tmp/home XDG_DATA_HOME=$tmp/home/.local/share
unset SPATIALHUB_NEURAL_MODEL
mkdir -p "$HOME"
fails=0
ok() { echo "ok: $*"; }
bad() { echo "FAILED: $*"; fails=$((fails + 1)); }
refused() {   # refused FILE WHAT
  if "$models" extract "$1" --check >"$tmp/out" 2>&1; then bad "$2 was accepted"; else ok "$2 refused: $(sed -n 's/^error = //p' "$tmp/out")"; fi
}

[ "$("$models" records | wc -l)" = 153 ] && ok "153 records" || bad "the layout does not have 153 records"
[ "$("$models" records | cut -d' ' -f1 | uniq | wc -l)" = 11 ] && ok "11 stages" || bad "the layout does not have 11 stages"

: >"$tmp/empty.dll"; refused "$tmp/empty.dll" "an empty file"
printf 'not a DLL at all\n%.0s' $(seq 64) >"$tmp/text.dll"; refused "$tmp/text.dll" "a text file"
refused "$tmp/missing.dll" "a missing file"

if [ -n "$dll" ]; then
  "$models" extract "$dll" --check >"$tmp/out" && grep -q '^build = 310\.' "$tmp/out" && ok "check: $(tr '\n' ' ' <"$tmp/out")" || bad "check of $dll: $(cat "$tmp/out")"
  out=$XDG_DATA_HOME/spatialhub/plugins/neural/model/full
  "$models" extract "$dll" >"$tmp/out" && grep -q '^state = extracted' "$tmp/out" && ok "extracted by neural-models" || bad "extract: $(cat "$tmp/out")"
  "$models" extract "$dll" | grep -q '^state = unchanged' && ok "a second run: unchanged" || bad "a second run did not say unchanged"
  "$build/extract_test" "$build/plugin" extract "$dll" "$tmp/by-library" >"$tmp/out" && ok "extracted by extract.so" || bad "extract.so: $(cat "$tmp/out")"
  diff -r "$out" "$tmp/by-library" >/dev/null && ok "neural-models and extract.so wrote the same folder" || bad "the two extractions differ"
  "$models" check official | grep -q '^usable = 1' && ok "the plugin finds it as the official extraction" || bad "not found as official"
  if [ -n "$ref" ]; then
    diff -r "$out" "$ref" >/dev/null && ok "byte for byte the reference extraction ($ref)" || bad "it differs from $ref"
  fi
  size=$(stat -c %s "$dll")
  head -c $((size / 2)) "$dll" >"$tmp/cut.dll"; refused "$tmp/cut.dll" "a DLL cut in half"
  cp "$dll" "$tmp/altered.dll"
  # one record's length in the WEIGHTS_HT container, one more than it is
  at=$(python3 -I - "$tmp/altered.dll" <<'PY'
import sys
d = open(sys.argv[1], "rb").read()
print(d.find(b"block1.layer0.layer") + 19 + 16)
PY
)
  printf '\301' | dd of="$tmp/altered.dll" bs=1 seek="$at" conv=notrunc status=none
  refused "$tmp/altered.dll" "a DLL with one record's length changed"
  rm -f "$tmp/cut.dll" "$tmp/altered.dll"
fi
[ $fails = 0 ] && echo "extract test: all passed" || echo "extract test: $fails FAILED"
[ $fails = 0 ]
