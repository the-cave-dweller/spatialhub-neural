#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror "$root/tests/near_field_test.cpp" -o "$tmp/near_field_test"
"$tmp/near_field_test"
