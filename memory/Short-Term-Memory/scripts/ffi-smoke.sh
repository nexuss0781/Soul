#!/usr/bin/env sh
# Builds the C ABI library and runs the C smoke test against it.
#
# This script is invoked by the official CI (`.github/workflows/short-term-memory.yml`)
# as a cross-process check that the `.so`/`.dylib` produced by `cargo build` links
# cleanly with a plain C99 consumer compiled with -Wall -Werror.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PROFILE=${PROFILE:-release}
CC=${CC:-cc}

cd "$ROOT"

if [ "$PROFILE" = "release" ]; then
    cargo build -q -p short-term-memory-ffi --release
else
    cargo build -q -p short-term-memory-ffi
fi

LIBDIR="$ROOT/target/$PROFILE"
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

"$CC" -std=c99 -Wall -Wextra -Werror -O2 \
    -I "$ROOT/include" \
    "$ROOT/ffi/tests/c/smoke.c" \
    -L "$LIBDIR" -lshort_term_memory_ffi -Wl,-rpath,"$LIBDIR" \
    -o "$OUT/smoke"

"$OUT/smoke" "$OUT/smoke.stmem"
