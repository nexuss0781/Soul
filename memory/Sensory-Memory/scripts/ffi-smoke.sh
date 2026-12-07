#!/usr/bin/env sh
# Builds the C ABI library and runs the C smoke test against it.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PROFILE=${PROFILE:-release}
CC=${CC:-cc}
cd "$ROOT"
if [ "$PROFILE" = "release" ]; then
    cargo build -q -p sensory-memory-ffi --release
else
    cargo build -q -p sensory-memory-ffi
fi
LIBDIR="$ROOT/target/$PROFILE"
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
"$CC" -std=c99 -Wall -Wextra -Werror -O2 \
    -I "$ROOT/crates/sensory-ffi/include" \
    "$ROOT/crates/sensory-ffi/tests/c/smoke.c" \
    -L "$LIBDIR" -lsensory_memory_ffi -Wl,-rpath,"$LIBDIR" \
    -o "$OUT/smoke"
"$OUT/smoke" "$OUT/smoke.smem"
