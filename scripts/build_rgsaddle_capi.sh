#!/bin/sh
# Build the pinned rgsaddle checkout with the capi feature and copy the
# cdylib to the meson output. The Bofill update dlopens that file when
# no CLI path and no RGSADDLE_LIBRARY is set.
set -eu
wrapper=$1
source=$2
target=$3
output=$4
artifact=$5
"$wrapper" build \
    --manifest-path "$source/Cargo.toml" \
    --release \
    --features capi \
    --target-dir "$target"
cp -f "$target/release/$artifact" "$output"
