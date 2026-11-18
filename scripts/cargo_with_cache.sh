#!/bin/sh
# The sdist's crate cache makes Cargo builds independent of the user's cache.
set -eu
source_root=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
if [ -d "$source_root/subprojects/cargo-home" ]; then
    export CARGO_HOME="$source_root/subprojects/cargo-home"
fi
exec cargo "$@"
