#!/bin/sh
# rustc stamps archive members from SOURCE_DATE_EPOCH. An unset clock makes
# two builds of the same sources differ. The sdist's crate cache, when
# present, makes those builds independent of the user's cache.
set -eu
if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
    export SOURCE_DATE_EPOCH=0
fi
source_root=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
if [ -d "$source_root/subprojects/cargo-home" ]; then
    export CARGO_HOME="$source_root/subprojects/cargo-home"
fi
exec cargo "$@"
