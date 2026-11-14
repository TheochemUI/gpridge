#!/bin/sh
# Compare two builds of libgpr_optim with abidiff.
# Usage: abidiff_capi.sh OLD.so NEW.so
# An addition belongs in abi/gpr_optim_c.symbols with a minor bump. A
# removal or a changed signature of an existing symbol is a major bump.
set -e
if [ "$#" -ne 2 ]; then
    echo "usage: abidiff_capi.sh OLD.so NEW.so" >&2
    exit 2
fi
if ! command -v abidiff >/dev/null 2>&1; then
    echo "abidiff is not installed" >&2
    exit 2
fi
abidiff "$1" "$2"
