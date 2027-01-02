#!/bin/bash
# auditwheel copies libraries named by DT_NEEDED. linkcell 0.8 builds
# liblinkcell_eh.so for its C++ typeinfo and does not install that file
# into the wheel. Point the repair at every built linkcell and minimage
# shared library so those NEEDED names are vendored.
set -euo pipefail
dest=$1
wheel=$2
project=${3:-.}
paths=()
while IFS= read -r lib; do
    paths+=("$(dirname "$lib")")
done < <(find "$project" /project /tmp/cibuildwheel \
    \( -name 'liblinkcell*.so' -o -name 'libminimage*.so' \) \
    -print 2>/dev/null || true)
if [ "${#paths[@]}" -gt 0 ]; then
    joined=$(printf '%s:' "${paths[@]}")
    export LD_LIBRARY_PATH="${joined}${LD_LIBRARY_PATH:-}"
fi
# PyPI refuses a file above 100 MiB. Symbols and debug records are about
# 6 MB of the x86_64 wheel, and nothing reads them at run time.
exec auditwheel repair --strip -w "$dest" "$wheel"
