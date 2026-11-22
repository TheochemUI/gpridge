#!/usr/bin/env bash
set -euo pipefail

if ! command -v capnp >/dev/null 2>&1; then
    echo "error: capnp executable is required" >&2
    exit 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
schema_commit="${1:-78b19b38305d4469994702ef7e5ba276a79128e1}"
output_bin="${repo_root}/tests/data/older-unified-params.bin"

# import "/capnp/c++.capnp" is absolute. The include directory is the
# compiler prefix's include/, from pkg-config when capnp is registered
# and otherwise from the directory that contains the capnp executable.
if pkg-config --exists capnp; then
    capnp_prefix="$(pkg-config --variable=prefix capnp)"
else
    capnp_bin="$(readlink -f "$(command -v capnp)")"
    capnp_prefix="$(cd "$(dirname "${capnp_bin}")/.." && pwd)"
fi
capnp_include="${capnp_prefix}/include"
if [[ ! -f "${capnp_include}/capnp/c++.capnp" ]]; then
    echo "error: capnp headers not found under ${capnp_include}" >&2
    exit 1
fi

tmpdir="$(mktemp -d)"
trap 'rm -rf "${tmpdir}"' EXIT

git -C "${repo_root}" show "${schema_commit}:schema/params.capnp" \
    >"${tmpdir}/params.capnp"

cat >"${tmpdir}/fixture.capnp.txt" <<'EOF'
(
  runSelector = (
    iDist = 17
  )
)
EOF

capnp encode -I"${capnp_include}" --no-standard-import \
    "${tmpdir}/params.capnp" InputParameters \
    <"${tmpdir}/fixture.capnp.txt" >"${tmpdir}/older-unified-params.bin"
mv -f "${tmpdir}/older-unified-params.bin" "${output_bin}"

echo "wrote ${output_bin} from schema commit ${schema_commit}"
