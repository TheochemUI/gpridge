#!/usr/bin/env bash
set -euo pipefail

if ! command -v capnp >/dev/null 2>&1; then
    echo "error: capnp executable is required" >&2
    exit 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
schema_commit="${1:-78b19b38305d4469994702ef7e5ba276a79128e1}"
output_bin="${repo_root}/tests/data/older-unified-params.bin"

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

capnp encode "${tmpdir}/params.capnp" InputParameters \
    <"${tmpdir}/fixture.capnp.txt" >"${output_bin}"

echo "wrote ${output_bin} from schema commit ${schema_commit}"
