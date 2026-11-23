#!/usr/bin/env bash
set -euo pipefail

if ! command -v capnp >/dev/null 2>&1; then
    echo "error: capnp executable is required" >&2
    exit 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
schema_commit="78b19b38305d4469994702ef7e5ba276a79128e1"
schema_snapshot="${repo_root}/tests/data/older-unified-params-schema.capnp"
output_bin="${repo_root}/tests/data/older-unified-params.bin"
mode="write"
output_overridden="0"

for arg in "$@"; do
    case "${arg}" in
        --check)
            mode="check"
            ;;
        --output=*)
            output_bin="${arg#--output=}"
            output_overridden="1"
            ;;
        -*)
            echo "usage: $0 [--check] [--output=path]" >&2
            exit 2
            ;;
        *)
            echo "usage: $0 [--check] [--output=path]" >&2
            exit 2
            ;;
    esac
done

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
output_dir="$(dirname "${output_bin}")"
if [[ "${mode}" == "check" && "${output_overridden}" == "0" ]]; then
    generated="$(mktemp "${tmpdir}/.older-unified-params.bin.tmp.XXXXXX")"
else
    generated="$(mktemp "${output_dir}/.older-unified-params.bin.tmp.XXXXXX")"
fi
trap 'rm -rf "${tmpdir}"; rm -f "${generated}"' EXIT

if [[ ! -f "${schema_snapshot}" ]]; then
    echo "error: missing schema snapshot ${schema_snapshot}" >&2
    exit 1
fi
cp "${schema_snapshot}" "${tmpdir}/params.capnp"

cat >"${tmpdir}/fixture.capnp.txt" <<'EOF'
(
  runSelector = (
    iDist = 17
  )
)
EOF

capnp encode -I"${capnp_include}" --no-standard-import \
    "${tmpdir}/params.capnp" InputParameters \
    <"${tmpdir}/fixture.capnp.txt" >"${generated}"

if [[ "${mode}" == "check" ]]; then
    if [[ ! -f "${output_bin}" ]] || ! cmp -s "${generated}" "${output_bin}"; then
        echo "${output_bin} differs from regenerated fixture" >&2
        exit 1
    fi
    echo "${output_bin} matches schema snapshot (${schema_commit})"
else
    mv -f "${generated}" "${output_bin}"
    echo "wrote ${output_bin} from schema snapshot (${schema_commit})"
fi
