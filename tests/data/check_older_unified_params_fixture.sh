#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
record="$(mktemp)"
temporary="$(mktemp -d)"
trap 'rm -f "${record}"; rm -rf "${temporary}"' EXIT
export GPR_FIXTURE_MKTEMP_RECORD="${record}"

mktemp()
{
    if [[ "${1:-}" == */.older-unified-params.bin.tmp.XXXXXX ]]; then
        dirname "${1}" >"${GPR_FIXTURE_MKTEMP_RECORD}"
    fi
    command mktemp "$@"
}
export -f mktemp

output="${temporary}/older-unified-params.bin"
cp "${repo_root}/tests/data/older-unified-params.bin" "${output}"

"${repo_root}/tests/data/generate_older_unified_params_fixture.sh" --check
default_tmp_dir="$(cat "${record}")"
if [[ -z "${default_tmp_dir}" ]]; then
    echo "fixture check did not record its temporary output directory" >&2
    exit 1
fi
if [[ "${default_tmp_dir}" == "${repo_root}/tests/data" ]]; then
    echo "fixture check used repository data directory for temp output" >&2
    exit 1
fi

if "${repo_root}/tests/data/generate_older_unified_params_fixture.sh" \
    --check deadbeef; then
    echo "fixture check accepted an unsupported schema commit" >&2
    exit 1
fi

"${repo_root}/tests/data/generate_older_unified_params_fixture.sh" \
    --check "--output=${output}"

expected="${temporary}"
actual="$(cat "${record}")"
if [[ -z "${actual}" ]]; then
    echo "fixture check did not record its overridden output directory" >&2
    exit 1
fi
if [[ "${actual}" != "${expected}" ]]; then
    echo "fixture temporary file used ${actual:-no directory}, expected ${expected}" >&2
    exit 1
fi

printf '\0' >>"${output}"
if "${repo_root}/tests/data/generate_older_unified_params_fixture.sh" \
    --check "--output=${output}"; then
    echo "fixture check accepted stale output" >&2
    exit 1
fi
