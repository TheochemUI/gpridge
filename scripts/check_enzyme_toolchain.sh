#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

set -euo pipefail

clang="${CLANG:-clang-18}"
plugin="${ENZYME_PLUGIN:-}"

if [[ -z "${plugin}" ]]; then
    echo "ENZYME_PLUGIN must name ClangEnzyme-<LLVM-major>.so" >&2
    exit 2
fi
if [[ ! -f "${plugin}" ]]; then
    echo "Enzyme plugin not found: ${plugin}" >&2
    exit 2
fi
if ! command -v "${clang}" >/dev/null 2>&1; then
    echo "Clang not found: ${clang}" >&2
    exit 2
fi

clang_major="$("${clang}" --version | awk 'NR == 1 {
    for (i = 1; i <= NF; ++i)
        if ($i ~ /^[0-9]+\.[0-9]+/) {
            split($i, version, ".");
            print version[1];
            exit;
        }
}')"
plugin_major="$(basename "${plugin}" | sed -n 's/^ClangEnzyme-\([0-9][0-9]*\)\.so$/\1/p')"
if [[ -z "${clang_major}" || -z "${plugin_major}" ||
      "${clang_major}" != "${plugin_major}" ]]; then
    echo "Clang/Enzyme LLVM major mismatch: clang=${clang_major:-unknown}, plugin=${plugin_major:-unknown}" >&2
    exit 2
fi

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
cat >"${work}/probe.c" <<'EOF'
#include <stdio.h>

extern int enzyme_const;
extern int enzyme_dup;
extern void __enzyme_autodiff(void*, ...);
extern void __enzyme_fwddiff(void*, ...);

__attribute__((noinline))
static double quadratic(const double* x, int n)
{
    double result = 0.0;
    for (int i = 0; i < n; ++i) result += (i + 1) * x[i] * x[i];
    return result;
}

__attribute__((noinline))
static void gradient(const double* x, double* dx, int n)
{
    __enzyme_autodiff((void*)quadratic, enzyme_dup, x, dx, enzyme_const, n);
}

int main(void)
{
    double x[3] = {1.0, 2.0, 3.0};
    double direction[3] = {4.0, 5.0, 6.0};
    double derivative[3] = {0.0, 0.0, 0.0};
    double action[3] = {0.0, 0.0, 0.0};
    __enzyme_fwddiff((void*)gradient, enzyme_dup, x, direction, enzyme_dup,
                     derivative, action, enzyme_const, 3);
    if (derivative[0] != 2.0 || derivative[1] != 8.0 ||
        derivative[2] != 18.0 || action[0] != 8.0 ||
        action[1] != 20.0 || action[2] != 36.0)
        return 1;
    puts("Enzyme forward-over-reverse probe passed");
    return 0;
}
EOF

"${clang}" -O2 -fplugin="${plugin}" "${work}/probe.c" -o "${work}/probe"
"${work}/probe"
