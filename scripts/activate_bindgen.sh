#!/bin/sh

# Bindgen uses the same sysroot and standard headers as the C compiler.
export LIBCLANG_PATH="${LIBCLANG_PATH:-${CONDA_PREFIX:?}/lib}"
gpr_bindgen_sysroot=$("${CC:?}" -print-sysroot) || exit 1
gpr_bindgen_headers=$("$CC" -print-file-name=include) || exit 1
export BINDGEN_EXTRA_CLANG_ARGS="--sysroot=\"$gpr_bindgen_sysroot\" -isystem \"$gpr_bindgen_headers\"${BINDGEN_EXTRA_CLANG_ARGS:+ $BINDGEN_EXTRA_CLANG_ARGS}"
unset gpr_bindgen_sysroot gpr_bindgen_headers
