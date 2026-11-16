#!/bin/bash
# Installed-prefix smoke test: pkg-config, the Python module, and a C caller.
set -euxo pipefail
export PKG_CONFIG_PATH="${PREFIX}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
export LD_LIBRARY_PATH="${PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
pkg-config --modversion gpr_optim
python -c "import gpr_optim; from gpr_optim._core import check_abi; check_abi(); print(gpr_optim.__version__)"
"${CC}" ${CFLAGS:-} smoke.c $(pkg-config --cflags --libs gpr_optim) -lm -o smoke_capi
./smoke_capi
