# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The extension has to dlopen after NumPy has already mapped OpenBLAS."""

import os
import subprocess
import sys

import pytest

# The test removes LD_PRELOAD to load the extension as an ordinary program
# would. An instrumented extension cannot load without the sanitizer runtime.
pytestmark = pytest.mark.sanitizer_incompatible


def test_core_imports_without_a_static_tls_reserve():
    env = os.environ.copy()
    env.pop("GLIBC_TUNABLES", None)
    env.pop("LD_PRELOAD", None)
    script = "import numpy\nimport gpr_optim._core\n"
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
