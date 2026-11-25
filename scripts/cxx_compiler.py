"""The C++ compiler command the Python tests use to compile probes."""

from __future__ import annotations

import os
import shlex
import shutil


def cxx_command() -> list[str]:
    """Split $CXX into arguments, or fall back to g++, then c++.

    An empty $CXX counts as unset.

    The pixi test task and the cibuildwheel test command run pytest without
    CXX set, so a test that compiles a probe cannot require the variable.
    """
    default = shutil.which("g++") or shutil.which("c++") or "c++"
    return shlex.split(os.environ.get("CXX") or default)
