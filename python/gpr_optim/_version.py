# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""The package version, from the compiled library when it loads.

``_core.__version__`` is ``gpr_version()``, which meson stamps from the
project version, so it describes the native code actually loaded. A
build without the extension falls back to the installed distribution's
metadata.
"""

from __future__ import annotations

import importlib
from importlib import metadata

DISTRIBUTION = "gpr_optim"
UNKNOWN = "0+unknown"


def resolve_version() -> str:
    """``_core.__version__``, else the distribution version, else UNKNOWN."""
    try:
        return str(importlib.import_module("gpr_optim._core").__version__)
    except ImportError:
        pass
    try:
        return metadata.version(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return UNKNOWN
