# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Import gpr_optim from the same installation that provides its metadata.

``importlib.metadata`` searches all of ``sys.path``, so it can find an
installed distribution even when pytest or ``PYTHONPATH`` puts the source
package first for normal imports. Drop that source entry when distribution
metadata is visible elsewhere, keeping the imported code and metadata from
the same installation. The version test names the imported file if metadata
is missing; it does not treat a missing distribution as version 0+unknown.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_SOURCE_INIT = (_ROOT / "python" / "gpr_optim" / "__init__.py").resolve()


def _entry_is_source_tree(entry: str) -> bool:
    try:
        init = (Path(entry).resolve() / "gpr_optim" / "__init__.py").resolve()
    except OSError:
        return False
    return init == _SOURCE_INIT


def _has_installed_distribution() -> bool:
    for entry in sys.path:
        if _entry_is_source_tree(entry):
            continue
        try:
            path = Path(entry).resolve()
        except OSError:
            continue
        if not path.is_dir():
            continue
        if any(path.glob("gpr_optim-*.dist-info")) or any(
            path.glob("gpr_optim.egg-info")
        ):
            return True
    return False


def _prefer_installed_package() -> None:
    if not _has_installed_distribution():
        return
    sys.path[:] = [entry for entry in sys.path if not _entry_is_source_tree(entry)]


_prefer_installed_package()
