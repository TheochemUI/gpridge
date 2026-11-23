# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Import the installed gpr_optim when one is on sys.path.

Pytest's default import mode prepends the rootdir, and a PYTHONPATH that
points at python/ puts the source tree ahead of site-packages. That tree
has no dist-info, so importlib.metadata.version("gpr_optim") raises
PackageNotFoundError even though an installed copy is later on the path.
Drop the source entry when a distribution is already visible. The version
test names the imported file if metadata is still missing; it does not
treat a missing distribution as version 0+unknown.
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
