# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Make a submodule callable.

``gpr_optim.neb`` and ``gpr_optim.dimer`` are packages that hold the driver
classes, and they are also the names of the one-call searches. A package
cannot be replaced by a function without breaking ``gpr_optim.neb.GPNEB`` and
``import gpr_optim.neb as neb``, so the package takes a ``__call__`` that
forwards to the search function and stays a package.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable


def make_callable(module_name: str, target: Callable[[], Callable]) -> None:
    """Let ``module_name(...)`` call ``target()(...)``.

    ``target`` returns the function; it runs at call time, so the module can
    be imported before the function's module.
    """

    class _CallableModule(types.ModuleType):
        def __call__(self, *args, **kwargs):
            return target()(*args, **kwargs)

    sys.modules[module_name].__class__ = _CallableModule
