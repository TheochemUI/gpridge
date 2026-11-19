# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""GPDimer driver: atoms + oracle + a GP.

Symmetric to GPNEB: the GP is supplied (not constructed) so it can be
shared / warm-started across the NEB->Dimer pipeline.

The package is also callable: ``gpr_optim.dimer(start, calculator)`` is
:func:`gpr_optim.search.dimer`.
"""

from gpr_optim._callable_module import make_callable
from gpr_optim.dimer._driver import GPDimer

__all__ = ["GPDimer"]


def _search():
    from gpr_optim.search import dimer

    return dimer


# gpr_optim.dimer(start, calculator) runs gpr_optim.search.dimer.
make_callable(__name__, _search)
