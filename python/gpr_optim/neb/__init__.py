# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""GPNEB driver. Uses a ``GaussianProcess`` (does not own it).

Pattern matches ``ase.mep.NEB(images, ...)``: takes a list of Atoms,
exposes ``.run(fmax, steps)``, and surfaces the relaxed chain on
``.images``. The GP it consumes carries the layered-chain config; the
driver itself just runs the outer loop and passes new observations
back into the GP for warm-start handoff to a downstream Dimer
refinement.

The package is also callable: ``gpr_optim.neb(reactant, product, calculator)``
is :func:`gpr_optim.search.neb`.
"""

from gpr_optim._callable_module import make_callable
from gpr_optim.neb._driver import GPNEB
from gpr_optim.neb._local import GPLocalBand, search_local, search_periodic

__all__ = ["GPNEB", "GPLocalBand", "search_local", "search_periodic"]


def _search():
    from gpr_optim.search import neb

    return neb


# gpr_optim.neb(reactant, product, calculator) runs gpr_optim.search.neb.
make_callable(__name__, _search)
