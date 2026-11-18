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
"""

from gpr_optim.neb._driver import GPNEB
from gpr_optim.neb._local import GPLocalBand, search_local, search_periodic

__all__ = ["GPNEB", "GPLocalBand", "search_local", "search_periodic"]
