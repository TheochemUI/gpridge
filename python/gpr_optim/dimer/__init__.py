# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""GPDimer driver: atoms + oracle + a GP.

Symmetric to GPNEB: the GP is supplied (not constructed) so it can be
shared / warm-started across the NEB->Dimer pipeline.
"""

from gpr_optim.dimer._driver import GPDimer

__all__ = ["GPDimer"]
