# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""GPDimer driver: atoms + oracle + a GP.

Symmetric to GPNEB: the GP is supplied (not constructed) so it can be
shared / warm-started across the NEB->Dimer pipeline.
"""

from gpr_optim.dimer._driver import GPDimer

__all__ = ["GPDimer"]
