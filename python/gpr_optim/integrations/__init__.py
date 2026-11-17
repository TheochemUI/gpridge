# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Optional oracles for saddle and path searches.

Importing this package does not import ASE, LAMMPS, OpenMM, PLUMED,
or GROMACS. Those libraries are used only when a caller constructs the
matching oracle and, for OpenMM and PLUMED, only inside that constructor.
"""

from gpr_optim.integrations.ase_oracle import ASEOracle, fixed_mask_from_constraints
from gpr_optim.integrations.errors import (
    EngineEvaluationError,
    GeometryError,
    IntegrationError,
    LifecycleError,
    UnsupportedUnits,
)
from gpr_optim.integrations.geometry import CELL_MATCH_A
from gpr_optim.integrations.gromacs_quantities import GromacsQuantityOracle
from gpr_optim.integrations.lammps_oracle import LammpsOracle
from gpr_optim.integrations.openmm_oracle import OpenMMOracle
from gpr_optim.integrations.oracle import Evaluation, Oracle, OracleCalculator
from gpr_optim.integrations.plumed_bias import PlumedBias
from gpr_optim.integrations.units import (
    ANGSTROM_IN_NM,
    EV_IN_KJ_PER_MOL,
    KCAL_MOL_IN_EV,
    KJ_MOL_IN_EV,
    NM_IN_ANGSTROM,
)

__all__ = [
    "ANGSTROM_IN_NM",
    "ASEOracle",
    "CELL_MATCH_A",
    "EV_IN_KJ_PER_MOL",
    "EngineEvaluationError",
    "Evaluation",
    "GeometryError",
    "GromacsQuantityOracle",
    "IntegrationError",
    "KCAL_MOL_IN_EV",
    "KJ_MOL_IN_EV",
    "LammpsOracle",
    "LifecycleError",
    "NM_IN_ANGSTROM",
    "OpenMMOracle",
    "Oracle",
    "OracleCalculator",
    "PlumedBias",
    "UnsupportedUnits",
    "fixed_mask_from_constraints",
]
