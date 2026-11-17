# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Conversions into the GPRidge oracle units.

Positions are Angstrom, energies are eV, and forces are eV/Angstrom.
The factors below are definitions, not fit parameters.

The elementary charge and the Avogadro number are the exact SI values.
One thermochemical calorie is 4.184 J, which is the calorie LAMMPS
documents for ``units real``. One nanometre is 10 Angstrom.
"""

from __future__ import annotations

import numpy as np

from gpr_optim.integrations.errors import UnsupportedUnits

ELEMENTARY_CHARGE_C = 1.602176634e-19
AVOGADRO_PER_MOL = 6.02214076e23
THERMOCHEMICAL_CALORIE_J = 4.184
NM_IN_ANGSTROM = 10.0
ANGSTROM_IN_NM = 1.0 / NM_IN_ANGSTROM

# 1 eV = N_A * e joule/mol = (N_A * e / 1000) kJ/mol.
EV_IN_KJ_PER_MOL = AVOGADRO_PER_MOL * ELEMENTARY_CHARGE_C / 1000.0
KJ_MOL_IN_EV = 1.0 / EV_IN_KJ_PER_MOL
KCAL_MOL_IN_EV = (THERMOCHEMICAL_CALORIE_J * 1000.0) / (
    AVOGADRO_PER_MOL * ELEMENTARY_CHARGE_C
)

METAL = "metal"
REAL = "real"
KJ_NM = "kj_nm"

_ALIASES = {
    "metal": METAL,
    "ase": METAL,
    "real": REAL,
    "kj_nm": KJ_NM,
    "gromacs": KJ_NM,
    "openmm": KJ_NM,
}

_ENERGY_TO_EV = {
    METAL: 1.0,
    REAL: KCAL_MOL_IN_EV,
    KJ_NM: KJ_MOL_IN_EV,
}


def canonical_system(name: str) -> str:
    """Return ``metal``, ``real``, or ``kj_nm``.

    ``metal`` is eV and Angstrom (ASE, LAMMPS ``units metal``, and the
    GPRidge oracle). ``real`` is kcal/mol and Angstrom (LAMMPS
    ``units real``). ``kj_nm`` is kJ/mol and nanometres (GROMACS,
    OpenMM, and PLUMED's internal units). ``gromacs`` and ``openmm``
    are names for ``kj_nm``.
    """

    key = str(name).strip().lower().replace("-", "_")
    try:
        return _ALIASES[key]
    except KeyError as exc:
        raise UnsupportedUnits(
            f"unit system {name!r} has no conversion to eV and Angstrom; "
            "supported names are metal, real, and kj_nm"
        ) from exc


def energy_to_eV(value: float, system: str) -> float:
    """Convert one energy into eV."""

    return float(value) * _ENERGY_TO_EV[canonical_system(system)]


def forces_to_eV_per_A(forces, system: str) -> np.ndarray:
    """Convert a force array into eV/Angstrom.

    ``real`` keeps the Angstrom length, so only the energy factor is
    applied. ``kj_nm`` divides by 10 because one nanometre is 10 Angstrom
    and the force is an energy per length.
    """

    selected = canonical_system(system)
    out = np.array(forces, dtype=np.float64, copy=True)
    out *= _ENERGY_TO_EV[selected]
    if selected == KJ_NM:
        out /= NM_IN_ANGSTROM
    return out


def positions_to_A(positions, system: str) -> np.ndarray:
    """Convert positions into Angstrom. ``metal`` and ``real`` are already there."""

    out = np.array(positions, dtype=np.float64, copy=True)
    if canonical_system(system) == KJ_NM:
        out *= NM_IN_ANGSTROM
    return out


def positions_from_A(positions_A, system: str) -> np.ndarray:
    """Convert Angstrom positions into ``system`` length units."""

    out = np.array(positions_A, dtype=np.float64, copy=True)
    if canonical_system(system) == KJ_NM:
        out /= NM_IN_ANGSTROM
    return out
