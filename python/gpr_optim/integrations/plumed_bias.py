# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Add a PLUMED bias to an existing oracle.

PLUMED's internal units are kJ/mol, nanometres, and picoseconds. This
adapter tells the kernel that the host speaks eV and Angstrom: the
length factor is one Angstrom expressed in nanometres, and the energy
factor is one eV expressed in kJ/mol. With those factors, ``getBias``
returns eV and the force buffer is in eV/Angstrom.

The physical energy and force come from the wrapped oracle. PLUMED
adds the bias. The total gradient is the oracle gradient minus the
bias force, because the force buffer holds ``-dV/dR``. Fixed-atom
components of the total force are cleared by the oracle base.

``advance_step`` defaults to false, so a restraint stays on the step
given at construction. A bias that deposits hills on each call sets
``advance_step`` true. ``timestep_ps`` is the PLUMED timestep in
picoseconds. ``kT_eV`` is ``kT`` in eV.

Input actions use PLUMED's nm, kJ/mol and ps convention by default.
``input_units="host"`` declares Angstrom, eV and ps for action parameters
through an initial ``UNITS`` action. Engine input and output buffers keep
the host convention in either case. Caller-supplied ``UNITS`` actions are
rejected so each input has one declared convention.

The command order follows the embedding used by ASE's PLUMED
calculator: unit commands, ``setNatoms``, ``init``, then one
``readInputLine`` per action, and on each evaluation ``prepareCalc``,
``performCalc``, and ``getBias``. The virial buffer is supplied and
discarded. This adapter does not return a stress.
"""

from __future__ import annotations

import numpy as np

from gpr_optim.integrations.errors import GeometryError
from gpr_optim.integrations.oracle import Oracle
from gpr_optim.integrations.units import ANGSTROM_IN_NM, EV_IN_KJ_PER_MOL


class PlumedBias(Oracle):
    """Physical oracle plus one PLUMED bias."""

    def __init__(
        self,
        inner: Oracle,
        kernel,
        *,
        masses_amu,
        advance_step: bool = False,
        owns_kernel: bool = False,
        owns_inner: bool = False,
        step: int = 0,
    ):
        super().__init__(
            atomic_numbers=inner.atomic_numbers,
            reference_positions_A=inner.reference_positions_A,
            fixed=inner.fixed,
            cell_A=inner.cell_A,
            pbc=inner.pbc,
        )
        masses = np.array(masses_amu, dtype=np.float64, copy=True).reshape(-1)
        if masses.shape != (self.n_atoms,):
            raise GeometryError(
                f"masses have length {masses.size}; expected {self.n_atoms}"
            )
        if not np.all(np.isfinite(masses)):
            raise GeometryError("masses contain a non-finite value")
        self._inner = inner
        self._kernel = kernel
        self._masses = masses
        self._advance_step = bool(advance_step)
        self._owns_kernel = bool(owns_kernel)
        self._owns_inner = bool(owns_inner)
        self._step = int(step)

    @property
    def step(self) -> int:
        return self._step

    @classmethod
    def from_input(
        cls,
        inner: Oracle,
        lines,
        *,
        masses_amu,
        timestep_ps: float,
        kT_eV: float,
        charges=None,
        logfile: str | None = None,
        restart: bool = False,
        advance_step: bool = False,
        plumed_module=None,
        input_units: str = "plumed",
    ) -> "PlumedBias":
        """Create a PLUMED kernel and add it to ``inner``.

        ``lines`` is the PLUMED action text, one action per string.
        ``plumed_module`` defaults to the ``plumed`` package and is
        imported only on this path. The kernel is finalized when the
        bias is closed. ``inner`` is left open.
        """

        if input_units not in ("plumed", "host"):
            raise GeometryError("input_units must be 'plumed' or 'host'")
        actions = _action_lines(lines)
        masses = np.asarray(masses_amu, dtype=np.float64).reshape(-1)
        if masses.shape != (inner.n_atoms,):
            raise GeometryError(
                f"masses have length {masses.size}; expected {inner.n_atoms}"
            )
        if not np.all(np.isfinite(masses)):
            raise GeometryError("masses contain a non-finite value")
        if charges is not None:
            charge_values = np.asarray(charges, dtype=np.float64).reshape(-1)
            if charge_values.shape != (inner.n_atoms,):
                raise GeometryError(
                    f"charges have length {charge_values.size}; expected {inner.n_atoms}"
                )
        if plumed_module is None:
            import plumed as plumed_module
        kernel = plumed_module.Plumed()
        try:
            _initialize(
                kernel,
                n_atoms=inner.n_atoms,
                lines=actions,
                timestep_ps=float(timestep_ps),
                kT_eV=float(kT_eV),
                logfile=logfile,
                restart=bool(restart),
                input_units=input_units,
            )
            command_kernel = _CommandKernel(
                kernel, charges=charges, n_atoms=inner.n_atoms
            )
            return cls(
                inner,
                command_kernel,
                masses_amu=masses_amu,
                advance_step=advance_step,
                owns_kernel=True,
            )
        except Exception:
            finalize = getattr(kernel, "finalize", None)
            if finalize is not None:
                finalize()
            raise

    def _energy_and_forces(self, positions_A: np.ndarray):
        physical = self._inner.evaluate(positions_A)
        bias_energy, bias_forces = self._kernel.bias(
            positions_A,
            self._cell,
            self._step,
            physical.energy_eV,
            self._masses,
        )
        bias_rows = np.array(bias_forces, dtype=np.float64, copy=True).reshape(
            self.n_atoms, 3
        )
        if self._advance_step:
            self._step += 1
        return physical.energy_eV + float(
            bias_energy
        ), physical.forces_eV_per_A + bias_rows

    def _release(self) -> None:
        if self._owns_kernel and hasattr(self._kernel, "close"):
            self._kernel.close()
        if self._owns_inner:
            self._inner.close()


class _CommandKernel:
    """One initialized ``plumed.Plumed`` object, spoken to in eV and Angstrom."""

    def __init__(self, plumed, *, charges, n_atoms: int):
        self._plumed = plumed
        if charges is None:
            self._charges = None
        else:
            values = np.array(charges, dtype=np.float64, copy=True).reshape(-1)
            if values.shape != (n_atoms,):
                raise GeometryError(
                    f"charges have length {values.size}; expected {n_atoms}"
                )
            self._charges = np.ascontiguousarray(values)

    def bias(self, positions_A, cell_A, step: int, energy_eV: float, masses_amu):
        plumed = self._plumed
        plumed.cmd("setStep", int(step))
        if cell_A is not None:
            plumed.cmd("setBox", np.ascontiguousarray(cell_A, dtype=np.float64))
        plumed.cmd("setPositions", np.ascontiguousarray(positions_A, dtype=np.float64))
        plumed.cmd("setEnergy", float(energy_eV))
        plumed.cmd("setMasses", np.ascontiguousarray(masses_amu, dtype=np.float64))
        if self._charges is not None:
            plumed.cmd("setCharges", self._charges)
        forces = np.zeros(positions_A.shape, dtype=np.float64)
        plumed.cmd("setForces", forces)
        virial = np.zeros((3, 3), dtype=np.float64)
        plumed.cmd("setVirial", virial)
        plumed.cmd("prepareCalc")
        plumed.cmd("performCalc")
        bias = np.zeros(1, dtype=np.float64)
        plumed.cmd("getBias", bias)
        return float(bias[0]), np.array(forces, dtype=np.float64, copy=True)

    def close(self) -> None:
        finalize = getattr(self._plumed, "finalize", None)
        if finalize is not None:
            finalize()


def _action_lines(lines) -> list[str]:
    actions = []
    for line in lines:
        text = str(line).strip()
        if text == "" or text.startswith("#"):
            continue
        if text.split()[0] == "UNITS":
            raise GeometryError(
                "PLUMED input includes UNITS; select input_units='host' "
                "for eV and Angstrom action parameters"
            )
        actions.append(text)
    if not actions:
        raise GeometryError("PLUMED input has no actions")
    return actions


def _initialize(
    plumed,
    *,
    n_atoms,
    lines,
    timestep_ps,
    kT_eV,
    logfile,
    restart,
    input_units="plumed",
) -> None:
    plumed.cmd("setMDEnergyUnits", float(EV_IN_KJ_PER_MOL))
    plumed.cmd("setMDLengthUnits", float(ANGSTROM_IN_NM))
    plumed.cmd("setMDTimeUnits", 1.0)
    plumed.cmd("setMDChargeUnits", 1.0)
    plumed.cmd("setMDMassUnits", 1.0)
    plumed.cmd("setNatoms", int(n_atoms))
    plumed.cmd("setMDEngine", "gpridge")
    if logfile is not None:
        plumed.cmd("setLogFile", logfile)
    plumed.cmd("setTimestep", float(timestep_ps))
    plumed.cmd("setRestart", bool(restart))
    plumed.cmd("setKbT", float(kT_eV))
    plumed.cmd("init")
    if input_units == "host":
        plumed.cmd(
            "readInputLine",
            f"UNITS LENGTH={ANGSTROM_IN_NM:.17g} "
            f"ENERGY={EV_IN_KJ_PER_MOL:.17g} TIME=1 MASS=1 CHARGE=1",
        )
    for line in lines:
        plumed.cmd("readInputLine", line)
