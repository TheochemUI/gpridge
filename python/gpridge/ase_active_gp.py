# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""ASE calculator backed by the C++ learning engine.

This is the surrogate as a potential: an ASE ``Calculator`` that answers
from the Gaussian process where the posterior is resolved and calls the
inner calculator where it is not. Because it is a calculator, it drops
into anything ASE already drives -- BFGS, ``ase.mep.NEB``, the dimer --
without those knowing a surrogate is present.

It differs from :class:`~gpridge._calculator.GPRCalculator` in where the
policy lives. ``GPRCalculator`` reimplements the learn-on-the-fly loop in
Python against an absolute variance threshold. This one delegates to
``libgpr_engine.so`` through the same C ABI eOn loads, so ASE and eOn run
one policy: a gate on the energy and on every force component in
multiples of the model's own noise rather than an absolute number, a
convergence certificate that forces a ground-truth call before a driver
may claim convergence, and a split between acquiring a row and
incorporating it so the surface is constant between epoch boundaries.

Usage mirrors any wrapping calculator::

    from ase.optimize import BFGS
    atoms.calc = ActiveGPCalculator(inner_calc=EMT())
    BFGS(atoms).run(fmax=0.01)
    print(atoms.calc.oracle_calls, "true evaluations")
"""

import numpy as np

try:
    from ase.calculators.calculator import Calculator as _AseCalculator

    _CALC_BASE = _AseCalculator
except ImportError:  # pragma: no cover - ase is in the python feature
    _CALC_BASE = object

from gpridge.engine import ActiveGPEngine


class ActiveGPCalculator(_CALC_BASE):
    """Learning surrogate around an inner ASE calculator.

    A zero row of the cell passed to the engine is an open axis. The
    cell is the ``gpr_dimer_config_t.cell`` convention
    (``cellPeriodicAxes`` in ``MinImage.h``).

    Parameters
    ----------
    inner_calc : ase.calculators.calculator.Calculator
        The expensive calculator to stand in for. It is called only
        where the posterior is unresolved, and its result is returned
        verbatim when it is called.
    library : str, optional
        Path to ``libgpr_engine.so``; defaults to ``GPR_ENGINE_LIBRARY``
        and then to the loader search path.
    certify_below_force : float, optional
        Set this to the driver's own force convergence criterion, or a
        little above it. An ASE optimizer stops when the forces it is
        handed fall below ``fmax``, and those forces come from the model;
        the certificate is what turns that into a ground-truth call
        before the driver is allowed to stop. Left unset, an optimizer
        can and does converge to a minimum of the surrogate that is not
        a minimum of ``inner_calc``.
    sigma_lo_factor, sigma_hi_factor, refit_training_revisions : optional
        Gate and cadence, forwarded to the engine unchanged; see
        :class:`~gpridge.engine.ActiveGPEngine`.
    """

    implemented_properties = ["energy", "forces"]
    name = "ActiveGPCalculator"

    def __init__(
        self,
        inner_calc,
        library=None,
        sigma_lo_factor=None,
        sigma_hi_factor=None,
        certify_below_force=None,
        refit_training_revisions=None,
        **kwargs,
    ):
        if _CALC_BASE is not object:
            super().__init__(**kwargs)
        else:
            self.results = {}
            self.atoms = None
            self.parameters = {}
        self.inner_calc = inner_calc
        self._engine = ActiveGPEngine(
            self._oracle,
            library=library,
            sigma_lo_factor=sigma_lo_factor,
            sigma_hi_factor=sigma_hi_factor,
            certify_below_force=certify_below_force,
            refit_training_revisions=refit_training_revisions,
        )

    def _oracle(self, positions, atomic_numbers, box):
        """Ground truth from the inner calculator.

        A fresh Atoms is built per call rather than mutating a held one:
        the engine may ask about a geometry the driver never adopts, and
        writing that back into the caller's object would corrupt the
        trajectory it thinks it is walking. The probe cell is the
        ``gpr_dimer_config_t.cell`` convention (``cellPeriodicAxes`` in
        ``MinImage.h``).
        """
        from ase import Atoms

        probe = Atoms(
            numbers=np.asarray(atomic_numbers, dtype=int),
            positions=np.asarray(positions, dtype=float),
        )
        if box is not None:
            # cellPeriodicAxes in MinImage.h; gpr_dimer_config_t.cell.
            cell = np.asarray(box, dtype=float).reshape(3, 3)
            periodic = np.any(cell != 0.0, axis=1)
            if np.any(periodic):
                probe.set_cell(cell)
                probe.set_pbc(periodic)
        probe.calc = self.inner_calc
        return probe.get_potential_energy(), probe.get_forces()

    @property
    def oracle_calls(self):
        """True evaluations spent. The number the surrogate exists to
        reduce, so it is reported rather than inferred."""
        return self._engine.acquisitions

    @property
    def model_state(self):
        """Surface epoch; changes only when the posterior moved."""
        return self._engine.model_state

    def calculate(self, atoms=None, properties=None, system_changes=None):
        """Evaluate ``atoms`` through the engine and store the result.

        ``results`` holds ``energy`` (eV), ``forces`` (eV/Angstrom) and
        ``gp_variance``, the posterior variance of the energy (eV^2)
        without the noise. It is 0 where the inner calculator answered,
        which is where the posterior is unresolved. A zero row of the
        cell is an open axis. The cell is the
        ``gpr_dimer_config_t.cell`` convention (``cellPeriodicAxes`` in
        ``MinImage.h``).
        """
        if _CALC_BASE is not object:
            super().calculate(
                atoms, properties or self.implemented_properties, system_changes or []
            )
        target = atoms if atoms is not None else self.atoms
        cell = np.asarray(target.get_cell(), dtype=float).reshape(3, 3)
        if not np.all(np.isfinite(cell)):
            raise ValueError("cell contains a non-finite component")
        pbc = np.asarray(target.get_pbc(), dtype=bool).reshape(-1)
        if pbc.shape != (3,):
            raise ValueError("get_pbc() must return three flags")
        # gpr_dimer_config_t.cell: a zero row is an open axis. ASE pbc
        # False is open even when that row stores a container vector.
        periodic = pbc & np.any(cell != 0.0, axis=1)
        if not bool(np.any(periodic)):
            box = None
        else:
            box = np.array(cell, dtype=float, copy=True)
            box[~periodic] = 0.0
        energy, forces, variance = self._engine.force(
            target.get_positions(), target.get_atomic_numbers(), box
        )
        self.results = {
            "energy": float(energy),
            "forces": np.asarray(forces, dtype=float),
            # Reported so a driver can see how resolved the answer was;
            # ASE ignores keys it does not know.
            "gp_variance": float(variance),
        }

    def close(self):
        """Release the engine handle. Safe to call more than once."""
        self._engine.close()
