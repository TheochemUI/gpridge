# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""GaussianProcess: first-class GP surrogate, ASE-Calculator-shaped.

The class wraps ``gpr_optim._core.GaussianProcessRegression`` (the
nanobind-bound C++ object) with ASE-friendly affordances:

  - ``predict(atoms) -> (energy, forces)``        -- vector ndarray
  - ``predict_with_uncertainty(atoms) -> Prediction``
  - ``observe(atoms)``                             -- append (R, E, G)
  - ``fit(atoms_list=None)``                       -- refit theta
  - ``calculate(atoms, properties, system_changes)`` -- ASE protocol
  - ``implemented_properties = ['energy', 'forces']`` -- ASE marker

All state lives on the Python instance; the C++ GP is rebuilt on
each ``fit()`` call (cache-free per the project's "no hidden state"
rule). Most ASE workflows use the constructor's ``uncertainty=``
options; advanced code can pass an explicit ``chain=`` object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Inherit from ASE Calculator when available so drivers that key off
# isinstance(calc, Calculator) accept the GP transparently.
try:
    from ase.calculators.calculator import Calculator as _AseCalculator

    _CALC_BASE = _AseCalculator
except ImportError:  # pragma: no cover
    _CALC_BASE = object


@dataclass(frozen=True)
class Prediction:
    """Energy/force prediction plus optional uncertainty moments.

    Forces follow ASE's sign convention. Variance fields use the GP core's
    predictive variance for energy and force components.
    """

    energy: float
    forces: np.ndarray
    energy_variance: Optional[float] = None
    force_variance: Optional[np.ndarray] = None

    @property
    def energy_std(self) -> Optional[float]:
        """Standard deviation of the energy in eV, the square root of
        ``energy_variance``. ``None`` when no variance was computed."""
        if self.energy_variance is None:
            return None
        return float(np.sqrt(max(self.energy_variance, 0.0)))


@dataclass(frozen=True)
class TrainingSet:
    """Owned arrays used to fit a GP surface."""

    positions: np.ndarray
    energies: np.ndarray
    forces: np.ndarray


@dataclass(frozen=True)
class NoiseReport:
    """Likelihood floor and numerical regularization, in variance units."""

    configured_floor_variance: float
    fitted_likelihood_variance: float
    numerical_jitter_variance: float
    effective_variance: float


@dataclass(frozen=True)
class FitDiagnostics:
    """Summary of the most recent hyperparameter fit."""

    iterations: int
    stop_reason: str
    optimizer_failed: bool


def _rff_feature_count(value: int | str) -> int:
    """Return the integer sentinel (-1 for ``"auto"``, else count >= 0)."""
    if isinstance(value, bool):
        raise ValueError("rff_features must be a non-negative int or 'auto'")
    if isinstance(value, str):
        if value != "auto":
            raise ValueError(
                "rff_features must be a non-negative int or 'auto'"
            )
        return -1
    count = int(value)
    if count < 0:
        raise ValueError(f"rff_features must be >= 0 or 'auto', got {count}")
    return count


class GaussianProcess(_CALC_BASE):
    """First-class GP surrogate. Acts as an ASE Calculator + a trainable model.

    Parameters
    ----------
    chain : Surrogate, optional
        Layered-chain configuration. Defaults to ``Surrogate.map()``.
        Direct ``uncertainty=`` options cover the common ASE workflow.
    uncertainty : {"map", "laplace", "laplace-slice", "bma", "eb", "svgd"}, optional
        Posterior estimator for user-facing ASE workflows. ``"laplace"``
        selects the production Laplace-slice path.
    use_delta : bool, default False
        Enable the analytical INLA-Delta variance estimator. Requires
        ``uncertainty="laplace"``.
    psis : bool, optional
        Enable or disable PSIS correction inside the Laplace-slice path.
        Defaults to enabled when ``uncertainty="laplace"``.
    psis_deterministic : bool, default True
        Use the deterministic axial-grid PSIS sampler for reproducible
        Laplace-slice corrections.
    rff_features : int or ``"auto"``, default 0
        Number of Random Fourier Features for the mean prediction path.
        Zero disables RFF. A positive count requires
        ``uncertainty="laplace"``. ``"auto"`` doubles the count until a
        held-out random-feature posterior matches the exact GP.
    rff_force_tol_fraction : float, default 0
        Share of the 0.0514221 eV/Å force tolerance that ``"auto"`` may
        spend on the force error. 0 derives the share from the deployed
        gradient noise, so the random-feature error cannot move a
        converged / not-converged decision outside the band already
        blurred by one gradient-noise standard deviation. The energy
        tolerance scales the energy-noise standard deviation by the same
        force-tolerance-to-gradient-noise ratio. Ignored for a fixed count.
    hyperparameters : {"scg", "inla"}, default "scg"
        Hyperparameter optimization mode.
    template_atoms : ase.Atoms, optional
        Reference structure used to materialise the GP's
        AtomsConfiguration. If omitted, the first call to
        ``add_observation`` / ``predict`` infers it from the supplied
        atoms. Periodic models use its fixed cell; observations and queries
        must retain its atomic numbers, periodicity, and the cell vectors
        of its periodic axes. A partly periodic template (a slab with
        ``pbc=(True, True, False)``) takes the minimum image along its
        periodic axes only.
    gpr_params : dict, optional
        Override for the underlying GPR parameter dict (rare; the
        defaults match the gprd binary).
    """

    implemented_properties: List[str] = ["energy", "forces"]
    name: str = "GaussianProcess"

    def __init__(
        self,
        *,
        chain=None,
        uncertainty: Optional[str] = None,
        use_delta: bool = False,
        psis: Optional[bool] = None,
        psis_deterministic: bool = True,
        rff_features: int | str = 0,
        rff_force_tol_fraction: float = 0.0,
        hyperparameters: str = "scg",
        template_atoms=None,
        gpr_params: Optional[dict] = None,
    ):
        if _CALC_BASE is not object:
            super().__init__()

        from gpr_optim._api import default_gpr_parameters

        rff_count = _rff_feature_count(rff_features)
        rff_fraction = float(rff_force_tol_fraction)
        if not 0.0 <= rff_fraction < 1.0:
            raise ValueError(
                "rff_force_tol_fraction must be in [0, 1), "
                f"got {rff_force_tol_fraction}"
            )
        hopt = hyperparameters.lower().replace("_", "-")
        if chain is not None and (
            uncertainty is not None
            or use_delta
            or psis is not None
            or not psis_deterministic
            or rff_count != 0
            or rff_fraction != 0.0
            or hopt != "scg"
        ):
            raise ValueError(
                "pass either chain= or uncertainty/use_delta/"
                "psis/rff_features/hyperparameters options, not both"
            )

        self.chain = chain or self._chain_from_options(
            uncertainty=uncertainty,
            use_delta=use_delta,
            psis=psis,
            psis_deterministic=psis_deterministic,
            rff_features=rff_count,
            rff_force_tol_fraction=rff_fraction,
            hyperparameters=hyperparameters,
        )
        self._gpr_params = gpr_params or default_gpr_parameters()
        self._template_atoms = (
            template_atoms.copy() if template_atoms is not None else None
        )

        # Accumulated training observations
        self._positions: List[np.ndarray] = []  # each (3 * n_atoms,)
        self._energies: List[float] = []
        self._gradients: List[np.ndarray] = []  # each (3 * n_atoms,)

        # Underlying nanobind C++ object; rebuilt on each fit()
        self._gp = None
        self._rgpot_surface = None
        self._atoms_config = None
        self._is_fit = False
        # Evidence, in nats, that rows_agree() has charged since the last fit.
        self._evidence_spent = 0.0
        self._evidence_posterior_version = None

    def _current_posterior_state_version(self, gp=None):
        target = self._gp if gp is None else gp
        if target is None or not hasattr(target, "posterior_state_version"):
            return None
        return target.posterior_state_version()

    @staticmethod
    def _chain_from_options(
        *,
        uncertainty: Optional[str],
        use_delta: bool,
        psis: Optional[bool],
        psis_deterministic: bool,
        rff_features: int,
        rff_force_tol_fraction: float,
        hyperparameters: str,
    ):
        from gpr_optim.surrogate import Surrogate

        mode = (uncertainty or "map").lower().replace("_", "-")
        if mode in ("map", "fast", "none"):
            if psis is not None:
                raise ValueError("psis requires uncertainty='laplace'")
            if not psis_deterministic:
                raise ValueError("psis_deterministic requires uncertainty='laplace'")
            chain = Surrogate.map()
        elif mode in ("laplace", "laplace-slice", "slice", "production"):
            chain = Surrogate(
                uncertainty_mode="laplace-slice",
                use_psis_laplace=True if psis is None else bool(psis),
                use_psis_deterministic=bool(psis_deterministic),
            )
        elif mode in ("bma", "eb", "svgd"):
            if psis is not None:
                raise ValueError("psis requires uncertainty='laplace'")
            if not psis_deterministic:
                raise ValueError("psis_deterministic requires uncertainty='laplace'")
            chain = Surrogate(uncertainty_mode=mode)
        else:
            raise ValueError(
                "unknown uncertainty mode "
                f"{uncertainty!r}; use 'map', 'laplace', 'bma', "
                "'eb', or 'svgd'"
            )

        if use_delta:
            chain = chain.delta()
        if rff_features:
            chain = chain.rff(
                "auto" if rff_features < 0 else int(rff_features),
                force_tol_fraction=rff_force_tol_fraction,
            )

        hopt = hyperparameters.lower().replace("_", "-")
        if hopt == "hyperparameter-inla":
            hopt = "inla"
        chain = chain.with_hyperparameter_mode(hopt)
        return chain

    # ---- Trainable-model API ---------------------------------------

    def observe(self, atoms, *, energy=None, forces=None) -> "GaussianProcess":
        """Append an ASE geometry to the training set.

        If *energy* and *forces* are supplied, no calculator is queried.
        Otherwise the values are read from ``atoms`` using ASE's standard
        ``get_potential_energy()`` and ``get_forces()`` calls.
        """
        if energy is None and forces is None:
            self.add_observation(atoms)
        elif energy is not None and forces is not None:
            self.add_evaluated_observation(atoms, energy, forces)
        else:
            raise ValueError("energy and forces must be supplied together")
        return self

    def add_observation(self, atoms) -> None:
        """Append (positions, energy, forces) from an ASE Atoms object.

        ``atoms.get_potential_energy()`` and ``atoms.get_forces()`` are
        called; the caller is responsible for having the oracle
        Calculator attached. Subsequent ``fit()`` will pick up the new
        sample.
        """
        self._validate_geometry(atoms)
        e = float(atoms.get_potential_energy())
        forces = atoms.get_forces().copy()
        self.add_evaluated_observation(atoms, e, forces)

    def add_evaluated_observation(self, atoms, energy: float, forces) -> None:
        """Append a caller-supplied energy/forces sample.

        Use this from drivers that have already evaluated the oracle. The
        core GP stores gradients, so ASE forces are negated on insert.
        """
        self._validate_geometry(atoms)
        if self._template_atoms is None:
            self._template_atoms = atoms.copy()
        self._positions.append(atoms.get_positions().reshape(-1).astype(np.float64))
        self._energies.append(float(energy))
        self._gradients.append((-np.asarray(forces, dtype=np.float64)).reshape(-1))

    def _validate_geometry(self, atoms) -> None:
        periodic = np.asarray(atoms.pbc, dtype=bool)
        if periodic.any():
            # The core takes the minimum image over the lattice of the
            # periodic rows; the rows of open axes are not read.
            rows = np.asarray(atoms.cell, dtype=np.float64)[periodic]
            if not np.isfinite(rows).all() or np.linalg.matrix_rank(rows) != len(rows):
                raise ValueError(
                    "a periodic GP requires finite, linearly independent "
                    "cell vectors on its periodic axes"
                )
        template = self._template_atoms
        if template is None:
            return
        if not np.array_equal(atoms.numbers, template.numbers):
            raise ValueError(
                "GP geometries must retain the template atomic numbers and order"
            )
        if not np.array_equal(periodic, template.pbc):
            raise ValueError("GP geometries must retain the template periodicity")
        if periodic.any() and not np.allclose(
            np.asarray(atoms.cell)[periodic],
            np.asarray(template.cell)[periodic],
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("the Cartesian GP requires a fixed periodic cell")

    def fit_from_atoms(self, atoms_list: Sequence) -> "GaussianProcess":
        """Convenience: ``add_observation`` for each + ``fit``.

        Each Atoms in the iterable must already have been evaluated by
        the oracle Calculator (i.e. ``get_potential_energy`` returns).
        """
        return self.fit(atoms_list)

    def fit(self, atoms_list: Optional[Sequence] = None) -> "GaussianProcess":
        """Refit hyperparameters on the accumulated observations.

        Cache-free: re-creates the underlying GP each call so flipping
        layered-chain flags between runs has no hidden state.
        """
        from gpr_optim._core import (
            AtomsConfiguration,
            GaussianProcessRegression,
            Observation,
            initialize_atoms_config,
        )

        if atoms_list is not None:
            for atoms in atoms_list:
                self.observe(atoms)

        if not self._positions:
            raise RuntimeError("no observations accumulated; call add_observation()")
        if self._template_atoms is None:
            raise RuntimeError(
                "template_atoms unknown; pass at __init__ or via add_observation"
            )

        n_obs = len(self._positions)
        obs = Observation()
        obs.R = np.array(self._positions, dtype=np.float64)
        obs.E = np.array(self._energies, dtype=np.float64).reshape(n_obs, 1)
        obs.G = np.array(self._gradients, dtype=np.float64)

        # Build the AtomsConfiguration from the template
        atoms = self._template_atoms
        self._validate_geometry(atoms)
        n_atoms = len(atoms)
        atom_types = atoms.get_atomic_numbers().tolist()
        unique_types = sorted(set(atom_types))
        type_map = {t: i for i, t in enumerate(unique_types)}
        mapped = np.array([type_map[t] for t in atom_types], dtype=np.uint32)

        cfg = AtomsConfiguration()
        cfg.positions = atoms.get_positions().reshape(1, -1).astype(np.float64)
        cfg.is_frozen = np.zeros((1, n_atoms), dtype=np.uint8)
        cfg.id = np.arange(n_atoms, dtype=np.uint32).reshape(1, n_atoms)
        cfg.atomic_nrs = np.array(atom_types, dtype=np.int32).reshape(1, n_atoms)
        cfg.atomic_masses = np.asarray(atoms.get_masses(), dtype=np.float64)
        initialize_atoms_config(
            cfg,
            mapped,
            cfg.positions.copy(),
            float(self._gpr_params.get("actdist_fro", -1.0)),
            len(unique_types),
        )
        self._atoms_config = cfg

        parameters = dict(self._gpr_params)
        parameters["cell_dimensions"] = (
            np.asarray(atoms.cell, dtype=np.float64).reshape(9).copy()
            if np.any(atoms.pbc)
            else np.zeros(9, dtype=np.float64)
        )
        # The core takes no image along an open axis (a slab's z).
        parameters["cell_periodic"] = np.asarray(atoms.pbc, dtype=np.int32).copy()
        gp = GaussianProcessRegression()
        gp.initialize(parameters, cfg)
        gp.set_hyperparameters(obs, cfg)
        self.chain._apply_to_gpr_model(gp)
        gp.optimize(obs)

        self._gp = gp
        if self._rgpot_surface is not None:
            self._rgpot_surface._reset_model(gp)
        self._is_fit = True
        self._evidence_spent = 0.0
        self._evidence_posterior_version = self._current_posterior_state_version(gp)
        return self

    def to_observation(self):
        """Materialise accumulated training rows as a core Observation."""
        from gpr_optim._core import Observation

        if not self._positions:
            obs = Observation()
            n_coords = 0
            if self._template_atoms is not None:
                n_coords = 3 * len(self._template_atoms)
            obs.R = np.zeros((0, n_coords), dtype=np.float64)
            obs.E = np.zeros((0, 1), dtype=np.float64)
            obs.G = np.zeros((0, n_coords), dtype=np.float64)
            return obs

        n_obs = len(self._positions)
        obs = Observation()
        obs.R = np.array(self._positions, dtype=np.float64)
        obs.E = np.array(self._energies, dtype=np.float64).reshape(n_obs, 1)
        obs.G = np.array(self._gradients, dtype=np.float64)
        return obs

    def train_marginal_likelihood(self) -> dict:
        """Refit the current observations with the marginal-likelihood path."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        report = dict(self._gp.train_marginal_likelihood(self.to_observation()))
        self._evidence_spent = 0.0
        self._evidence_posterior_version = self._current_posterior_state_version()
        return report

    def append_fixed(self, atoms_list: Sequence):
        """Append evaluated geometries without changing fitted hyperparameters.

        Returns the combined core ``Observation`` used to refresh the posterior.
        HS-SVD fits must first call ``train_marginal_likelihood()``, which
        materializes the Cholesky factor required for this update.
        """
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        if self._gp.get_hssvd_backend():
            raise RuntimeError(
                "append_fixed requires a Cholesky posterior after an HS-SVD "
                "fit; call train_marginal_likelihood()"
            )

        from gpr_optim._core import Observation

        positions = []
        energies = []
        gradients = []
        atoms_values = []
        for atoms in atoms_list:
            self._validate_geometry(atoms)
            energy = float(atoms.get_potential_energy())
            forces = np.asarray(atoms.get_forces(), dtype=np.float64)
            position = atoms.get_positions().reshape(-1).astype(np.float64)
            gradient = (-forces).reshape(-1)
            positions.append(position)
            energies.append(energy)
            gradients.append(gradient)
            atoms_values.append((position, energy, gradient))
        if not positions:
            raise ValueError("atoms_list must contain at least one geometry")

        new_observations = Observation()
        new_observations.R = np.asarray(positions, dtype=np.float64)
        new_observations.E = np.asarray(energies, dtype=np.float64).reshape(-1, 1)
        new_observations.G = np.asarray(gradients, dtype=np.float64)
        combined = self._gp.append_fixed(self.to_observation(), new_observations)
        for position, energy, gradient in atoms_values:
            self._positions.append(position)
            self._energies.append(energy)
            self._gradients.append(gradient)
        return combined

    def train_warm(self) -> "GaussianProcess":
        """Refit on every accumulated row from the fitted hyperparameters.

        Unlike ``fit()``, the optimizer starts at the hyperparameters of the
        last fit instead of the data-derived defaults, and the underlying
        model is kept.
        """
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        from gpr_optim._core import GaussianProcessRegression
        from gpr_optim.errors import OptimizerError

        self._gp.train_warm(self.to_observation(), self._atoms_config)
        if (
            isinstance(self._gp, GaussianProcessRegression)
            and not self._gp.is_decomposed_successfully()
        ):
            raise OptimizerError(
                "warm refit did not rebuild the posterior; "
                "cumulative evidence is unchanged"
            )
        self._evidence_spent = 0.0
        self._evidence_posterior_version = self._current_posterior_state_version()
        return self

    def rows_agree(self, atoms_list: Sequence, force_norm=None) -> dict:
        """Judge evaluated geometries against the fitted posterior.

        Each geometry is charged two errors: its force error, the ``force_norm``
        of the difference between the measured and the predicted forces, against
        the same norm of the per-component posterior force standard deviations,
        and its absolute energy error against the posterior energy standard
        deviation. An error ``e`` above its standard deviation ``sd`` adds
        ``(e / sd)**2 / 2 - 1 / 2`` nats of evidence; an error at or below it
        adds none. The evidence of every judged geometry accumulates until the
        next fit (``fit``, ``train_marginal_likelihood`` or ``train_warm``),
        however the geometries are split over calls, and the geometries
        contradict the posterior when the running total reaches one nat. An
        error above a zero standard deviation, an error whose norm or squared
        ratio overflows, or a total that overflows makes the total ``inf``,
        which stays contradicted until the next fit. Both errors come from one
        posterior prediction, and a negative predicted variance is a zero
        spread. The verdict is ``Unmeasurable``, with the total unchanged, when
        the posterior cannot judge the geometries: an unsupported optimizer or
        kernel, or a predicted gradient or force variance that is not finite.
        A predicted energy or energy variance that is not finite does the
        same unless the running total plus the force evidence already reaches
        one nat, which is ``Contradicted`` with the energies uncharged. The two errors of a
        geometry are summed as if independent, ignoring their covariance and
        that between geometries: it is a refit heuristic that bounds no action
        or rate. Returns a dict with the ``RowsVerdict`` under ``"verdict"`` and
        the running total under ``"evidence_nats"``. The geometries are not
        added to the training rows.
        """
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")

        from gpr_optim._core import ConvergenceNorm, Observation

        positions = []
        energies = []
        gradients = []
        for atoms in atoms_list:
            self._validate_geometry(atoms)
            energies.append(float(atoms.get_potential_energy()))
            forces = np.asarray(atoms.get_forces(), dtype=np.float64)
            positions.append(atoms.get_positions().reshape(-1).astype(np.float64))
            gradients.append((-forces).reshape(-1))
        if not positions:
            raise ValueError("atoms_list must contain at least one geometry")

        rows = Observation()
        rows.R = np.asarray(positions, dtype=np.float64)
        rows.E = np.asarray(energies, dtype=np.float64).reshape(-1, 1)
        rows.G = np.asarray(gradients, dtype=np.float64)
        if force_norm is None:
            force_norm = ConvergenceNorm.L2
        current_version = self._current_posterior_state_version()
        if (
            current_version is not None
            and self._evidence_posterior_version is not None
            and current_version != self._evidence_posterior_version
        ):
            self._evidence_spent = 0.0
        if current_version is not None:
            judged = dict(
                self._gp.rows_agree(
                    rows,
                    force_norm,
                    self._evidence_spent,
                    self._evidence_posterior_version,
                )
            )
            self._evidence_posterior_version = judged.get(
                "posterior_state_version", current_version
            )
        else:
            judged = dict(
                self._gp.rows_agree(
                    rows,
                    force_norm,
                    self._evidence_spent,
                )
            )
            self._evidence_posterior_version = judged.get("posterior_state_version")
        self._evidence_spent = judged["evidence_nats"]
        return judged

    def calibrate_forces(
        self, atoms_list: Sequence, nominal_probability: float = 0.95
    ) -> dict:
        """Calibrate force uncertainty against evaluated held-out geometries."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")

        from gpr_optim._core import Observation

        positions = []
        energies = []
        gradients = []
        for atoms in atoms_list:
            self._validate_geometry(atoms)
            positions.append(atoms.get_positions().reshape(-1).astype(np.float64))
            energies.append(float(atoms.get_potential_energy()))
            gradients.append(
                (-np.asarray(atoms.get_forces(), dtype=np.float64)).reshape(-1)
            )
        if not positions:
            raise ValueError("atoms_list must contain at least one geometry")

        held_out = Observation()
        held_out.R = np.asarray(positions, dtype=np.float64)
        held_out.E = np.asarray(energies, dtype=np.float64).reshape(-1, 1)
        held_out.G = np.asarray(gradients, dtype=np.float64)
        return dict(self._gp.calibrate_forces(held_out, float(nominal_probability)))

    def calibrate_loo(self, nominal_probability: float = 0.95) -> dict:
        """Calibrate uncertainty by leave-one-out residuals."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        return dict(self._gp.calibrate_loo(float(nominal_probability)))

    # ---- Prediction API --------------------------------------------

    def predict(self, atoms) -> Tuple[float, np.ndarray]:
        """Return (energy, forces) predicted by the GP at ``atoms``."""
        result = self._predict_energy_forces(atoms)
        return result.energy, result.forces

    def _atoms_at(self, x):
        """Return an Atoms query from an Atoms object or position array."""
        if hasattr(x, "get_positions"):
            return x
        if self._template_atoms is None:
            raise RuntimeError("a position-array query requires template_atoms")
        positions = np.asarray(x, dtype=np.float64)
        expected = (len(self._template_atoms), 3)
        if positions.size != expected[0] * expected[1]:
            raise ValueError(
                f"positions must contain {expected[0] * expected[1]} values"
            )
        atoms = self._template_atoms.copy()
        atoms.positions = positions.reshape(expected)
        return atoms

    def energy(self, x) -> float:
        """Posterior-mean energy at an Atoms object or position array."""
        return self.predict(self._atoms_at(x))[0]

    def forces(self, x) -> np.ndarray:
        """Posterior-mean ASE forces at an Atoms object or position array."""
        return self.predict(self._atoms_at(x))[1]

    def energy_and_forces(self, x) -> tuple[float, np.ndarray]:
        """Posterior-mean energy and ASE forces from one prediction."""
        return self.predict(self._atoms_at(x))

    def variance(self, x) -> float:
        """Posterior predictive energy variance."""
        return self.uncertainty(self._atoms_at(x))

    def predict_batch(
        self, atoms_list: Sequence, *, with_variance: bool = True
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        """Batch predict energies, forces, and optional variances."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        items = list(atoms_list)
        if not items:
            raise ValueError("atoms_list must be non-empty")
        for atoms in items:
            self._validate_geometry(atoms)
        pos_matrix = np.vstack(
            [
                np.asarray(a.get_positions(), dtype=np.float64).reshape(1, -1)
                for a in items
            ]
        )
        energies, gradients, var_e, var_g = self._gp.predict_batch(
            pos_matrix, with_variance=bool(with_variance)
        )
        n_atoms = len(items[0])
        forces = -np.asarray(gradients, dtype=np.float64).reshape(
            len(items), n_atoms, 3
        )
        force_var = (
            np.asarray(var_g, dtype=np.float64).reshape(len(items), n_atoms, 3)
            if var_g is not None
            else None
        )
        energy_var = (
            np.asarray(var_e, dtype=np.float64).reshape(-1)
            if var_e is not None
            else None
        )
        return (
            np.asarray(energies, dtype=np.float64).reshape(-1),
            forces,
            energy_var,
            force_var,
        )

    def predict_with_uncertainty(self, atoms) -> Prediction:
        """Return energy, forces, and predictive variance for ``atoms``."""
        result = self._predict_energy_forces(atoms)
        energy_variance, force_variance = self._variance_arrays(atoms)
        return Prediction(
            energy=result.energy,
            forces=result.forces,
            energy_variance=energy_variance,
            force_variance=force_variance,
        )

    def uncertainty(self, atoms) -> float:
        """Return the predictive energy variance for ``atoms``."""
        energy_variance, _ = self._variance_arrays(atoms)
        return energy_variance

    def _empty_query_observation(self, atoms):
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        self._validate_geometry(atoms)
        from gpr_optim._core import Observation

        n_atoms = len(atoms)
        obs = Observation()
        obs.R = atoms.get_positions().reshape(1, -1).astype(np.float64)
        obs.E = np.zeros((1, 1), dtype=np.float64)
        obs.G = np.zeros((1, 3 * n_atoms), dtype=np.float64)
        return obs

    def _predict_energy_forces(self, atoms) -> Prediction:
        obs = self._empty_query_observation(atoms)
        self._gp._predict_mean_observation(obs)
        e = float(obs.E[0, 0])
        # GP returns gradient; ASE convention is force = -gradient
        forces = -obs.G.reshape(len(atoms), 3)
        return Prediction(energy=e, forces=forces)

    def get_variance(self, atoms) -> float:
        """Return predictive variance at ``atoms``. Routes through the
        layered-chain variance arm (MAP within-sample, INLA-Delta when
        configured, etc.)."""
        return self.uncertainty(atoms)

    def _variance_arrays(self, atoms) -> Tuple[float, np.ndarray]:
        obs = self._empty_query_observation(atoms)
        self._gp._predict_variance_observation(obs)
        return float(obs.E[0, 0]), np.asarray(obs.G).reshape(len(atoms), 3)

    def predict_hessian(self, atoms) -> np.ndarray:
        """Return the symmetric (3N, 3N) posterior-mean Hessian at ``atoms``."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        self._validate_geometry(atoms)
        pos = np.asarray(atoms.get_positions(), dtype=np.float64).reshape(-1)
        return np.asarray(self._gp.predict_hessian(pos), dtype=np.float64)

    def predict_hessian_action(self, atoms, direction) -> np.ndarray:
        """Return H(atoms) @ direction for the posterior mean."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        self._validate_geometry(atoms)
        pos = np.asarray(atoms.get_positions(), dtype=np.float64).reshape(-1)
        dir_arr = np.asarray(direction, dtype=np.float64)
        out = np.asarray(
            self._gp.predict_hessian_action(pos, dir_arr.reshape(-1)),
            dtype=np.float64,
        )
        return out.reshape(dir_arr.shape)

    def predict_energy_variance_interval(
        self, atoms_list: Sequence
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return certified (lower, upper) energy-variance bounds per geometry.

        Requires an exact-kernel HS-SVD MAP model; the noise is the one the
        trained factor inverts (see :meth:`noise_floor_report`). A negative
        lower endpoint is clamped to zero when the upper endpoint is
        nonnegative.
        """
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        items = list(atoms_list)
        if not items:
            raise ValueError("atoms_list must be non-empty")
        for atoms in items:
            self._validate_geometry(atoms)
        pos_matrix = np.vstack(
            [np.asarray(a.get_positions(), dtype=np.float64).reshape(1, -1) for a in items]
        )
        lower, upper = self._gp.predict_energy_variance_interval(pos_matrix)
        return (
            np.asarray(lower, dtype=np.float64).reshape(-1),
            np.asarray(upper, dtype=np.float64).reshape(-1),
        )

    def noise_floor_report(self) -> dict:
        """Return the condition-floored noise and certificate gap of the fit."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        rep = self._gp.noise_floor_report()
        return {
            "sigma2_requested": float(rep.sigma2_requested),
            "sigma2_floored": float(rep.sigma2_floored),
            "certificate_gap": float(rep.certificate_gap),
            "sigma2_interval": float(rep.sigma2_interval),
            "floor_active": bool(rep.floor_active),
            "certified": bool(rep.certified),
        }

    def hessian_action(self, x, direction) -> np.ndarray:
        """Posterior-mean Hessian action at an Atoms object or positions."""
        return self.predict_hessian_action(self._atoms_at(x), direction)

    def prediction_supported(self, atoms) -> bool:
        """Return True when the trained kernel supports ``atoms``."""
        if not self._is_fit:
            return False
        self._validate_geometry(atoms)
        pos = np.asarray(atoms.get_positions(), dtype=np.float64).reshape(-1)
        return bool(
            self._gp.prediction_supported(
                pos, self._atoms_config, self.to_observation()
            )
        )

    def prediction_factors(self, atoms) -> dict:
        """Return the prediction factors (energy, scale, mean, kstar, weights)."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        self._validate_geometry(atoms)
        pos = np.asarray(atoms.get_positions(), dtype=np.float64).reshape(-1)
        energy, scale, mean, kstar, weights = self._gp.prediction_factors(pos)
        return {
            "energy": float(energy),
            "scale": float(scale),
            "mean": float(mean),
            "kstar": np.asarray(kstar, dtype=np.float64),
            "weights": np.asarray(weights, dtype=np.float64),
        }

    @property
    def fit_iterations(self) -> int:
        """Optimizer iterations of the last fit, or -1 if unfitted."""
        if not self._is_fit:
            return -1
        return int(self._gp.fit_iterations())

    @property
    def fit_restarts(self) -> int:
        """Restarts of the last fit, or -1 if unfitted.

        Only ``train_marginal_likelihood`` restarts, at most once.
        """
        if not self._is_fit:
            return -1
        return int(self._gp.fit_restarts())

    @property
    def fit_stop_reason(self) -> str:
        """Stop reason of the last fit, or ``'unset'`` if unfitted."""
        if not self._is_fit:
            return "unset"
        return str(self._gp.fit_stop_reason())

    @property
    def hyperparameters(self) -> dict:
        """Fitted kernel and noise parameters as owned Python values."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        return {
            "length_scales": np.asarray(
                self._gp.get_length_scales(), dtype=np.float64
            ).copy(),
            "signal_variance": float(self._gp.get_magn_sigma2()),
            "likelihood_variance": float(self._gp.get_noise_sigma2()),
            "numerical_jitter_variance": float(self._gp.get_jitter()),
        }

    @property
    def training_set(self) -> TrainingSet:
        """Copy of positions, energies, and ASE forces used by the model."""
        n_atoms = len(self._template_atoms) if self._template_atoms is not None else 0
        n_observations = len(self._positions)
        return TrainingSet(
            positions=np.asarray(self._positions, dtype=np.float64)
            .reshape(n_observations, n_atoms, 3)
            .copy(),
            energies=np.asarray(self._energies, dtype=np.float64).copy(),
            forces=(-np.asarray(self._gradients, dtype=np.float64))
            .reshape(n_observations, n_atoms, 3)
            .copy(),
        )

    @property
    def noise_report(self) -> NoiseReport:
        """Likelihood floor, fitted noise, jitter, and their effective sum."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        likelihood = float(self._gp.get_noise_sigma2())
        jitter = float(self._gp.get_jitter())
        return NoiseReport(
            configured_floor_variance=float(
                self._gpr_params.get("gp_sigma2", 0.0)
            ),
            fitted_likelihood_variance=likelihood,
            numerical_jitter_variance=jitter,
            effective_variance=likelihood + jitter,
        )

    @property
    def fit_diagnostics(self) -> FitDiagnostics:
        """Optimizer status for the most recent fit."""
        failed = bool(self._gp.failed_optimizer) if self._is_fit else False
        return FitDiagnostics(
            iterations=self.fit_iterations,
            stop_reason=self.fit_stop_reason,
            optimizer_failed=failed,
        )

    def as_calculator(self):
        """Return this surface as an ASE Calculator."""
        return self

    def as_rgpot(self):
        """Return the trained model through rgpot's PotentialBase interface."""
        if not self._is_fit:
            raise RuntimeError("GP not fit yet; call add_observation()+fit() first")
        from gpr_optim._core import RgpotGPSurface

        if self._rgpot_surface is None:
            self._rgpot_surface = RgpotGPSurface(self._gp)
        return self._rgpot_surface

    @property
    def rff_selection(self) -> dict:
        """Stored automatic random-feature selection report."""
        if not self._is_fit:
            return {"automatic": self.chain.rff_features == -1, "accepted": False}
        sel = self._gp.rff_feature_selection()
        return {
            "accepted": bool(sel.accepted),
            "deferred": bool(sel.deferred),
            "automatic": bool(self._gp.rff_feature_selection_auto()),
            "features": int(sel.features),
            "start_features": int(sel.start_features),
            "limit_features": int(sel.limit_features),
            "fit_geometries": int(sel.fit_geometries),
            "holdout_geometries": int(sel.holdout_geometries),
            "full_geometries": int(sel.full_geometries),
            "cartesian_dimension": int(sel.cartesian_dimension),
            "joint_rows": int(sel.joint_rows),
            "force_tol_fraction": float(sel.force_tol_fraction),
            "force_convergence_tolerance": float(sel.force_convergence_tolerance),
            "energy_tolerance": float(sel.energy_tolerance),
            "force_tolerance": float(sel.force_tolerance),
            "energy_noise": float(sel.energy_noise),
            "gradient_noise": float(sel.gradient_noise),
            "max_energy_error": float(sel.max_energy_error),
            "max_force_error": float(sel.max_force_error),
            "max_energy_oracle_error": float(sel.max_energy_oracle_error),
            "max_force_oracle_error": float(sel.max_force_oracle_error),
            "exact_energy_oracle_error": float(sel.exact_energy_oracle_error),
            "exact_force_oracle_error": float(sel.exact_force_oracle_error),
            "exact_gram_bytes": int(sel.exact_gram_bytes),
            "memory_cap_bytes": int(sel.memory_cap_bytes),
            "full_gram_bytes": int(sel.full_gram_bytes),
        }

    # ---- ASE Calculator protocol -----------------------------------

    def calculate(self, atoms=None, properties=None, system_changes=None):
        """Store the GP prediction for ``atoms`` in ``self.results``.

        This is the ASE calculator hook behind ``get_potential_energy()`` and
        ``get_forces()``. It returns the posterior mean (eV and eV/Angstrom);
        ``properties`` and ``system_changes`` are ignored. Raises
        ``RuntimeError`` when the GP is not fitted and ``ValueError`` when no
        atoms are available.
        """
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise ValueError("atoms required")
        e, forces = self.predict(atoms)
        self.results = {"energy": e, "forces": forces}

    # ---- Introspection ---------------------------------------------

    @property
    def n_observations(self) -> int:
        """Number of stored observations (geometry, energy, forces)."""
        return len(self._positions)

    @property
    def is_fit(self) -> bool:
        """True once :meth:`fit` has run. Observations added afterwards do not
        clear it, and predictions then ignore them until :meth:`fit` is
        called again."""
        return self._is_fit

    def __repr__(self) -> str:
        return (
            f"GaussianProcess(chain={self.chain.label!r}, "
            f"n_obs={self.n_observations}, "
            f"fit={self._is_fit})"
        )
