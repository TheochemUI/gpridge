# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""ASE Calculator that wraps a GP surrogate around an inner calculator.

The GPR model learns the potential energy surface from inner calculator
evaluations and provides surrogate predictions to reduce the number of
expensive evaluations.  This is transparent to ASE's optimization
infrastructure (dimer, NEB, BFGS, etc.).
"""

import numpy as np


# Inherit from ASE's Calculator when ASE is installed (the standard
# drop-in path: GPRCalculator IS-A ASE Calculator and plugs into
# ase.mep.NEB / DimerControl / BFGS unchanged). Fall back to plain
# object when ASE is missing so the C++ test path can still build.
try:
    from ase.calculators.calculator import Calculator as _AseCalculator

    _CALC_BASE = _AseCalculator
except ImportError:  # pragma: no cover - ase is in the python feature
    _CALC_BASE = object  # type: ignore[assignment]


class GPRCalculator(_CALC_BASE):
    """ASE-compatible calculator with GPR surrogate acceleration.

    Wraps an inner calculator (e.g. EMT, VASP) and trains a Gaussian
    process model on observed energy/force evaluations.  When the GP
    prediction variance is below a threshold, returns the GP prediction
    instead of calling the inner calculator.

    This integrates transparently with ASE's dimer method::

        from ase.mep import DimerControl, MinModeAtoms, MinModeTranslate

        atoms.calc = GPRCalculator(inner_calc=EMT(), variance_threshold=1e-4)
        d_atoms = MinModeAtoms(atoms, DimerControl(...))
        MinModeTranslate(d_atoms).run(fmax=0.01)

    Parameters
    ----------
    inner_calc : ase.calculators.calculator.Calculator
        The expensive calculator to accelerate.
    variance_threshold : float
        Maximum acceptable GP variance.  If the predicted variance
        exceeds this, the inner calculator is called instead.
    max_training_points : int
        Maximum number of training points to keep in the GP model.
    gpr_params : dict, optional
        Parameters for the GP model.  Defaults to
        :func:`~gpridge.default_gpr_parameters`.
    retrain_interval : int
        Retrain hyperparameters every N inner calculator calls.
    """

    # ASE Calculator protocol
    implemented_properties = ["energy", "forces"]
    name = "GPRCalculator"

    def __init__(
        self,
        inner_calc,
        variance_threshold=1e-4,
        max_training_points=100,
        gpr_params=None,
        retrain_interval=5,
        # ---- Layered-chain knobs (mirror of gprd / gprn CLI) ------
        # Strings to keep the API conda-packageable without forcing
        # the user to import the underlying enum; mapped to the
        # bound enum at GP construct time.
        uncertainty_mode="map",  # map | bma | laplace | laplace-slice | eb | svgd
        use_psis_laplace=False,  # only honoured for laplace-slice
        use_psis_deterministic=True,  # axial-grid sampler (np-reproducible)
        use_delta_method=False,  # analytical INLA-Delta variance
        rff_features=0,  # 0 = off; >0 fixed count; "auto" selects the count
        rff_force_tol_fraction=0.0,  # 0 derives the automatic force tolerance
        hyperparameter_mode="scg",  # scg | inla
    ):
        if _CALC_BASE is not object:
            # Real ASE base class -- super().__init__() resolves the
            # _deprecated sentinel through MRO.
            super().__init__()
        else:
            # No ASE installed: hand-initialise the attributes ASE
            # would, so downstream ASE-aware code that imports later
            # finds a sensible state.
            self.results = {}
            self.atoms = None
            self.parameters = {}

        self.inner_calc = inner_calc
        self.variance_threshold = variance_threshold
        self.max_training_points = max_training_points
        self.retrain_interval = retrain_interval

        # Layered-chain config; resolved against the bound enums in
        # _train_gpr (after the GP object is constructed).
        self.uncertainty_mode = uncertainty_mode
        self.use_psis_laplace = use_psis_laplace
        self.use_psis_deterministic = use_psis_deterministic
        self.use_delta_method = use_delta_method
        if isinstance(rff_features, bool):
            raise ValueError("rff_features must be a non-negative int or 'auto'")
        if isinstance(rff_features, str):
            if rff_features != "auto":
                raise ValueError("rff_features must be a non-negative int or 'auto'")
            self.rff_features = -1
        else:
            self.rff_features = int(rff_features)
            if self.rff_features < 0:
                raise ValueError(
                    f"rff_features must be >= 0 or 'auto', got {rff_features}"
                )
        self.rff_force_tol_fraction = float(rff_force_tol_fraction)
        if not 0.0 <= self.rff_force_tol_fraction < 1.0:
            raise ValueError(
                "rff_force_tol_fraction must be in [0, 1), "
                f"got {rff_force_tol_fraction}"
            )
        self.hyperparameter_mode = hyperparameter_mode

        from gpridge._api import default_gpr_parameters

        self.gpr_params = gpr_params or default_gpr_parameters()

        # Training data
        self._positions_history = []
        self._energies_history = []
        self._forces_history = []
        self._inner_calls = 0
        self._gpr_calls = 0
        self._gpr_model = None
        self._atoms_config = None
        self._is_trained = False
        self._rgpot_wrapper = None

    @classmethod
    def from_rgpot(cls, pot, **kwargs):
        """Build a GPRCalculator whose inner PES is an rgpot PotentialBase
        or rgpot-style callable.

        ``pot`` is passed to :func:`gpridge.from_rgpot` /
        ``PotentialWrapper.from_rgpot``. Evaluations use that wrapper
        instead of an ASE calculator.
        """
        from gpridge._api import from_rgpot
        from gpridge._core import PotentialWrapper

        inst = cls(inner_calc=pot, **kwargs)
        inst._rgpot_wrapper = (
            pot if isinstance(pot, PotentialWrapper) else from_rgpot(pot)
        )
        return inst

    @property
    def total_inner_calls(self):
        """Number of inner-calculator evaluations."""
        return self._inner_calls

    @property
    def total_gpr_calls(self):
        """Number of GP surrogate evaluations."""
        return self._gpr_calls

    def calculate(self, atoms=None, properties=None, system_changes=None):
        """Compute energy and forces, using GP when confident.

        Parameters
        ----------
        atoms : ase.Atoms
            Atoms object to evaluate.
        properties : list of str
            Properties to compute (ignored, always computes energy+forces).
        system_changes : list of str
            What changed since last call (ignored).
        """
        if properties is None:
            properties = self.implemented_properties

        if atoms is None:
            raise ValueError("atoms argument is required")

        positions = atoms.get_positions().copy()

        # Try GP prediction if trained
        if self._is_trained:
            energy, forces, variance = self._predict_gpr(positions, atoms)
            if variance < self.variance_threshold:
                self._gpr_calls += 1
                self.results = {
                    "energy": energy,
                    "forces": forces,
                }
                return

        # Fall back to inner calculator
        self._evaluate_inner(atoms)
        self._store_observation(positions, atoms)

        # Retrain periodically
        if self._inner_calls % self.retrain_interval == 0 and self._inner_calls > 0:
            self._train_gpr(atoms)

    def _evaluate_inner(self, atoms):
        """Call the inner calculator and store results."""
        if self._rgpot_wrapper is not None:
            positions = np.asarray(atoms.get_positions(), dtype=np.float64)
            atomic_nrs = np.asarray(atoms.get_atomic_numbers(), dtype=np.int32)
            cell = np.array(
                np.asarray(atoms.get_cell(), dtype=np.float64).reshape(3, 3),
                dtype=np.float64,
                copy=True,
            )
            if not np.all(np.isfinite(cell)):
                raise ValueError("cell contains a non-finite component")
            pbc = np.asarray(atoms.get_pbc(), dtype=bool).reshape(-1)
            if pbc.shape != (3,):
                raise ValueError("get_pbc() must return three flags")
            # Zero row = open axis. pbc False zeros a container vector.
            periodic = pbc & np.any(cell != 0.0, axis=1)
            cell[~periodic] = 0.0
            energy, forces = self._rgpot_wrapper.force(positions, atomic_nrs, cell)
            self._inner_calls += 1
            self.results = {
                "energy": float(energy),
                "forces": np.asarray(forces, dtype=np.float64),
            }
            return

        # ASE applies constraints when the caller reads energy or forces from Atoms.
        energy = self.inner_calc.get_potential_energy(atoms)
        forces = self.inner_calc.get_forces(atoms).copy()
        self._inner_calls += 1
        self.results = {"energy": energy, "forces": forces}

    def _store_observation(self, positions, atoms):
        """Add current evaluation to training history."""
        self._positions_history.append(positions.flatten())
        self._energies_history.append(self.results["energy"])
        self._forces_history.append(-self.results["forces"].flatten())

        # Trim to max training points
        if len(self._positions_history) > self.max_training_points:
            self._positions_history.pop(0)
            self._energies_history.pop(0)
            self._forces_history.pop(0)

    def _train_gpr(self, atoms):
        """Train/retrain the GP model on accumulated observations."""
        from gpridge._core import (
            GaussianProcessRegression,
            Observation,
        )
        from gpridge._adapters import _initialize_ase_config, atoms_config_from_ase

        n_obs = len(self._positions_history)

        obs = Observation()
        obs.R = np.array(self._positions_history, dtype=np.float64)
        obs.E = np.array(self._energies_history, dtype=np.float64).reshape(n_obs, 1)
        obs.G = np.array(self._forces_history, dtype=np.float64)

        self._atoms_config = atoms_config_from_ase(atoms)

        _initialize_ase_config(
            self._atoms_config,
            np.atleast_2d(np.asarray(self._positions_history[0], dtype=np.float64)),
            float(self.gpr_params.get("actdist_fro", -1.0)),
        )

        self._gpr_model = GaussianProcessRegression()
        self._gpr_model.initialize(self.gpr_params, self._atoms_config)
        self._gpr_model.set_hyperparameters(obs, self._atoms_config)
        self._apply_layered_chain(self._gpr_model)
        self._gpr_model.optimize(obs)
        self._is_trained = True

    def _apply_layered_chain(self, gp):
        """Apply the layered-chain CLI-mirror knobs to a GP model.

        Centralised here so all training paths agree on the configuration
        order. Resolves the user-facing string labels against the bound enum
        values from gpridge._core.
        """
        from gpridge._core import (
            HyperparameterOptimizationMode,
            UncertaintyMode,
        )

        mode_map = {
            "map": UncertaintyMode.MAP,
            "bma": UncertaintyMode.BMA,
            "laplace": UncertaintyMode.LAPLACE,
            "laplace-slice": UncertaintyMode.LAPLACE_SLICE,
            "laplace_slice": UncertaintyMode.LAPLACE_SLICE,
            "eb": UncertaintyMode.EB,
            "svgd": UncertaintyMode.SVGD,
        }
        if self.uncertainty_mode not in mode_map:
            raise ValueError(
                f"unknown uncertainty_mode {self.uncertainty_mode!r}; "
                f"valid: {sorted(mode_map)}"
            )
        gp.set_uncertainty_mode(mode_map[self.uncertainty_mode])

        # A fixed random-feature count is the Laplace-slice predict path.
        # Automatic selection is mode-agnostic. 0 disables.
        gp.set_use_psis_laplace(bool(self.use_psis_laplace))
        gp.set_use_psis_deterministic_grid(bool(self.use_psis_deterministic))
        gp.set_use_delta_method(bool(self.use_delta_method))
        if self.rff_features < 0:
            gp.enable_rff_feature_selection(self.rff_force_tol_fraction)
        else:
            gp.set_rff_features_requested(self.rff_features)

        hopt_map = {
            "scg": HyperparameterOptimizationMode.SCG,
            "inla": HyperparameterOptimizationMode.INLA,
        }
        if self.hyperparameter_mode not in hopt_map:
            raise ValueError(
                f"unknown hyperparameter_mode {self.hyperparameter_mode!r}; "
                f"valid: {sorted(hopt_map)}"
            )
        gp.set_hyperparameter_optimization_mode(hopt_map[self.hyperparameter_mode])

    def _predict_gpr(self, positions, atoms):
        """Get GP prediction for given positions.

        Returns (energy, forces, max_variance).
        """
        from gpridge._core import Observation

        n_coords = positions.size

        # Get predictions
        pred = Observation()
        pred.R = positions.flatten().reshape(1, n_coords).astype(np.float64)
        pred.E = np.zeros((1, 1), dtype=np.float64)
        pred.G = np.zeros((1, n_coords), dtype=np.float64)
        if hasattr(self._gpr_model, "_predict_mean_observation"):
            self._gpr_model._predict_mean_observation(pred)
        else:
            self._gpr_model.calculate_potential(pred)

        energy = float(pred.E[0, 0])
        forces = -pred.G[0, :].reshape(-1, 3).copy()

        # Get variance (separate Observation -- calculate_variance overwrites E and G)
        var_obs = Observation()
        var_obs.R = positions.flatten().reshape(1, n_coords).astype(np.float64)
        var_obs.E = np.zeros((1, 1), dtype=np.float64)
        var_obs.G = np.zeros((1, n_coords), dtype=np.float64)
        if hasattr(self._gpr_model, "_predict_variance_observation"):
            self._gpr_model._predict_variance_observation(var_obs)
        else:
            self._gpr_model.calculate_variance(var_obs)

        max_var = float(np.max(np.abs(var_obs.E)))

        return energy, forces, max_var
