# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

# Type stubs for the nanobind-bound _core module. Hand-curated to cover
# the public surface; the underlying C++ classes ship richer
# functionality, but only the symbols listed here are part of the
# stable Python API.

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import Enum, IntEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

# ---------- Enums ----------------------------------------------------

class DistanceMetricType(Enum):
    MAX_1D_LOG = 0
    RMSD = 1
    EMD = 2

class FrozenAndMovingAtoms(IntEnum):
    MOVING_ATOM = 0
    FROZEN_ATOM = 1

class DebugLevels(IntEnum):
    DEBUG_L0 = 0
    DEBUG_L1 = 1
    DEBUG_L2 = 2
    DEBUG_L3 = 3

class OptimizationAlgorithms(IntEnum):
    SCG_opt = 0
    INLA_opt = 1

class UncertaintyMode(IntEnum):
    MAP = 0
    LAPLACE = 2
    LAPLACE_SLICE = 5
    EB = 3
    BMA = 1
    SVGD = 4

class HyperparameterOptimizationMode(IntEnum):
    SCG = 0
    INLA = 1
    MAP_LBFGS = 2

class HyperparameterObjectiveMode(IntEnum):
    NLML = 0
    LOO = 1
    LOCAL_LOO = 2

class GPModelProfile(IntEnum):
    CHEMGP = 0
    GPRD_ZBL = 1
    EXTENDED = 2

class LinalgMode(IntEnum):
    REPRODUCIBLE = 0
    LIBRARY = 1

class NEBMode(IntEnum):
    Standard = 0
    AIE = 1
    OIE = 2
    GP_AIE = 3
    GP_OIE = 4
    GP_LOCAL = 5

class VibrationalStencil(IntEnum):
    """Coordinates a true-oracle Hessian stencil displaces."""

    Full = 0
    Vibrational = 1

class ConvergenceNorm(IntEnum):
    L2 = 0
    LINF = 1
    MAX_FORCE_ON_ATOM = 2

class AcquisitionType(IntEnum):
    MaxForce = 1
    MaxVariance = 0
    UCB = 2
    ThompsonSampling = 3
    IMSPE = 4
    ExpectedImprovement = 5
    PriorityCascade = 6
    TPE = 7
    PSBAX = 8

class BQMeasure(IntEnum):
    LebesgueBox: int
    UniformBox: int
    Gaussian: int

class BQBasis(IntEnum):
    FollowConfig = -1
    None_: int
    Constant: int
    Affine: int

class BQKernel(IntEnum):
    SE = 0
    Matern32Product = 1
    Matern52Product = 2
    Matern32Isotropic = 3
    Matern52Isotropic = 4

class BQHyperMode(IntEnum):
    Fixed = 0
    ML = 1
    MAP = 2
    TPMarginal = 3
    Marginalized = 4

class BQConfig:
    dimension: int
    kernel: BQKernel
    ard: int
    hyper_mode: BQHyperMode
    magn_sigma2: float
    lengthscale: float
    extra_sigma2: float
    optimize_extra_sigma2: int
    jitter_sigma2: float
    kappa_max: float
    use_prior_mean: int
    ls_prior_mu: float
    ls_prior_s2: float
    ls_prior_nu: float
    tp_hyperprior_a: float
    tp_hyperprior_b: float
    quad_nodes: int
    gl_max_panels: int
    max_iter: int
    tol_func: float
    tol_sol: float
    report_level: int
    interpolate_candidate_noise: int
    def __init__(self) -> None: ...

class BQIntegralReport:
    mean: float
    variance: float
    std_dev: float
    prior_integral_variance: float
    explained_variance: float
    mean_shift_variance: float
    aleatoric_variance: float
    epistemic_variance: float
    hyperparameter_variance: float
    loo_calibration_scale: float
    tp_variance_scale: float
    condition_number: float
    effective_nugget: float
    quadrature_models: int

class BQUncertainty:
    mean: float
    variance: float
    gp_variance: float
    observation_noise_variance: float
    hyperparameter_variance: float
    numerical_abs_tolerance: float
    loo_predictive_scale: float
    variance_model: float
    measure_mass: float
    quadrature_models: int

class BayesianQuadrature:
    def __init__(self, config: BQConfig = ...) -> None: ...
    def reset(self, config: BQConfig) -> None: ...
    dimension: int
    n_observations: int
    n_lengthscales: int
    lengthscales: list[float]
    magn_sigma2: float
    extra_sigma2: float
    def train(self, x: NDArray[np.float64], y: NDArray[np.float64],
              noise_var: NDArray[np.float64]) -> None: ...
    def train_bounded(self, x: NDArray[np.float64], y: NDArray[np.float64],
                      noise_var: NDArray[np.float64], lower: NDArray[np.float64],
                      upper: NDArray[np.float64]) -> None: ...
    def append(self, x: NDArray[np.float64], y: NDArray[np.float64],
               noise_var: NDArray[np.float64], refit: bool = False) -> None: ...
    def fit_hyperparameters(self, mode: BQHyperMode) -> dict[str, Any]: ...
    def predict(self, x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def kernel_mean(self, lower: NDArray[np.float64], upper: NDArray[np.float64],
                    x: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def kernel_double_integral(self, lower: NDArray[np.float64], upper: NDArray[np.float64]) -> float: ...
    def integrate(self, lower: NDArray[np.float64], upper: NDArray[np.float64]) -> tuple[float, float]: ...
    def integrate_measure(self, kind: BQMeasure, lower: NDArray[np.float64], upper: NDArray[np.float64], mean: NDArray[np.float64], covariance: NDArray[np.float64]) -> tuple[float, float, float]: ...
    def integrate_uncertainty(self, kind: BQMeasure, lower: NDArray[np.float64], upper: NDArray[np.float64], mean: NDArray[np.float64], covariance: NDArray[np.float64]) -> BQUncertainty: ...
    def set_basis(self, basis: BQBasis) -> None: ...
    @property
    def basis(self) -> BQBasis: ...
    def integrate_report(self, lower: NDArray[np.float64], upper: NDArray[np.float64]) -> BQIntegralReport: ...
    def integrate_cumulative(self, lower: NDArray[np.float64], upper_limits: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def sample_cumulative(self, lower: NDArray[np.float64], upper_limits: NDArray[np.float64],
                          n_draws: int, seed: int = 0) -> NDArray[np.float64]: ...
    def candidate_variance_reduction(self, lower: NDArray[np.float64], upper: NDArray[np.float64],
                                     candidates: NDArray[np.float64], noise_var: NDArray[np.float64] | None = None) -> NDArray[np.float64]: ...
    def select_batch_candidates(self, lower: NDArray[np.float64], upper: NDArray[np.float64],
                                candidates: NDArray[np.float64], noise_var: NDArray[np.float64] | None,
                                batch_size: int) -> tuple[list[int], list[float]]: ...
    def calibrate_loo(self, nominal_probability: float) -> dict[str, Any]: ...
    def calibrate_loo_scores(self, nominal_probability: float) -> tuple[float, list[float]]: ...

class FESConfig:
    struct_size: int
    kernel: BQKernel
    ard: int
    def __init__(self) -> None: ...

class FESRateConfig:
    struct_size: int
    posterior_samples: int
    seed: int
    beta: float
    credible_mass: float
    saddle_tolerance: float
    def __init__(self) -> None: ...

class FESRateReport:
    struct_size: int
    barrier_mean: float
    barrier_std: float
    barrier_lower: float
    barrier_upper: float
    prefactor_mean: float
    prefactor_std: float
    rate_mean: float
    rate_std: float
    rate_lower: float
    rate_upper: float
    samples_requested: int
    samples_accepted: int
    saddle_gradient_norm: float

def fes_noise_from_weights(weights: NDArray[np.float64], reference_variance: float,
                           min_relative_weight: float) -> NDArray[np.float64]: ...

class FreeEnergySurrogate:
    def __init__(self, dimension: int, config: FESConfig = ..., *,
                 sigma2: float | None = None, jitter_sigma2: float | None = None,
                 magn_sigma2: float | None = None, max_iter: int | None = None,
                 tol_func: float | None = None, tol_sol: float | None = None,
                 report_level: int | None = None,
                 grad_noise_var: NDArray[np.float64] | None = None) -> None: ...
    @property
    def dimension(self) -> int: ...
    @property
    def n_observations(self) -> int: ...
    def train(self, s: NDArray[np.float64], F: NDArray[np.float64],
              F_noise_var: NDArray[np.float64] | None = None,
              grad_F: NDArray[np.float64] | None = None,
              grad_noise_var: NDArray[np.float64] | None = None,
              grad_present: NDArray[np.uint8] | None = None) -> None: ...
    def predict(self, s: NDArray[np.float64], with_gradient: bool = False,
                with_variance: bool = False) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None]: ...
    def rate_path(self, path: NDArray[np.float64], reactant_index: int,
                  product_index: int, diffusion: NDArray[np.float64],
                  config: FESRateConfig) -> FESRateReport: ...

class BandEngineKind(IntEnum):
    """Inner-band stepper.

    Production default is RgLbfgs when rgmin is linked, else
    InternalLbfgs. RgFire is rgmin FIRE2. Rgsaddle is dest
    rgsaddle when rgsaddle_library loads.
    """

    InternalLbfgs = 0
    RgLbfgs = 1
    RgFire = 2
    Rgsaddle = 3

# ---------- NEB path steps (nanobind; pyeonclient-style) ------------

class Image:
    """One image in a NEB path: positions, energy, gradient."""

    positions: NDArray[np.float64]
    energy: float
    gradient: NDArray[np.float64]
    is_endpoint: bool
    is_climbing: bool
    evaluated: bool
    posterior_variance: float

    def __init__(self) -> None: ...

class NEBPath:
    """NEB chain of images. Step surface: init path, forces, CI, reparam."""

    def __init__(
        self,
        initial: NDArray[np.float64],
        final_state: NDArray[np.float64],
        n_images: int,
        spring_constant: float = 0.1,
    ) -> None: ...
    # overload: from explicit image_positions matrix
    # def __init__(self, image_positions: NDArray[np.float64], spring_constant: float = 0.1) -> None: ...
    def num_images(self) -> int: ...
    def num_intermediate(self) -> int: ...
    def image(self, i: int) -> Image:
        """Image ``i`` of the chain, with the reactant as 0.

        Raises ``IndexError`` unless ``0 <= i < num_images()``."""
        ...
    def initialize_idpp(self, n_atoms: int, collective: bool = False) -> None: ...
    def initialize_sidpp(self, n_atoms: int, alpha: float = 0.33) -> None: ...
    def initialize_sidpp_geodesic(self, n_atoms: int, alpha: float = 0.33) -> None: ...
    def compute_neb_forces(self) -> None: ...
    def enable_climbing_image(self) -> None: ...
    def highest_energy_image_index(self) -> int: ...
    def highest_energy_image_index_preferring(self, preferred: int) -> int: ...
    def neb_force(self, i: int) -> NDArray[np.float64]: ...
    def tangent_at(self, i: int) -> NDArray[np.float64]: ...
    def intermediate_positions(self) -> NDArray[np.float64]: ...
    def set_from_observation(
        self, obs: "Observation", start_image: int = 1
    ) -> None: ...
    def set_spring_bounds(self, k_max: float, k_min: float) -> None: ...
    def set_geometric_spring(self, on: bool) -> None: ...
    def geometric_spring(self) -> bool: ...
    def max_spacing_deviation(self) -> float: ...
    def reparametrize_by_arc_length(self) -> float: ...
    def reparametrize_by_arc_length_keeping_image(self, anchor_index: int) -> float: ...
    def positions_matrix(self) -> NDArray[np.float64]: ...

def neb_linear_path(
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_intermediate: int,
    spring_constant: float = 0.1,
) -> NDArray[np.float64]:
    """Linear path matrix (n_intermediate+2, 3*n_atoms)."""
    ...

def neb_idpp_path(
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_intermediate: int,
    n_atoms: int,
    max_iter: int = 200,
    force_tol: float = 0.01,
    step_size: float = 0.1,
) -> NDArray[np.float64]:
    """Per-image IDPP full path matrix."""
    ...

def neb_idpp_collective_path(
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_intermediate: int,
    n_atoms: int,
    spring_constant: float = 0.1,
    max_iter: int = 500,
    force_tol: float = 0.01,
    step_size: float = 0.05,
) -> NDArray[np.float64]:
    """Collective IDPP full path matrix."""
    ...

def neb_sidpp_path(
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_intermediate: int,
    n_atoms: int,
    spring_constant: float = 0.1,
    alpha: float = 0.33,
    relax_steps: int = 100,
    max_iter: int = 500,
    force_tol: float = 0.01,
    step_size: float = 0.05,
) -> NDArray[np.float64]:
    """Sequential IDPP full path matrix."""
    ...

def neb_sidpp_geodesic_path(
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_intermediate: int,
    n_atoms: int,
    spring_constant: float = 0.1,
    alpha: float = 0.33,
    relax_steps: int = 100,
    max_iter: int = 500,
    force_tol: float = 0.01,
    step_size: float = 0.05,
) -> NDArray[np.float64]:
    """Geodesic-SIDPP full path matrix."""
    ...

# ---------- Containers ----------------------------------------------

class Observation:
    """Container for observation data: coordinates (R), energies (E), gradients (G).

    Each field is a row-major Eigen matrix mapped to/from numpy:
      R: (N_obs, 3*N_atoms) -- atomic coordinates
      E: (N_obs, 1)         -- potential energies
      G: (N_obs, 3*N_atoms) -- energy gradients
    """

    R: NDArray[np.float64]
    E: NDArray[np.float64]
    G: NDArray[np.float64]

    def __init__(self) -> None: ...
    def clear(self) -> None: ...

class AtomsConfiguration:
    """Atomic configuration: positions, frozen flags, IDs, atomic numbers."""

    positions: NDArray[np.float64]
    is_frozen: NDArray[np.uint8]
    id: NDArray[np.uint32]
    atomic_nrs: NDArray[np.int32]
    atomic_masses: NDArray[np.float64]
    evict_frozen: bool
    nn_frozen: int
    nn_auto: bool

    def __init__(self) -> None: ...
    def clear(self) -> None: ...
    def count_moving_atoms(self) -> int: ...
    def n_pairtypes(self) -> int: ...

# ---------- Priors ---------------------------------------------------

class PriorBase:
    def __init__(self) -> None: ...
    def calculate_log_prior(self, x: NDArray[np.float64]) -> float: ...
    def calculate_log_prior_gradient(
        self, x: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...
    mu: float
    s2: float
    nu: float

class PriorGaussian(PriorBase): ...
class PriorLogNormal(PriorBase): ...
class PriorT(PriorBase): ...
class PriorSqrtt(PriorBase): ...
class PriorUnif(PriorBase): ...
class PriorLogUnif(PriorBase): ...

# ---------- Potential plumbing --------------------------------------

# fn(positions [N,3], atomic_numbers [N], forces [N,3] writable,
#    box [3,3]) -> energy. Forces are written in place into the third
# argument; the return value is the total energy.
ForceFn = Callable[
    [
        NDArray[np.float64],
        NDArray[np.int32],
        NDArray[np.float64],
        NDArray[np.float64],
    ],
    float,
]
"""Force callback. It writes forces in place into the third argument and
returns the total energy."""

# rgpot-style callable: (positions [N,3], atomic_numbers [N], cell [3,3])
# -> (energy, forces) or 3-tuple or 4-tuple with noise RMS channels.
RgPotFn = Callable[
    [NDArray[np.float64], NDArray[np.int32], NDArray[np.float64]],
    tuple[float, NDArray[np.float64]]
    | tuple[float, NDArray[np.float64], float]
    | tuple[float, NDArray[np.float64], float, float],
]
"""rgpot-style callable returning (energy, forces), optionally followed by
one or two noise RMS channels."""

class PotentialWrapper:
    """Plug-in oracle wrapper.

    Construct from a write-in-place callable, or from an rgpot
    PotentialBase / rgpot-style callable via :meth:`from_rgpot`.
    """

    def __init__(self, fn: ForceFn) -> None: ...
    @staticmethod
    def from_rgpot(pot: RgPotFn | Any) -> PotentialWrapper:
        """Wrap an rgpot ``PotentialBase`` or an rgpot-style callable."""
    def force(
        self,
        positions: NDArray[np.float64],
        atomic_numbers: NDArray[np.int32],
        box: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]: ...
    def force_with_uncertainty(
        self,
        positions: NDArray[np.float64],
        atomic_numbers: NDArray[np.int32],
        box: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64], float, float]: ...

class NoiseFloorReport:
    """Condition-floored noise and certificate gap of a trained model."""

    sigma2_requested: float
    sigma2_floored: float
    certificate_gap: float
    sigma2_interval: float
    floor_active: bool
    certified: bool

class RgpotGPSurface:
    """Trained GPRidge posterior mean implementing rgpot::PotentialBase."""

    def __init__(self, model: GaussianProcessRegression) -> None: ...
    def _reset_model(self, model: GaussianProcessRegression) -> None: ...
    def __call__(
        self,
        positions: NDArray[np.float64],
        atomic_numbers: NDArray[np.int32],
        box: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64], float]: ...
    def evaluate(
        self,
        positions: NDArray[np.float64],
        atomic_numbers: NDArray[np.int32],
        box: NDArray[np.float64],
    ) -> dict[str, Any]: ...
    def surface_epoch(self) -> int: ...

class RFFFeatureSelection:
    """Stored report from automatic random-feature selection."""

    accepted: bool
    deferred: bool
    features: int
    start_features: int
    limit_features: int
    fit_geometries: int
    holdout_geometries: int
    full_geometries: int
    cartesian_dimension: int
    joint_rows: int
    force_tol_fraction: float
    force_convergence_tolerance: float
    energy_tolerance: float
    force_tolerance: float
    energy_noise: float
    gradient_noise: float
    max_energy_error: float
    max_force_error: float
    max_energy_oracle_error: float
    max_force_oracle_error: float
    exact_energy_oracle_error: float
    exact_force_oracle_error: float
    exact_gram_bytes: int
    memory_cap_bytes: int
    full_gram_bytes: int
    status: str
    detail: str

# ---------- Core models ---------------------------------------------

class ARDSearchResult:
    best_lengthscales: list[float]
    best_noise: float
    best_likelihood: float
    best_prefactor: float
    total_evaluations: int
    def valid(self) -> bool: ...

def pair_distance_matrix(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    atoms_config: AtomsConfiguration,
    lengthscales: NDArray[np.float64],
) -> NDArray[np.float64]: ...

class ARDGridSearch:
    def __init__(
        self,
        n_ls_per_dim: int = 10,
        n_noise: int = 20,
        n_refine: int = 1,
        log_ls_min: float = -3.0,
        log_ls_max: float = 1.0,
        log_noise_min: float = -10.0,
        log_noise_max: float = 2.0,
    ) -> None: ...
    def search(
        self,
        targets: NDArray[np.float64],
        kernel_builder: Callable[[Sequence[float], float], NDArray[np.float64]],
        n_pairtypes: int,
    ) -> ARDSearchResult: ...

class BMAPrediction:
    mean: NDArray[np.float64]
    variance: NDArray[np.float64]
    n_models: int

class BayesianModelAveraging:
    def __init__(self) -> None: ...
    def set_grid(
        self,
        log_ls_min: float,
        log_ls_max: float,
        n_ls: int,
        log_noise_min: float,
        log_noise_max: float,
        n_noise: int,
    ) -> None: ...
    def fit(
        self,
        targets: NDArray[np.float64],
        kernel_builder: Callable[
            [float, float],
            tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
        ],
        use_tp: bool = False,
        tp_a: float = 1e-20,
        tp_b: float = 1e-20,
    ) -> None: ...
    def predict(
        self,
        targets: NDArray[np.float64],
        kernel_builder: Callable[
            [float, float],
            tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
        ],
    ) -> BMAPrediction: ...
    def total_models(self) -> int: ...
    def weights(self) -> list[float]: ...

# ---------- Posterior derivatives and harmonic prefactors ----------

class EnergyUnit(IntEnum):
    """Energy unit tag of a model's training data (no conversion)."""

    NATIVE = 0
    EV = 1
    HARTREE = 2
    KCAL_PER_MOL = 3
    KJ_PER_MOL = 4

class LengthUnit(IntEnum):
    """Length unit tag of a model's training data (no conversion)."""

    NATIVE = 0
    ANGSTROM = 1
    BOHR = 2
    NANOMETER = 3

class DerivativeStatus(Enum):
    OK = 0
    INVALID_ARGUMENT = 1
    NOT_TRAINED = 2
    UNSUPPORTED = 3
    OUT_OF_SUPPORT = 4

class DerivativeOptions:
    """Options of the batched posterior-derivative primitives."""

    struct_size: int
    energy_unit: EnergyUnit
    length_unit: LengthUnit
    project_rigid: bool
    max_energy_std: float
    variance_step: float
    def __init__(self) -> None: ...

class DerivativeReport:
    """Report of a posterior-derivative call. Variances are probabilistic
    estimates, never certificates."""

    struct_size: int
    status: DerivativeStatus
    message: str
    energy_unit: EnergyUnit
    length_unit: LengthUnit
    n_points: int
    projected: bool
    max_energy_std: float
    max_energy_std_point: int
    max_translation_residual: float
    max_rotation_residual: float
    factor_appended: int
    def ok(self) -> bool: ...

class HtstMode(IntEnum):
    REFINED = 0
    MEASURED = 1
    SURROGATE = 2

class HtstKind(IntEnum):
    MINIMUM = 0
    SADDLE = 1

class HtstStatus(IntEnum):
    OK = 0
    NOT_CONVERGED = 1
    WRONG_INDEX = 2
    UNAVAILABLE = 3

class HtstSource(IntEnum):
    REFINED = 0
    MEASURED = 1
    STENCIL = 2
    SURROGATE = 3
    CONDITIONED = 4

class HtstPoint(IntEnum):
    REACTANT = 0
    TRANSITION = 1
    PRODUCT = 2

class HtstOptions:
    """Harmonic prefactor options (gpr_htst_options_t)."""

    struct_size: int
    enabled: bool
    mode: HtstMode
    project_translation: bool
    project_rotation: bool
    max_measured: int
    omega_scale: float
    tolerance: float
    fd_step: float
    variance_step: float
    def __init__(self) -> None: ...

class HtstHalf:
    """One side of ln nu = ln_sum(minimum) - ln_sum(saddle)."""

    struct_size: int
    status: HtstStatus
    kind: HtstKind
    source: HtstSource
    n_coords: int
    n_projected: int
    n_modes: int
    n_negative: int
    oracle_calls: int
    n_measured: int
    converged: bool
    ln_sum: float
    ln_sum_std: float
    imaginary_frequency: float
    omega_scale: float
    frequencies: NDArray[np.float64]
    measured: list[int]
    message: str

HTST_OMEGA_EV_ANGSTROM_AMU: float

class GaussianProcessRegression:
    """Low-level GP regression class. Most users want gpr_optim.GaussianProcess
    instead, which wraps this with an ASE-friendly interface."""

    def __init__(self) -> None: ...
    def initialize(
        self, parameters: dict[str, Any], atoms_config: AtomsConfiguration
    ) -> None: ...
    def set_hyperparameters(
        self,
        observations: Observation,
        atoms_config: AtomsConfiguration,
        update_sexpat: bool = True,
        update_const: bool = True,
        update_prior: bool = True,
    ) -> None: ...
    def optimize(self, observations: Observation) -> None: ...
    def train_marginal_likelihood(
        self, observations: Observation
    ) -> dict[str, Any]: ...
    def append_fixed(
        self, observations: Observation, new_observations: Observation
    ) -> Observation: ...
    def calibrate_forces(
        self, held_out: Observation, nominal_probability: float
    ) -> dict[str, Any]: ...
    def calibrate_loo(self, nominal_probability: float) -> dict[str, Any]: ...
    def update(
        self,
        observations: Observation,
        new_observations: Observation,
        atoms_config: AtomsConfiguration,
    ) -> Observation: ...
    def calculate_potential(self, observation: Observation) -> None: ...
    def calculate_variance(self, observation: Observation) -> None: ...
    def _predict_mean_observation(self, observation: Observation) -> None: ...
    def _predict_variance_observation(self, observation: Observation) -> None: ...
    def predict(
        self, positions: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def predict_variance(
        self, positions: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def predict_full(
        self, positions: NDArray[np.float64]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]: ...
    def predict_batch(
        self,
        positions: NDArray[np.float64],
        with_variance: bool = True,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
    ]: ...
    def set_uncertainty_mode(self, mode: UncertaintyMode) -> None: ...
    def set_use_alpha_k_predict_mean(self, enabled: bool) -> None: ...
    def get_use_alpha_k_predict_mean(self) -> bool: ...
    def set_use_alpha_k_laplace_mean(self, enabled: bool) -> None: ...
    def get_use_alpha_k_laplace_mean(self) -> bool: ...
    def set_laplace_skip_scg_threshold(self, threshold: float) -> None: ...
    def get_laplace_skip_scg_threshold(self) -> float: ...
    def set_objective_stationarity_skip_auto(self, enabled: bool) -> None: ...
    def get_objective_stationarity_skip_auto(self) -> bool: ...
    def set_use_training_geometry_handle(self, enabled: bool) -> None: ...
    def get_use_training_geometry_handle(self) -> bool: ...
    def set_profile_predict_mean(self, enabled: bool) -> None: ...
    def get_profile_predict_mean(self) -> bool: ...
    def set_profile_energy_split(self, enabled: bool) -> None: ...
    def get_profile_energy_split(self) -> bool: ...
    def set_profile_gradient_split(self, enabled: bool) -> None: ...
    def get_profile_gradient_split(self) -> bool: ...
    def set_log_training_geometry(self, enabled: bool) -> None: ...
    def get_log_training_geometry(self) -> bool: ...
    def set_log_rank_block_cholesky(self, enabled: bool) -> None: ...
    def get_log_rank_block_cholesky(self) -> bool: ...
    def set_scalapack_block_size(self, block_size: int) -> None: ...
    def get_scalapack_block_size(self) -> int: ...
    def set_scalapack_nprow(self, nprow: int) -> None: ...
    def get_scalapack_nprow(self) -> int: ...
    def set_cutlass_plugin_path(self, path: str) -> None: ...
    def get_cutlass_plugin_path(self) -> str: ...
    def set_use_psis_laplace(self, enabled: bool) -> None: ...
    def set_use_psis_deterministic_grid(self, enabled: bool) -> None: ...
    def set_use_delta_method(self, enabled: bool) -> None: ...
    def set_delta_uh_min_diag(self, v: float) -> None: ...
    def set_delta_max_ratio(self, v: float) -> None: ...
    def set_hssvd_backend(self, enabled: bool) -> None: ...
    def get_hssvd_backend(self) -> bool: ...
    def set_disable_output_normalization(self, enabled: bool) -> None: ...
    def set_rff_features_requested(self, n_features: int) -> None: ...
    def enable_rff_feature_selection(self, force_tol_fraction: float = 0.0) -> None: ...
    def rff_feature_selection_auto(self) -> bool: ...
    def rff_feature_selection(self) -> RFFFeatureSelection: ...
    def set_hyperparameter_optimization_mode(
        self, mode: HyperparameterOptimizationMode
    ) -> None: ...
    def set_sigma2(
        self, sigma2: float, observations: Observation | None = None
    ) -> None: ...
    def get_sigma2(self) -> float: ...
    def n_lengthscales(self) -> int: ...
    def fit_iterations(self) -> int: ...
    def fit_restarts(self) -> int: ...
    def fit_stop_reason(self) -> str: ...
    def predict_hessian(
        self, positions: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...
    def predict_hessian_action(
        self,
        positions: NDArray[np.float64],
        direction: NDArray[np.float64],
    ) -> NDArray[np.float64]: ...
    def predict_energy_variance_interval(
        self, positions: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def noise_floor_report(self) -> NoiseFloorReport: ...
    def prediction_supported(
        self,
        positions: NDArray[np.float64],
        atoms_config: AtomsConfiguration,
        observations: Observation,
    ) -> bool: ...
    def prediction_factors(
        self, positions: NDArray[np.float64]
    ) -> tuple[
        float,
        float,
        float,
        NDArray[np.float64],
        NDArray[np.float64],
    ]: ...
    def get_jitter(self) -> float:
        """Configured numerical diagonal jitter variance."""
        ...
    def get_alpha(self) -> NDArray[np.float64]:
        """Owned copy of the posterior mean weights.

        Length is ``n_obs * (1 + n_coords)``. The array does not alias model
        storage. Raises ``NotTrainedError`` (a ``ValueError``) when the
        model has no weight vector.
        """
        ...
    def get_length_scales(self) -> list[float]:
        """Fitted Sexpat length scales, one per pair type."""
        ...
    def set_length_scales(self, length_scales: Sequence[float]) -> None:
        """Set the Sexpat length scales, one per pair type."""
        ...
    def get_magn_sigma2(self) -> float:
        """Fitted signal variance of the Sexpat kernel."""
        ...
    def set_magn_sigma2(self, magn_sigma2: float) -> None:
        """Seed the Sexpat signal variance."""
        ...
    def get_noise_sigma2(self) -> float:
        """Fitted likelihood noise variance."""
        ...
    def set_noise_sigma2(self, sigma2: float) -> None: ...
    def set_optimize_noise(self, enabled: bool) -> None:
        """Let the optimizer move the likelihood noise variance (NLML only)."""
        ...
    def get_hyperparameter_objective_mode(self) -> HyperparameterObjectiveMode: ...
    def set_hyperparameter_objective_mode(
        self, mode: HyperparameterObjectiveMode
    ) -> None:
        """Objective the hyperparameters are fitted on."""
        ...
    def set_model_profile(self, profile: GPModelProfile) -> None:
        """Apply a kernel/prior profile (chemgp, gprd_zbl, extended)."""
        ...
    def get_use_ff_prior_mean(self) -> bool: ...
    def set_use_ff_prior_mean(self, use: bool) -> None:
        """Subtract the Teng Morse force-field prior mean from the targets."""
        ...
    def set_use_zbl_prior_mean(self, use: bool) -> None:
        """Subtract the ZBL repulsive prior mean from the targets."""
        ...
    def set_use_ls_prior(self, use: bool) -> None:
        """Karvonen length-scale prior on the fit (gprn --ls-prior)."""
        ...
    def refresh_full_data_posterior_if_objective_stationary(
        self, observations: Observation
    ) -> tuple[bool, float]:
        """Stationarity check of the fitted objective on new data.

        Returns ``(held_or_stepped, shift_norm)``.
        """
        ...
    @property
    def failed_optimizer(self) -> bool: ...
    def get_num_potential_calls(self) -> int: ...
    def mean_hessian_batch(
        self,
        points: NDArray[np.float64],
        options: DerivativeOptions = ...,
        residuals: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, DerivativeReport]:
        """Exact posterior-mean Hessians (B, d, d) at the rows of points."""
        ...
    def mean_hessian_action_batch(
        self,
        points: NDArray[np.float64],
        vectors: NDArray[np.float64],
        options: DerivativeOptions = ...,
    ) -> tuple[NDArray[np.float64], DerivativeReport]:
        """Posterior-mean Hessian actions for vectors of shape (B, k, d)."""
        ...
    def hessian_bilinear_covariance(
        self,
        points: NDArray[np.float64],
        left: NDArray[np.float64],
        right: NDArray[np.float64],
        options: DerivativeOptions = ...,
    ) -> tuple[NDArray[np.float64], DerivativeReport]:
        """Posterior covariance of v_i^T H w_j per point (an estimate)."""
        ...
    def hessian_trace_variance(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64],
        options: DerivativeOptions = ...,
    ) -> tuple[NDArray[np.float64], DerivativeReport]:
        """Posterior variance of tr(A dH) per point (an estimate)."""
        ...
    def posterior_variance_batch(
        self, points: NDArray[np.float64], options: DerivativeOptions = ...
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], DerivativeReport]:
        """Posterior energy and gradient variance at the rows of points."""
        ...
    def condition_fixed(
        self,
        training: Observation,
        added: Observation,
        queries: NDArray[np.float64],
        options: DerivativeOptions = ...,
        hessian: NDArray[np.float64] | None = None,
        hvp: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        DerivativeReport,
    ]:
        """Condition on added at fixed hyperparameters, predict at queries."""
        ...

class StudentTProcessRegression(GaussianProcessRegression):
    """Student-t process variant with heavier-tailed observation noise."""
    def set_hyperprior_parameters(self, a: float, b: float) -> None: ...
    def get_hyperprior_a(self) -> float: ...
    def get_hyperprior_b(self) -> float: ...
    def get_tp_prefactor(self) -> float: ...

class GPNEBConfig:
    """Configuration for the low-level GP-NEB driver."""

    mode: NEBMode
    linalg_mode: LinalgMode
    conv_tol: float
    max_outer_iter: int
    band_refinement_max: int
    band_certificate_force_scale: float
    band_midpoint_certificate: bool
    ci_index_certificate: bool
    force_stop_certificate: bool
    vibrational_stencil: VibrationalStencil
    band_leak_bound: bool
    first_attempt_wall_seconds: float
    max_inner_iter: int
    inner_step_size: float
    spring_constant: float
    climbing_image: bool
    climbing_image_converged_only: bool
    ci_activation_tol: float
    ci_activation_factor: float
    unc_convergence: float
    restricted_variance_acquisition: bool
    use_relative_neighborhood_graph: bool
    n_atoms: int
    remove_molecular_rigid_motion: bool
    use_idpp: bool
    use_sidpp: bool
    sidpp_alpha: float
    use_geometric_spring: bool
    acquisition: AcquisitionType
    use_three_phase_picker: bool
    imspe_refit_skip_relative_tol: float
    ucb_kappa: float
    evals_per_iter: int
    use_triplet: bool
    seed: int
    verbose: bool
    has_initial_path: bool
    initial_path: NDArray[np.float64]
    uncertainty_mode: UncertaintyMode
    use_psis_laplace: bool
    use_psis_deterministic: bool
    use_delta_method: bool
    rff_features: int
    rff_force_tol_fraction: float
    disable_output_normalization: bool
    use_hssvd_solver: bool
    use_hssvd_objective_contractions: bool
    hssvd_dual_chop_tol: float
    hssvd_dual_randomized_sketch: int
    hssvd_dual_lapack_rrr: bool
    hssvd_local_active_set_size: int
    hssvd_local_posterior_active_set_size: int
    per_image_min_train: int
    per_image_knn: int
    scalapack_block_size: int
    scalapack_nprow: int
    theta_shift_skip_tol: float
    theta_shift_skip_auto: bool
    hyperparameter_mode: HyperparameterOptimizationMode
    hyperparameter_objective: HyperparameterObjectiveMode
    model_profile: GPModelProfile
    seed_full_chain: bool
    max_inner_iter_gp: int
    oie_fixed_point_measured_step: bool
    oie_fixed_point_reparam: bool
    oie_hook_reparam: bool
    lbfgs_max_move: float
    lbfgs_memory: int
    band_engine: BandEngineKind
    rgsaddle_library: str
    lbfgs_inverse_curvature: float
    lbfgs_finite_difference: float
    lbfgs_auto_scale: bool
    lbfgs_angle_reset: bool
    lbfgs_distance_reset: bool
    reparam_period: int
    reparam_tol: float
    inner_conv_tol: float
    gp_tol_divisor: float
    inner_unc_relative: float
    trust_metric: DistanceMetricType
    use_adaptive_trust: bool
    trust_radius: float
    trust_adaptive_A: float
    trust_adaptive_floor: float
    trust_t_min: float
    trust_delta_explore: float
    trust_half_life: int
    trust_ratio_at_limit: float
    scalefree_trust: bool
    scalefree_tau: float
    use_ls_prior: bool
    principled_nugget: bool
    kappa_max: float
    convergence_force_norm: ConvergenceNorm | None
    spring_constant_min: float
    cell: list[float]
    atomic_numbers: list[int]
    frozen_positions: NDArray[np.float64]
    frozen_atomic_numbers: list[int]
    moving_atoms: list[bool]
    gp_local_fraction: float
    gp_local_radius: float
    gp_local_window: int
    gp_local_trust: float
    gp_local_inner_max: int
    gp_local_refit_iters: int
    gp_local_inner_tol_factor: float
    gp_local_phase: bool
    gp_local_refit_every: int
    gp_local_noise: float
    gp_local_pair_cutoff: float
    gp_local_pair_spacing: float
    gp_local_far_trust: float
    gp_local_far_refresh: float
    gp_local_initial_sweep: bool
    gp_local_batch: int
    gp_local_batch_growth: int
    gp_local_batch_max: int
    gp_local_sweep_images: int
    gp_local_jacobi: bool
    gp_local_grow_radius: float
    gp_local_safeguard: bool
    gp_local_keep_memory: bool
    gp_local_residual: bool
    gp_local_pair_split: float
    gp_local_pair_tail_refresh: float
    gp_local_cycles: int
    gp_local_sweep: bool
    gp_setup: Callable[..., None] | None

    def __init__(self) -> None: ...

class OCINEBConfig:
    """Configuration for the low-level OCINEB dimer-burst phase."""

    use_mmf: bool
    rg_minmode_dimer: bool
    trigger_force: float
    trigger_factor: float
    max_steps: int
    alignment_cos_tol: float
    force_tolerance: float
    dimer_max_phases: int
    dimer_max_inner_iter: int
    dimer_max_rot_iter: int
    dimer_eval_image1: bool
    keep_force_improving_burst: bool
    initial_orient: NDArray[np.float64]
    perturb_along_tangent: float
    max_burst_displacement: float
    dimer_variance_tau_rel: float
    dimer_variance_tau_abs: float
    dimer_imspe_soft_threshold: float
    dimer_imspe_history_size: int

    def __init__(self) -> None: ...

class GPNEBStopReason(IntEnum):
    """Terminal stop reason recorded on GPNEBResult."""

    Unspecified = ...
    Converged = ...
    IterationBudget = ...
    WallClockLimit = ...

class GPNEBResult:
    """Result of a gp_neb run. The .path holds the converged image chain."""

    @property
    def converged(self) -> bool:
        """True when the band met the force criterion."""
        ...
    @property
    def stop_reason(self) -> GPNEBStopReason:
        """Terminal stop reason of the search."""
        ...
    @property
    def convergence_status(self) -> str:
        """``"force_tolerance"``, ``"model_noise_floor"`` or ``"not_converged"``."""
        ...
    @property
    def hssvd_factorizations(self) -> int:
        """Stable-basis factorizations performed by the band GP."""
        ...
    @property
    def cholesky_factorizations(self) -> int:
        """Dense Cholesky factorizations of that GP's training covariance."""
        ...
    @property
    def oracle_calls(self) -> int:
        """All oracle evaluations. They cover the endpoints, the initial design, the
        outer iterations and the validation, which includes the index
        certificate."""
        ...
    @property
    def oracle_calls_endpoints(self) -> int:
        """Evaluations that measured the two endpoints."""
        ...
    @property
    def oracle_calls_initial(self) -> int:
        """Evaluations of the initial design."""
        ...
    @property
    def oracle_calls_outer(self) -> int:
        """Evaluations made by the outer loop."""
        ...
    @property
    def oracle_calls_validation(self) -> int:
        """Evaluations of the post-convergence validation, including the index
        certificate."""
        ...
    @property
    def oracle_calls_to_convergence(self) -> int:
        """Oracle evaluations of the search. The index certificate is not included."""
        ...
    @property
    def certified(self) -> bool:
        """True when the band index certificate holds."""
        ...
    @property
    def index(self) -> int:
        """Negative-mode count of the band index certificate."""
        ...
    @property
    def n_certificate_calls(self) -> int:
        """True oracle evaluations the certificate spent. They are included in
        ``oracle_calls`` and not in ``oracle_calls_to_convergence``."""
        ...
    @property
    def index_checked(self) -> bool: ...
    @property
    def index_refused(self) -> bool: ...
    @property
    def index_continue(self) -> bool: ...
    @property
    def index_unresolved(self) -> int: ...
    @property
    def index_resolution(self) -> float: ...
    @property
    def index_gate_true_calls(self) -> int: ...
    @property
    def fixed_theta_refreshes(self) -> int: ...
    @property
    def returned_true_force(self) -> float: ...
    @property
    def force_stop_hand_off(self) -> bool: ...
    @property
    def force_stop_deferred(self) -> bool: ...
    @property
    def force_stop_inconclusive(self) -> bool: ...
    @property
    def force_stop_displacement(self) -> float: ...
    @property
    def force_stop_center_reused(self) -> bool: ...
    @property
    def force_stop_wall_s(self) -> float: ...
    @property
    def force_stop_negative_upper(self) -> float: ...
    @property
    def force_stop_positive_lower(self) -> float: ...
    @property
    def force_stop_negative_pair_upper(self) -> float: ...
    @property
    def force_stop_refinement_recorded(self) -> bool: ...
    @property
    def force_stop_refinement_higher_order(self) -> bool: ...
    @property
    def outer_iterations(self) -> int:
        """Outer iterations completed."""
        ...
    @property
    def max_energy_image(self) -> int:
        """Index of the highest-energy image, counting the reactant as 0."""
        ...
    @property
    def barrier_energy(self) -> float:
        """Highest image energy minus the reactant energy, in eV."""
        ...
    @property
    def reverse_barrier_energy(self) -> float: ...
    @property
    def ci_barrier_energy(self) -> float: ...
    @property
    def ci_reverse_barrier_energy(self) -> float: ...
    @property
    def max_force_history(self) -> list[float]:
        """Largest band force after each outer iteration, in eV/Angstrom."""
        ...
    @property
    def path(self) -> NEBPath | None:
        """The relaxed band, or ``None`` when the run produced no path."""
        ...
    def image_energies(self) -> NDArray[np.float64]:
        """Energy of every image in eV, endpoints included."""
        ...
    def image_positions(self, i: int) -> NDArray[np.float64]:
        """Flat positions of image ``i`` in Angstrom; the reactant is 0.

        Raises ``IndexError`` unless ``0 <= i < len(image_energies())``."""
        ...
    def prefactor(self, point: HtstPoint) -> HtstHalf:
        """The HTST half this search computed at ``point``.

        Raises ``UnsupportedError`` when this search did not compute that
        point. A later search does not replace it."""
        ...

class OCINEBResult:
    """Result of a run_ocineb run: NEB summary plus dimer accounting."""

    @property
    def neb_result(self) -> GPNEBResult:
        """The NEB result of the run."""
        ...
    @property
    def dimer_ran(self) -> bool:
        """True when a dimer burst ran."""
        ...
    @property
    def dimer_converged(self) -> bool:
        """True when the dimer reported convergence."""
        ...
    @property
    def dimer_oracle_calls(self) -> int:
        """Oracle evaluations spent in dimer bursts."""
        ...
    @property
    def mmf_bursts(self) -> int:
        """Number of minimum-mode-following bursts that ran."""
        ...
    @property
    def barrier_energy(self) -> float:
        """Barrier energy of the run in eV."""
        ...
    @property
    def ci_index_evaluated(self) -> bool: ...
    @property
    def refinements(self) -> int: ...
    @property
    def band_certificate_evaluated(self) -> bool: ...
    @property
    def band_certificate_holds(self) -> bool: ...
    @property
    def band_certificate_leak(self) -> float: ...
    @property
    def band_certificate_residual(self) -> float: ...
    @property
    def band_midpoint_evaluated(self) -> bool: ...
    @property
    def band_midpoint_holds(self) -> bool: ...
    @property
    def band_midpoint_excess(self) -> float: ...
    @property
    def band_midpoint_segment(self) -> int: ...
    @property
    def ci_index_certified(self) -> bool: ...
    @property
    def ci_index_attempts(self) -> int: ...
    @property
    def ci_index_oracle_calls(self) -> int: ...
    @property
    def ci_index_curvature1(self) -> float: ...
    @property
    def ci_index_curvature2(self) -> float: ...
    @property
    def ci_index_verified(self) -> bool: ...
    @property
    def ci_index_residual1(self) -> float: ...
    @property
    def ci_index_residual2(self) -> float: ...

class PeriodicBandDefaults:
    """Defaults of the periodic local band, shared with the C API."""

    n_images: int
    fmax: float
    steps: int
    max_move: float
    spring_constant: float
    climb: bool
    seed: int
    verbose: bool
    config: GPNEBConfig

def periodic_band_defaults() -> PeriodicBandDefaults:
    """The periodic local band defaults."""
    ...

class HssvdBackend(IntEnum):
    """Posterior solver on a model config. Default keeps library HS-SVD."""

    Default = 0
    Hssvd = 1
    Cholesky = 2

class PeriodicBandInitial(IntEnum):
    Linear = 0
    Idpp = 1
    Sidpp = 2

class LocalBandConfig:
    fraction: float
    radius: float
    window: int
    trust: float
    inner_max: int
    refit_iters: int
    inner_tol_factor: float
    phase: int
    refit_every: int
    noise: float
    pair_cutoff: float
    pair_spacing: float
    far_trust: float
    far_refresh: float
    initial_sweep: int
    batch: int
    batch_growth: int
    batch_max: int
    sweep_images: int
    jacobi: int
    grow_radius: float
    safeguard: int
    keep_memory: int
    residual: int
    pair_split: float
    pair_tail_refresh: float
    cycles: int
    sweep: int
    force_stop_certificate: int
    certificate_step: float
    vibrational_stencil: int
    def __init__(self) -> None: ...

class PeriodicBandConfig:
    fmax: float
    spring_constant: float
    max_move: float
    steps: int
    climb: int
    initial: int
    seed: int
    verbose: int
    convergence_norm: int
    def __init__(self) -> None: ...

def status_name(status: int) -> str:
    """Short static name of a GPR_* status code."""
    ...

def neb_request_index_certificate(enable: bool, step: float = 0.0) -> None:
    """Request that the next NEB search on this thread certify the stopped band.

    On the periodic band searches a nonzero ``step`` takes precedence over
    ``LocalBandConfig.certificate_step``."""
    ...

def neb_request_sidpp(enable: bool) -> None:
    """Select SIDPP or classic IDPP for the next NEB search on this thread.

    The periodic band searches take the initializer from
    ``PeriodicBandConfig.initial`` alone, so the request has no effect on them.
    ``gp_neb`` and ``run_ocineb`` take theirs from ``GPNEBConfig.use_sidpp``;
    they discard a pending SIDPP request."""
    ...

def neb_request_vibrational_stencil(mode: int) -> None:
    """Stencil of the next non-local NEB search on this thread.

    ``0`` measures every coordinate. ``1`` measures the vibrational directions
    and can resolve a borderline mode that ``0`` leaves unresolved. A local or
    periodic band takes ``LocalBandConfig.vibrational_stencil`` instead.
    ``gp_neb`` and ``run_ocineb`` take ``GPNEBConfig.vibrational_stencil`` and
    discard a pending request."""
    ...

def neb_search_potential(
    potential: PotentialWrapper,
    atomic_numbers: NDArray[np.int32],
    box: NDArray[np.float64],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int,
    config: GPNEBConfig = ...,
) -> GPNEBResult: ...
def neb_search_gp_potential(
    potential: PotentialWrapper,
    atoms_config: AtomsConfiguration,
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int,
    config: GPNEBConfig = ...,
    box: NDArray[np.float64] | None = None,
    gp_params: dict[str, Any] | None = None,
) -> GPNEBResult: ...
def neb_search_local(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int = 8,
    atoms_config: AtomsConfiguration | None = None,
    box: NDArray[np.float64] | None = None,
    config: GPNEBConfig | None = None,
    local_config: LocalBandConfig | None = None,
) -> GPNEBResult: ...
def neb_search_local_potential(
    potential: PotentialWrapper,
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int = 8,
    atomic_numbers: NDArray[np.int32] | None = None,
    box: NDArray[np.float64] | None = None,
    atoms_config: AtomsConfiguration | None = None,
    config: GPNEBConfig | None = None,
    local_config: LocalBandConfig | None = None,
) -> GPNEBResult: ...
def neb_search_periodic(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int = 8,
    atoms_config: AtomsConfiguration | None = None,
    box: NDArray[np.float64] | None = None,
    periodic_config: PeriodicBandConfig | None = None,
    local_config: LocalBandConfig | None = None,
) -> GPNEBResult: ...
def neb_search_periodic_potential(
    potential: PotentialWrapper,
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int = 8,
    atomic_numbers: NDArray[np.int32] | None = None,
    box: NDArray[np.float64] | None = None,
    atoms_config: AtomsConfiguration | None = None,
    periodic_config: PeriodicBandConfig | None = None,
    local_config: LocalBandConfig | None = None,
) -> GPNEBResult: ...
def gp_neb(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int,
    config: GPNEBConfig = ...,
    gp_params: dict[str, Any] | None = None,
    atoms_config: AtomsConfiguration | None = None,
    policy: object | None = None,
) -> GPNEBResult:
    """Run the gpr::neb::gpNEB driver. Config uses GPNEBConfig field
    initializers, not the gprn CLI defaults. ``policy`` is a training
    policy, or None for the engine's own decisions."""
    ...

def run_ocineb(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int,
    config: GPNEBConfig = ...,
    oci_config: OCINEBConfig = ...,
    gp_params: dict[str, Any] | None = None,
    atoms_config: AtomsConfiguration | None = None,
    policy: object | None = None,
) -> OCINEBResult:
    """Run gpr::neb::runOCINEB -- GP-NEB with the interleaved MMF dimer burst.
    ``policy`` is a training policy, or None for the engine's own decisions."""
    ...

# ---------- Drivers --------------------------------------------------

class AtomicDimer:
    """Single-saddle dimer search driver. Construct with no arguments,
    call ``initialize()`` with a parameter dict and the initial data,
    then ``execute()`` with a :class:`PotentialWrapper`; query results
    via the ``get_*`` methods."""

    def __init__(self) -> None: ...
    def initialize(
        self,
        parameters: dict[str, Any],
        initial_data: Observation,
        middle_point: Observation,
        initial_orientation: NDArray[np.float64],
        atoms_config: AtomsConfiguration,
    ) -> None: ...
    def execute(self, potential: PotentialWrapper) -> None:
        """Run the dimer search. Releases the GIL while it runs.

        Raises ``InvalidArgumentError`` when the atoms configuration has no
        moving-atom set or the dimer separation is not positive."""
        ...
    def set_training_policy(self, policy: object | None) -> None:
        """Install a training policy for ``execute``. None restores the engine."""
        ...
    def get_final_gradient_at_mid_point(self) -> NDArray[np.float64]:
        """Flat gradient dE/dR at the final mid-point, in eV/Angstrom.

        The negative of the force. The core stores gradients, and ASE forces
        are the negation of this array."""
        ...
    def get_final_force_at_mid_point(self) -> NDArray[np.float64]:
        """Deprecated alias of :meth:`get_final_gradient_at_mid_point`.

        Despite the name it returns the gradient, not the force, and emits a
        ``DeprecationWarning``."""
        ...
    def get_final_coord_of_mid_point(self) -> NDArray[np.float64]:
        """Flat coordinates of the final mid-point, in Angstrom."""
        ...
    def get_total_force_calls(self) -> int:
        """Number of true potential evaluations."""
        ...
    def get_total_gpr_force_calls(self) -> int:
        """Number of surrogate evaluations."""
        ...
    def get_iterations(self) -> int:
        """Outer iterations (relaxation phases) completed."""
        ...
    def get_final_energy(self) -> float:
        """Energy at the final mid-point in eV, relative to the zero level.

        The zero level is the first measured energy. Add
        :meth:`get_energy_zero_level` for the absolute energy."""
        ...
    def get_energy_zero_level(self) -> float:
        """Energy in eV that the dimer measures its energies from."""
        ...
    def get_final_curvature(self) -> float:
        """Curvature along the dimer axis at the end of the search, in eV/Angstrom^2."""
        ...
    def get_converged(self) -> bool:
        """True when the true force criterion is met and the index stencil at
        that point measures exactly one negative mode."""
        ...
    def set_max_oracle_calls(self, calls: int) -> None:
        """Budget of true potential evaluations.

        The budget is never exceeded: the search stops unconverged before a
        call that would spend more. Zero or less leaves the search unbounded
        by calls."""
        ...
    def set_max_wall_seconds(self, seconds: float) -> None:
        """Set one wall-clock deadline for the dimer search and its oracle
        calls. Non-positive values disable the deadline."""
        ...
    def get_force_stop_certified(self) -> bool:
        """True when the index stencil at the force stop measured one negative
        mode."""
        ...
    def get_force_stop_certificate_calls(self) -> int:
        """True potential evaluations the force-stop index stencil spent."""
        ...
    def set_vibrational_stencil(self, mode: VibrationalStencil | str) -> None:
        """Choose the force-stop stencil.

        ``"full"`` measures every coordinate. ``"vibrational"`` measures only
        the vibrational directions and can resolve a borderline mode that
        ``"full"`` leaves unresolved. A lone atom is measured in every
        coordinate either way."""
        ...
    def get_termination_reason(self) -> str:
        """Why the search stopped, as one of ``"force_converged"``,
        ``"measured_non_descent"``, ``"degenerate_probe"``,
        ``"measured_index_zero"``, ``"uninformative_rotation"``,
        ``"alignment_loss"``, ``"iteration_budget"``, ``"interatomic_collapse"``,
        ``"oracle_budget"``, ``"wall_clock_limit"``,
        ``"uncertified_force_stop"``,
        ``"invalid_parameters"``,
        ``"invalid_atoms_configuration"`` or ``"unspecified"``."""
        ...
    def restart_along_weak_mode(
        self,
        direction: NDArray[np.float64],
        length: float,
        measured_rows: Observation,
        potential: PotentialWrapper,
        cartesian_hessian: NDArray[np.float64] | None = None,
    ) -> bool: ...
    def refine_saddle_from_measured_hessian(
        self,
        cartesian_hessian: NDArray[np.float64],
        potential: PotentialWrapper,
    ) -> bool: ...
    def restart_from_higher_order_point(
        self,
        cartesian_hessian: NDArray[np.float64],
        kick: NDArray[np.float64],
        measured_rows: Observation,
        potential: PotentialWrapper,
    ) -> bool: ...
    def get_gpr_model(self) -> GaussianProcessRegression | None:
        """The surrogate the search used, or ``None``."""
        ...
    def set_profile_dimer_times(self, enabled: bool) -> None: ...
    def get_profile_dimer_times(self) -> bool: ...
    def get_active_set_change_count(self) -> int: ...
    def get_active_frozen_count(self) -> int: ...
    atoms_config: AtomsConfiguration

# ---------- Runtime configuration and build introspection -----------

__version__: str

def set_linalg_mode(mode: str) -> None:
    """Select the distributed factorization for the whole process.

    ``"reproducible"`` (the default) uses tile-ordered kernels that give the
    same bits at every rank and thread count. ``"library"`` uses
    ScaLAPACK/SLATE with threaded BLAS (``gprn --linalg-mode``). Any other
    name raises ``InvalidArgumentError``, a ``ValueError``.
    """

def linalg_mode() -> str:
    """The selected distributed factorization, ``"reproducible"`` or ``"library"``."""
    ...

def set_linalg_threads(threads: int) -> None:
    """Set the dense linear-algebra thread count (``gprn --linalg-threads``).

    Call it before building models. It also sets the OpenMP team. A value
    below 1 raises ``InvalidArgumentError``.
    """
    ...

def set_training_product(spec: str) -> None:
    """'' (native), 'scheme2:fp64[...]', 'scheme2:int8[...]' or a library
    path (gprn --training-product-library). ValueError for a malformed
    specification, RuntimeError when a library or provider is missing."""

def training_product_configured() -> bool:
    """True when a Scheme II engine or a product library is selected."""
    ...

def check_model_package(path: str) -> None:
    """RuntimeError when the AOTInductor package needs a CPU extension the
    host lacks."""

def backend_name() -> str:
    """Compiled linear-algebra backend, such as ``"eigen"`` or ``"scalapack"``."""
    ...

def abi_report() -> list[str]:
    """One ``[startup] abi ...`` line per native library.

    A line gives the ABI stamp of the header that gpr_optim was built
    against, the stamp of the loaded library, and whether they agree.
    """
    ...

def component_registry() -> dict[str, Any]:
    """Canonical runtime component registry, its SHA-256, and components."""
    ...

def check_abi() -> None:
    """Raise ``ABIError`` naming both stamps when a loaded native library
    does not match the header that gpr_optim was built against."""
    ...

class MinimizationConfig:
    """Configuration for GP-accelerated geometry minimization. ``max_iter``
    bounds outer surrogate-relaxation cycles of up to ``max_inner_steps``
    inner surrogate steps each (default 200, must be >= 1)."""

    trust_radius: float
    conv_tol: float
    max_iter: int
    max_inner_steps: int
    max_oracle_calls: int
    gp_train_iter: int
    n_initial_perturb: int
    perturb_scale: float
    max_move: float
    max_training_points: int
    fps_history: int
    jitter_sigma2: float
    use_hssvd_solver: bool
    verbose: bool
    seed: int
    def __init__(self) -> None: ...

class MinimizationResult:
    """Result of gp_minimize. ``x_final``, ``e_final``, and ``g_final`` are
    an exact oracle evaluation at ``x_final``; ``total_iterations`` counts
    inner surrogate steps taken across outer cycles."""

    @property
    def x_final(self) -> NDArray[np.float64]: ...
    @property
    def e_final(self) -> float: ...
    @property
    def g_final(self) -> NDArray[np.float64]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def oracle_calls(self) -> int: ...
    @property
    def total_iterations(self) -> int: ...
    @property
    def energy_trajectory(self) -> list[float]: ...

class PolicyState:
    """Read-only search state passed to a training policy. ``iteration`` is
    the inner surrogate step count for ``gp_minimize`` (shared across oracle
    and hyperparameter-retraining hooks) and the outer iteration index for NEB
    and dimer searches."""

    kind: str
    role: str
    iteration: int
    oracle_calls: int
    training_size: int
    hyperparameter_refits: int
    image_index: int
    posterior_variance: float
    force_variance: float
    trust_radius: float
    distance_to_training: float
    engine_would_call_oracle: bool
    engine_would_retrain: bool
    engine_would_rebuild_factor: bool
    within_trust: bool
    surrogate_proposes_stop: bool
    @property
    def positions(self) -> NDArray[np.float64]: ...
    @property
    def hyperparameters(self) -> NDArray[np.float64]: ...

class PolicyCandidate:
    """One measured row offered to ``select_training_points``."""

    positions: NDArray[np.float64]
    energy: float
    gradient: NDArray[np.float64]
    posterior_variance: float

def minimize_request_max_inner_steps(max_inner_steps: int) -> None:
    """Set the inner surrogate L-BFGS step cap for the next C API
    ``gpr_minimize`` call on this thread (must be >= 1). ``gp_minimize``
    reads ``MinimizationConfig.max_inner_steps`` directly and discards any
    request pending when it starts."""
    ...

def gp_minimize(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    x_init: NDArray[np.float64],
    atoms_config: AtomsConfiguration,
    config: MinimizationConfig = ...,
    policy: object | None = None,
) -> MinimizationResult:
    """Run GP-accelerated geometry minimization. ``policy`` is a training
    policy, or None for the engine's own decisions."""
    ...

def train_phase_reset() -> None:
    """Zero the train-phase wall-time accumulators."""
    ...

def train_phase_read() -> dict[str, float]:
    """Read the five train-phase wall-time accumulators."""
    ...

def train_phase_read_leaves() -> dict[str, float]:
    """Read the ten train-phase leaf accumulators."""
    ...

def set_library_serial(enabled: bool) -> None:
    """Select Eigen serial factor/solves (True) or OpenMP panel kernels (False)."""
    ...

def build_info() -> dict[str, str]:
    """Digest and SOURCE_DATE_EPOCH compiled from gpr_sbom_digest.h."""
    ...

def version_components() -> tuple[int, int, int]:
    """Return (major, minor, patch) of the loaded library."""
    ...

def abi_version() -> tuple[int, int]:
    """Return (major, minor) of the loaded library's C ABI."""
    ...

def backend_requires_mpi() -> bool:
    """True if the compiled linear-algebra backend requires MPI_Init."""
    ...

def mpi_initialized() -> bool:
    """True if MPI_Init has been called."""
    ...

def mpi_world_rank() -> int:
    """MPI rank in MPI_COMM_WORLD, or 0 without MPI."""
    ...

def mpi_world_size() -> int:
    """MPI size of MPI_COMM_WORLD, or 1 without MPI."""
    ...

def omp_max_threads() -> int:
    """OpenMP thread budget for this process."""
    ...

def potential_lj(
    positions: NDArray[np.float64],
    n_atoms: int,
    epsilon: float = 1.0,
    sigma: float = 1.0,
) -> tuple[float, NDArray[np.float64]]:
    """Evaluate Lennard-Jones energy and gradient."""
    ...

def potential_muller_brown(
    xy: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    """Evaluate Muller-Brown energy and gradient."""
    ...

def potential_leps(
    r: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    """Evaluate LEPS collinear potential energy and gradient."""
    ...

# ---------- Module-level helpers ------------------------------------

def canonical_dimer_parameters(report_level: int = 1) -> dict[str, Any]:
    """The dimer settings gprd runs with, as a parameter dict.

    ``report_level`` sets the verbosity of the C++ report.
    """

def _validate_parameters(d: dict[str, Any]) -> None:
    """Validate a parameter dict. Raises ValueError on unknown keys."""

def initialize_atoms_config(
    atoms_config: AtomsConfiguration,
    atom_types: NDArray[np.uint32],
    R_init: NDArray[np.float64],
    actdist_fro: float,
    n_atom_types: int,
) -> None:
    """Fully initialize an AtomsConfiguration's internal structures.

    Populates atoms_mov, atoms_froz_inactive, pairtype, etc. after the
    caller has set positions / is_frozen / id / atomic_nrs.
    """

def htst_half_from_hessian(
    hessian: NDArray[np.float64],
    x: NDArray[np.float64],
    kind: HtstKind,
    options: HtstOptions = ...,
    masses: NDArray[np.float64] | None = None,
) -> HtstHalf:
    """HTST half of a caller-supplied Hessian (source MEASURED)."""
    ...

def htst_half(
    x: NDArray[np.float64],
    kind: HtstKind,
    model: GaussianProcessRegression | None = None,
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]]
    | None = None,
    options: HtstOptions = ...,
    masses: NDArray[np.float64] | None = None,
) -> HtstHalf:
    """HTST half at x: REFINED, MEASURED or SURROGATE per options.mode.

    MEASURED central-differences the oracle. A supplied model applies its
    geometry projection and mass rules, as in REFINED and SURROGATE.
    """
    ...

def htst_ln_prefactor(minimum: HtstHalf, saddle: HtstHalf) -> tuple[float, float]:
    """(ln nu, std) = ln_sum(minimum) - ln_sum(saddle)."""
    ...

def request_prefactor(
    options: HtstOptions | None = None,
    masses: NDArray[np.float64] | None = None,
) -> None:
    """Opt this thread's later searches into prefactor halves.

    Searches stay off until this call. None sets enabled = 1 and SURROGATE.
    """
    ...

def search_prefactor(point: HtstPoint) -> HtstHalf:
    """The HTST half of this thread's last search at point."""
    ...
