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

def assess_traced_irc(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    atomic_numbers: Sequence[int],
    masses: NDArray[np.float64],
    saddle: NDArray[np.float64],
    reactant: NDArray[np.float64],
    product: NDArray[np.float64],
    forward: NDArray[np.float64] | Observation,
    reverse: NDArray[np.float64] | Observation,
    force_tolerance: float,
    hessian_step: float = 0.01,
    check_minimum: Callable[[str, NDArray[np.float64], NDArray[np.float64]], bool]
    | None = None,
) -> dict[str, Any]:
    """Relax measured IRC ends and compare both with the deposited structures."""
    ...

# ---------- Enums ----------------------------------------------------

class DistanceMetricType(Enum):
    """Distance metric for early stopping checks."""

    MAX_1D_LOG = 0
    RMSD = 1
    EMD = 2

class FrozenAndMovingAtoms(IntEnum):
    """Atom mobility flags for is_frozen arrays."""

    MOVING_ATOM = 0
    FROZEN_ATOM = 1

class DebugLevels(IntEnum):
    """Verbosity levels for debug output.

    DEBUG_L0: silent, DEBUG_L2: per outer loop, DEBUG_L3: per inner loop.
    """

    DEBUG_L0 = 0
    DEBUG_L1 = 1
    DEBUG_L2 = 2
    DEBUG_L3 = 3

class OptimizationAlgorithms(IntEnum):
    """Hyperparameter optimization algorithms."""

    SCG_opt = 0
    INLA_opt = 1

class UncertaintyMode(IntEnum):
    """Posterior estimator that GaussianProcessRegression dispatches
    calculate_potential / calculate_variance through.
    """

    MAP = 0
    LAPLACE = 2
    LAPLACE_SLICE = 5
    EB = 3
    BMA = 1
    SVGD = 4

class HyperparameterOptimizationMode(IntEnum):
    """Hyperparameter optimiser the GP runs to fit theta."""

    SCG = 0
    INLA = 1
    MAP_LBFGS = 2
    RGMIN_SCG = 3
    RGMIN_OPT = 4

class HyperparameterObjectiveMode(IntEnum):
    """Hyperparameter objective used to score theta."""

    NLML = 0
    LOO = 1
    LOCAL_LOO = 2

class GPModelProfile(IntEnum):
    """Coherent GP model family (prior, objective, solver contract)."""

    CHEMGP = 0
    GPRD_ZBL = 1
    EXTENDED = 2

class NEBMode(IntEnum):
    """NEB execution branch in gpr::neb::gpNEB."""

    Standard = 0
    AIE = 1
    OIE = 2
    GP_AIE = 3
    GP_OIE = 4
    GP_LOCAL = 5

class VibrationalStencil(IntEnum):
    """Coordinates a true-oracle Hessian stencil displaces, or block-Lanczos."""

    Full = 0
    Vibrational = 1
    Lanczos = 2

class ConvergenceNorm(IntEnum):
    """Norm of the band force that the convergence test reads."""

    L2 = 0
    LINF = 1
    MAX_FORCE_ON_ATOM = 2

class AcquisitionType(IntEnum):
    """OIE worst-image acquisition strategy."""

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
    """Integration measure. A uniform box is the Lebesgue integral divided by the
    volume.
    """

    LebesgueBox: int
    UniformBox: int
    Gaussian: int

class BQBasis(IntEnum):
    """Bayes-Sard basis. GPR_BQ_BASIS_FOLLOW_CONFIG, the state of a new handle
    and of gpr_bq_set_basis(bq, -1), keeps the historical switch
    `use_prior_mean`: the constant basis when it is set, no basis otherwise.
    """

    FollowConfig = -1
    None_: int
    Constant: int
    Affine: int

class BQKernel(IntEnum):
    """Kernel family for scalar GP Bayesian quadrature (ABI 1.17)."""

    SE = 0
    Matern32Product = 1
    Matern52Product = 2
    Matern32Isotropic = 3
    Matern52Isotropic = 4

class BQHyperMode(IntEnum):
    """Hyperparameter treatment for Bayesian quadrature (ABI 1.17)."""

    Fixed = 0
    ML = 1
    MAP = 2
    TPMarginal = 3
    Marginalized = 4

class BQConfig:
    """Scalar GP and Bayesian quadrature configuration (ABI 1.17)."""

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
    """Posterior decomposition for a Bayesian quadrature integral."""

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
    """Integral uncertainty split by source. `variance` is the historical report,
    including the leave-one-out factor.
    """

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
    """Bayesian quadrature handle (`gpr_bq_t`)."""
    def __init__(self, config: BQConfig | None = None) -> None: ...
    def reset(self, config: BQConfig) -> None:
        """Replace the configuration and drop every observation and any stored
        integration box.
        """
        ...
    dimension: int
    n_observations: int
    n_lengthscales: int
    lengthscales: list[float]
    magn_sigma2: float
    extra_sigma2: float
    def train(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        noise_var: NDArray[np.float64],
    ) -> None:
        """Train on n_obs points and infer the integration box from the training
        extrema.
        """
        ...
    def train_bounded(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        noise_var: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
    ) -> None:
        """Train and store an explicit integration box. Each lower[d] is finite
        and strictly below upper[d], and every training coordinate lies in the
        closed interval.
        """
        ...
    def append(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        noise_var: NDArray[np.float64],
        refit: bool = False,
    ) -> None:
        """Append n_new observations to a trained model."""
        ...
    def fit_hyperparameters(self, mode: BQHyperMode) -> dict[str, Any]:
        """Re-infer the hyperparameters of a trained model with the given
        treatment, which then becomes the configured treatment, and return the
        fit report plus fitted length scales.
        """
        ...
    def predict(
        self, x: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Posterior mean and variance at n_queries points."""
        ...
    def kernel_mean(
        self,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        x: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Kernel mean z_i = integral over the box [lower, upper] of k(x, X_i)
        dx at each row of x.
        """
        ...
    def kernel_double_integral(
        self, lower: NDArray[np.float64], upper: NDArray[np.float64]
    ) -> float:
        """Kernel double integral of k over the box (output unit squared times
        volume squared).
        """
        ...
    def integrate(
        self, lower: NDArray[np.float64], upper: NDArray[np.float64]
    ) -> tuple[float, float]:
        """Integral mean and variance over a box. Equivalent to
        gpr_bq_integrate_report_checked keeping only mean and variance.
        """
        ...
    def integrate_measure(
        self,
        kind: BQMeasure,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        mean: NDArray[np.float64],
        covariance: NDArray[np.float64],
    ) -> tuple[float, float, float]:
        """Integrate against a Lebesgue box, the uniform probability on that box,
        or a Gaussian.
        """
        ...
    def integrate_uncertainty(
        self,
        kind: BQMeasure,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        mean: NDArray[np.float64],
        covariance: NDArray[np.float64],
    ) -> BQUncertainty:
        """As gpr_bq_integrate_measure_checked, with the uncertainty split by
        source.
        """
        ...
    def set_basis(self, basis: BQBasis) -> None:
        """Select the Bayes-Sard mean model with a gpr_bq_basis_t value;
        GPR_BQ_BASIS_FOLLOW_CONFIG (-1) follows the configuration
        (`use_prior_mean`: constant when set, none otherwise).
        """
        ...
    @property
    def basis(self) -> BQBasis:
        """Active basis selection (GPR_BQ_BASIS_FOLLOW_CONFIG until a basis is
        set).
        """
        ...
    def integrate_report(
        self, lower: NDArray[np.float64], upper: NDArray[np.float64]
    ) -> BQIntegralReport:
        """Integral over a box with the full decomposition of the variance."""
        ...
    def integrate_cumulative(
        self, lower: NDArray[np.float64], upper_limits: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Joint posterior of the integrals over [lower, upper_limits[j]] for
        n_limits nested upper limits.
        """
        ...
    def sample_cumulative(
        self,
        lower: NDArray[np.float64],
        upper_limits: NDArray[np.float64],
        n_draws: int,
        seed: int = 0,
    ) -> NDArray[np.float64]:
        """Draw n_draws joint samples of the cumulative integrals, deterministic
        in `seed`.
        """
        ...
    def candidate_variance_reduction(
        self,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        candidates: NDArray[np.float64],
        noise_var: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Variance reduction of the integral from one extra observation at each
        candidate.
        """
        ...
    def select_batch_candidates(
        self,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        candidates: NDArray[np.float64],
        noise_var: NDArray[np.float64] | None,
        batch_size: int,
    ) -> tuple[list[int], list[float]]:
        """Greedily choose batch_size candidates, each conditioned on the ones
        chosen before it.
        """
        ...
    def calibrate_loo(self, nominal_probability: float) -> dict[str, Any]:
        """Closed-form leave-one-out calibration summary at the given central
        probability in (0, 1). It makes no oracle call and does not change the
        model.
        """
        ...
    def calibrate_loo_scores(
        self, nominal_probability: float
    ) -> tuple[float, list[float]]:
        """As gpr_bq_calibrate_loo_checked, and also write every standardized
        leave-one-out score.
        """
        ...

class FESConfig:
    """Free-energy surrogate configuration (`gpr_fes_config_t`, ABI 1.23).

    `kernel` is the kernel family; only the squared exponential is supported.
    `ard` is 1 for one length scale per coordinate and 0 for one shared scale.
    """

    struct_size: int
    kernel: BQKernel
    ard: int
    def __init__(self) -> None: ...

class FESRateConfig:
    """Posterior-sampled Kramers rate configuration (`gpr_fes_rate_config_t`).

    `posterior_samples` is the number of joint posterior draws (at least 2).
    `seed` seeds the reproducible normal stream. `beta` is the inverse
    temperature in the inverse units of F and must be positive.
    `credible_mass` is the probability inside the equal-tailed intervals.
    `saddle_tolerance` stops the search when the scaled gradient of the
    posterior mean is at most that fraction of the signal standard deviation.
    """

    struct_size: int
    posterior_samples: int
    seed: int
    beta: float
    credible_mass: float
    saddle_tolerance: float
    def __init__(self) -> None: ...

class FESRateReport:
    """Summary of the accepted posterior rate draws (`gpr_fes_rate_report_t`).

    Means and sample standard deviations cover the barrier, the prefactor
    and the rate; equal-tailed intervals cover the barrier and the rate
    only. `samples_accepted` counts draws with a positive barrier, a
    positive-definite reactant Hessian and a saddle Hessian of index one.
    `saddle_gradient_norm` is ||l .* grad F|| / sqrt(signal variance) of the
    posterior mean at the saddle, the ratio the search compares against
    `saddle_tolerance`.
    """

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

def fes_noise_from_weights(
    weights: NDArray[np.float64], reference_variance: float, min_relative_weight: float
) -> NDArray[np.float64]:
    """Noise variances inversely proportional to relative sample weights.

    Each variance is reference_variance times max(w), divided by the larger
    of that weight and min_relative_weight times max(w). Scaling every weight
    by the same factor leaves the result unchanged.
    """
    ...

class PsearchAxis(IntEnum):
    """Kind of a continuous parameter-search axis."""

    Linear: int
    Log: int
    Integer: int

class ScalarSurrogate:
    """Scalar Gaussian process on a parameter vector, for a noisy oracle.

    The kernel is a radial shape of the scaled distance with one length
    scale per coordinate: ``BQKernel.SE``, ``BQKernel.Matern32Isotropic`` or
    ``BQKernel.Matern52Isotropic``. Rows are observed either all with a noise
    variance each or all without one.
    """
    def __init__(self, dimension: int, kernel: BQKernel = ...) -> None: ...
    @property
    def dimension(self) -> int:
        """Number of coordinates."""
        ...
    @property
    def n_observations(self) -> int:
        """Number of observed rows."""
        ...
    def set_kernel(self, kernel: BQKernel) -> None:
        """Select the radial shape; a new ``fit`` is needed afterwards."""
        ...
    def set_mean_basis(self, basis: BQBasis) -> None:
        """Select a zero (``None_``), constant or affine mean, fitted by
        generalized least squares at each fit."""
        ...
    def set_hyperparameters(
        self,
        length_scales: NDArray[np.float64],
        signal_variance: float = 1.0,
        noise_variance: float = 1e-8,
    ) -> None:
        """Set one length scale (or one per coordinate), the signal variance
        and the shared noise variance."""
        ...
    def hyperparameters(self) -> tuple[NDArray[np.float64], float, float]:
        """Length scales, signal variance and shared noise variance."""
        ...
    def observe(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        noise_var: NDArray[np.float64] | None = None,
    ) -> None:
        """Append rows ``x`` with values ``y`` and, optionally, one noise
        variance per row."""
        ...
    def fit(self, optimize: bool = False, n_starts: int = 8) -> float:
        """Condition on the rows and return the log marginal likelihood.

        With ``optimize`` the likelihood is first maximized over the length
        scales, the signal variance and, without per-row noise, the noise
        variance, from ``n_starts`` starting points.
        """
        ...
    def predict(
        self, x: NDArray[np.float64], query_noise_var: float = 0.0
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Mean and standard deviation at each row of ``x``.

        The standard deviation is that of the latent function when
        ``query_noise_var`` is zero; a positive value is added to the
        variance.
        """
        ...
    def noise_reduction(
        self,
        query: NDArray[np.float64],
        reductions: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Decrease in latent predictive variance at ``query`` from separately
        lowering each fitted row's observation noise by ``reductions``."""
        ...

class HessianSurrogate:
    """Gaussian process for the energy of one molecule, trained on energies,
    gradients and Hessians.

    The kernel is a squared exponential in the inverse interatomic distances
    with one length scale per pair of atom types. ``atom_types`` holds one
    label per atom, such as the atomic number. Units are any consistent set,
    and gradients are derivatives of the energy, not forces.
    """
    def __init__(self, atom_types: Sequence[int]) -> None: ...
    @property
    def n_coords(self) -> int:
        """Three times the number of atoms."""
        ...
    @property
    def n_observations(self) -> int:
        """Number of observed geometries."""
        ...
    def hyperparameters(self) -> tuple[NDArray[np.float64], float]:
        """Length scales, ordered by pair of atom types, and the signal
        variance."""
        ...
    def observe(
        self,
        positions: NDArray[np.float64],
        energies: NDArray[np.float64],
        gradients: NDArray[np.float64],
        hessians: NDArray[np.float64] | None = None,
        noise_energy: float = 0.0,
        noise_gradient: float = 0.0,
        noise_hessian: float = 0.0,
    ) -> None:
        """Append geometries, one row of ``positions`` each, all with a
        Hessian (``n x n_coords x n_coords``) or all without. The noises are
        standard deviations of the given values."""
        ...
    def fit(self, optimize: bool = True) -> float:
        """Condition on the geometries and return the log marginal
        likelihood. With ``optimize`` the length scales are fitted first."""
        ...
    def predict(
        self, positions: NDArray[np.float64], hessian: bool = True
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64] | None,
        NDArray[np.float64],
    ]:
        """Energies, gradients, Hessians (``None`` without ``hessian``) and
        the standard deviations of the energies."""
        ...

class ParameterSearch:
    """Ask-and-tell minimization of a loss over a box.

    ``observe`` reports evaluated rows and ``propose`` returns the next
    batch, built by expected improvement under the constant liar. Both
    methods use the units of the bounds. The internal fit maps p axes
    to the unit hypercube. For example, 2 maps to 0.5 on a log axis
    from 0.5 to 8. Pass 2 to ``observe``. With
    ``noisy`` the incumbent is the smallest posterior mean at the evaluated
    points.
    """
    def __init__(
        self,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        axis_kind: Sequence[PsearchAxis] | None = None,
        kernel: BQKernel = ...,
        noisy: bool = False,
    ) -> None: ...
    @property
    def dimension(self) -> int:
        """Number of axes."""
        ...
    def set_allowed_values(
        self, axis: int, values: NDArray[np.float64], categorical: bool = False
    ) -> None:
        """Restrict the zero-based ``axis`` to ``values``, before the first
        observation or proposal. ``categorical`` marks unordered labels."""
        ...
    def observe(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        noise_var: NDArray[np.float64] | None = None,
        constraint: NDArray[np.float64] | None = None,
    ) -> None:
        """Report physical x of shape (n, p) and n losses y.
        A constraint value is feasible at or below
        zero; a run without a loss holds NaN and a positive constraint."""
        ...
    def propose(self, q: int = 1) -> NDArray[np.float64]:
        """Up to ``q`` physical parameter vectors to evaluate next, one per row."""
        ...
    def best(self) -> tuple[NDArray[np.float64], float]:
        """The incumbent and its loss (the posterior mean when noisy)."""
        ...

class FreeEnergySurrogate:
    """Gaussian process for a free energy F(s) on collective variables.

    It observes F at points s, each with its own noise variance, and
    optionally the gradient of F. The prior is a squared-exponential kernel
    of the scaled distance around the mean of the observed F. F must be a
    free energy, not a bias potential or an unreweighted biased histogram.
    """
    def __init__(
        self,
        dimension: int,
        config: FESConfig = ...,
        *,
        sigma2: float | None = None,
        jitter_sigma2: float | None = None,
        magn_sigma2: float | None = None,
        max_iter: int | None = None,
        tol_func: float | None = None,
        tol_sol: float | None = None,
        report_level: int | None = None,
        grad_noise_var: NDArray[np.float64] | None = None,
    ) -> None: ...
    @property
    def dimension(self) -> int:
        """Collective-variable dimension."""
        ...
    @property
    def n_observations(self) -> int:
        """Number of training points, or 0 before training."""
        ...
    def train(
        self,
        s: NDArray[np.float64],
        F: NDArray[np.float64],
        F_noise_var: NDArray[np.float64] | None = None,
        grad_F: NDArray[np.float64] | None = None,
        grad_noise_var: NDArray[np.float64] | None = None,
        grad_present: NDArray[np.uint8] | None = None,
    ) -> None:
        """Replace the training data and fit the hyperparameters.

        ``s`` is one row per point and ``F`` the free energies.
        ``F_noise_var`` is omitted for zero noise. ``grad_F``,
        ``grad_noise_var`` and ``grad_present`` are all omitted or all given;
        a ``grad_present`` entry is 1 where that row's gradient is observed.
        A failed train keeps the previous posterior.
        """
        ...
    def predict(
        self,
        s: NDArray[np.float64],
        with_gradient: bool = False,
        with_variance: bool = False,
    ) -> tuple[
        NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None
    ]:
        """Posterior mean of F at each query.

        The gradient of the mean and the latent variance of F (no observation
        noise) are included when requested, and are None otherwise.
        """
        ...
    def rate_path(
        self,
        path: NDArray[np.float64],
        reactant_index: int,
        product_index: int,
        diffusion: NDArray[np.float64],
        config: FESRateConfig,
    ) -> FESRateReport:
        """Overdamped Kramers-Langer rate from reactant_index to product_index.

        The saddle is the index-one stationary point of the posterior mean of
        F within one length-scale-scaled unit of the path polyline.
        Uncertainty comes from joint posterior draws of F and
        its Hessian at the reactant and the saddle. ``diffusion`` is the
        positive diagonal of the diffusion tensor.
        """
        ...

class BandEngineKind(IntEnum):
    """Inner-band stepper.

    Production default is RgLbfgs. InternalLbfgs is the parity
    harness. RgFire is rgmin FIRE2. Rgsaddle is the linked
    rgsaddle library.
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
    def num_images(self) -> int:
        """Number of images on the path."""
        ...
    def num_intermediate(self) -> int:
        """Number of intermediate images."""
        ...
    def image(self, i: int) -> Image:
        """Image ``i`` of the chain, with the reactant as 0.

        Raises ``IndexError`` unless ``0 <= i < num_images()``."""
        ...
    def initialize_idpp(self, n_atoms: int, collective: bool = False) -> None:
        """Step: replace intermediates with per-image (or collective) IDPP."""
        ...
    def initialize_sidpp(self, n_atoms: int, alpha: float = 0.33) -> None:
        """Step: Sequential IDPP path growth (SIDPP)."""
        ...
    def initialize_sidpp_geodesic(self, n_atoms: int, alpha: float = 0.33) -> None:
        """Step: Geodesic-SIDPP (inverse-distance target interpolation)."""
        ...
    def compute_neb_forces(self) -> None:
        """Step: recompute spring + tangent + climbing forces from current image
        energies/gradients.
        """
        ...
    def enable_climbing_image(self) -> None:
        """Step: mark the highest-energy intermediate as climbing image when it lies above both endpoints; otherwise no image climbs."""
        ...
    def highest_energy_image_index(self) -> int:
        """Highest finite interior energy, or -1 when none exists."""
        ...
    def highest_energy_image_index_preferring(self, preferred: int) -> int:
        """Highest interior energy image, keeping preferred if still a local max."""
        ...
    def neb_force(self, i: int) -> NDArray[np.float64]:
        """NEB force vector for image i (after compute_neb_forces)."""
        ...
    def tangent_at(self, i: int) -> NDArray[np.float64]:
        """Improved (energy-weighted) unit tangent at image i."""
        ...
    def intermediate_positions(self) -> NDArray[np.float64]:
        """Matrix (n_intermediate, n_coords) of interior image positions."""
        ...
    def set_from_observation(self, obs: "Observation", start_image: int = 1) -> None:
        """Load a finite batch of energies and gradients. Accepts either energy vector orientation."""
        ...
    def set_spring_bounds(self, k_max: float, k_min: float) -> None:
        """Energy-weighted spring bounds (k_max at saddle, k_min in basins)."""
        ...
    def set_geometric_spring(self, on: bool) -> None:
        """Toggle geometric (cubic-potential) spring force."""
        ...
    def geometric_spring(self) -> bool:
        """Whether geometric spring mode is on."""
        ...
    def max_spacing_deviation(self) -> float:
        """Max relative spacing deviation from uniform arc length."""
        ...
    def reparametrize_by_arc_length(self) -> float:
        """Step: redistribute interiors uniformly along arc length; returns
        pre-reparam max_spacing_deviation. Invalidates energies/grads.
        """
        ...
    def reparametrize_by_arc_length_keeping_image(self, anchor_index: int) -> float:
        """Step: reparam subchains while preserving one anchor image."""
        ...
    def positions_matrix(self) -> NDArray[np.float64]:
        """All image positions as matrix (n_images, 3*n_atoms), endpoints
        included.
        """
        ...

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
    """One row per geometry in atom order (x0, y0, z0, x1, ...).

    For n measurements of m atoms, R and G have shape (n, 3*m).
    R is in angstroms. E has shape (n, 1) or (1, n) in eV. G is
    dE/dR in eV per angstrom. For two atoms, G[i, 3] is minus the
    x force on the second atom.
    """

    R: NDArray[np.float64]
    E: NDArray[np.float64]
    G: NDArray[np.float64]

    def __init__(self) -> None: ...
    def clear(self) -> None:
        """Reset all fields to empty."""
        ...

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
    def clear(self) -> None:
        """Reset all fields."""
        ...
    def count_moving_atoms(self) -> int:
        """Return the number of non-frozen atoms."""
        ...
    def n_pairtypes(self) -> int:
        """Return the number of active pair types."""
        ...

# ---------- Priors ---------------------------------------------------

class PriorBase:
    """Base class for GP prior distributions.

    Parameters: mu (location), s2 (scale^2), nu (degrees of freedom).
    """
    def __init__(self) -> None: ...
    def calculate_log_prior(self, x: NDArray[np.float64]) -> float:
        """Evaluate log p(x) under this prior."""
        ...
    def calculate_log_prior_gradient(
        self, x: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Evaluate d/dx log p(x) under this prior."""
        ...
    mu: float
    s2: float
    nu: float

class PriorGaussian(PriorBase):
    """Gaussian prior: log p(x) = -0.5 * sum_j [log(2*pi*s2) + (x_j-mu)^2/s2]"""

    ...

class PriorLogNormal(PriorBase):
    """Log-normal prior on exp(x)."""

    ...

class PriorT(PriorBase):
    """Student's t prior with nu degrees of freedom."""

    ...

class PriorSqrtt(PriorBase):
    """Prior on sqrt(exp(x)) with Student's t distribution."""

    ...

class PriorUnif(PriorBase):
    """Uniform (uninformative) prior: log p(x) = 0."""

    ...

class PriorLogUnif(PriorBase):
    """Log-uniform prior on exp(x)."""

    ...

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
# -> (energy, forces) or (energy, forces, energy_variance) or
# (energy, forces, energy_variance, force_noise_rms).
RgPotFn = Callable[
    [NDArray[np.float64], NDArray[np.int32], NDArray[np.float64]],
    tuple[float, NDArray[np.float64]]
    | tuple[float, NDArray[np.float64], float]
    | tuple[float, NDArray[np.float64], float, float],
]
"""rgpot-style callable returning (energy, forces), optionally followed by
energy_variance and force_noise_rms."""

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
    ) -> tuple[float, NDArray[np.float64]]:
        """Evaluate energy and forces. Returns (energy, forces[N,3])."""
        ...
    def force_with_uncertainty(
        self,
        positions: NDArray[np.float64],
        atomic_numbers: NDArray[np.int32],
        box: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64], float, float]:
        """Evaluate energy, forces, and both noise channels. Returns (energy,
        forces[N,3], energy_noise_rms, force_noise_rms).
        """
        ...

class NoiseFloorReport:
    """Condition-floored noise and certificate gap of a trained model."""

    sigma2_requested: float
    sigma2_floored: float
    certificate_gap: float
    sigma2_interval: float
    floor_active: bool
    certified: bool

class RgpotGPSurface:
    """Trained GPRidge posterior mean; prefer ``GaussianProcess.as_rgpot``."""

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
    ) -> dict[str, Any]:
        """Evaluate the rgpot surface and return energy, forces and variance."""
        ...
    def surface_epoch(self) -> int:
        """Return the surface epoch for cache invalidation.

        It changes when the source changes or the active model is refactored.
        """
        ...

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
    """Result of ARD grid search."""

    best_lengthscales: list[float]
    best_noise: float
    best_likelihood: float
    best_prefactor: float
    total_evaluations: int
    def valid(self) -> bool:
        """Whether the search actually found a usable point."""
        ...

def pair_distance_matrix(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    atoms_config: AtomsConfiguration,
    lengthscales: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the production inverse-pair-distance matrix between coordinate
    rows. Initialize atoms_config with initialize_atoms_config first.
    """
    ...

class ARDGridSearch:
    """Grid search over ARD lengthscales + noise."""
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
    ) -> ARDSearchResult:
        """Search for optimal (lengthscales, noise) using GP likelihood."""
        ...

class BMAPrediction:
    """Prediction result from Bayesian model averaging."""

    mean: NDArray[np.float64]
    variance: NDArray[np.float64]
    n_models: int

class BayesianModelAveraging:
    """Bayesian model averaging over hyperparameter grid."""
    def __init__(self) -> None: ...
    def set_grid(
        self,
        log_ls_min: float,
        log_ls_max: float,
        n_ls: int,
        log_noise_min: float,
        log_noise_max: float,
        n_noise: int,
    ) -> None:
        """Configure the hyperparameter grid."""
        ...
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
    ) -> None:
        """Evaluate likelihoods on the grid and compute posterior weights."""
        ...
    def predict(
        self,
        targets: NDArray[np.float64],
        kernel_builder: Callable[
            [float, float],
            tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
        ],
    ) -> BMAPrediction:
        """BMA-averaged prediction at test points."""
        ...
    def total_models(self) -> int:
        """Number of models with a stored posterior weight."""
        ...
    def weights(self) -> list[float]:
        """Access posterior weights (for testing parallel correctness)."""
        ...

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
    """Outcome of a posterior-derivative call."""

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
    def ok(self) -> bool:
        """True when the call succeeded."""
        ...

class HtstMode(IntEnum):
    """How an HTST half obtains its Hessian."""

    REFINED = 0
    MEASURED = 1
    SURROGATE = 2

class HtstKind(IntEnum):
    """Stationary point of a half (ABI 1.20)."""

    MINIMUM = 0
    SADDLE = 1

class HtstStatus(IntEnum):
    """Outcome of a half (ABI 1.20)."""

    OK = 0
    NOT_CONVERGED = 1
    WRONG_INDEX = 2
    UNAVAILABLE = 3

class HtstSource(IntEnum):
    """Where a half's Hessian came from (ABI 1.20)."""

    REFINED = 0
    MEASURED = 1
    STENCIL = 2
    SURROGATE = 3
    CONDITIONED = 4

class HtstPoint(IntEnum):
    """Which stationary point of a search a half belongs to."""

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
    """Low-level GP regression class. Most users want gpridge.GaussianProcess
    instead, which wraps this with an ASE-friendly interface."""

    def __init__(self) -> None: ...
    def initialize(
        self, parameters: dict[str, Any], atoms_config: AtomsConfiguration
    ) -> None:
        """Initialize the GP model with parameters and atomic configuration."""
        ...
    def set_hyperparameters(
        self,
        observations: Observation,
        atoms_config: AtomsConfiguration,
        update_sexpat: bool = True,
        update_const: bool = True,
        update_prior: bool = True,
    ) -> None:
        """Set hyperparameters from observations and atomic configuration."""
        ...
    def optimize(self, observations: Observation) -> None:
        """Optimize hyperparameters. Releases the GIL during computation."""
        ...
    def train_marginal_likelihood(self, observations: Observation) -> dict[str, Any]:
        """Fit by prior-free Gaussian marginal likelihood and return the fit
        report plus fitted length scales.
        """
        ...
    def append_fixed(
        self, observations: Observation, new_observations: Observation
    ) -> Observation:
        """Append new rows at fixed hyperparameters via a Cholesky block update
        and return the combined observation set.
        """
        ...
    def calibrate_forces(
        self, held_out: Observation, nominal_probability: float
    ) -> dict[str, Any]:
        """Evaluate held-out force residual calibration."""
        ...
    def calibrate_loo(self, nominal_probability: float) -> dict[str, Any]:
        """Evaluate closed-form leave-one-out calibration on fitted channels."""
        ...
    def update(
        self,
        observations: Observation,
        new_observations: Observation,
        atoms_config: AtomsConfiguration,
    ) -> Observation:
        """Append new observations to a copy of observations and retrain."""
        ...
    def calculate_potential(self, observation: Observation) -> None:
        """Predict energy and gradient in physical units for the given
        observation (in-place). Energies are left with shape (n_queries, 1).
        """
        ...
    def calculate_variance(self, observation: Observation) -> None:
        """Predict variance in physical units for the given observation
        (in-place). Energy variances are left with shape (n_queries, 1).
        """
        ...
    def _predict_mean_observation(self, observation: Observation) -> None: ...
    def _predict_variance_observation(self, observation: Observation) -> None: ...
    def predict(
        self, positions: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict energy and gradient arrays for row-major coordinates. Energy has shape (n_queries, 1)."""
        ...
    def predict_variance(
        self, positions: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict energy and gradient variance arrays for row-major coordinates. Energy variance has shape (n_queries, 1)."""
        ...
    def predict_full(
        self, positions: NDArray[np.float64]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Predict energy, gradient, and their variances in one call. Energies and energy variances have shape (n_queries, 1)."""
        ...
    def predict_batch(
        self,
        positions: NDArray[np.float64],
        with_variance: bool = True,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
    ]:
        """Batch predict energies, gradients, and optional variances for
        positions shaped (n_queries, n_coords).
        """
        ...
    def set_uncertainty_mode(self, mode: UncertaintyMode) -> None:
        """Select MAP / BMA / LAPLACE / LAPLACE_SLICE / EB / SVGD as the
        posterior estimator.
        """
        ...
    def set_use_alpha_k_predict_mean(self, enabled: bool) -> None:
        """Enable the alpha-K contraction for MAP mean prediction."""
        ...
    def get_use_alpha_k_predict_mean(self) -> bool:
        """Return whether the alpha-K MAP mean contraction is enabled."""
        ...
    def set_use_alpha_k_laplace_mean(self, enabled: bool) -> None:
        """Enable the alpha-K contraction for Laplace-mixture mean prediction."""
        ...
    def get_use_alpha_k_laplace_mean(self) -> bool:
        """Return whether the alpha-K Laplace-mixture mean contraction is
        enabled.
        """
        ...
    def set_laplace_skip_scg_threshold(self, threshold: float) -> None:
        """Set the Laplace shift threshold that skips hyperparameter SCG."""
        ...
    def get_laplace_skip_scg_threshold(self) -> float:
        """Return the Laplace shift threshold for skipping SCG."""
        ...
    def set_objective_stationarity_skip_auto(self, enabled: bool) -> None:
        """Use the optimizer step tolerance as the stationarity-skip threshold."""
        ...
    def get_objective_stationarity_skip_auto(self) -> bool:
        """Return whether the automatic stationarity-skip threshold is enabled."""
        ...
    def set_use_training_geometry_handle(self, enabled: bool) -> None:
        """Route hyperparameter objective calls through the cached training
        geometry handle.
        """
        ...
    def get_use_training_geometry_handle(self) -> bool:
        """Return whether cached training geometry is enabled."""
        ...
    def set_profile_predict_mean(self, enabled: bool) -> None:
        """Enable predict-mean timing accumulation."""
        ...
    def get_profile_predict_mean(self) -> bool:
        """Return whether predict-mean timing is enabled."""
        ...
    def set_profile_energy_split(self, enabled: bool) -> None:
        """Enable energy timing split output."""
        ...
    def get_profile_energy_split(self) -> bool:
        """Return whether energy timing splits are enabled."""
        ...
    def set_profile_gradient_split(self, enabled: bool) -> None:
        """Enable gradient timing split output."""
        ...
    def get_profile_gradient_split(self) -> bool:
        """Return whether gradient timing splits are enabled."""
        ...
    def set_log_training_geometry(self, enabled: bool) -> None:
        """Enable training geometry diagnostic logging."""
        ...
    def get_log_training_geometry(self) -> bool:
        """Return whether training geometry diagnostic logging is enabled."""
        ...
    def set_log_rank_block_cholesky(self, enabled: bool) -> None:
        """Deprecated compatibility setter. True emits a warning and is ignored."""
        ...
    def get_log_rank_block_cholesky(self) -> bool:
        """Deprecated compatibility getter; always returns false."""
        ...
    def set_scalapack_block_size(self, block_size: int) -> None:
        """Set the requested ScaLAPACK block size."""
        ...
    def get_scalapack_block_size(self) -> int:
        """Return the requested ScaLAPACK block size."""
        ...
    def set_scalapack_nprow(self, nprow: int) -> None:
        """Set the requested ScaLAPACK process-grid row count."""
        ...
    def get_scalapack_nprow(self) -> int:
        """Return the requested ScaLAPACK process-grid row count."""
        ...
    def set_cutlass_plugin_path(self, path: str) -> None:
        """Set the CUTLASS GEMM plugin path."""
        ...
    def get_cutlass_plugin_path(self) -> str:
        """Return the CUTLASS GEMM plugin path."""
        ...
    def set_use_psis_laplace(self, enabled: bool) -> None:
        """Enable PSIS-Laplace importance-weighted variance mixture inside the
        LAPLACE_SLICE arm.
        """
        ...
    def set_use_psis_deterministic_grid(self, enabled: bool) -> None:
        """Use the deterministic axial-grid sampler for PSIS-Laplace
        (np-reproducible).
        """
        ...
    def set_use_delta_method(self, enabled: bool) -> None:
        """Enable the analytical INLA-Delta variance estimator (replaces per-call
        slice / sampling burst).
        """
        ...
    def set_delta_uh_min_diag(self, v: float) -> None:
        """Conditioning gate on the DELTA correction: skip the alpha-K Hessian
        Laplace term when min(diag(U_H)) < v. Default 1e-6; <= 0 disables.
        """
        ...
    def set_delta_max_ratio(self, v: float) -> None:
        """Magnitude cap on the DELTA correction: per-query delta_var clipped to
        v * magnSigma2. Default 100.0; <= 0 disables.
        """
        ...
    def set_hssvd_backend(self, enabled: bool) -> None:
        """Enable the HS-SVD stable-basis solver backend."""
        ...
    def get_hssvd_backend(self) -> bool:
        """Return whether the HS-SVD stable-basis backend is enabled."""
        ...
    def set_rigid_null_deflation(self, enabled: bool) -> None:
        """Enable or disable rigid-motion nullspace deflation on training
        factorizations.
        """
        ...
    def rigid_null_deflation_enabled(self) -> bool:
        """Return whether rigid-motion nullspace deflation is enabled."""
        ...
    def set_prior_mean_potential(self, spec: str) -> None:
        """Rgpot potential used as the residual prior mean.

        Empty clears it. Combining it with the ZBL or Morse prior mean
        raises ``InvalidArgumentError`` and leaves the previous mean.
        """
        ...
    def set_fit_rows(self, rows: int) -> None:
        """Set how many training observations the hyperparameter fit uses at
        most. 0 fits on every one, and the fit is then independent of their
        order. The posterior always uses every observation.
        """
        ...
    def get_fit_rows(self) -> int:
        """Number of training observations the next hyperparameter fit uses at
        most, 0 for every one.
        """
        ...
    def set_disable_output_normalization(self, enabled: bool) -> None:
        """Disable output target normalization for stable-basis runs."""
        ...
    def set_rff_features_requested(self, n_features: int) -> None:
        """Set the Random Fourier Feature count for the RFF-routed mean predict
        path (0 disables; layered ON TOP of LAPLACE_SLICE).
        """
        ...
    def enable_rff_feature_selection(self, force_tol_fraction: float = 0.0) -> None:
        """Select the feature count by held-out validation. A fraction of 0
        derives the force tolerance from the gradient noise.
        """
        ...
    def rff_feature_selection_auto(self) -> bool:
        """True when automatic feature selection is enabled."""
        ...
    def rff_feature_selection(self) -> RFFFeatureSelection:
        """The stored automatic-selection report."""
        ...
    def set_hyperparameter_optimization_mode(
        self, mode: HyperparameterOptimizationMode
    ) -> None:
        """Select SCG (default) or INLA hyperparameter optimiser."""
        ...
    def set_sigma2(
        self, sigma2: float, observations: Observation | None = None
    ) -> None:
        """Set a positive finite likelihood noise variance and refresh the
        posterior when observations are provided.
        """
        ...
    def get_sigma2(self) -> float:
        """Fitted physical output-noise variance (sigma2)."""
        ...
    def n_lengthscales(self) -> int:
        """Number of kernel lengthscale parameters."""
        ...
    def fit_iterations(self) -> int:
        """Optimizer iterations the last fit ran: rgmin's SCG steps plus the
        L-BFGS fallback steps that finish a stalled rgmin SCG fit. After a
        restarted marginal-likelihood fit the count covers both passes. An
        INLA train counts the Newton steps of that mode search instead. A
        chemistry-factorized grid that selects a scale reports zero rgmin
        steps. An atomic-environment fit reports that optimizer's steps.
        """
        ...
    def fit_restarts(self) -> int:
        """Restarts the last fit needed: 1 after a restarted marginal-likelihood
        fit, otherwise 0.
        """
        ...
    def fit_stop_reason(self) -> str:
        """Why the last fit stopped: budget, library, restored scg point,
        wall-clock limit, non-finite marginal likelihood, or unset. An INLA
        train uses budget when its Newton search uses the step cap without
        meeting its gradient tolerance, and library otherwise: that test
        stopped it, or it failed before the cap. A chemistry-factorized grid
        that selects a scale reports library. An atomic-environment fit
        reports budget or library for that optimizer.
        """
        ...
    def fit_kept(self) -> tuple[bool, str, float, list[float]]:
        """Whether the last train kept its length scales, the stop reason,
        the last likelihood and those scales.
        """
        ...
    def predict_hessian(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        """Symmetric posterior-mean Hessian (n_coords x n_coords) at positions. A
        length other than the trained coordinate count raises
        InvalidArgumentError before any Hessian product. A prepared HS-SVD
        block that does not apply raises UnsupportedError and returns no
        matrix.
        """
        ...
    def predict_hessian_action(
        self,
        positions: NDArray[np.float64],
        direction: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """One action of the posterior-mean Hessian: H(positions) @ direction.
        positions must have the trained coordinate count.
        """
        ...
    def predict_energy_variance_interval(
        self, positions: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Certified energy-variance enclosure (lower, upper) at each row of
        positions.
        """
        ...
    def noise_floor_report(self) -> NoiseFloorReport:
        """Condition-floored noise, certificate gap and interval noise of the
        trained model.
        """
        ...
    def prediction_supported(
        self,
        positions: NDArray[np.float64],
        atoms_config: AtomsConfiguration,
        observations: Observation,
    ) -> bool:
        """Whether the trained prediction kernel supports the query geometry."""
        ...
    def prediction_factors(
        self, positions: NDArray[np.float64]
    ) -> tuple[
        float,
        float,
        float,
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Return (energy, scale, mean, kstar, weights) for one energy
        prediction.
        """
        ...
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
    def set_noise_sigma2(self, sigma2: float) -> None:
        """Set sigma2 value."""
        ...
    def set_optimize_noise(self, enabled: bool) -> None:
        """Let the optimizer move the likelihood noise variance (NLML only)."""
        ...
    def get_hyperparameter_objective_mode(self) -> HyperparameterObjectiveMode:
        """The objective the hyperparameters are fitted on."""
        ...
    def set_hyperparameter_objective_mode(
        self, mode: HyperparameterObjectiveMode
    ) -> None:
        """Objective the hyperparameters are fitted on."""
        ...
    def set_model_profile(self, profile: GPModelProfile) -> None:
        """Apply a kernel/prior profile (chemgp, gprd_zbl, extended)."""
        ...
    def get_use_ff_prior_mean(self) -> bool:
        """Whether the Teng/Bao first-level Morse force-field prior mean is enabled."""
        ...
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
    def failed_optimizer(self) -> bool:
        """True if the hyperparameter optimizer failed to converge."""
        ...
    def get_num_potential_calls(self) -> int:
        """Return the number of potential evaluations during optimization."""
        ...
    def mean_hessian_batch(
        self,
        points: NDArray[np.float64],
        options: DerivativeOptions | None = None,
        residuals: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, DerivativeReport]:
        """Exact posterior-mean Hessians (B, d, d) at the rows of points."""
        ...
    def mean_hessian_action_batch(
        self,
        points: NDArray[np.float64],
        vectors: NDArray[np.float64],
        options: DerivativeOptions | None = None,
    ) -> tuple[NDArray[np.float64], DerivativeReport]:
        """Posterior-mean Hessian actions for vectors of shape (B, k, d)."""
        ...
    def hessian_bilinear_covariance(
        self,
        points: NDArray[np.float64],
        left: NDArray[np.float64],
        right: NDArray[np.float64],
        options: DerivativeOptions | None = None,
    ) -> tuple[NDArray[np.float64], DerivativeReport]:
        """Posterior covariance of v_i^T H w_j per point (an estimate)."""
        ...
    def hessian_trace_variance(
        self,
        points: NDArray[np.float64],
        weights: NDArray[np.float64],
        options: DerivativeOptions | None = None,
    ) -> tuple[NDArray[np.float64], DerivativeReport]:
        """Posterior variance of tr(A dH) per point (an estimate)."""
        ...
    def posterior_variance_batch(
        self, points: NDArray[np.float64], options: DerivativeOptions | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], DerivativeReport]:
        """Posterior energy and gradient variance at the rows of points."""
        ...
    def posterior_covariance_batch(
        self, points: NDArray[np.float64], options: DerivativeOptions | None = None
    ) -> tuple[NDArray[np.float64], DerivativeReport]:
        """Joint latent posterior covariance of energies and gradients."""
        ...
    def condition_fixed(
        self,
        training: Observation,
        added: Observation,
        queries: NDArray[np.float64],
        options: DerivativeOptions | None = None,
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
    def set_hyperprior_parameters(self, a: float, b: float) -> None:
        """Set inverse-gamma hyperprior shape (a) and scale (b)."""
        ...
    def get_hyperprior_a(self) -> float:
        """Get inverse-gamma shape parameter."""
        ...
    def get_hyperprior_b(self) -> float:
        """Get inverse-gamma scale parameter."""
        ...
    def get_tp_prefactor(self) -> float:
        """Get the TP prefactor (signal variance estimate from hyperprior)."""
        ...

class GPNEBConfig:
    """Configuration for the low-level GP-NEB driver."""

    mode: NEBMode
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
    lbfgs_newton_agreement: float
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
    use_rigid_null_deflation: bool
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
    def prior_observations(self) -> int:
        """Rows loaded from a seed. They are not included in ``oracle_calls``."""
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
    def index_checked(self) -> bool:
        """The vibrational-index gate ran on this result."""
        ...
    @property
    def index_refused(self) -> bool:
        """A force-quiet point failed the index-1 gate, and no budget remains or the band shows no way on."""
        ...
    @property
    def index_continue(self) -> bool:
        """The gate stepped the climbing image; the caller resumes the search."""
        ...
    @property
    def index_unresolved(self) -> int:
        """The `index_unresolved` member of `GPNEBResult`."""
        ...
    @property
    def index_resolution(self) -> float:
        """The `index_resolution` member of `GPNEBResult`."""
        ...
    @property
    def index_gate_true_calls(self) -> int:
        """True-surface force evaluations spent by the gate."""
        ...
    @property
    def fixed_theta_refreshes(self) -> int:
        """The `fixed_theta_refreshes` member of `GPNEBResult`."""
        ...
    @property
    def returned_true_force(self) -> float:
        """Oracle force, in the stopping norm, at the geometry in
        `max_energy_image`.
        """
        ...
    @property
    def force_stop_hand_off(self) -> bool:
        """The climbing image and any measured stencil are the saddle stage's
        starting point.
        """
        ...
    @property
    def force_stop_deferred(self) -> bool:
        """The saddle owns the index. This stage did not measure a stencil."""
        ...
    @property
    def force_stop_inconclusive(self) -> bool:
        """The stencil was measured and did not resolve an index."""
        ...
    @property
    def force_stop_displacement(self) -> float:
        """The `force_stop_displacement` member of `GPNEBResult`."""
        ...
    @property
    def force_stop_center_reused(self) -> bool:
        """The `force_stop_center_reused` member of `GPNEBResult`."""
        ...
    @property
    def force_stop_wall_s(self) -> float:
        """The `force_stop_wall_s` member of `GPNEBResult`."""
        ...
    @property
    def force_stop_negative_upper(self) -> float:
        """A bound that fixed the index (certifyAdaptiveStencilIndex)."""
        ...
    @property
    def force_stop_positive_lower(self) -> float:
        """A bound that fixed the index (certifyAdaptiveStencilIndex)."""
        ...
    @property
    def force_stop_negative_pair_upper(self) -> float:
        """A bound that fixed the index (certifyAdaptiveStencilIndex)."""
        ...
    @property
    def force_stop_refinement_recorded(self) -> bool:
        """The `force_stop_refinement_recorded` member of `GPNEBResult`."""
        ...
    @property
    def force_stop_refinement_higher_order(self) -> bool:
        """The `force_stop_refinement_higher_order` member of `GPNEBResult`."""
        ...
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
    def reverse_barrier_energy(self) -> float:
        """Reverse barrier, E_saddle - E_product (image[N-1])."""
        ...
    @property
    def ci_barrier_energy(self) -> float:
        """The band's own saddle, retained when dimer refinement later overwrites
        barrier_energy / reverse_barrier_energy with the refined saddle's.
        """
        ...
    @property
    def ci_reverse_barrier_energy(self) -> float:
        """The band's own reverse barrier, retained when dimer refinement overwrites reverse_barrier_energy."""
        ...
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
    def ci_index_evaluated(self) -> bool:
        """Climbing-image index certificate (see certifyClimbingImageIndex)."""
        ...
    @property
    def refinements(self) -> int:
        """Number of band refinements (image doublings) folded into this result."""
        ...
    @property
    def band_certificate_evaluated(self) -> bool:
        """Band discretization certificate on the returned band (leak and
        chord-perpendicular residual at the climbing-image neighbours).
        """
        ...
    @property
    def band_certificate_holds(self) -> bool:
        """Whether the band discretization certificate holds."""
        ...
    @property
    def band_certificate_leak(self) -> float:
        """Leak of the band discretization certificate at the climbing-image neighbours."""
        ...
    @property
    def band_certificate_residual(self) -> float:
        """Chord-perpendicular residual of the band discretization certificate at the climbing-image neighbours."""
        ...
    @property
    def band_midpoint_evaluated(self) -> bool:
        """Whether certifyBandMidpoints evaluated the returned band."""
        ...
    @property
    def band_midpoint_holds(self) -> bool:
        """Whether each segment midpoint energy upper bound is at most the climbing-image energy."""
        ...
    @property
    def band_midpoint_excess(self) -> float:
        """Mean E_mid - E_ci (eV) on the segment with the highest energy upper bound."""
        ...
    @property
    def band_midpoint_segment(self) -> int:
        """Index of the segment with the highest energy upper bound, or -1 when none."""
        ...
    @property
    def ci_index_certified(self) -> bool:
        """Climbing-image index certificate (see certifyClimbingImageIndex)."""
        ...
    @property
    def ci_index_attempts(self) -> int:
        """Climbing-image index certificate (see certifyClimbingImageIndex)."""
        ...
    @property
    def ci_index_oracle_calls(self) -> int:
        """Climbing-image index certificate (see certifyClimbingImageIndex)."""
        ...
    @property
    def ci_index_curvature1(self) -> float:
        """Climbing-image index certificate (see certifyClimbingImageIndex)."""
        ...
    @property
    def ci_index_curvature2(self) -> float:
        """Climbing-image index certificate (see certifyClimbingImageIndex)."""
        ...
    @property
    def ci_index_verified(self) -> bool:
        """Climbing-image index certificate (see certifyClimbingImageIndex)."""
        ...
    @property
    def ci_index_residual1(self) -> float:
        """Climbing-image index certificate (see certifyClimbingImageIndex)."""
        ...
    @property
    def ci_index_residual2(self) -> float:
        """Climbing-image index certificate (see certifyClimbingImageIndex)."""
        ...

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
    """Initial path construction for periodic local bands."""

    Linear = 0
    Idpp = 1
    Sidpp = 2

class LocalBandConfig:
    """Local-band configuration mirroring gpr_local_band_config_t."""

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
    """Periodic local-band configuration mirroring gpr_periodic_band_config_t."""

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
    and can resolve a borderline mode that ``0`` leaves unresolved. ``2`` runs
    rgsaddle block-Lanczos index certification. A local or
    periodic band takes ``LocalBandConfig.vibrational_stencil`` instead.
    ``gp_neb`` and ``run_ocineb`` take ``GPNEBConfig.vibrational_stencil`` and
    discard a pending request."""
    ...

def neb_request_rgmin_method(name: str) -> None:
    """Status: rgmin method of the next RGMIN_OPT band on this thread."""
    ...

def neb_request_restart(path: str) -> None:
    """Status: restart the next band from this archive."""
    ...

def build_report() -> str:
    """Library version, the commit when the build recorded one, and the
    versions of the linked libraries."""
    ...

def tile_threads() -> int:
    """Requested kernel-tile threads."""
    ...

def set_tile_threads(threads: int) -> None:
    """Status: kernel tile threads."""
    ...

class NamedPotential:
    """A named rgpot potential or a runtime engine library."""

    def __init__(self, name: str, parameters: str) -> None: ...
    def energy(
        self, positions: np.ndarray, atomic_nrs: np.ndarray, box: np.ndarray
    ) -> float:
        """Energy at flat positions with atomic numbers and a 9-vector box."""
        ...

def potential_from_name(name: str, parameters: str) -> NamedPotential:
    """Status: a named rgpot potential or a runtime engine library."""
    ...

def minimize_potential(
    pot: NamedPotential,
    atomic_nrs: np.ndarray,
    box: np.ndarray,
    x_init: np.ndarray,
    atoms: AtomsConfiguration,
    max_iter: int,
) -> tuple[list[float], float, list[float], bool, int]:
    """Status: gp_minimize on a named potential."""
    ...

def neb_search_potential(
    potential: PotentialWrapper,
    atomic_numbers: NDArray[np.int32],
    box: NDArray[np.float64],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int,
    config: GPNEBConfig | None = None,
) -> GPNEBResult:
    """Run gpr_neb_search_potential through a PotentialWrapper."""
    ...

def neb_search_gp_potential(
    potential: PotentialWrapper,
    atoms_config: AtomsConfiguration,
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int,
    config: GPNEBConfig | None = None,
    box: NDArray[np.float64] | None = None,
    gp_params: dict[str, Any] | None = None,
) -> GPNEBResult:
    """Run gpr_neb_search_gp_potential through a PotentialWrapper."""
    ...

def neb_search_local(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int = 8,
    atoms_config: AtomsConfiguration | None = None,
    box: NDArray[np.float64] | None = None,
    config: GPNEBConfig | None = None,
    local_config: LocalBandConfig | None = None,
    gp: Any | None = None,
    init_data: Any | None = None,
) -> GPNEBResult:
    """Run gpr_neb_search_local with optional atoms_config, box, config, and
    LocalBandConfig. ``gp`` and ``init_data`` seed the search.
    """
    ...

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
) -> GPNEBResult:
    """Run gpr_neb_search_local_potential through a PotentialWrapper."""
    ...

def neb_search_periodic(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int = 8,
    atoms_config: AtomsConfiguration | None = None,
    box: NDArray[np.float64] | None = None,
    periodic_config: PeriodicBandConfig | None = None,
    local_config: LocalBandConfig | None = None,
    gp: Any | None = None,
    init_data: Any | None = None,
) -> GPNEBResult:
    """Run gpr_neb_search_periodic with optional atoms_config, box,
    PeriodicBandConfig, and LocalBandConfig. ``gp`` and ``init_data`` seed
    the search.
    """
    ...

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
) -> GPNEBResult:
    """Run gpr_neb_search_periodic_potential through a PotentialWrapper."""
    ...

def gp_neb(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int,
    config: GPNEBConfig | None = None,
    gp_params: dict[str, Any] | None = None,
    atoms_config: AtomsConfiguration | None = None,
    policy: object | None = None,
    gp: Any | None = None,
    init_data: Any | None = None,
) -> GPNEBResult:
    """Run the gpr::neb::gpNEB driver. Config uses GPNEBConfig field
    initializers, not the gprn CLI defaults. ``policy`` is a training
    policy, or None for the engine's own decisions. ``gp`` and
    ``init_data`` seed the search."""
    ...

def run_ocineb(
    oracle: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    initial: NDArray[np.float64],
    final_state: NDArray[np.float64],
    n_images: int,
    config: GPNEBConfig | None = None,
    oci_config: OCINEBConfig | None = None,
    gp_params: dict[str, Any] | None = None,
    atoms_config: AtomsConfiguration | None = None,
    policy: object | None = None,
    gp: Any | None = None,
    init_data: Any | None = None,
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
    ) -> None:
        """Set up the dimer with a parameter dict and initial data."""
        ...
    def execute(self, potential: PotentialWrapper) -> None:
        """Run the dimer search. Releases the GIL while it runs.

        Raises ``InvalidArgumentError`` when the atoms configuration has no
        moving-atom set or the dimer separation is not positive."""
        ...
    def set_training_policy(self, policy: object | None) -> None:
        """Install a training policy for ``execute``. None restores the engine."""
        ...
    def set_max_observations(self, max_observations: int) -> None:
        """Bound the GP to that many configurations by FPS-EMD; 0 for none."""
        ...
    def max_observations(self) -> int:
        """Configurations the GP is bounded to, 0 for none."""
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
    def get_final_orientation(self) -> NDArray[np.float64]:
        """Final dimer orientation, the unstable mode, as a unit vector.

        Same length and ordering as :meth:`get_final_coord_of_mid_point`:
        moving atoms only, ``x1, y1, z1, ...``."""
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
    ) -> bool:
        """From a converged midpoint whose weak modes the complete stencil cannot
        certify positive (gprd --weak-mode-continuations): move `length` along
        the unit Cartesian `direction`, signed so the curvature rises, measure
        the point, and keep the refinement rows. The next execute() starts
        there. Releases the GIL.
        """
        ...
    def refine_saddle_from_measured_hessian(
        self,
        cartesian_hessian: NDArray[np.float64],
        potential: PotentialWrapper,
    ) -> bool:
        """From a converged midpoint with a soft second negative mode:
        partitioned rational-function steps on the oracle from the measured
        Hessian (eV/A^2) until the model has index one and the force is inside
        the tolerance. Releases the GIL.
        """
        ...
    def restart_from_higher_order_point(
        self,
        cartesian_hessian: NDArray[np.float64],
        kick: NDArray[np.float64],
        measured_rows: Observation,
        potential: PotentialWrapper,
    ) -> bool:
        """From a converged higher-order saddle: keep the measured rows along its
        weak negative mode, refit, and restart the order-one search one
        stencil separation along `kick`. Releases the GIL.
        """
        ...
    def get_gpr_model(self) -> GaussianProcessRegression | None:
        """The surrogate the search used, or ``None``."""
        ...
    def preserve_seed_kernel(self) -> None:
        """Keep a kernel installed from gp-state.npz through the next refit."""
        ...
    def set_profile_dimer_times(self, enabled: bool) -> None:
        """Enable dimer phase timing output."""
        ...
    def get_profile_dimer_times(self) -> bool:
        """Return whether dimer phase timing output is enabled."""
        ...
    def set_use_sella_internal(self, enabled: bool) -> None:
        """Use automatic redundant-internal Sella partitioned-RFO with analytic
        GP HVP for surrogate relaxation."""
        ...
    def get_use_sella_internal(self) -> bool:
        """Return whether automatic internal Sella surrogate relaxation is
        enabled."""
        ...
    def get_active_set_change_count(self) -> int:
        """Number of times activateFrozenAtoms grew the active frozen set (the
        bloat / stale-history stressor; CuH2-step demonstrator).
        """
        ...
    def get_active_frozen_count(self) -> int:
        """Current number of active frozen atoms."""
        ...
    atoms_config: AtomsConfiguration

# ---------- Runtime configuration and build introspection -----------

__version__: str

def set_linalg_threads(threads: int) -> None:
    """Set the worker budget per rank (``gprn --linalg-threads``).

    Call this before constructing models. Workers share tiles and panels.
    Each Eigen or OpenBLAS product uses one thread. This also sets the
    OpenMP team size. A value below 1 raises ``InvalidArgumentError``.
    """
    ...

def set_prior_mean_potential(spec: str) -> None:
    """Thread-local rgpot potential used as the residual prior mean.

    Empty clears it. A search that builds its own model reads it.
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

    A line gives the ABI stamp of the header that gpridge was built
    against, the stamp of the loaded library, and whether they agree.
    """
    ...

def component_registry() -> dict[str, Any]:
    """Canonical runtime component registry, its SHA-256, and components."""
    ...

def check_abi() -> None:
    """Raise ``ABIError`` naming both stamps when a loaded native library
    does not match the header that gpridge was built against."""
    ...

class SecantHessianMethod(IntEnum):
    """True-gradient secant update. ``BFGS`` keeps positive curvature and is
    the only method a minimization Newton seed accepts. ``SR1`` and
    ``Bofill`` keep indefinite curvature."""

    BFGS = 0
    SR1 = 1
    Bofill = 2

class SecantSeedStatus(IntEnum):
    """Why a secant Newton step was or was not used."""

    Seeded = 0
    NoAcceptedPair = 1
    DimensionMismatch = 2
    NoResolvedCurvature = 3
    NoCurrentDirection = 4
    NotPositiveDefinite = 5

class SecantHessianConfig:
    """True-force secant curvature for ``gp_minimize``. Every switch is off
    by default. ``quadratic_prior_mean`` installs the accepted secant as the
    GP prior mean and requires a finite oracle energy at the reference
    geometry."""

    method: SecantHessianMethod
    consistency_check: bool
    quadratic_prior_mean: bool
    seed_curvature: bool
    consistency_relative_tolerance: float
    finite_difference_step: float
    def __init__(self) -> None: ...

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
    secant: SecantHessianConfig
    def __init__(self) -> None: ...

class MinimizationResult:
    """Result of gp_minimize. ``x_final``, ``e_final``, and ``g_final`` are
    an exact oracle evaluation at ``x_final``; ``total_iterations`` counts
    inner surrogate steps taken across outer cycles."""

    @property
    def x_final(self) -> NDArray[np.float64]:
        """x_final, e_final and g_final are exact oracle values from an
        evaluation at x_final (never surrogate predictions or merged/averaged
        session rows).
        """
        ...
    @property
    def e_final(self) -> float:
        """x_final, e_final and g_final are exact oracle values from an
        evaluation at x_final (never surrogate predictions or merged/averaged
        session rows).
        """
        ...
    @property
    def g_final(self) -> NDArray[np.float64]:
        """x_final, e_final and g_final are exact oracle values from an
        evaluation at x_final (never surrogate predictions or merged/averaged
        session rows).
        """
        ...
    @property
    def converged(self) -> bool:
        """When converged, they are an oracle evaluation whose gradient norm is
        below conv_tol; otherwise they are the lowest-energy finite oracle
        evaluation of the run.
        """
        ...
    @property
    def oracle_calls(self) -> int:
        """The `oracle_calls` member of `MinimizationResult`."""
        ...
    @property
    def prior_observations(self) -> int:
        """Rows supplied by the caller. They are not included in oracle_calls."""
        ...
    @property
    def total_iterations(self) -> int:
        """Inner surrogate steps taken across outer cycles."""
        ...
    @property
    def secant_pairs(self) -> int:
        """Accepted true-force secant pairs."""
        ...
    @property
    def secant_update_failures(self) -> int:
        """Moved geometries whose secant update was refused."""
        ...
    @property
    def finite_difference_hvp_calls(self) -> int:
        """Forward force probes bought after a secant consistency mismatch."""
        ...
    @property
    def secant_curvature_seed_steps(self) -> int:
        """Inner steps that applied a secant Newton factor."""
        ...
    @property
    def secant_curvature_seed_refusals(self) -> int:
        """Inner steps whose secant Newton factor was refused."""
        ...
    @property
    def last_secant_seed_status(self) -> SecantSeedStatus:
        """Status of the latest secant Newton seed."""
        ...
    @property
    def last_secant_relative_error(self) -> float:
        """Relative mismatch of the latest secant consistency comparison."""
        ...
    @property
    def energy_trajectory(self) -> list[float]:
        """The `energy_trajectory` member of `MinimizationResult`."""
        ...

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
    def positions(self) -> NDArray[np.float64]:
        """Copy of the candidate coordinates, or an empty vector."""
        ...
    @property
    def hyperparameters(self) -> NDArray[np.float64]:
        """Copy of the packed hyperparameters, or an empty vector."""
        ...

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
    config: MinimizationConfig | None = None,
    policy: object | None = None,
    gp: Any | None = None,
    init_data: Any | None = None,
) -> MinimizationResult:
    """Run GP-accelerated geometry minimization. ``policy`` is a training
    policy, or None for the engine's own decisions. ``gp`` and ``init_data``
    are prior observations and are not counted as oracle calls. A prior
    row is not an energy_trajectory entry."""
    ...

def save_gp_state(
    path: str,
    gp: GaussianProcessRegression,
    observations: Observation,
    atoms: AtomsConfiguration,
) -> None:
    """Write a trained GP to ``gp-state.npz``."""
    ...

def load_gp_observations(path: str) -> Observation:
    """Read the observation rows of a ``gp-state.npz`` file."""
    ...

def apply_saved_gp_state(gp: GaussianProcessRegression, path: str) -> None:
    """Install the fitted kernel of a ``gp-state.npz`` onto an initialized model."""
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
    options: HtstOptions | None = None,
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
    options: HtstOptions | None = None,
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
