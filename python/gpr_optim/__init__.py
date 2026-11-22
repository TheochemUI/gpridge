# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Python API for gpr_optim.

One-call searches (:mod:`gpr_optim.search`)::

    result = gpr_optim.neb("reactant.con", "product.con", EMT())
    saddle = gpr_optim.dimer(result)         # warm-started from the band
    minimum = gpr_optim.minimize(atoms, EMT())

ASE / pyeonclient overlay entrypoints:

  - ``gpr_optim.gp.GaussianProcess`` -- GP surrogate (ASE Calculator-shaped).
  - ``gpr_optim.session.GPNEBSession`` -- step surface: interpolate /
    prepare / compute / apply (mirrors pyeonclient NEB composition).
  - ``gpr_optim.neb.GPNEB`` -- list-of-images driver (facade over Session).
  - ``gpr_optim.dimer.GPDimer`` -- single-saddle driver.
  - ``gpr_optim.ase_bridge`` / ``gpr_optim.pyeon_bridge`` -- Atoms and
    optional Matter path-matrix + oracle wiring.

``GPNEB`` and ``GPDimer`` accept ASE-style ``logfile=`` / ``trajectory=``
and ``attach()``, stepping once per oracle call. Library errors derive
from ``gpr_optim.GPRidgeError`` (``gpr_optim.errors``), and
``gpr_optim.__version__`` is the library version.

Layered-chain configuration lives on the GP via
``gpr_optim.surrogate.Surrogate`` (immutable fluent builder).

Example::

    from metatomic.torch.ase_calculator import MetatomicCalculator
    from gpr_optim.gp import GaussianProcess
    from gpr_optim.neb import GPNEB
    from gpr_optim.dimer import GPDimer

    petmad = MetatomicCalculator("model.pt")  # an exported model file
    gp = GaussianProcess(
        uncertainty='laplace',
        psis=True,
        psis_deterministic=True,
        use_delta=True,
        rff_features=512,
        hyperparameters='inla',
    )

    # NEB: builds + fits gp. Omitting model_profile leaves the library
    # profile. This example keeps the layered chain above, so it names extended.
    # reactant and product are ase.Atoms with the same atoms in the same
    # order. The list holds the reactant, eight copies for the images between
    # the endpoints, and the product; interpolate() fills the copies.
    images = [reactant] + [reactant.copy() for _ in range(8)] + [product]
    neb = GPNEB(images, oracle=petmad, gp=gp, climb=True,
                model_profile='extended', use_idpp=True)
    neb.interpolate('idpp')
    neb.run(fmax=0.05, steps=500)

    # Dimer: SAME gp, warm-started
    dimer = GPDimer(neb.images[neb.max_energy_image], oracle=petmad, gp=gp,
                    model_profile='extended')
    dimer.run(fmax=0.01)

The low-level nanobind objects (``GaussianProcessRegression``,
``AtomicDimer``, ``Observation``, etc.) remain available for users
who need direct C++ access; see the ``_core`` module.
"""

# Everything below reaches the compiled _core extension, directly or
# through a submodule. The learning engine does not: gpr_optim.engine
# and gpr_optim.ase_active_gp talk to libgpr_engine.so over ctypes, and
# an ASE or eOn user who only wants the surrogate should not have to
# build a nanobind extension to import it. Hold the failure instead of
# raising it at import, and re-raise the original on first use of a name
# that needed it, so a genuinely broken build still says why.
import os as _os

from gpr_optim._version import resolve_version as _resolve_version
from gpr_optim.errors import (
    ABIError,
    AllocationError,
    CholeskyError,
    EngineError,
    GPRidgeError,
    InternalError,
    InvalidArgumentError,
    NotConvergedError,
    NotTrainedError,
    NullHandleError,
    OptimizerError,
    OracleError,
    SizeLimitError,
    UnsupportedError,
    status_name,
)

if _build_ext_dir := _os.environ.get("GPR_PYTHON_BUILD_DIR"):
    __path__.append(_build_ext_dir)
del _os

__version__ = _resolve_version()

_core_import_error = None
try:
    from gpr_optim.baker_board import (
        production_baker_gpneb_config,
        production_baker_high_level_kwargs,
        production_baker_nimages,
    )
    from gpr_optim._core import (
        ARDGridSearch,
        ARDSearchResult,
        AtomicDimer,
        AtomsConfiguration,
        AcquisitionType,
        BandEngineKind,
        BayesianModelAveraging,
        BayesianQuadrature,
        BQConfig,
        BQBasis,
        BQHyperMode,
        BQIntegralReport,
        BQKernel,
        BQMeasure,
        BQUncertainty,
        BMAPrediction,
        ConvergenceNorm,
        DebugLevels,
        DistanceMetricType,
        FrozenAndMovingAtoms,
        GaussianProcessRegression,
        GPNEBConfig,
        GPNEBStopReason,
        HyperparameterObjectiveMode,
        HyperparameterOptimizationMode,
        GPModelProfile,
        Image,
        LinalgMode,
        LocalBandConfig,
        MinimizationConfig,
        MinimizationResult,
        NEBMode,
        NEBPath,
        OCINEBConfig,
        Observation,
        OptimizationAlgorithms,
        PeriodicBandConfig,
        PeriodicBandInitial,
        PotentialWrapper,
        PriorBase,
        StudentTProcessRegression,
        PriorGaussian,
        PriorLogNormal,
        PriorLogUnif,
        PriorSqrtt,
        PriorT,
        PriorUnif,
        RgpotGPSurface,
        UncertaintyMode,
        _validate_parameters,
        abi_report,
        apply_search_preset,
        abi_version,
        backend_name,
        backend_requires_mpi,
        check_abi,
        check_model_package,
        gp_minimize,
        PolicyCandidate,
        PolicyState,
        initialize_atoms_config,
        linalg_mode,
        mpi_initialized,
        mpi_world_rank,
        mpi_world_size,
        neb_idpp_collective_path,
        neb_idpp_path,
        neb_linear_path,
        neb_request_index_certificate,
        neb_request_sidpp,
        neb_request_model_profile,
        neb_search_gp_potential,
        neb_search_local,
        neb_search_local_potential,
        neb_search_periodic,
        neb_search_periodic_potential,
        neb_search_potential,
        neb_sidpp_geodesic_path,
        neb_sidpp_path,
        omp_max_threads,
        set_library_serial,
        set_linalg_mode,
        set_linalg_threads,
        pair_distance_matrix,
        potential_leps,
        potential_lj,
        potential_muller_brown,
        search_preset,
        set_training_product,
        train_phase_read,
        train_phase_read_leaves,
        train_phase_reset,
        training_product_configured,
        version_components,
    )
    from gpr_optim._api import (
        default_parameters,
        default_gpr_parameters,
        from_rgpot,
        preset_parameters,
        run_dimer,
    )
    from gpr_optim._adapters import (
        ase_potential,
        atoms_config_from_ase,
        observation_from_ase,
    )
    from gpr_optim.ase_bridge import (
        apply_gpneb_result,
        apply_path_matrix,
        images_from_endpoints,
        make_atoms_configuration,
        neb_oracle_from_calculator,
        path_matrix_from_images,
    )
    from gpr_optim.policy import (
        DefaultPolicy,
        DistanceDedupPolicy,
        FreezeHyperparametersPolicy,
        SizeCapPolicy,
        VarianceThresholdPolicy,
    )
    from gpr_optim.session import GPNEBSession, map_acquisition

    # Public class-based API
    from gpr_optim.surrogate import Surrogate
    from gpr_optim.gp import (
        FitDiagnostics,
        GaussianProcess,
        NoiseReport,
        Prediction,
        TrainingSet,
    )
    from gpr_optim.neb import GPNEB, GPLocalBand, search_local, search_periodic
    from gpr_optim.dimer import GPDimer
    from gpr_optim._config import ResolvedConfig
    from gpr_optim.search import (
        DEFAULT_N_IMAGES,
        DimerResult,
        MinimizeResult,
        NEBResult,
        SearchResult,
        minimize,
    )

    # Legacy GPRCalculator stays for now (some code paths still reference
    # it). New code should construct GaussianProcess directly.
    from gpr_optim._calculator import GPRCalculator
except ImportError as exc:  # pragma: no cover - depends on the build
    _core_import_error = exc


def __getattr__(name):
    """Report the missing extension against the name that wanted it."""
    if _core_import_error is not None and name in __all__:
        raise AttributeError(
            f"gpr_optim.{name} needs the compiled _core extension, "
            "which failed to import; build the package with "
            "-Dwith_python=true. The engine and ASE calculator do not "
            "need it."
        ) from _core_import_error
    raise AttributeError(f"module 'gpr_optim' has no attribute '{name}'")


__all__ = [
    "__version__",
    # Exceptions (gpr_optim.errors)
    "GPRidgeError",
    "NullHandleError",
    "InvalidArgumentError",
    "NotTrainedError",
    "AllocationError",
    "CholeskyError",
    "OptimizerError",
    "NotConvergedError",
    "SizeLimitError",
    "OracleError",
    "UnsupportedError",
    "ABIError",
    "InternalError",
    "EngineError",
    "status_name",
    # New class-based API (preferred)
    "GaussianProcess",
    "TrainingSet",
    "NoiseReport",
    "FitDiagnostics",
    "Prediction",
    "GPDimer",
    "GPLocalBand",
    "search_local",
    "search_periodic",
    "GPNEB",
    "GPNEBSession",
    "Surrogate",
    "map_acquisition",
    # One-call searches (gpr_optim.search); gpr_optim.neb(...) and
    # gpr_optim.dimer(...) are the callable subpackages
    "neb",
    "dimer",
    "minimize",
    "SearchResult",
    "NEBResult",
    "DimerResult",
    "MinimizeResult",
    "ResolvedConfig",
    "DEFAULT_N_IMAGES",
    # Legacy
    "GPRCalculator",
    # Low-level nanobind bindings
    "ARDGridSearch",
    "ARDSearchResult",
    "AtomicDimer",
    "AtomsConfiguration",
    "AcquisitionType",
    "BandEngineKind",
    "BayesianModelAveraging",
    "BayesianQuadrature",
    "BQConfig",
    "BQBasis",
    "BQHyperMode",
    "BQIntegralReport",
    "BQKernel",
    "BQMeasure",
    "BQUncertainty",
    "BMAPrediction",
    "DebugLevels",
    "DistanceMetricType",
    "FrozenAndMovingAtoms",
    "GaussianProcessRegression",
    "GPNEBConfig",
    "GPNEBStopReason",
    "HyperparameterObjectiveMode",
    "HyperparameterOptimizationMode",
    "GPModelProfile",
    "Image",
    "LinalgMode",
    "LocalBandConfig",
    "MinimizationConfig",
    "MinimizationResult",
    "PeriodicBandConfig",
    "PeriodicBandInitial",
    "gp_minimize",
    "DefaultPolicy",
    "DistanceDedupPolicy",
    "FreezeHyperparametersPolicy",
    "PolicyCandidate",
    "PolicyState",
    "SizeCapPolicy",
    "VarianceThresholdPolicy",
    "neb_request_index_certificate",
    "neb_request_sidpp",
    "neb_request_model_profile",
    "neb_search_potential",
    "neb_search_gp_potential",
    "neb_search_local",
    "neb_search_local_potential",
    "neb_search_periodic",
    "neb_search_periodic_potential",
    "production_baker_gpneb_config",
    "production_baker_high_level_kwargs",
    "production_baker_nimages",
    "ConvergenceNorm",
    "NEBMode",
    "NEBPath",
    "OCINEBConfig",
    "Observation",
    "OptimizationAlgorithms",
    "PotentialWrapper",
    "PriorBase",
    "PriorGaussian",
    "PriorLogNormal",
    "PriorLogUnif",
    "PriorSqrtt",
    "PriorT",
    "PriorUnif",
    "RgpotGPSurface",
    "StudentTProcessRegression",
    "UncertaintyMode",
    # NEB path steps (nanobind; pyeonclient-style)
    "neb_linear_path",
    "neb_idpp_path",
    "neb_idpp_collective_path",
    "neb_sidpp_path",
    "neb_sidpp_geodesic_path",
    # Runtime configuration (gprn --linalg-mode, --linalg-threads,
    # --training-product-library) and build introspection
    "set_linalg_mode",
    "linalg_mode",
    "set_linalg_threads",
    "set_library_serial",
    "pair_distance_matrix",
    "set_training_product",
    "training_product_configured",
    "check_model_package",
    "backend_name",
    "backend_requires_mpi",
    "mpi_initialized",
    "mpi_world_rank",
    "mpi_world_size",
    "omp_max_threads",
    "abi_report",
    "apply_search_preset",
    "abi_version",
    "version_components",
    "check_abi",
    "train_phase_reset",
    "train_phase_read",
    "train_phase_read_leaves",
    "potential_lj",
    "potential_muller_brown",
    "potential_leps",
    "search_preset",
    # Functional helpers + ASE overlay
    "ase_potential",
    "atoms_config_from_ase",
    "path_matrix_from_images",
    "apply_path_matrix",
    "images_from_endpoints",
    "neb_oracle_from_calculator",
    "apply_gpneb_result",
    "make_atoms_configuration",
    "default_gpr_parameters",
    "default_parameters",
    "from_rgpot",
    "initialize_atoms_config",
    "observation_from_ase",
    "preset_parameters",
    "run_dimer",
    "_validate_parameters",
]
