# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""Python API for gpr_optim.

ASE / pyeonclient overlay entrypoints:

  - ``gpr_optim.gp.GaussianProcess`` -- GP surrogate (ASE Calculator-shaped).
  - ``gpr_optim.session.GPNEBSession`` -- step surface: interpolate /
    prepare / compute / apply (mirrors pyeonclient NEB composition).
  - ``gpr_optim.neb.GPNEB`` -- list-of-images driver (facade over Session).
  - ``gpr_optim.dimer.GPDimer`` -- single-saddle driver.
  - ``gpr_optim.ase_bridge`` / ``gpr_optim.pyeon_bridge`` -- Atoms and
    optional Matter path-matrix + oracle wiring.

Layered-chain configuration lives on the GP via
``gpr_optim.surrogate.Surrogate`` (immutable fluent builder).

Example::

    from ase.io import read
    from metatomic.torch.ase_calculator import MetatomicCalculator
    from gpr_optim.gp import GaussianProcess
    from gpr_optim.neb import GPNEB
    from gpr_optim.dimer import GPDimer

    petmad = MetatomicCalculator('pet-mad-s-v1.5.0.pt')
    gp = GaussianProcess(
        uncertainty='laplace',
        psis=True,
        psis_deterministic=True,
        use_delta=True,
        rff_features=512,
        hyperparameters='inla',
    )

    # NEB: builds + fits gp
    images = [read('reactant.con')] + [read('reactant.con').copy()
                                        for _ in range(8)] + [read('product.con')]
    neb = GPNEB(images, oracle=petmad, gp=gp, climb=True)
    neb.interpolate('idpp')
    neb.run(fmax=0.05, steps=500)

    # Dimer: SAME gp, warm-started
    dimer = GPDimer(neb.images[neb.max_energy_image], oracle=petmad, gp=gp)
    dimer.run(fmax=0.01)

The low-level nanobind objects (``GaussianProcessRegression``,
``AtomicDimer``, ``Observation``, etc.) remain available for users
who need direct C++ access; see the ``_core`` module.
"""

from gpr_optim.baker_board import (
    production_baker_gpneb_config,
    production_baker_high_level_kwargs,
    production_baker_nimages,
)
from gpr_optim._core import (
    AtomicDimer,
    AtomsConfiguration,
    AcquisitionType,
    DebugLevels,
    DistanceMetricType,
    FrozenAndMovingAtoms,
    GaussianProcessRegression,
    GPNEBConfig,
    HyperparameterObjectiveMode,
    HyperparameterOptimizationMode,
    GPModelProfile,
    Image,
    NEBMode,
    NEBPath,
    OCINEBConfig,
    Observation,
    OptimizationAlgorithms,
    PotentialWrapper,
    PriorBase,
    StudentTProcessRegression,
    PriorGaussian,
    PriorLogNormal,
    PriorLogUnif,
    PriorSqrtt,
    PriorT,
    PriorUnif,
    UncertaintyMode,
    _validate_parameters,
    initialize_atoms_config,
    neb_idpp_collective_path,
    neb_idpp_path,
    neb_linear_path,
    neb_sidpp_geodesic_path,
    neb_sidpp_path,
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
from gpr_optim.session import GPNEBSession, map_acquisition

# Public class-based API
from gpr_optim.surrogate import Surrogate
from gpr_optim.gp import GaussianProcess, Prediction
from gpr_optim.neb import GPNEB
from gpr_optim.dimer import GPDimer

# Legacy GPRCalculator stays for now (some code paths still reference
# it). New code should construct GaussianProcess directly.
from gpr_optim._calculator import GPRCalculator

__all__ = [
    # New class-based API (preferred)
    "GaussianProcess",
    "Prediction",
    "GPDimer",
    "GPNEB",
    "GPNEBSession",
    "Surrogate",
    "map_acquisition",
    # Legacy
    "GPRCalculator",
    # Low-level nanobind bindings
    "AtomicDimer",
    "AtomsConfiguration",
    "AcquisitionType",
    "DebugLevels",
    "DistanceMetricType",
    "FrozenAndMovingAtoms",
    "GaussianProcessRegression",
    "GPNEBConfig",
    "HyperparameterObjectiveMode",
    "HyperparameterOptimizationMode",
    "GPModelProfile",
    "Image",
    "production_baker_gpneb_config",
    "production_baker_high_level_kwargs",
    "production_baker_nimages",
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
    "StudentTProcessRegression",
    "UncertaintyMode",
    # NEB path steps (nanobind; pyeonclient-style)
    "neb_linear_path",
    "neb_idpp_path",
    "neb_idpp_collective_path",
    "neb_sidpp_path",
    "neb_sidpp_geodesic_path",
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
