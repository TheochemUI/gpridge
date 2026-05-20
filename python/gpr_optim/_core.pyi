# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

# Type stubs for the nanobind-bound _core module. Hand-curated to cover
# the public surface; the underlying C++ classes ship richer
# functionality, but only the symbols listed here are part of the
# stable Python API.

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray


# ---------- Enums ----------------------------------------------------

class DistanceMetricType(IntEnum):
    EMD: DistanceMetricType
    EUCLIDEAN: DistanceMetricType
    PERIODIC: DistanceMetricType

class FrozenAndMovingAtoms(IntEnum):
    MOVING_ATOM: FrozenAndMovingAtoms
    FROZEN_ATOM: FrozenAndMovingAtoms

class DebugLevels(IntEnum):
    DEBUG_L0: DebugLevels
    DEBUG_L1: DebugLevels
    DEBUG_L2: DebugLevels

class OptimizationAlgorithms(IntEnum):
    SCG_opt: OptimizationAlgorithms
    INLA_opt: OptimizationAlgorithms

class UncertaintyMode(IntEnum):
    MAP: UncertaintyMode
    LAPLACE: UncertaintyMode
    LAPLACE_SLICE: UncertaintyMode
    EB: UncertaintyMode
    BMA: UncertaintyMode
    SVGD: UncertaintyMode

class HyperparameterOptimizationMode(IntEnum):
    SCG: HyperparameterOptimizationMode
    INLA: HyperparameterOptimizationMode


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

    def __init__(self) -> None: ...
    def clear(self) -> None: ...
    def count_moving_atoms(self) -> int: ...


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

ForceFn = Callable[
    [NDArray[np.float64], NDArray[np.int32], NDArray[np.float64]],
    tuple[NDArray[np.float64], float],
]

class PotentialWrapper:
    """Plug-in oracle wrapper. Constructed from a Python callable that
    returns (forces, energy) for a given (positions, atomic_nrs, box)."""

    def __init__(self, fn: ForceFn) -> None: ...


# ---------- Core models ---------------------------------------------

class GaussianProcessRegression:
    """Low-level GP regression class. Most users want gpr_optim.GaussianProcess
    instead, which wraps this with an ASE-friendly interface."""

    def __init__(self) -> None: ...
    def initialize(
        self, parameters: dict[str, Any], conf_info: AtomsConfiguration
    ) -> None: ...
    def set_hyperparameters(
        self,
        all_obs: Observation,
        conf_info: AtomsConfiguration,
        update_sexpat: bool = True,
        update_const: bool = True,
        update_sqrt_prior: bool = True,
    ) -> None: ...
    def optimize(self, observation: Observation) -> None: ...
    def calculate_potential(self, image1: Observation) -> None: ...
    def calculate_variance(self, image1: Observation) -> None: ...
    def _predict_mean_observation(self, image1: Observation) -> None: ...
    def _predict_variance_observation(self, image1: Observation) -> None: ...
    def predict(
        self, positions: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def predict_variance(
        self, positions: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def set_uncertainty_mode(self, mode: UncertaintyMode) -> None: ...
    def set_use_alpha_k_predict_mean(self, on: bool) -> None: ...
    def get_use_alpha_k_predict_mean(self) -> bool: ...
    def set_use_alpha_k_laplace_mean(self, on: bool) -> None: ...
    def get_use_alpha_k_laplace_mean(self) -> bool: ...
    def set_laplace_skip_scg_threshold(self, threshold: float) -> None: ...
    def get_laplace_skip_scg_threshold(self) -> float: ...
    def set_use_training_geometry_handle(self, on: bool) -> None: ...
    def get_use_training_geometry_handle(self) -> bool: ...
    def set_profile_predict_mean(self, on: bool) -> None: ...
    def get_profile_predict_mean(self) -> bool: ...
    def set_profile_energy_split(self, on: bool) -> None: ...
    def get_profile_energy_split(self) -> bool: ...
    def set_profile_gradient_split(self, on: bool) -> None: ...
    def get_profile_gradient_split(self) -> bool: ...
    def set_log_training_geometry(self, on: bool) -> None: ...
    def get_log_training_geometry(self) -> bool: ...
    def set_log_rank_block_cholesky(self, on: bool) -> None: ...
    def get_log_rank_block_cholesky(self) -> bool: ...
    def set_scalapack_block_size(self, block_size: int) -> None: ...
    def get_scalapack_block_size(self) -> int: ...
    def set_scalapack_nprow(self, nprow: int) -> None: ...
    def get_scalapack_nprow(self) -> int: ...
    def set_cutlass_plugin_path(self, path: str) -> None: ...
    def get_cutlass_plugin_path(self) -> str: ...
    def set_use_psis_laplace(self, on: bool) -> None: ...
    def set_use_psis_deterministic_grid(self, on: bool) -> None: ...
    def set_use_delta_method(self, on: bool) -> None: ...
    def set_rff_features_requested(self, n: int) -> None: ...
    def set_hyperparameter_optimization_mode(
        self, mode: HyperparameterOptimizationMode
    ) -> None: ...
    @property
    def failed_optimizer(self) -> bool: ...
    def get_num_potential_calls(self) -> int: ...

class StudentTProcessRegression(GaussianProcessRegression):
    """Student-t process variant with heavier-tailed observation noise."""
    def set_hyperprior_parameters(self, a: float, b: float) -> None: ...
    def get_hyperprior_a(self) -> float: ...
    def get_hyperprior_b(self) -> float: ...
    def get_tp_prefactor(self) -> float: ...


# ---------- Drivers --------------------------------------------------

class AtomicDimer:
    """Single-saddle dimer search driver. Lower level than GPDimer; takes a
    pre-built GaussianProcessRegression and a PotentialWrapper directly."""

    def __init__(
        self,
        parameters: dict[str, Any],
        gpr: GaussianProcessRegression,
        potential: PotentialWrapper,
        atoms_config: AtomsConfiguration,
    ) -> None: ...
    def run(self) -> int: ...
    def set_profile_dimer_times(self, on: bool) -> None: ...
    def get_profile_dimer_times(self) -> bool: ...


# ---------- Module-level helpers ------------------------------------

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
