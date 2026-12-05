# SPDX-License-Identifier: MIT
"""Experimental GP helpers for fitting instanton energies, forces and Hessians."""

import warnings

warnings.warn(
    "gpridge.instanton is experimental work in progress and its API may change. "
    "Use spectral-instanton for orbit and rate calculations.",
    UserWarning,
    stacklevel=2,
)

from .chirped_kernel import (  # noqa: E402
    ChirpSchedule,
    ChirpedPathHessianGP,
    chirped_action_bayesian_quadrature,
    goswami_factor_two_moment,
)

__all__ = [
    "ChirpSchedule",
    "ChirpedPathHessianGP",
    "chirped_action_bayesian_quadrature",
    "goswami_factor_two_moment",
]

