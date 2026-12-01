# SPDX-License-Identifier: MIT
"""Experimental GP helpers for fitting instanton energies, forces and Hessians."""

import warnings

warnings.warn(
    "gpridge.instanton is experimental work in progress and its API may change. "
    "Use spectral-instanton for orbit and rate calculations.",
    UserWarning,
    stacklevel=2,
)
