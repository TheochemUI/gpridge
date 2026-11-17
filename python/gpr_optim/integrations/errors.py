# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Errors raised by the optional engine oracles.

A failed evaluation that the search can reject is not one of these
exceptions at the C buffer boundary: ``write_oracle`` and ``write_force``
catch them and write a non-finite energy. ``evaluate`` raises them so a
Python caller sees the reason.
"""

from __future__ import annotations


class IntegrationError(Exception):
    """Base for a rejected geometry, a closed oracle, or a failed evaluation."""


class GeometryError(IntegrationError):
    """Positions, cell, atom order, or fixed-atom data do not match the oracle."""


class UnsupportedUnits(IntegrationError):
    """The engine unit style has no conversion into eV and Angstrom."""


class LifecycleError(IntegrationError):
    """The oracle has been closed, or a context manager was entered twice."""


class EngineEvaluationError(IntegrationError):
    """The engine rejected this geometry and can be called again."""
