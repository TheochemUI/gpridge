# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The engine settings of :func:`~gpr_optim.neb`, :func:`~gpr_optim.dimer`
and :func:`~gpr_optim.minimize`.

A one-call search sets the engine settings that its arguments name and
leaves every other setting at the library default of the engine
configuration (``GPNEBConfig`` and ``OCINEBConfig`` for a band, the canonical
dimer parameters for a dimer, ``MinimizationConfig`` for a minimisation).
The defaults of :class:`~gpr_optim.session.GPNEBSession`, which differ from
the library in a few settings, do not apply to :func:`~gpr_optim.neb`.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from typing import Any

from gpr_optim.errors import InvalidArgumentError

# Attributes of GPNEBConfig that the one-call function sets itself: the band,
# its seed path and the progress report.
NEB_OWNED = frozenset({"mode", "has_initial_path", "n_atoms", "use_idpp", "verbose"})

# GPNEBConfig attributes that the Gaussian process object of the call sets.
# They follow a gp= argument that the caller passed.
GP_CHAIN_ATTRIBUTES = frozenset(
    {
        "uncertainty_mode",
        "use_psis_laplace",
        "use_psis_deterministic",
        "use_delta_method",
        "rff_features",
        "rff_force_tol_fraction",
        "use_hssvd_solver",
        "disable_output_normalization",
        "hyperparameter_mode",
    }
)

# One-call argument names whose engine attribute has another name.
ALIASES = {
    "fmax": ("conv_tol", "force_tolerance"),
    "steps": ("max_outer_iter", "max_iter"),
    "climbing": ("climbing_image",),
    "geometric_spring": ("use_geometric_spring",),
}


def covered_attributes(names, extra: frozenset = frozenset()) -> frozenset:
    """Engine attributes that the caller set through keyword arguments."""
    out = set(extra)
    for name in names:
        out.update(ALIASES.get(name, (name,)))
    return frozenset(out)


def _plain(value: Any) -> bool:
    return isinstance(value, (bool, int, float, str, enum.Enum))


def attributes(obj: Any) -> dict:
    """The scalar and enum attributes of a native configuration object.

    Arrays, lists and callables are left out: the one-call functions fill
    those from the geometry and the calculator.
    """
    out = {}
    for name in dir(type(obj)):
        if name.startswith("_"):
            continue
        try:
            value = getattr(obj, name)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            continue
        if _plain(value):
            out[name] = value
    return out


def set_attribute(obj: Any, name: str, value: Any) -> None:
    """Assign ``value`` to ``obj.name``; a string names an enum member."""
    try:
        current = getattr(obj, name)
    except AttributeError:
        raise InvalidArgumentError(
            f"{type(obj).__name__} has no setting {name!r}; the configuration "
            "was written for another version of gpr_optim"
        ) from None
    if isinstance(current, enum.Enum) and isinstance(value, str):
        members = type(current).__members__
        if value not in members:
            raise InvalidArgumentError(
                f"{name} must be one of {', '.join(members)}; got {value!r}"
            )
        value = members[value]
    try:
        setattr(obj, name, value)
    except TypeError:
        raise InvalidArgumentError(
            f"{name} cannot take {value!r} ({type(value).__name__}); the "
            f"current value is {current!r}"
        ) from None


def apply_attributes(obj: Any, values: Mapping, skip: frozenset = frozenset()) -> None:
    """Assign every entry of ``values`` that is not in ``skip``."""
    for name, value in values.items():
        if name not in skip:
            set_attribute(obj, name, value)


def library_band_settings() -> tuple[dict, dict]:
    """The attributes of a default ``GPNEBConfig`` and ``OCINEBConfig``.

    The climbing-image force tolerance follows the band tolerance, as in
    ``gprn``.
    """
    from gpr_optim._core import GPNEBConfig, OCINEBConfig

    gpneb = attributes(GPNEBConfig())
    ocineb = attributes(OCINEBConfig())
    ocineb["force_tolerance"] = gpneb["conv_tol"]
    return gpneb, ocineb


def seed_path_method(gpneb: Mapping) -> str:
    """The seed path that the band flags of a configuration select.

    The rule is that of ``GPNEB``, which ``gprn`` runs: the band is a linear
    interpolation unless ``use_idpp`` is set, and with ``use_idpp`` it is a
    sequential IDPP band when ``use_sidpp`` is set too.
    """
    if not gpneb.get("use_idpp", False):
        return "linear"
    if gpneb.get("use_sidpp", False):
        return "sidpp_geodesic" if gpneb.get("sidpp_geodesic", False) else "sidpp"
    return "idpp"
