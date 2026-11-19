# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Production Baker-24 classic board defaults for Python bindings.

Matches the ``gprn`` production command of the Baker-24 board:
``--gp-model-profile gprd_zbl``, the ``max_variance`` acquisition, no
minimum-mode following and 8 images. This module is a configuration surface
only and adds no algorithm.
"""

from __future__ import annotations

from typing import Any

from gpr_optim.errors import InvalidArgumentError

# ``--gp-model-profile`` spelling on the Baker production board:
# README.md, docs/orgmode/howto/gpneb.org, and
# bench/fireworks/scripts/baker_firetasks.py. The same token is the
# classic joint energy-force profile; it is not a rename of that profile.
PUBLICATION_MODEL_PROFILE = "gprd_zbl"
"""Model profile token of the published Baker board runs."""


def production_baker_gpneb_config(**overrides: Any):
    """Return a low-level ``GPNEBConfig`` with classic board pins.

    Parameters
    ----------
    **overrides : Any
        Field overrides applied after the board settings, by ``GPNEBConfig``
        field name. An unknown name raises ``AttributeError``.

    Returns
    -------
    gpr_optim.GPNEBConfig
    """
    from gpr_optim import (
        AcquisitionType,
        GPModelProfile,
        GPNEBConfig,
        NEBMode,
    )

    cfg = GPNEBConfig()
    cfg.mode = NEBMode.GP_OIE
    cfg.model_profile = GPModelProfile.GPRD_ZBL
    cfg.acquisition = AcquisitionType.MaxVariance
    cfg.verbose = False
    # Refinement can recover a coarse band that has not converged. A positive
    # band_certificate_force_scale explicitly requests a path-force threshold
    # in addition to the selected climbing-image convergence criterion.
    cfg.band_refinement_max = 1
    cfg.first_attempt_wall_seconds = 180.0
    # nimages is a path constructor argument, not always on config;
    # document 8 in helpers that build paths.
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise AttributeError(f"GPNEBConfig has no field {key!r}")
        setattr(cfg, key, value)
    return cfg


def production_baker_nimages() -> int:
    """Image count for the production Baker board (gprn default / docs)."""
    return 8


def resolve_model_profile(model_profile: Any):
    """Map a saddle-helper ``model_profile`` argument onto ``GPModelProfile``.

    ``None`` means the caller opted out: do not assign the config field,
    so the library default stays. Strings follow ``--gp-model-profile``
    (``gprd_zbl``, ``chemgp``, ``extended``, and the documented aliases).

    The Baker production board runs use ``gprd_zbl``, which is
    :data:`PUBLICATION_MODEL_PROFILE`. An unknown string raises
    :class:`~gpr_optim.errors.InvalidArgumentError`, a ``ValueError``.
    """
    if model_profile is None:
        return None
    from gpr_optim._core import GPModelProfile

    if isinstance(model_profile, GPModelProfile):
        return model_profile
    member_name = getattr(model_profile, "name", None)
    if isinstance(member_name, str) and hasattr(GPModelProfile, member_name):
        return getattr(GPModelProfile, member_name)
    key = str(model_profile).strip().lower().replace("-", "_")
    table = {
        "chemgp": GPModelProfile.CHEMGP,
        "chem_gp": GPModelProfile.CHEMGP,
        "gprd_zbl": GPModelProfile.GPRD_ZBL,
        "zbl": GPModelProfile.GPRD_ZBL,
        "extended": GPModelProfile.EXTENDED,
    }
    try:
        return table[key]
    except KeyError:
        raise InvalidArgumentError(
            f"unknown model_profile {model_profile!r}; expected one of "
            "gprd_zbl, chemgp, extended"
        ) from None


def production_baker_high_level_kwargs() -> dict[str, Any]:
    """Keyword defaults for ``gpr_optim.neb.GPNEB`` matching the board.

    High-level driver default acquisition is TPE. ``model_profile`` is
    repeated here so the board dict itself names
    :data:`PUBLICATION_MODEL_PROFILE`. Call sites that want the recorded
    board should pass these kwargs.
    """
    return {
        "acquisition": "max_variance",
        "model_profile": PUBLICATION_MODEL_PROFILE,
        "use_mmf": False,
        "verbose": False,
        "use_idpp": True,
        "climb": True,
    }
