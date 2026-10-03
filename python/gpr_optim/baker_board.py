# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""Production Baker-24 classic board defaults for Python bindings.

Matches the documented gprn production command (docs/orgmode/howto_gpneb.org,
README "Baker-24 production board"): gprd_zbl, max_variance, no MMF, 8 images.
This is configuration surface only — not a new algorithm path.
"""

from __future__ import annotations

from typing import Any


def production_baker_gpneb_config(**overrides: Any):
    """Return a low-level ``GPNEBConfig`` with classic board pins.

    Parameters
    ----------
    **overrides
        Optional field overrides after defaults are applied.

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


def production_baker_high_level_kwargs() -> dict[str, Any]:
    """Keyword defaults for ``gpr_optim.neb.GPNEB`` matching the board.

    High-level driver default acquisition is still library-historical (ucb);
    call sites that want the recorded board should pass these kwargs.
    """
    return {
        "acquisition": "max_variance",
        "use_mmf": False,
        "verbose": False,
        "use_idpp": True,
        "climb": True,
    }
