# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""ASE / pyeonclient overlay bridges and GPNEBSession (no heavy PES)."""

from __future__ import annotations

import numpy as np
import pytest

import gpr_optim._core  # noqa: E402,F401
pytest.importorskip("ase")

from ase import Atoms

import gpr_optim
from gpr_optim.ase_bridge import (
    apply_path_matrix,
    images_from_endpoints,
    path_matrix_from_images,
    neb_oracle_from_calculator,
)
from gpr_optim.session import GPNEBSession, map_acquisition


def _h2_endpoints(sep0=1.0, sep1=2.0):
    r = Atoms("H2", positions=[[0, 0, 0], [sep0, 0, 0]])
    p = Atoms("H2", positions=[[0, 0, 0], [sep1, 0, 0]])
    return r, p


def test_package_exports_overlay():
    for name in (
        "GPNEBSession",
        "path_matrix_from_images",
        "images_from_endpoints",
        "map_acquisition",
        "neb_oracle_from_calculator",
    ):
        assert hasattr(gpr_optim, name), name


def test_path_matrix_roundtrip():
    r, p = _h2_endpoints()
    images = images_from_endpoints(r, p, 3, path_method="linear")
    assert len(images) == 5
    M = path_matrix_from_images(images)
    assert M.shape == (5, 6)
    apply_path_matrix(images, M)
    np.testing.assert_allclose(path_matrix_from_images(images), M)


def test_images_from_endpoints_idpp():
    r, p = _h2_endpoints()
    images = images_from_endpoints(r, p, 2, path_method="idpp")
    assert len(images) == 4
    assert np.all(np.isfinite(path_matrix_from_images(images)))


def test_map_acquisition():
    from gpr_optim import AcquisitionType

    assert map_acquisition("max_variance") == AcquisitionType.MaxVariance
    assert map_acquisition("ucb") == AcquisitionType.UCB


def test_neb_oracle_from_emt():
    from ase.calculators.emt import EMT

    r, _ = _h2_endpoints()
    r.calc = EMT()
    fn = neb_oracle_from_calculator(r, r.calc)
    e, g = fn(r.get_positions().reshape(-1))
    assert np.isfinite(e)
    assert g.shape == (6,)


def test_saddle_helper_forwards_model_profile():
    """GPNEB forwards model_profile onto GPNEBConfig, including the default."""
    from ase.calculators.emt import EMT
    from gpr_optim import GPModelProfile
    from gpr_optim.gp import GaussianProcess
    from gpr_optim.neb import GPNEB

    r, p = _h2_endpoints()
    calc = EMT()
    images = images_from_endpoints(r, p, 2, path_method="linear")
    gp = GaussianProcess(uncertainty="map")
    library_default = gpr_optim.GPNEBConfig().model_profile

    default = GPNEB(images, oracle=calc, gp=gp, verbose=False)
    assert default.model_profile is None
    prepared = default.prepare(fmax=0.5, steps=1)
    assert prepared.gpneb_config.model_profile == library_default

    chosen = GPNEB.from_endpoints(
        r,
        p,
        2,
        oracle=calc,
        gp=gp,
        path_method="linear",
        verbose=False,
        model_profile="chemgp",
    )
    assert chosen.model_profile == "chemgp"
    prepared = chosen.prepare(fmax=0.5, steps=1)
    assert prepared.gpneb_config.model_profile == GPModelProfile.CHEMGP

    enum_choice = GPNEB(
        images,
        oracle=calc,
        gp=gp,
        verbose=False,
        model_profile=GPModelProfile.EXTENDED,
    )
    prepared = enum_choice.prepare(fmax=0.5, steps=1)
    assert prepared.gpneb_config.model_profile == GPModelProfile.EXTENDED

    opted_out = GPNEBSession(
        images, oracle=calc, gp=gp, verbose=False, model_profile=None
    )
    prepared = opted_out.prepare(fmax=0.5, steps=1)
    assert prepared.gpneb_config.model_profile == library_default


def test_session_prepare_shapes():
    from ase.calculators.emt import EMT
    from gpr_optim.gp import GaussianProcess

    r, p = _h2_endpoints()
    calc = EMT()
    images = images_from_endpoints(r, p, 2, path_method="linear")
    gp = GaussianProcess(uncertainty="map")
    sess = GPNEBSession(
        images, oracle=calc, gp=gp, verbose=False, acquisition="max_variance"
    )
    prep = sess.prepare(fmax=0.5, steps=2)
    assert prep.n_intermediate == 2
    assert prep.R_initial.shape == (6,)
    assert prep.gpneb_config.n_atoms == 2
    assert prep.gpneb_config.lbfgs_max_move == 0.1
    assert prep.use_ocineb is True


def test_gpneb_facade_uses_session():
    from gpr_optim.neb import GPNEB
    from gpr_optim.gp import GaussianProcess
    from ase.calculators.emt import EMT

    r, p = _h2_endpoints()
    images = images_from_endpoints(r, p, 2, path_method="linear")
    gp = GaussianProcess(uncertainty="map")
    neb = GPNEB(images, oracle=EMT(), gp=gp, verbose=False)
    assert neb.n_images == 4
    neb.interpolate("linear")
    prep = neb.prepare(fmax=1.0, steps=1)
    assert prep is not None


def test_pyeon_bridge_duck_type_without_pyeonclient():
    from gpr_optim.pyeon_bridge import (
        matter_positions_flat,
        path_matrix_from_matters,
        pyeonclient_available,
    )

    class FakeMatter:
        def __init__(self, pos):
            self.positions = np.asarray(pos, dtype=np.float64)
            self.atomic_numbers = np.array([1, 1], dtype=np.int32)

    a = FakeMatter([[0, 0, 0], [1, 0, 0]])
    b = FakeMatter([[0, 0, 0], [2, 0, 0]])
    flat = matter_positions_flat(a)
    assert flat.shape == (6,)
    M = path_matrix_from_matters([a, b])
    assert M.shape == (2, 6)
    # availability is environment-dependent; just call it
    assert isinstance(pyeonclient_available(), bool)


def test_session_from_endpoints():
    from ase.calculators.emt import EMT
    from gpr_optim.gp import GaussianProcess

    r, p = _h2_endpoints()
    sess = GPNEBSession.from_endpoints(
        r,
        p,
        2,
        oracle=EMT(),
        gp=GaussianProcess(uncertainty="map"),
        path_method="linear",
        verbose=False,
    )
    assert sess.n_images == 4
    assert sess.n_intermediate == 2


def test_resolve_model_profile_accepts_members_and_refuses_unknown_names():
    from gpr_optim import GPModelProfile
    from gpr_optim.baker_board import resolve_model_profile

    class NamedMember:
        name = "CHEMGP"

    assert resolve_model_profile(NamedMember()) is GPModelProfile.CHEMGP
    assert resolve_model_profile("gprd-zbl") is GPModelProfile.GPRD_ZBL
    with pytest.raises(ValueError, match="unknown model_profile"):
        resolve_model_profile("no-such-profile")
