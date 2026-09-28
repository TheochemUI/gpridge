# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""Nanobind NEB path step surface (pyeonclient-style), no PES."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gpr_optim._core")

import gpr_optim
from gpr_optim import (
    NEBPath,
    neb_idpp_path,
    neb_linear_path,
    neb_sidpp_path,
)


def _endpoints_diatomic(sep0=1.0, sep1=2.0):
    """Two free atoms on x-axis: reactant and product."""
    R0 = np.array([0.0, 0.0, 0.0, sep0, 0.0, 0.0], dtype=np.float64)
    R1 = np.array([0.0, 0.0, 0.0, sep1, 0.0, 0.0], dtype=np.float64)
    return R0, R1


def test_package_exports_path_steps():
    for name in (
        "NEBPath",
        "Image",
        "neb_linear_path",
        "neb_idpp_path",
        "neb_idpp_collective_path",
        "neb_sidpp_path",
        "neb_sidpp_geodesic_path",
    ):
        assert hasattr(gpr_optim, name), name


def test_neb_linear_path_shape_and_endpoints():
    R0, R1 = _endpoints_diatomic()
    path = neb_linear_path(R0, R1, n_intermediate=3)
    assert path.shape == (5, 6)
    np.testing.assert_allclose(path[0], R0)
    np.testing.assert_allclose(path[-1], R1)
    # midpoint of middle intermediate should be ~1.5 along bond for linear
    mid = path[2]
    assert mid[3] == pytest.approx(1.5, abs=1e-6)


def test_neb_path_construct_and_positions_matrix():
    R0, R1 = _endpoints_diatomic()
    path = NEBPath(R0, R1, 2, 0.1)
    assert path.num_images() == 4
    assert path.num_intermediate() == 2
    M = path.positions_matrix()
    assert M.shape == (4, 6)
    np.testing.assert_allclose(M[0], R0)
    np.testing.assert_allclose(M[-1], R1)


def test_neb_path_initialize_idpp_mutates_interiors():
    R0, R1 = _endpoints_diatomic(1.0, 2.5)
    path = NEBPath(R0, R1, 3, 0.1)
    before = path.positions_matrix().copy()
    path.initialize_idpp(n_atoms=2, collective=False)
    after = path.positions_matrix()
    np.testing.assert_allclose(after[0], R0)
    np.testing.assert_allclose(after[-1], R1)
    # interiors should still be finite; may differ from pure linear
    assert np.all(np.isfinite(after))
    assert after.shape == before.shape


def test_neb_idpp_path_finite():
    R0, R1 = _endpoints_diatomic(1.0, 2.0)
    path = neb_idpp_path(R0, R1, n_intermediate=2, n_atoms=2)
    assert path.shape == (4, 6)
    assert np.all(np.isfinite(path))
    np.testing.assert_allclose(path[0], R0)
    np.testing.assert_allclose(path[-1], R1)


def test_neb_sidpp_path_finite():
    R0, R1 = _endpoints_diatomic(1.0, 2.0)
    path = neb_sidpp_path(R0, R1, n_intermediate=2, n_atoms=2)
    assert path.shape == (4, 6)
    assert np.all(np.isfinite(path))


def test_compute_neb_forces_and_climbing_image():
    R0, R1 = _endpoints_diatomic(1.0, 2.0)
    path = NEBPath(R0, R1, 3, 0.1)
    # synthetic energies: middle image highest
    for i in range(path.num_images()):
        img = path.image(i)
        img.energy = float(i * (path.num_images() - 1 - i))  # peak mid
        img.gradient = np.zeros(6, dtype=np.float64)
        img.evaluated = True
    path.compute_neb_forces()
    path.enable_climbing_image()
    hi = path.highest_energy_image_index()
    assert 0 < hi < path.num_images() - 1
    assert path.image(hi).is_climbing
    f = path.neb_force(hi)
    assert f.shape == (6,)
    assert np.all(np.isfinite(f))
    tau = path.tangent_at(hi)
    assert tau.shape == (6,)
    assert abs(np.linalg.norm(tau) - 1.0) < 1e-6 or np.linalg.norm(tau) == 0.0


def test_image_posterior_variance_field():
    img = gpr_optim.Image()
    img.posterior_variance = 0.25
    assert img.posterior_variance == 0.25


def test_gpneb_interpolate_uses_cpp_path(monkeypatch):
    """High-level driver path init goes through nanobind helpers."""
    ase = pytest.importorskip("ase")
    from ase import Atoms
    from gpr_optim.neb import GPNEB

    # Minimal fake gp/oracle so GPNEB constructs
    class _FakeGP:
        chain = type(
            "C", (), {"label": "test", "_apply_to_neb_config": lambda *a, **k: None}
        )()

        def add_evaluated_observation(self, *a, **k):
            pass

        def fit(self):
            pass

        @property
        def n_observations(self):
            return 0

        is_fit = False

    r = Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]])
    p = Atoms("H2", positions=[[0, 0, 0], [2.0, 0, 0]])
    images = [r] + [r.copy() for _ in range(3)] + [p]
    neb = GPNEB(images, oracle=object(), gp=_FakeGP(), use_idpp=True, verbose=False)
    called = {}

    def _spy_idpp(*args, **kwargs):
        called["idpp"] = True
        return neb_linear_path(args[0], args[1], args[2])

    monkeypatch.setattr("gpr_optim._core.neb_idpp_path", _spy_idpp)
    # re-import path used inside interpolate via from gpr_optim._core import
    import gpr_optim._core as core

    monkeypatch.setattr(core, "neb_idpp_path", _spy_idpp)
    neb.interpolate("idpp")
    assert called.get("idpp") is True
    # endpoints preserved
    np.testing.assert_allclose(neb.images[0].get_positions()[:, 0], [0.0, 1.0])
    np.testing.assert_allclose(neb.images[-1].get_positions()[:, 0], [0.0, 2.0])
