# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""Input checks and path methods of the ASE bridge."""

from __future__ import annotations

import builtins

import numpy as np
import pytest

import gpr_optim._core  # noqa: E402,F401
pytest.importorskip("ase")

from ase import Atoms

from gpr_optim import ase_bridge


def _h2(separation):
    return Atoms("H2", positions=[[0, 0, 0], [separation, 0, 0]])


def test_require_ase_names_the_install_when_ase_is_absent(monkeypatch):
    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "ase" or name.startswith("ase."):
            raise ImportError("no ase")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ImportError, match="ASE is required"):
        ase_bridge.require_ase()


def test_require_ase_returns_the_atoms_class():
    assert ase_bridge.require_ase() is Atoms


def test_path_matrix_needs_two_frames_of_equal_size():
    with pytest.raises(ValueError, match=">= 2 frames"):
        ase_bridge.path_matrix_from_images([_h2(1.0)])
    with pytest.raises(ValueError, match=r"images\[1\] has 9 coords"):
        ase_bridge.path_matrix_from_images(
            [_h2(1.0), Atoms("H3", positions=np.zeros((3, 3)))]
        )


def test_apply_path_matrix_checks_shape_before_writing():
    images = [_h2(1.0), _h2(2.0)]
    with pytest.raises(ValueError, match="must be 2D"):
        ase_bridge.apply_path_matrix(images, np.zeros(12))
    with pytest.raises(ValueError, match="path has 3 rows"):
        ase_bridge.apply_path_matrix(images, np.zeros((3, 6)))
    with pytest.raises(ValueError, match="path width 9"):
        ase_bridge.apply_path_matrix(images, np.zeros((2, 9)))


def test_apply_path_matrix_records_energies_and_endpoints():
    images = [_h2(1.0), _h2(1.5), _h2(2.0)]
    path = ase_bridge.path_matrix_from_images(images)
    ase_bridge.apply_path_matrix(images, path, energies=[0.0, 0.5, 0.25])
    assert [img.info["energy"] for img in images] == [0.0, 0.5, 0.25]
    assert [img.info["is_endpoint"] for img in images] == [True, False, True]


@pytest.mark.parametrize(
    "method",
    ["linear", "idpp", "", "idpp_collective", "sidpp", "sidpp_geodesic", "Geodesic"],
)
def test_every_path_method_lays_the_requested_images(method):
    images = ase_bridge.images_from_endpoints(_h2(1.0), _h2(2.0), 3, path_method=method)
    assert len(images) == 5
    assert [img.info["image_index"] for img in images] == list(range(5))
    assert images[0].info["is_endpoint"] and images[-1].info["is_endpoint"]
    assert np.all(np.isfinite(ase_bridge.path_matrix_from_images(images)))


def test_path_construction_rejects_bad_requests():
    with pytest.raises(ValueError, match="n_intermediate must be >= 1"):
        ase_bridge.images_from_endpoints(_h2(1.0), _h2(2.0), 0)
    with pytest.raises(ValueError, match="atom counts differ"):
        ase_bridge.images_from_endpoints(
            _h2(1.0), Atoms("H3", positions=np.zeros((3, 3))), 2
        )
    with pytest.raises(ValueError, match="unknown path_method"):
        ase_bridge.images_from_endpoints(_h2(1.0), _h2(2.0), 2, path_method="spline")


def test_make_atoms_configuration_defaults_its_parameters():
    config = ase_bridge.make_atoms_configuration(_h2(1.0))
    assert config.positions.shape == (1, 6)
