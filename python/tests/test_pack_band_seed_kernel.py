# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""A sliced full-atom GP seed keeps the fitted kernel the file stored.

A path loads that file's observations and its fitted kernel. A table that
already holds every atom is sliced down to the moving coordinates. The
slice keeps the signal variance, the output mean and scale, the likelihood
noise and the kernel identity.
"""

import numpy as np

import gpridge
from gpridge import GPModelProfile, GPNEBConfig, NEBMode, Observation
from gpridge._core import gp_neb, save_gp_state

SIGNAL = 16.0
LENGTH = 0.25
NOISE = 0.0025


def _atoms():
    """One frozen atom and one moving atom, with the frozen atom active."""
    positions = np.array([[0.0, 0.0, 0.0, 1.4, 0.0, 0.0]], dtype=np.float64)
    cfg = gpridge.AtomsConfiguration()
    cfg.positions = positions.copy()
    cfg.is_frozen = np.array([[1, 0]], dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[1, 1]], dtype=np.int32)
    cfg.atomic_masses = np.array([1.0, 1.0], dtype=np.float64)
    gpridge.initialize_atoms_config(
        cfg,
        np.array([0, 0], dtype=np.uint32),
        positions.copy(),
        5.0,
        1,
    )
    assert cfg.count_moving_atoms() == 1
    assert cfg.n_pairtypes() >= 1
    return cfg


def _parameters():
    params = gpridge.default_gpr_parameters()
    params["report_level"] = 0
    params["max_iter"] = 1
    params["magnSigma2"] = 1.0
    params["actdist_fro"] = 5.0
    return params


def _moving_rows():
    obs = Observation()
    obs.R = np.array([[1.4, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    obs.E = np.array([[0.0], [10.0]], dtype=np.float64)
    obs.G = np.zeros((2, 3), dtype=np.float64)
    return obs


def _full_rows():
    obs = Observation()
    obs.R = np.array(
        [
            [0.0, 0.0, 0.0, 1.4, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    obs.E = np.array([[0.0], [10.0]], dtype=np.float64)
    obs.G = np.zeros((2, 6), dtype=np.float64)
    return obs


def _fitted(cfg):
    model = gpridge.GaussianProcessRegression()
    model.initialize(_parameters(), cfg)
    model.set_model_profile(GPModelProfile.EXTENDED)
    model.set_hyperparameters(_moving_rows(), cfg)
    length_count = len(model.get_length_scales())
    assert length_count >= 1
    model.set_length_scales([LENGTH] * length_count)
    model.set_magn_sigma2(SIGNAL)
    model.set_noise_sigma2(NOISE)
    assert model.get_magn_sigma2() == SIGNAL
    assert model.get_noise_sigma2() == NOISE
    assert model.get_length_scales() == [LENGTH] * length_count
    return model


def _scalar(data, name):
    return float(np.asarray(data[name], dtype=np.float64).reshape(-1)[0])


def _text(data, name):
    return bytes(np.asarray(data[name], dtype=np.uint8).reshape(-1)).decode()


def _kernel_line(text, key):
    prefix = key + " "
    for line in text.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :]
    raise AssertionError(f"kernel text has no {key} line")


def _kernel_floats(text, key):
    return [float(token) for token in _kernel_line(text, key).split()]


def _record(path):
    with np.load(path) as data:
        record = {
            "magn": _scalar(data, "magn_sigma2"),
            "const": _scalar(data, "const_sigma2"),
            "noise": _scalar(data, "sigma2"),
            "mean": _scalar(data, "output_mean"),
            "scale": _scalar(data, "output_scale"),
            "length": np.asarray(data["length_scale"], dtype=np.float64).reshape(-1),
            "identity": _text(data, "identity"),
            "text": _text(data, "kernel_text"),
            "has_pair": int(np.asarray(data["has_pair_kernel"]).reshape(-1)[0]),
        }
    assert record["has_pair"] == 1
    assert record["magn"] == SIGNAL
    assert record["noise"] == NOISE
    assert np.array_equal(record["length"], np.full(record["length"].shape, LENGTH))
    assert record["mean"] != 0.0
    assert record["scale"] != 1.0
    assert record["scale"] > 0.0
    assert record["identity"]
    assert _kernel_floats(record["text"], "magnSigma2") == [record["magn"]]
    assert _kernel_floats(record["text"], "sigma2") == [record["noise"]]
    length_line = _kernel_floats(record["text"], "lengthScale")
    assert length_line[0] == float(record["length"].size)
    assert length_line[1:] == record["length"].tolist()
    transform = _kernel_floats(record["text"], "outputTransform")
    assert transform[0] == record["mean"]
    assert transform[1] == record["scale"]
    assert _kernel_line(record["text"], "identity") == record["identity"]
    return record


def _oracle(positions):
    coordinates = np.asarray(positions, dtype=np.float64).reshape(-1)
    return float(np.dot(coordinates, coordinates)), 2.0 * coordinates


def _search(path, cfg):
    seen = []

    class Policy:
        def should_retrain_hyperparameters(self, state):
            seen.append(np.asarray(state.hyperparameters, dtype=np.float64).copy())
            return False

    config = GPNEBConfig()
    config.mode = NEBMode.GP_OIE
    config.max_outer_iter = 0
    config.max_inner_iter_gp = 1
    config.verbose = False
    config.use_idpp = False
    config.climbing_image = False
    result = gp_neb(
        _oracle,
        np.array([0.0, 0.0, 0.0, 1.4, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0], dtype=np.float64),
        1,
        config,
        _parameters(),
        cfg,
        Policy(),
        gp=str(path),
    )
    return seen, result


def _assert_seeded_kernel(seen, record, result):
    assert result.prior_observations == 2
    assert seen, "the search never read the seeded kernel"
    expected = np.log(np.concatenate(([record["magn"]], record["length"])))
    detail = (
        f"signal {record['magn']} output_mean {record['mean']} "
        f"output_scale {record['scale']} noise {record['noise']} "
        f"identity {record['identity']}"
    )
    np.testing.assert_allclose(
        seen[0],
        expected,
        rtol=1e-12,
        atol=0.0,
        err_msg=detail,
    )
    for later in seen[1:]:
        np.testing.assert_array_equal(later, seen[0])


def test_already_packed_seed_keeps_its_fitted_kernel(tmp_path):
    cfg = _atoms()
    path = tmp_path / "gp-state.npz"
    save_gp_state(str(path), _fitted(cfg), _moving_rows(), cfg)
    record = _record(path)
    seen, result = _search(path, cfg)
    _assert_seeded_kernel(seen, record, result)


def test_full_atom_seed_keeps_its_fitted_kernel(tmp_path):
    cfg = _atoms()
    path = tmp_path / "gp-state.npz"
    save_gp_state(str(path), _fitted(cfg), _full_rows(), cfg)
    record = _record(path)
    seen, result = _search(path, cfg)
    _assert_seeded_kernel(seen, record, result)
