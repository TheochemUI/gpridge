# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Bad seed rows are refused by the shared C++ check on every entry."""

import numpy as np
import pytest

import gpr_optim
from gpr_optim import InternalError, Observation
from gpr_optim._core import load_gp_observations, save_gp_state


def test_run_dimer_and_gpdimer_refuse_a_bad_seed(tmp_path):
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.arange(2, dtype=np.uint32).reshape(1, 2)
    cfg.atomic_nrs = np.array([[1, 1]], dtype=np.int32)
    cfg.atomic_masses = np.array([1.0, 1.0])
    gpr_optim.initialize_atoms_config(
        cfg, np.zeros(2, dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    params = gpr_optim.default_gpr_parameters()
    params["report_level"] = 0
    model = gpr_optim.GaussianProcessRegression()
    model.initialize(params, cfg)
    stored = Observation()
    stored.R = np.zeros((1, 6), dtype=np.float64)
    stored.E = np.array([[np.nan]])
    stored.G = np.zeros((1, 6), dtype=np.float64)
    path = tmp_path / "gp-state.npz"
    save_gp_state(str(path), model, stored, cfg)
    with pytest.raises(InternalError, match="non-finite"):
        load_gp_observations(str(path))

    middle = Observation()
    middle.R = np.zeros((1, 3), dtype=np.float64)
    orientation = np.zeros((1, 3), dtype=np.float64)
    wide = Observation()
    wide.R = np.zeros((1, 6), dtype=np.float64)
    wide.E = np.zeros((1, 1), dtype=np.float64)
    wide.G = np.zeros((1, 6), dtype=np.float64)
    with pytest.raises(InternalError, match="coordinates do not match"):
        gpr_optim.run_dimer(
            {},
            wide,
            middle,
            orientation,
            gpr_optim.AtomsConfiguration(),
            lambda *_args, **_kwargs: 0.0,
        )

    nan_row = Observation()
    nan_row.R = np.zeros((1, 3), dtype=np.float64)
    nan_row.E = np.array([[np.nan]])
    nan_row.G = np.zeros((1, 3), dtype=np.float64)
    with pytest.raises(InternalError, match="non-finite"):
        gpr_optim.run_dimer(
            {},
            nan_row,
            middle,
            orientation,
            gpr_optim.AtomsConfiguration(),
            lambda *_args, **_kwargs: 0.0,
        )

    ase = pytest.importorskip("ase")
    from gpr_optim.dimer import GPDimer
    from gpr_optim.gp import GaussianProcess

    atoms = ase.Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
    short = Observation()
    short.R = np.zeros((1, 4), dtype=np.float64)
    short.E = np.zeros((1, 1), dtype=np.float64)
    short.G = np.zeros((1, 4), dtype=np.float64)
    with pytest.raises(InternalError, match="coordinates do not match"):
        GPDimer(atoms, oracle=object(), gp=GaussianProcess(), init_data=short).run(
            fmax=0.5, steps=1
        )

    moved = Observation()
    moved.R = np.zeros((1, 6), dtype=np.float64)
    moved.E = np.array([[np.nan]])
    moved.G = np.zeros((1, 6), dtype=np.float64)
    with pytest.raises(InternalError, match="non-finite"):
        GPDimer(atoms, oracle=object(), gp=GaussianProcess(), init_data=moved).run(
            fmax=0.5, steps=1
        )


def test_gp_and_init_data_of_different_widths_are_refused(tmp_path):
    """A wider second seed must be refused before it is stored at the first width."""
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.arange(2, dtype=np.uint32).reshape(1, 2)
    cfg.atomic_nrs = np.array([[1, 1]], dtype=np.int32)
    cfg.atomic_masses = np.array([1.0, 1.0])
    gpr_optim.initialize_atoms_config(
        cfg, np.zeros(2, dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    params = gpr_optim.default_gpr_parameters()
    params["report_level"] = 0
    model = gpr_optim.GaussianProcessRegression()
    model.initialize(params, cfg)
    wide = Observation()
    wide.R = np.zeros((1, 6), dtype=np.float64)
    wide.E = np.zeros((1, 1), dtype=np.float64)
    wide.G = np.zeros((1, 6), dtype=np.float64)
    path = tmp_path / "gp-state.npz"
    save_gp_state(str(path), model, wide, cfg)

    narrow = Observation()
    narrow.R = np.zeros((1, 3), dtype=np.float64)
    narrow.E = np.zeros((1, 1), dtype=np.float64)
    narrow.G = np.zeros((1, 3), dtype=np.float64)
    search = gpr_optim.AtomsConfiguration()
    search.positions = np.zeros((1, 3), dtype=np.float64)
    search.is_frozen = np.zeros((1, 1), dtype=np.uint8)
    search.id = np.array([[0]], dtype=np.uint32)
    search.atomic_nrs = np.array([[1]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        search, np.array([0], dtype=np.uint32), search.positions.copy(), -1.0, 1
    )
    mini = gpr_optim.MinimizationConfig()
    mini.max_iter = 0
    mini.n_initial_perturb = 0
    mini.max_oracle_calls = 1
    mini.verbose = False
    with pytest.raises(InternalError, match="coordinates do not match"):
        gpr_optim.gp_minimize(
            lambda positions: (0.0, np.zeros(len(positions))),
            np.zeros(3),
            search,
            mini,
            gp=str(path),
            init_data=narrow,
        )
