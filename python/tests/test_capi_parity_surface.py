# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Unit tests for ABI 1.12 parity additions in Python (_core and package).

Uses only Lennard-Jones, Morse, rgpot test surfaces and EMT.
"""

from __future__ import annotations

import numpy as np
import pytest

import gpr_optim
from gpr_optim import (
    GPNEB,
    GPDimer,
    GPNEBStopReason,
    GaussianProcess,
    MinimizationConfig,
    abi_version,
    backend_requires_mpi,
    gp_minimize,
    mpi_initialized,
    mpi_world_rank,
    mpi_world_size,
    omp_max_threads,
    potential_leps,
    potential_lj,
    potential_muller_brown,
    set_library_serial,
    train_phase_read,
    train_phase_read_leaves,
    train_phase_reset,
    version_components,
)
from gpr_optim.errors import InvalidArgumentError, NotTrainedError


def _lj_atoms(bond: float):
    from ase import Atoms
    from ase.calculators.lj import LennardJones

    atoms = Atoms(
        "Ar2",
        positions=[[0.0, 0.0, 0.0], [bond, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )
    atoms.calc = LennardJones(epsilon=1.0, sigma=1.0)
    return atoms


def _morse_rgpot_surface(positions, atomic_numbers, cell):
    """rgpot-style Morse dimer with energy and force uncertainty channels."""
    d = np.asarray(positions[1] - positions[0], dtype=np.float64)
    r = float(np.linalg.norm(d))
    D, a, r0 = 0.5, 1.5, 2.5
    ex = float(np.exp(-a * (r - r0)))
    one_minus = 1.0 - ex
    energy = float(D * one_minus * one_minus - D)
    dE_dr = 2.0 * D * a * one_minus * ex
    f_pair = (dE_dr / r) * d if r > 0.0 else np.zeros(3)
    forces = np.vstack([f_pair, -f_pair])
    return energy, forces, 1e-4, 2e-4


def test_introspection_timing_and_analytic_potentials():
    maj, min_, pat = version_components()
    assert (maj, min_, pat) >= (0, 7, 0)
    abi_maj, abi_min = abi_version()
    assert abi_maj == 1 and abi_min >= 12
    assert isinstance(backend_requires_mpi(), bool)
    assert isinstance(mpi_initialized(), bool)
    assert isinstance(mpi_world_rank(), int)
    assert isinstance(mpi_world_size(), int)
    assert omp_max_threads() >= 1

    set_library_serial(True)
    train_phase_reset()
    set_library_serial(False)
    phases = train_phase_read()
    assert set(phases) == {
        "factor_s",
        "solve_s",
        "eigen_s",
        "kernel_s",
        "hessian_s",
    }
    leaves = train_phase_read_leaves()
    assert "condition_s" in leaves
    assert leaves["condition_s"] >= 0.0

    e_lj, g_lj = potential_lj(np.array([0.0, 0.0, 0.0, 1.2, 0.0, 0.0]), 2)
    assert np.isfinite(e_lj) and g_lj.shape == (6,)
    with pytest.raises(InvalidArgumentError):
        potential_lj(np.zeros(4), 2)

    e_mb, g_mb = potential_muller_brown(np.array([-0.558224, 1.441726]))
    assert np.isfinite(e_mb) and g_mb.shape == (2,)
    with pytest.raises(InvalidArgumentError):
        potential_muller_brown(np.zeros(3))

    e_lp, g_lp = potential_leps(np.array([1.0, 1.0]))
    assert np.isfinite(e_lp) and g_lp.shape == (2,)
    with pytest.raises(InvalidArgumentError):
        potential_leps(np.zeros(3))

    pot = gpr_optim.from_rgpot(_morse_rgpot_surface)
    e, f, e_rms, f_rms = pot.force_with_uncertainty(
        np.array([[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]]),
        np.array([29, 29], dtype=np.int32),
        np.eye(3) * 10.0,
    )
    assert np.isfinite(e) and f.shape == (2, 3)
    assert e_rms == pytest.approx(1e-4)
    assert f_rms == pytest.approx(2e-4)


def test_core_gp_hvp_support_factors_sigma2_and_errors():
    gp_core = gpr_optim.GaussianProcessRegression()
    with pytest.raises(NotTrainedError):
        gp_core.predict_hessian(np.zeros(6))
    with pytest.raises(NotTrainedError):
        gp_core.predict_hessian_action(np.zeros(6), np.ones(6))
    with pytest.raises(NotTrainedError):
        gp_core.prediction_factors(np.zeros(6))

    params = gpr_optim.default_gpr_parameters()
    params["max_iter"] = 25
    params["report_level"] = 0
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        cfg, np.array([0, 0], dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    obs = gpr_optim.Observation()
    rs, es, gs = [], [], []
    for i in range(5):
        x = np.array([0.0, 0.0, 0.0, 1.0 + 0.12 * i, 0.04 * i, 0.0])
        e, g = potential_lj(x, 2)
        rs.append(x)
        es.append([e])
        gs.append(g)
    obs.R = np.array(rs)
    obs.E = np.array(es)
    obs.G = np.array(gs)

    gp_core.initialize(params, cfg)
    empty_obs = gpr_optim.Observation()
    assert gp_core.prediction_supported(np.zeros(6), cfg, empty_obs) is False

    gp_core.set_hyperparameters(obs, cfg)
    gp_core.optimize(obs)
    assert gp_core.n_lengthscales() >= 1
    assert gp_core.fit_iterations() >= 0
    assert gp_core.fit_stop_reason()

    q0 = np.array([0.0, 0.0, 0.0, 1.2, 0.02, 0.0])
    v = np.array([0.1, -0.2, 0.3, 0.7, -0.4, 0.2])
    assert gp_core.prediction_supported(q0, cfg, obs) is True
    assert gp_core.prediction_supported(
        np.array([0.0, 0.0, 0.0, 25.0, 0.0, 0.0]), cfg, obs
    ) is False

    H = gp_core.predict_hessian(q0)
    Hv = gp_core.predict_hessian_action(q0, v)
    np.testing.assert_allclose(H @ v, Hv, atol=1e-8)

    pf_e, pf_scale, pf_mean, kstar, weights = gp_core.prediction_factors(q0)
    assert np.isfinite(pf_e) and np.isfinite(pf_scale) and np.isfinite(pf_mean)
    assert kstar.size > 0 and kstar.size == weights.size

    gp_core.set_sigma2(1e-4, obs)
    assert gp_core.get_sigma2() == pytest.approx(1e-4)
    with pytest.raises(InvalidArgumentError):
        gp_core.set_sigma2(-1.0)
    with pytest.raises(InvalidArgumentError):
        gp_core.predict_hessian(np.array([]))
    with pytest.raises(InvalidArgumentError):
        gp_core.predict_hessian_action(q0, np.ones(3))
    with pytest.raises(InvalidArgumentError):
        gp_core.prediction_supported(np.array([]), cfg, obs)
    with pytest.raises(InvalidArgumentError):
        gp_core.prediction_supported(np.zeros(3), cfg, obs)
    with pytest.raises(InvalidArgumentError):
        gp_core.prediction_factors(np.array([]))


def test_high_level_gaussian_process_hvp_support_and_rff():
    pytest.importorskip("ase")
    from gpr_optim import Surrogate

    gp = GaussianProcess(
        chain=Surrogate.map().hssvd(),
        gpr_params={
            **gpr_optim.default_gpr_parameters(),
            "max_iter": 25,
            "report_level": 0,
        },
    )
    a0 = _lj_atoms(1.2)
    assert gp.prediction_supported(a0) is False
    assert gp.fit_iterations == -1
    assert gp.fit_stop_reason == "unset"
    assert gp.rff_selection["accepted"] is False
    with pytest.raises(RuntimeError):
        gp.predict_hessian(a0)
    with pytest.raises(RuntimeError):
        gp.predict_hessian_action(a0, np.ones((2, 3)))
    with pytest.raises(RuntimeError):
        gp.prediction_factors(a0)

    for b in (1.0, 1.12, 1.24, 1.36, 1.50):
        gp.observe(_lj_atoms(b))
    gp.fit()

    assert gp.fit_iterations >= 0
    assert gp.fit_stop_reason
    assert gp.prediction_supported(_lj_atoms(1.2)) is True
    assert gp.prediction_supported(_lj_atoms(25.0)) is False

    H = gp.predict_hessian(a0)
    direction = np.array([[0.1, -0.2, 0.3], [0.7, -0.4, 0.2]])
    Hv = gp.predict_hessian_action(a0, direction)
    assert H.shape == (6, 6)
    assert Hv.shape == (2, 3)
    np.testing.assert_allclose((H @ direction.reshape(-1)).reshape(2, 3), Hv, atol=1e-8)

    factors = gp.prediction_factors(a0)
    assert set(factors) == {"energy", "scale", "mean", "kstar", "weights"}
    sel = gp.rff_selection
    assert sel["automatic"] is False
    assert "full_gram_bytes" in sel


def test_gp_minimize_dimer_and_neb_certificate_fields():
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.calculators.emt import EMT

    # 1) gp_minimize on LJ
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        cfg, np.array([0, 0], dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    mcfg = MinimizationConfig()
    mcfg.verbose = False
    mcfg.conv_tol = 1e-2
    mcfg.max_oracle_calls = 25
    res = gp_minimize(
        lambda x: potential_lj(x, 2),
        np.array([0.0, 0.0, 0.0, 1.35, 0.0, 0.0]),
        cfg,
        mcfg,
    )
    assert 0 < res.oracle_calls <= 25
    assert np.isfinite(res.e_final)
    assert res.x_final.shape == (6,)
    assert res.g_final.shape == (6,)
    assert res.total_iterations >= 0
    assert isinstance(res.energy_trajectory, list)

    # 2) GPDimer wall-clock deadline and certificate fields on EMT Cu2
    cu2 = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    cu2.calc = EMT()
    dimer = GPDimer(
        cu2,
        oracle=EMT(),
        gp=GaussianProcess(),
        orient=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        verbose=False,
    )
    dimer.run(fmax=0.1, steps=5, max_wall_seconds=10.0)
    assert dimer.termination_reason == "uncertified_force_stop"
    assert dimer.certified is False
    assert dimer.n_certificate_calls >= 0

    dimer_timeout = GPDimer(
        cu2,
        oracle=EMT(),
        gp=GaussianProcess(),
        orient=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        verbose=False,
    )
    dimer_timeout.run(fmax=0.001, steps=50, max_wall_seconds=1e-9)
    assert dimer_timeout.termination_reason == "wall_clock_limit"
    assert dimer_timeout.converged is False

    # 3) GPNEB reverse barrier, stop_reason and certificate fields on LJ
    r0 = _lj_atoms(1.05)
    r1 = _lj_atoms(1.30)
    neb = GPNEB.from_endpoints(
        r0, r1, 1, oracle=r0.calc, gp=GaussianProcess(), verbose=False
    )
    neb.run(fmax=1.0, steps=2)
    assert isinstance(neb.certified, bool)
    assert neb.index >= 0
    assert neb.n_certificate_calls >= 0
    assert np.isfinite(neb.reverse_barrier_eV)
    assert neb.stop_reason in {
        "unspecified",
        "converged",
        "iteration_budget",
        "wall_clock_limit",
    }
    assert hasattr(GPNEBStopReason, "WallClockLimit")
    oci = neb._session.result.oci_result
    assert isinstance(oci.ci_index_evaluated, bool)
    assert isinstance(oci.band_certificate_evaluated, bool)
    assert isinstance(oci.band_midpoint_evaluated, bool)
    assert oci.refinements >= 0
    assert isinstance(neb._session.result.neb_result.index_checked, bool)
