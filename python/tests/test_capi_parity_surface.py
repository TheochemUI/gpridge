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
    GPNEBConfig,
    GPNEBStopReason,
    GaussianProcess,
    LocalBandConfig,
    MinimizationConfig,
    NEBMode,
    PeriodicBandConfig,
    PeriodicBandInitial,
    PotentialWrapper,
    abi_version,
    backend_requires_mpi,
    gp_minimize,
    mpi_initialized,
    mpi_world_rank,
    mpi_world_size,
    neb_request_index_certificate,
    neb_search_gp_potential,
    neb_search_local,
    neb_search_local_potential,
    neb_search_periodic,
    neb_search_periodic_potential,
    neb_search_potential,
    omp_max_threads,
    potential_leps,
    potential_lj,
    potential_muller_brown,
    search_local,
    search_periodic,
    set_library_serial,
    status_name,
    train_phase_read,
    train_phase_read_leaves,
    train_phase_reset,
    version_components,
)
from gpr_optim.errors import (
    InternalError,
    InvalidArgumentError,
    NotTrainedError,
    OptimizerError,
    OracleError,
)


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
    with pytest.raises(NotTrainedError):
        gp_core.predict_energy_variance_interval(np.zeros((1, 6)))
    with pytest.raises(NotTrainedError):
        gp_core.noise_floor_report()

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

    ml_gp = gpr_optim.GaussianProcessRegression()
    ml_gp.initialize(params, cfg)
    ml_gp.set_hyperparameters(obs, cfg)
    ml_gp.optimize(obs)
    ml_gp.set_magn_sigma2(896.47)
    magn_sigma2_before_bad_fit = ml_gp.get_magn_sigma2()
    malformed = gpr_optim.Observation()
    malformed.R = obs.R[:, :-1].copy()
    malformed.E = obs.E.copy()
    malformed.G = obs.G[:, :-1].copy()
    with pytest.raises(InvalidArgumentError):
        ml_gp.train_marginal_likelihood(malformed)
    assert ml_gp.get_magn_sigma2() == pytest.approx(magn_sigma2_before_bad_fit)

    map_iters = ml_gp.fit_iterations()
    # Rgmin reports SCG steps plus the L-BFGS fallback (18, then 28).
    # Builtin SCG reports its own steps (14, then 18).
    assert map_iters in (18, 14)
    expected_ml_iters = 28 if map_iters == 18 else 18
    ml_report = ml_gp.train_marginal_likelihood(obs)
    assert ml_report["n_lengthscales"] >= 1
    assert ml_report["optimizer_iterations"] == expected_ml_iters
    assert ml_gp.fit_iterations() == expected_ml_iters
    assert ml_gp.fit_restarts() == 0
    assert np.isfinite(ml_gp.get_magn_sigma2())
    assert ml_gp.get_magn_sigma2() != pytest.approx(magn_sigma2_before_bad_fit)

    appended = gpr_optim.Observation()
    appended.R = obs.R[-1:].copy()
    appended.E = obs.E[-1:].copy()
    appended.G = obs.G[-1:].copy()
    incomplete_training = gpr_optim.Observation()
    incomplete_training.R = obs.R[:-1].copy()
    incomplete_training.E = obs.E[:-1].copy()
    incomplete_training.G = obs.G[:-1].copy()
    with pytest.raises(InvalidArgumentError):
        ml_gp.append_fixed(incomplete_training, appended)
    combined = ml_gp.append_fixed(obs, appended)
    assert combined.R.shape[0] == obs.R.shape[0] + 1
    held_out = ml_gp.calibrate_forces(appended, 0.8)
    leave_one_out = ml_gp.calibrate_loo(0.8)
    assert held_out["components"] > 0
    assert leave_one_out["components"] > 0

    gp_core.initialize(params, cfg)
    empty_obs = gpr_optim.Observation()
    assert gp_core.prediction_supported(np.zeros(6), cfg, empty_obs) is False

    gp_core.set_hyperparameters(obs, cfg)
    gp_core.optimize(obs)
    assert gp_core.n_lengthscales() >= 1
    assert gp_core.fit_iterations() in (18, 14)
    assert gp_core.fit_stop_reason()

    q0 = np.array([0.0, 0.0, 0.0, 1.2, 0.02, 0.0])
    v = np.array([0.1, -0.2, 0.3, 0.7, -0.4, 0.2])
    assert gp_core.prediction_supported(q0, cfg, obs) is True
    assert (
        gp_core.prediction_supported(
            np.array([0.0, 0.0, 0.0, 25.0, 0.0, 0.0]), cfg, obs
        )
        is False
    )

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
    assert gp.fit_restarts == -1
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

    lower, upper = gp.predict_energy_variance_interval([a0, _lj_atoms(1.3)])
    assert lower.shape == upper.shape == (2,)
    assert np.all(lower <= upper)
    noise = gp.noise_floor_report()
    assert noise["sigma2_floored"] >= noise["sigma2_requested"]
    assert noise["sigma2_interval"] >= noise["sigma2_floored"]

    factors = gp.prediction_factors(a0)
    assert set(factors) == {"energy", "scale", "mean", "kstar", "weights"}
    sel = gp.rff_selection
    assert sel["automatic"] is False
    assert "full_gram_bytes" in sel

    with pytest.raises(RuntimeError, match="HS-SVD.*train_marginal_likelihood"):
        gp.append_fixed([_lj_atoms(1.62)])
    ml_report = gp.train_marginal_likelihood()
    assert ml_report["n_lengthscales"] >= 1
    assert gp.fit_restarts == 0
    held_out = [_lj_atoms(1.42)]
    calibration = gp.calibrate_forces(held_out, 0.8)
    assert calibration["components"] > 0
    loo = gp.calibrate_loo(0.8)
    assert loo["components"] > 0
    combined = gp.append_fixed([_lj_atoms(1.62)])
    assert combined.R.shape[0] == 6


def _dimer_core_gp():
    """A core GP fitted by marginal likelihood on five Lennard-Jones dimers."""
    params = gpr_optim.default_gpr_parameters()
    params["max_iter"] = 100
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
    rows = [_dimer_row(d) for d in (0.95, 1.05, 1.2, 1.4, 1.7)]
    obs.R = np.vstack([r.R for r in rows])
    obs.E = np.vstack([r.E for r in rows])
    obs.G = np.vstack([r.G for r in rows])
    gp = gpr_optim.GaussianProcessRegression()
    gp.initialize(params, cfg)
    gp.set_hyperparameters(obs, cfg)
    gp.optimize(obs)
    report = gp.train_marginal_likelihood(obs)
    # Where the fit lands depends on the optimizer of the build (rgmin or the
    # compatibility solver), so the tests below assert what holds for both.
    assert np.isfinite(report["lengthscales"][0]) and report["lengthscales"][0] > 0.0
    return gp, obs, cfg


def _dimer_row(distance: float):
    x = np.array([0.0, 0.0, 0.0, distance, 0.0, 0.0])
    energy, gradient = potential_lj(x, 2)
    row = gpr_optim.Observation()
    row.R = x.reshape(1, -1)
    row.E = np.array([[energy]])
    row.G = np.asarray(gradient).reshape(1, -1)
    return row


def _stack(first, second):
    out = gpr_optim.Observation()
    out.R = np.vstack([first.R, second.R])
    out.E = np.vstack([first.E, second.E])
    out.G = np.vstack([first.G, second.G])
    return out


# The evidence a row adds, re-derived from the posterior's own prediction of
# it: (e / sd)**2 / 2 - 1 / 2 for its L2 force error against the L2 norm of the
# per-component force standard deviations, and for its energy error, each when
# the error exceeds its standard deviation. The library computes the same
# quotients from the same predictions but sums the six squares of each norm in
# its own order, a few ulp apart; the cancellation in r**2 - 1 amplifies that
# by r**2 / (r**2 - 1), under 10 for the rows judged here. A relative bound of
# 1e-12 (about 4500 ulp) covers that with margin, while a wrong norm, layout or
# variance calibration moves the evidence by orders of magnitude more.
_REDERIVED_EVIDENCE_RTOL = 1e-12


def _rederived_evidence(gp, row) -> float:
    mean_energy, mean_gradient, var_energy, var_gradient = gp.predict_full(row.R)

    def charge(error: float, sd: float) -> float:
        return 0.5 * ((error / sd) ** 2 - 1.0) if error > sd else 0.0

    force_error = float(np.linalg.norm(mean_gradient[0] - row.G[0]))
    force_sd = float(np.linalg.norm(np.sqrt(np.maximum(var_gradient[0], 0.0))))
    energy_error = abs(float(row.E[0, 0]) - float(mean_energy[0, 0]))
    energy_sd = float(np.sqrt(var_energy[0, 0]))
    return charge(force_error, force_sd) + charge(energy_error, energy_sd)


# Where the fit lands depends on the optimizer and the BLAS of the build, so
# nothing here is pinned to the numbers of one build. The verdicts, the laws
# of the one-nat budget and the call counts hold for every build. Every
# running total is also compared with the evidence re-derived from the same
# posterior in this process, and the warm refit bit for bit with a second
# model refit from the same marginal-likelihood fit on the same rows.
def test_core_evidence_gate_appends_and_refits_with_exact_counts():
    gp, obs, cfg = _dimer_core_gp()
    oracle_calls = obs.R.shape[0]
    fitted_lengthscale = gp.get_length_scales()[0]
    expected = [
        gpr_optim.RowsVerdict.Consistent,
        gpr_optim.RowsVerdict.Consistent,
        gpr_optim.RowsVerdict.Contradicted,
    ]
    appends = 0
    warm_refits = 0
    spent = 0.0
    contradicting = None
    for verdict, distance in zip(expected, (1.3, 1.5, 0.8)):
        row = _dimer_row(distance)
        oracle_calls += 1
        expected_total = spent + _rederived_evidence(gp, row)
        judged = gp.rows_agree(row, gpr_optim.ConvergenceNorm.L2, spent)
        assert judged["verdict"] == verdict
        # A row is contradicted exactly when the running total reaches one
        # nat, and the total only grows until a fit resets it.
        assert (judged["verdict"] == gpr_optim.RowsVerdict.Contradicted) == (
            judged["evidence_nats"] >= 1.0
        )
        assert judged["evidence_nats"] == pytest.approx(
            expected_total, rel=_REDERIVED_EVIDENCE_RTOL, abs=0.0
        )
        assert judged["evidence_nats"] >= spent
        spent = judged["evidence_nats"]
        if verdict == gpr_optim.RowsVerdict.Consistent:
            obs = gp.append_fixed(obs, row)
            appends += 1
        else:
            contradicting = row
            obs = _stack(obs, row)
            gp.train_warm(obs, cfg)
            warm_refits += 1
            spent = 0.0
        assert obs.R.shape[0] == 5 + appends + warm_refits
    assert (appends, warm_refits, oracle_calls) == (2, 1, 8)
    refitted = gp.get_length_scales()[0]
    assert np.isfinite(refitted) and refitted > 0.0
    assert abs(refitted - fitted_lengthscale) > 1e-3

    # The appends keep the hyperparameters of the marginal-likelihood fit, so
    # the warm refit starts where a fresh model's does. The contradicted row
    # also drops that model's curvature record, as it dropped the first's.
    reference, _, _ = _dimer_core_gp()
    assert reference.rows_agree(contradicting)["verdict"] == (
        gpr_optim.RowsVerdict.Contradicted
    )
    reference.train_warm(obs, cfg)
    assert refitted == reference.get_length_scales()[0]
    assert gp.get_magn_sigma2() == reference.get_magn_sigma2()
    assert gp.get_sigma2() == reference.get_sigma2()

    # A warm refit refuses non-finite rows, as rows_agree does, and keeps the
    # fitted hyperparameters.
    for name, index, value in (("R", (1, 3), np.nan), ("E", (0, 0), np.inf),
                               ("G", (2, 0), -np.inf)):
        poisoned = _stack(obs, _dimer_row(1.1))
        array = getattr(poisoned, name).copy()
        array[index] = value
        setattr(poisoned, name, array)
        with pytest.raises(InvalidArgumentError):
            gp.train_warm(poisoned, cfg)
        assert gp.get_length_scales()[0] == refitted


def test_core_rows_agree_judges_energy_and_budget_arguments():
    gp, _, _ = _dimer_core_gp()
    row = _dimer_row(1.3)

    # Exact forces with an energy a hundred posterior spreads off contradict
    # the posterior with exactly (100^2 - 1) / 2 nats, whichever optimizer
    # fitted it.
    mean_energy, mean_gradient, var_energy, _ = gp.predict_full(row.R)
    assert var_energy[0, 0] > 0.0
    surprised = _dimer_row(1.3)
    surprised.E = mean_energy + 100.0 * np.sqrt(var_energy)
    surprised.G = mean_gradient
    judged = gp.rows_agree(surprised)
    assert judged["verdict"] == gpr_optim.RowsVerdict.Contradicted
    assert judged["evidence_nats"] == pytest.approx(4999.5, rel=1e-12)

    # The caller's running total is added to the evidence of the rows.
    first = gp.rows_agree(row)
    assert 0.0 < first["evidence_nats"] < 1.0
    second = gp.rows_agree(
        row, gpr_optim.ConvergenceNorm.L2, first["evidence_nats"]
    )
    assert second["evidence_nats"] == pytest.approx(
        2 * first["evidence_nats"], rel=1e-12
    )
    spent_budget = gp.rows_agree(row, gpr_optim.ConvergenceNorm.L2, 1.0)
    assert spent_budget["verdict"] == gpr_optim.RowsVerdict.Contradicted
    # An unbounded budget is a measured one: it stays contradicted.
    unbounded = gp.rows_agree(row, gpr_optim.ConvergenceNorm.L2, np.inf)
    assert unbounded["verdict"] == gpr_optim.RowsVerdict.Contradicted
    assert unbounded["evidence_nats"] == np.inf

    missing_energy = gpr_optim.Observation()
    missing_energy.R = row.R
    missing_energy.G = row.G
    with pytest.raises(InvalidArgumentError):
        gp.rows_agree(missing_energy)
    not_finite = _dimer_row(1.3)
    not_finite.E = np.array([[np.nan]])
    with pytest.raises(InvalidArgumentError):
        gp.rows_agree(not_finite)
    not_finite = _dimer_row(1.3)
    not_finite.R[0, 0] = np.nan
    with pytest.raises(InvalidArgumentError):
        gp.rows_agree(not_finite)
    not_finite = _dimer_row(1.3)
    not_finite.G[0, -1] = np.inf
    with pytest.raises(InvalidArgumentError):
        gp.rows_agree(not_finite)
    with pytest.raises(InvalidArgumentError):
        gp.rows_agree(row, gpr_optim.ConvergenceNorm.L2, -0.5)
    with pytest.raises(InvalidArgumentError):
        gp.rows_agree(row, gpr_optim.ConvergenceNorm.L2, np.nan)
    with pytest.raises(NotTrainedError):
        gpr_optim.GaussianProcessRegression().rows_agree(row)


def test_core_rows_agree_rejects_student_t_process():
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        cfg, np.zeros(2, dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )

    params = gpr_optim.default_gpr_parameters()
    params["max_iter"] = 2
    params["report_level"] = 0
    obs = gpr_optim.Observation()
    r0 = np.array([0.0, 0.0, 0.0, 0.95, 0.0, 0.0])
    r1 = np.array([0.0, 0.0, 0.0, 1.35, 0.0, 0.0])
    e0, g0 = potential_lj(r0, 2)
    e1, g1 = potential_lj(r1, 2)
    obs.R = np.vstack([r0, r1])
    obs.E = np.array([[e0], [e1]], dtype=np.float64)
    obs.G = np.vstack([g0, g1])

    tp = gpr_optim.StudentTProcessRegression()
    with pytest.raises(InvalidArgumentError, match="GP model"):
        tp.rows_agree(obs)
    tp.initialize(params, cfg)
    tp.set_hyperparameters(obs, cfg)
    tp.optimize(obs)
    with pytest.raises(InvalidArgumentError, match="GP model"):
        tp.rows_agree(obs)


def test_core_rows_agree_uses_reported_force_variance_exactly_once():
    params = gpr_optim.default_gpr_parameters()
    params["max_iter"] = 100
    params["report_level"] = 0
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 9))
    cfg.is_frozen = np.zeros((1, 3), dtype=np.uint8)
    cfg.id = np.array([[0, 1, 2]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        cfg, np.zeros(3, dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )

    positions = []
    energies = []
    gradients = []
    for index in range(5):
        position = np.array(
            [
                0.0,
                0.0,
                0.0,
                1.0 + 0.1 * index,
                0.0,
                0.0,
                0.4 + 0.03 * index,
                1.1 + 0.05 * index,
                0.0,
            ]
        )
        energy, gradient = potential_lj(position, 3)
        positions.append(position)
        energies.append(energy + (2.0 if index % 2 == 0 else -2.0))
        gradients.append(
            np.asarray(gradient)
            + np.where((index + np.arange(9)) % 2 == 0, 2.0, -2.0)
        )
    observations = gpr_optim.Observation()
    observations.R = np.vstack(positions)
    observations.E = np.asarray(energies).reshape(-1, 1)
    observations.G = np.vstack(gradients)
    gp = gpr_optim.GaussianProcessRegression()
    gp.initialize(params, cfg)
    gp.set_hyperparameters(observations, cfg)
    gp.optimize(observations)

    query = np.array([[0.0, 0.0, 0.0, 1.25, 0.0, 0.0, 0.48, 1.22, 0.0]])
    mean_energy, mean_gradient, _, gradient_variance = gp.predict_full(query)
    reported_force_sd = np.linalg.norm(
        np.sqrt(np.maximum(gradient_variance[0], 0.0))
    )
    assert reported_force_sd > 0.0
    measured = gpr_optim.Observation()
    measured.R = query
    measured.E = mean_energy
    measured.G = mean_gradient.copy()
    measured.G[0, 0] += 2.0 * reported_force_sd

    judged = gp.rows_agree(measured)
    assert judged["verdict"] == gpr_optim.RowsVerdict.Contradicted
    assert judged["evidence_nats"] == pytest.approx(1.5, abs=1e-12)


def test_high_level_rows_agree_budget_accumulates_until_the_next_fit():
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    from gpr_optim import Surrogate

    gp = GaussianProcess(
        chain=Surrogate.map().hssvd(),
        gpr_params={
            **gpr_optim.default_gpr_parameters(),
            "max_iter": 100,
            "report_level": 0,
        },
    )
    for bond in (0.95, 1.05, 1.2, 1.4, 1.7):
        gp.observe(_lj_atoms(bond))
    gp.fit()

    def surprise(spreads: float):
        base = _lj_atoms(1.3)
        prediction = gp.predict_with_uncertainty(base)
        row = Atoms("Ar2", positions=base.get_positions(), cell=base.get_cell(), pbc=False)
        row.calc = SinglePointCalculator(
            row,
            energy=prediction.energy + spreads * prediction.energy_std,
            forces=prediction.forces,
        )
        return row

    # sqrt(2.5) spreads of energy error with exact forces is 0.75 nat: alone
    # consistent, together contradicted.
    spreads = float(np.sqrt(2.5))
    first = gp.rows_agree([surprise(spreads)])
    assert first["verdict"] == gpr_optim.RowsVerdict.Consistent
    assert first["evidence_nats"] == pytest.approx(0.75, abs=1e-9)
    second = gp.rows_agree([surprise(spreads)])
    assert second["verdict"] == gpr_optim.RowsVerdict.Contradicted
    assert second["evidence_nats"] == pytest.approx(1.5, abs=1e-9)

    gp.train_warm()
    reset = gp.rows_agree([surprise(0.0)])
    assert reset["verdict"] == gpr_optim.RowsVerdict.Consistent
    assert reset["evidence_nats"] == 0.0
    again = gp.rows_agree([surprise(spreads)])
    assert again["evidence_nats"] == pytest.approx(0.75, abs=1e-9)


def test_high_level_rows_agree_keeps_unbounded_evidence_contradicted():
    # An energy of 1e200 is finite, but its squared ratio to the posterior
    # spread is not. The running total the model keeps is +inf, and every
    # later judgement stays contradicted at +inf until the next fit.
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    from gpr_optim import Surrogate

    gp = GaussianProcess(
        chain=Surrogate.map().hssvd(),
        gpr_params={
            **gpr_optim.default_gpr_parameters(),
            "max_iter": 100,
            "report_level": 0,
        },
    )
    for bond in (0.95, 1.05, 1.2, 1.4, 1.7):
        gp.observe(_lj_atoms(bond))
    gp.fit()

    def measured(energy=None):
        base = _lj_atoms(1.3)
        prediction = gp.predict_with_uncertainty(base)
        row = Atoms("Ar2", positions=base.get_positions(), cell=base.get_cell(), pbc=False)
        row.calc = SinglePointCalculator(
            row,
            energy=prediction.energy if energy is None else energy,
            forces=prediction.forces,
        )
        return row

    for _ in range(2):
        judged = gp.rows_agree([measured(1.0e200)])
        assert judged["verdict"] == gpr_optim.RowsVerdict.Contradicted
        assert judged["evidence_nats"] == np.inf
    judged = gp.rows_agree([measured()])
    assert judged["verdict"] == gpr_optim.RowsVerdict.Contradicted
    assert judged["evidence_nats"] == np.inf

    gp.train_warm()
    reset = gp.rows_agree([measured()])
    assert reset["verdict"] == gpr_optim.RowsVerdict.Consistent
    assert reset["evidence_nats"] == 0.0


def test_core_train_warm_rollback_on_failure():
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        cfg, np.zeros(2, dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )

    params = gpr_optim.default_gpr_parameters()
    params["max_iter"] = 2
    params["sigma2"] = 0.0
    params["jitter_sigma2"] = 0.0
    params["report_level"] = 0
    obs_two = gpr_optim.Observation()
    r0 = np.array([0.0, 0.0, 0.0, 0.95, 0.0, 0.0])
    r1 = np.array([0.0, 0.0, 0.0, 1.35, 0.0, 0.0])
    e0, g0 = potential_lj(r0, 2)
    e1, g1 = potential_lj(r1, 2)
    obs_two.R = np.vstack([r0, r1])
    obs_two.E = np.array([[e0], [e1]], dtype=np.float64)
    obs_two.G = np.vstack([g0, g1])

    tp = gpr_optim.StudentTProcessRegression()
    tp.initialize(params, cfg)
    tp.set_hyperparameters(obs_two, cfg)
    tp.optimize(obs_two)
    with pytest.raises(InvalidArgumentError, match="GP model"):
        tp.train_warm(obs_two, cfg)
    with pytest.raises(InvalidArgumentError, match="GP model"):
        tp.rows_agree(obs_two)

    gp = gpr_optim.GaussianProcessRegression()
    gp.initialize(params, cfg)
    gp.set_hssvd_backend(False)
    gp.set_hyperparameters(obs_two, cfg)
    gp.optimize(obs_two)

    probe = np.array([[0.0, 0.0, 0.0, 1.15, 0.0, 0.0]])
    before_pred = gp.predict_full(probe)
    before_ls = gp.get_length_scales()
    before_magn = gp.get_magn_sigma2()
    before_sigma2 = gp.get_sigma2()

    singular = gpr_optim.Observation()
    singular.R = np.vstack([r0, r0])
    singular.E = np.array([[0.0], [1.0e-15]], dtype=np.float64)
    singular.G = np.vstack([g0, g0])
    with pytest.raises(OptimizerError, match="factorization"):
        gp.train_warm(singular, cfg)
    assert gp.is_decomposed_successfully()
    assert gp.get_length_scales() == before_ls
    assert gp.get_magn_sigma2() == before_magn
    assert gp.get_sigma2() == before_sigma2
    for arr_after, arr_before in zip(gp.predict_full(probe), before_pred):
        np.testing.assert_array_equal(arr_after, arr_before)


def test_core_train_warm_rff_throw_restores_retained_state():
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        cfg, np.zeros(2, dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )

    r0 = np.array([0.0, 0.0, 0.0, 0.95, 0.0, 0.0])
    r1 = np.array([0.0, 0.0, 0.0, 1.45, 0.0, 0.0])
    e0, g0 = potential_lj(r0, 2)
    e1, g1 = potential_lj(r1, 2)
    obs_one = gpr_optim.Observation()
    obs_one.R = r0.reshape(1, -1)
    obs_one.E = np.array([[e0]], dtype=np.float64)
    obs_one.G = np.asarray(g0, dtype=np.float64).reshape(1, -1)
    obs_two = gpr_optim.Observation()
    obs_two.R = np.vstack([r0, r1])
    obs_two.E = np.array([[e0], [e1]], dtype=np.float64)
    obs_two.G = np.vstack([g0, g1])

    rff_params = gpr_optim.default_gpr_parameters()
    rff_params["max_iter"] = 10
    rff_params["sigma2"] = 0.05
    rff_params["report_level"] = 0

    rff_gp = gpr_optim.GaussianProcessRegression()
    rff_gp.initialize(rff_params, cfg)
    rff_gp.enable_rff_feature_selection(0.0)
    rff_gp.set_hyperparameters(obs_one, cfg)
    rff_gp.optimize(obs_one)

    probe = np.array([[0.0, 0.0, 0.0, 1.15, 0.0, 0.0]])
    rff_before_pred = rff_gp.predict_full(probe)
    rff_before_ls = rff_gp.get_length_scales()
    rff_before_magn = rff_gp.get_magn_sigma2()
    rff_before_sigma2 = rff_gp.get_sigma2()

    with pytest.raises(InternalError, match="RFF feature selection"):
        rff_gp.train_warm(obs_two, cfg)
    assert rff_gp.get_length_scales() == rff_before_ls
    assert rff_gp.get_magn_sigma2() == rff_before_magn
    assert rff_gp.get_sigma2() == rff_before_sigma2
    for arr_after, arr_before in zip(rff_gp.predict_full(probe), rff_before_pred):
        np.testing.assert_array_equal(arr_after, arr_before)


def test_core_train_warm_wall_clock_refusal_and_rollback():
    gp, obs, cfg = _dimer_core_gp()
    probe = _dimer_row(1.3).R
    before_pred = gp.predict_full(probe)
    before_ls = gp.get_length_scales()
    before_magn = gp.get_magn_sigma2()
    before_sigma2 = gp.get_sigma2()

    all_rows = _stack(obs, _dimer_row(1.3))
    gp.set_max_wall_seconds(1.0e-9)
    assert gp.wall_clock_limit_reached()
    with pytest.raises(OptimizerError, match="wall-clock"):
        gp.train_warm(all_rows, cfg)
    assert gp.get_length_scales() == before_ls
    assert gp.get_magn_sigma2() == before_magn
    assert gp.get_sigma2() == before_sigma2
    for arr_after, arr_before in zip(gp.predict_full(probe), before_pred):
        np.testing.assert_array_equal(arr_after, arr_before)

    gp.set_max_wall_seconds(0.0)
    assert not gp.wall_clock_limit_reached()
    gp.train_warm(all_rows, cfg)
    assert gp.is_decomposed_successfully()


class _StubAtoms:
    """Minimal duck-typed Atoms for GaussianProcess tests without ASE."""

    def __init__(self, positions, energy: float, forces):
        self.positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        self.numbers = np.array([18, 18], dtype=np.int32)
        self.cell = np.diag([12.0, 12.0, 12.0])
        self.pbc = np.array([False, False, False], dtype=bool)
        self._energy = float(energy)
        self._forces = np.asarray(forces, dtype=np.float64).reshape(-1, 3)

    def __len__(self) -> int:
        return len(self.numbers)

    def get_positions(self) -> np.ndarray:
        return self.positions.copy()

    def get_atomic_numbers(self) -> np.ndarray:
        return self.numbers.copy()

    def get_masses(self) -> np.ndarray:
        return np.array([39.948, 39.948], dtype=np.float64)

    def get_potential_energy(self) -> float:
        return self._energy

    def get_forces(self) -> np.ndarray:
        return self._forces.copy()

    def copy(self) -> "_StubAtoms":
        return _StubAtoms(self.positions.copy(), self._energy, self._forces.copy())


def _lj_stub_atoms(bond: float) -> _StubAtoms:
    pos = np.array([0.0, 0.0, 0.0, bond, 0.0, 0.0], dtype=np.float64)
    energy, gradient = potential_lj(pos, 2)
    return _StubAtoms(pos, energy, -np.asarray(gradient, dtype=np.float64))


def test_high_level_train_warm_keeps_evidence_on_failure():
    from gpr_optim import Surrogate

    # 1) Failed factorization on GaussianProcess.train_warm must raise and keep
    # cumulative evidence intact.
    gp = GaussianProcess(
        chain=Surrogate.map(),
        gpr_params={
            **gpr_optim.default_gpr_parameters(),
            "max_iter": 2,
            "sigma2": 0.0,
            "jitter_sigma2": 0.0,
            "report_level": 0,
        },
    )
    gp.observe(_lj_stub_atoms(0.95))
    gp.observe(_lj_stub_atoms(1.35))
    gp.fit()

    probe_base = _lj_stub_atoms(1.15)
    pred = gp.predict_with_uncertainty(probe_base)
    surprise = _StubAtoms(
        probe_base.get_positions(),
        pred.energy + float(np.sqrt(2.5)) * pred.energy_std,
        pred.forces,
    )
    zero_surprise = _StubAtoms(
        probe_base.get_positions(), pred.energy, pred.forces
    )
    judged = gp.rows_agree([surprise])
    assert judged["verdict"] == gpr_optim.RowsVerdict.Consistent
    assert judged["evidence_nats"] == pytest.approx(0.75, abs=1e-9)

    dup = _lj_stub_atoms(0.95)
    gp._positions = [dup.get_positions().reshape(-1), dup.get_positions().reshape(-1)]
    gp._energies = [0.0, 1.0e-15]
    g_dup = (-dup.get_forces()).reshape(-1)
    gp._gradients = [g_dup, g_dup.copy()]
    with pytest.raises(OptimizerError):
        gp.train_warm()
    assert gp._evidence_spent == pytest.approx(0.75, abs=1e-9)
    kept = gp.rows_agree([zero_surprise])
    assert kept["evidence_nats"] == pytest.approx(0.75, abs=1e-9)

    # 2) Wall-clock refusal keeps cumulative evidence; clearing the limit
    # allows train_warm to succeed and then resets evidence to zero.
    gp2 = GaussianProcess(
        chain=Surrogate.map(),
        gpr_params={
            **gpr_optim.default_gpr_parameters(),
            "max_iter": 100,
            "report_level": 0,
        },
    )
    for bond in (0.95, 1.05, 1.2, 1.4, 1.7):
        gp2.observe(_lj_stub_atoms(bond))
    gp2.fit()
    probe2 = _lj_stub_atoms(1.3)
    pred2 = gp2.predict_with_uncertainty(probe2)
    surprise2 = _StubAtoms(
        probe2.get_positions(),
        pred2.energy + float(np.sqrt(2.5)) * pred2.energy_std,
        pred2.forces,
    )
    zero2 = _StubAtoms(probe2.get_positions(), pred2.energy, pred2.forces)
    assert gp2.rows_agree([surprise2])["evidence_nats"] == pytest.approx(
        0.75, abs=1e-9
    )

    gp2.observe(_lj_stub_atoms(1.3))
    gp2._gp.set_max_wall_seconds(1.0e-9)
    with pytest.raises(OptimizerError, match="wall-clock"):
        gp2.train_warm()
    assert gp2._evidence_spent == pytest.approx(0.75, abs=1e-9)
    assert gp2.rows_agree([zero2])["evidence_nats"] == pytest.approx(
        0.75, abs=1e-9
    )

    gp2._gp.set_max_wall_seconds(0.0)
    gp2.train_warm()
    assert gp2._evidence_spent == 0.0
    pred2_after = gp2.predict_with_uncertainty(probe2)
    zero2_after = _StubAtoms(
        probe2.get_positions(), pred2_after.energy, pred2_after.forces
    )
    assert gp2.rows_agree([zero2_after])["evidence_nats"] == 0.0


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


def test_python_batch_predict_full_update_and_status_parity():
    pytest.importorskip("ase")
    assert status_name(-9) == "GPR_ERR_ORACLE"
    assert status_name(0) == "GPR_SUCCESS"

    gp_core = gpr_optim.GaussianProcessRegression()
    q_mat = np.array([[0.0, 0.0, 0.0, 1.2, 0.02, 0.0], [0.0, 0.0, 0.0, 1.3, 0.05, 0.0]])
    with pytest.raises(NotTrainedError):
        gp_core.predict(q_mat)
    with pytest.raises(NotTrainedError):
        gp_core.predict_variance(q_mat)
    with pytest.raises(NotTrainedError):
        gp_core.predict_full(q_mat)
    with pytest.raises(NotTrainedError):
        gp_core.predict_batch(q_mat, with_variance=True)

    params = gpr_optim.default_gpr_parameters()
    params["max_iter"] = 20
    params["report_level"] = 0
    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = np.zeros((1, 6))
    cfg.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        cfg, np.array([0, 0], dtype=np.uint32), cfg.positions.copy(), -1.0, 1
    )
    assert cfg.n_pairtypes() == 1

    obs = gpr_optim.Observation()
    rs, es, gs = [], [], []
    for i in range(4):
        x = np.array([0.0, 0.0, 0.0, 1.0 + 0.12 * i, 0.04 * i, 0.0])
        e, g = potential_lj(x, 2)
        rs.append(x)
        es.append([e])
        gs.append(g)
    obs.R = np.array(rs)
    obs.E = np.array(es)
    obs.G = np.array(gs)

    gp_core.initialize(params, cfg)
    gp_core.set_hyperparameters(obs, cfg)
    gp_core.optimize(obs)

    new_obs = gpr_optim.Observation()
    x_new = np.array([0.0, 0.0, 0.0, 1.52, 0.16, 0.0])
    e_new, g_new = potential_lj(x_new, 2)
    new_obs.R = x_new.reshape(1, 6)
    new_obs.E = np.array([[e_new]])
    new_obs.G = g_new.reshape(1, 6)
    combined = gp_core.update(obs, new_obs, cfg)
    assert combined.R.shape == (5, 6)

    with pytest.raises(InvalidArgumentError):
        gp_core.predict_batch(np.zeros((0, 6)))
    with pytest.raises(InvalidArgumentError):
        gp_core.predict_full(np.zeros((0, 6)))

    e_full, g_full, ve_full, vg_full = gp_core.predict_full(q_mat[:1])
    e_b, g_b, ve_b, vg_b = gp_core.predict_batch(q_mat, with_variance=True)
    assert e_b.shape == (2,) and g_b.shape == (2, 6)
    assert ve_b.shape == (2,) and vg_b.shape == (2, 6)
    assert e_b[0] == pytest.approx(float(e_full.reshape(-1)[0]), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(g_b[0], g_full[0], atol=1e-12)
    assert ve_b[0] == pytest.approx(float(ve_full.reshape(-1)[0]), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(vg_b[0], vg_full[0], atol=1e-12)

    e_b2, g_b2, ve_b2, vg_b2 = gp_core.predict_batch(q_mat, with_variance=False)
    assert ve_b2 is None and vg_b2 is None
    np.testing.assert_allclose(e_b2, e_b, atol=1e-12)
    np.testing.assert_allclose(g_b2, g_b, atol=1e-12)

    # High-level GaussianProcess.predict_batch
    gp = GaussianProcess(
        gpr_params={
            **gpr_optim.default_gpr_parameters(),
            "max_iter": 20,
            "report_level": 0,
        }
    )
    for b in (1.0, 1.15, 1.30, 1.45):
        gp.observe(_lj_atoms(b))
    gp.fit()
    a1, a2 = _lj_atoms(1.2), _lj_atoms(1.35)
    eb, fb, veb, fvb = gp.predict_batch([a1, a2], with_variance=True)
    assert eb.shape == (2,) and fb.shape == (2, 2, 3)
    assert veb.shape == (2,) and fvb.shape == (2, 2, 3)
    e1, f1 = gp.predict(a1)
    assert eb[0] == pytest.approx(e1, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(fb[0], f1, atol=1e-10)


def test_python_local_periodic_and_potential_neb_with_oracle_errors():
    with pytest.raises(InvalidArgumentError):
        neb_request_index_certificate(True, -0.1)
    neb_request_index_certificate(False, 0.0)

    def _lj_force_u(positions, atomic_numbers, cell):
        pos = np.asarray(positions, dtype=np.float64).reshape(-1)
        e, g = potential_lj(pos, len(atomic_numbers))
        return float(e), (-g).reshape(-1, 3), 1e-4, 2e-4

    pot = gpr_optim.from_rgpot(_lj_force_u)
    box = np.eye(3) * 12.0
    z = np.array([18, 18], dtype=np.int32)
    r0 = np.array([0.0, 0.0, 0.0, 1.35, 0.0, 0.0])
    r1 = np.array([0.0, 0.0, 0.0, 1.08, 0.0, 0.0])

    # Check PotentialWrapper force ownership (two consecutive calls keep distinct arrays)
    e_a, f_a = pot.force(r0.reshape(2, 3), z, box)
    e_b, f_b = pot.force(r1.reshape(2, 3), z, box)
    assert np.isfinite(e_a) and np.isfinite(e_b)
    assert not np.allclose(f_a, f_b)

    # neb_search_potential
    ncfg = GPNEBConfig()
    ncfg.mode = NEBMode.Standard
    ncfg.max_outer_iter = 2
    ncfg.conv_tol = 5.0
    ncfg.verbose = False
    res_pot = neb_search_potential(pot, z, box, r0, r1, 1, ncfg)
    assert res_pot.oracle_calls > 0

    # neb_search_gp_potential with frozen atom in AtomsConfiguration
    acfg = gpr_optim.AtomsConfiguration()
    acfg.positions = r0.reshape(1, 6)
    acfg.is_frozen = np.array([[1, 0]], dtype=np.uint8)
    acfg.id = np.array([[0, 1]], dtype=np.uint32)
    acfg.atomic_nrs = np.array([[18, 18]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        acfg, np.array([0, 0], dtype=np.uint32), np.array([[1.35, 0.0, 0.0]]), -1.0, 1
    )
    gcfg = GPNEBConfig()
    gcfg.mode = NEBMode.GP_OIE
    gcfg.max_outer_iter = 2
    gcfg.conv_tol = 5.0
    gcfg.verbose = False
    res_gp_pot = neb_search_gp_potential(pot, acfg, r0, r1, 1, gcfg, box=box)
    assert res_gp_pot.oracle_calls > 0

    # neb_search_local / search_local / neb_search_local_potential
    lcfg = LocalBandConfig()
    lcfg.initial_sweep = 0
    lcfg.inner_max = 1
    lcfg.window = 4
    res_loc = search_local(
        lambda x: potential_lj(x, 2),
        r0,
        r1,
        1,
        atoms_config=acfg,
        box=box,
        config=ncfg,
        local_config=lcfg,
    )
    assert res_loc.path is not None
    np.testing.assert_allclose(res_loc.image_positions(1)[:3], r0[:3], atol=1e-12)

    res_loc_pot = neb_search_local_potential(
        pot,
        r0,
        r1,
        1,
        atomic_numbers=z,
        box=box,
        atoms_config=acfg,
        config=ncfg,
        local_config=lcfg,
    )
    assert res_loc_pot.oracle_calls > 0

    # neb_search_periodic / search_periodic / neb_search_periodic_potential
    pcfg = PeriodicBandConfig()
    pcfg.steps = 3
    pcfg.fmax = 5.0
    pcfg.verbose = 0
    pcfg.initial = int(PeriodicBandInitial.Linear)
    res_per = search_periodic(
        lambda x: potential_lj(x, 2),
        r0,
        r1,
        1,
        atoms_config=acfg,
        box=box,
        periodic_config=pcfg,
        local_config=lcfg,
    )
    assert res_per.oracle_calls > 0
    res_per_pot = neb_search_periodic_potential(
        pot,
        r0,
        r1,
        1,
        atomic_numbers=z,
        box=box,
        atoms_config=acfg,
        periodic_config=pcfg,
        local_config=lcfg,
    )
    assert res_per_pot.oracle_calls > 0

    # OracleError propagation across local/periodic/potential NEB and PotentialWrapper
    def _bad_oracle(_x):
        raise RuntimeError("boom in oracle")

    with pytest.raises(OracleError, match="boom in oracle"):
        neb_search_local(_bad_oracle, r0, r1, 1, config=ncfg, local_config=lcfg)
    with pytest.raises(OracleError, match="boom in oracle"):
        neb_search_periodic(
            _bad_oracle, r0, r1, 1, periodic_config=pcfg, local_config=lcfg
        )
    bad_pot = PotentialWrapper(lambda pos, z, f, b: float("nan"))
    with pytest.raises(OracleError):
        bad_pot.force(r0.reshape(2, 3), z, box)
    with pytest.raises(OracleError):
        neb_search_potential(bad_pot, z, box, r0, r1, 1, ncfg)


def test_marginal_likelihood_optimizer_restarts():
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

    params = gpr_optim.default_gpr_parameters()
    params["max_iter"] = 25
    params["report_level"] = 0
    probe_gp = gpr_optim.GaussianProcessRegression()
    probe_gp.initialize(params, cfg)
    probe_gp.set_hyperparameters(obs, cfg)
    probe_gp.optimize(obs)
    map_iters = probe_gp.fit_iterations()
    assert map_iters in (18, 14)
    assert probe_gp.fit_restarts() == 0

    # Fifteen iterations stop the first start short of convergence; the
    # reported iterations then cover both passes.
    params["max_iter"] = 15
    restart_gp = gpr_optim.GaussianProcessRegression()
    restart_gp.initialize(params, cfg)
    restart_report = restart_gp.train_marginal_likelihood(obs)
    assert restart_gp.fit_restarts() == 1
    assert restart_report["optimizer_iterations"] == restart_gp.fit_iterations()
    assert restart_report["optimizer_iterations"] == {18: 38, 14: 23}[map_iters]
    assert "optimizer_restarts" not in restart_report

    restart_gp.set_hyperparameters(obs, cfg)
    restart_gp.optimize(obs)
    assert restart_gp.fit_restarts() == 0

    pytest.importorskip("ase")
    from gpr_optim import Surrogate

    facade_gp = GaussianProcess(
        chain=Surrogate.map().hssvd(),
        gpr_params={
            **gpr_optim.default_gpr_parameters(),
            "max_iter": 13,
            "report_level": 0,
        },
    )
    for b in (1.0, 1.12, 1.24, 1.36, 1.50):
        facade_gp.observe(_lj_atoms(b))
    facade_gp.fit()
    assert facade_gp.fit_restarts == 0
    facade_report = facade_gp.train_marginal_likelihood()
    assert facade_gp.fit_restarts == 1
    assert facade_report["optimizer_iterations"] == facade_gp.fit_iterations


def test_rows_agree_posterior_setters_reset_accumulated_evidence():
    from gpr_optim import Surrogate

    spreads = float(np.sqrt(2.5))  # 0.75 nat per row

    def _surprise_atoms(gp: GaussianProcess, bond: float) -> _StubAtoms:
        probe = _lj_stub_atoms(bond)
        pred = gp.predict_with_uncertainty(probe)
        assert pred.energy_std > 0.0
        return _StubAtoms(
            probe.get_positions(),
            pred.energy + spreads * pred.energy_std,
            pred.forces,
        )

    setters = [
        ("set_noise_sigma2", lambda g: g._gp.set_noise_sigma2(g._gp.get_noise_sigma2() * 2.5)),
        ("set_sigma2", lambda g: g._gp.set_sigma2(g._gp.get_sigma2() * 2.5, g.to_observation())),
        ("set_magn_sigma2", lambda g: g._gp.set_magn_sigma2(g._gp.get_magn_sigma2() * 1.5)),
        (
            "set_length_scales",
            lambda g: g._gp.set_length_scales(
                [x * 1.1 for x in g._gp.get_length_scales()]
            ),
        ),
        ("set_use_ls_prior", lambda g: g._gp.set_use_ls_prior(True)),
        ("set_use_zbl_prior_mean", lambda g: g._gp.set_use_zbl_prior_mean(True)),
        ("set_rff_features_requested", lambda g: g._gp.set_rff_features_requested(24)),
        (
            "set_hyperparameter_objective_mode",
            lambda g: g._gp.set_hyperparameter_objective_mode(
                gpr_optim.HyperparameterObjectiveMode.LOO
            ),
        ),
        (
            "set_hyperparameter_optimization_mode",
            lambda g: g._gp.set_hyperparameter_optimization_mode(
                gpr_optim.HyperparameterOptimizationMode.MAP_LBFGS
            ),
        ),
    ]

    for name, mutate in setters:
        gp = GaussianProcess(
            chain=Surrogate.map(),
            gpr_params={
                **gpr_optim.default_gpr_parameters(),
                "max_iter": 100,
                "report_level": 0,
            },
        )
        for bond in (0.95, 1.05, 1.2, 1.4, 1.7):
            gp.observe(_lj_stub_atoms(bond))
        gp.fit()

        first = gp.rows_agree([_surprise_atoms(gp, 1.3)])
        assert first["verdict"] == gpr_optim.RowsVerdict.Consistent, name
        assert first["evidence_nats"] == pytest.approx(0.75, abs=1e-9), name

        mutate(gp)

        second = gp.rows_agree([_surprise_atoms(gp, 1.5)])
        assert second["verdict"] == gpr_optim.RowsVerdict.Consistent, name
        assert second["evidence_nats"] == pytest.approx(0.75, abs=1e-9), name

    # Core GaussianProcessRegression.rows_agree also refuses to mix evidence
    # across posterior_state_version changes when the caller tracks the stamp.
    core_gp, _, _ = _dimer_core_gp()
    row_a = _dimer_row(1.3)
    mean_e, mean_g, var_e, _ = core_gp.predict_full(row_a.R)
    surprise_a = _dimer_row(1.3)
    surprise_a.E = mean_e + spreads * np.sqrt(var_e)
    surprise_a.G = mean_g
    first_core = core_gp.rows_agree(surprise_a)
    assert first_core["verdict"] == gpr_optim.RowsVerdict.Consistent
    assert first_core["evidence_nats"] == pytest.approx(0.75, abs=1e-9)

    version_before = core_gp.posterior_state_version()
    assert first_core["posterior_state_version"] == version_before
    core_gp.set_noise_sigma2(core_gp.get_noise_sigma2() * 2.5)
    assert core_gp.posterior_state_version() != version_before

    for mode_setter in (
        lambda g: g.set_uncertainty_mode(gpr_optim.UncertaintyMode.BMA),
        lambda g: g.set_uncertainty_mode(gpr_optim.UncertaintyMode.MAP),
        lambda g: g.set_hssvd_backend(True),
        lambda g: g.set_hssvd_backend(False),
        lambda g: g.set_use_delta_method(True),
        lambda g: g.set_use_delta_method(False),
        lambda g: g.set_use_psis_laplace(True),
        lambda g: g.set_use_psis_laplace(False),
        lambda g: g.set_disable_output_normalization(True),
        lambda g: g.set_disable_output_normalization(False),
        lambda g: g.set_model_profile(gpr_optim.GPModelProfile.GPRD_ZBL),
        lambda g: g.set_model_profile(gpr_optim.GPModelProfile.EXTENDED),
    ):
        prev_ver = core_gp.posterior_state_version()
        mode_setter(core_gp)
        assert core_gp.posterior_state_version() != prev_ver

    row_b = _dimer_row(1.5)
    mean_e2, mean_g2, var_e2, _ = core_gp.predict_full(row_b.R)
    surprise_b = _dimer_row(1.5)
    surprise_b.E = mean_e2 + spreads * np.sqrt(var_e2)
    surprise_b.G = mean_g2
    second_core = core_gp.rows_agree(
        surprise_b,
        gpr_optim.ConvergenceNorm.L2,
        first_core["evidence_nats"],
        first_core["posterior_state_version"],
    )
    assert second_core["verdict"] == gpr_optim.RowsVerdict.Consistent
    assert second_core["evidence_nats"] == pytest.approx(0.75, abs=1e-9)

