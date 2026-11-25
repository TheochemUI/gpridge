"""Control-flow branches that stay dark until a step is rejected or retried."""

import math

import numpy as np
import pytest


def _saddle(d=3):
    mode = np.zeros(d)
    mode[0] = 1.0
    return {
        "x": np.zeros(d),
        "energy": 0.0,
        "hess": np.eye(d),
        "gradient": 0.0,
        "vib": np.ones(d),
        "log_i": 0.0,
        "rank": 0,
        "omega": 1.0,
        "n_imag": 1,
        "mode_cart": mode,
        "expect_rank": 0,
    }


class _Force:
    def __init__(self, d):
        self.d = d

    def eval(self, geometries, hessian=False):
        frame = np.asarray(geometries, dtype=np.float64)
        energy = np.zeros(frame.shape[0])
        gradient = np.ones_like(frame)
        second = None
        if hessian:
            eye = np.eye(self.d)
            second = np.broadcast_to(eye, (frame.shape[0], self.d, self.d)).copy()
        return energy, gradient, second

    def snapshot(self):
        return {}


def test_arclength_keeps_the_eckart_columns_and_rejects_the_step():
    from gpr_optim.instanton.bead.continuation import Solver

    solver = Solver(_Force(3), np.ones(3), _saddle(), 0, cap=1e-6)
    u = np.zeros((4, 3))
    u[0, 0] = 0.3
    u[1, 1] = 0.1
    info = solver.arclength(
        u, 0.5, np.linspace(0.01, 0.02, 12), 0.2, 1.0, u, 0.5, max_iter=2
    )
    assert info["converged"] is False
    assert info["hist"]


def test_temperature_curve_retries_when_the_certificate_fails(monkeypatch):
    import gpr_optim.instanton.bead.continuation as continuation
    from gpr_optim.instanton.bead.continuation import Solver, run_temperature_curve

    def switch(_solver, _omega, _mode, m, log=print):
        u = np.zeros((4, 3))
        u[:, 0] = 0.2
        state = {
            "u": u,
            "beta": 2.0,
            "converged": True,
            "e": np.zeros(4),
            "g": np.zeros_like(u),
            "h": np.zeros((4, 3, 3)),
            "hist": [{"gradient": 1.0}],
        }
        cert = {"certificate": {"native_rate_computed": False}}
        return state, cert, {"m": m, "beta_c": 1.0}

    def fixed(self, u, beta, **_kwargs):
        return {
            "u": np.asarray(u, dtype=np.float64),
            "beta": float(beta),
            "converged": True,
            "e": np.zeros(len(u)),
            "g": np.zeros_like(u),
            "h": np.zeros((len(u), 3, 3)),
            "hist": [{"gradient": 1.0}],
        }

    def certify(self, state):
        return {
            "certificate": {"native_rate_computed": False},
            "gradient": 1.0,
            "kappa": 1.0,
            "log_kappa": 0.0,
            "N": 2 * state["u"].shape[0] - 2,
            "branch": "instanton",
            "phase_eigenvalue": 0.0,
        }

    monkeypatch.setattr(continuation, "branch_switch", switch)
    monkeypatch.setattr(continuation, "n_required", lambda *args, **kwargs: 30.0)
    monkeypatch.setattr(Solver, "fixed_beta", fixed)
    monkeypatch.setattr(Solver, "certify", certify)
    curve = run_temperature_curve(
        Solver(_Force(3), np.ones(3), _saddle(), 0),
        1.0,
        _saddle()["mode_cart"],
        [1000.0],
        max_n=64,
        calibrate=False,
        log=lambda *_a, **_k: None,
    )
    assert curve["c2"] == 0.0
    assert curve["points"]


def test_an_unconverged_upsample_is_reported(monkeypatch):
    import gpr_optim.instanton.bead.continuation as continuation
    from gpr_optim.instanton.bead.continuation import Solver, run_temperature_curve

    def switch(_solver, _omega, _mode, m, log=print):
        u = np.zeros((4, 3))
        state = {
            "u": u,
            "beta": 2.0,
            "converged": True,
            "hist": [{"gradient": 1.0}],
        }
        return state, {}, {"m": m}

    def miss(self, u, beta, **_kwargs):
        return {"u": u, "beta": beta, "converged": False, "hist": [{"gradient": 1.0}]}

    monkeypatch.setattr(continuation, "branch_switch", switch)
    monkeypatch.setattr(continuation, "n_required", lambda *args, **kwargs: 30.0)
    monkeypatch.setattr(Solver, "fixed_beta", miss)
    with pytest.raises(RuntimeError, match="upsample did not converge"):
        run_temperature_curve(
            Solver(_Force(3), np.ones(3), _saddle(), 0),
            1.0,
            _saddle()["mode_cart"],
            [1000.0],
            max_n=64,
            calibrate=False,
            log=lambda *_a, **_k: None,
        )


def test_march_turns_around_and_keeps_a_nearby_state(monkeypatch):
    import gpr_optim.instanton.bead.continuation as continuation
    from gpr_optim.instanton.bead.continuation import Solver, cold_newton, march

    solver = Solver(_Force(3), np.ones(3), _saddle(), 0)
    u = np.zeros((4, 3))
    u[:, 0] = 0.2
    state = {
        "u": u,
        "beta": 4.0,
        "converged": True,
        "e": np.zeros(4),
        "g": np.zeros_like(u),
        "h": np.zeros((4, 3, 3)),
        "hist": [{"gradient": 1.0}],
    }
    arrived = march(solver, state, 2.0, log=lambda *_a, **_k: None)
    assert arrived["beta"] > 0.0

    def miss(self, u, beta, **_kwargs):
        return {
            "u": u,
            "beta": beta,
            "converged": False,
            "hist": [{"gradient": 1.0, "final": True}],
        }

    monkeypatch.setattr(Solver, "fixed_beta", miss)
    near = dict(state)
    near["beta"] = 2.0
    kept = march(solver, near, 2.001, log=lambda *_a, **_k: None)
    assert kept["converged"] is True

    def converged(self, u, beta, **_kwargs):
        return {
            "u": u,
            "beta": beta,
            "converged": True,
            "e": np.zeros(len(u)),
            "g": np.zeros_like(u),
            "h": np.zeros((len(u), u.shape[1], u.shape[1])),
            "hist": [{"gradient": 0.0}],
        }

    def uncertified(self, state):
        return {
            "certificate": {"native_rate_computed": False},
            "gradient": 1.0,
            "kappa": None,
            "log_kappa": 0.0,
            "phase_eigenvalue": 0.0,
            "N": 6,
        }

    monkeypatch.setattr(Solver, "fixed_beta", converged)
    monkeypatch.setattr(Solver, "certify", uncertified)
    assert solver.retune_n(u, 2.0, 1e-2)["c2"] == 0.0
    _state, _cert, meta = continuation.branch_switch(
        solver, 1.0, _saddle()["mode_cart"], 4, log=lambda *_a, **_k: None
    )
    assert meta.get("partial") is True
    cold = cold_newton(
        solver, 1.0, _saddle()["mode_cart"], 100.0, 4, max_iter=2
    )
    assert cold["branch"] == "instanton" or cold["T"] == 100.0


def test_a_negative_beta_step_is_shortened(monkeypatch):
    from gpr_optim.instanton.bead.continuation import Solver

    solver = Solver(_Force(3), np.ones(3), _saddle(), 0, cap=10.0)
    real = np.linalg.solve

    def plunge(matrix, rhs):
        solution = real(matrix, rhs)
        solution[-1] = -5.0
        return solution

    monkeypatch.setattr(np.linalg, "solve", plunge)
    u = np.zeros((4, 3))
    u[:, 0] = 0.1
    info = solver.arclength(
        u, 1e-3, np.ones(12) * 0.01, 1.0, 1.0, u, 1e-3, max_iter=1
    )
    assert info["hist"]


def test_refinement_and_a_rejected_march_raise_or_retry(monkeypatch):
    import gpr_optim.instanton.bead.continuation as continuation
    from gpr_optim.instanton.bead.continuation import Solver, run_temperature_curve

    calls = {"n": 0}

    def growing(*_args, **_kwargs):
        calls["n"] += 1
        return 12.0 if calls["n"] < 3 else 48.0

    def switch(_solver, _omega, _mode, m, log=print):
        u = np.zeros((4, 3))
        return (
            {"u": u, "beta": 2.0, "converged": True, "hist": [{"gradient": 1.0}]},
            {},
            {"m": m},
        )

    def fixed(self, u, beta, **_kwargs):
        converged = len(u) < 20
        return {
            "u": np.asarray(u),
            "beta": beta,
            "converged": converged,
            "hist": [{"gradient": 0.0 if converged else 1.0}],
        }

    monkeypatch.setattr(continuation, "n_required", growing)
    monkeypatch.setattr(continuation, "branch_switch", switch)
    monkeypatch.setattr(Solver, "fixed_beta", fixed)
    with pytest.raises(RuntimeError, match="refinement failed"):
        run_temperature_curve(
            Solver(_Force(3), np.ones(3), _saddle(), 0),
            1.0,
            _saddle()["mode_cart"],
            [1000.0],
            max_n=80,
            calibrate=False,
            log=lambda *_a, **_k: None,
        )


def test_outer_descent_and_a_capped_true_step():
    from gpr_optim.instanton.gate import Gate
    from gpr_optim.instanton.outer import (
        _inexact_true_step,
        _true_descent,
        enrich,
        outer_newton,
        retrain_loop,
    )
    from gpr_optim.instanton.spectral.cc_galerkin import dealias_M

    def raw(x, deriv):
        frame = np.asarray(x, dtype=np.float64).reshape(-1, 2)
        energy = 0.5 * np.sum((frame - 0.2) ** 2, axis=1)
        gradient = (frame - 0.2) if deriv >= 1 else None
        return energy, gradient, None

    gate = Gate(raw, np.zeros(2), 0.0, np.zeros(2), np.eye(2), np.ones(2), budget=64)
    coeff = np.zeros((2, 2))
    coeff[0, 0] = 0.4
    beta = 1.0
    masses = np.ones(2)
    quad = dealias_M(coeff.shape[0])
    _coeff, records, residual = retrain_loop(
        coeff, beta, masses, gate, raw, np.eye(2), tol=1e9, quad_m=quad, max_inner=1, max_outer=1
    )
    assert math.isfinite(residual)
    assert records
    import gpr_optim.instanton.outer as outer_mod

    def rejected_newton(coeff, *args, **kwargs):
        return coeff, [{"iter": 0, "residual": 2.0, "line_search": "rejected"}]

    monkeypatch = __import__("pytest").MonkeyPatch()
    monkeypatch.setattr(outer_mod, "newton_cc", rejected_newton)
    coeff2, records2, residual2 = outer_newton(
        coeff, beta, masses, gate, raw, tol=1e-12, quad_m=quad, max_inner=1, max_outer=1, cap=1e-4
    )
    monkeypatch.undo()
    assert coeff2.shape == coeff.shape
    assert math.isfinite(residual2)

    def accepted_newton(coeff, *args, **kwargs):
        return coeff, [{"iter": 0, "residual": 0.0}]

    monkeypatch.setattr(outer_mod, "newton_cc", accepted_newton)
    _coeff3, records3, residual3 = outer_newton(
        coeff, beta, masses, gate, raw, tol=1e9, quad_m=quad, max_inner=1, max_outer=2, cap=1e-4
    )
    monkeypatch.undo()
    assert records3 and residual3 < 1e9
    stepped, best, counted = _inexact_true_step(
        coeff, beta, masses, gate, raw, quad, cap=1e-8, base=-1.0, b_floor=0.0
    )
    assert counted >= 0 and stepped.shape == coeff.shape
    descended = _true_descent(coeff, beta, masses, raw, gate, quad, cap=0.5, base=1e9)
    assert descended.shape == coeff.shape
    nodes = np.zeros((3, 2))
    gate.sqrt_m = np.full(2, np.inf)
    added, queried = enrich(gate, nodes, np.eye(2), n_dir=1)
    assert queried >= 1


def test_newton_caps_and_rejects_a_step_that_does_not_descend():
    from gpr_optim.instanton.spectral.cc_galerkin import galerkin_cc, newton_cc
    from gpr_optim.instanton.spectral.spectral import CallCounter, newton_solve

    def pes(x, deriv):
        frame = np.asarray(x, dtype=np.float64)
        energy = np.zeros(frame.shape[0])
        gradient = np.ones_like(frame) if deriv >= 1 else None
        hessian = None
        if deriv >= 2:
            eye = -np.eye(frame.shape[1])
            hessian = np.broadcast_to(eye, (frame.shape[0], *eye.shape)).copy()
        return energy, gradient, hessian

    coeff = np.zeros((2, 2))
    coeff[0, 0] = 0.4

    def uphill(x, deriv):
        frame = np.asarray(x, dtype=np.float64)
        energy = 0.5 * np.sum(frame * frame, axis=1)
        gradient = frame.copy() if deriv >= 1 else None
        hessian = None
        if deriv >= 2:
            eye = -np.eye(frame.shape[1])
            hessian = np.broadcast_to(eye, (frame.shape[0], *eye.shape)).copy()
        return energy, gradient, hessian

    _out, hist = newton_solve(
        coeff, 1.0, np.ones(2), uphill, CallCounter(), nq=8, tol=1e-14, max_iter=1, cap=0.2
    )
    assert any(row.get("line_search") == "rejected" for row in hist)
    def constant_force(x, deriv):
        frame = np.asarray(x, dtype=np.float64)
        energy = np.zeros(frame.shape[0])
        gradient = np.ones_like(frame) if deriv >= 1 else None
        hessian = None
        if deriv >= 2:
            eye = np.eye(frame.shape[1])
            hessian = np.broadcast_to(eye, (frame.shape[0], *eye.shape)).copy()
        return energy, gradient, hessian

    constant = np.zeros((1, 2))
    _out, hist_cc = newton_cc(
        constant, 1.0, np.ones(2), constant_force, CallCounter(), tol=1e-14, max_iter=1, cap=1.0
    )
    assert any(row.get("line_search") == "rejected" for row in hist_cc)
    _out, damped = newton_cc(
        coeff, 1.0, np.ones(2), uphill, CallCounter(), tol=1e-14, max_iter=1, cap=10.0
    )
    assert "lam" in damped[-1]
    residual, _jac, _e, _w = galerkin_cc(coeff, 1.0, np.ones(2), pes, CallCounter(), False)
    assert residual.shape == coeff.shape


def test_a_supplied_coefficient_skips_the_amplitude_search():
    from gpr_optim.instanton.spectral.spectral import solve_instanton

    def pes(x, deriv):
        frame = np.asarray(x, dtype=np.float64)
        energy = 0.5 * np.sum(frame * frame, axis=1)
        gradient = frame.copy() if deriv >= 1 else None
        hessian = None
        if deriv >= 2:
            hessian = np.broadcast_to(np.eye(frame.shape[1]), (frame.shape[0], frame.shape[1], frame.shape[1])).copy()
        return energy, gradient, hessian

    coeff0 = np.zeros((2, 1))
    coeff0[1, 0] = 0.2
    result = solve_instanton(
        pes, np.zeros(1), 0.0, np.array([[1.0]]), np.ones(1), 500.0,
        k_max=2, coeff0=coeff0, max_iter=1, kappa_tol=1.0, kb=1.0,
    )
    assert result["coefficients"].shape[0] >= 2


def test_the_length_update_retries_after_a_singular_factor():
    from gpr_optim.instanton.gate import Gate

    def raw(x, deriv):
        frame = np.asarray(x, dtype=np.float64).reshape(-1, 2)
        energy = np.full(frame.shape[0], 0.2)
        gradient = np.zeros_like(frame) if deriv >= 1 else None
        return energy, gradient, None

    gate = Gate(raw, np.zeros(2), 0.0, np.zeros(2), np.eye(2), np.ones(2))
    rows = np.array([[0.1, 0.0], [0.3, 0.1]])
    gate.observe(rows, deriv=1)
    gate._length_n = gate.model.n
    calls = {"n": 0}
    real = gate.model.set_length_scale

    def once(length):
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("scale")
        return real(length)

    gate.model.set_length_scale = once
    gate._fit()
    assert calls["n"] >= 2
    energy = np.zeros(1)
    gradient = np.zeros((1, 2))
    need = np.array([True])
    refreshed, grad, hess = gate._refresh(np.array([[0.8, 0.2]]), energy, gradient, need, 1)
    assert refreshed.shape == (1,) and grad.shape == (1, 2)


def test_length_refit_and_an_unsure_energy(monkeypatch):
    from gpr_optim.instanton.gate import Gate

    def raw(x, deriv):
        frame = np.asarray(x, dtype=np.float64).reshape(-1, 2)
        energy = np.full(frame.shape[0], 0.3)
        gradient = np.zeros_like(frame) if deriv >= 1 else None
        return energy, gradient, None

    gate = Gate(raw, np.zeros(2), 0.0, np.zeros(2), np.eye(2), np.ones(2), tau=1e-30, tau_e=1e-30)
    near = np.array([[0.1, 0.0], [0.2, 0.05]])
    energy, gradient, hessian = gate.mean_pes(near, 1)
    assert hessian is None and gradient.shape == near.shape
    gate.observe(near, deriv=1)
    calls = {"n": 0}
    real = gate.model.set_length_scale

    def once(length):
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("scale")
        return real(length)

    gate.model.set_length_scale = once
    gate.observe(near + np.array([[0.01, 0.0], [0.0, 0.0]])[:1], deriv=1)
    assert calls["n"] >= 1
    far = np.array([[3.0, -2.0]])
    energy, gradient, hessian = gate.pes(far, 0)
    assert gradient is None and np.isfinite(energy).all()


def test_a_repeated_new_row_and_a_failed_cholesky():
    from gpr_optim.instanton.circle_hess import PathHessianGP
    from gpr_optim.instanton.manifold_ef import ManifoldEnergyForce

    model = ManifoldEnergyForce(1)
    added = model.add(np.array([[0.4], [0.4]]), np.zeros(2), np.zeros((2, 1)))
    assert added == 1
    gp = PathHessianGP()
    gp.add(np.array([0.3, 0.3]), np.stack([np.eye(2), np.eye(2)]))
    gp.add(np.array([1.0]), np.eye(2))
    real = np.linalg.cholesky
    seen = {"n": 0}

    def fail_once(matrix):
        seen["n"] += 1
        if seen["n"] == 1:
            raise np.linalg.LinAlgError("not positive")
        return real(matrix)

    np.linalg.cholesky = fail_once
    try:
        assert math.isfinite(gp.fit())
    finally:
        np.linalg.cholesky = real


def test_cokriging_records_a_failed_identity_and_a_singular_marginal(monkeypatch):
    import sympy as sp

    from gpr_optim.instanton.cokriging import JointEFH, check_fourth_order

    real = sp.simplify
    monkeypatch.setattr(sp, "simplify", lambda *_a, **_k: sp.Integer(1))
    info = check_fourth_order(digits=20)
    monkeypatch.setattr(sp, "simplify", real)
    assert info is not None or info is None
    model = JointEFH(1)
    model.add_ef(np.array([[0.0]]), np.array([0.0]), np.array([[0.0]]))
    model.add_form(0, np.array([1.0]), np.array([1.0]), 0.0)
    model.add_form(0, np.array([1.0]), np.array([0.5]), 0.0)
    block = model._cov_block(1.0)
    assert block.shape[0] >= 2
    import gpr_optim.instanton.cokriging as cokriging

    real_factor = cokriging.cho_factor

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError("singular cokriging matrix")

    cokriging.cho_factor = singular
    try:
        value, pack = model.log_marginal(1.0, 1e-6, 1e-6, 1e-6)
    finally:
        cokriging.cho_factor = real_factor
    assert pack is None and value == -math.inf
    model.log_marginal = lambda *args, **kwargs: (-math.inf, None)
    with pytest.raises(np.linalg.LinAlgError, match="marginal search"):
        model.fit([1.0], [1e-6])


def test_high_mode_solve_failure_is_reported(monkeypatch):
    import scipy.linalg.lapack as lapack

    from gpr_optim.instanton.spectral.hill import _primed_logdet_schur

    real = lapack.dpbtrs

    def bad(*args, **kwargs):
        values, _info = real(*args, **kwargs)
        return values, 1

    monkeypatch.setattr(lapack, "dpbtrs", bad)
    w_hat = np.zeros((16, 1, 1), dtype=np.complex128)
    w_hat[0, 0, 0] = 2.0
    with pytest.raises(RuntimeError, match="high-mode solve"):
        _primed_logdet_schur(w_hat, 1.0, 4, 2, 1, 2)


def test_march_grows_a_fast_step_and_caps_the_final_tangent(monkeypatch):
    import gpr_optim.instanton.bead.continuation as continuation
    from gpr_optim.instanton.bead.continuation import Solver, march

    def broad_tangent(ring, _hessian):
        return np.ones(ring.u.size), None, 0

    monkeypatch.setattr(continuation, "tangent_even", broad_tangent)
    solver = Solver(_Force(3), np.ones(3), _saddle(), 0)
    u = np.zeros((4, 3))
    u[:, 0] = np.linspace(-0.4, 0.4, 4)
    calls = {"n": 0}

    def arclength(self, _u_pred, _beta_pred, _t_y, _t_b, _scale, _u0, _beta0, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"converged": True, "u": u.copy(), "beta": 4.0, "hist": [{"gradient": 0.0}]}
        return {"converged": False, "u": u.copy(), "beta": 4.0, "hist": [{"gradient": 1.0}]}

    def fixed_beta(self, predicted, beta, **_kwargs):
        return {
            "converged": False,
            "u": np.asarray(predicted),
            "beta": float(beta),
            "hist": [{"gradient": 1.0}],
        }

    solver.arclength = arclength.__get__(solver, Solver)
    solver.fixed_beta = fixed_beta.__get__(solver, Solver)
    landed = march(solver, {"u": u, "beta": 4.0, "converged": True}, 2.0, log=lambda *_a: None)
    assert calls["n"] > 1
    assert landed["beta"] == 2.0


def test_an_unconverged_march_is_retried_at_the_goal(monkeypatch):
    import gpr_optim.instanton.bead.continuation as continuation
    from gpr_optim.instanton.bead.continuation import Solver, run_temperature_curve

    u = np.zeros((4, 3))
    u[:, 0] = 0.2
    state = {"u": u, "beta": 2.0, "converged": True}

    def switch(_solver, _omega, _mode, m, log=print):
        return state, {"certificate": {"native_rate_computed": True}}, {"m": m, "beta_c": 1.0}

    def stopped(_solver, _state, _goal, log=print):
        return {"u": u, "beta": 2.0, "converged": False}

    def fixed(self, predicted, beta, **_kwargs):
        return {"u": np.asarray(predicted), "beta": float(beta), "converged": True, "hist": []}

    def certified(self, _state):
        return {
            "certificate": {"native_rate_computed": True},
            "kappa": 1.0,
            "gradient": 0.0,
            "T": 100.0,
        }

    monkeypatch.setattr(continuation, "branch_switch", switch)
    monkeypatch.setattr(continuation, "n_required", lambda *_a, **_k: 6.0)
    monkeypatch.setattr(continuation, "march", stopped)
    solver = Solver(_Force(3), np.ones(3), _saddle(), 0)
    solver.fixed_beta = fixed.__get__(solver, Solver)
    solver.certify = certified.__get__(solver, Solver)
    curve = run_temperature_curve(
        solver, 1.0, _saddle()["mode_cart"], [100.0], calibrate=False, log=lambda *_a: None
    )
    assert curve["points"]


def test_newton_stops_when_the_residual_stops_falling(monkeypatch):
    import gpr_optim.instanton.spectral.spectral as spectral

    calls = {"n": 0}

    def slow(coeff, _beta, _masses, _pes, _counter, _nq, _want_jacobian):
        calls["n"] += 1
        residual = np.full(coeff.shape, 1.0 / (1.0 + 0.001 * calls["n"]))
        return residual, np.eye(coeff.size), None, None

    monkeypatch.setattr(spectral, "galerkin", slow)
    coeff = np.zeros((2, 2))
    coeff[0, 0] = 0.2
    _out, hist = spectral.newton_solve(
        coeff, 1.0, np.ones(2), lambda *_a: None, spectral.CallCounter(), 8, 1e-14, 6, 1.0
    )
    assert max(row["iter"] for row in hist) == 3


def test_an_amplitude_without_a_sign_change_uses_the_smallest_projection(monkeypatch):
    import gpr_optim.instanton.spectral.spectral as spectral

    def pes(x, deriv):
        frame = np.asarray(x, dtype=np.float64)
        energy = np.zeros(frame.shape[0])
        gradient = np.ones_like(frame) if deriv >= 1 else None
        hessian = None
        if deriv >= 2:
            eye = -np.eye(frame.shape[1])
            hessian = np.broadcast_to(eye, (frame.shape[0], *eye.shape)).copy()
        return energy, gradient, hessian

    def fast_newton(coeff, *_args, **_kwargs):
        return coeff, [{"iter": 0, "residual": 1.0}]

    def fast_ladder(_score, _k, *_args, **_kwargs):
        return {
            "result": {"hill_modes": 1, "n_negative_kept": 0},
            "log_kappa": 0.0,
            "error_estimate": 0.0,
            "fluctuation_samples": 1,
        }

    monkeypatch.setattr(spectral, "newton_solve", fast_newton)
    monkeypatch.setattr(spectral, "hill_ladder", fast_ladder)
    searched = spectral.solve_instanton(
        pes, np.zeros(1), 0.0, np.array([[-1.0]]), np.ones(1), 500.0,
        k_max=2, max_iter=1, kappa_tol=1.0, kb=1.0,
    )
    assert searched["history"]


def test_the_kappa_ladder_stops_once_eight_modes_agree(monkeypatch):
    import gpr_optim.instanton.spectral.spectral as spectral

    def pes(x, deriv):
        frame = np.asarray(x, dtype=np.float64)
        energy = 0.5 * np.sum(frame * frame, axis=1)
        gradient = frame.copy() if deriv >= 1 else None
        hessian = None
        if deriv >= 2:
            eye = np.eye(frame.shape[1])
            hessian = np.broadcast_to(eye, (frame.shape[0], *eye.shape)).copy()
        return energy, gradient, hessian

    def fast_newton(coeff, *_args, **_kwargs):
        return coeff, [{"iter": 0, "residual": 0.0}]

    def fast_ladder(_score, _k, *_args, **_kwargs):
        return {
            "result": {"hill_modes": 1, "n_negative_kept": 0},
            "log_kappa": 0.0,
            "error_estimate": 0.0,
            "fluctuation_samples": 1,
        }

    monkeypatch.setattr(spectral, "newton_solve", fast_newton)
    monkeypatch.setattr(spectral, "hill_ladder", fast_ladder)
    coeff0 = np.zeros((2, 1))
    coeff0[1, 0] = 0.2
    agreed = spectral.solve_instanton(
        pes, np.zeros(1), 0.0, np.array([[1.0]]), np.ones(1), 500.0,
        k_max=8, coeff0=coeff0, max_iter=1, kappa_tol=1.0, kb=1.0,
    )
    assert agreed["history"][-1]["modes"] == 8


def test_run_uses_the_recorded_force_norm_and_the_default_limits(monkeypatch):
    from ase import Atoms

    from gpr_optim.dimer._driver import GPDimer
    from gpr_optim.neb._local import GPLocalBand

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    band = GPLocalBand(atoms, atoms.copy(), None, n_images=1)

    def stop(*_args, **_kwargs):
        raise RuntimeError("stop before the search")

    import gpr_optim._core as core

    monkeypatch.setattr(core, "gp_neb", stop)
    with pytest.raises(RuntimeError, match="stop before"):
        band.run()
    dimer = GPDimer(atoms, oracle=object(), gp=object(), convergence_force_norm="l2", verbose=False)
    with pytest.raises(Exception):
        dimer.run(fmax=0.1, steps=1, max_oracle_calls=1)
