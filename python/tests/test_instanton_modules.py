# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Fast deterministic tests for the instanton GP modules."""

from __future__ import annotations

import importlib
import math
import warnings

import numpy as np
import pytest

with warnings.catch_warnings(record=True) as _PACKAGE_WARNINGS:
    warnings.simplefilter("always")
    import gpridge.instanton as instanton

from gpridge.instanton.circle_hess import PathHessianGP, posterior_mean
from gpridge.instanton.cokriging import (
    JointEFH,
    check_fourth_order,
    check_posterior_mean,
    cov_e_hform,
    cov_f_hform,
    cov_hh_form,
)
from gpridge.instanton.chirped_kernel import (
    ChirpSchedule,
    ChirpedPathHessianGP,
    goswami_factor_two_moment,
)
from gpridge.instanton.gate import Gate
from gpridge.instanton.manifold_ef import ManifoldEnergyForce, _self_test


def _quadratic_pieces():
    xs = np.array([0.1, -0.2])
    gradient = np.array([0.2, -0.4])
    hessian = np.array([[2.0, 0.3], [0.3, 0.5]])
    masses = np.array([1.0, 4.0])
    energy_s = 1.5

    def raw(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        dx = x - xs
        energy = (
            energy_s + dx @ gradient + 0.5 * np.einsum("ni,ij,nj->n", dx, hessian, dx)
        )
        grad = gradient + dx @ hessian
        hess = None
        if deriv >= 2:
            hess = np.broadcast_to(hessian, (x.shape[0], 2, 2)).copy()
        return energy, grad, hess

    return raw, xs, energy_s, gradient, hessian, masses


def _bump_raw(xs):
    width = 0.35

    def raw(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        delta = x - xs
        r2 = np.sum(delta * delta, axis=1)
        energy = np.exp(-0.5 * r2 / width**2)
        grad = energy[:, None] * (-delta / width**2)
        return energy, grad, None

    hessian = -np.eye(xs.size) / width**2
    return raw, hessian


def test_package_exports_and_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        importlib.reload(instanton)
    messages = [str(item.message) for item in (*_PACKAGE_WARNINGS, *caught)]
    assert any("experimental" in message for message in messages)
    assert instanton.__all__ == [
        "ChirpSchedule",
        "ChirpedPathHessianGP",
        "chirped_action_bayesian_quadrature",
        "goswami_factor_two_moment",
    ]
    assert instanton.ChirpSchedule is ChirpSchedule
    assert instanton.ChirpedPathHessianGP is ChirpedPathHessianGP
    assert instanton.goswami_factor_two_moment is goswami_factor_two_moment


def test_posterior_mean_interpolates_cosine_series():
    rng = np.random.default_rng(0)
    for intervals in (2, 3, 5, 8):
        theta = np.pi * np.arange(intervals + 1) / intervals
        coeff = rng.normal(size=(intervals + 1, 2, 2))
        coeff = 0.5 * (coeff + np.transpose(coeff, (0, 2, 1)))
        basis = np.cos(np.outer(theta, np.arange(intervals + 1)))
        samples = np.einsum("qk,kij->qij", basis, coeff)
        predicted, tail = posterior_mean(4.0, theta, samples)
        again, tail_again = posterior_mean(80.0, theta, samples)
        assert np.max(np.abs(predicted - samples)) < 1e-12
        assert np.max(np.abs(again - predicted)) == 0.0
        assert tail == pytest.approx(tail_again)
        assert tail >= 0.0
        query = theta + 0.07
        query_basis = np.cos(np.outer(query, np.arange(intervals + 1)))
        truth = np.einsum("qk,kij->qij", query_basis, coeff)
        predicted_query, _ = posterior_mean(1.0, query, samples)
        assert np.max(np.abs(predicted_query - truth)) < 1e-12
        scalar, _ = posterior_mean(1.0, np.array([0.4]), samples)
        assert scalar.shape == (1, 2, 2)
    with pytest.raises(ValueError, match="three Clenshaw-Curtis"):
        posterior_mean(1.0, [0.0], np.zeros((2, 1, 1)))


def test_path_hessian_gp_interpolation_symmetry_and_edges():
    rng = np.random.default_rng(1)
    thetas = np.array([0.0, 0.35, 1.1, 2.4, np.pi])
    hess = rng.normal(size=(thetas.size, 2, 2))
    hess = 0.5 * (hess + np.transpose(hess, (0, 2, 1)))
    model = PathHessianGP(jitter=1e-12)
    assert model.n == 0
    assert model.add(thetas, hess) == thetas.size
    assert model.add(thetas, hess * 3.0) == 0
    assert model.add(-thetas, hess * 5.0) == 0
    assert model.add(thetas + 2.0 * np.pi, hess) == 0
    assert model.add(np.array([0.2, 0.2 + 1e-12]), rng.normal(size=(2, 2, 2))) == 1
    single = PathHessianGP(jitter=1e-12)
    matrix = np.array([[1.0, 0.2], [0.2, -0.4]])
    assert single.add(0.3, matrix) == 1
    assert single.add(1.2, np.array([[0.1, 0.0], [0.0, 0.2]])) == 1
    length = single.fit()
    assert length > 0.0
    mean, std = single.predict([0.3, -0.3, 0.8])
    assert np.max(np.abs(mean[0] - matrix)) < 1e-8
    assert np.max(np.abs(mean[0] - mean[1])) < 1e-12
    assert np.max(np.abs(mean - np.transpose(mean, (0, 2, 1)))) < 1e-14
    assert std[0] < 1e-5
    assert std[2] > std[0]

    scaled = PathHessianGP(jitter=1e-12)
    scaled.add(thetas, 100.0 * hess)
    base = PathHessianGP(jitter=1e-12)
    base.add(thetas, hess)
    ell = base.fit(grid=np.geomspace(0.05, 1.5, 8))
    scaled.fit(grid=np.array([ell]))
    query = np.array([0.7, 1.6])
    mean_b, std_b = base.predict(query)
    mean_s, std_s = scaled.predict(query)
    assert np.max(np.abs(mean_s - 100.0 * mean_b)) < 1e-6
    assert np.allclose(std_s, 100.0 * std_b, rtol=1e-6, atol=1e-8)
    train_mean, train_std = base.predict(thetas)
    assert np.max(np.abs(train_mean - hess)) < 1e-8
    assert np.all(train_std < 1e-5)
    one = PathHessianGP()
    one.add(0.4, np.eye(2))
    assert one.fit() == 0.5
    with pytest.raises(RuntimeError, match="no samples"):
        PathHessianGP().fit()
    with pytest.raises(RuntimeError, match="no samples"):
        PathHessianGP().predict([0.2])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fallback = PathHessianGP()
        fallback.add(thetas[:3], hess[:3])
        assert fallback.fit(
            grid=np.array([-0.5, math.nan, math.inf, 0.0])
        ) == pytest.approx(0.4)
        fb_mean, _ = fallback.predict([0.5, 1.4])
        assert np.max(np.abs(fb_mean - np.transpose(fb_mean, (0, 2, 1)))) == 0.0
        mixed = PathHessianGP()
        mixed.add(thetas[:3], hess[:3])
        assert mixed.fit(
            grid=np.array([0.0, -0.5, math.nan, math.inf, 0.6])
        ) == pytest.approx(0.6)
        mx_mean, _ = mixed.predict([0.5, 1.4])
        assert np.max(np.abs(mx_mean - np.transpose(mx_mean, (0, 2, 1)))) == 0.0
    broken = PathHessianGP()
    with pytest.raises(IndexError):
        broken.add(np.array([0.1, 0.2]), np.eye(2))


def test_path_hessian_fit_skips_singular_length(monkeypatch):
    model = PathHessianGP()
    model.add(
        np.array([0.2, 1.0, 2.0]),
        np.eye(2)[None, :, :] * np.array([1.0, 0.5, -0.2])[:, None, None],
    )
    real = np.linalg.cholesky
    calls = {"n": 0}

    def flaky(matrix):
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("singular")
        return real(matrix)

    monkeypatch.setattr(np.linalg, "cholesky", flaky)
    assert model.fit(grid=np.array([0.2, 0.7])) == pytest.approx(0.7)
    assert calls["n"] >= 2


def test_path_hessian_fit_skips_singular_solve(monkeypatch):
    # aarch64 dgesv raises on the NaN pivot from a length-0 kernel.
    # The grid search must skip that solve and keep the next length.
    rng = np.random.default_rng(1)
    theta = np.array([0.0, 0.35, 1.1])
    hess = rng.normal(size=(theta.size, 2, 2))
    hess = 0.5 * (hess + np.transpose(hess, (0, 2, 1)))
    model = PathHessianGP()
    assert model.add(theta, hess) == 3
    real = np.linalg.solve
    calls = {"n": 0}

    def solve(matrix, rhs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("Singular matrix")
        return real(matrix, rhs)

    monkeypatch.setattr(np.linalg, "solve", solve)
    assert model.fit(grid=np.array([0.2, 0.7])) == pytest.approx(0.7)
    mean, std = model.predict(np.array([0.2, 1.0]))
    assert np.isfinite(mean).all()
    assert np.isfinite(std).all()


def test_path_hessian_factor_falls_back_after_singular_solve(monkeypatch):
    # The grid can accept a length, and the final factor solves it again.
    # If that later solve raises, fit should use the documented 0.4 length.
    rng = np.random.default_rng(1)
    theta = np.array([0.0, 0.35, 1.1])
    hess = rng.normal(size=(theta.size, 2, 2))
    hess = 0.5 * (hess + np.transpose(hess, (0, 2, 1)))
    model = PathHessianGP()
    assert model.add(theta, hess) == 3
    real = np.linalg.solve
    calls = {"n": 0}

    def solve(matrix, rhs):
        calls["n"] += 1
        # Two solves per grid length, two lengths, then the final factor.
        if calls["n"] == 5:
            raise np.linalg.LinAlgError("Singular matrix")
        return real(matrix, rhs)

    monkeypatch.setattr(np.linalg, "solve", solve)
    assert model.fit(grid=np.array([0.2, 0.7])) == pytest.approx(0.4)
    mean, std = model.predict(np.array([0.2, 1.0]))
    assert np.isfinite(mean).all()
    assert np.isfinite(std).all()


def test_manifold_variance_scale_and_length_guards():
    report = _self_test()
    assert report["energy"] < 1e-8
    assert report["gradient"] < 1e-8
    assert report["hessian"] < 1e-6

    model = ManifoldEnergyForce(1, jitter=1e-14)
    assert model.n == 0
    assert model.add(np.zeros((0, 1)), [], np.zeros((0, 1))) == 0
    assert model.marginal(1.0) == -np.inf
    model.set_length_scale(0.4)
    assert model._ready is False
    mean, grad, hess, std = model.posterior(
        np.zeros((2, 1)), hessian=True, variance=True
    )
    assert np.all(mean == 0.0)
    assert np.all(np.isinf(std))
    assert np.all(np.isinf(model._energy_std))
    assert hess.shape == (2, 1, 1)
    empty = model.posterior(np.zeros((0, 1)), hessian=True, variance=True)
    assert empty[0].shape == (0,)
    assert model._energy_std.shape == (0,)
    with pytest.raises(ValueError, match="observation batches"):
        model.add([[0.0], [0.2]], [1.0], [[0.0], [0.0]])
    for bad in (0.0, -0.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="length_scale"):
            model.set_length_scale(bad)
        assert model.marginal(bad) == -np.inf

    signal = ManifoldEnergyForce(1, jitter=1e-14)
    signal.add([[0.0]], [3.0], [[0.0]])
    signal.set_length_scale(1.0)
    signal.set_length_scale(1.0)
    _, _, _, std = signal.posterior([[20.0]], hessian=False, variance=True)
    expected = math.sqrt(4.5)
    assert signal.sigma2 == pytest.approx(4.5)
    assert float(std[0]) == pytest.approx(expected, rel=1e-10)
    assert float(signal._energy_std[0]) == pytest.approx(expected, rel=1e-10)
    for bad in (0.0, -0.5, math.nan):
        assert signal.marginal(bad) == -np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        signal.sigma2 = float("nan")
        _, _, _, guarded = signal.posterior([[1.0]], variance=True)
        assert float(guarded[0]) == 0.0
        assert float(signal._energy_std[0]) == 0.0
        signal.sigma2 = -3.0
        _, _, _, guarded = signal.posterior([[1.0]], variance=True)
        assert float(guarded[0]) == 0.0
        assert float(signal._energy_std[0]) == 0.0
    signal.sigma2 = 4.5
    node, node_g, _, node_std = signal.posterior([[0.0]], variance=True)
    assert abs(float(node[0]) - 3.0) < 1e-10
    assert abs(float(node_g[0, 0])) < 1e-10
    assert float(node_std[0]) < 1e-6

    quiet = ManifoldEnergyForce(1, jitter=1e-12)
    quiet.add([[0.0], [0.5]], [0.0, 0.0], [[0.0], [0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert quiet.marginal(0.8) == math.inf
        quiet.set_length_scale(0.8)
    _, _, _, zero_std = quiet.posterior([[2.0]], variance=True)
    assert quiet.sigma2 == 0.0
    assert quiet.log_marginal == math.inf
    assert float(zero_std[0]) == 0.0
    assert float(quiet._energy_std[0]) == 0.0

    dup = ManifoldEnergyForce(2)
    assert dup.add([[0.0, 0.1], [0.0, 0.1]], [1.0, 2.0], [[0.0, 0.0], [0.0, 0.0]]) == 1
    assert dup.add([[0.0, 0.1]], [9.0], [[1.0, 0.0]]) == 0
    assert dup.add([[0.2, -0.3], [0.4, 0.5]], [0.1, -0.2], np.ones((2, 2))) == 2

    grid = np.geomspace(0.2, 1.5, 7)
    train = np.linspace(-1.0, 1.0, 6).reshape(-1, 1)
    energy = np.exp(-0.5 * train[:, 0] ** 2 / 0.5**2)
    gradient = (energy * (-train[:, 0] / 0.5**2)).reshape(-1, 1)
    fitted = ManifoldEnergyForce(1, jitter=1e-10)
    fitted.add(train, energy, gradient)
    ell, lml = fitted.fit_length_scale(grid)
    assert grid[0] <= ell <= grid[-1]
    assert np.isfinite(lml)
    edge = ManifoldEnergyForce(1, jitter=1e-10)
    edge.add(train, energy, gradient)
    ell_edge, _ = edge.fit_length_scale(np.array([2.0, 3.0, 4.0]))
    assert ell_edge == pytest.approx(2.0)
    tied = ManifoldEnergyForce(1, jitter=1e-10)
    tied.add(train, energy, gradient)
    ell_tied, _ = tied.fit_length_scale(np.array([0.2, 0.8, 0.8]))
    assert ell_tied == pytest.approx(0.8) or ell_tied == pytest.approx(0.2)

    probe = ManifoldEnergyForce(2, jitter=1e-12)
    rng = np.random.default_rng(2)
    z = rng.normal(size=(5, 2))
    probe.add(z, rng.normal(size=5), rng.normal(size=(5, 2)))
    probe.set_length_scale(0.6)
    query = np.array([[0.2, -0.3]])
    base, grad, hess, _ = probe.posterior(query, hessian=True, variance=False)
    step = 1e-4
    fd = np.zeros_like(grad)
    for axis in range(2):
        plus = query.copy()
        minus = query.copy()
        plus[:, axis] += step
        minus[:, axis] -= step
        fp, _, _, _ = probe.posterior(plus)
        fm, _, _, _ = probe.posterior(minus)
        fd[:, axis] = (fp - fm) / (2.0 * step)
    assert np.max(np.abs(fd - grad)) < 1e-4
    assert np.max(np.abs(hess - np.transpose(hess, (0, 2, 1)))) < 1e-14
    assert base.shape == (1,)


def test_manifold_hessian_stays_symmetric_when_the_outer_products_disagree(
    monkeypatch,
):
    """The outer-product einsums are symmetric in (i, p) only in exact arithmetic.

    Rounding can leave their two triangles a little apart, by an amount that
    depends on the NumPy and BLAS build. A fixed relative offset on the upper
    triangle stands in for that, so the check does not depend on the last bits
    of the fitted weights.
    """
    probe = ManifoldEnergyForce(2, jitter=1e-12)
    rng = np.random.default_rng(2)
    z = rng.normal(size=(5, 2))
    probe.add(z, rng.normal(size=5), rng.normal(size=(5, 2)))
    probe.set_length_scale(0.6)
    query = np.array([[0.2, -0.3]])
    real = np.einsum

    def lopsided_outer_product(subscripts, *operands, **kwargs):
        out = real(subscripts, *operands, **kwargs)
        if subscripts == "qt,qti,qtp->qip":
            upper = np.triu(np.ones(out.shape[-2:], dtype=bool), k=1)
            out = np.where(upper, out * (1.0 + 2.0**-40), out)
        return out

    monkeypatch.setattr(np, "einsum", lopsided_outer_product)
    _, _, hess, _ = probe.posterior(query, hessian=True, variance=False)
    assert np.max(np.abs(hess - np.transpose(hess, (0, 2, 1)))) < 1e-14


def test_cokriging_forms_predictions_and_failures():
    delta = np.array([0.2, -0.1, 0.05])
    u = np.array([0.3, 0.1, -0.2])
    v = np.array([-0.2, 0.4, 0.1])
    p = np.array([0.5, -0.3, 0.2])
    q = np.array([0.1, 0.2, -0.4])
    same = cov_hh_form(delta, u, v, p, q)
    swapped = cov_hh_form(-delta, p, q, u, v)
    assert same == pytest.approx(swapped, abs=1e-12)
    assert cov_hh_form(delta, u, v, p, q) == pytest.approx(
        cov_hh_form(delta, v, u, q, p)
    )
    assert np.isfinite(cov_f_hform(delta, u, p, q))
    assert np.isfinite(cov_e_hform(delta, p, q))
    zero = np.zeros(3)
    assert cov_e_hform(zero, p, q) == pytest.approx(-float(np.dot(p, q)))

    identity = check_fourth_order(digits=40)
    assert identity["identity_failed"] == 0
    assert identity["fd_ok"] is True
    assert float(identity["fd_abs"]) < 1e-12
    assert check_posterior_mean(step=1e-5) < 1e-5

    rng = np.random.default_rng(4)
    dimension = 2
    model = JointEFH(dimension)
    assert model.log_marginal(1.0, 1e-6, 1e-6, 1e-6) == (-np.inf, None)
    assert model.log_marginal(0.0, 1e-6, 1e-6, 1e-6)[0] == -np.inf
    assert model.log_marginal(-1.0, 1e-6, 1e-6, 1e-6)[0] == -np.inf
    with pytest.raises(RuntimeError, match="fit first"):
        model.predict_hessian([[0.0, 0.0]])
    with pytest.raises(RuntimeError, match="fit first"):
        model.predict_gradient([[0.0, 0.0]])
    with pytest.raises(np.linalg.LinAlgError, match="failed"):
        model.fit([1.0], [1e-4])

    points = rng.normal(size=(4, dimension))
    scale = 0.85

    def truth(batch):
        radius = np.sum(batch * batch, axis=-1)
        energy = np.exp(-0.5 * radius / scale**2)
        grad = energy[..., None] * (-batch / scale**2)
        hess = grad[..., :, None] * (-batch[..., None, :] / scale**2)
        hess = hess + energy[..., None, None] * (-np.eye(dimension) / scale**2)
        return energy, grad, hess

    energy, grad, hess = truth(points)
    assert model.add_ef(points[:1], energy[:1], grad[:1]) == 0
    assert model.add_ef(points[1:], energy[1:], grad[1:]) == 1
    vector = np.array([1.0, 0.0])
    model.add_form(0, vector, vector, float(vector @ hess[0] @ vector))
    vector[0] = 9.0
    assert model.forms[0][1].tolist() == [1.0, 0.0]
    assert model.forms[0][1] is not model.forms[0][2]
    other = np.array([0.0, 1.0])
    model.add_form(2, vector * 0.0 + other, other, float(other @ hess[2] @ other))
    cross = np.array([1.0, 0.0])
    second = np.array([0.0, 1.0])
    model.add_form(1, cross, second, float(cross @ hess[1] @ second))

    packed = model.fit(np.array([0.7, 0.85]), np.array([1e-5, 1e-4]))
    assert packed[0] in (0.7, 0.85)
    assert np.isfinite(model.cond)
    assert np.isfinite(model.cond_scaled)
    predicted_g = model.predict_gradient(points)
    predicted_h = model.predict_hessian(points)
    assert predicted_g.shape == points.shape
    assert np.all(np.isfinite(predicted_g))
    assert np.all(np.isfinite(predicted_h))
    assert np.max(np.abs(predicted_h - np.transpose(predicted_h, (0, 2, 1)))) < 1e-14
    empty_h = model.predict_hessian(np.zeros((0, dimension)))
    empty_g = model.predict_gradient(np.zeros((0, dimension)))
    assert empty_h.shape == (0, dimension, dimension)
    assert empty_g.shape == (0, dimension)

    class Indefinite(JointEFH):
        def _cov_block(self, ell):
            base = super()._cov_block(ell)
            return -1e3 * np.eye(base.shape[0])

    broken = Indefinite(1)
    broken.add_ef([[0.0], [0.3]], [0.1, -0.2], [[0.0], [0.4]])
    value, pack = broken.log_marginal(1.0, 1e-8, 1e-8, 1e-8)
    assert value == -np.inf
    assert pack is None


def test_gate_quadratic_acquisition_and_counts():
    raw, xs, energy_s, gradient, hessian, masses = _quadratic_pieces()
    for bad in (np.array([1.0, 0.0]), np.array([1.0, -4.0]), np.array([1.0, np.nan])):
        with pytest.raises(ValueError, match="masses"):
            Gate(raw, xs, energy_s, gradient, hessian, bad)
    unsymmetric = np.array([[2.0, 0.9], [0.1, 0.5]])
    symmetrized = Gate(raw, xs, energy_s, gradient, unsymmetric, masses)
    assert np.allclose(symmetrized.h_z, symmetrized.h_z.T)
    assert symmetrized.h_z[0, 1] == pytest.approx(0.25)
    gate = Gate(
        raw,
        xs,
        energy_s,
        gradient,
        hessian,
        masses,
        tau=1e-6,
        tau_h=1e-8,
        tau_e=1e-9,
        length_grid=np.array([0.4, 0.8, 1.6]),
        budget=8,
    )
    assert np.allclose(gate.h_z, gate.h_z.T)
    cold_gate = Gate(
        raw, xs, energy_s, gradient, hessian, masses, length_grid=np.array([0.5])
    )
    cold_only, cold_grad, cold_hess = cold_gate.pes(xs.reshape(1, -1), 0)
    assert cold_grad is None and cold_hess is None
    assert cold_only.shape == (1,)
    cold = np.array([[0.3, 0.1], [-0.2, 0.4]])
    truth_e, truth_g, _ = raw(cold, 1)
    energy, grad, hess = gate.mean_pes(cold, 0)
    assert grad is None and hess is None
    assert np.max(np.abs(energy - truth_e)) < 1e-14
    energy, grad, hess = gate.mean_pes(cold, 1)
    assert hess is None
    assert np.max(np.abs(grad - truth_g)) < 1e-14
    energy, grad, hess = gate.mean_pes(cold, 2)
    assert np.max(np.abs(hess - hessian)) < 1e-12
    only_energy, no_grad = gate.observe(cold[:1], deriv=0)
    assert no_grad is None
    assert gate.model.n == 0
    assert gate.gradient == 0
    before = gate.as_dict()
    assert before["length_scale"] is None
    assert before["observations"] == 0
    seed_e, seed_g, _ = raw(cold[:1], 1)
    got_e, got_g = gate.observe(cold[:1], deriv=1)
    assert np.max(np.abs(got_e - seed_e)) == 0.0
    frozen_e, frozen_g, frozen_h = gate.mean_pes(cold, 0)
    assert frozen_g is None and frozen_h is None
    frozen_e, frozen_g, frozen_h = gate.mean_pes(cold, 1)
    assert frozen_h is None
    assert np.max(np.abs(frozen_g - truth_g)) < 1e-8
    frozen_e, frozen_g, frozen_h = gate.mean_pes(cold, 2)
    assert frozen_h.shape == (2, 2, 2)
    assert np.max(np.abs(frozen_h - hessian)) < 1e-8
    assert gate.model.n == 1
    assert gate.fits == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        posterior_e, posterior_g, posterior_h = gate.pes(cold[1:], 2)
    assert not any(issubclass(item.category, RuntimeWarning) for item in caught)
    assert gate.model.n == 1
    assert gate.model.sigma2 < 1e-20
    assert np.max(np.abs(posterior_e - truth_e[1:])) < 1e-14
    assert np.max(np.abs(posterior_g - truth_g[1:])) < 1e-14
    assert np.max(np.abs(posterior_h - hessian)) < 1e-12
    (
        _,
        _,
        std,
    ) = _std_only(gate, cold[1:])
    assert np.all(std < 1e-10)
    empty_e, empty_g, empty_h = gate.pes(np.zeros((0, 2)), 0)
    assert empty_e.shape == (0,) and empty_g is None and empty_h is None
    gate.model._energy_std = np.array([10.0, 10.0])
    stale_e, _, _ = gate.pes(np.zeros((0, 2)), 0)
    assert stale_e.shape == (0,)
    same_e, same_g, same_h = gate.pes(cold[:1], 1)
    assert same_h is None
    assert np.max(np.abs(same_g - seed_g)) < 1e-8
    gate.tau = -1.0
    fits = gate.fits
    gate.pes(cold[:1], 1)
    assert gate.fits == fits
    gate.tau = 1e-6
    stats = gate.as_dict()
    assert stats["observations"] == 1
    assert (
        stats["gradient_evaluations"]
        == stats["gradient"] + stats["displaced_gradients"]
    )
    check, true_h, gp_h = gate.hessian_check(cold[1:2])
    assert check["n"] == 1
    assert check["max_rel"] < 1e-8
    assert np.allclose(true_h, np.transpose(true_h, (0, 2, 1)))
    assert gate.displaced_gradients == 4
    assert gate.hessian == 1
    energy, grad, hess = gate.eval(cold[1:2], hessian=False)
    assert hess is None and grad.shape == (1, 2)
    energy, grad, hess = gate.eval(cold[1:2], hessian=True)
    assert hess.shape == (1, 2, 2)


def _std_only(gate, x):
    _, _, _, std, _ = gate._from_model(x, 1, variance=True)
    return None, None, std


def test_gate_bump_budget_refit_and_retry():
    raw_q, xs, energy_s, gradient, hessian, masses = _quadratic_pieces()
    raw, bump_h = _bump_raw(xs)
    gate = Gate(
        raw,
        xs,
        1.0,
        np.zeros(2),
        bump_h,
        masses,
        tau=1e-5,
        tau_e=1e-8,
        length_grid=np.geomspace(0.25, 1.2, 4),
        budget=3,
    )
    seed = xs + np.array([[0.05, 0.0], [-0.04, 0.02]])
    gate.observe(seed, 1)
    assert gate.model._ready
    assert gate._length_n == gate.model.n
    near_e, _, _ = gate.pes(seed[:1], 0)
    assert near_e.shape == (1,)
    far = xs + np.array([[0.45, -0.3]])
    gate.tau_e = 1e-12
    replaced, _, _ = gate.pes(far, 0)
    truth, _, _ = raw(far, 0)
    assert np.max(np.abs(replaced - truth)) < 1e-10
    gate.tau_e = 1.0
    kept, _, _ = gate.pes(seed[:1], 0)
    model_e, _, _, _, energy_std = gate._from_model(seed[:1], 0, variance=True)
    assert float(energy_std[0]) < 1.0
    assert np.max(np.abs(kept - model_e)) < 1e-14
    before = gate.model.n
    fresh = xs + np.array([[0.2, 0.15]])
    gate.pes(fresh, 1)
    assert gate.model.n >= before
    more = xs + np.array([[-0.15, 0.05]])
    length_n = gate._length_n
    gate.observe(more, 1)
    if gate.model.n < 2 * max(length_n, 1):
        assert gate.model.length_scale > 0.0
    fits = gate.fits
    again_e, again_g, added = gate.observe_true(more)
    assert added == 0
    assert gate.fits == fits
    gate.model._ready = False
    _, _, added = gate.observe_true(more)
    assert added == 0
    assert gate.fits == fits + 1
    new_point = xs + np.array([[0.33, -0.22]])
    fits = gate.fits
    collected, _, added = gate.collect_true(new_point)
    assert added == 1
    assert gate.fits == fits
    assert gate.model._ready is False
    quadratic_e, quadratic_g, _ = gate.mean_pes(new_point, 1)
    assert quadratic_g.shape == (1, 2)
    gate.pes(new_point, 1)
    assert gate.model._ready
    overflow = xs + np.array([[0.01, 0.02], [0.02, -0.01], [0.03, 0.04], [-0.02, 0.03]])
    gate.budget = 2
    gate.observe(overflow, 1)
    assert gate.model.n <= 2
    drained = Gate(
        raw_q,
        xs,
        energy_s,
        gradient,
        hessian,
        masses,
        length_grid=np.array([0.5]),
        budget=0,
    )
    drained.observe(xs.reshape(1, -1), 1)
    assert drained.model.n == 0
    assert drained.fits == 0

    retry = Gate(
        raw,
        xs,
        1.0,
        np.zeros(2),
        bump_h,
        masses,
        length_grid=np.array([0.4, 0.8]),
        budget=16,
    )
    calls = {"n": 0}
    real = retry.model.fit_length_scale

    def flaky(grid):
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("singular")
        return real(grid)

    retry.model.fit_length_scale = flaky
    retry.observe(seed, 1)
    assert calls["n"] == 2
    assert retry.model.jitter == pytest.approx(1e-9)
    real_set = retry.model.set_length_scale
    state = {"n": 0}

    def flaky_set(length):
        state["n"] += 1
        if state["n"] == 1:
            raise np.linalg.LinAlgError("singular")
        return real_set(length)

    retry.model.set_length_scale = flaky_set
    retry._length_n = retry.model.n
    extra = xs + np.array([[0.12, -0.08]])
    retry.observe(extra, 1)
    assert state["n"] >= 1
    default_grid = Gate(raw, xs, 1.0, np.zeros(2), bump_h, np.ones(2), budget=8)
    default_grid.observe(xs.reshape(1, -1), 1)
    assert default_grid.model._ready
    assert default_grid.model.length_scale > 0.0
    cold_e, cold_g, cold_h = default_grid.pes(np.zeros((0, 2)), 1)
    assert cold_e.shape == (0,)
    assert cold_g.shape == (0, 2)
    assert cold_h is None


def test_chirped_guards_reject_nonpositive_period_and_zero_action():
    for period in (0.0, -3.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="half_period"):
            ChirpedPathHessianGP(ChirpSchedule.uniform(), period, 1)
    normal = goswami_factor_two_moment(0.2, 1.0, 0.0, 5.0, 10.0, moment_i3=0.4)
    assert math.isfinite(normal["log_g"])
    assert math.isfinite(normal["g"])
    for period in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="half_period"):
            goswami_factor_two_moment(0.2, 1.0, 0.0, 5.0, period, moment_i3=0.2)
    with pytest.raises(ValueError, match="one_way_action"):
        goswami_factor_two_moment(0.2, 1.0, 0.0, 0.0, 10.0, moment_i3=0.2)
    with pytest.raises(ValueError, match="one_way_action"):
        goswami_factor_two_moment(0.2, 1.0, 0.0, math.nan, 10.0, moment_i3=0.2)
    without_moment = goswami_factor_two_moment(0.2, 1.0, 0.0, 0.0, 10.0)
    assert math.isfinite(without_moment["log_g"])
    with pytest.raises(ValueError, match="invalid energies"):
        goswami_factor_two_moment(2.0, 1.0, 0.0, 1.0, 10.0)

    rng = np.random.default_rng(7)
    taus = np.array([0.0, 0.8, 2.1, 4.0])
    hess = rng.normal(size=(taus.size, 2, 2))
    hess = 0.5 * (hess + np.transpose(hess, (0, 2, 1)))
    chirped = ChirpedPathHessianGP(ChirpSchedule.uniform(), 5.0, 2, jitter=1e-10)
    assert chirped.add_tau(taus, hess) == taus.size
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert chirped.fit(
            grid=np.array([0.0, -1.0, math.nan, math.inf, 0.6])
        ) == pytest.approx(0.6)
    pred_h, pred_std = chirped.predict_tau(np.array([0.4, 1.7, 3.2]))
    assert np.max(np.abs(pred_h - np.swapaxes(pred_h, -1, -2))) == 0.0
    assert np.all(np.isfinite(pred_std))


def test_chirped_factor_falls_back_after_singular_solve(monkeypatch):
    # The grid can accept a length, and the final factor solves it again.
    # If that later solve raises, fit should use the documented 0.4 length.
    import gpridge.instanton.chirped_kernel as chirped_kernel

    rng = np.random.default_rng(1)
    taus = np.array([0.0, 0.8, 2.1])
    hess = rng.normal(size=(taus.size, 2, 2))
    hess = 0.5 * (hess + np.transpose(hess, (0, 2, 1)))
    chirped = ChirpedPathHessianGP(ChirpSchedule.uniform(), 5.0, 2, jitter=1e-10)
    assert chirped.add_tau(taus, hess) == 3
    real = chirped_kernel.cho_solve
    calls = {"n": 0}

    def cho_solve(factor, rhs, **kwargs):
        calls["n"] += 1
        # One cho_solve per grid length, two lengths, then the final factor.
        if calls["n"] == 3:
            raise np.linalg.LinAlgError("Singular matrix")
        return real(factor, rhs, **kwargs)

    monkeypatch.setattr(chirped_kernel, "cho_solve", cho_solve)
    assert chirped.fit(grid=np.array([0.2, 0.7])) == pytest.approx(0.4)
    pred_h, pred_std = chirped.predict_tau(np.array([0.4, 1.7]))
    assert np.isfinite(pred_h).all()
    assert np.isfinite(pred_std).all()
