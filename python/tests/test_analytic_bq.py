"""Analytic Bayesian quadrature entry points of the C ABI 1.18."""

import math

import numpy as np
import pytest

import gpr_optim as gp
from gpr_optim import _core


def _grid_data(with_slopes: bool):
    points, directions, values, noise = [], [], [], []
    for a in (0.1, 0.5, 0.9):
        for b in (0.1, 0.5, 0.9):
            points.append((a, b))
            directions.append((0.0, 0.0))
            values.append(math.sin(a) * math.cos(b))
            noise.append(0.0)
            if with_slopes:
                points.append((a, b))
                directions.append((1.0, 0.0))
                values.append(math.cos(a) * math.cos(b))
                noise.append(1e-12)
    return (
        np.array(points),
        np.array(directions),
        np.array(values),
        np.array(noise),
    )


EXACT = (1.0 - math.cos(1.0)) * math.sin(1.0)


def test_derivative_integral_covers_the_exact_value():
    x, dirs, y, noise = _grid_data(True)
    out = gp.bq_derivative_integrate(
        gp.BQKernel.SE,
        gp.BQMeasure.LebesgueBox,
        np.array([0.7, 0.7]),
        1.5,
        np.zeros(2),
        np.ones(2),
        x,
        y,
        directions=dirs,
        noise_var=noise,
    )
    assert out["variance"] > 0.0
    assert abs(out["mean"] - EXACT) <= 4.0 * math.sqrt(out["variance"])
    assert out["weights"].shape == y.shape


def test_derivative_data_shrink_the_variance():
    results = []
    for slopes in (False, True):
        x, dirs, y, noise = _grid_data(slopes)
        results.append(
            gp.bq_derivative_integrate(
                gp.BQKernel.Matern52Product,
                gp.BQMeasure.UniformBox,
                np.array([0.7, 0.7]),
                1.0,
                np.zeros(2),
                np.ones(2),
                x,
                y,
                directions=dirs,
                noise_var=noise,
            )["variance"]
        )
    assert results[1] < results[0]


def test_bad_basis_degree_is_invalid_argument():
    x, dirs, y, noise = _grid_data(True)
    with pytest.raises(Exception) as caught:
        gp.bq_derivative_integrate(
            gp.BQKernel.SE,
            gp.BQMeasure.LebesgueBox,
            np.array([0.7, 0.7]),
            1.0,
            np.zeros(2),
            np.ones(2),
            x,
            y,
            basis_degree=2,
        )
    assert "InvalidArgument" in type(caught.value).__name__ or "invalid" in str(
        caught.value
    ).lower()


def test_free_energy_profile_end_point_is_path_independent():
    positions, tangents, forces = [], [], []
    nodes = (0.0, 0.35, 0.7, 1.05)
    count = 0
    for a in nodes:
        for b in nodes:
            angle = 0.4 * count
            t = (math.cos(angle), math.sin(angle))
            grad = (2.0 * a + 0.3 * b, b + 0.3 * a)
            positions.append((a, b))
            tangents.append(t)
            forces.append(-(grad[0] * t[0] + grad[1] * t[1]))
            count += 1
    kwargs = dict(
        kernel=gp.BQKernel.SE,
        lengthscales=np.array([1.2, 1.2]),
        magn_sigma2=4.0,
        positions=np.array(positions),
        tangents=np.array(tangents),
        mean_forces=np.array(forces),
        standard_errors=np.full(count, 1e-4),
    )
    mean_a, cov_a = _core.bq_free_energy_profile(
        path=np.array([[0, 0], [0.5, 0.5], [1, 1.0]]), **kwargs
    )
    mean_b, cov_b = _core.bq_free_energy_profile(
        path=np.array([[0, 0], [1.0, 0.0], [1, 1.0]]), **kwargs
    )
    assert mean_a[2] == mean_b[2]
    assert cov_a[2, 2] == cov_b[2, 2]
    assert abs(mean_a[2] - 1.8) <= 4.0 * math.sqrt(cov_a[2, 2])
    assert np.array_equal(cov_a, cov_a.T)


def test_symmetric_nodes_and_integral():
    generators = np.array([[0, 0], [0.5, 0], [0.5, 0.5], [0.9, 0.3]])
    nodes, sizes = gp.bq_symmetric_nodes(generators)
    assert sizes == [1, 4, 4, 8]
    assert nodes.shape == (17, 2)
    values = np.exp(-np.sum(nodes**2, axis=1))
    mean, variance = gp.bq_symmetric_integrate(
        gp.BQKernel.SE,
        gp.BQMeasure.LebesgueBox,
        np.array([0.8, 0.8]),
        1.0,
        np.array([-2.0, -2.0]),
        np.array([2.0, 2.0]),
        generators,
        values,
        constant_basis=True,
    )
    exact = math.pi * math.erf(2.0) ** 2
    assert abs(mean - exact) <= 4.0 * math.sqrt(variance)


def test_lattice_cubature_and_fit():
    n, dims = 101, 3
    shape = np.full(dims, 0.5)
    z = gp.bq_lattice_generating_vector(n, 2, shape)
    assert z[0] == 1
    i = np.arange(n)[:, None]
    t = np.mod(i * np.array(z)[None, :] / n, 1.0)
    values = 1.0 + 0.3 * np.sum(np.cos(2 * np.pi * t) / np.arange(1, dims + 1), axis=1)
    fixed = gp.bq_lattice_integrate(
        z, 2, shape, 1.0, values, noise_variance=1e-10
    )
    assert abs(fixed["mean"] - 1.0) <= 4.0 * math.sqrt(fixed["variance"])
    fitted = gp.bq_lattice_integrate(
        z, 2, shape, 1.0, values, noise_variance=1e-10, fit=True
    )
    assert fitted["log_marginal_likelihood"] >= fixed["log_marginal_likelihood"] - 1e-12


def test_matern_mixture_rule_certificate():
    for nu in (1.5, 2.5):
        rule = gp.bq_matern_mixture_rule(nu)
        m, w = rule["variance_multipliers"], rule["weights"]
        assert m.shape == w.shape and m.size > 0
        r = np.linspace(0.0, 12.0, 97)
        approx = (w[None, :] * np.exp(-0.5 * nu * r[:, None] ** 2 / m[None, :])).sum(1)
        s = math.sqrt(2.0 * nu) * r
        exact = (1.0 + s) * np.exp(-s)
        if nu == 2.5:
            exact = (1.0 + s + s * s / 3.0) * np.exp(-s)
        allowance = (m.size + 8) * np.finfo(float).eps
        assert np.max(np.abs(approx - exact)) <= rule["kernel_error_bound"] + allowance
    with pytest.raises(Exception):
        gp.bq_matern_mixture_rule(0.5)
