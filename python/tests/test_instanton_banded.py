"""Banded half-ring algebra against the dense determinants and solves of ring.py."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]

from gpr_optim.instanton.bead import banded, ring  # noqa: E402


def _blocks(rng, nb, d, s):
    a = rng.standard_normal((nb, d, d))
    diag = 0.5 * (a + np.transpose(a, (0, 2, 1))) + 2.0 * s * np.eye(d)
    off = -s * (1.0 + 0.1 * rng.standard_normal(nb - 1))
    return diag, off


def _dense(diag, off):
    return ring._assemble((diag, off))


def _translation_null(rng, nb, nat, s):
    """Open-chain blocks whose null space is one rigid translation of every block."""
    d = 3 * nat
    t = np.kron(np.ones((nat, 1)), np.eye(3)) / np.sqrt(nat)
    p = np.eye(d) - t @ t.T
    a = rng.standard_normal((nb, d, d))
    diag = np.einsum("ij,kjl,lm->kim", p, a + np.transpose(a, (0, 2, 1)), p)
    diag += 2.0 * s * np.eye(d)
    diag[0] -= s * np.eye(d)
    diag[-1] -= s * np.eye(d)
    off = np.full(nb - 1, -s)
    return diag, off, np.tile(t, (nb, 1)) / np.sqrt(nb)


def _plant(diag, v, s):
    """Rank-two symmetric updates so that D_k v_k = s (v_{k-1} + v_{k+1})."""
    nbr = np.zeros_like(v)
    nbr[1:] += v[:-1]
    nbr[:-1] += v[1:]
    out = np.array(diag, copy=True)
    for k, vk in enumerate(v):
        r = s * nbr[k] - out[k] @ vk
        nn = float(vk @ vk)
        out[k] += (np.outer(r, vk) + np.outer(vk, r)) / nn - float(vk @ r) * np.outer(
            vk, vk
        ) / nn**2
    return out


def _complement(q):
    n, k = q.shape
    full, _ = np.linalg.qr(np.hstack([q, np.eye(n)]))
    return full[:, k:n]


@pytest.mark.parametrize("flip", [1.0, -1.0])
def test_band_lu_matches_slogdet_and_solves(flip):
    rng = np.random.default_rng(0)
    diag, off = _blocks(rng, 5, 3, 0.8)
    diag, off = flip * diag, flip * off
    dense = _dense(diag, off)
    lu = banded.factor(diag, off)
    sign, logabs = np.linalg.slogdet(dense)
    assert lu.sign == int(sign)
    assert lu.logabs == pytest.approx(logabs, abs=1e-12)
    b = rng.standard_normal((dense.shape[0], 2))
    assert np.allclose(dense @ lu.solve(b), b, atol=1e-12)
    v = rng.standard_normal(dense.shape[0])
    assert np.allclose(banded.block_matvec(diag, off, v), dense @ v, atol=1e-13)


def test_projected_logdet_matches_the_bordered_determinant():
    rng = np.random.default_rng(1)
    diag, off = _blocks(rng, 6, 6, 0.8)
    dense = _dense(diag, off)
    q, _ = np.linalg.qr(rng.standard_normal((dense.shape[0], 4)))
    logabs, sign = banded.projected_logdet(diag, off, q)
    ref_logabs, ref_sign = ring.projected_logabs(dense, q)
    assert logabs == pytest.approx(ref_logabs, abs=1e-11)
    # det [[A, Q], [Q^T, 0]] = (-1)^k det(Q_perp^T A Q_perp)
    assert sign == ref_sign * (-1) ** q.shape[1]


def test_projected_logdet_is_exact_on_a_singular_sector():
    rng = np.random.default_rng(2)
    diag, off, q = _translation_null(rng, 6, 3, 0.8)
    dense = _dense(diag, off)
    assert np.max(np.abs(dense @ q)) < 1e-14 * np.max(np.abs(dense))
    perp = _complement(q)
    ref_sign, ref = np.linalg.slogdet(perp.T @ dense @ perp)
    logabs, sign = banded.projected_logdet(diag, off, q)
    assert logabs == pytest.approx(ref, abs=1e-10)
    assert sign == int(ref_sign)


def test_phase_vector_finds_a_planted_null_mode():
    rng = np.random.default_rng(3)
    nb, d, s = 6, 6, 0.8
    v = rng.standard_normal((nb, d))
    v /= np.linalg.norm(v)
    diag = _plant(_blocks(rng, nb, d, s)[0], v, s)
    off = np.full(nb - 1, -s)
    v = v.reshape(-1)
    start = v + 0.05 * rng.standard_normal(v.size)
    found, lam, steps = banded.phase_vector(diag, off, start)
    assert abs(float(found @ v)) == pytest.approx(1.0, abs=1e-14)
    assert abs(lam) < 1e-14
    assert steps >= 2
    dense = _dense(diag, off)
    logabs, _ = banded.projected_logdet(diag, off, found[:, None])
    ref, _ = ring.projected_logabs(dense, v[:, None])
    assert logabs == pytest.approx(ref, abs=1e-10)


def test_pinned_step_matches_a_dense_bordered_solve():
    rng = np.random.default_rng(4)
    nb, d, k = 5, 9, 6
    diag, off = _blocks(rng, nb, d, 0.8)
    dense = _dense(diag, off)
    gauge, _ = np.linalg.qr(rng.standard_normal((d, k)))
    rhs = rng.standard_normal(nb * d)
    c = np.zeros((nb * d, k))
    c[:d] = gauge
    border = np.block([[np.zeros((k, k)), c.T], [c, dense]])
    ref = np.linalg.solve(border, np.concatenate([np.zeros(k), rhs]))[k:]
    assert np.allclose(banded.pinned_step(diag, off, rhs, gauge), ref, atol=1e-12)


def test_pinned_step_solves_a_singular_sector_in_the_gauge():
    rng = np.random.default_rng(5)
    diag, off, q = _translation_null(rng, 6, 3, 0.8)
    dense = _dense(diag, off)
    d = diag.shape[1]
    rhs = dense @ rng.standard_normal(dense.shape[0])
    gauge = q[:d] / np.linalg.norm(q[:d], axis=0)
    dy = banded.pinned_step(diag, off, rhs, gauge)
    assert np.max(np.abs(dense @ dy - rhs)) < 1e-12 * np.max(np.abs(rhs))
    assert np.max(np.abs(gauge.T @ dy[:d])) < 1e-13


def _planted_ring(seed, m, beta):
    """A ring whose bead centres sit at the origin and whose odd phase mode is the tangent."""
    rng = np.random.default_rng(seed)
    nat = 3
    masses = np.repeat([1837.0, 21875.0, 29156.0], 3)
    base = rng.standard_normal((nat, 3)) * 1.5
    m_atom = masses[::3]
    u = np.empty((m, 3 * nat))
    for k in range(m):
        frame = base + 0.2 * rng.standard_normal((nat, 3))
        frame -= np.sum(m_atom[:, None] * frame, axis=0) / np.sum(m_atom)
        u[k] = frame.reshape(-1)
    r = ring.Ring(u, beta, masses)
    root = np.sqrt(masses)
    a = rng.standard_normal((m, 3 * nat, 3 * nat)) * r.s
    hw = 0.5 * (a + np.transpose(a, (0, 2, 1)))
    t = r.centred_tangent().reshape(m - 2, 3 * nat)
    odd = _plant(hw[1:-1] + 2.0 * r.s * np.eye(3 * nat), t, r.s)
    hw[1:-1] = odd - 2.0 * r.s * np.eye(3 * nat)
    hs = root[None, :, None] * hw * root[None, None, :]
    energy = 1e-3 * rng.standard_normal(m)
    return u, energy, hs, masses


def test_rate_matches_the_dense_analysis():
    beta = 3157.75
    u, energy, hs, masses = _planted_ring(6, 7, beta)
    vib = np.array([-2.0e-5, 1.0e-5, 3.0e-5])
    saddle = {"log_i": 12.5, "vib": vib, "energy": 0.0}
    dense = ring.analyze(u, energy, np.zeros_like(u), hs, beta, saddle, masses, 6)
    band = banded.rate(
        u,
        energy,
        hs,
        beta,
        masses,
        saddle["energy"],
        ring.ts_sinh_sum(beta, vib),
        saddle["log_i"],
    )
    assert dense["eckart_rank"] == 6
    assert abs(band["phase_eigenvalue"]) < 1e-12 * ring.Ring(u, beta, masses).s
    assert band["logdet_even"] == pytest.approx(dense["logdet_even"], abs=1e-10)
    assert band["logdet_odd"] == pytest.approx(dense["logdet_odd"], abs=1e-10)
    assert band["log_rot"] == pytest.approx(
        dense["log_rot"] - dense["log_ts_rot"], abs=1e-12
    )
    assert band["ln"] == pytest.approx(dense["log_kappa"], abs=1e-10)


def _quadratic(x0, k):
    def raw(x, deriv):
        dx = np.asarray(x, dtype=np.float64).reshape(-1, x0.size) - x0[None, :]
        grad = dx @ k
        return 0.5 * np.sum(dx * grad, axis=1), grad, None

    return raw


def test_chord_newton_reaches_the_stationary_ring_of_a_quadratic():
    rng = np.random.default_rng(7)
    nat, m, beta = 3, 6, 3157.75
    masses = np.repeat([1837.0, 21875.0, 29156.0], 3)
    x0 = rng.standard_normal(3 * nat) * 1.5
    q = banded.bead_gauge(x0, masses)
    p = np.eye(3 * nat) - q @ q.T
    root = np.sqrt(masses)
    a = rng.standard_normal((3 * nat, 3 * nat))
    k = root[:, None] * (p @ (a @ a.T + np.eye(3 * nat)) @ p) * root[None, :] * 1e-4
    u = x0[None, :] + 1e-3 * rng.standard_normal((m, 3 * nat))
    out, _energy, gpot, hist = banded.chord_newton(
        _quadratic(x0, k), u, beta, masses, np.repeat(k[None], m, axis=0)
    )
    final = ring.Ring(out, beta, masses).max_mw_gradient(gpot)
    assert hist[0]["accepted"]
    assert not hist[-1]["accepted"]
    assert final < 1e-11 * hist[0]["residual"]


def test_resample_is_exact_for_a_band_limited_path():
    beta, d = 2.0, 4
    rng = np.random.default_rng(8)
    amp = rng.standard_normal((3, d))
    hamp = rng.standard_normal((3, d, d))

    def path(m):
        n = 2 * m - 2
        tau = np.arange(m) * beta / n
        cos = np.cos(2.0 * np.pi * np.outer(tau, np.arange(3)) / beta)
        return cos @ amp, np.einsum(
            "kj,jab->kab", cos, hamp + np.transpose(hamp, (0, 2, 1))
        )

    u, hs = path(9)
    frames, hess = banded.resample(u, hs, 17)
    ref_u, ref_h = path(17)
    assert np.allclose(frames, ref_u, atol=1e-13)
    assert np.allclose(hess, ref_h, atol=1e-13)
