"""Image count of the Hill fluctuation determinant (spectral/quadrature.py)."""

import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "gpr_optim" / "instanton" / "spectral"))

from hill import hill_log_ratio  # noqa: E402
from quadrature import (  # noqa: E402
    fixed_count,
    richardson_ladder,
    section_ladder,
    section_start,
    start_count,
)
from spectral import (  # noqa: E402
    CallCounter,
    FluctuationGrid,
    cosine_path,
    fluctuation_samples,
    hill_ladder,
    kappa_of_coefficients,
    solve_instanton,
)

BETA = 9.0
# Cosine orbit of V = -x^2/2 + x^4/4 at beta = 9, from solve_instanton.
ORBIT = np.array([[0.0], [0.842444618], [0.0], [-0.0337306215], [0.0], [1.40922256e-3]])
ONE = np.ones(1)
TS_X = np.zeros(1)
TS_H = np.array([[-1.0]])
PATH_IMAGES = 64


def quartic(x, deriv):
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    energy = -0.5 * x[:, 0] ** 2 + 0.25 * x[:, 0] ** 4
    grad = -x + x**3 if deriv >= 1 else None
    hess = (-1.0 + 3.0 * x**2)[:, :, None] if deriv >= 2 else None
    return energy, grad, hess


def with_defect(delta):
    """quartic with the Hessian shifted by delta at the image tau = beta / 4.

    The shift sits at one geometry, as an SCF that stops early at one image
    does, so it has no weight in the N -> infinity limit.
    """
    crossing = cosine_path(ORBIT, BETA, np.array([BETA / 4.0]))[0][0, 0]

    def pes(x, deriv):
        energy, grad, hess = quartic(x, deriv)
        if hess is not None:
            hit = np.abs(np.asarray(x).reshape(-1) - crossing) < 1e-12
            hess = hess.copy()
            hess[hit] += delta
        return energy, grad, hess

    return pes


def scorer(pes):
    grid = FluctuationGrid(ORBIT, BETA, ONE, pes, CallCounter())

    def score(nq):
        return kappa_of_coefficients(
            ORBIT,
            BETA,
            ONE,
            pes,
            CallCounter(),
            TS_X,
            0.0,
            TS_H,
            PATH_IMAGES,
            nq,
            False,
            grid=grid,
        )

    return score, grid


@pytest.fixture(scope="module")
def smooth_limit():
    score, _ = scorer(quartic)
    return score(640)["log_kappa"]


@pytest.fixture
def instanton_source(monkeypatch):
    # python/meson.build does not install gpr_optim.instanton, and the editable
    # gpr_optim of the suite maps only installed sources. Patched per test:
    # test_gp_centric_api reloads gpr_optim, which resets __path__.
    import gpr_optim

    source = str(ROOT / "python" / "gpr_optim")
    monkeypatch.setattr(gpr_optim, "__path__", [*gpr_optim.__path__, source])


def test_start_count_samples_the_cosines():
    for k in (2, 3, 10, 14, 64, 65):
        n = start_count(k)
        assert n % 4 == 0 and n >= 8 and n > 2 * (k - 1)
        assert n - 4 <= max(2 * (k - 1), 7)
    assert start_count(64) == 128


def test_series_orders_and_estimate():
    # L(N) = 2 + 3/N + 5/N^2: the plain change falls at order 1, the
    # extrapolated change at order 2, and the estimate bounds the error.
    ladder = richardson_ladder(
        lambda n: {"log_kappa": 2.0 + 3.0 / n + 5.0 / n**2}, 8, 1e-6
    )
    assert ladder["converged"] and ladder["estimator"] == "richardson"
    assert abs(ladder["order"] - 1.0) < 0.01
    assert abs(ladder["richardson_order"] - 2.0) < 1e-6
    assert ladder["error_estimate"] <= 1e-6
    assert abs(ladder["log_kappa"] - 2.0) <= ladder["error_estimate"]
    # Plain doubling would need N >= 3 / 1e-6.
    assert ladder["fluctuation_samples"] < 3.0 / 1e-6 / 100


def test_point_defect_is_first_order_without_extrapolation(smooth_limit):
    score, _ = scorer(with_defect(0.01))
    values = [score(n)["log_kappa"] for n in (80, 160, 320, 640)]
    changes = np.diff(values)
    ratios = changes[:-1] / changes[1:]
    assert np.all(np.abs(ratios - 2.0) < 0.05)
    assert abs(values[-1] - smooth_limit) > 1e-4


def test_point_defect_meets_1e6_at_second_order(smooth_limit):
    score, grid = scorer(with_defect(0.01))
    ladder = richardson_ladder(score, start_count(ORBIT.shape[0]), 1e-6)
    assert ladder["converged"] and ladder["stopped"] == "tolerance"
    assert ladder["estimator"] == "richardson"
    assert ladder["error_estimate"] <= 1e-6
    assert abs(ladder["log_kappa"] - smooth_limit) <= 1e-6
    assert abs(ladder["order"] - 1.0) < 0.05
    assert abs(ladder["richardson_order"] - 2.0) < 0.3
    # The extrapolated change falls about four times per doubling.
    tail = [abs(r["richardson_change"]) for r in ladder["rungs"][-3:]]
    assert tail[0] / tail[1] > 3.0 and tail[1] / tail[2] > 3.0
    # Each image was sampled once over the whole ladder.
    assert grid.images == ladder["fluctuation_samples"] // 2 + 1


def test_smooth_samples_stop_on_the_plain_value(smooth_limit):
    score, _ = scorer(quartic)
    ladder = richardson_ladder(score, start_count(ORBIT.shape[0]), 1e-6)
    assert ladder["converged"] and ladder["estimator"] == "plain"
    assert ladder["error_estimate"] <= 1e-6
    assert abs(ladder["log_kappa"] - smooth_limit) <= 1e-6
    assert ladder["fluctuation_samples"] <= 160


def test_noise_stalls_and_is_reported():
    def score(n):
        return {"log_kappa": 1.0 + 1.0 / n + 1e-4 * math.sin(1.7 * n)}

    ladder = richardson_ladder(score, 16, 1e-6, max_samples=1 << 20)
    assert ladder["stopped"] == "stalled" and not ladder["converged"]
    assert ladder["error_estimate"] > 1e-6


def test_budget_stops_the_ladder():
    ladder = richardson_ladder(
        lambda n: {"log_kappa": 1.0 / math.sqrt(n)}, 8, 1e-12, max_samples=256
    )
    assert ladder["stopped"] == "budget" and not ladder["converged"]
    assert ladder["fluctuation_samples"] == 256


def test_unconverged_ladder_keeps_the_larger_estimate():
    # Order 0.9: neither change halves, so neither estimate is accepted.
    ladder = richardson_ladder(
        lambda n: {"log_kappa": 1.0 + n**-0.9}, 8, 1e-9, max_samples=1024
    )
    assert ladder["stopped"] == "budget" and not ladder["converged"]
    last = ladder["rungs"][-1]
    assert ladder["log_kappa"] == last["richardson"]
    assert ladder["error_estimate"] == max(
        abs(last["change"]), abs(last["richardson_change"])
    )
    assert abs(ladder["log_kappa"] - 1.0) <= ladder["error_estimate"]


def test_non_finite_value_stops_the_ladder():
    ladder = richardson_ladder(
        lambda n: {"log_kappa": float("nan") if n > 16 else 1.0}, 8, 1e-6
    )
    assert ladder["stopped"] == "not finite" and not ladder["converged"]
    assert ladder["fluctuation_samples"] == 32


def test_ladder_rejects_bad_arguments():
    with pytest.raises(ValueError):
        richardson_ladder(lambda n: {"log_kappa": 0.0}, 8, 0.0)
    with pytest.raises(ValueError):
        richardson_ladder(lambda n: {"log_kappa": 0.0}, 10, 1e-6)
    with pytest.raises(ValueError):
        richardson_ladder(lambda n: {"log_kappa": 0.0}, 8, 1e-6, max_samples=16)


def test_grid_matches_fresh_samples():
    calls = []

    def pes(x, deriv):
        calls.append(np.asarray(x).shape[0])
        return quartic(x, deriv)

    grid = FluctuationGrid(ORBIT, BETA, ONE, pes, CallCounter())
    for nq in (16, 32, 64):
        w, x, _ = grid.samples(nq)
        w_ref, x_ref = fluctuation_samples(ORBIT, BETA, ONE, quartic, CallCounter(), nq)
        np.testing.assert_allclose(w, w_ref, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(x, x_ref, rtol=0.0, atol=1e-13)
    assert calls == [9, 8, 16]
    assert grid.images == 33


def test_grid_redraws_after_a_revision():
    state = {"fit": 0}

    def pes(x, deriv):
        energy, grad, hess = quartic(x, deriv)
        return energy, grad, hess + state["fit"]

    grid = FluctuationGrid(
        ORBIT, BETA, ONE, pes, CallCounter(), revision=lambda: state["fit"]
    )
    w16, _, _ = grid.samples(16)
    state["fit"] = 1
    w32, _, _ = grid.samples(32)
    np.testing.assert_allclose(w32[::2], w16 + 1.0, atol=1e-13)

    scored = []

    def score(n):
        scored.append(n)
        if n == 64:
            state["fit"] = 2
        return {"log_kappa": float(np.mean(grid.samples(n)[0]))}

    richardson_ladder(score, 16, 1e-6, max_samples=64, stamp=grid.stamp)
    # The rung at 64 refits, so 16 and 32 are scored again under the new fit.
    assert scored == [16, 32, 64, 16, 32]


def test_section_ladder_bounds_a_spectral_sequence():
    def score(m):
        return {"log_kappa": 3.0 + math.exp(-m / 2.0)}

    for m_max in (64, 1024):
        section = section_ladder(score, 2, m_max, 1e-6)
        assert section["converged"] and section["modes"] == 64
        assert abs(section["log_kappa"] - 3.0) <= section["error_estimate"] <= 1e-6
        assert [row["modes"] for row in section["sections"]] == [2, 4, 8, 16, 32, 64]


def test_section_ladder_falls_back_to_the_full_section():
    def score(m):
        return {"log_kappa": 1.0 / m}

    # Too few sections below m_max to bound one: only m_max is scored.
    short = section_ladder(score, 4, 12, 1e-6)
    assert not short["converged"] and short["modes"] == 12
    assert short["error_estimate"] is None and len(short["sections"]) == 1
    slow = section_ladder(score, 2, 48, 1e-9)
    assert not slow["converged"] and slow["modes"] == 48
    assert slow["log_kappa"] == score(48)["log_kappa"]
    with pytest.raises(ValueError):
        section_ladder(score, 1, 8, 1e-6)


def test_converged_section_matches_the_full_section():
    # The dense Hill section N // 4 against the section ladder on the same samples.
    first = section_start(ORBIT.shape[0])
    chosen = set()
    for nq in (32, 64, 128, 256, 512):
        w, _ = fluctuation_samples(ORBIT, BETA, ONE, quartic, CallCounter(), nq)
        full = hill_log_ratio(w, BETA, 1)
        section = section_ladder(
            lambda m, w=w: {"log_kappa": hill_log_ratio(w, BETA, 1, modes=m)["raw"]},
            first,
            nq // 4,
            1e-6,
        )
        if not section["converged"]:
            assert section["modes"] == full["modes"]
            assert section["log_kappa"] == full["raw"]
            continue
        assert (
            abs(section["log_kappa"] - full["raw"]) <= section["error_estimate"] <= 1e-6
        )
        chosen.add(section["modes"])
    # One section for every image count that can bound it.
    assert len(chosen) == 1 and max(chosen) < 512 // 4


def test_parity_split_matches_the_dense_section():
    # An even W(tau), as on every cosine orbit: the cosine and the sine blocks
    # give the eigenvalues of the dense section.
    rng = np.random.default_rng(7)
    nq, d = 48, 3
    half = rng.normal(size=(nq // 2 + 1, d, d))
    half = 0.5 * (half + half.transpose(0, 2, 1)) + 2.0 * np.eye(d)
    w = np.concatenate((half, half[1:-1][::-1]))
    for modes in (4, 11):
        dense = hill_log_ratio(w, 9.0, 0, modes=modes, parity=False)
        split = hill_log_ratio(w, 9.0, 0, modes=modes)
        assert dense["solver"] == "real-eigh" and split["solver"] == "real-eigh-parity"
        assert split["log_ratio"] == pytest.approx(dense["log_ratio"], abs=1e-10)
        assert split["n_negative_kept"] == dense["n_negative_kept"]
    w, _ = fluctuation_samples(ORBIT, BETA, ONE, quartic, CallCounter(), 64)
    dense = hill_log_ratio(w, BETA, 1, parity=False)
    split = hill_log_ratio(w, BETA, 1)
    assert split["solver"] == "real-eigh-parity"
    assert split["raw"] == pytest.approx(dense["raw"], abs=1e-12)
    np.testing.assert_allclose(split["dropped_abs"], dense["dropped_abs"], atol=1e-12)
    uneven = w.copy()
    uneven[1] += 1e-3
    assert hill_log_ratio(uneven, BETA, 1)["solver"] == "real-eigh"


def test_rounding_level_mean_curvature_is_a_zero_mode():
    # A zero mean curvature coupled to a stiff one at a Fourier index above M.
    # A rounding residue in its place must give the tails of an exact zero.
    nq, beta = 96, 9.0
    c6 = np.cos(2.0 * np.pi * 6.0 * np.arange(nq) / nq)

    def w_with(z):
        w = np.zeros((nq, 2, 2))
        w[:, 0, 0] = 1.0 + 0.1 * c6
        w[:, 0, 1] = w[:, 1, 0] = 0.01 * c6
        w[:, 1, 1] = z
        return w

    exact = hill_log_ratio(w_with(0.0), beta, 0, modes=4)
    residue = hill_log_ratio(w_with(-1.3e-18), beta, 0, modes=4)
    assert math.isfinite(residue["raw"])
    assert residue["coupling"] == pytest.approx(exact["coupling"], abs=1e-12)
    assert residue["raw"] == pytest.approx(exact["raw"], abs=1e-9)
    soft = hill_log_ratio(w_with(1e-6), beta, 0, modes=4)
    assert min(soft["mean_eigenvalues"]) == pytest.approx(1e-6, rel=1e-9)


def test_hill_ladder_splits_the_tolerance_over_sections():
    calls = []

    def score(n, modes):
        m = n // 4 if modes is None else modes
        calls.append((n, m))
        return {"log_kappa": 1.0 + 0.3 / n + 10.0 ** (-m)}

    ladder = hill_ladder(score, ORBIT.shape[0], 1e-6, sections=True)
    assert ladder["converged"] and ladder["tolerance"] == 1e-6
    assert ladder["error_estimate"] == ladder["image_error"] + ladder["section_error"]
    assert ladder["error_estimate"] <= 1e-6
    assert abs(ladder["log_kappa"] - 1.0) <= ladder["error_estimate"]
    assert ladder["hill_modes"] == 16
    last = ladder["fluctuation_samples"]
    assert max(m for n, m in calls if n == last) == 16 < last // 4
    fixed = hill_ladder(
        score, ORBIT.shape[0], 1e-6, fluctuation_samples=256, sections=True
    )
    assert calls[-1] == (256, 64) and fixed["error_estimate"] is None


def test_fixed_count_is_the_previous_driver():
    score, _ = scorer(quartic)
    old = kappa_of_coefficients(
        ORBIT,
        BETA,
        ONE,
        quartic,
        CallCounter(),
        TS_X,
        0.0,
        TS_H,
        PATH_IMAGES,
        256,
        False,
    )
    fixed = hill_ladder(score, ORBIT.shape[0], 1e-6, fluctuation_samples=256)
    assert fixed["fluctuation_samples"] == 256 and fixed["error_estimate"] is None
    assert fixed["log_kappa"] == pytest.approx(old["log_kappa"], abs=1e-12)
    assert fixed_count(score, 256)["stopped"] == "fixed"


def test_kappa_from_w_default_modes_is_the_old_section(instanton_source):
    pytest.importorskip("scipy")
    from gpr_optim.instanton.gfn2 import GFN2
    from gpr_optim.instanton.solve import kappa_from_w

    data = ROOT / "bench" / "instanton_gp" / "data"
    x_ts = np.loadtxt(data / "malo_saddle_x.txt")
    e_ts = float(np.loadtxt(data / "malo_saddle_e.txt"))
    h_ts = np.loadtxt(data / "malo_saddle_h.txt")
    masses = GFN2(["O", "C", "C", "C", "O", "H", "H", "H", "H"]).masses
    beta = 1.0 / (3.1668152e-6 * 100.0)
    nq = 256
    vec = np.linalg.eigh(h_ts)[1][:, 0]
    coeff = np.array([x_ts, 0.3 * vec])
    x, _ = cosine_path(coeff, beta, np.arange(nq) * beta / nq)
    tau = np.arange(nq) / nq
    inv = 1.0 / np.sqrt(masses)
    w = (inv[:, None] * h_ts * inv[None, :])[None] * (
        1.0 + 0.1 * np.cos(2 * np.pi * tau)
    )[:, None, None]
    energy = e_ts - 1e-3 * np.cos(np.pi * tau) ** 2
    new = kappa_from_w(coeff, beta, masses, w, x, energy, x_ts, e_ts, h_ts)
    old = kappa_from_w(coeff, beta, masses, w, x, energy, x_ts, e_ts, h_ts, modes=64)
    assert new == old


def test_solve_instanton_reports_fluctuation_samples():
    res = solve_instanton(quartic, TS_X, 0.0, TS_H, ONE, 1.0 / BETA, 4, kb=1.0)
    assert res["fluctuation_samples"] == res["history"][-1]["fluctuation_samples"]
    assert res["fluctuation_error"] is not None and res["fluctuation_error"] <= 1e-6
    for row in res["history"]:
        assert row["fluctuation"]["converged"]
        assert "result" not in row["fluctuation"]
    fixed = solve_instanton(
        quartic, TS_X, 0.0, TS_H, ONE, 1.0 / BETA, 4, kb=1.0, fluctuation_samples=256
    )
    assert fixed["fluctuation_samples"] == 256 and fixed["fluctuation_error"] is None
    assert fixed["log_kappa"] == pytest.approx(res["log_kappa"], abs=1e-6)


def test_driver_options(instanton_source):
    from gpr_optim.instanton.solve import solve_cbe

    for fn in (solve_cbe, solve_instanton):
        params = inspect.signature(fn).parameters
        assert params["kappa_tol"].default == 1e-6
        assert params["fluctuation_samples"].default is None
        assert params["max_fluctuation_samples"].default is None


def test_scf_accuracy_from_the_kappa_tolerance(instanton_source):
    from gpr_optim.instanton.gfn2 import GFN2, TBLITE_ENERGY_CONVERGENCE, scf_accuracy

    beta = 1.0 / (3.1668152e-6 * 100.0)
    acc = scf_accuracy(1e-6, beta)
    assert beta * acc * TBLITE_ENERGY_CONVERGENCE == pytest.approx(1e-6, rel=1e-12)
    with pytest.raises(ValueError):
        scf_accuracy(0.0, beta)
    assert GFN2(["H", "H"]).accuracy == 1.0
    assert GFN2(["H", "H"], accuracy=acc).accuracy == acc
