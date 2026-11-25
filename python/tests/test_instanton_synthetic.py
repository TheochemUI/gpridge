"""Synthetic double-well coverage of the instanton drivers.

The bead continuation, the spectral Hill solve and the outer GP loop are
the paths the documentation benches run on CBE. A one-atom double well and
a bent three-atom well exercise the same calls without that library.
"""

import math

import numpy as np
import pytest

from gpr_optim.instanton.bead.continuation import (
    Solver,
    prepare_saddle,
    run_temperature_curve,
)
from gpr_optim.instanton.bead.ring import KB
from gpr_optim.instanton.circle_hess import PathHessianGP, posterior_mean
from gpr_optim.instanton.spectral.cc_galerkin import (
    cc_grid,
    dealias_M,
    quadrature_self_check,
)
from gpr_optim.instanton.spectral.median import median_interval
from gpr_optim.instanton.spectral.quadrature import section_ladder
from gpr_optim.instanton.spectral.spectral import (
    imaginary_mode,
    initial_coefficients,
)


_SPRING = 0.5


def _fortran_compiler():
    import json
    import os
    import shlex
    import shutil
    import sys
    from pathlib import Path

    candidates = []
    if os.environ.get("FC"):
        candidates.append(shlex.split(os.environ["FC"]))

    build_root = os.environ.get("MESON_BUILD_ROOT")
    if build_root:
        compilers = Path(build_root) / "meson-info" / "intro-compilers.json"
        if compilers.is_file():
            configured = json.loads(compilers.read_text())
            for machine in ("host", "build"):
                compiler = configured.get(machine, {}).get("fortran", {})
                if compiler.get("exelist"):
                    candidates.append(compiler["exelist"])

    try:
        configured = np.show_config(mode="dicts")
    except TypeError:
        configured = {}
    for language in ("fortran", "f90", "f77"):
        command = (
            configured.get("Compilers", {}).get(language, {}).get("commands")
        )
        if command:
            candidates.append(shlex.split(command))

    prefix = Path(os.environ.get("CONDA_PREFIX", sys.prefix))
    candidates.extend(
        [str(path)] for path in sorted((prefix / "bin").glob("*-gfortran"))
    )
    candidates.append(["gfortran"])

    attempted = []
    for command in candidates:
        if not command:
            continue
        attempted.append(command[0])
        if shutil.which(command[0]):
            return command
    raise RuntimeError(
        "no Fortran compiler found; set FC to a working compiler "
        f"(tried: {', '.join(attempted) or 'no candidates'})"
    )


class _OneAtomWell:
    """V = (x^2 - 1)^2 + spring on y and z. The saddle is the origin."""

    def __init__(self):
        self.calls = 0

    def eval(self, geometries, hessian=False):
        frame = np.asarray(geometries, dtype=np.float64)
        x, y, z = frame[:, 0], frame[:, 1], frame[:, 2]
        energy = (x * x - 1.0) ** 2 + 0.5 * _SPRING * (y * y + z * z)
        gradient = np.stack(
            [4.0 * x * (x * x - 1.0), _SPRING * y, _SPRING * z], axis=1
        )
        self.calls += frame.shape[0]
        second = None
        if hessian:
            second = np.zeros((frame.shape[0], 3, 3))
            second[:, 0, 0] = 12.0 * x * x - 4.0
            second[:, 1, 1] = _SPRING
            second[:, 2, 2] = _SPRING
        return energy, gradient, second

    def snapshot(self):
        return {"calls": self.calls}


_BENT = np.array(
    [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
)


def _bent_energy_gradient_hessian(frames):
    """Harmonic triangle plus a double well on the third atom's x coordinate."""

    geometries = np.asarray(frames, dtype=np.float64).reshape(-1, 3, 3)
    count = geometries.shape[0]
    energy = np.zeros(count)
    gradient = np.zeros((count, 3, 3))
    hessian = np.zeros((count, 9, 9))
    for index in range(count):
        displacement = geometries[index] - _BENT
        displacement[2, 0] = 0.0
        coordinate = geometries[index, 2, 0]
        energy[index] = 0.5 * np.sum(displacement * displacement) + (
            coordinate * coordinate - 1.0
        ) ** 2
        gradient[index] = displacement
        gradient[index, 2, 0] = 4.0 * coordinate * (coordinate * coordinate - 1.0)
        for atom in range(3):
            for axis in range(3):
                hessian[index, 3 * atom + axis, 3 * atom + axis] = 1.0
        hessian[index, 6, 6] = 12.0 * coordinate * coordinate - 4.0
    return energy, gradient.reshape(count, 9), hessian


def _bent_raw(geometries, deriv):
    energy, gradient, hessian = _bent_energy_gradient_hessian(geometries)
    if deriv < 1:
        return energy, None, None
    if deriv < 2:
        return energy, gradient, None
    return energy, gradient, hessian


class _BentWell:
    def eval(self, geometries, hessian=False):
        energy, gradient, second = _bent_energy_gradient_hessian(geometries)
        return energy, gradient, (second if hessian else None)

    def snapshot(self):
        return {}


def _crossover(omega):
    return omega / (2.0 * np.pi * KB)


def test_bead_continuation_crosses_the_crossover_on_a_double_well():
    surface = _OneAtomWell()
    saddle = prepare_saddle(
        surface, np.zeros(3), np.ones(3), expect_rank=0, log=lambda *_a, **_k: None
    )
    assert saddle["n_imag"] == 1
    assert saddle["gradient"] < 1e-8
    assert saddle["energy"] == pytest.approx(1.0)
    crossover = _crossover(saddle["omega"])
    solver = Solver(surface, np.ones(3), saddle, expect_rank=0, cap=0.15)
    curve = run_temperature_curve(
        solver,
        saddle["omega"],
        saddle["mode_cart"],
        [0.5 * crossover, 1.2 * crossover],
        tol_log=1e-2,
        max_n=32,
        calibrate=True,
        log=lambda *_a, **_k: None,
    )
    branches = {point["branch"] for point in curve["points"]}
    assert branches == {"instanton", "saddle"}
    for point in curve["points"]:
        assert math.isfinite(point["kappa"])
        assert point["kappa"] > 0.0
    assert curve["final_u"].shape[1] == 3
    assert surface.calls > 0


def test_spectral_solve_is_finite_with_and_without_the_surrogate():
    from gpr_optim.instanton.solve import solve_cbe

    surface = _BentWell()
    masses = np.ones(9)
    saddle = prepare_saddle(
        surface, _BENT.reshape(-1), masses, expect_rank=6, log=lambda *_a, **_k: None
    )
    assert saddle["n_imag"] == 1
    assert saddle["gradient"] < 1e-8
    temperature = 0.9 * _crossover(saddle["omega"])
    for use_gp in (False, True):
        result = solve_cbe(
            _bent_raw,
            masses,
            temperature,
            saddle["x"],
            saddle["energy"],
            saddle["hess"],
            use_gp,
            fluctuation_samples=8,
            kappa_tol=1e-2,
            tau=1e-2,
            tau_h=1e-2,
        )
        assert result["fluctuation_samples"] == 8
        assert math.isfinite(result["kappa"])
        assert math.isfinite(result["residual"])
        assert result["use_gp"] is use_gp


def test_outer_retrain_records_a_true_residual():
    from gpr_optim.instanton.gate import Gate
    from gpr_optim.instanton.outer import retrain_loop

    surface = _BentWell()
    masses = np.ones(9)
    saddle = prepare_saddle(
        surface, _BENT.reshape(-1), masses, expect_rank=6, log=lambda *_a, **_k: None
    )
    temperature = 0.95 * _crossover(saddle["omega"])
    beta = 1.0 / (KB * temperature)
    mode, curvature = imaginary_mode(saddle["hess"], masses)
    assert curvature < 0.0
    coeff = initial_coefficients(saddle["x"], mode, masses, beta, 0.05, 4)
    gate = Gate(
        _bent_raw,
        saddle["x"],
        saddle["energy"],
        np.zeros(9),
        saddle["hess"],
        masses,
        tau=1e-2,
        budget=32,
    )
    _coeff, records, residual = retrain_loop(
        coeff,
        beta,
        masses,
        gate,
        _bent_raw,
        saddle["hess"],
        tol=1e-2,
        quad_m=dealias_M(coeff.shape[0]),
        max_inner=2,
        max_outer=2,
        cap=0.2,
    )
    assert records
    assert math.isfinite(residual)
    assert math.isfinite(records[0]["true_residual"])


def test_action_minimisation_returns_a_finite_action():
    from gpr_optim.instanton.action_opt import minimize_action, polish_hessian

    surface = _BentWell()
    masses = np.ones(9)
    saddle = prepare_saddle(
        surface, _BENT.reshape(-1), masses, expect_rank=6, log=lambda *_a, **_k: None
    )
    beta = 1.0 / (KB * 0.95 * _crossover(saddle["omega"]))
    mode, _curvature = imaginary_mode(saddle["hess"], masses)
    coeff = initial_coefficients(saddle["x"], mode, masses, beta, 0.04, 3)
    minimised = minimize_action(
        _bent_raw, coeff, beta, masses, saddle["energy"], tol=1e-3, maxiter=2
    )
    assert math.isfinite(minimised["action"])
    assert minimised["gradient_batches"] >= 1
    polished, calls, hist = polish_hessian(_bent_raw, coeff, beta, masses, step=1e-4)
    assert polished.shape == coeff.shape
    assert calls["hessian"] >= 1
    assert hist


def test_circle_hessian_interpolates_a_constant_and_rejects_a_bad_grid():
    beta = 2.0
    nodes = 4
    theta, _dt, _weights = cc_grid(nodes, beta)
    samples = np.zeros((theta.shape[0], 2, 2))
    samples[:, 0, 0] = 1.5
    samples[:, 1, 1] = -0.25
    query = np.array([0.1, 0.7, 1.2])
    predicted, tail = posterior_mean(beta, query, samples)
    assert predicted.shape == (3, 2, 2)
    np.testing.assert_allclose(predicted[:, 0, 0], 1.5, atol=1e-10)
    np.testing.assert_allclose(predicted[:, 1, 1], -0.25, atol=1e-10)
    assert tail < 1e-8
    # M is taken from the sample count, and cc_grid(M) has M + 1 nodes, so a
    # count below 3 is the grid the projector refuses.
    with pytest.raises(ValueError):
        posterior_mean(beta, query, samples[:2])


def test_path_hessian_gp_ignores_a_repeated_angle():
    theta = np.linspace(0.0, np.pi, 6)
    samples = np.zeros((theta.shape[0], 2, 2))
    samples[:, 0, 0] = np.cos(theta)
    model = PathHessianGP()
    assert model.add(theta, samples) == theta.shape[0]
    assert model.add(theta, samples) == 0
    mean, std = model.predict(np.array([0.3, 1.0]))
    assert mean.shape == (2, 2, 2)
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(std))
    assert model.fit() > 0.0


def test_median_interval_covers_an_odd_sample():
    result = median_interval([3.0, 1.0, 2.0, 9.0, 4.0, 8.0, 5.0, 7.0, 6.0, 0.0, 10.0])
    assert result["n"] == 11
    assert result["median"] == 5.0
    assert result["low"] <= result["median"] <= result["high"]
    assert result["coverage"] >= 0.95
    with pytest.raises(ValueError, match="odd"):
        median_interval([1.0, 2.0])


def test_cosine_quadrature_is_exact_inside_the_band():
    assert quadrature_self_check() < 1e-12
    with pytest.raises(ValueError, match="positive"):
        section_ladder(lambda _m: {"log_kappa": 0.0}, 4, 16, 0.0)


def test_wheel_smoke_dimer_reports_a_surface_energy():
    from gpr_optim import wheel_smoke

    calls, energy, reason = wheel_smoke.run()
    assert calls > 0
    assert math.isfinite(energy)
    assert abs(energy) >= 1.0
    assert reason


def test_provenance_reexports_the_component_registry():
    import json

    from gpr_optim.provenance import component_registry

    record = component_registry()
    document = json.loads(record["canonical_json"])
    assert document["sha256"] == record["sha256"]


def test_wheel_smoke_main_prints_the_summary(capsys):
    import runpy

    runpy.run_module("gpr_optim.wheel_smoke", run_name="__main__")
    captured = capsys.readouterr()
    assert "Muller-Brown GP-dimer" in captured.out


def test_wheel_smoke_rejects_a_dimer_that_does_not_call_the_oracle(monkeypatch):
    from gpr_optim import wheel_smoke

    class Silent:
        def initialize(self, *_args, **_kwargs):
            return None

        def set_max_oracle_calls(self, _count):
            return None

        def execute(self, _potential):
            return None

        def get_total_force_calls(self):
            return 0

        def get_final_energy(self):
            return 0.0

        def get_energy_zero_level(self):
            return 0.0

        def get_termination_reason(self):
            return "silent"

    monkeypatch.setattr(wheel_smoke, "AtomicDimer", Silent)
    with pytest.raises(RuntimeError, match="no oracle"):
        wheel_smoke.run()


def test_wheel_smoke_rejects_an_energy_that_is_not_on_the_surface(monkeypatch):
    from gpr_optim import wheel_smoke

    class Flat:
        def initialize(self, *_args, **_kwargs):
            return None

        def set_max_oracle_calls(self, _count):
            return None

        def execute(self, _potential):
            return None

        def get_total_force_calls(self):
            return 3

        def get_final_energy(self):
            return 0.0

        def get_energy_zero_level(self):
            return 0.0

        def get_termination_reason(self):
            return "flat"

    monkeypatch.setattr(wheel_smoke, "AtomicDimer", Flat)
    with pytest.raises(RuntimeError, match="not a surface value"):
        wheel_smoke.run()


def test_cbe_saddle_gradient_is_a_rounding_residue(tmp_path):
    import os
    import subprocess
    from pathlib import Path

    # The Fortran banner is written through a buffer. Unbuffered mode lets
    # load() discard it while standard output is pointed at /dev/null.
    os.environ["GFORTRAN_UNBUFFERED_ALL"] = "1"

    from gpr_optim.instanton.cbe import analytic_hessian, load

    fortran = Path(__file__).resolve().parents[2] / "bench" / "instanton_gp" / "fortran"
    compiler = _fortran_compiler()
    subprocess.run(
        compiler
        + [
            "-c",
            "-O2",
            "-std=legacy",
            "-fPIC",
            "-o",
            "utility.o",
            str(fortran / "utility.f"),
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        compiler
        + [
            "-c",
            "-O2",
            "-std=legacy",
            "-fPIC",
            "-o",
            "ch52008.o",
            str(fortran / "ch52008.f"),
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        compiler
        + [
            "-c",
            "-O2",
            "-fPIC",
            "-o",
            "cbe_batch.o",
            str(fortran / "cbe_batch.f90"),
        ],
        cwd=tmp_path,
        check=True,
    )
    library = tmp_path / "libcbe.so"
    subprocess.run(
        compiler
        + [
            "-shared",
            "-o",
            str(library),
            "utility.o",
            "ch52008.o",
            "cbe_batch.o",
        ],
        cwd=tmp_path,
        check=True,
    )
    first = load(library)
    second = load(library)
    saddle = np.loadtxt(fortran.parent / "data" / "cbe_saddle_x.txt")
    energy, gradient, _none = second(saddle, 1)
    assert energy.shape == (1,)
    assert float(np.linalg.norm(gradient)) < 1e-8
    hessian = analytic_hessian(first, saddle)
    assert hessian.shape == (1, 18, 18)
    np.testing.assert_allclose(hessian, np.transpose(hessian, (0, 2, 1)), atol=1e-8)


def test_outer_newton_and_the_true_step_stay_finite():
    from gpr_optim.instanton.gate import Gate
    from gpr_optim.instanton.outer import (
        _b_ok,
        _inexact_true_step,
        _true_descent,
        outer_newton,
    )

    surface = _BentWell()
    masses = np.ones(9)
    saddle = prepare_saddle(
        surface, _BENT.reshape(-1), masses, expect_rank=6, log=lambda *_a, **_k: None
    )
    beta = 4.0
    mode, _curvature = imaginary_mode(saddle["hess"], masses)
    coeff = initial_coefficients(saddle["x"], mode, masses, beta, 0.05, 3)
    quad = dealias_M(coeff.shape[0])
    assert _b_ok(coeff, beta, masses, 0.0) is True
    assert _b_ok(coeff, beta, masses, 1.0e9) is False
    gate = Gate(
        _bent_raw,
        saddle["x"],
        saddle["energy"],
        np.zeros(9),
        saddle["hess"],
        masses,
        tau=1e-2,
        budget=16,
    )
    stepped, residual, batches = _inexact_true_step(
        coeff, beta, masses, gate, _bent_raw, quad, 0.2, 1.0, 0.0
    )
    assert stepped.shape == coeff.shape
    assert math.isfinite(residual)
    assert batches > 0
    _coeff, records, true_residual = outer_newton(
        coeff,
        beta,
        masses,
        gate,
        _bent_raw,
        1e-2,
        quad,
        max_inner=1,
        max_outer=1,
        cap=0.2,
    )
    assert records
    assert math.isfinite(true_residual)
    descended = _true_descent(
        coeff, beta, masses, _bent_raw, gate, quad, 0.2, true_residual, 0.0
    )
    assert descended.shape == coeff.shape


def test_fortran_flush_is_a_no_op_without_libgfortran(monkeypatch):
    import ctypes

    from gpr_optim.instanton import cbe

    def missing(_name):
        raise OSError("libgfortran is absent")

    monkeypatch.setattr(ctypes, "CDLL", missing)
    assert cbe._flush_fortran_unit(6) is None


def test_gfn2_water_gradient_matches_the_pool():
    from gpr_optim.instanton.gfn2 import GFN2, GFN2Pool, scf_accuracy

    assert scf_accuracy(1e-4, 100.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="positive"):
        scf_accuracy(0.0, 1.0)
    with pytest.raises(KeyError):
        GFN2(["Xx"])
    frames = np.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.96], [-0.76, 0.0, -0.3]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-0.8, 0.0, -0.2]],
        ]
    )
    serial = GFN2(["O", "H", "H"], accuracy=10.0)
    energy, gradient, hessian = serial.raw(frames, 1)
    assert hessian is None
    assert energy.shape == (2,)
    assert gradient.shape == (2, 9)
    assert np.all(np.isfinite(energy))
    pool = GFN2Pool(["O", "H", "H"], accuracy=10.0, workers=1)
    try:
        pooled, pooled_gradient, _none = pool.raw(frames, 1)
        energy_only, no_gradient, _none = pool.raw(frames, 0)
    finally:
        pool.close()
    np.testing.assert_allclose(pooled, energy)
    np.testing.assert_allclose(pooled_gradient, gradient)
    assert no_gradient is None
    np.testing.assert_allclose(energy_only, energy)


def test_temperature_150_seed_reads_the_published_ring():
    from gpr_optim.instanton.solve import TruePotential, _seed

    coeff, stages = _seed(150.0, 1.0, None, None, None)
    assert coeff.shape[0] == 24
    assert stages[0][0] == 24
    with pytest.raises(ValueError, match="stencil"):
        TruePotential(_bent_raw, stencil=4)
    potential = TruePotential(_bent_raw, stencil=3)
    energy, gradient, hessian = potential.pes(np.zeros((2, 9)), 0)
    assert gradient is None and hessian is None
    assert energy.shape == (2,)
    _energy, gradient, hessian = potential.pes(_BENT.reshape(1, 9), 2)
    assert gradient.shape == (1, 9)
    assert hessian.shape == (1, 9, 9)


def test_rigid_generators_cover_a_bent_molecule_and_a_non_cartesian_vector():
    from gpr_optim.instanton.spectral.spectral import rigid_generators

    masses = np.ones(9)
    mode, _curvature = imaginary_mode(
        _bent_energy_gradient_hessian(_BENT)[2][0], masses
    )
    beta = 2.0
    coeff = initial_coefficients(_BENT.reshape(-1), mode, masses, beta, 0.1, 3)
    basis = rigid_generators(coeff, beta, masses, 8)
    assert basis.shape[0] == coeff.size
    assert basis.shape[1] >= 5
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-10)
    assert rigid_generators(np.zeros((2, 2)), beta, np.ones(2), 4).shape[1] == 0


def test_hill_bordered_projection_drops_a_supplied_kernel():
    from gpr_optim.instanton.spectral.hill import hill_log_ratio

    count, dimension = 16, 2
    sample = np.zeros((count, dimension, dimension))
    sample[:, 0, 0] = 1.5
    sample[:, 1, 1] = 0.4
    modes = count // 4
    kernel = np.zeros(((2 * modes + 1) * dimension, 1))
    kernel[0, 0] = 1.0
    bordered = hill_log_ratio(sample, 2.0, 1, remove=kernel, modes=modes)
    assert bordered["solver"] == "bordered"
    assert math.isfinite(bordered["raw"])
    dense = hill_log_ratio(sample, 2.0, 1, modes=modes, parity=False, coupling_tail=False)
    assert math.isfinite(dense["raw"])
    with pytest.raises(ValueError, match="too coarse"):
        hill_log_ratio(sample, 2.0, 1, modes=count)


def test_spectral_newton_and_molecular_kappa_stay_finite():
    from gpr_optim.instanton.spectral.spectral import (
        CallCounter,
        kappa_of_coefficients,
        newton_solve,
    )

    masses = np.ones(9)
    hessian = _bent_energy_gradient_hessian(_BENT)[2][0]
    mode, _curvature = imaginary_mode(hessian, masses)
    beta = 4.0
    coeff = initial_coefficients(_BENT.reshape(-1), mode, masses, beta, 0.05, 3)
    counter = CallCounter()
    updated, history = newton_solve(
        coeff, beta, masses, _bent_raw, counter, 8, 1e-3, 2, 0.2
    )
    assert updated.shape == coeff.shape
    assert history
    result = kappa_of_coefficients(
        coeff,
        beta,
        masses,
        _bent_raw,
        CallCounter(),
        _BENT.reshape(-1),
        1.0,
        hessian,
        8,
        8,
        True,
    )
    assert math.isfinite(result["kappa"])
    plain = kappa_of_coefficients(
        coeff,
        beta,
        masses,
        _bent_raw,
        CallCounter(),
        _BENT.reshape(-1),
        1.0,
        hessian,
        8,
        8,
        False,
    )
    assert math.isfinite(plain["log_kappa"])


def test_cold_newton_above_the_crossover_stays_on_the_saddle():
    from gpr_optim.instanton.bead.continuation import cold_newton

    surface = _OneAtomWell()
    saddle = prepare_saddle(
        surface, np.zeros(3), np.ones(3), expect_rank=0, log=lambda *_a, **_k: None
    )
    solver = Solver(surface, np.ones(3), saddle, expect_rank=0)
    above = cold_newton(
        solver,
        saddle["omega"],
        saddle["mode_cart"],
        1.5 * _crossover(saddle["omega"]),
        6,
        amp=0.2,
        max_iter=4,
    )
    assert above["branch"] == "saddle"
    assert math.isfinite(above["gradient"])


def test_a_displaced_saddle_guess_is_polished_back():
    surface = _OneAtomWell()
    saddle = prepare_saddle(
        surface,
        np.array([0.15, 0.02, -0.01]),
        np.ones(3),
        expect_rank=0,
        log=lambda *_a, **_k: None,
    )
    assert saddle["n_imag"] == 1
    assert saddle["gradient"] < 1e-8
    assert abs(saddle["x"][0]) < 1e-6


def test_fixed_beta_stops_when_the_line_search_rejects_every_step():
    class Flat:
        def eval(self, geometries, hessian=False):
            frame = np.asarray(geometries, dtype=np.float64)
            energy = np.zeros(frame.shape[0])
            gradient = np.ones_like(frame)
            second = None
            if hessian:
                second = np.zeros((frame.shape[0], 3, 3))
            return energy, gradient, second

        def snapshot(self):
            return {}

    saddle = {
        "x": np.zeros(3),
        "energy": 0.0,
        "hess": np.eye(3),
        "gradient": 0.0,
        "vib": np.array([-1.0, 1.0, 1.0]),
        "log_i": 0.0,
        "rank": 0,
        "omega": 1.0,
        "n_imag": 1,
        "mode_cart": np.array([1.0, 0.0, 0.0]),
        "expect_rank": 0,
    }
    solver = Solver(Flat(), np.ones(3), saddle, expect_rank=0, cap=0.1)
    info = solver.fixed_beta(np.zeros((4, 3)), beta=2.0, max_iter=2, freeze=1)
    assert info["converged"] is False
