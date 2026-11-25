"""Branches of the instanton drivers that the published examples do not take."""

import math

import numpy as np
import pytest

from gpr_optim.integrations.errors import EngineEvaluationError, GeometryError


def _saddle():
    return {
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


class _Restoring:
    """Harmonic well that becomes a constant force after ``switch`` evaluations."""

    def __init__(self, switch):
        self.calls = 0
        self.switch = switch

    def eval(self, geometries, hessian=False):
        self.calls += 1
        frame = np.asarray(geometries, dtype=np.float64)
        if self.calls <= self.switch:
            energy = 0.5 * np.sum(frame * frame, axis=1)
            gradient = frame.copy()
            second = (
                np.broadcast_to(np.eye(3), (frame.shape[0], 3, 3)).copy()
                if hessian
                else None
            )
        else:
            energy = np.zeros(frame.shape[0])
            gradient = np.ones_like(frame)
            second = (
                np.broadcast_to(np.eye(3), (frame.shape[0], 3, 3)).copy()
                if hessian
                else None
            )
        return energy, gradient, second

    def snapshot(self):
        return {"calls": self.calls}


class _Zero:
    def eval(self, geometries, hessian=False):
        frame = np.asarray(geometries, dtype=np.float64)
        energy = np.zeros(frame.shape[0])
        gradient = np.zeros_like(frame)
        second = np.zeros((frame.shape[0], 3, 3)) if hessian else None
        return energy, gradient, second

    def snapshot(self):
        return {}


def test_a_zero_newton_step_stops_fixed_beta():
    from gpr_optim.instanton.bead.continuation import Solver

    solver = Solver(_Restoring(100), np.ones(3), _saddle(), expect_rank=0)
    solver._polish_step = lambda *_a, **_k: (np.zeros((4, 3)), 0.0)
    info = solver.fixed_beta(np.ones((4, 3)), beta=2.0, max_iter=2)
    assert info["converged"] is False


def test_a_rejected_step_refreshes_the_frozen_hessian():
    from gpr_optim.instanton.bead.continuation import Solver

    surface = _Restoring(switch=3)
    solver = Solver(surface, np.ones(3), _saddle(), expect_rank=0, cap=0.2)
    start = np.zeros((4, 3))
    start[:, 0] = 0.4
    info = solver.fixed_beta(start, beta=2.0, max_iter=3, freeze=1, tol=1e-12)
    assert info["converged"] is False
    assert surface.calls > 3


def test_arclength_reports_a_singular_jacobian_and_caps_a_long_step():
    from gpr_optim.instanton.bead.continuation import Solver

    solver = Solver(_Restoring(100), np.ones(3), _saddle(), expect_rank=0, cap=1e-6)
    u = np.zeros((4, 3))
    u[:, 0] = 0.2
    singular = solver.arclength(
        u, 1.0, np.zeros(12), 0.0, 1.0, u, 1.0, max_iter=1
    )
    assert any(row.get("singular") for row in singular["hist"])

    long_step = solver.arclength(
        u, 1e-6, np.array([1.0, *np.zeros(11)]), 1.0, 1.0, u, 1e-6, max_iter=1
    )
    assert long_step["hist"]


def test_retune_and_branch_switch_report_a_miss():
    from gpr_optim.instanton.bead.continuation import (
        Solver,
        _orient,
        branch_switch,
        run_temperature_curve,
    )

    solver = Solver(_Restoring(0), np.ones(3), _saddle(), expect_rank=0)
    assert solver.retune_n(np.ones((4, 3)), 2.0, 1e-2) is None
    state, _cert, meta = branch_switch(
        solver, 1.0, _saddle()["mode_cart"], 4, log=lambda *_a, **_k: None
    )
    assert state is None
    assert meta["m"] == 4
    with pytest.raises(RuntimeError, match="branch switch"):
        run_temperature_curve(
            solver,
            1.0,
            _saddle()["mode_cart"],
            [1.0],
            max_n=16,
            log=lambda *_a, **_k: None,
        )
    flipped = _orient(
        np.array([[-0.2, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        np.zeros(3),
        np.array([1.0, 0.0, 0.0]),
    )
    assert flipped[0, 0] == pytest.approx(0.0)


def test_march_shrinks_the_step_when_arclength_does_not_converge():
    from gpr_optim.instanton.bead.continuation import Solver, march

    solver = Solver(_Restoring(100), np.ones(3), _saddle(), expect_rank=0)
    u = np.zeros((4, 3))
    u[:, 0] = 0.1

    def reject(*_a, **_k):
        return {
            "converged": False,
            "u": u,
            "beta": 2.0,
            "e": np.zeros(4),
            "g": np.zeros_like(u),
            "h": np.zeros((4, 3, 3)),
            "hist": [{"gradient": 1.0}],
        }

    solver.arclength = reject
    notes = []
    arrived = march(
        solver,
        {"u": u, "beta": 2.0, "h": np.zeros((4, 3, 3)), "converged": True},
        4.0,
        log=notes.append,
    )
    assert arrived["beta"] == pytest.approx(4.0) or arrived["converged"] is False
    assert any("rejected" in line for line in notes)


def test_hill_tails_cover_a_soft_mode_and_the_schur_cutoff():
    from gpr_optim.instanton.spectral.hill import (
        _exterior_direct,
        _green_product,
        _high_mode_bandwidth,
        _matsubara_pair,
        _matsubara_pair_negative,
        _sinh_tail,
        coupling_logdet_tail,
        hill_log_ratio,
    )

    with pytest.raises(ValueError, match="modes"):
        _sinh_tail(1.0, 1.0, 0)
    assert math.isfinite(_matsubara_pair(1, 80.0, 80.0))
    assert math.isfinite(_matsubara_pair_negative(1, 1.0, 0.5))
    assert _green_product(np.array([0.0]), 0, 0.0, 0.0, 1.0) == 0.0
    assert _high_mode_bandwidth(2, 1) == 5
    assert math.isfinite(_exterior_direct(1, 1.0, 1.0, 1.0, 4, j_cut=None))
    w_hat = np.zeros((8, 1, 1), dtype=np.complex128)
    w_hat[1, 0, 0] = 0.2
    tail = coupling_logdet_tail(
        w_hat,
        np.array([1.0]),
        np.ones((1, 1)),
        1.0,
        modes=2,
        nmax=2,
        matrix_band=0,
    )
    assert math.isfinite(tail)

    nq = 7002
    samples = np.full((nq, 1, 1), 2.0)
    with pytest.raises(ValueError, match="core must be below"):
        hill_log_ratio(
            samples, 1.0, 1, modes=3500, core=3500, coupling_tail=False
        )
    ratio = hill_log_ratio(samples, 1.0, 1, modes=3500, coupling_tail=False)
    assert ratio["solver"] == "banded-schur"
    assert math.isfinite(ratio["log_ratio"])


@pytest.mark.filterwarnings("ignore:divide by zero encountered in log:RuntimeWarning")
def test_gate_energy_queries_and_a_singular_length_refit():
    from gpr_optim.instanton.gate import Gate

    def raw(x, deriv):
        frame = np.asarray(x, dtype=np.float64).reshape(-1, 3)
        energy = 0.5 * np.sum(frame * frame, axis=1)
        gradient = frame.copy() if deriv >= 1 else None
        return energy, gradient, None

    gate = Gate(raw, np.zeros(3), 0.0, np.zeros(3), np.eye(3), np.ones(3), budget=32)
    frames = np.array([[0.1, 0.0, 0.0]])
    energy, gradient = gate.observe(frames, deriv=0)
    assert gradient is None and energy.shape == (1,)
    energy, gradient, hessian = gate.mean_pes(frames, 0)
    assert gradient is None and hessian is None and np.isfinite(energy).all()
    energy, gradient, hessian = gate.pes(frames, 0)
    assert gradient is None and hessian is None

    calls = {"n": 0}
    real = gate.model.fit_length_scale

    def singular_once(grid):
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("singular length scale")
        return real(grid)

    gate.model.fit_length_scale = singular_once
    pair = np.array([[0.1, 0.0, 0.0], [0.3, -0.2, 0.1]])
    energy, gradient = gate.observe(pair, deriv=1)
    assert gradient.shape == pair.shape
    assert calls["n"] >= 1


def test_spectral_integral_and_a_rejected_newton_step():
    from gpr_optim.instanton.spectral.cc_galerkin import (
        action_from_energies,
        newton_cc,
        potential_integral,
        rigid_generators_cc,
    )
    from gpr_optim.instanton.spectral.spectral import CallCounter

    def pes(x, deriv):
        frame = np.asarray(x, dtype=np.float64)
        energy = 0.5 * np.sum(frame * frame, axis=tuple(range(1, frame.ndim)))
        gradient = frame.copy() if deriv >= 1 else None
        hessian = None
        if deriv >= 2:
            eye = np.eye(frame.shape[1])
            hessian = np.broadcast_to(-eye, (frame.shape[0], frame.shape[1], frame.shape[1])).copy()
        return energy, gradient, hessian

    coeff = np.zeros((2, 2))
    coeff[1, 0] = 0.3
    counter = CallCounter()
    integral = potential_integral(coeff, 1.0, pes, counter, 0.0, 4)
    assert math.isfinite(integral)
    action = action_from_energies(
        np.array([1.0, 2.0]), np.array([0.5, 0.5]), 0.0, 0.1
    )
    assert action == pytest.approx(1.6)
    assert rigid_generators_cc(coeff, 1.0, np.ones(2)).shape[1] == 0
    start = np.zeros((2, 2))
    start[0, 0] = 0.4
    _coeff, hist = newton_cc(
        start,
        1.0,
        np.ones(2),
        pes,
        CallCounter(),
        tol=1e-12,
        max_iter=1,
        cap=1e-4,
    )
    assert hist[-1].get("line_search") == "rejected" or "lam" in hist[-1]


def test_plumed_rejects_a_bad_mass_and_an_empty_input():
    from gpr_optim.integrations.oracle import Oracle
    from gpr_optim.integrations.plumed_bias import PlumedBias, _CommandKernel

    inner = Oracle(atomic_numbers=[1, 1], reference_positions_A=[[0, 0, 0], [0.74, 0, 0]])

    class Kernel:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

        def cmd(self, *_args):
            return None

    with pytest.raises(GeometryError, match="length"):
        PlumedBias(inner, Kernel(), masses_amu=[1.0])
    with pytest.raises(GeometryError, match="non-finite"):
        PlumedBias(inner, Kernel(), masses_amu=[1.0, math.nan])
    kernel = Kernel()
    bias = PlumedBias(
        inner, kernel, masses_amu=[1.0, 1.0], owns_kernel=True, owns_inner=True
    )
    bias._release()
    assert kernel.closed
    with pytest.raises(GeometryError, match="input_units"):
        PlumedBias.from_input(
            inner, ["d: DISTANCE ATOMS=1,2"], masses_amu=[1.0, 1.0],
            timestep_ps=0.001, kT_eV=0.025, input_units="bohr",
        )
    with pytest.raises(GeometryError, match="no actions"):
        PlumedBias.from_input(
            inner, ["# comment"], masses_amu=[1.0, 1.0],
            timestep_ps=0.001, kT_eV=0.025,
        )
    with pytest.raises(GeometryError, match="UNITS"):
        PlumedBias.from_input(
            inner, ["UNITS LENGTH=A"], masses_amu=[1.0, 1.0],
            timestep_ps=0.001, kT_eV=0.025,
        )
    with pytest.raises(GeometryError, match="charges"):
        PlumedBias.from_input(
            inner, ["d: DISTANCE ATOMS=1,2"], masses_amu=[1.0, 1.0],
            timestep_ps=0.001, kT_eV=0.025, charges=[0.0],
        )
    with pytest.raises(GeometryError, match="charges"):
        _CommandKernel(Kernel(), charges=[0.0], n_atoms=2)
    spoken = _CommandKernel(Kernel(), charges=[0.0, 0.0], n_atoms=2)
    energy, forces = spoken.bias(
        np.zeros((2, 3)), np.eye(3), 0, 0.0, np.ones(2)
    )
    assert energy == 0.0 and forces.shape == (2, 3)
    spoken.close()


def test_script_entries_run_their_self_checks():
    import importlib.util
    import runpy
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "gpr_optim" / "instanton"
    runpy.run_path(str(root / "manifold_ef.py"), run_name="__main__")
    runpy.run_path(str(root / "cokriging.py"), run_name="__main__")
    spectral_dir = str(root / "spectral")
    before = set(sys.modules)
    sys.path.insert(0, spectral_dir)
    try:
        spec = importlib.util.spec_from_file_location(
            "spectral_script", root / "spectral" / "spectral.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert hasattr(module, "hill_log_ratio")
    finally:
        sys.path.remove(spectral_dir)
        for name in list(sys.modules):
            if name not in before:
                del sys.modules[name]


def test_lammps_copy_rejects_a_short_buffer():
    from gpr_optim.integrations.lammps_oracle import _copy_doubles

    with pytest.raises(EngineEvaluationError, match="no per-atom"):
        _copy_doubles(None, 3)
    with pytest.raises(EngineEvaluationError, match="expected 3"):
        _copy_doubles(np.zeros(2), 3)
    assert _copy_doubles(np.zeros(3), 3).shape == (3,)
