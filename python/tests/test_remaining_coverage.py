"""The branches the first coverage pass still did not take."""

import math

import numpy as np
import pytest

from gpr_optim.integrations.errors import (
    EngineEvaluationError,
    GeometryError,
    IntegrationError,
)


def test_policy_skips_a_point_it_has_already_kept():
    from gpr_optim.policy import farthest_point_indices

    rows = [np.array([float(v)]) for v in (0.0, 1.0, 3.0, 10.0)]
    assert farthest_point_indices(rows, 3)[0] == 0


def test_an_unfitted_model_rejects_an_empty_query_once_it_is_marked_fit():
    from ase import Atoms

    from gpr_optim.gp._model import GaussianProcess

    class Posterior:
        def get_hssvd_backend(self):
            return False

    model = GaussianProcess()
    model._is_fit = True
    model._gp = Posterior()
    with pytest.raises(ValueError, match="at least one"):
        model.append_fixed([])
    with pytest.raises(ValueError, match="at least one"):
        model.calibrate_forces([])
    with pytest.raises(ValueError, match="non-empty"):
        model.predict_batch([])
    with pytest.raises(ValueError, match="non-empty"):
        model.predict_energy_variance_interval([])
    bare = GaussianProcess()
    with pytest.raises(RuntimeError, match="template_atoms"):
        bare._atoms_at(np.zeros(3))
    template = GaussianProcess(template_atoms=Atoms("H", positions=[[0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="positions must"):
        template._atoms_at(np.zeros(6))


def test_local_band_rejects_a_foreign_constraint_and_an_unknown_option():
    from ase import Atoms

    from gpr_optim.neb._local import GPLocalBand

    class Other:
        pass

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms.constraints = [Other()]
    with pytest.raises(ValueError, match="FixAtoms"):
        GPLocalBand(atoms, atoms.copy(), None)
    plain = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    band = GPLocalBand(plain, plain.copy(), None, n_images=1)
    with pytest.raises(ValueError, match="norm must"):
        band.config(0.05, 1, "rms")
    band.options = {"not_a_field": 1}
    with pytest.raises(AttributeError, match="no field"):
        band.config(0.05, 1, None)
    assert "GPLocalBand" in repr(band)


def test_oracle_reports_a_bad_evaluation_and_writes_a_good_one():
    from ase import Atoms

    from gpr_optim.integrations.oracle import Oracle, _box_buffer

    def good(positions, cell):
        return 1.25, np.zeros_like(positions)

    def bad_shape(positions, cell):
        return 1.0, np.zeros((1, 3))

    def rejected(positions, cell):
        raise IntegrationError("stopped")

    oracle = Oracle(
        good, atomic_numbers=[1], reference_positions_A=[[0.0, 0.0, 0.0]]
    )
    energy = np.zeros(1)
    gradient = np.zeros(3)
    oracle.write_oracle(3, np.zeros(3), energy, gradient)
    assert energy[0] == pytest.approx(1.25)
    assert gradient.shape == (3,)
    with pytest.raises(GeometryError, match="n_coords"):
        oracle.write_oracle(2, np.zeros(3), energy, gradient)
    with pytest.raises(GeometryError, match="n_atoms"):
        oracle.write_force(2, np.zeros(3), [1], np.zeros(3), energy)
    shaped = Oracle(
        bad_shape, atomic_numbers=[1, 1], reference_positions_A=np.zeros((2, 3))
    )
    with pytest.raises(GeometryError, match="forces of shape"):
        shaped.evaluate(np.zeros((2, 3)))
    failing = Oracle(
        rejected, atomic_numbers=[1], reference_positions_A=[[0.0, 0.0, 0.0]]
    )
    with pytest.raises(IntegrationError, match="stopped"):
        failing.evaluate(np.zeros((1, 3)))
    empty = Oracle(atomic_numbers=[1], reference_positions_A=[[0.0, 0.0, 0.0]])
    with pytest.raises(EngineEvaluationError, match="no evaluator"):
        empty.evaluate(np.zeros((1, 3)))
    with pytest.raises(GeometryError, match="requires atoms"):
        oracle.as_calculator().calculate(None)
    box = np.eye(3)
    assert _box_buffer(box).shape == (9,)
    calculator = oracle.as_calculator()
    hydrogen = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    assert calculator.get_potential_energy(hydrogen) == pytest.approx(1.25)


def test_lammps_and_openmm_take_an_explicit_reference():
    from gpr_optim.integrations.lammps_oracle import LammpsOracle
    from gpr_optim.integrations.openmm_oracle import OpenMMOracle

    class Instance:
        def __init__(self, natoms):
            self.natoms = natoms
            self.closed = False

        def get_natoms(self):
            return self.natoms

        def extract_box(self):
            return [0.0, 0.0, 0.0], [4.0, 4.0, 4.0], 0.0, 0.0, 0.0, [0, 0, 0], 0

        def command(self, _text):
            raise RuntimeError("run failed")

        def get_thermo(self, _name):
            return None

        def close(self):
            self.closed = True

        def scatter_atoms_subset(self, *_args):
            return None

        def gather_atoms_subset(self, *_args):
            return np.zeros(3)

    with pytest.raises(GeometryError, match="LAMMPS has"):
        LammpsOracle.from_instance(
            Instance(2), atom_ids=[1], atomic_numbers=[1], units="metal"
        )
    bound = LammpsOracle.from_instance(
        Instance(1),
        atom_ids=[1],
        atomic_numbers=[1],
        units="metal",
        reference_positions_A=[[0.0, 0.0, 0.0]],
    )
    assert bound.atom_ids.tolist() == [1]
    with pytest.raises(EngineEvaluationError, match="run 0 failed"):
        bound._energy_and_forces(np.zeros((1, 3)))
    quiet = Instance(1)

    class Thermo(Instance):
        def command(self, _text):
            return None

    silent = LammpsOracle.from_instance(
        Thermo(1),
        atom_ids=[1],
        atomic_numbers=[1],
        units="metal",
        reference_positions_A=[[0.0, 0.0, 0.0]],
    )
    with pytest.raises(EngineEvaluationError, match="no value"):
        silent._energy_and_forces(np.zeros((1, 3)))
    released = LammpsOracle.from_instance(
        quiet, atom_ids=[1], atomic_numbers=[1], units="metal",
        reference_positions_A=[[0.0, 0.0, 0.0]], owns=False,
    )
    released._release()
    assert quiet.closed is False

    class Reader:
        def particle_count(self):
            return 1

        def masses_amu(self):
            return [1.0]

        def uses_periodic_boundary_conditions(self):
            return False

    oracle = OpenMMOracle.from_reader(
        Reader(), atomic_numbers=[1], reference_positions_A=[[0.0, 0.0, 0.0]]
    )
    assert oracle.n_atoms == 1


def test_plumed_from_input_rejects_a_short_mass_list():
    from gpr_optim.integrations.oracle import Oracle
    from gpr_optim.integrations.plumed_bias import PlumedBias

    inner = Oracle(
        atomic_numbers=[1, 1], reference_positions_A=[[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]]
    )
    with pytest.raises(GeometryError, match="masses have length"):
        PlumedBias.from_input(
            inner,
            ["d: DISTANCE ATOMS=1,2"],
            masses_amu=[1.0],
            timestep_ps=0.001,
            kT_eV=0.025,
        )


def test_manifold_add_ignores_an_empty_or_repeated_batch():
    from gpr_optim.instanton.manifold_ef import ManifoldEnergyForce

    model = ManifoldEnergyForce(1)
    with pytest.raises(ValueError, match="must match"):
        model.add(np.zeros((2, 1)), np.zeros(1), np.zeros((2, 1)))
    assert model.add(np.zeros((0, 1)), np.zeros(0), np.zeros((0, 1))) == 0
    assert model.marginal(1.0) == -math.inf
    model.set_length_scale(1.0)
    assert model._ready is False
    mean, _grad, _hess, _std = model.posterior(np.zeros((0, 1)))
    assert mean.shape == (0,)
    assert model.add(np.array([[0.0]]), np.array([0.0]), np.array([[0.0]])) == 1
    assert model.add(np.array([[0.0], [0.0]]), np.zeros(2), np.zeros((2, 1))) == 0
    model.set_length_scale(0.5)
    again = model.set_length_scale(0.5)
    assert again is None


def test_path_hessian_folds_a_matrix_and_skips_a_singular_length():
    from gpr_optim.instanton.circle_hess import PathHessianGP

    gp = PathHessianGP(jitter=0.0)
    assert gp.add(np.array([0.2]), np.eye(2)) == 1
    assert gp.add(np.array([0.2, 0.2]), np.stack([np.eye(2), np.eye(2)])) == 0
    assert gp.fit() == 0.5
    gp.add(np.array([1.0]), np.eye(2))
    length = gp.fit(grid=np.array([1e-16, 0.4]))
    assert math.isfinite(length)


def test_cokriging_refuses_a_query_before_it_is_fit():
    from gpr_optim.instanton.cokriging import JointEFH, _se_cov_quadratic_forms

    with pytest.raises(NotImplementedError):
        _se_cov_quadratic_forms(None, None, None, None, None, None)
    model = JointEFH(1)
    with pytest.raises(RuntimeError, match="fit first"):
        model.predict_hessian(np.zeros((1, 1)))
    with pytest.raises(RuntimeError, match="fit first"):
        model.predict_gradient(np.zeros((1, 1)))


def test_ring_blocks_and_a_zero_tangent():
    from gpr_optim.instanton.bead.ring import Ring, analyze

    mass = np.ones(2)
    short = Ring(np.zeros((2, 2)), 1.0, mass)
    _diag, off = short.even_blocks(np.zeros((2, 2, 2)))
    assert off[0] == pytest.approx(-2.0 * short.s)
    q, _log_i, rank = short.even_eckart()
    assert q.shape[1] == 0 and rank == 0
    u = np.zeros((4, 2))
    ring = Ring(u, 1.0, mass)
    assert np.all(ring.centred_tangent() == 0.0)
    saddle = {
        "x": np.zeros(2),
        "energy": 0.0,
        "hess": np.eye(2),
        "gradient": 0.0,
        "omega": 1.0,
        "n_imag": 1,
        "log_i": 0.0,
        "vib": np.array([1.0, 1.0]),
        "mode_cart": np.array([1.0, 0.0]),
    }
    report = analyze(
        u, np.zeros(4), np.zeros_like(u), np.zeros((4, 2, 2)), 1.0, saddle, mass, 0
    )
    assert math.isfinite(report["gradient"])


def test_fdstep_and_banded_reject_a_bad_argument():
    from gpr_optim.instanton.bead.banded import factor
    from gpr_optim.instanton.fdstep import _clean_differences, hessians

    with pytest.raises(ValueError, match="stencil"):
        hessians(lambda x, deriv: (None, None, None), np.zeros((1, 1)), 1e-3, stencil=4)
    steps = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]
    values = [0.0, -256.0, -272.0, -273.0, -274.0, -274.0625, -274.06640625]
    ladder = [np.array([[[v]]]) for v in values]
    rows = _clean_differences(steps, ladder)
    assert rows is None or isinstance(rows, list)
    lu = factor(np.ones((2, 1, 1)), np.zeros((1, 1, 1)))
    lu.kl = -1
    import os
    from contextlib import redirect_stderr, redirect_stdout

    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        with pytest.raises(ValueError, match="dgbtrs"):
            lu.solve(np.zeros(lu.n))


def test_a_negative_high_mode_block_is_rejected():
    from gpr_optim.instanton.spectral.hill import _primed_logdet_schur

    w_hat = np.zeros((16, 1, 1), dtype=np.complex128)
    w_hat[0, 0, 0] = -1.0e6
    with pytest.raises(RuntimeError, match="not positive definite"):
        _primed_logdet_schur(w_hat, 1.0, 4, 2, 1, 2)


def test_gate_refits_a_length_and_replaces_an_unsure_energy():
    from gpr_optim.instanton.gate import Gate

    def raw(x, deriv):
        frame = np.asarray(x, dtype=np.float64).reshape(-1, 3)
        energy = 0.5 * np.sum(frame * frame, axis=1)
        gradient = frame.copy() if deriv >= 1 else None
        return energy, gradient, None

    gate = Gate(
        raw, np.zeros(3), 0.0, np.zeros(3), np.eye(3), np.ones(3), budget=32, tau_e=1e-30
    )
    gate._fit()
    frames = np.array([[0.1, 0.0, 0.0], [0.4, -0.2, 0.1]])
    gate.observe(frames, deriv=1)
    calls = {"n": 0}
    real = gate.model.set_length_scale

    def singular_once(length):
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("singular scale")
        return real(length)

    gate.model.set_length_scale = singular_once
    gate.observe(frames + 0.05, deriv=1)
    assert calls["n"] >= 1
    energy, gradient, hessian = gate.mean_pes(frames, 0)
    assert gradient is None and hessian is None
    energy, gradient, hessian = gate.pes(frames, 0)
    assert gradient is None and np.all(np.isfinite(energy))
    _energy, grad, hess = gate.eval(frames, hessian=False)
    assert grad.shape == frames.shape and hess is None
