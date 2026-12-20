# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Consumer-contract edges left open by the v1.3.0 coverage run.

Each case checks a validation failure, a unit conversion, or a boundary
state a caller can hit. LAMMPS and PLUMED are not imported; those engines
are replaced by the fakes the oracle constructors already accept.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpridge.errors import InternalError, status_name
from gpridge.integrations.errors import (
    EngineEvaluationError,
    GeometryError,
    LifecycleError,
)
from gpridge.integrations.lammps_oracle import LammpsOracle
from gpridge.integrations.oracle import Oracle
from gpridge.integrations.plumed_bias import PlumedBias, _CommandKernel
from gpridge.integrations.units import KCAL_MOL_IN_EV
from gpridge.policy import SizeCapPolicy

_LIMITS = {
    "n_images": 2,
    "spring_constant": 5.0,
    "climb": False,
    "max_move": 0.1,
    "seed": 3,
    "verbose": False,
}


def _constant_surface(x, deriv):
    del deriv
    points = np.asarray(x, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    count = points.shape[0]
    return np.full(count, 0.1), np.zeros((count, points.shape[1])), None


def _gate(**overrides):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"gpridge\.instanton is experimental",
            category=UserWarning,
        )
        from gpridge.instanton.gate import Gate

    return Gate(
        overrides.pop("raw", _constant_surface),
        np.array([0.0]),
        0.0,
        np.array([0.0]),
        np.array([[2.0]]),
        np.array([1.0]),
        **overrides,
    )


def _oracle(evaluator=None, **kwargs):
    numbers = kwargs.pop("atomic_numbers", [1])
    positions = kwargs.pop("reference_positions_A", np.zeros((len(numbers), 3)))
    return Oracle(
        evaluator,
        atomic_numbers=numbers,
        reference_positions_A=positions,
        **kwargs,
    )


def _surface(energy, forces):
    rows = np.array(forces, dtype=np.float64, copy=True)

    def evaluate(positions, cell):
        del positions, cell
        return float(energy), rows.copy()

    return evaluate


class _Atoms:
    """The slice of the ASE atoms contract GPLocalBand reads."""

    def __init__(self, numbers, positions, cell, pbc, constraints):
        self._numbers = np.asarray(numbers, dtype=np.int32).reshape(-1)
        self._positions = np.array(positions, dtype=np.float64, copy=True)
        self.cell = SimpleNamespace(array=np.array(cell, dtype=np.float64, copy=True))
        if isinstance(pbc, bool):
            self.pbc = pbc
        else:
            self.pbc = np.array(pbc, dtype=bool, copy=True)
        self.constraints = list(constraints)
        self.calc = None

    def __len__(self):
        return int(self._numbers.shape[0])

    def get_atomic_numbers(self):
        return self._numbers.copy()

    def get_positions(self):
        return self._positions.copy()

    def set_positions(self, positions, apply_constraint=False):
        del apply_constraint
        self._positions = np.array(positions, dtype=np.float64, copy=True)

    def copy(self):
        return _Atoms(
            self._numbers,
            self._positions,
            self.cell.array,
            self.pbc,
            self.constraints,
        )


def _atoms(
    numbers=(1, 8),
    positions=None,
    cell=None,
    pbc=(False, False, False),
    constraints=(),
):
    numbers = np.asarray(numbers, dtype=np.int32).reshape(-1)
    if cell is None:
        cell = np.diag([8.0, 9.0, 10.0])
    if positions is None:
        positions = np.zeros((numbers.size, 3), dtype=np.float64)
        positions[:, 0] = np.arange(numbers.size, dtype=np.float64)
    return _Atoms(numbers, positions, cell, pbc, constraints)


def _freeze(indices):
    class FixAtoms:
        def __init__(self, index):
            self._index = np.asarray(index, dtype=np.intp)

        def get_indices(self):
            return self._index

    return FixAtoms(indices)


def _open_band(cls, **options):
    fixed = _freeze([0])
    reactant_pos = np.array([[0.1, 0.2, 0.3], [1.0, 0.0, 0.0]])
    product_pos = np.array([[0.1, 0.2, 0.3], [1.6, 0.4, 0.0]])
    band = cls(
        _atoms(positions=reactant_pos, constraints=[fixed]),
        _atoms(positions=product_pos, constraints=[fixed]),
        object(),
        periodic=False,
        **_LIMITS,
        **options,
    )
    return band, reactant_pos


class _Lammps:
    def __init__(self, natoms=1, thermo=1.0, gather=None, command_error=None):
        self._natoms = natoms
        self.thermo = thermo
        self.gather = gather
        self.command_error = command_error
        self.commands = []
        self.scattered = []
        self.closed = 0

    def get_natoms(self):
        return self._natoms

    def extract_box(self):
        return (
            np.array([0.0, 0.0, 0.0]),
            np.array([10.0, 12.0, 14.0]),
            0.5,
            0.25,
            -0.1,
            [False, False, False],
            0,
        )

    def scatter_atoms_subset(self, name, dtype, count, n_atoms, ids, values):
        del dtype, count, ids, values
        self.scattered.append((name, int(n_atoms)))

    def command(self, text):
        self.commands.append(text)
        if self.command_error is not None:
            raise self.command_error

    def gather_atoms_subset(self, name, dtype, count, n_atoms, ids):
        del name, dtype, count, n_atoms, ids
        return self.gather

    def get_thermo(self, name):
        assert name == "pe"
        return self.thermo

    def close(self):
        self.closed += 1


def _dimer_type(script):
    class ScriptedDimer:
        def __init__(self):
            script["dimer"] = self
            self.max_calls = None
            self.executed = False

        def initialize(self, params, initial, middle, orient, config):
            del orient, config
            assert int(params["num_bigiter"]) == 1
            assert int(params["num_iter"]) == 15
            assert int(params["report_level"]) == 0
            assert np.asarray(initial.R).shape == (0, 6)
            assert np.asarray(middle.R).shape == (1, 6)

        def set_max_oracle_calls(self, limit):
            self.max_calls = int(limit)

        def execute(self, potential):
            del potential
            self.executed = True

        def get_total_force_calls(self):
            return script["calls"]

        def get_final_energy(self):
            return script["energy"]

        def get_energy_zero_level(self):
            return script["zero"]

        def get_termination_reason(self):
            return script["reason"]

    return ScriptedDimer


def _rejecting_oracle(coordinates):
    del coordinates
    raise AssertionError("oracle must not run when the request is rejected")


class _SolvedBand:
    def __init__(self, n_images):
        self.converged = True
        self.oracle_calls = 5
        self.certified = False
        self.index = 1
        self.n_certificate_calls = 0
        self.barrier_energy = 0.3
        self.max_energy_image = 1
        self._count = int(n_images) + 2

    def image_energies(self):
        return [0.0, 0.3, 0.1, 0.0][: self._count]

    def image_positions(self, index):
        return np.array([0.2 * (index + 1), 0.0, 0.0])


@pytest.fixture
def core():
    return pytest.importorskip("gpridge._core")


def test_unknown_status_code_has_no_symbolic_name():
    assert status_name(0) == "GPR_SUCCESS"
    assert status_name(-2) == "GPR_ERR_INVALID_ARG"
    assert status_name(1) == "GPR_ERR_UNKNOWN"
    assert status_name(-100) == "GPR_ERR_UNKNOWN"


def test_size_cap_skips_rows_already_kept_and_breaks_distance_ties():
    # Point 3 is chosen second. The next scan must skip it and, with point 1
    # and point 2 equally far from the kept set, keep the lower index.
    rows = [
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([10.0, 0.0]),
        np.array([10.0, 1.0]),
    ]
    assert SizeCapPolicy(3).retain_training_rows(rows) == [0, 1, 3]


def test_energy_only_mean_is_the_quadratic_and_has_no_derivative():
    gate = _gate()
    energy, gradient, hessian = gate.mean_pes([[0.5]], 0)
    np.testing.assert_allclose(energy, [0.25])
    assert gradient is None
    assert hessian is None
    assert gate.as_dict()["true_batches"] == 0

    energy, gradient, hessian = gate.mean_pes([[0.5]], 1)
    np.testing.assert_allclose(energy, [0.25])
    np.testing.assert_allclose(gradient, [[1.0]])
    assert hessian is None


def test_energy_only_observe_does_not_train():
    gate = _gate()
    energy, gradient = gate.observe([[0.4]], deriv=0)
    np.testing.assert_allclose(energy, [0.1])
    assert gradient is None
    report = gate.as_dict()
    assert report["energy"] == 1
    assert report["gradient"] == 0
    assert report["observations"] == 0
    assert report["fits"] == 0


def test_empty_true_batch_does_not_fit():
    gate = _gate()
    energy, gradient, added = gate.observe_true(np.zeros((0, 1)))
    assert energy.shape == (0,)
    assert gradient.shape == (0, 1)
    assert added == 0
    report = gate.as_dict()
    assert report["observations"] == 0
    assert report["fits"] == 0
    assert report["acquired"] == 0
    assert report["true_batches"] == 1
    assert report["energy"] == 0
    assert report["gradient"] == 0


def test_length_scale_refit_retries_once_after_a_singular_factor():
    gate = _gate()
    gate.model.jitter = -1.0
    with pytest.raises(np.linalg.LinAlgError):
        gate.observe([[0.2]])
    assert gate.model.jitter == -10.0
    assert gate.model.n == 1
    assert gate.fits == 0
    assert gate.as_dict()["observations"] == 1


def test_reused_length_scale_retries_once_after_a_singular_factor():
    gate = _gate()
    gate.observe([[0.0]])
    assert gate.fits == 1
    assert gate.model.n == 1
    gate.model.jitter = -1.0
    gate.model.length_scale *= 1.01
    with pytest.raises(np.linalg.LinAlgError):
        gate.observe([[0.0]])
    assert gate.model.jitter == -10.0
    assert gate.model.n == 1
    assert gate.fits == 1


def test_uncertain_bead_is_measured_and_refit():
    gate = _gate(tau=1e-6)
    gate.observe([[0.0]])
    energy, gradient, hessian = gate.pes([[0.4]], 1)
    np.testing.assert_allclose(energy, [0.1], atol=1e-8)
    np.testing.assert_allclose(gradient, [[0.0]], atol=1e-6)
    assert hessian is None
    assert gate.last_grad_err_max > gate.tau
    report = gate.as_dict()
    assert report["observations"] == 2
    assert report["acquired"] == 2
    assert report["fits"] == 2
    assert report["gradient"] == 2


def test_integration_error_from_the_evaluator_is_not_wrapped():
    def evaluate(positions, cell):
        del positions, cell
        raise GeometryError("positions left the cell")

    with pytest.raises(GeometryError, match="positions left the cell") as caught:
        _oracle(evaluate).evaluate([[0.0, 0.0, 0.0]])
    assert caught.value.__cause__ is None
    assert not isinstance(caught.value, EngineEvaluationError)


def test_evaluator_force_shape_is_rejected():
    oracle = _oracle(_surface(1.25, np.zeros(3)))
    with pytest.raises(GeometryError, match=r"shape \(3,\); expected \(1, 3\)"):
        oracle.evaluate([[0.0, 0.0, 0.0]])


def test_missing_evaluator_is_an_engine_failure():
    with pytest.raises(EngineEvaluationError, match="oracle has no evaluator"):
        _oracle(None).evaluate([[0.0, 0.0, 0.0]])


def test_write_force_rejects_a_different_atom_count_without_touching_buffers():
    energy = np.array([3.0])
    forces = np.array([1.0, 1.0, 1.0])
    oracle = _oracle(_surface(-1.0, np.zeros((1, 3))))
    with pytest.raises(GeometryError, match="n_atoms is 3; this oracle has 1 atoms"):
        oracle.write_force(3, [0.0, 0.0, 0.0], [1], forces, energy)
    assert energy[0] == 3.0
    assert forces.tolist() == [1.0, 1.0, 1.0]
    assert oracle.last_failure is None


def test_calculator_requires_atoms():
    calculator = _oracle(_surface(1.0, np.zeros((1, 3)))).as_calculator()
    with pytest.raises(GeometryError, match="calculate requires atoms"):
        calculator.calculate()
    assert calculator.results == {}


def test_force_callback_rejects_a_bad_box_buffer():
    oracle = _oracle(_surface(-1.0, [[0.0, 0.0, 0.0]]))
    energy = np.zeros(1)
    forces = np.zeros(3)
    fortran = np.asfortranarray(np.eye(3))
    readonly = np.zeros(9)
    readonly.setflags(write=False)
    cases = (
        ([0.0] * 9, "box buffer must be a NumPy array"),
        (fortran, "box buffer must be C-contiguous row-major"),
        (np.zeros((3, 2)), r"shape \(3, 2\); expected \(9,\) or \(3, 3\)"),
        (readonly, "box buffer must be a writable floating-point array"),
    )
    assert not fortran.flags.c_contiguous
    assert not readonly.flags.writeable
    for box, message in cases:
        with pytest.raises(GeometryError, match=message):
            oracle.write_force(1, [[0.0, 0.0, 0.0]], [1], forces, energy, box=box)
        assert energy[0] == 0.0
        assert np.all(forces == 0.0)


def test_force_callback_accepts_a_row_major_cell_and_writes_host_units():
    cell = np.diag([4.0, 5.0, 6.0])
    seen = {}

    def evaluate(positions, received):
        seen["positions"] = np.array(positions, copy=True)
        seen["cell"] = np.array(received, copy=True)
        return -1.25, np.array([[0.1, -0.2, 0.3]])

    oracle = _oracle(evaluate, cell_A=cell, atomic_numbers=[8])
    box = np.array(cell, dtype=np.float64, order="C")
    box[0, 0] += 1e-9
    energy = np.zeros(1)
    forces = np.ones(3)
    variance = np.array([4.0])
    oracle.write_force(
        1,
        [[0.2, 0.0, 0.0]],
        [8],
        forces,
        energy,
        variance,
        box,
    )
    assert energy[0] == pytest.approx(-1.25)
    assert forces.tolist() == pytest.approx([0.1, -0.2, 0.3])
    assert variance[0] == 0.0
    np.testing.assert_allclose(box.reshape(-1), cell.reshape(-1))
    np.testing.assert_allclose(seen["cell"], cell)
    np.testing.assert_allclose(seen["positions"], [[0.2, 0.0, 0.0]])
    assert oracle.last_failure is None


def test_lammps_real_units_convert_to_eV_and_atom_ids_are_a_copy():
    forces = np.array([[1.0, -2.0, 0.5]])
    instance = _Lammps(thermo=4.0, gather=forces)
    reference = np.array([[1.5, -0.25, 0.5]])
    oracle = LammpsOracle.from_instance(
        instance,
        atom_ids=[7],
        atomic_numbers=[6],
        units="Real",
        reference_positions_A=reference,
    )
    ids = oracle.atom_ids
    assert ids.tolist() == [7]
    assert ids.dtype == np.int32
    ids[0] = 1
    assert oracle.atom_ids.tolist() == [7]
    np.testing.assert_allclose(oracle.reference_positions_A, reference)
    assert oracle.units == "real"
    assert oracle.cell_A is None
    np.testing.assert_allclose(
        oracle.container_A,
        [[10.0, 0.0, 0.0], [0.5, 12.0, 0.0], [-0.1, 0.25, 14.0]],
    )
    positions = np.array([[0.4, 0.0, 0.0]])
    evaluation = oracle.evaluate(positions)
    np.testing.assert_allclose(positions, [[0.4, 0.0, 0.0]])
    assert instance.scattered == [("x", 1)]
    assert instance.commands == ["run 0"]
    assert evaluation.energy_eV == pytest.approx(4.0 * KCAL_MOL_IN_EV)
    np.testing.assert_allclose(evaluation.forces_eV_per_A, forces * KCAL_MOL_IN_EV)
    np.testing.assert_allclose(evaluation.gradient_eV_per_A, -forces * KCAL_MOL_IN_EV)


def test_lammps_rejects_an_id_list_that_does_not_match_the_instance():
    instance = _Lammps(natoms=5)
    with pytest.raises(GeometryError, match="LAMMPS has 5 atoms; the id list has 3"):
        LammpsOracle.from_instance(
            instance,
            atom_ids=[1, 2, 3],
            atomic_numbers=[1, 1, 1],
            units="metal",
        )


def test_lammps_run_failure_stays_an_engine_error():
    instance = _Lammps(command_error=RuntimeError("lost atoms"))
    oracle = LammpsOracle.from_instance(
        instance,
        atom_ids=[4],
        atomic_numbers=[1],
        units="metal",
        reference_positions_A=[[0.0, 0.0, 0.0]],
    )
    with pytest.raises(
        EngineEvaluationError, match="LAMMPS run 0 failed: lost atoms"
    ) as caught:
        oracle.evaluate([[0.2, 0.0, 0.0]])
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert instance.commands == ["run 0"]
    assert instance.scattered == [("x", 1)]


def test_lammps_missing_thermo_energy_is_an_engine_error():
    instance = _Lammps(thermo=None, gather=np.zeros((1, 3)))
    oracle = LammpsOracle.from_instance(
        instance,
        atom_ids=[4],
        atomic_numbers=[1],
        units="metal",
        reference_positions_A=[[0.0, 0.0, 0.0]],
    )
    with pytest.raises(EngineEvaluationError, match="returned no value"):
        oracle.evaluate([[0.0, 0.0, 0.0]])


def test_lammps_missing_per_atom_data_is_an_engine_error():
    instance = _Lammps(gather=None)
    oracle = LammpsOracle.from_instance(
        instance,
        atom_ids=[4],
        atomic_numbers=[1],
        units="metal",
        reference_positions_A=[[0.0, 0.0, 0.0]],
    )
    with pytest.raises(EngineEvaluationError, match="no per-atom data"):
        oracle.evaluate([[0.0, 0.0, 0.0]])


def test_lammps_per_atom_payload_must_have_three_components():
    instance = _Lammps(gather=np.zeros(4))
    oracle = LammpsOracle.from_instance(
        instance,
        atom_ids=[4],
        atomic_numbers=[1],
        units="metal",
        reference_positions_A=[[0.0, 0.0, 0.0]],
    )
    with pytest.raises(EngineEvaluationError, match="returned 4 doubles; expected 3"):
        oracle.evaluate([[0.0, 0.0, 0.0]])


def test_lammps_requires_an_atom_id():
    with pytest.raises(GeometryError, match="at least one atom id"):
        LammpsOracle.from_instance(
            object(),
            atom_ids=[],
            atomic_numbers=[],
            units="metal",
        )


@pytest.mark.parametrize("atom_id", [0, -3, 2_147_483_648])
def test_lammps_ids_are_positive_and_fit_in_int32(atom_id):
    with pytest.raises(GeometryError, match="signed 32-bit"):
        LammpsOracle.from_instance(
            object(),
            atom_ids=[atom_id],
            atomic_numbers=[1],
            units="metal",
        )


def test_closing_a_borrowed_lammps_instance_leaves_it_open():
    instance = _Lammps()
    oracle = LammpsOracle(
        instance,
        atom_ids=[3],
        units="metal",
        container_A=np.eye(3),
        owns=False,
        atomic_numbers=[1],
        reference_positions_A=[[0.0, 0.0, 0.0]],
    )
    oracle.close()
    oracle.close()
    assert oracle.closed
    assert instance.closed == 0
    with pytest.raises(LifecycleError, match="oracle is closed"):
        oracle.evaluate([[0.0, 0.0, 0.0]])


def test_plumed_masses_must_match_the_atoms_and_be_finite():
    inner = _oracle(_surface(0.0, np.zeros((1, 3))))
    with pytest.raises(GeometryError, match="masses have length 2; expected 1"):
        PlumedBias(inner, object(), masses_amu=[1.0, 12.0])
    with pytest.raises(GeometryError, match="non-finite"):
        PlumedBias(inner, object(), masses_amu=[np.nan])
    assert not inner.closed


def test_plumed_input_rejects_bad_masses_charges_and_empty_actions():
    inner = _oracle(_surface(0.0, np.zeros((1, 3))))
    action = ["d: DISTANCE ATOMS=1,1"]
    with pytest.raises(GeometryError, match="masses have length 2; expected 1"):
        PlumedBias.from_input(
            inner,
            action,
            masses_amu=[1.0, 2.0],
            timestep_ps=0.001,
            kT_eV=0.025,
        )
    with pytest.raises(GeometryError, match="charges have length 2; expected 1"):
        PlumedBias.from_input(
            inner,
            action,
            masses_amu=[1.0],
            charges=[0.0, 1.0],
            timestep_ps=0.001,
            kT_eV=0.025,
        )
    with pytest.raises(GeometryError, match="no actions"):
        PlumedBias.from_input(
            inner,
            ["", "   ", "# comment only"],
            masses_amu=[1.0],
            timestep_ps=0.001,
            kT_eV=0.025,
        )


def test_plumed_kernel_rejects_a_charge_vector_of_the_wrong_length():
    with pytest.raises(GeometryError, match="charges have length 1; expected 2"):
        _CommandKernel(object(), charges=[0.2], n_atoms=2)


def test_closing_an_owned_inner_oracle_closes_it():
    inner = _oracle(_surface(0.5, [[0.0, 0.0, 1.0]]))
    bias = PlumedBias(inner, object(), masses_amu=[1.0], owns_inner=True)
    assert bias.step == 0
    bias.close()
    bias.close()
    assert bias.closed
    assert inner.closed
    with pytest.raises(LifecycleError, match="oracle is closed"):
        inner.evaluate([[0.0, 0.0, 0.0]])


def test_wheel_smoke_rejects_a_run_that_made_no_oracle_calls(core, monkeypatch):
    import gpridge.wheel_smoke as smoke

    script = {"calls": 0, "energy": -20.0, "zero": 0.0, "reason": "start"}
    monkeypatch.setattr(smoke, "AtomicDimer", _dimer_type(script))
    with pytest.raises(RuntimeError, match=r"no oracle calls \(start\)"):
        smoke.run()
    assert script["dimer"].executed
    assert script["dimer"].max_calls == 16


def test_wheel_smoke_rejects_an_energy_that_is_not_on_the_surface(core, monkeypatch):
    import gpridge.wheel_smoke as smoke

    script = {"calls": 3, "energy": 0.25, "zero": 0.0, "reason": "flat"}
    monkeypatch.setattr(smoke, "AtomicDimer", _dimer_type(script))
    with pytest.raises(
        RuntimeError, match=r"energy 0.25 is not a surface value \(flat\)"
    ):
        smoke.run()

    script.update(energy=float("nan"), reason="overflow")
    with pytest.raises(
        RuntimeError, match=r"energy nan is not a surface value \(overflow\)"
    ):
        smoke.run()


def test_wheel_smoke_main_prints_one_summary_line(core, monkeypatch, capsys):
    import gpridge
    import gpridge.wheel_smoke as smoke

    monkeypatch.setattr(smoke, "run", lambda: (4, -42.5, "converged"))
    smoke.main()
    assert capsys.readouterr().out == (
        f"gpridge {gpridge.__version__}: "
        "Muller-Brown GP-dimer calls=4 energy=-42.5 stop=converged\n"
    )


def test_wheel_smoke_module_entry_point_prints_the_summary(core, monkeypatch, capsys):
    import gpridge
    import gpridge.wheel_smoke as smoke

    script = {"calls": 4, "energy": -146.0, "zero": 0.0, "reason": "curvature"}
    monkeypatch.setattr(core, "AtomicDimer", _dimer_type(script))
    code = compile(
        Path(smoke.__file__).read_text(encoding="utf-8"),
        smoke.__file__,
        "exec",
    )
    exec(code, {"__name__": "__main__", "__file__": smoke.__file__})
    assert capsys.readouterr().out == (
        f"gpridge {gpridge.__version__}: "
        "Muller-Brown GP-dimer calls=4 energy=-146 stop=curvature\n"
    )
    assert script["dimer"].max_calls == 16


def test_local_band_rejects_inconsistent_endpoints(core):
    del core
    from gpridge.neb._local import GPLocalBand

    reactant = _atoms()
    with pytest.raises(ValueError, match="different atom counts"):
        GPLocalBand(reactant, _atoms((1,)), object(), **_LIMITS)
    with pytest.raises(ValueError, match="order their atoms differently"):
        GPLocalBand(reactant, _atoms((8, 1)), object(), **_LIMITS)
    with pytest.raises(ValueError, match="different cells"):
        GPLocalBand(
            reactant,
            _atoms(cell=np.diag([8.0, 9.0, 12.0])),
            object(),
            **_LIMITS,
        )
    with pytest.raises(ValueError, match="linear, idpp or sidpp"):
        GPLocalBand(reactant, _atoms(), object(), initial="cubic", **_LIMITS)
    limits = dict(_LIMITS)
    limits["n_images"] = 0
    with pytest.raises(ValueError, match="n_images must be at least 1"):
        GPLocalBand(reactant, _atoms(), object(), **limits)
    frozen = _freeze([0, 1])
    with pytest.raises(ValueError, match="every atom is fixed"):
        GPLocalBand(
            _atoms(constraints=[frozen]),
            _atoms(constraints=[frozen]),
            object(),
            **_LIMITS,
        )
    flags = np.ones(4, dtype=bool)
    with pytest.raises(ValueError, match="pbc has three flags"):
        GPLocalBand(
            _atoms(pbc=flags),
            _atoms(pbc=flags),
            object(),
            n_images=1,
            spring_constant=1.0,
            climb=False,
            max_move=0.2,
            seed=1,
            verbose=False,
        )


def test_local_band_config_rejects_an_unknown_norm_and_field(core):
    del core
    from gpridge.neb._local import GPLocalBand

    band, _positions = _open_band(GPLocalBand)
    with pytest.raises(
        ValueError, match="norm must be one of l2, linf, max_force_on_atom"
    ):
        band.config(0.05, 4, "frobenius")
    unknown, _positions = _open_band(GPLocalBand, definitely_not_a_gpneb_field=True)
    with pytest.raises(AttributeError, match="definitely_not_a_gpneb_field"):
        unknown.config(0.05, 4, None)


def test_local_band_repr_reports_the_unrelaxed_partition(core):
    del core
    from gpridge.neb._local import GPLocalBand

    band, _positions = _open_band(GPLocalBand)
    assert not band.periodic
    assert repr(band) == ("GPLocalBand(moving=1, fixed=1, n_images=2, converged=False)")


def test_local_band_run_fills_omitted_limits_from_the_shared_defaults(
    core, monkeypatch
):
    from gpridge.neb._local import GPLocalBand

    defaults = core.periodic_band_defaults()
    band, reactant_pos = _open_band(GPLocalBand)
    seen = {}

    def fake_gp_neb(oracle, initial, final, n_images, config):
        del oracle, final
        seen["fmax"] = float(config.conv_tol)
        seen["steps"] = int(config.max_outer_iter)
        seen["n_images"] = int(n_images)
        seen["moving"] = int(np.asarray(initial).size)
        return _SolvedBand(n_images)

    monkeypatch.setattr(core, "gp_neb", fake_gp_neb)
    assert band.run() is True
    assert seen["fmax"] == pytest.approx(float(defaults.fmax))
    assert seen["steps"] == int(defaults.steps)
    assert seen["n_images"] == 2
    assert seen["moving"] == 3
    assert band.converged
    assert band.oracle_calls == 5
    assert band.index == 1
    assert band.barrier == pytest.approx(0.3)
    assert band.max_energy_image == 1
    np.testing.assert_allclose(band.energies, [0.0, 0.3, 0.1, 0.0])
    assert len(band.images) == 4
    np.testing.assert_allclose(band.images[3].get_positions()[0], reactant_pos[0])
    np.testing.assert_allclose(band.images[3].get_positions()[1], [0.8, 0.0, 0.0])


def test_search_local_rejects_a_non_positive_image_count(core):
    del core
    from gpridge.neb._local import search_local

    with pytest.raises(ValueError, match="n_images must be at least 1"):
        search_local(
            _rejecting_oracle,
            np.zeros(3),
            np.array([1.0, 0.0, 0.0]),
            n_images=0,
        )


def test_search_periodic_rejects_bad_endpoints_and_image_counts(core):
    del core
    from gpridge.neb._local import search_periodic

    with pytest.raises(ValueError, match="non-empty and the same length"):
        search_periodic(_rejecting_oracle, np.zeros(0), np.zeros(0), n_images=2)
    with pytest.raises(ValueError, match="non-empty and the same length"):
        search_periodic(_rejecting_oracle, np.zeros(3), np.zeros(6), n_images=2)
    with pytest.raises(ValueError, match="n_images must be at least 1"):
        search_periodic(_rejecting_oracle, np.zeros(3), np.ones(3), n_images=0)


def test_a_missing_observation_table_keeps_the_explicit_rows(core):
    del core
    from gpridge._api import _seed_observations

    base = SimpleNamespace(tag="explicit")

    class Fitted:
        n_observations = 2

        def to_observation(self):
            return None

    # A fitted model that yields no table is an empty side.
    assert _seed_observations(base, Fitted(), None) is base
    empty = SimpleNamespace(R=np.zeros((0, 6)))
    assert _seed_observations(base, None, empty) is base


def test_dimer_without_a_model_does_not_load_a_kernel(core, tmp_path):
    del core
    from gpridge._api import install_dimer_kernel

    missing = tmp_path / "gp-state.npz"

    class Dimer:
        def get_gpr_model(self):
            return None

        def preserve_seed_kernel(self):
            raise AssertionError("seed kernel preserved")

    install_dimer_kernel(Dimer(), missing)
    assert not missing.exists()


def test_unrelated_kernel_error_is_not_swallowed(core, monkeypatch, tmp_path):
    from gpridge._api import install_dimer_kernel

    def fail(model, path):
        del model, path
        raise InternalError("factorization failed")

    monkeypatch.setattr(core, "apply_saved_gp_state", fail)

    class Dimer:
        def get_gpr_model(self):
            return object()

        def preserve_seed_kernel(self):
            raise AssertionError("seed kernel preserved")

    with pytest.raises(InternalError, match="factorization failed"):
        install_dimer_kernel(Dimer(), tmp_path / "gp-state.npz")
