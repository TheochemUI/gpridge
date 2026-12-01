# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Oracle adapters: units, atom order, gradient sign, fixed atoms, lifecycle."""

from __future__ import annotations

import ast
import builtins
import ctypes
import inspect
import io
import math
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from gpridge.integrations import (
    EV_IN_KJ_PER_MOL,
    KCAL_MOL_IN_EV,
    KJ_MOL_IN_EV,
    NM_IN_ANGSTROM,
    ASEOracle,
    CELL_MATCH_A,
    EngineEvaluationError,
    GeometryError,
    GromacsQuantityOracle,
    LammpsOracle,
    LifecycleError,
    OpenMMOracle,
    Oracle,
    PlumedBias,
    UnsupportedUnits,
)
from gpridge.integrations.examples.harmonic_oracle import build_oracle, main
from gpridge.integrations.geometry import cell_from_lammps_box, cells_match
from gpridge.integrations.units import (
    energy_to_eV,
    forces_to_eV_per_A,
    positions_to_A,
)
import gpridge.integrations.ase_oracle as ase_oracle
import gpridge.integrations.gromacs_quantities as gromacs_quantities
import gpridge.integrations.lammps_oracle as lammps_oracle
import gpridge.integrations.openmm_oracle as openmm_oracle
import gpridge.integrations.plumed_bias as plumed_bias


def _imported_names(tree) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _top_level_imports(module) -> set[str]:
    tree = ast.parse(inspect.getsource(module))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _imported_modules(module) -> set[str]:
    return _imported_names(ast.parse(inspect.getsource(module)))


class UnitsTest(unittest.TestCase):
    def test_factors_follow_the_definitions(self):
        electron = 1.602176634e-19
        avogadro = 6.02214076e23
        self.assertEqual(EV_IN_KJ_PER_MOL, avogadro * electron / 1000.0)
        self.assertEqual(KJ_MOL_IN_EV * EV_IN_KJ_PER_MOL, 1.0)
        self.assertEqual(KCAL_MOL_IN_EV, 4184.0 / (avogadro * electron))
        self.assertEqual(NM_IN_ANGSTROM, 10.0)

    def test_metal_is_identity_and_real_does_not_rescale_length(self):
        self.assertEqual(energy_to_eV(2.0, "metal"), 2.0)
        self.assertEqual(energy_to_eV(2.0, "real"), 2.0 * KCAL_MOL_IN_EV)
        forces = forces_to_eV_per_A([[2.0, 0.0, 0.0]], "real")
        self.assertEqual(forces[0, 0], 2.0 * KCAL_MOL_IN_EV)
        positions = positions_to_A([[1.5, 0.0, 0.0]], "real")
        self.assertEqual(positions[0, 0], 1.5)

    def test_kj_nm_scales_force_by_energy_and_ten_angstrom(self):
        self.assertEqual(energy_to_eV(EV_IN_KJ_PER_MOL, "openmm"), 1.0)
        self.assertEqual(energy_to_eV(EV_IN_KJ_PER_MOL, "gromacs"), 1.0)
        forces = forces_to_eV_per_A([[10.0, 0.0, 0.0]], "kj_nm")
        self.assertEqual(forces[0, 0], KJ_MOL_IN_EV)
        positions = positions_to_A([[1.0, 0.0, 0.0]], "kj_nm")
        self.assertEqual(positions[0, 0], 10.0)

    def test_unknown_unit_system_is_rejected(self):
        with self.assertRaises(UnsupportedUnits):
            energy_to_eV(1.0, "lj")


class GeometryTest(unittest.TestCase):
    def test_lammps_triclinic_rows(self):
        cell = cell_from_lammps_box((0.0, 0.0, 0.0), (10.0, 8.0, 6.0), 1.0, 2.0, 3.0)
        expected = np.array(
            [[10.0, 0.0, 0.0], [1.0, 8.0, 0.0], [3.0, 2.0, 6.0]], dtype=np.float64
        )
        self.assertTrue(np.array_equal(cell, expected))

    def test_cell_match_tolerance_is_one_em8_angstrom(self):
        self.assertEqual(CELL_MATCH_A, 1e-8)
        base = np.eye(3)
        self.assertTrue(cells_match(base, base + 1e-9))
        self.assertFalse(cells_match(base, base + 1e-7))
        self.assertTrue(cells_match(None, None))
        self.assertFalse(cells_match(base, None))


class OracleContractTest(unittest.TestCase):
    def test_harmonic_example_matches_the_analytic_spring(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            status = main()
        self.assertEqual(status, 0)
        self.assertEqual(
            buffer.getvalue().splitlines(),
            [
                "energy_eV=0.0625",
                "gradient_atom0_eV_per_Angstrom=0.0 0.0 0.0",
                "gradient_atom1_eV_per_Angstrom=0.5 0.0 0.0",
            ],
        )
        evaluation = build_oracle().evaluate([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]])
        self.assertEqual(evaluation.energy_eV, 0.0625)
        self.assertEqual(evaluation.gradient_eV_per_A[1, 0], 0.5)
        self.assertEqual(evaluation.forces_eV_per_A[1, 0], -0.5)
        self.assertEqual(evaluation.gradient_eV_per_A[0, 0], 0.0)

    def test_flat_layout_and_column_layout(self):
        oracle = build_oracle()
        energy, gradient = oracle.as_neb_oracle()([0.0, 0.0, 0.0, 1.25, 0.0, 0.0])
        self.assertEqual(energy, 0.0625)
        self.assertEqual(gradient.shape, (6,))
        self.assertEqual(gradient[3], 0.5)
        with self.assertRaises(GeometryError):
            oracle.evaluate(np.array([[0.0, 1.25], [0.0, 0.0], [0.0, 0.0]]))

    def test_write_oracle_matches_the_harmonic_energy_and_gradient(self):
        oracle = build_oracle()
        positions = oracle.reference_positions_A.reshape(-1)
        energy = np.full(1, np.nan)
        gradient = np.full(6, np.nan)
        oracle.write_oracle(6, positions, energy, gradient)
        np.testing.assert_array_equal(energy, [0.0625])
        np.testing.assert_array_equal(gradient, [0.0, 0.0, 0.0, 0.5, 0.0, 0.0])
        self.assertIsNone(oracle.last_failure)

        read_only = gradient.copy()
        read_only.flags.writeable = False
        for buffer, message in (
            (np.zeros((2, 1)), "shape"),
            (np.zeros(6, dtype=np.int32), "floating-point"),
            (read_only, "not writable"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(GeometryError, message):
                    oracle.write_oracle(6, positions, energy, buffer)
                np.testing.assert_array_equal(energy, [0.0625])
        with self.assertRaisesRegex(GeometryError, "n_coords is 3"):
            oracle.write_oracle(3, positions, energy, gradient)

    def test_inconsistent_geometry_is_rejected_before_an_engine_call(self):
        valid = {
            "atomic_numbers": (1,),
            "reference_positions_A": [[0.0, 0.0, 0.0]],
        }
        cases = [
            ({"reference_positions_A": [1.0, 2.0]}, r"expected \(N, 3\)"),
            ({"atomic_numbers": (1, 1)}, "atomic_numbers"),
            ({"atomic_numbers": (0,)}, "positive integers"),
            ({"fixed": np.ones(3, dtype=bool)}, "fixed"),
            ({"fixed": (1,)}, "outside 0..0"),
            ({"cell_A": np.full((3, 3), np.nan)}, "non-finite"),
            ({"pbc": (True,)}, "pbc has three flags"),
            ({"pbc": (True, False, False)}, "periodic flags require a cell"),
        ]
        for overrides, message in cases:
            with self.subTest(options=overrides):
                with self.assertRaisesRegex(GeometryError, message):
                    Oracle(None, **(valid | overrides))

    def test_fixed_atom_is_restored_and_caller_buffer_is_kept(self):
        seen = {}

        def evaluator(positions, cell):
            seen["positions"] = np.array(positions, copy=True)
            return 0.0, np.ones((2, 3), dtype=np.float64)

        oracle = Oracle(
            evaluator,
            atomic_numbers=(1, 1),
            reference_positions_A=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            fixed=(0,),
        )
        incoming = np.array([[5.0, 6.0, 7.0], [1.5, 0.25, -0.5]], dtype=np.float64)
        original = incoming.copy()
        evaluation = oracle.evaluate(incoming)
        self.assertTrue(np.array_equal(incoming, original))
        self.assertTrue(np.array_equal(seen["positions"][0], [0.0, 0.0, 0.0]))
        self.assertTrue(np.array_equal(seen["positions"][1], [1.5, 0.25, -0.5]))
        self.assertTrue(np.array_equal(evaluation.forces_eV_per_A[0], [0.0, 0.0, 0.0]))
        self.assertTrue(np.array_equal(evaluation.forces_eV_per_A[1], [1.0, 1.0, 1.0]))

    def test_non_finite_energy_is_returned_and_an_exception_stays_open(self):
        def evaluator(positions, cell):
            if positions[1, 0] < 0.0:
                raise RuntimeError("scf stopped")
            return math.nan, np.zeros((2, 3))

        oracle = Oracle(
            evaluator,
            atomic_numbers=(1, 1),
            reference_positions_A=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            fixed=(0,),
        )
        quiet = oracle.evaluate([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertTrue(math.isnan(quiet.energy_eV))
        with self.assertRaises(EngineEvaluationError):
            oracle.evaluate([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        self.assertFalse(oracle.closed)
        energy = np.zeros(1)
        gradient = np.zeros(6)
        oracle.write_oracle(6, [0.0, 0.0, 0.0, -1.0, 0.0, 0.0], energy, gradient)
        self.assertTrue(math.isnan(energy[0]))
        self.assertTrue(np.all(np.isnan(gradient)))
        self.assertIn("scf stopped", oracle.last_failure)

    def test_write_force_sign_variance_and_box(self):
        cell = np.diag([10.0, 12.0, 14.0])
        oracle = Oracle(
            lambda positions, stored: (1.5, np.array([[0.25, 0.0, 0.0]])),
            atomic_numbers=(8,),
            reference_positions_A=[[0.0, 0.0, 0.0]],
            cell_A=cell,
        )
        energy = np.zeros(1)
        forces = np.zeros(3)
        variance = np.ones(1)
        box = np.array(cell, dtype=np.float64).reshape(9).copy()
        oracle.write_force(1, [0.0, 0.0, 0.0], [8], forces, energy, variance, box)
        self.assertEqual(energy[0], 1.5)
        self.assertEqual(forces[0], 0.25)
        self.assertEqual(variance[0], 0.0)
        self.assertTrue(np.array_equal(box, cell.reshape(9)))
        sentinel = np.full(9, 3.0)
        oracle.write_force(1, [0.0, 0.0, 0.0], [8], forces, energy, variance, sentinel)
        self.assertTrue(math.isnan(energy[0]))
        self.assertTrue(np.array_equal(sentinel, np.full(9, 3.0)))
        with self.assertRaises(GeometryError):
            oracle.write_force(
                1, [0.0, 0.0, 0.0], [8], [0.0, 0.0, 0.0], energy, None, None
            )

    def test_isolated_oracle_rejects_a_box_without_writing_it(self):
        oracle = build_oracle()
        energy = np.zeros(1)
        forces = np.zeros(6)
        box = np.arange(9, dtype=np.float64)
        original = box.copy()
        oracle.write_force(
            2, oracle.reference_positions_A, [1, 1], forces, energy, None, box
        )
        self.assertTrue(math.isnan(energy[0]))
        self.assertTrue(np.array_equal(box, original))

    def test_force_callback_uses_stored_periodic_cell_without_a_box_buffer(self):
        cell = np.diag([10.0, 12.0, 14.0])

        def evaluator(positions, stored_cell):
            np.testing.assert_array_equal(stored_cell, cell)
            return 1.5, np.array([[0.25, 0.0, 0.0]])

        oracle = Oracle(
            evaluator,
            atomic_numbers=(8,),
            reference_positions_A=[0.0, 0.0, 0.0],
            cell_A=cell,
            pbc=(True, True, True),
        )
        energy, forces, variance = np.full(1, np.nan), np.full(3, np.nan), np.ones(1)
        oracle.write_force(
            1, oracle.reference_positions_A, [8], forces, energy, variance
        )
        np.testing.assert_array_equal(energy, [1.5])
        np.testing.assert_array_equal(forces, [0.25, 0.0, 0.0])
        np.testing.assert_array_equal(variance, [0.0])
        self.assertIsNone(oracle.last_failure)

    def test_atomic_numbers_and_lifecycle(self):
        oracle = build_oracle()
        with self.assertRaises(GeometryError):
            oracle.evaluate(oracle.reference_positions_A, atomic_numbers=(1, 2))
        with oracle:
            oracle.evaluate(oracle.reference_positions_A)
        self.assertTrue(oracle.closed)
        oracle.close()
        with self.assertRaises(LifecycleError):
            oracle.evaluate(oracle.reference_positions_A)
        with self.assertRaises(LifecycleError):
            with oracle:
                pass

    def test_calculator_evaluates_once_per_geometry(self):
        calls = {"n": 0}

        def evaluator(positions, cell):
            calls["n"] += 1
            return 0.0625, np.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]])

        oracle = Oracle(
            evaluator,
            atomic_numbers=(1, 1),
            reference_positions_A=[[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]],
            fixed=(0,),
        )
        atoms = _Atoms([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]], (1, 1))
        calculator = oracle.as_calculator()
        self.assertEqual(calculator.get_potential_energy(atoms), 0.0625)
        self.assertEqual(calculator.get_forces(atoms)[1, 0], -0.5)
        self.assertEqual(calls["n"], 1)
        atoms.set_positions([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        calculator.get_forces(atoms)
        self.assertEqual(calls["n"], 2)

    def test_cell_argument_uses_the_stated_tolerance(self):
        cell = np.eye(3) * 10.0
        oracle = Oracle(
            lambda positions, stored: (0.0, np.zeros((1, 3))),
            atomic_numbers=(1,),
            reference_positions_A=[[0.0, 0.0, 0.0]],
            cell_A=cell,
        )
        oracle.evaluate([[0.0, 0.0, 0.0]], cell=cell + 1e-9)
        with self.assertRaises(GeometryError):
            oracle.evaluate([[0.0, 0.0, 0.0]], cell=cell + 1e-7)
        with self.assertRaises(GeometryError):
            Oracle(
                lambda positions, stored: (0.0, np.zeros((1, 3))),
                atomic_numbers=(1,),
                reference_positions_A=[[0.0, 0.0, 0.0]],
                cell_A=np.zeros((3, 3)),
            )


class OracleIsolationTest(unittest.TestCase):
    def test_ase_template_keeps_the_species_at_construction(self):
        atoms = _Atoms([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], (1, 1))

        class Calculator:
            def get_potential_energy(self, image):
                return float(image.get_atomic_numbers().sum())

            def get_forces(self, image):
                return np.zeros((len(image), 3))

        oracle = ASEOracle.from_calculator(atoms, Calculator())
        atoms.numbers[0] = 79
        self.assertEqual(oracle.evaluate(atoms.get_positions()).energy_eV, 2.0)
        self.assertEqual(atoms.numbers[0], 79)

    def test_calculator_rejects_a_changed_periodic_axis_on_a_cache_hit(self):
        atoms = _Atoms(
            [[0.0, 0.0, 0.0]], (1,), cell=np.eye(3), pbc=(True, False, False)
        )
        oracle = Oracle(
            lambda positions, cell: (1.0, np.zeros((1, 3))),
            atomic_numbers=(1,),
            reference_positions_A=atoms.get_positions(),
            cell_A=np.eye(3),
            pbc=(True, False, False),
        )
        calculator = oracle.as_calculator()
        self.assertEqual(calculator.get_potential_energy(atoms), 1.0)
        atoms.pbc[:] = (False, True, False)
        with self.assertRaises(GeometryError):
            calculator.get_potential_energy(atoms)

    def test_calculator_cannot_use_a_closed_oracle_on_a_cache_hit(self):
        oracle = build_oracle()
        atoms = _Atoms(oracle.reference_positions_A, (1, 1))
        calculator = oracle.as_calculator()
        calculator.get_forces(atoms)
        oracle.close()
        with self.assertRaises(LifecycleError):
            calculator.get_forces(atoms)


class ASEOracleTest(unittest.TestCase):
    def test_ase_negative_atom_index_fixes_the_same_atom_as_a_mask(self):
        from ase import Atoms
        from ase.calculators.emt import EMT
        from ase.constraints import FixAtoms

        atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.3, 0, 0]])
        moved = np.array([[0.0, 0.1, 0.0], [2.3, 1.0, 0.0]])
        atoms.set_constraint(FixAtoms(indices=[-1]))
        indexed = ASEOracle.from_calculator(atoms, EMT()).evaluate(moved)
        atoms.set_constraint(FixAtoms(mask=[False, True]))
        masked = ASEOracle.from_calculator(atoms, EMT()).evaluate(moved)

        self.assertEqual(indexed.energy_eV, masked.energy_eV)
        np.testing.assert_array_equal(indexed.forces_eV_per_A, masked.forces_eV_per_A)
        np.testing.assert_array_equal(indexed.forces_eV_per_A[1], [0, 0, 0])
        self.assertGreater(np.linalg.norm(indexed.forces_eV_per_A[0]), 0.0)

        for invalid in (-3, 2):
            with (
                self.subTest(index=invalid),
                self.assertRaisesRegex(GeometryError, "FixAtoms index is outside"),
            ):
                atoms.set_constraint(FixAtoms(indices=[invalid]))
                ASEOracle.from_calculator(atoms, EMT())

    def test_fixatoms_zero_the_reported_force_and_the_template_is_copied(self):
        class FixAtoms:
            def __init__(self, indices):
                self._indices = list(indices)

            def get_indices(self):
                return self._indices

        class SubFreeze(FixAtoms):
            pass

        class FixCartesian:
            def get_indices(self):
                return [0]

        atoms = _Atoms(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            (1, 1),
            constraints=[SubFreeze([0])],
        )
        original = atoms.get_positions().copy()

        class Calculator:
            def __init__(self):
                self.seen = None

            def get_potential_energy(self, image):
                self.seen = np.array(image.get_positions(), copy=True)
                return 3.0

            def get_forces(self, image):
                return np.array([[9.0, 0.0, 0.0], [0.0, 4.0, 0.0]])

        calculator = Calculator()
        oracle = ASEOracle.from_calculator(atoms, calculator)
        moved = np.array([[8.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
        evaluation = oracle.evaluate(moved)
        self.assertTrue(np.array_equal(atoms.get_positions(), original))
        self.assertTrue(np.array_equal(calculator.seen[0], [0.0, 0.0, 0.0]))
        self.assertTrue(np.array_equal(calculator.seen[1], [1.0, 2.0, 0.0]))
        self.assertEqual(evaluation.energy_eV, 3.0)
        self.assertEqual(evaluation.forces_eV_per_A[0, 0], 0.0)
        self.assertEqual(evaluation.forces_eV_per_A[1, 1], 4.0)
        with self.assertRaises(GeometryError):
            ASEOracle.from_calculator(
                _Atoms(
                    [[0.0, 0.0, 0.0]],
                    (1,),
                    constraints=[FixCartesian()],
                ),
                calculator,
            )


class LammpsOracleTest(unittest.TestCase):
    def test_subset_order_units_fixed_atoms_and_run_0(self):
        instance = _FakeLammps(
            natoms=2,
            positions={2: np.array([0.0, 0.0, 0.0]), 1: np.array([2.0, 0.0, 0.0])},
            forces={2: np.array([0.0, 0.0, 0.0]), 1: np.array([2.0, 0.0, 0.0])},
            energy=2.0,
            periodicity=(1, 1, 0),
        )
        oracle = LammpsOracle.from_instance(
            instance,
            atom_ids=(2, 1),
            atomic_numbers=(6, 6),
            units="real",
            fixed=(0,),
            owns=True,
        )
        self.assertEqual(oracle.units, "real")
        self.assertEqual(list(oracle.pbc), [True, True, False])
        expected_cell = np.array([[10.0, 0.0, 0.0], [1.0, 8.0, 0.0], [3.0, 2.0, 6.0]])
        self.assertTrue(np.array_equal(oracle.cell_A, expected_cell))
        instance.log.clear()
        incoming = np.array([[9.0, 9.0, 9.0], [3.0, 0.0, 0.0]])
        evaluation = oracle.evaluate(incoming)
        self.assertEqual(instance.log, ["scatter", "run 0", "gather:f", "thermo:pe"])
        self.assertEqual(instance.scatter_dtype, (1, 3))
        self.assertEqual(instance.last_ids, [2, 1])
        self.assertTrue(np.array_equal(instance.positions[2], [0.0, 0.0, 0.0]))
        self.assertTrue(np.array_equal(instance.positions[1], [3.0, 0.0, 0.0]))
        self.assertEqual(evaluation.energy_eV, 2.0 * KCAL_MOL_IN_EV)
        self.assertEqual(evaluation.forces_eV_per_A[1, 0], 2.0 * KCAL_MOL_IN_EV)
        self.assertEqual(evaluation.forces_eV_per_A[0, 0], 0.0)
        oracle.close()
        oracle.close()
        self.assertEqual(instance.closed, 1)

    def test_nonperiodic_box_is_not_the_oracle_cell(self):
        instance = _FakeLammps(
            natoms=1,
            positions={1: np.array([1.0, 2.0, 3.0])},
            forces={1: np.zeros(3)},
            energy=0.0,
            periodicity=(0, 0, 0),
        )
        oracle = LammpsOracle.from_instance(
            instance,
            atom_ids=(1,),
            atomic_numbers=(1,),
            units="metal",
        )
        self.assertIsNone(oracle.cell_A)
        self.assertEqual(oracle.container_A[0, 0], 10.0)
        self.assertFalse(bool(np.any(oracle.pbc)))

    def test_rejected_ids_and_unit_styles(self):
        instance = _FakeLammps(
            natoms=1,
            positions={1: np.zeros(3)},
            forces={1: np.zeros(3)},
            energy=0.0,
            periodicity=(0, 0, 0),
        )
        with self.assertRaises(GeometryError):
            LammpsOracle.from_instance(
                instance, atom_ids=(1, 1), atomic_numbers=(1, 1), units="metal"
            )
        with self.assertRaises(UnsupportedUnits):
            LammpsOracle.from_instance(
                instance, atom_ids=(1,), atomic_numbers=(1,), units="lj"
            )
        with self.assertRaises(GeometryError):
            LammpsOracle.from_instance(
                instance, atom_ids=(1,), atomic_numbers=(1,), units="gromacs"
            )


class OpenMMOracleTest(unittest.TestCase):
    def test_context_conversion_massless_particles_and_no_step(self):
        context = _FakeContext(periodic=True)
        oracle = OpenMMOracle.from_context(
            context,
            (8, 1),
            fixed=(1,),
            unit_module=_FakeUnits(),
        )
        self.assertEqual(list(oracle.fixed), [True, True])
        self.assertTrue(
            np.array_equal(oracle.reference_positions_A[0], [10.0, 0.0, 0.0])
        )
        self.assertTrue(np.array_equal(oracle.cell_A, np.diag([20.0, 30.0, 40.0])))
        evaluation = oracle.evaluate([[40.0, 0.0, 0.0], [25.0, 0.0, 0.0]])
        self.assertEqual(evaluation.energy_eV, 1.0)
        self.assertEqual(evaluation.forces_eV_per_A[1, 0], 0.0)
        sent = context.positions.value
        self.assertTrue(np.array_equal(sent[0], [1.0, 0.0, 0.0]))
        self.assertTrue(np.array_equal(sent[1], [2.0, 0.0, 0.0]))
        self.assertNotIn("step", [name for name, _kwargs in context.calls])
        energy_calls = [kwargs for name, kwargs in context.calls if name == "getState"]
        self.assertIn({"energy": True, "forces": True}, energy_calls)
        self.assertTrue(all("getEnergy" not in kwargs for kwargs in energy_calls))

    def test_nonperiodic_context_has_no_cell(self):
        oracle = OpenMMOracle.from_context(
            _FakeContext(periodic=False),
            (1,),
            unit_module=_FakeUnits(),
        )
        self.assertIsNone(oracle.cell_A)
        self.assertEqual(oracle.n_atoms, 1)

    def test_missing_openmm_import_raises(self):
        real_import = builtins.__import__

        def guarded(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "openmm.unit" or name == "openmm":
                raise ImportError("openmm is not installed")
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch("builtins.__import__", side_effect=guarded):
            with self.assertRaises(ImportError):
                OpenMMOracle.from_context(object(), (1,))


class GromacsQuantityTest(unittest.TestCase):
    def test_callable_sees_nanometres_and_fixed_atoms(self):
        seen = {}

        def evaluate(positions_nm, cell_nm):
            seen["positions"] = np.array(positions_nm, copy=True)
            seen["cell"] = None if cell_nm is None else np.array(cell_nm, copy=True)
            return EV_IN_KJ_PER_MOL, np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])

        cell = np.diag([20.0, 20.0, 20.0])
        oracle = GromacsQuantityOracle(
            evaluate,
            atomic_numbers=(1, 1),
            reference_positions_A=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            fixed=(0,),
            cell_A=cell,
        )
        incoming = np.array([[4.0, 0.0, 0.0], [12.0, 0.0, 0.0]])
        evaluation = oracle.evaluate(incoming)
        self.assertTrue(np.array_equal(seen["positions"][0], [0.0, 0.0, 0.0]))
        self.assertTrue(np.array_equal(seen["positions"][1], [1.2, 0.0, 0.0]))
        self.assertTrue(np.array_equal(seen["cell"], cell / 10.0))
        self.assertEqual(evaluation.energy_eV, 1.0)
        self.assertEqual(evaluation.forces_eV_per_A[1, 0], KJ_MOL_IN_EV)
        self.assertEqual(evaluation.gradient_eV_per_A[1, 0], -KJ_MOL_IN_EV)
        self.assertEqual(evaluation.forces_eV_per_A[0, 0], 0.0)


class PlumedBiasTest(unittest.TestCase):
    def test_bias_is_added_and_fixed_components_stay_zero(self):
        def physical(positions, cell):
            return 1.5, np.array([[3.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])

        inner = Oracle(
            physical,
            atomic_numbers=(1, 1),
            reference_positions_A=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            fixed=(0,),
            cell_A=np.diag([10.0, 10.0, 10.0]),
        )
        module = _FakePlumedModule(
            bias=0.25,
            forces=np.array([[4.0, 0.0, 0.0], [-0.5, 0.0, 0.0]]),
        )
        bias = PlumedBias.from_input(
            inner,
            ["# comment", "RESTRAINT ARG=d AT=1.0 KAPPA=1.0"],
            masses_amu=(1.0, 2.0),
            charges=(0.1, -0.1),
            timestep_ps=0.0,
            kT_eV=0.0,
            logfile="bias.log",
            plumed_module=module,
        )
        evaluation = bias.evaluate(inner.reference_positions_A)
        self.assertEqual(evaluation.energy_eV, 1.75)
        self.assertEqual(evaluation.forces_eV_per_A[0, 0], 0.0)
        self.assertEqual(evaluation.forces_eV_per_A[1, 0], -1.5)
        self.assertEqual(evaluation.gradient_eV_per_A[1, 0], 1.5)
        names = [name for name, _value in module.kernel.calls]
        self.assertEqual(
            names,
            [
                "setMDEnergyUnits",
                "setMDLengthUnits",
                "setMDTimeUnits",
                "setMDChargeUnits",
                "setMDMassUnits",
                "setNatoms",
                "setMDEngine",
                "setLogFile",
                "setTimestep",
                "setRestart",
                "setKbT",
                "init",
                "readInputLine",
                "setStep",
                "setBox",
                "setPositions",
                "setEnergy",
                "setMasses",
                "setCharges",
                "setForces",
                "setVirial",
                "prepareCalc",
                "performCalc",
                "getBias",
            ],
        )
        values = dict(module.kernel.calls)
        self.assertEqual(values["setMDEnergyUnits"], EV_IN_KJ_PER_MOL)
        self.assertEqual(values["setMDLengthUnits"], 1.0 / NM_IN_ANGSTROM)
        self.assertEqual(values["setMDTimeUnits"], 1.0)
        self.assertEqual(values["setMDEngine"], "gpridge")
        self.assertEqual(values["setStep"], 0)
        self.assertTrue(np.array_equal(values["setBox"], np.diag([10.0, 10.0, 10.0])))
        bias.close()
        bias.close()
        self.assertEqual(module.kernel.finalized, 1)

    def test_units_line_does_not_construct_a_kernel(self):
        inner = build_oracle()
        module = _FakePlumedModule(bias=0.0, forces=np.zeros((2, 3)))
        with self.assertRaises(GeometryError):
            PlumedBias.from_input(
                inner,
                ["UNITS ENERGY=kcal/mol"],
                masses_amu=(1.0, 1.0),
                timestep_ps=0.0,
                kT_eV=0.0,
                plumed_module=module,
            )
        self.assertEqual(module.created, 0)

    def test_step_advances_only_after_a_successful_bias_call(self):
        inner = build_oracle()
        module = _FakePlumedModule(bias=0.0, forces=np.zeros((2, 3)))
        bias = PlumedBias.from_input(
            inner,
            ["RESTRAINT ARG=d AT=1.0 KAPPA=1.0"],
            masses_amu=(1.0, 1.0),
            timestep_ps=1.0,
            kT_eV=0.0,
            advance_step=True,
            plumed_module=module,
        )
        bias.evaluate(inner.reference_positions_A)
        self.assertEqual(bias.step, 1)
        module.kernel.fail = True
        with self.assertRaises(EngineEvaluationError):
            bias.evaluate(inner.reference_positions_A)
        self.assertEqual(bias.step, 1)

    def test_missing_plumed_import_raises(self):
        real_import = builtins.__import__

        def guarded(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "plumed":
                raise ImportError("plumed is not installed")
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch("builtins.__import__", side_effect=guarded):
            with self.assertRaises(ImportError):
                PlumedBias.from_input(
                    build_oracle(),
                    ["RESTRAINT ARG=d AT=1.0 KAPPA=1.0"],
                    masses_amu=(1.0, 1.0),
                    timestep_ps=0.0,
                    kT_eV=0.0,
                )


class OptionalDependencyTest(unittest.TestCase):
    def test_engine_modules_do_not_import_those_packages_at_import_time(self):
        forbidden = {"lammps", "openmm", "plumed", "ase", "gmxapi", "gmx"}
        modules = (
            ase_oracle,
            lammps_oracle,
            openmm_oracle,
            gromacs_quantities,
            plumed_bias,
        )
        for module in modules:
            self.assertFalse(forbidden & _top_level_imports(module))
        self.assertIn(
            "import openmm.unit", inspect.getsource(OpenMMOracle.from_context)
        )
        self.assertIn("import plumed", inspect.getsource(PlumedBias.from_input))
        self.assertFalse({"lammps"} & _imported_modules(lammps_oracle))
        self.assertFalse(
            {"gmxapi", "gmx", "ase"} & _imported_modules(gromacs_quantities)
        )
        self.assertFalse({"ase"} & _imported_modules(ase_oracle))
        self.assertIn("openmm", _imported_modules(openmm_oracle))
        self.assertIn("plumed", _imported_modules(plumed_bias))


class _Atoms:
    def __init__(self, positions, numbers, cell=None, pbc=None, constraints=None):
        self.positions = np.array(positions, dtype=np.float64, copy=True)
        self.numbers = np.array(numbers, dtype=np.int32, copy=True)
        self.cell = (
            None if cell is None else np.array(cell, dtype=np.float64, copy=True)
        )
        self.pbc = np.zeros(3, dtype=bool) if pbc is None else np.array(pbc, dtype=bool)
        self.constraints = list(constraints or [])
        self.calc = None

    def __len__(self):
        return int(self.numbers.size)

    def copy(self):
        return _Atoms(
            self.positions, self.numbers, self.cell, self.pbc, self.constraints
        )

    def get_positions(self):
        return self.positions.copy()

    def set_positions(self, positions):
        self.positions = np.array(positions, dtype=np.float64, copy=True)

    def get_atomic_numbers(self):
        return self.numbers.copy()

    def get_cell(self):
        if self.cell is None:
            return np.zeros((3, 3))
        return self.cell.copy()

    def get_pbc(self):
        return self.pbc.copy()


class _FakeLammps:
    def __init__(self, natoms, positions, forces, energy, periodicity):
        self._natoms = natoms
        self.positions = {
            int(key): np.array(value, dtype=np.float64)
            for key, value in positions.items()
        }
        self.forces = {
            int(key): np.array(value, dtype=np.float64) for key, value in forces.items()
        }
        self.energy = energy
        self.periodicity = periodicity
        self.log = []
        self.closed = 0
        self.last_ids = None
        self.scatter_dtype = None

    def get_natoms(self):
        return self._natoms

    def extract_box(self):
        return (
            (0.0, 0.0, 0.0),
            (10.0, 8.0, 6.0),
            1.0,
            2.0,
            3.0,
            self.periodicity,
            0,
        )

    def command(self, text):
        self.log.append(text)

    def get_thermo(self, name):
        self.log.append(f"thermo:{name}")
        if name != "pe":
            return None
        return self.energy

    def scatter_atoms_subset(self, name, dtype, count, ndata, ids, data):
        self.log.append("scatter")
        self.scatter_dtype = (dtype, count)
        id_list = [int(ids[index]) for index in range(ndata)]
        self.last_ids = id_list
        values = np.array(
            np.ctypeslib.as_array(data, shape=(ndata * count,)), copy=True
        )
        rows = values.reshape(ndata, count)
        if name == "x":
            for atom_id, row in zip(id_list, rows):
                self.positions[atom_id] = row.copy()

    def gather_atoms_subset(self, name, dtype, count, ndata, ids):
        self.log.append(f"gather:{name}")
        id_list = [int(ids[index]) for index in range(ndata)]
        source = self.positions if name == "x" else self.forces
        rows = [source[atom_id] for atom_id in id_list]
        flat = np.array(rows, dtype=np.float64).reshape(-1)
        buf = (ctypes.c_double * flat.size)()
        for index, value in enumerate(flat.tolist()):
            buf[index] = value
        return buf

    def close(self):
        self.closed += 1


class _Token:
    def __init__(self, name):
        self.name = name

    def __truediv__(self, other):
        return _Token(f"{self.name}/{other.name}")


class _Quantity:
    def __init__(self, value, unit):
        self.value = value
        self.unit = unit

    def value_in_unit(self, unit):
        return self.value


class _FakeUnits:
    def __init__(self):
        self.nanometer = _Token("nanometer")
        self.kilojoules_per_mole = _Token("kJ/mol")

    def Quantity(self, value, unit):
        return _Quantity(value, unit)


class _FakeContext:
    def __init__(self, periodic):
        self.periodic = periodic
        self.calls = []
        self.positions = None
        self._system = self

    def getSystem(self):
        self.calls.append(("getSystem", {}))
        return self

    def getNumParticles(self):
        return 2 if self.periodic else 1

    def getParticleMass(self, index):
        if not self.periodic:
            return 1.0
        return (0.0, 12.0)[index]

    def usesPeriodicBoundaryConditions(self):
        return self.periodic

    def setPositions(self, positions):
        self.calls.append(("setPositions", {}))
        self.positions = positions

    def computeVirtualSites(self):
        self.calls.append(("computeVirtualSites", {}))

    def step(self, count):
        self.calls.append(("step", {"count": count}))

    def getState(self, **kwargs):
        self.calls.append(("getState", dict(kwargs)))
        return self

    def getPositions(self, asNumpy=False):
        rows = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        if not self.periodic:
            rows = rows[:1]
        return _Quantity(np.array(rows, dtype=np.float64), self)

    def getForces(self, asNumpy=False):
        rows = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
        if not self.periodic:
            rows = [[10.0, 0.0, 0.0]]
        return _Quantity(np.array(rows, dtype=np.float64), self)

    def getPotentialEnergy(self):
        return _Quantity(EV_IN_KJ_PER_MOL, self)

    def getPeriodicBoxVectors(self):
        return (
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0],
        )


class _FakePlumed:
    def __init__(self, bias, forces):
        self.calls = []
        self.bias = bias
        self.forces = np.array(forces, dtype=np.float64, copy=True)
        self.finalized = 0
        self.fail = False

    def cmd(self, name, value=None):
        if self.fail and name == "performCalc":
            raise RuntimeError("plumed rejected the geometry")
        stored = np.array(value, copy=True) if isinstance(value, np.ndarray) else value
        self.calls.append((name, stored))
        if name == "setForces":
            value[:] = self.forces
        elif name == "getBias":
            value[0] = self.bias

    def finalize(self):
        self.finalized += 1


class _FakePlumedModule:
    def __init__(self, bias, forces):
        self.kernel = _FakePlumed(bias, forces)
        self.created = 0

    def Plumed(self):
        self.created += 1
        return self.kernel


if __name__ == "__main__":
    unittest.main()
