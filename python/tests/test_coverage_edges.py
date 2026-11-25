"""Branches the binding tests do not reach.

These are the rejected inputs and the small pure helpers around the
oracles, the training policies and the instanton quadrature. Each one
checks the error the function documents or a value the formula fixes.
"""

import math

import numpy as np
import pytest

from gpr_optim.errors import status_name
from gpr_optim.instanton.spectral.quadrature import section_ladder
from gpr_optim.integrations.ase_oracle import fixed_mask_from_constraints
from gpr_optim.integrations.errors import GeometryError
from gpr_optim.integrations.examples import harmonic_oracle
from gpr_optim.integrations.geometry import (
    as_atomic_numbers,
    as_cell,
    as_mask,
    as_pbc,
    cell_and_pbc_from_atoms,
    cell_from_lammps_box,
    cell_to_box9,
    normalize_positions,
)
from gpr_optim.integrations.openmm_oracle import _vector_nm
from gpr_optim.policy import (
    DefaultPolicy,
    DistanceDedupPolicy,
    FreezeHyperparametersPolicy,
    SizeCapPolicy,
    VarianceThresholdPolicy,
    _squared_distance,
    farthest_point_indices,
)
from gpr_optim.session import _seed_path_method


def test_unknown_status_code_names_itself():
    assert status_name(2**31 - 1) == "GPR_ERR_UNKNOWN"


def test_an_explicit_path_method_agrees_with_the_same_flag():
    assert _seed_path_method("linear", False) == "linear"
    assert _seed_path_method("idpp", True) == "idpp"


def test_geometry_helpers_reject_shapes_they_cannot_read():
    with pytest.raises(GeometryError, match="length"):
        as_atomic_numbers([1, 1], 3)
    with pytest.raises(GeometryError, match="positive"):
        as_atomic_numbers([0, 1], 2)
    with pytest.raises(GeometryError, match="shape"):
        as_mask(np.array([True, False, True]), 2)
    with pytest.raises(GeometryError, match="outside"):
        as_mask([2], 2)
    with pytest.raises(GeometryError, match="non-finite"):
        normalize_positions([0.0, math.nan, 0.0], 1)
    with pytest.raises(GeometryError, match="non-finite"):
        as_cell([[math.inf, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cell = np.eye(3)
    with pytest.raises(GeometryError, match="three flags"):
        as_pbc([True, False], None)
    with pytest.raises(GeometryError, match="require a cell"):
        as_pbc([True, False, False], None)
    with pytest.raises(GeometryError, match="three flags"):
        as_pbc([True], cell)
    assert cell_to_box9(cell).shape == (9,)
    with pytest.raises(GeometryError, match="hi is not above lo"):
        cell_from_lammps_box([0.0, 0.0, 0.0], [1.0, 0.0, 1.0], 0.0, 0.0, 0.0)

    class Atoms:
        def get_pbc(self):
            return [True]

        def get_cell(self):
            return cell

    with pytest.raises(GeometryError, match="three flags"):
        cell_and_pbc_from_atoms(Atoms())


def test_fixatoms_index_outside_the_molecule_is_rejected():
    from ase.constraints import FixAtoms

    with pytest.raises(GeometryError, match="outside"):
        fixed_mask_from_constraints([FixAtoms([4])], 2)


def test_coincident_spring_and_the_harmonic_module_entry():
    import runpy

    positions = np.zeros((2, 3))
    with pytest.raises(ValueError, match="coincide"):
        harmonic_oracle.spring_energy_forces(positions, None)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(harmonic_oracle.__file__, run_name="__main__")
    assert caught.value.code == 0


def test_openmm_vector_uses_the_quantity_unit():
    class Units:
        nanometer = object()

    class Quantity:
        def value_in_unit(self, unit):
            assert unit is Units.nanometer
            return (1.0, 2.0, 3.0)

    assert _vector_nm(Quantity(), Units()).tolist() == [1.0, 2.0, 3.0]


def test_policy_constructors_reject_the_values_they_document():
    assert farthest_point_indices([np.array([0.0])], 0) == []
    assert _squared_distance(np.array([1.0]), np.array([1.0, 2.0])) == math.inf
    points = [np.array([0.0]), np.array([1.0]), np.array([3.0])]
    assert farthest_point_indices(points, 2) == [0, 2]
    state = type(
        "State",
        (),
        {
            "engine_would_rebuild_factor": True,
            "engine_would_call_oracle": False,
            "engine_would_retrain": False,
        },
    )()
    assert DefaultPolicy().should_rebuild_factor(state) is True
    assert VarianceThresholdPolicy(1.0).should_call_oracle(state) is False
    assert FreezeHyperparametersPolicy(1).should_retrain_hyperparameters(state) is False
    with pytest.raises(TypeError):
        SizeCapPolicy(True)
    with pytest.raises(ValueError):
        SizeCapPolicy(0)
    with pytest.raises(ValueError):
        DistanceDedupPolicy(0.0)
    with pytest.raises(ValueError):
        VarianceThresholdPolicy(math.nan)
    with pytest.raises(TypeError):
        FreezeHyperparametersPolicy(True)
    with pytest.raises(ValueError):
        FreezeHyperparametersPolicy(-1)


def test_a_non_finite_section_stops_the_ladder():
    result = section_ladder(lambda _m: {"log_kappa": math.nan}, 2, 16, 1e-3)
    assert result["converged"] is False


def test_gfn2_energy_only_and_the_worker_initializer():
    pytest.importorskip("tblite")
    from gpr_optim.instanton import gfn2

    frames = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    energy, gradient, hessian = gfn2.GFN2(["H", "H"], accuracy=10.0).raw(frames, 0)
    assert gradient is None and hessian is None
    assert energy.shape == (1,)
    gfn2._pool_init(["H", "H"], 0, 10.0)
    pooled_energy, pooled_gradient = gfn2._pool_eval(frames.reshape(1, 6))
    assert pooled_energy.shape == (1,)
    assert pooled_gradient.shape == (1, 6)


def test_banded_factor_rejects_a_zero_pivot_and_a_bad_argument():
    import os
    from contextlib import redirect_stderr, redirect_stdout

    from gpr_optim.instanton.bead.banded import BandLU, factor

    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        with pytest.raises(ZeroDivisionError):
            factor(np.zeros((2, 1, 1)), np.zeros(1))
        with pytest.raises(ValueError):
            BandLU(np.zeros((1, 2)), -1, 0)


def test_an_unfitted_gp_refuses_queries_that_need_a_posterior():
    from ase import Atoms

    from gpr_optim.gp._model import GaussianProcess

    model = GaussianProcess()
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    for call in (
        lambda: model.train_marginal_likelihood(),
        lambda: model.append_fixed([atoms]),
        lambda: model.calibrate_forces([atoms]),
        lambda: model.calibrate_loo(),
        lambda: model.predict_batch([atoms]),
        lambda: model.predict_energy_variance_interval([atoms]),
        lambda: model.noise_floor_report(),
        lambda: model.hyperparameters,
        lambda: model.noise_report(),
        lambda: model.as_rgpot(),
    ):
        with pytest.raises(RuntimeError, match="not fit"):
            call()


def test_local_band_rejects_endpoints_that_are_not_the_same_system():
    from ase import Atoms
    from ase.constraints import FixAtoms

    from gpr_optim.neb._local import GPLocalBand, search_local, search_periodic

    hydrogen = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    other = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    swapped = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    with pytest.raises(ValueError, match="atom counts"):
        GPLocalBand(hydrogen, other, None)
    with pytest.raises(ValueError, match="order"):
        GPLocalBand(hydrogen, swapped, None)
    shifted = hydrogen.copy()
    shifted.cell = [8.0, 8.0, 8.0]
    hydrogen.cell = [5.0, 5.0, 5.0]
    with pytest.raises(ValueError, match="cells"):
        GPLocalBand(hydrogen, shifted, None)
    with pytest.raises(ValueError, match="initial must"):
        GPLocalBand(hydrogen, hydrogen.copy(), None, initial="spline")
    with pytest.raises(ValueError, match="at least 1"):
        GPLocalBand(hydrogen, hydrogen.copy(), None, n_images=0)
    frozen = hydrogen.copy()
    frozen.set_constraint(FixAtoms(indices=[0, 1]))
    with pytest.raises(ValueError, match="every atom is fixed"):
        GPLocalBand(frozen, frozen.copy(), None)
    periodic = hydrogen.copy()
    periodic.pbc = True
    periodic.cell = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="nonzero cell"):
        GPLocalBand(periodic, periodic.copy(), None, periodic=True)
    with pytest.raises(ValueError, match="same length"):
        search_local(None, [0.0, 0.0, 0.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="at least 1"):
        search_local(None, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], n_images=0)
    with pytest.raises(ValueError, match="same length"):
        search_periodic(None, [], [0.0])
    with pytest.raises(ValueError, match="at least 1"):
        search_periodic(None, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], n_images=0)


def test_oracle_buffers_and_lammps_ids_reject_bad_inputs():
    from gpr_optim.dimer._driver import _resolve_force_norm
    from gpr_optim.integrations.lammps_oracle import _lammps_units, _validate_ids
    from gpr_optim.integrations.oracle import _box_buffer, _count_atoms, _floating_buffer

    with pytest.raises(GeometryError, match="shape"):
        _floating_buffer(np.zeros((2,)), 3, "energy")
    with pytest.raises(GeometryError, match="floating"):
        _floating_buffer(np.zeros(1, dtype=np.int32), 1, "energy")
    frozen = np.zeros(1)
    frozen.setflags(write=False)
    with pytest.raises(GeometryError, match="writable"):
        _floating_buffer(frozen, 1, "energy")
    assert _count_atoms(np.zeros(6)) == 2
    with pytest.raises(GeometryError, match="reference positions"):
        _count_atoms(np.zeros((2, 2)))
    with pytest.raises(GeometryError, match="NumPy"):
        _box_buffer([0.0] * 9)
    skewed = np.zeros((3, 3), order="F")
    with pytest.raises(GeometryError, match="C-contiguous"):
        _box_buffer(skewed)
    with pytest.raises(GeometryError, match="shape"):
        _box_buffer(np.zeros(4))
    integers = np.zeros(9, dtype=np.int32)
    with pytest.raises(GeometryError, match="writable floating"):
        _box_buffer(integers)
    with pytest.raises(GeometryError, match="at least one"):
        _validate_ids([])
    with pytest.raises(GeometryError, match="positive"):
        _validate_ids([0, 1])
    with pytest.raises(GeometryError, match="metal or units real"):
        _lammps_units("kj_nm")
    with pytest.raises(ValueError, match="ConvergenceNorm"):
        _resolve_force_norm(9)


def test_high_mode_schur_logdet_of_a_positive_curvature():
    from gpr_optim.instanton.spectral.hill import _primed_logdet_schur

    count = 16
    samples = np.zeros((count, 1, 1), dtype=np.complex128)
    samples[0, 0, 0] = 2.0
    logdet, negatives, dropped = _primed_logdet_schur(samples, 2.0, 4, 4, 1, 2)
    assert math.isfinite(logdet)
    assert negatives >= 0
    assert len(dropped) == 1
