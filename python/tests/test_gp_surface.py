# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""A trained GaussianProcess is a reusable potential energy surface."""

from __future__ import annotations

import gc

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lj import LennardJones
from gpr_optim import PotentialWrapper, RgpotGPSurface, default_gpr_parameters
from gpr_optim.gp import GaussianProcess


# Iterations of the four-row fit of fitted_surface (max_iter=0), selected by the
# stop reason that names the optimizer configuration: "library" is rgmin (SCG
# steps plus the L-BFGS fallback steps), "tolerances" is the builtin SCG
# (-Duse_rgmin=disabled, SCG steps only).
SURFACE_FIT_ITERATIONS = {"library": 15, "tolerances": 11}


def fitted_surface() -> GaussianProcess:
    template = Atoms(
        "Ar2",
        positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
        cell=np.eye(3) * 8.0,
        pbc=True,
    )
    model = GaussianProcess(
        template_atoms=template,
        gpr_params={
            **default_gpr_parameters(),
            "max_iter": 0,
        },
    )
    for distance in (1.1, 1.2, 1.35, 1.5):
        atoms = template.copy()
        atoms.positions[1, 0] = distance
        atoms.calc = LennardJones()
        model.observe(atoms)
    return model.fit()


def query(model: GaussianProcess, distance: float = 1.28) -> Atoms:
    atoms = model._template_atoms.copy()
    atoms.positions[1, 0] = distance
    return atoms


def test_surface_position_api_and_ase_adapter_share_prediction_path():
    model = fitted_surface()
    atoms = query(model)
    direct_energy, direct_forces = model.predict(atoms)

    energy, forces = model.energy_and_forces(atoms.positions)
    assert energy == direct_energy
    np.testing.assert_array_equal(forces, direct_forces)
    assert model.energy(atoms) == direct_energy
    np.testing.assert_array_equal(model.forces(atoms.positions), direct_forces)
    assert model.variance(atoms.positions) == model.uncertainty(atoms)
    direction = np.arange(atoms.positions.size, dtype=np.float64).reshape(
        atoms.positions.shape
    )
    np.testing.assert_array_equal(
        model.hessian_action(atoms.positions, direction),
        model.predict_hessian_action(atoms, direction),
    )

    atoms.calc = model.as_calculator()
    assert atoms.get_potential_energy() == direct_energy
    np.testing.assert_array_equal(atoms.get_forces(), direct_forces)


def test_surface_inspection_returns_owned_training_data_and_reports():
    model = fitted_surface()

    training = model.training_set
    assert training.positions.shape == (4, 2, 3)
    assert training.energies.shape == (4,)
    assert training.forces.shape == (4, 2, 3)
    training.positions[:] = 0.0
    assert not np.array_equal(training.positions, model.training_set.positions)

    hyperparameters = model.hyperparameters
    assert hyperparameters["length_scales"].shape == (1,)
    assert hyperparameters["signal_variance"] > 0.0
    report = model.noise_report
    assert report.effective_variance == (
        report.fitted_likelihood_variance + report.numerical_jitter_variance
    )
    diagnostics = model.fit_diagnostics
    assert diagnostics.stop_reason in SURFACE_FIT_ITERATIONS, (
        f"unpinned stop reason {diagnostics.stop_reason!r}"
    )
    assert diagnostics.iterations == SURFACE_FIT_ITERATIONS[diagnostics.stop_reason]


def test_surface_forces_are_the_negative_energy_derivative():
    model = fitted_surface()
    atoms = query(model)
    x = atoms.positions.copy()
    scale = max(1.0, float(np.max(np.abs(x))))
    step = np.cbrt(np.finfo(np.float64).eps) * scale

    plus = x.copy()
    minus = x.copy()
    plus[1, 0] += step
    minus[1, 0] -= step
    derivative = (model.energy(plus) - model.energy(minus)) / (2.0 * step)

    half_plus = x.copy()
    half_minus = x.copy()
    half_plus[1, 0] += step / 2.0
    half_minus[1, 0] -= step / 2.0
    refined = (model.energy(half_plus) - model.energy(half_minus)) / step
    force_component = -model.forces(x)[1, 0]
    tolerance = np.sqrt(np.finfo(np.float64).eps) * max(
        abs(refined), abs(force_component), 1.0
    )

    assert derivative == pytest.approx(refined, abs=tolerance, rel=0.0)
    assert force_component == pytest.approx(refined, abs=tolerance, rel=0.0)


def test_rgpot_adapter_round_trip_matches_direct_prediction():
    model = fitted_surface()
    atoms = query(model)
    direct_energy, direct_forces = model.predict(atoms)
    direct_variance = model.variance(atoms)
    rgpot_surface = model.as_rgpot()

    energy, forces, variance = rgpot_surface(
        np.ascontiguousarray(atoms.positions, dtype=np.float64),
        np.ascontiguousarray(atoms.numbers, dtype=np.int32),
        np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
    )
    assert energy == direct_energy
    np.testing.assert_array_equal(forces, direct_forces)
    variance_tolerance = np.finfo(np.float64).eps * max(
        abs(variance), abs(direct_variance), 1.0
    )
    assert variance == pytest.approx(direct_variance, abs=variance_tolerance, rel=0.0)

    wrapped = PotentialWrapper.from_rgpot(rgpot_surface)
    wrapped_energy, wrapped_forces = wrapped.force(
        np.ascontiguousarray(atoms.positions, dtype=np.float64),
        np.ascontiguousarray(atoms.numbers, dtype=np.int32),
        np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
    )
    assert wrapped_energy == direct_energy
    np.testing.assert_array_equal(wrapped_forces, direct_forces)

    _, _, energy_noise_rms, _ = wrapped.force_with_uncertainty(
        np.ascontiguousarray(atoms.positions, dtype=np.float64),
        np.ascontiguousarray(atoms.numbers, dtype=np.int32),
        np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
    )
    assert energy_noise_rms == pytest.approx(np.sqrt(direct_variance))


def test_rgpot_adapter_tracks_refits_and_remains_native():
    model = fitted_surface()
    if model._gp.get_hssvd_backend():
        model.train_marginal_likelihood()
    surface = model.as_rgpot()
    epochs = [surface.surface_epoch()]

    for distance in (1.42, 1.46, 1.52):
        extra = query(model, distance)
        extra.calc = LennardJones()
        model.append_fixed([extra])
        epochs.append(surface.surface_epoch())
        assert epochs[-1] > epochs[-2]

    added = query(model, 1.58)
    added.calc = LennardJones()
    model.observe(added).fit()
    epochs.append(surface.surface_epoch())
    assert epochs[-1] > epochs[-2]

    assert model.as_rgpot() is surface
    atoms = query(model)
    direct_energy, direct_forces = model.predict(atoms)
    energy, forces, _ = surface(
        np.ascontiguousarray(atoms.positions, dtype=np.float64),
        np.ascontiguousarray(atoms.numbers, dtype=np.int32),
        np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
    )
    assert energy == direct_energy
    np.testing.assert_array_equal(forces, direct_forces)

    wrapped = PotentialWrapper.from_rgpot(surface)
    wrapped_energy, wrapped_forces = wrapped.force(
        np.ascontiguousarray(atoms.positions, dtype=np.float64),
        np.ascontiguousarray(atoms.numbers, dtype=np.int32),
        np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
    )
    assert wrapped_energy == direct_energy
    np.testing.assert_array_equal(wrapped_forces, direct_forces)


def test_rgpot_adapter_rejects_mismatched_species_and_zero_cell():
    model = fitted_surface()
    atoms = query(model)
    surface = model.as_rgpot()
    positions = np.ascontiguousarray(atoms.positions, dtype=np.float64)
    cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)

    with pytest.raises(ValueError):
        surface(positions, np.array([1, 1], dtype=np.int32), cell)
    with pytest.raises(ValueError):
        surface(
            positions,
            np.ascontiguousarray(atoms.numbers, dtype=np.int32),
            np.zeros((3, 3), dtype=np.float64),
        )


def test_rgpot_adapter_accepts_nonperiodic_slab_box():
    template = Atoms(
        "Ar2",
        positions=[[0.0, 0.0, 5.0], [1.2, 0.0, 5.0]],
        cell=np.diag([8.0, 8.0, 20.0]),
        pbc=False,
    )
    model = GaussianProcess(
        template_atoms=template,
        gpr_params={
            **default_gpr_parameters(),
            "max_iter": 0,
        },
    )
    for distance in (1.1, 1.2, 1.35, 1.5):
        atoms = template.copy()
        atoms.positions[1, 0] = distance
        atoms.calc = LennardJones()
        model.observe(atoms)
    model.fit()

    atoms = query(model)
    direct_energy, direct_forces = model.predict(atoms)
    surface = model.as_rgpot()
    energy, forces, _ = surface(
        np.ascontiguousarray(atoms.positions, dtype=np.float64),
        np.ascontiguousarray(atoms.numbers, dtype=np.int32),
        np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
    )
    assert energy == direct_energy
    np.testing.assert_array_equal(forces, direct_forces)


def test_rgpot_adapter_validates_mixed_pbc_slab_axes():
    template = Atoms(
        "Ar2",
        positions=[[0.0, 0.0, 5.0], [1.2, 0.0, 5.0]],
        cell=np.diag([8.0, 8.0, 20.0]),
        pbc=[True, True, False],
    )
    model = GaussianProcess(
        template_atoms=template,
        gpr_params={
            **default_gpr_parameters(),
            "max_iter": 0,
        },
    )
    for distance in (1.1, 1.2, 1.35, 1.5):
        atoms = template.copy()
        atoms.positions[1, 0] = distance
        atoms.calc = LennardJones()
        model.observe(atoms)
    model.fit()

    atoms = query(model)
    direct_energy, direct_forces = model.predict(atoms)
    surface = model.as_rgpot()
    positions = np.ascontiguousarray(atoms.positions, dtype=np.float64)
    numbers = np.ascontiguousarray(atoms.numbers, dtype=np.int32)
    query_cell = np.diag([8.0 + 5.0e-12, 8.0 - 5.0e-12, 35.0])
    energy, forces, _ = surface(positions, numbers, query_cell)
    assert energy == direct_energy
    np.testing.assert_array_equal(forces, direct_forces)

    # 1e-10 of the 8 Å periodic length. 2e-11 sat on the tolerance boundary.
    wrong_periodic_cell = np.diag([8.0 + 8.0e-10, 8.0, 20.0])
    with pytest.raises(ValueError):
        surface(positions, numbers, wrong_periodic_cell)


def test_rgpot_adapter_long_vacuum_does_not_loosen_periodic_tolerance():
    template = Atoms(
        "Ar2",
        positions=[[0.0, 0.0, 5.0], [1.2, 0.0, 5.0]],
        cell=np.diag([3.0, 3.0, 30.0]),
        pbc=[True, True, False],
    )
    model = GaussianProcess(
        template_atoms=template,
        gpr_params={
            **default_gpr_parameters(),
            "max_iter": 0,
        },
    )
    for distance in (1.1, 1.2, 1.35, 1.5):
        atoms = template.copy()
        atoms.positions[1, 0] = distance
        atoms.calc = LennardJones()
        model.observe(atoms)
    model.fit()

    atoms = query(model)
    direct_energy, direct_forces = model.predict(atoms)
    surface = model.as_rgpot()
    positions = np.ascontiguousarray(atoms.positions, dtype=np.float64)
    numbers = np.ascontiguousarray(atoms.numbers, dtype=np.int32)
    query_cell = np.diag([3.0 + 1.0e-12, 3.0 - 1.0e-12, 90.0])
    energy, forces, _ = surface(positions, numbers, query_cell)
    assert energy == direct_energy
    np.testing.assert_array_equal(forces, direct_forces)

    # Outside the 3 Å periodic tolerance (3e-12). The vacuum length is not
    # part of that tolerance.
    wrong_periodic_cell = np.diag([3.0 + 1.0e-11, 3.0, 30.0])
    with pytest.raises(ValueError):
        surface(positions, numbers, wrong_periodic_cell)


def test_rgpot_adapter_constructor_remains_compatible():
    model = fitted_surface()
    atoms = query(model)
    surface = RgpotGPSurface(model._gp)
    energy, forces, variance = surface(
        np.ascontiguousarray(atoms.positions, dtype=np.float64),
        np.ascontiguousarray(atoms.numbers, dtype=np.int32),
        np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
    )

    direct_energy, direct_forces = model.predict(atoms)
    assert energy == direct_energy
    np.testing.assert_array_equal(forces, direct_forces)
    assert np.isfinite(variance)


def test_rgpot_adapter_keeps_fitted_model_alive_after_owner_is_deleted():
    model = fitted_surface()
    atoms = query(model)
    surface = model.as_rgpot()
    del model

    gc.collect()
    energy, forces, variance = surface(
        np.ascontiguousarray(atoms.positions, dtype=np.float64),
        np.ascontiguousarray(atoms.numbers, dtype=np.int32),
        np.ascontiguousarray(atoms.cell.array, dtype=np.float64),
    )
    assert np.isfinite(energy)
    assert np.isfinite(variance)
    assert np.isfinite(forces).all()
