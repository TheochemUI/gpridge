# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Property tests for the Cartesian GP posterior.

The default kernel is the squared exponential on interatomic distances.
A common translation of every atom leaves those distances unchanged, and
swapping two atoms of the same element swaps the endpoints of a pair
without changing its pair type. The posterior mean is a smooth function
of the coordinates, so its Cartesian gradient has to match a central
difference. Fitting every row at once and fitting the first rows, then
the rest, both start a fresh optimizer on the same ordered sample.
"""

from __future__ import annotations

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
pytest.importorskip("ase")
st = hypothesis.strategies

try:
    import gpr_optim._core  # noqa: F401

    _HAS_CORE = True
except ImportError:
    _HAS_CORE = False

pytestmark = pytest.mark.skipif(
    not _HAS_CORE, reason="gpr_optim._core (nanobind module) not built"
)

_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2.0


def _parameters():
    from gpr_optim._api import default_gpr_parameters

    params = default_gpr_parameters()
    # Two SCG steps are enough for a two-atom sample and keep every
    # example on the same deterministic schedule.
    params["max_iter"] = 2
    params["report_level"] = 0
    return params


def _geometry(distance, shift):
    from ase import Atoms

    atoms = Atoms(
        "HH",
        positions=np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]], dtype=float),
    )
    atoms.positions += np.asarray(shift, dtype=float)
    return atoms


def _bond_sample(distance):
    """Harmonic bond. The equilibrium length is 1 because the coordinate
    is already in Angstrom and the second derivative below is 1 eV/A^2.
    """
    extension = distance - 1.0
    energy = 0.5 * extension * extension
    # dE/dx_0 = -extension, so the ASE force on atom 0 is +extension.
    forces = np.array([[extension, 0.0, 0.0], [-extension, 0.0, 0.0]])
    return float(energy), forces


def _fit(rows):
    from gpr_optim.gp import GaussianProcess

    first = _geometry(rows[0][0], (0.0, 0.0, 0.0))
    model = GaussianProcess(gpr_params=_parameters(), template_atoms=first)
    for distance, shift in rows:
        energy, forces = _bond_sample(distance)
        model.add_evaluated_observation(_geometry(distance, shift), energy, forces)
    model.fit()
    return model


def _prediction_tolerance(model, reference_scale):
    """First-order rounding bound for a joint energy-gradient factorization.

    The training matrix is one energy row plus one row per coordinate.
    Its condition number is bounded by the fitted signal variance divided
    by the jitter that the factorization adds to the diagonal. Higham's
    gamma_n then multiplies that condition number.
    """
    params = _parameters()
    signal = float(model._gp.get_magn_sigma2())
    jitter = float(params["jitter_sigma2"])
    n_obs = model.n_observations
    n_coords = 3 * len(model._template_atoms)
    rows = n_obs * (1 + n_coords)
    unit = _UNIT_ROUNDOFF
    gamma = (rows * unit) / (1.0 - rows * unit)
    condition = max(signal, float(params["gp_sigma2"])) / jitter
    scale = max(float(reference_scale), np.finfo(float).tiny)
    return condition * gamma * scale


def _length_scale(model):
    lengths = np.asarray(model._gp.get_length_scales(), dtype=float)
    positive = lengths[np.isfinite(lengths) & (lengths > 0.0)]
    if positive.size == 0:
        raise AssertionError("fitted length scales are not positive")
    return float(np.min(positive))


_DISTANCE = st.floats(
    min_value=0.7, max_value=2.2, allow_nan=False, allow_infinity=False
)
_SHIFT = st.tuples(
    st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)


@hypothesis.settings(max_examples=6, deadline=None, derandomize=True)
@hypothesis.given(
    distance=_DISTANCE,
    shift=_SHIFT,
    rows=st.lists(st.tuples(_DISTANCE, _SHIFT), min_size=4, max_size=4),
)
def test_translation_and_permutation_invariance(distance, shift, rows):
    model = _fit(rows)
    query = _geometry(distance, (0.0, 0.0, 0.0))
    energy, forces = model.predict(query)
    moved = _geometry(distance, shift)
    moved_energy, moved_forces = model.predict(moved)
    scale = max(abs(energy), abs(moved_energy), np.max(np.abs(forces)))
    tolerance = _prediction_tolerance(model, scale)
    assert abs(energy - moved_energy) <= tolerance
    assert np.max(np.abs(forces - moved_forces)) <= tolerance

    swapped = query.copy()
    swapped.positions = query.positions[::-1].copy()
    swapped_energy, swapped_forces = model.predict(swapped)
    assert abs(energy - swapped_energy) <= tolerance
    assert np.max(np.abs(forces[::-1] - swapped_forces)) <= tolerance


@hypothesis.settings(max_examples=4, deadline=None, derandomize=True)
@hypothesis.given(
    distance=_DISTANCE,
    rows=st.lists(
        st.tuples(_DISTANCE, st.just((0.0, 0.0, 0.0))), min_size=4, max_size=4
    ),
)
def test_energy_gradient_matches_central_difference(distance, rows):
    model = _fit(rows)
    length = _length_scale(model)
    # Balance the h^2 truncation of a third derivative that scales as
    # 1/length^3 against roundoff that scales as eps/h.
    step = length * float(np.finfo(float).eps) ** (1.0 / 3.0)
    query = _geometry(distance, (0.0, 0.0, 0.0))
    _energy, forces = model.predict(query)

    def energy_at(delta):
        moved = query.copy()
        moved.positions = query.positions.copy()
        moved.positions[0, 0] += delta
        value, _ = model.predict(moved)
        return value

    coarse = (energy_at(step) - energy_at(-step)) / (2.0 * step)
    half = step / 2.0
    fine = (energy_at(half) - energy_at(-half)) / (2.0 * half)
    # fine = truth + C (h/2)^2, coarse = truth + C h^2, so the finer
    # truncation is one third of |coarse - fine| when the h^4 term is
    # dropped. h^2/length^2 = eps^(2/3) is far below 1, and doubling
    # that estimate covers the omitted h^4 term.
    truncation = 2.0 * abs(coarse - fine) / 3.0
    plus_energy = energy_at(half)
    minus_energy = energy_at(-half)
    # Near a stationary point the two predicted energies can cancel while
    # the kernel-weight products still sit on the fitted signal scale. The
    # prediction tolerance covers the Cholesky solve. The unit-roundoff term
    # covers subtraction at that pre-cancellation scale.
    signal_scale = np.sqrt(max(float(model._gp.get_magn_sigma2()), 0.0))
    prediction_error = _prediction_tolerance(
        model, max(abs(plus_energy), abs(minus_energy), signal_scale)
    )
    roundoff = (
        _UNIT_ROUNDOFF
        * (abs(plus_energy) + abs(minus_energy) + 2.0 * signal_scale)
        + 2.0 * prediction_error
    ) / half
    # predict returns ASE forces. The energy derivative is their negative.
    analytic = -float(forces[0, 0])
    assert abs(analytic - fine) <= truncation + roundoff


@hypothesis.settings(max_examples=4, deadline=None, derandomize=True)
@hypothesis.given(
    distance=_DISTANCE,
    rows=st.lists(
        st.tuples(_DISTANCE, st.just((0.0, 0.0, 0.0))), min_size=4, max_size=4
    ),
)
def test_append_then_retrain_matches_batch_train(distance, rows):
    batch = _fit(rows)
    incremental = _fit(rows[:2])
    for bond, shift in rows[2:]:
        energy, forces = _bond_sample(bond)
        incremental.add_evaluated_observation(_geometry(bond, shift), energy, forces)
    incremental.fit()

    query = _geometry(distance, (0.0, 0.0, 0.0))
    batch_energy, batch_forces = batch.predict(query)
    step_energy, step_forces = incremental.predict(query)
    batch_energies, batch_force_stack, _, _ = batch.predict_batch(
        [query], with_variance=False
    )
    scale = max(abs(batch_energy), abs(step_energy), np.max(np.abs(batch_forces)))
    tolerance = _prediction_tolerance(batch, scale)
    assert abs(batch_energy - step_energy) <= tolerance
    assert np.max(np.abs(batch_forces - step_forces)) <= tolerance
    assert abs(float(batch_energies[0]) - batch_energy) <= tolerance
    assert np.max(np.abs(batch_force_stack[0] - batch_forces)) <= tolerance
