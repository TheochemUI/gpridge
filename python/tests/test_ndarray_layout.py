# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""NumPy views are read by logical element, not by packed address order."""

import numpy as np

import gpr_optim


def _transposed(logical):
    """A non-contiguous view with the same shape and values as ``logical``."""
    view = np.ascontiguousarray(np.asarray(logical).T).T
    assert view.shape == np.shape(logical)
    assert not view.flags.c_contiguous
    np.testing.assert_allclose(view, logical)
    return view


def test_force_reads_strided_positions_numbers_and_box():
    logical_pos = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    positions = _transposed(logical_pos)
    numbers = np.array([0, 1, 9, 8], dtype=np.int32)[1::2]
    assert list(numbers) == [1, 8]
    assert not numbers.flags.c_contiguous
    logical_box = np.arange(9, dtype=np.float64).reshape(3, 3)
    box = _transposed(logical_box)
    seen = {}

    def potential(pos, atomic_numbers, forces, cell):
        seen["pos"] = np.array(pos, copy=True)
        seen["z"] = np.array(atomic_numbers, copy=True)
        seen["box"] = np.array(cell, copy=True)
        forces[:] = -np.asarray(pos)
        return 1.25

    energy, forces = gpr_optim.PotentialWrapper(potential).force(
        positions, numbers, box
    )
    assert energy == 1.25
    np.testing.assert_allclose(seen["pos"], logical_pos)
    np.testing.assert_array_equal(seen["z"], [1, 8])
    np.testing.assert_allclose(seen["box"], logical_box)
    np.testing.assert_allclose(forces, -logical_pos)


def test_from_rgpot_reads_strided_forces():
    logical = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    positions = np.zeros((2, 3))
    numbers = np.ones(2, dtype=np.int32)
    box = np.eye(3)

    def transposed(pos, atomic_numbers, cell):
        return 3.5, _transposed(logical)

    energy, forces = gpr_optim.PotentialWrapper.from_rgpot(transposed).force(
        positions, numbers, box
    )
    assert energy == 3.5
    np.testing.assert_allclose(forces, logical)

    reversed_rows = logical[::-1].copy()[::-1]
    assert not reversed_rows.flags.c_contiguous
    np.testing.assert_allclose(reversed_rows, logical)

    def reversed_style(pos, atomic_numbers, cell):
        return 3.5, reversed_rows

    energy, forces = gpr_optim.PotentialWrapper.from_rgpot(reversed_style).force(
        positions, numbers, box
    )
    assert energy == 3.5
    np.testing.assert_allclose(forces, logical)
