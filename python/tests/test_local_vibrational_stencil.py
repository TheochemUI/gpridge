# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""String and enum coercion of GPLocalBand's vibrational_stencil option."""

from __future__ import annotations

import numpy as np
import pytest
from gpridge import GPLocalBand, VibrationalStencil


class _Cell:
    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float64)


class _Atoms:
    def __init__(self):
        self._numbers = np.array([1, 1], dtype=np.int32)
        self._positions = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float64)
        self.cell = _Cell(np.eye(3))
        self.pbc = np.zeros(3, dtype=bool)
        self.constraints = []

    def __len__(self):
        return int(self._numbers.size)

    def get_atomic_numbers(self):
        return self._numbers.copy()

    def get_positions(self):
        return self._positions.copy()

    def copy(self):
        other = _Atoms()
        other._numbers = self._numbers.copy()
        other._positions = self._positions.copy()
        other.cell = _Cell(self.cell.array.copy())
        other.pbc = self.pbc.copy()
        return other


def _band(**options):
    atoms = _Atoms()
    return GPLocalBand(
        atoms, atoms.copy(), calculator=object(), periodic=False, **options
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("full", VibrationalStencil.Full),
        ("Full", VibrationalStencil.Full),
        ("FULL", VibrationalStencil.Full),
        ("vibrational", VibrationalStencil.Vibrational),
        ("Vibrational", VibrationalStencil.Vibrational),
        ("lanczos", VibrationalStencil.Lanczos),
        ("Lanczos", VibrationalStencil.Lanczos),
        ("LANCZOS", VibrationalStencil.Lanczos),
    ],
)
def test_vibrational_stencil_accepts_valid_strings(text, expected):
    cfg = _band(vibrational_stencil=text).config(fmax=0.05, steps=1, norm=None)
    assert cfg.vibrational_stencil == expected


@pytest.mark.parametrize(
    "mode",
    [
        VibrationalStencil.Full,
        VibrationalStencil.Vibrational,
        VibrationalStencil.Lanczos,
    ],
)
def test_vibrational_stencil_accepts_the_enum(mode):
    cfg = _band(vibrational_stencil=mode).config(fmax=0.05, steps=1, norm=None)
    assert cfg.vibrational_stencil == mode


def test_vibrational_stencil_rejects_a_bad_value():
    band = _band(vibrational_stencil="cartesian")
    with pytest.raises(
        ValueError,
        match="vibrational_stencil must be full, vibrational, or lanczos",
    ):
        band.config(fmax=0.05, steps=1, norm=None)


def test_dimer_and_session_vibrational_stencil_validation():
    from gpridge import GPDimer, GPNEBSession

    atoms = _Atoms()
    with pytest.raises(
        ValueError,
        match="vibrational_stencil must be full, vibrational, or lanczos",
    ):
        GPDimer(atoms, oracle=object(), gp=object(), vibrational_stencil="cartesian")

    images = [atoms, atoms.copy(), atoms.copy()]
    with pytest.raises(
        ValueError,
        match="vibrational_stencil must be full, vibrational, or lanczos",
    ):
        GPNEBSession(
            images, oracle=object(), gp=object(), vibrational_stencil="cartesian"
        )

    session = GPNEBSession(
        images, oracle=object(), gp=object(), vibrational_stencil="LANCZOS"
    )
    assert session.vibrational_stencil == "lanczos"
