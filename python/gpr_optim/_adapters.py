# SPDX-License-Identifier: MIT
# Copyright (c) 2022 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""Adapters for external potential energy surface packages."""


def ase_potential(atoms):
    """Create a potential callback from an ASE ``Atoms`` object.

    The returned callable has the signature expected by
    :class:`~gpr_optim.PotentialWrapper`::

        fn(positions, atomic_numbers, forces, box) -> energy

    The ``Atoms`` object is updated in-place on every call (positions
    and cell are overwritten), so the same object can be inspected after
    the search completes.

    Parameters
    ----------
    atoms : ase.Atoms
        An ASE ``Atoms`` object with a calculator attached.  The
        calculator must support ``get_potential_energy()`` and
        ``get_forces()``.

    Returns
    -------
    potential_fn : callable
        A function suitable for passing to :class:`~gpr_optim.PotentialWrapper`
        or :func:`~gpr_optim.run_dimer`.

    Raises
    ------
    ImportError
        If ASE is not installed.
    ValueError
        If *atoms* has no calculator attached.

    Examples
    --------
    >>> from ase.build import molecule
    >>> from ase.calculators.emt import EMT
    >>> h2 = molecule("H2")
    >>> h2.calc = EMT()
    >>> pot_fn = ase_potential(h2)
    """
    try:
        import ase  # noqa: F401
    except ImportError:
        raise ImportError(
            "ASE is required for ase_potential(). Install it with: pip install ase"
        )

    if atoms.calc is None:
        raise ValueError("atoms object has no calculator attached")

    import numpy as np

    def _potential(positions, atomic_numbers, forces, box):
        atoms.set_positions(np.asarray(positions))
        cell = np.asarray(box)
        if np.any(cell != 0.0):
            atoms.set_cell(cell)
            atoms.set_pbc(True)

        energy = atoms.get_potential_energy()
        f = atoms.get_forces()
        forces[:] = f
        return float(energy)

    return _potential
