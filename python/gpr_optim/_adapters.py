# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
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


def ase_mic_cell(atoms):
    """Return the 9-element row-major MIC lattice with open axes zeroed."""
    import numpy as np
    from gpr_optim.errors import InvalidArgumentError

    pbc = getattr(atoms, "pbc", None)
    cell_obj = getattr(atoms, "cell", None)
    if pbc is None or cell_obj is None:
        return [0.0] * 9
    periodic = np.asarray(pbc, dtype=bool)
    if not periodic.any():
        return [0.0] * 9
    raw = cell_obj.array if hasattr(cell_obj, "array") else cell_obj
    rows = np.array(raw, dtype=np.float64, copy=True).reshape(3, 3)
    if not np.isfinite(rows[periodic]).all() or (
        np.linalg.matrix_rank(rows[periodic]) != int(periodic.sum())
    ):
        raise InvalidArgumentError(
            "a periodic configuration requires finite, linearly independent "
            "cell vectors on its periodic axes"
        )
    rows[~periodic] = 0.0
    return [float(x) for x in rows.reshape(9)]


def atoms_config_from_ase(atoms, frozen_indices=None):
    """Create an :class:`AtomsConfiguration` from an ASE ``Atoms`` object.

    Parameters
    ----------
    atoms : ase.Atoms
        ASE Atoms object.
    frozen_indices : array-like of int, optional
        Indices of atoms to mark as frozen.  If ``None``, all atoms are
        treated as moving.

    Returns
    -------
    atoms_config : AtomsConfiguration
    """
    import numpy as np
    from gpr_optim._core import AtomsConfiguration, FrozenAndMovingAtoms

    n = len(atoms)
    cfg = AtomsConfiguration()
    cfg.positions = atoms.get_positions().flatten().reshape(1, -1).astype(np.float64)
    cfg.atomic_nrs = np.array(atoms.get_atomic_numbers(), dtype=np.int32).reshape(1, -1)
    cfg.atomic_masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    cfg.id = np.arange(n, dtype=np.uint32).reshape(1, -1)
    cfg.cell = ase_mic_cell(atoms)

    frozen = np.zeros((1, n), dtype=np.uint8)
    if frozen_indices is not None:
        for idx in frozen_indices:
            frozen[0, idx] = FrozenAndMovingAtoms.FROZEN_ATOM
    cfg.is_frozen = frozen

    return cfg


def observation_from_ase(atoms_list):
    """Create an :class:`Observation` from a list of ASE ``Atoms`` objects.

    Each Atoms object supplies energy and forces via
    ``atoms.get_potential_energy()`` / ``atoms.get_forces()``.

    Parameters
    ----------
    atoms_list : list of ase.Atoms
        Atoms objects with calculators attached.

    Returns
    -------
    obs : Observation
    """
    import numpy as np
    from gpr_optim._core import Observation

    n_obs = len(atoms_list)
    n_coords = len(atoms_list[0]) * 3

    R = np.zeros((n_obs, n_coords), dtype=np.float64)
    E = np.zeros((n_obs, 1), dtype=np.float64)
    G = np.zeros((n_obs, n_coords), dtype=np.float64)

    for i, atoms in enumerate(atoms_list):
        R[i, :] = atoms.get_positions().flatten()
        E[i, 0] = atoms.get_potential_energy()
        G[i, :] = -atoms.get_forces().flatten()

    obs = Observation()
    obs.R = R
    obs.E = E
    obs.G = G
    return obs
