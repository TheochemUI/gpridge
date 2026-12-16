# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Adapters for external potential energy surface packages."""


def ase_potential(atoms):
    """Create a potential callback from an ASE ``Atoms`` object.

    The returned callable has the signature expected by
    :class:`~gpridge.PotentialWrapper`::

        fn(positions, atomic_numbers, forces, box) -> energy

    Positions are written in place on every call, so the same object
    can be inspected after the search completes. When *box* has a
    nonzero row, the cell and ``pbc`` of *atoms* are overwritten too:
    each nonzero row is periodic and each zero row is an open axis,
    the ``gpr_dimer_config_t.cell`` convention (``cellPeriodicAxes`` in
    ``MinImage.h``). An all-zero *box* leaves the cell and ``pbc`` of
    *atoms* as they are.

    Parameters
    ----------
    atoms : ase.Atoms
        An ASE ``Atoms`` object with a calculator attached.  The
        calculator must support ``get_potential_energy()`` and
        ``get_forces()``.

    Returns
    -------
    potential_fn : callable
        A function suitable for passing to :class:`~gpridge.PotentialWrapper`
        or :func:`~gpridge.run_dimer`.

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
        cell = np.asarray(box, dtype=float).reshape(3, 3)
        # cellPeriodicAxes in MinImage.h; gpr_dimer_config_t.cell.
        periodic = np.any(cell != 0.0, axis=1)
        if np.any(periodic):
            atoms.set_cell(cell)
            atoms.set_pbc(periodic)

        energy = atoms.get_potential_energy()
        f = atoms.get_forces()
        forces[:] = f
        return float(energy)

    return _potential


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
    from gpridge._core import AtomsConfiguration, FrozenAndMovingAtoms

    n = len(atoms)
    cfg = AtomsConfiguration()
    cfg.positions = atoms.get_positions().flatten().reshape(1, -1).astype(np.float64)
    cfg.atomic_nrs = np.array(atoms.get_atomic_numbers(), dtype=np.int32).reshape(1, -1)
    cfg.atomic_masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    cfg.id = np.arange(n, dtype=np.uint32).reshape(1, -1)

    frozen = np.zeros((1, n), dtype=np.uint8)
    if frozen_indices is not None:
        for idx in frozen_indices:
            frozen[0, idx] = FrozenAndMovingAtoms.FROZEN_ATOM
    cfg.is_frozen = frozen

    return cfg


def _initialize_ase_config(config, reference_positions, active_distance):
    """Initialize GPRidge's species and pair data for an ASE configuration."""
    import numpy as np
    from gpridge._core import initialize_atoms_config

    species, atom_types = np.unique(config.atomic_nrs.reshape(-1), return_inverse=True)
    initialize_atoms_config(
        config,
        atom_types.astype(np.uint32),
        reference_positions,
        active_distance,
        species.size,
    )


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
    from gpridge._core import Observation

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
