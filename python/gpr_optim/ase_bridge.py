# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""ASE overlay helpers for gpr_optim step / compute surface.

Geometry and oracle wiring shared by :class:`~gpr_optim.neb.GPNEB`,
:mod:`gpr_optim.session`, and optional pyeonclient bridges.

Typical path::

    from gpr_optim.ase_bridge import (
        path_matrix_from_images,
        neb_oracle_from_calculator,
        apply_gpneb_result,
    )
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from gpr_optim._adapters import (
    ase_mic_cell,
    ase_potential as _ase_potential_fn,
    atoms_config_from_ase,
    observation_from_ase,
)
from gpr_optim.errors import InvalidArgumentError

# Re-export adapter names used by overlay callers.
ase_potential = _ase_potential_fn

OracleFn = Callable[[np.ndarray], Tuple[float, np.ndarray]]
"""Signature of an oracle. It takes flat positions and returns the energy and the flat gradient."""


def _ase_fix_indices(atoms: Any) -> List[int]:
    """Sorted ``FixAtoms`` indices on ``atoms`` (empty when none are attached)."""
    constraints = getattr(atoms, "constraints", ()) or ()
    if not constraints:
        return []
    try:
        from ase.constraints import FixAtoms
    except ImportError:
        return []
    fixed: set[int] = set()
    for constraint in constraints:
        if isinstance(constraint, FixAtoms):
            fixed.update(int(i) for i in constraint.get_indices())
    return sorted(fixed)


def require_ase():
    """Import ASE or raise with install hint."""
    try:
        import ase  # noqa: F401
        from ase import Atoms
    except ImportError as exc:
        raise ImportError(
            "ASE is required for gpr_optim.ase_bridge. "
            "Install with: pip/pixi install ase"
        ) from exc
    return Atoms


def path_matrix_from_images(images: Sequence[Any]) -> np.ndarray:
    """Stack ASE Atoms positions into (n_images, 3*n_atoms) float64."""
    if len(images) < 2:
        raise ValueError("path_matrix_from_images needs >= 2 frames")
    rows = [
        np.asarray(img.get_positions(), dtype=np.float64).reshape(-1) for img in images
    ]
    n = rows[0].size
    for i, r in enumerate(rows):
        if r.size != n:
            raise ValueError(f"images[{i}] has {r.size} coords, images[0] has {n}")
    return np.vstack(rows)


def apply_path_matrix(
    images: Sequence[Any],
    path: np.ndarray,
    *,
    energies: Optional[Sequence[float]] = None,
) -> None:
    """Write path matrix rows into ASE Atoms positions (and optional energy info)."""
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2:
        raise ValueError(f"path must be 2D, got shape {path.shape}")
    if path.shape[0] != len(images):
        raise ValueError(
            f"path has {path.shape[0]} rows, images has {len(images)} frames"
        )
    n_atoms = len(images[0])
    if path.shape[1] != 3 * n_atoms:
        raise ValueError(f"path width {path.shape[1]} != 3*n_atoms={3 * n_atoms}")
    for i, atoms in enumerate(images):
        atoms.set_positions(path[i].reshape(n_atoms, 3))
        if energies is not None:
            atoms.info["energy"] = float(energies[i])
        atoms.info["image_index"] = i
        atoms.info["is_endpoint"] = i == 0 or i == len(images) - 1


def images_from_endpoints(
    reactant: Any,
    product: Any,
    n_intermediate: int,
    *,
    path_method: str = "idpp",
    spring_constant: float = 0.1,
    sidpp_alpha: float = 0.33,
) -> List[Any]:
    """Build ASE image list from endpoints via C++ path init.

    Parameters
    ----------
    reactant, product
        ASE Atoms (or objects with get_positions / copy / set_positions).
    n_intermediate
        Number of interior images (excluding endpoints).
    path_method
        linear | idpp | idpp_collective | sidpp | sidpp_geodesic. Another
        name raises :class:`~gpr_optim.errors.InvalidArgumentError`, a
        ``ValueError``.
    """
    from gpr_optim._core import (
        neb_idpp_collective_path,
        neb_idpp_path,
        neb_linear_path,
        neb_sidpp_geodesic_path,
        neb_sidpp_path,
    )

    n_inter = int(n_intermediate)
    if n_inter < 1:
        raise ValueError("n_intermediate must be >= 1")
    R0 = np.asarray(reactant.get_positions(), dtype=np.float64).reshape(-1)
    R1 = np.asarray(product.get_positions(), dtype=np.float64).reshape(-1)
    n_atoms = len(reactant)
    if len(product) != n_atoms:
        raise ValueError("reactant and product atom counts differ")
    frozen = set(_ase_fix_indices(reactant))
    cell = ase_mic_cell(reactant)
    extra_kw: dict[str, Any] = {}
    if frozen:
        extra_kw["moving_atoms"] = [i not in frozen for i in range(n_atoms)]
    if any(c != 0.0 for c in cell):
        extra_kw["cell"] = cell
    method = str(path_method).strip().lower().replace("-", "_")
    if method in ("", "idpp"):
        method = "idpp"
    if method == "linear":
        path = neb_linear_path(R0, R1, n_inter, float(spring_constant), **extra_kw)
    elif method == "idpp":
        path = neb_idpp_path(R0, R1, n_inter, n_atoms, **extra_kw)
    elif method in ("idpp_collective", "collective_idpp", "s_idpp"):
        path = neb_idpp_collective_path(
            R0, R1, n_inter, n_atoms, float(spring_constant), **extra_kw
        )
    elif method == "sidpp":
        path = neb_sidpp_path(
            R0,
            R1,
            n_inter,
            n_atoms,
            float(spring_constant),
            float(sidpp_alpha),
            **extra_kw,
        )
    elif method in ("sidpp_geodesic", "geodesic_sidpp", "geodesic"):
        path = neb_sidpp_geodesic_path(
            R0,
            R1,
            n_inter,
            n_atoms,
            float(spring_constant),
            float(sidpp_alpha),
            **extra_kw,
        )
    else:
        raise InvalidArgumentError(
            f"unknown path_method {path_method!r}; expected "
            "linear|idpp|idpp_collective|sidpp|sidpp_geodesic"
        )
    path = np.asarray(path, dtype=np.float64)
    images: List[Any] = []
    for i in range(path.shape[0]):
        if i == 0:
            atoms = reactant.copy()
        elif i == path.shape[0] - 1:
            atoms = product.copy()
        else:
            atoms = reactant.copy()
        atoms.set_positions(path[i].reshape(n_atoms, 3), apply_constraint=False)
        atoms.info["image_index"] = i
        atoms.info["is_endpoint"] = i == 0 or i == path.shape[0] - 1
        images.append(atoms)
    return images


def neb_oracle_from_calculator(
    template: Any,
    calculator: Any,
    *,
    gp: Any = None,
    observers: Any = None,
    moving_indices: Optional[Sequence[int]] = None,
) -> OracleFn:
    """Build ``(positions_flat) -> (energy, gradient)`` for ``gp_neb`` / ``run_ocineb``.

    Gradient is ``-forces`` (C++ NEB convention). When *gp* is given, each
    evaluation is appended via ``gp.add_evaluated_observation``. When
    *observers* (a :class:`gpr_optim._observers.OracleObservers`) is given,
    each evaluation is reported to it.
    """
    n_atoms = len(template)
    base_positions = np.asarray(template.get_positions(), dtype=np.float64).copy()
    moving = (
        np.asarray(moving_indices, dtype=int) if moving_indices is not None else None
    )
    packed = moving is not None and moving.size < n_atoms

    def _oracle(positions_flat):
        flat = np.asarray(positions_flat, dtype=np.float64).reshape(-1)
        atoms = template.copy()
        if packed and flat.size == 3 * moving.size:
            full = base_positions.copy()
            full[moving] = flat.reshape(moving.size, 3)
            atoms.set_positions(full, apply_constraint=False)
            pack_grad = True
        elif flat.size == 3 * n_atoms:
            atoms.set_positions(flat.reshape(n_atoms, 3), apply_constraint=False)
            pack_grad = False
        else:
            raise ValueError(
                f"oracle received {flat.size} coordinates for {n_atoms} atoms"
            )
        atoms.calc = calculator
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), dtype=np.float64).copy()
        if gp is not None:
            gp.add_evaluated_observation(atoms, energy, forces)
        if observers is not None:
            observers.notify(atoms, energy, forces)
        if pack_grad:
            grad = (-forces[moving]).reshape(-1).astype(np.float64)
        else:
            grad = (-forces).reshape(-1).astype(np.float64)
        return energy, grad

    return _oracle


def dimer_force_fn_from_calculator(
    template: Any,
    calculator: Any,
    *,
    gp: Any = None,
    observers: Any = None,
):
    """``PotentialWrapper`` callback: writes forces in place, returns energy.

    *gp* and *observers* receive each evaluation as in
    :func:`neb_oracle_from_calculator`.
    """

    def _force_callback(positions, atomic_numbers, forces, box):
        local = template.copy()
        local.set_positions(
            np.asarray(positions, dtype=np.float64), apply_constraint=False
        )
        local.calc = calculator
        energy = float(local.get_potential_energy())
        force_values = np.asarray(local.get_forces(), dtype=np.float64)
        forces[...] = force_values
        if gp is not None:
            gp.add_evaluated_observation(local, energy, force_values)
        if observers is not None:
            observers.notify(local, energy, force_values)
        return energy

    return _force_callback


def apply_gpneb_result(images: Sequence[Any], result: Any) -> None:
    """Push ``GPNEBResult`` geometries and energies into ASE images."""
    n = len(images)
    if n == 0:
        return
    n_atoms = len(images[0])
    frozen = _ase_fix_indices(images[0])
    moving = np.setdiff1d(np.arange(n_atoms), frozen).astype(int)
    energies = result.image_energies()
    for i in range(n):
        positions = np.asarray(result.image_positions(i), dtype=np.float64).reshape(-1)
        if positions.size == 3 * n_atoms:
            images[i].set_positions(
                positions.reshape(n_atoms, 3), apply_constraint=False
            )
        elif frozen and positions.size == 3 * moving.size:
            full = np.asarray(images[i].get_positions(), dtype=np.float64).copy()
            full[moving] = positions.reshape(moving.size, 3)
            images[i].set_positions(full, apply_constraint=False)
        else:
            images[i].set_positions(positions.reshape(-1, 3))
        images[i].info["energy"] = float(energies[i])
        images[i].info["image_index"] = i
        images[i].info["is_endpoint"] = i == 0 or i == n - 1


def make_atoms_configuration(
    atoms: Any,
    *,
    gp_params: Optional[dict] = None,
    frozen_indices=None,
):
    """Build and fully initialize :class:`AtomsConfiguration` for gp_neb."""
    from gpr_optim._api import default_gpr_parameters
    from gpr_optim._core import initialize_atoms_config

    if gp_params is None:
        gp_params = default_gpr_parameters()
    if frozen_indices is None:
        detected = _ase_fix_indices(atoms)
        if detected:
            frozen_indices = detected
    ac = atoms_config_from_ase(atoms, frozen_indices=frozen_indices)
    if gp_params.get("gp_nonperiodic", False):
        ac.cell = [0.0] * 9
    atom_types = atoms.get_atomic_numbers().tolist()
    unique_types = sorted(set(atom_types))
    type_map = {t: i for i, t in enumerate(unique_types)}
    mapped = np.array([type_map[t] for t in atom_types], dtype=np.uint32)
    initialize_atoms_config(
        ac,
        mapped,
        ac.positions.copy(),
        float(gp_params.get("actdist_fro", -1.0)),
        len(unique_types),
    )
    return ac


__all__ = [
    "OracleFn",
    "ase_potential",
    "atoms_config_from_ase",
    "observation_from_ase",
    "require_ase",
    "path_matrix_from_images",
    "apply_path_matrix",
    "images_from_endpoints",
    "neb_oracle_from_calculator",
    "dimer_force_fn_from_calculator",
    "apply_gpneb_result",
    "make_atoms_configuration",
]
