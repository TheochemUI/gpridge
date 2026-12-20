# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Optional pyeonclient Matter overlay for gpridge.

No hard dependency on pyeonclient. Uses duck-typing on objects that expose
``positions`` (n,3), ``atomic_numbers``, and optionally ``cell`` / ``masses``,
matching pyeonclient.Matter nanobind surface.

When pyeonclient is installed, preferred ASE converters from
``pyeonclient.ase_bridge`` are used for Matter <-> ASE.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np


def pyeonclient_available() -> bool:
    """Return whether ``pyeonclient`` can be imported."""
    try:
        import pyeonclient  # noqa: F401

        return True
    except ImportError:
        return False


def _positions_n3(obj: Any) -> np.ndarray:
    pos = getattr(obj, "positions", None)
    if pos is None and hasattr(obj, "get_positions"):
        pos = obj.get_positions()
    if pos is None:
        raise TypeError(
            f"{type(obj)!r} has no positions / get_positions (not Matter/Atoms)"
        )
    arr = np.asarray(pos, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size % 3 != 0:
            raise ValueError("flat positions length not divisible by 3")
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"positions must be (n,3), got {arr.shape}")
    return arr


def _atomic_numbers(obj: Any) -> np.ndarray:
    z = getattr(obj, "atomic_numbers", None)
    if z is None and hasattr(obj, "get_atomic_numbers"):
        z = obj.get_atomic_numbers()
    if z is None:
        raise TypeError(f"{type(obj)!r} has no atomic_numbers")
    return np.asarray(z, dtype=np.int32).reshape(-1)


def matter_positions_flat(matter: Any) -> np.ndarray:
    """Flat 3*N Cartesian positions from Matter or ASE Atoms."""
    return _positions_n3(matter).reshape(-1).astype(np.float64)


def matter_to_ase(
    matter: Any,
    *,
    calculator: Any = None,
    pbc: Optional[bool] = None,
) -> Any:
    """Convert pyeonclient Matter (or duck-type) to ``ase.Atoms``.

    Prefer ``pyeonclient.ase_bridge.matter_to_ase`` when available.
    """
    if pyeonclient_available():
        try:
            from pyeonclient.ase_bridge import matter_to_ase as _m2a

            atoms = _m2a(matter, pbc=pbc)
            if calculator is not None:
                atoms.calc = calculator
            return atoms
        except (ImportError, TypeError, AttributeError):
            pass

    from gpridge.ase_bridge import require_ase

    Atoms = require_ase()
    pos = _positions_n3(matter)
    numbers = _atomic_numbers(matter)
    if numbers.size != pos.shape[0]:
        raise ValueError("atomic_numbers length != n_atoms")
    cell = getattr(matter, "cell", None)
    kwargs = {}
    if cell is not None:
        cell_a = np.asarray(cell, dtype=np.float64)
        if cell_a.size == 9:
            cell_a = np.ascontiguousarray(cell_a.reshape(3, 3))
        if getattr(cell_a, "shape", None) == (3, 3) and not np.all(np.isfinite(cell_a)):
            raise ValueError("cell contains a non-finite component")
        # A zero row is an open axis. An all-zero matrix is not a cell.
        if pbc is None and getattr(cell_a, "shape", None) == (3, 3):
            derived = np.any(cell_a != 0.0, axis=1)
            if bool(np.any(derived)):
                pbc = derived
            else:
                cell_a = None
        if cell_a is not None:
            kwargs["cell"] = cell_a
            if pbc is None:
                kwargs["pbc"] = True
            else:
                kwargs["pbc"] = pbc
    elif pbc is not None:
        kwargs["pbc"] = pbc
    atoms = Atoms(numbers=numbers, positions=pos, **kwargs)
    masses = getattr(matter, "masses", None)
    if masses is not None:
        atoms.set_masses(np.asarray(masses, dtype=np.float64).reshape(-1))
    if calculator is not None:
        atoms.calc = calculator
    return atoms


def ase_to_matter(
    atoms: Any,
    potential: Any = None,
    parameters: Any = None,
) -> Any:
    """Build pyeonclient Matter from ASE Atoms (requires pyeonclient)."""
    if not pyeonclient_available():
        raise ImportError(
            "ase_to_matter requires pyeonclient "
            "(build eOn with -Dwith_pyeonclient=true)"
        )
    from pyeonclient.ase_bridge import ase_to_matter as _a2m

    return _a2m(atoms, potential=potential, parameters=parameters)


def path_matrix_from_matters(matters: Sequence[Any]) -> np.ndarray:
    """Stack Matter (or Atoms) frames to (n, 3*n_atoms)."""
    if len(matters) < 2:
        raise ValueError("path_matrix_from_matters needs >= 2 frames")
    rows = [matter_positions_flat(m) for m in matters]
    n = rows[0].size
    for i, r in enumerate(rows):
        if r.size != n:
            raise ValueError(f"frame {i} coord size {r.size} != {n}")
    return np.vstack(rows)


def apply_path_matrix_to_matters(
    matters: Sequence[Any],
    path: np.ndarray,
) -> None:
    """Write path matrix into Matter/Atoms positions in place."""
    path = np.asarray(path, dtype=np.float64)
    if path.ndim == 3 and path.shape[-1] == 3:
        path = np.ascontiguousarray(path).reshape(path.shape[0], -1)
    if path.ndim != 2:
        raise ValueError(f"path must be 2D, got shape {path.shape}")
    if path.shape[0] != len(matters):
        raise ValueError(f"path rows {path.shape[0]} != n_matters {len(matters)}")
    if path.shape[1] % 3 != 0:
        raise ValueError(f"path width {path.shape[1]} is not a multiple of 3")
    width_atoms = path.shape[1] // 3
    for i, m in enumerate(matters):
        current = _positions_n3(m).shape[0]
        if current != width_atoms:
            raise ValueError(
                f"frame {i} has {current} atoms, path width implies {width_atoms}"
            )
    for i, m in enumerate(matters):
        n3 = path[i]
        n_atoms = width_atoms
        if hasattr(m, "positions") and not hasattr(m, "set_positions"):
            # pyeonclient Matter: property setter
            m.positions = n3.reshape(n_atoms, 3)
        elif hasattr(m, "set_positions"):
            m.set_positions(n3.reshape(n_atoms, 3))
        else:
            raise TypeError(f"cannot set positions on {type(m)!r}")


def images_from_matters(
    initial: Any,
    final: Any,
    n_intermediate: int,
    *,
    calculator: Any = None,
    path_method: str = "idpp",
    spring_constant: float = 0.1,
    sidpp_alpha: float = 0.33,
) -> List[Any]:
    """Matter endpoints -> ASE image list via C++ path init (overlay entry)."""
    from gpridge.ase_bridge import images_from_endpoints

    r = matter_to_ase(initial, calculator=calculator)
    p = matter_to_ase(final, calculator=calculator)
    return images_from_endpoints(
        r,
        p,
        n_intermediate,
        path_method=path_method,
        spring_constant=spring_constant,
        sidpp_alpha=sidpp_alpha,
    )


def oracle_from_matter_potential(
    matter: Any,
    *,
    gp: Any = None,
    template_atoms: Any = None,
) -> Any:
    """Oracle callback using Matter's potential (evaluate energy/forces).

    Prefers evaluating through a bound ASE calculator when present on a
    template Atoms. Otherwise uses Matter.potential_energy / forces if exposed.
    """
    from gpridge.ase_bridge import neb_oracle_from_calculator

    if template_atoms is not None and getattr(template_atoms, "calc", None) is not None:
        return neb_oracle_from_calculator(template_atoms, template_atoms.calc, gp=gp)

    atoms = matter_to_ase(matter)
    calc = getattr(atoms, "calc", None)
    if calc is not None:
        return neb_oracle_from_calculator(atoms, calc, gp=gp)

    # Fallback: Matter methods (getPotentialEnergy style via properties)
    n_atoms = _positions_n3(matter).shape[0]
    template = matter

    def _oracle(positions_flat):
        pos = np.asarray(positions_flat, dtype=np.float64).reshape(n_atoms, 3)
        previous = np.array(_positions_n3(template), dtype=np.float64, copy=True)
        template.positions = pos
        try:
            energy = float(template.potential_energy)
            forces = np.array(np.asarray(template.forces), dtype=np.float64, copy=True)
            if forces.size != pos.size:
                raise ValueError(f"forces size {forces.size} != 3*n_atoms={pos.size}")
            if gp is not None:
                observed = matter_to_ase(template)
                gp.add_evaluated_observation(observed, energy, forces)
        finally:
            template.positions = previous
        return energy, (-forces).reshape(-1).astype(np.float64)

    return _oracle


__all__ = [
    "pyeonclient_available",
    "matter_positions_flat",
    "matter_to_ase",
    "ase_to_matter",
    "path_matrix_from_matters",
    "apply_path_matrix_to_matters",
    "images_from_matters",
    "oracle_from_matter_potential",
]
