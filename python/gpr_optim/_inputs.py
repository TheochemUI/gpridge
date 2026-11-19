# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Starting points for the one-call searches.

:func:`as_atoms` and :func:`as_images` turn what a user has at hand into
``ase.Atoms``: an ``Atoms`` object, a ``.con``, ``.xyz`` or other ASE file,
or a raw array together with a species list. A file is read with readcon when
its first frame parses as a ``.con`` frame, whatever its name, and with ASE
otherwise. Every failure raises
:class:`~gpr_optim.errors.InvalidArgumentError` (or ``FileNotFoundError``
for a missing file) and names the argument and the fix.

Positions are in Angstrom, as in ASE.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from gpr_optim.errors import InvalidArgumentError

_CON_SUFFIXES = (".con", ".convel")


def is_geometry(obj: Any) -> bool:
    """True for an ``ase.Atoms``-like object."""
    return hasattr(obj, "get_positions") and hasattr(obj, "get_atomic_numbers")


def _is_path(obj: Any) -> bool:
    return isinstance(obj, (str, os.PathLike))


def _require_ase():
    try:
        import ase  # noqa: F401
        from ase import Atoms
    except ImportError as exc:
        raise ImportError(
            "ASE is required for the one-call searches; install it with "
            "`pip install ase`"
        ) from exc
    return Atoms


def _readcon():
    try:
        import readcon
    except ImportError:
        return None
    return readcon


def _con_frames(readcon: Any, path: str, argument: str) -> list:
    try:
        return [frame.to_ase() for frame in readcon.read_all_frames(path)]
    except (OSError, ValueError) as exc:
        raise InvalidArgumentError(
            f"{argument}: readcon could not read {path!r} as a .con file "
            f"({exc}); check that the file is a complete .con or .convel "
            "file, or pass another structure format"
        ) from exc


def _looks_like_con(readcon: Any, path: str) -> bool:
    """True when the first frame of the file parses as a .con frame."""
    try:
        readcon.read_first_frame(path)
    except (OSError, RuntimeError, ValueError):
        return False
    return True


def read_frames_with_results(path: Any, argument: str) -> list:
    """Every frame of a structure file, with stored energies and forces kept.

    The format comes from the content when readcon is installed: a file whose
    first frame parses as a .con frame is read with readcon whatever its
    name. A name that ends in ``.con`` or ``.convel`` must parse, and an
    error names the file. Any other file goes to ``ase.io.read``.
    """
    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{argument}: the file {path!r} does not exist; pass the path of "
            "a .con, .xyz or other ASE-readable structure file"
        )
    readcon = _readcon()
    if path.lower().endswith(_CON_SUFFIXES):
        if readcon is None:
            raise ImportError(
                f"{argument}: reading {path!r} needs the readcon package; "
                "install it with `pip install readcon`, or convert the file "
                "to .xyz"
            )
        frames = _con_frames(readcon, path, argument)
    elif readcon is not None and _looks_like_con(readcon, path):
        frames = _con_frames(readcon, path, argument)
    else:
        _require_ase()
        from ase import io

        try:
            read = io.read(path, index=":")
        except Exception as exc:
            raise InvalidArgumentError(
                f"{argument}: ASE could not read {path!r} ({exc}); pass a "
                "structure file with a known extension such as .con, .xyz "
                "or .traj"
            ) from exc
        frames = list(read) if isinstance(read, list) else [read]
    if not frames:
        raise InvalidArgumentError(f"{argument}: the file {path!r} holds no frames")
    return frames


def _read_frames(path: Any, argument: str) -> list:
    """Every frame of a structure file as ``Atoms`` with no calculator."""
    frames = read_frames_with_results(path, argument)
    for frame in frames:
        frame.calc = None
    return frames


def _from_array(
    obj: Any,
    species: Sequence | None,
    cell: Any,
    pbc: Any,
    argument: str,
):
    Atoms = _require_ase()
    try:
        positions = np.asarray(obj, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidArgumentError(
            f"{argument}: expected ase.Atoms, a structure file path or an "
            f"array of positions in Angstrom; got {type(obj).__name__}"
        ) from exc
    if species is None:
        raise InvalidArgumentError(
            f"{argument} is a raw array, which carries no elements; pass "
            "species=['Cu', 'Cu', ...] (symbols or atomic numbers, one per "
            "atom) or pass ase.Atoms instead"
        )
    if positions.ndim == 1 and positions.size % 3 == 0:
        positions = positions.reshape(-1, 3)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise InvalidArgumentError(
            f"{argument} must have shape (n_atoms, 3) or (3 * n_atoms,) in "
            f"Angstrom; got shape {tuple(positions.shape)}"
        )
    if isinstance(species, str):
        symbols: Any = species
    else:
        symbols = list(species)
    try:
        if not isinstance(symbols, str) and all(
            isinstance(s, (int, np.integer)) for s in symbols
        ):
            atoms = Atoms(numbers=[int(s) for s in symbols])
        else:
            atoms = Atoms(symbols=symbols)
    except Exception as exc:
        raise InvalidArgumentError(
            f"species could not be read as chemical symbols or atomic numbers "
            f"({exc}); pass for example species=['Cu', 'Cu']"
        ) from exc
    if len(atoms) != len(positions):
        raise InvalidArgumentError(
            f"species lists {len(atoms)} atoms but {argument} has "
            f"{len(positions)} rows; they must match one to one"
        )
    atoms.set_positions(positions)
    if cell is not None:
        atoms.set_cell(cell)
    atoms.set_pbc(False if pbc is None else pbc)
    return atoms


def as_atoms(
    obj: Any,
    *,
    argument: str = "start",
    species: Sequence | None = None,
    cell: Any = None,
    pbc: Any = None,
):
    """One geometry as a calculator-free copy of ``ase.Atoms``.

    ``obj`` is an ``Atoms`` object, the path of a structure file (the first
    frame is used), or an array of positions with ``species``. ``cell`` and
    ``pbc`` apply to arrays only; an ``Atoms`` object or a file brings its
    own.
    """
    if is_geometry(obj):
        atoms = obj.copy()
        atoms.calc = None
        return atoms
    if _is_path(obj):
        return _read_frames(obj, argument)[0]
    return _from_array(obj, species, cell, pbc, argument)


def _is_band_of_geometries(obj: Any) -> bool:
    if not isinstance(obj, (list, tuple)) or not obj:
        return False
    return all(is_geometry(item) or _is_path(item) for item in obj)


def as_images(
    obj: Any,
    *,
    argument: str = "reactant",
    species: Sequence | None = None,
    cell: Any = None,
    pbc: Any = None,
) -> list | None:
    """A band of geometries, or ``None`` when ``obj`` is a single geometry.

    A band is a list or tuple of ``Atoms`` or file paths, a file with more
    than one frame, or a positions array of shape ``(n_images, n_atoms, 3)``
    with ``species``.
    """
    if _is_band_of_geometries(obj):
        return [
            as_atoms(item, argument=f"{argument}[{i}]") for i, item in enumerate(obj)
        ]
    if _is_path(obj):
        frames = _read_frames(obj, argument)
        return frames if len(frames) > 1 else None
    if is_geometry(obj):
        return None
    try:
        array = np.asarray(obj, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.ndim == 3:
        return [
            _from_array(frame, species, cell, pbc, f"{argument}[{i}]")
            for i, frame in enumerate(array)
        ]
    return None


def check_same_system(images: Sequence, argument: str) -> None:
    """Raise unless every image holds the same atoms in the same order."""
    first = np.asarray(images[0].get_atomic_numbers())
    for i, image in enumerate(images[1:], start=1):
        numbers = np.asarray(image.get_atomic_numbers())
        if numbers.shape != first.shape:
            raise InvalidArgumentError(
                f"{argument}[{i}] has {numbers.size} atoms but {argument}[0] "
                f"has {first.size}; every image needs the same atoms"
            )
        if not np.array_equal(numbers, first):
            raise InvalidArgumentError(
                f"{argument}[{i}] orders its elements differently from "
                f"{argument}[0]; reorder the atoms so that atom k is the "
                "same element in every image"
            )


def fixed_atom_indices(atoms: Any) -> list[int]:
    """Indices held by ``FixAtoms``; any other constraint raises."""
    from ase.constraints import FixAtoms

    fixed: set[int] = set()
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise InvalidArgumentError(
                f"the geometry carries a {type(constraint).__name__} "
                "constraint, which the search cannot honour; only FixAtoms "
                "is supported, so remove the constraint"
            )
        fixed.update(int(i) for i in constraint.index)
    return sorted(fixed)


def positions_of(images: Sequence) -> np.ndarray:
    """Positions of every image, shape ``(n_images, n_atoms, 3)``."""
    return np.stack([np.asarray(a.get_positions(), dtype=np.float64) for a in images])
