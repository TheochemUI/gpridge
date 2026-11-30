# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""CON I/O through the public readcon and readcon-db APIs.

``.con`` files are read with :func:`readcon.ConTrajectory` and
:func:`readcon.iter_con`, and written with :func:`readcon.write_con`.
An ASE :class:`~ase.Atoms` is produced with
``ase.io.read(path, format='readcon-con')`` (a bare ``.con`` does not
select that format) and built with :meth:`readcon.ConFrame.from_ase`,
which keeps forces; the frame energy is set from the calculator.
XYZ and other chemfiles formats use :func:`readcon.read_chemfiles`.

A directory of endpoint ``.con`` files is a corpus: :meth:`ConCorpus.ingest_directory`
stores it and :meth:`ConCorpus.select` with ``formula`` keeps one exact
composition.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Iterator


def _is_con(path: str) -> bool:
    name = Path(path).name.lower()
    return (
        name.endswith(".con")
        or name.endswith(".convel")
        or name.endswith(".con.gz")
        or name.endswith(".con.zst")
        or name.endswith(".convel.gz")
        or name.endswith(".convel.zst")
    )


def ensure_readcon_format() -> None:
    """Register ``readcon-con`` when the ase-readcon plugin is absent.

    The plugin's entry point wins when it is installed. The fallback
    reader and writer live on this module and call readcon directly.
    """
    from ase.io.formats import IOFormat, ioformats

    if "readcon-con" in ioformats:
        return
    ioformats["readcon-con"] = IOFormat(
        "readcon-con",
        "CON trajectory via readcon",
        "+S",
        __name__,
    )


def _slice_indexes(index: Any, n: int) -> range:
    if isinstance(index, str):
        from ase.utils import string2index

        index = string2index(index)
    if index is None or index == ":":
        index = slice(None)
    if isinstance(index, int):
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError(index)
        return range(index, index + 1)
    if isinstance(index, slice):
        start, stop, step = index.indices(n)
        if step == 0:
            raise ValueError("slice step cannot be zero")
        return range(start, stop, step)
    raise TypeError(f"unsupported index {index!r}")


def without_empty_periodic_axes(atoms: Any) -> Any:
    """Clear periodicity along cell vectors of zero length, in place.

    A ``.con`` file stores a gas-phase molecule with a zero box and no
    periodicity flags, and :meth:`readcon.ConFrame.to_ase` reports such a
    frame periodic along all three axes. A zero lattice vector repeats
    nothing; left periodic, it changes ASE neighbour lists. Returns ``atoms``.
    """
    import numpy as np

    pbc = np.asarray(atoms.pbc, dtype=bool)
    lengths = np.linalg.norm(np.asarray(atoms.cell), axis=1)
    if np.any(pbc & (lengths == 0)):
        atoms.pbc = pbc & (lengths > 0)
    return atoms


def atoms_from_frame(frame: Any) -> Any:
    """:meth:`readcon.ConFrame.to_ase`, non-periodic along zero cell vectors."""
    return without_empty_periodic_axes(frame.to_ase())


def read_readcon_con(filename: Any, index: Any = -1, **kwargs: Any) -> Iterator[Any]:
    """ASE hook for ``format='readcon-con'``. Yields one Atoms per frame."""
    import readcon

    del kwargs
    path = os.fspath(filename)
    traj = readcon.ConTrajectory(path, write_index=False)
    for frame_index in _slice_indexes(index, len(traj)):
        yield atoms_from_frame(traj[frame_index])


def read_atoms(path: Any, index: Any = -1) -> Any:
    """Read a ``.con`` file as ASE Atoms, including stored energy and forces."""
    ensure_readcon_format()
    from ase.io import read

    # The ase-readcon plugin, when installed, reads this format instead of
    # read_readcon_con, so the result is corrected here as well.
    result = read(os.fspath(path), index=index, format="readcon-con")
    if isinstance(result, list):
        return [without_empty_periodic_axes(atoms) for atoms in result]
    return without_empty_periodic_axes(result)


def read_frame_atoms(path: Any, index: int = 0) -> Any:
    """One frame as Atoms.

    A non-negative index is skipped to with :func:`readcon.iter_con`.
    A negative index uses :class:`readcon.ConTrajectory`.
    """
    import readcon

    path = os.fspath(path)
    index = int(index)
    if index < 0:
        return atoms_from_frame(readcon.ConTrajectory(path, write_index=False)[index])
    frames = readcon.iter_con(path, stream=True)
    skipped = frames.skip(index) if index else 0
    frame = next(frames, None)
    if frame is None or skipped < index:
        raise IndexError(index)
    return atoms_from_frame(frame)


def iter_frames(path: Any) -> Any:
    """Stream frames with :func:`readcon.iter_con`."""
    import readcon

    return readcon.iter_con(os.fspath(path), stream=True)


def read_structure(path: Any, index: Any = -1) -> Any:
    """Read ``.con`` via ``format='readcon-con'``, and anything else via chemfiles."""
    path = os.fspath(path)
    if _is_con(path):
        return read_atoms(path, index=index)
    import readcon

    frames = readcon.read_chemfiles(path)
    atoms = [atoms_from_frame(frame) for frame in frames]
    chosen = list(_slice_indexes(index, len(atoms)))
    selected = [atoms[i] for i in chosen]
    if isinstance(index, int) or index is None or index == -1:
        return selected[-1]
    return selected


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _energy_of(atoms: Any) -> float | None:
    calc = getattr(atoms, "calc", None)
    if calc is not None:
        try:
            energy = _finite(atoms.get_potential_energy())
        except Exception:
            energy = None
        if energy is not None:
            return energy
    info = getattr(atoms, "info", None) or {}
    if "energy" in info:
        return _finite(info["energy"])
    return None


def frame_from_atoms(atoms: Any) -> Any:
    """``ConFrame.from_ase`` plus the calculator energy. Forces stay on the frame."""
    import readcon

    frame = readcon.ConFrame.from_ase(atoms)
    energy = _energy_of(atoms)
    if energy is not None:
        frame.set_energy(energy)
    return frame


def write_atoms(path: Any, images: Any, *, append: bool = False) -> None:
    """Write Atoms as CON, keeping a finite energy and the forces."""
    import readcon

    if hasattr(images, "get_positions"):
        images = [images]
    frames = [frame_from_atoms(atoms) for atoms in images]
    readcon.write_con(os.fspath(path), frames, append=append)


def write_readcon_con(
    filename: Any, images: Any, append: bool = False, **kwargs: Any
) -> None:
    """ASE hook for ``format='readcon-con'``. Energy and forces are kept."""
    del kwargs
    write_atoms(filename, images, append=append)


def select_endpoint_frames(
    directory: Any, formula: str | None = None
) -> list[tuple[Path, Any]]:
    """Ingest a directory of endpoint frames and select one exact composition.

    ``formula`` is readcon's composition string, for example ``Cu:2``.
    When it is omitted, the first ingested file's formula is the query.
    The returned frames are the stored CON text, so energy and forces
    survive the round trip. The corpus itself is temporary: the ``.con``
    files remain the copies on disk.
    """
    import tempfile

    import readcon
    import readcon_db

    directory = Path(directory)
    with tempfile.TemporaryDirectory() as tmp:
        corpus = readcon_db.ConCorpus(tmp)
        ingested = corpus.ingest_directory(str(directory))
        if not ingested:
            return []
        if formula is None:
            formula = readcon.read_con(ingested[0][2])[0].composition_formula
        selected = set(corpus.select(formula=formula))
        found: list[tuple[Path, Any]] = []
        for traj_id, n_frames, source in ingested:
            for frame_idx in range(int(n_frames)):
                if (traj_id, frame_idx) not in selected:
                    continue
                text = corpus.get_frame_text(traj_id, frame_idx)
                frame = readcon.read_con_string(text)[0]
                found.append((Path(source), frame))
        del corpus
        return found
