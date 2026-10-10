#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "readcon>=0.14.9"]
# ///
"""ctypes wrapper for the EAM CuH2 potential (subprojects/fortcuh2).

Exposes the Fortran C-binding
  c_force_eam(natms(2), ndim, box(3), R(ndim), F(ndim), U(1))
(eam_isoc.f90) as a Python force function compatible with the gpr_optim
PotentialWrapper(ForceFn). Atoms are ordered Cu-first then H (natms = [nCu,nH]),
positions flat [x0,y0,z0, x1,y1,z1, ...].

Run standalone (`./cuh2_potential.py [--lib path]`) to self-validate finite
energies on the flat slab and the generated stepped initial/final/saddle.
"""

from __future__ import annotations

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np

CELL = (15.3455999999999992, 21.7020000000000017, 100.0)


def find_libfortcuh2(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit)
    repo = Path(__file__).resolve().parents[4]
    cands = sorted(repo.glob("**/subprojects/fortcuh2/libfortcuh2.so"))
    cands = [c for c in cands if not any(part.startswith(".") for part in c.parts)]
    if not cands:
        raise FileNotFoundError(
            "libfortcuh2.so not found; build a meson dir or pass --lib"
        )
    return cands[0]


class CuH2Potential:
    """EAM CuH2 force evaluator. natms = (n_cu, n_h); positions Cu-first."""

    def __init__(
        self,
        n_cu: int,
        n_h: int,
        lib: str | None = None,
        box: tuple[float, float, float] = CELL,
    ) -> None:
        self.n_cu = int(n_cu)
        self.n_h = int(n_h)
        self.box = np.asarray(box, dtype=np.float64)
        self._lib = ct.CDLL(str(find_libfortcuh2(lib)))
        self._f = self._lib.c_force_eam
        self._f.restype = None
        self._f.argtypes = [
            ct.POINTER(ct.c_int),  # natms(2)
            ct.c_int,  # ndim (by value)
            ct.POINTER(ct.c_double),  # box(3)
            ct.POINTER(ct.c_double),  # R(ndim)
            ct.POINTER(ct.c_double),  # F(ndim)
            ct.POINTER(ct.c_double),  # U(1)
        ]

    def energy_forces(self, positions: np.ndarray) -> tuple[float, np.ndarray]:
        """positions: (natoms, 3) or (3*natoms,), Cu-first then H."""
        R = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1)
        ndim = R.size
        assert ndim == 3 * (self.n_cu + self.n_h), (
            f"ndim {ndim} != 3*({self.n_cu}+{self.n_h})"
        )
        natms = (ct.c_int * 2)(self.n_cu, self.n_h)
        box = (ct.c_double * 3)(*self.box.tolist())
        F = (ct.c_double * ndim)()
        U = (ct.c_double * 1)()
        self._f(
            natms, ct.c_int(ndim), box, R.ctypes.data_as(ct.POINTER(ct.c_double)), F, U
        )
        return float(U[0]), np.frombuffer(F, dtype=np.float64).reshape(-1, 3).copy()


def _read_con(path: Path) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Return (positions Cu-first-then-H, n_cu, n_h, box(3)) from an eOn .con.

    Species counts come from atom symbols on the first frame. The box is that
    frame's cell lengths.
    """
    import readcon

    frames = readcon.read_con(str(path))
    if not frames:
        raise ValueError(f"no frames in {path}")
    frame = frames[0]
    n_atoms = len(frame.atoms)
    coords = np.asarray(frame.coords_array(), dtype=np.float64)
    if coords.shape != (n_atoms, 3):
        raise ValueError(f"coordinate shape {coords.shape} for {n_atoms} atoms")
    symbols = [atom.symbol for atom in frame.atoms]
    cu = np.array([sym == "Cu" for sym in symbols], dtype=bool)
    h = np.array([sym == "H" for sym in symbols], dtype=bool)
    n_cu = int(cu.sum())
    n_h = int(h.sum())
    if n_cu + n_h != n_atoms:
        raise ValueError(f"{path} has {n_atoms} atoms, {n_cu} Cu and {n_h} H")
    positions = np.ascontiguousarray(np.concatenate((coords[cu], coords[h]), axis=0))
    box = np.asarray(frame.cell, dtype=np.float64).reshape(3).copy()
    return positions, n_cu, n_h, box


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=None)
    args = ap.parse_args()
    here = Path(__file__).resolve().parent

    print(f"libfortcuh2: {find_libfortcuh2(args.lib)}")
    ok = True
    for name in ("initial", "final", "saddle_guess"):
        con = here / "inputs" / f"{name}.con"
        if not con.exists():
            print(f"  {name}: MISSING ({con}) -- run make_geometry.py first")
            ok = False
            continue
        pos, n_cu, n_h, box = _read_con(con)
        pot = CuH2Potential(n_cu, n_h, lib=args.lib, box=tuple(box))
        U, F = pot.energy_forces(pos)
        fmax = float(np.abs(F).max())
        finite = np.isfinite(U) and np.isfinite(F).all()
        print(
            f"  {name:13s}: n_cu={n_cu} n_h={n_h}  U={U:.6f} eV  "
            f"|F|max={fmax:.4f}  finite={finite}"
        )
        ok = ok and finite
    print("OK" if ok else "FAILED (non-finite or missing inputs)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
