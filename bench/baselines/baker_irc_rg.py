#!/usr/bin/env python3
"""Drive rgsaddle IrcSession on Baker cells with uma-s-1p1 omol.

The surface is the same calculator the Baker endpoint relaxer uses.
The stepper is rgsaddle: librgsaddle IrcSession (GS2 and Morokuma) through
the C ABI. Each branch is Kabsch-RMSD'd against endpoints-uma.

Charge and spin come from BAKER_CHARGE_SPIN. fmax is the Baker
production value 0.0514221 eV/A.

Usage (pixi scalapack: torch + vesin + ase; AOTI .pt2, no fairchem)::

  pixi run -e scalapack python bench/baselines/baker_irc_rg.py \\
      --saddle-dir bench_data/baker/reference_saddles \\
      --endpoints-dir bench_data/baker/endpoints-uma \\
      --pt2-dir bench_data/uma \\
      --lib /path/to/librgsaddle.so \\
      --labels 01_hcn 03_h2co --kind both

  pixi run -e scalapack python bench/baselines/baker_irc_rg.py \\
      --lib /path/to/librgsaddle.so --self-test

``--lib`` defaults to ``default_rgsaddle_library()``.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from ctypes import (
    CFUNCTYPE,
    POINTER,
    c_double,
    c_int32,
    c_int64,
    c_uint32,
    c_uint64,
    c_void_p,
)
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def _force_gate():
    """Load the optional extension only after selecting the C library."""
    try:
        from rgsaddle import ForceGate
    except ImportError:
        import enum

        # rgsaddle_force_gate_t for environments with only the C library.
        class ForceGate(enum.IntEnum):
            L2_NORM = 0
            LINF_NORM = 1
            MAX_FORCE_ON_ATOM = 2

    return ForceGate


sys.path.insert(0, str(Path(__file__).resolve().parent))
from relax_baker_endpoints_uma import (  # noqa: E402
    BAKER_CHARGE_SPIN,
    DEFAULT_CHARGE_SPIN,
    kabsch_rmsd,
)

# Only HCN keeps its historical package name (export_baker_uma_aoti).
AOTI_PACKAGE_LABEL = {"01_hcn": "hcn"}


def baker_uma_aoti_package_label(label: str) -> str:
    return AOTI_PACKAGE_LABEL.get(str(label), str(label))


RGSADDLE_OK = 0
RGSADDLE_SURFACE_FAILED = -6
# ABI 2.74 defines the IRC fields through eigen_kind. Configurations
# before minor 35 interpret kind 0 as the full sphere about the last point.
RGSADDLE_CONFIG_ABI = (2, 74)
RGSADDLE_TRACE_MINOR = 84
RGSADDLE_IRC_GS2 = 0
RGSADDLE_IRC_MOROKUMA = 1
RGSADDLE_IRC_FORWARD = 0
RGSADDLE_IRC_REVERSE = 1
FMAX = 0.0514221
KIND_CODE = {"gs2": RGSADDLE_IRC_GS2, "morokuma": RGSADDLE_IRC_MOROKUMA}


class Version(ctypes.Structure):
    _fields_ = [("major", c_uint32), ("minor", c_uint32)]


class SurfaceRequest(ctypes.Structure):
    _fields_ = [
        ("version", Version),
        ("flags", c_uint64),
        ("n_images", c_int64),
        ("n_atoms", c_int64),
        ("positions", POINTER(c_double)),
        ("energies", POINTER(c_double)),
        ("gradients", POINTER(c_double)),
        ("image", c_int64),
    ]


class IrcConfig(ctypes.Structure):
    _fields_ = [
        ("version", Version),
        ("flags", c_uint64),
        ("dx", c_double),
        ("force_tol", c_double),
        ("force_gate", c_int32),
        ("max_move", c_double),
        ("max_inner", c_int64),
        ("kind", c_int32),
        ("direction", c_int32),
        ("kick", c_double),
        ("max_step", c_double),
        ("min_step", c_double),
        ("dr", c_double),
        ("krylov_dim", c_int64),
        ("eigen_kind", c_int32),
    ]


class MinModeConfig(ctypes.Structure):
    _fields_ = [
        ("version", Version),
        ("flags", c_uint64),
        ("kind", c_int32),
        ("method", c_int32),
        ("dr", c_double),
        ("rotation_tol", c_double),
        ("max_rotations", c_int64),
        ("krylov_dim", c_int64),
        ("force_tol", c_double),
        ("max_move", c_double),
        ("rotation_angle_tol", c_double),
        ("difference", c_int32),
        ("reserved", c_int32),
    ]


RGSADDLE_MINMODE_LANCZOS = 1
RGSADDLE_METHOD_LBFGS = 1


class Report(ctypes.Structure):
    _fields_ = [
        ("version", Version),
        ("flags", c_uint64),
        ("status", c_int32),
        ("evaluations", c_int32),
        ("max_force", c_double),
        ("ci_index", c_int64),
        ("iteration", c_int64),
        ("curvature", c_double),
        ("rotations", c_int64),
    ]


SurfaceFn = CFUNCTYPE(c_int32, c_void_p, POINTER(SurfaceRequest))
SampleFn = CFUNCTYPE(
    c_int32, c_void_p, c_int64, POINTER(c_double), c_double, POINTER(Report)
)


def _shared_object_name(stem: str) -> str:
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    return stem + suffix


def _mapped_object_paths() -> list[str]:
    """Absolute paths of shared objects the process has already mapped."""
    if sys.platform.startswith("linux"):
        return _mapped_object_paths_linux()
    if sys.platform == "darwin":
        return _mapped_object_paths_darwin()
    return []


def _mapped_object_paths_linux() -> list[str]:
    try:
        text = Path("/proc/self/maps").read_text(errors="replace")
    except OSError:
        return []
    paths: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) < 6:
            continue
        raw = parts[5]
        if raw.startswith("["):
            continue
        deleted = " (deleted)"
        if raw.endswith(deleted):
            raw = raw[: -len(deleted)]
        if raw in seen:
            continue
        seen.add(raw)
        paths.append(raw)
    return paths


def _mapped_object_paths_darwin() -> list[str]:
    try:
        dyld = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    except OSError:
        return []
    count = dyld._dyld_image_count
    count.restype = ctypes.c_uint32
    count.argtypes = []
    image = dyld._dyld_get_image_name
    image.restype = ctypes.c_char_p
    image.argtypes = [ctypes.c_uint32]
    paths: list[str] = []
    seen: set[str] = set()
    for index in range(int(count())):
        raw = image(index)
        if not raw:
            continue
        path = os.fsdecode(raw)
        if path in seen:
            continue
        seen.add(path)
        paths.append(path)
    return paths


def _mapped_file(basename: str) -> Path | None:
    for raw in _mapped_object_paths():
        path = Path(raw)
        name = path.name
        if name != basename and not name.startswith(basename + "."):
            continue
        if path.is_file():
            return path.resolve()
    return None


def _import_gpridge():
    """Import ``gpridge`` and its compiled extension.

    The extension links librgsaddle (DT_NEEDED, ``$ORIGIN`` RUNPATH).
    Importing it maps that library before this driver asks for the soname.
    """
    try:
        import gpridge
    except (ImportError, OSError):
        return None
    try:
        import gpridge._core  # noqa: F401
    except (ImportError, OSError):
        pass
    return gpridge


def default_rgsaddle_library() -> str:
    """Path of the librgsaddle this driver opens.

    ``RGSADDLE_LIBRARY`` names an explicit file. Otherwise the driver
    imports ``gpridge`` and returns the librgsaddle that import mapped.
    A wheel copy beside the package is the next candidate, then a sibling
    of the loaded ``libgpridge`` or ``libgpr_engine``. The bare soname
    is the last resort.
    """
    explicit = os.environ.get("RGSADDLE_LIBRARY")
    if explicit:
        return explicit
    soname = _shared_object_name("librgsaddle")
    gpridge = _import_gpridge()
    mapped = _mapped_file(soname)
    if mapped is not None:
        return str(mapped)
    package_file = getattr(gpridge, "__file__", None)
    if package_file:
        packaged = Path(package_file).resolve().parent / soname
        if packaged.is_file():
            return str(packaged)
    for stem in ("libgpridge", "libgpr_engine"):
        loaded = _mapped_file(_shared_object_name(stem))
        if loaded is None:
            continue
        sibling = loaded.parent / soname
        if sibling.is_file():
            return str(sibling)
    return soname


def load_lib(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.rgsaddle_abi_version.restype = c_int32
    lib.rgsaddle_abi_version.argtypes = []
    stated_version(lib)
    lib.rgsaddle_irc_create.restype = c_void_p
    lib.rgsaddle_irc_create.argtypes = [
        POINTER(IrcConfig),
        c_int64,
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
    ]
    lib.rgsaddle_irc_create_from_surface.restype = c_void_p
    lib.rgsaddle_irc_create_from_surface.argtypes = [
        POINTER(IrcConfig),
        c_int64,
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        SurfaceFn,
        c_void_p,
    ]
    lib.rgsaddle_irc_trace.restype = c_int32
    lib.rgsaddle_irc_trace.argtypes = [
        c_void_p,
        SurfaceFn,
        c_void_p,
        c_int64,
        SampleFn,
        c_void_p,
    ]
    lib.rgsaddle_irc_free.restype = None
    lib.rgsaddle_irc_free.argtypes = [c_void_p]
    lib.rgsaddle_minmode_create.restype = c_void_p
    lib.rgsaddle_minmode_create.argtypes = [
        POINTER(MinModeConfig),
        c_int64,
        POINTER(c_double),
        POINTER(c_double),
    ]
    lib.rgsaddle_minmode_step.restype = c_int32
    lib.rgsaddle_minmode_step.argtypes = [
        c_void_p,
        SurfaceFn,
        c_void_p,
        POINTER(Report),
    ]
    lib.rgsaddle_minmode_position.restype = c_int32
    lib.rgsaddle_minmode_position.argtypes = [c_void_p, POINTER(c_double)]
    lib.rgsaddle_minmode_free.argtypes = [c_void_p]
    lib.rgsaddle_minmode_free.restype = None
    return lib


def stated_version(lib) -> Version:
    """Check the library before passing the layouts declared in this module."""
    major, minor = divmod(lib.rgsaddle_abi_version(), 1 << 16)
    expected, minimum = RGSADDLE_CONFIG_ABI
    if major != expected or minor < RGSADDLE_TRACE_MINOR:
        raise RuntimeError(
            f"rgsaddle ABI {major}.{minor} cannot supply IRC samples "
            f"(requires {expected}.{RGSADDLE_TRACE_MINOR} or newer in major {expected})"
        )
    return Version(expected, minimum)


def _con_io():
    import importlib

    here = Path(__file__).resolve()
    for parent in here.parents:
        nested = parent / "scripts" / "con_io.py"
        if nested.is_file():
            folder = str(nested.parent)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            break
    else:
        raise ImportError("scripts/con_io.py was not found")
    return importlib.import_module("con_io")


def read_con_positions(path: Path) -> np.ndarray:
    import numpy as np
    import readcon

    return np.asarray(readcon.ConTrajectory(str(path), write_index=False)[0].xyz)


def _point(values, n_atoms):
    """Own a finite Cartesian row before handing any pointer to the library."""
    import numpy as np

    row = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
    if n_atoms < 1 or row.size != 3 * n_atoms or not np.isfinite(row).all():
        raise ValueError("expected a finite Cartesian triple per atom")
    return row


class _Surface:
    """Hold the first exception until execution returns from the C callback."""

    def __init__(self, evaluate, n_atoms):
        self.evaluate = evaluate
        self.n_atoms = n_atoms
        self.calls = 0
        self.error = None

    def check(self):
        if self.error is not None:
            raise self.error

    def __call__(self, _user, request):
        import numpy as np

        if self.error is not None:
            return RGSADDLE_SURFACE_FAILED
        try:
            req = request.contents
            if req.n_images != 1 or req.n_atoms != self.n_atoms:
                raise ValueError("unexpected rgsaddle oracle dimensions")
            shape = (3 * self.n_atoms,)
            row = np.ctypeslib.as_array(req.positions, shape=shape)
            self.calls += 1
            energy, gradient = self.evaluate(row.copy())
            if not np.isfinite(energy):
                raise ValueError("non-finite oracle energy")
            req.energies[0] = float(energy)
            np.ctypeslib.as_array(req.gradients, shape=shape)[:] = _point(
                gradient, self.n_atoms
            )
            return RGSADDLE_OK
        except BaseException as error:
            self.error = error
            return RGSADDLE_SURFACE_FAILED


def roll(
    lib,
    cfg,
    eval_eg,
    n_atoms,
    saddle,
    masses,
    seed,
    direction: int,
    max_steps: int,
    from_surface: bool = True,
):
    import numpy as np

    x = _point(saddle, n_atoms)
    m = np.ascontiguousarray(masses, dtype=np.float64).reshape(-1)
    md = _point(seed, n_atoms)
    if m.size != n_atoms or not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("expected a positive finite mass per atom")
    if not 0 < max_steps < 1 << 63 or direction not in (0, 1):
        raise ValueError("invalid IRC step limit or direction")
    cfg.direction = direction
    surface = _Surface(eval_eg, n_atoms)
    surf = SurfaceFn(surface)
    if from_surface:
        sess = lib.rgsaddle_irc_create_from_surface(
            ctypes.byref(cfg),
            int(n_atoms),
            x.ctypes.data_as(POINTER(c_double)),
            m.ctypes.data_as(POINTER(c_double)),
            md.ctypes.data_as(POINTER(c_double)),
            surf,
            None,
        )
    else:
        sess = lib.rgsaddle_irc_create(
            ctypes.byref(cfg),
            int(n_atoms),
            x.ctypes.data_as(POINTER(c_double)),
            m.ctypes.data_as(POINTER(c_double)),
            md.ctypes.data_as(POINTER(c_double)),
        )
    if not sess:
        surface.check()
        raise RuntimeError("rgsaddle_irc_create returned NULL")

    previous = surface.calls
    steps = 0
    last = {}

    @SampleFn
    def accept(_user, count, coordinates, energy, report_pointer):
        nonlocal steps, previous
        try:
            report = report_pointer.contents
            if count != n_atoms or report.status not in (0, 1):
                raise ValueError("invalid rgsaddle IRC sample")
            if report.evaluations != surface.calls - previous:
                raise ValueError("rgsaddle IRC surface count mismatch")
            previous = surface.calls
            steps += 1
            row = np.ctypeslib.as_array(coordinates, shape=(count, 3))
            last.update(
                positions=row.copy(),
                arc=report.curvature,
                energy=energy,
                fmax=report.max_force,
                at_minimum=bool(report.status),
                outer_steps=steps,
                inner_steps=report.iteration,
                calls=surface.calls,
            )
            return RGSADDLE_OK
        except BaseException as error:
            surface.error = error
            return RGSADDLE_SURFACE_FAILED

    try:
        rc = lib.rgsaddle_irc_trace(sess, surf, None, max_steps, accept, None)
        surface.check()
        if rc != RGSADDLE_OK:
            raise RuntimeError(f"irc_trace rc={rc}")
        if (
            not last
            or previous != surface.calls
            or (steps != max_steps and not last["at_minimum"])
        ):
            raise RuntimeError("incomplete rgsaddle IRC trace")
        return last
    finally:
        lib.rgsaddle_irc_free(sess)


def analytic_well(pos):
    import numpy as np

    t = float(pos[0])
    e = (t * t - 1.0) ** 2
    g = np.zeros_like(pos, dtype=np.float64)
    g[0] = 4.0 * t * (t * t - 1.0)
    return e, g


def self_test(lib) -> int:
    """C ABI on the two-atom analytic well. No UMA."""
    import numpy as np

    ForceGate = _force_gate()
    saddle = np.zeros(6, dtype=np.float64)
    masses = np.array([1.0, 1.0], dtype=np.float64)
    mode = np.zeros(6, dtype=np.float64)
    mode[0] = 1.0
    failed = 0
    for kind_name, kind in KIND_CODE.items():
        cfg = IrcConfig(
            version=stated_version(lib),
            flags=0,
            dx=0.15,
            force_tol=0.05,
            force_gate=int(ForceGate.LINF_NORM),
            max_move=0.2,
            max_inner=10,
            kind=kind,
            direction=RGSADDLE_IRC_FORWARD,
        )
        fwd = roll(
            lib,
            cfg,
            analytic_well,
            2,
            saddle,
            masses,
            mode,
            RGSADDLE_IRC_FORWARD,
            40,
            from_surface=False,
        )
        rev = roll(
            lib,
            cfg,
            analytic_well,
            2,
            saddle,
            masses,
            mode,
            RGSADDLE_IRC_REVERSE,
            40,
            from_surface=False,
        )
        xf, xr = float(fwd["positions"][0, 0]), float(rev["positions"][0, 0])
        ok = (
            xf * xr < 0.0
            and abs(abs(xf) - 1.0) < 0.25
            and abs(abs(xr) - 1.0) < 0.25
            and fwd["at_minimum"]
            and rev["at_minimum"]
            and fwd["energy"] < 0.1
            and rev["energy"] < 0.1
        )
        rec = {
            "kind": kind_name,
            "forward_x": xf,
            "reverse_x": xr,
            "forward_energy": fwd["energy"],
            "reverse_energy": rev["energy"],
            "forward_arc": fwd["arc"],
            "reverse_arc": rev["arc"],
            "ok": bool(ok),
        }
        print(json.dumps(rec, indent=2))
        if not ok:
            failed += 1
    # Lanczos kick via create_from_surface on the same well.
    cfg = IrcConfig(
        version=stated_version(lib),
        flags=0,
        dx=0.15,
        force_tol=0.05,
        force_gate=int(ForceGate.LINF_NORM),
        max_move=0.2,
        max_inner=10,
        kind=RGSADDLE_IRC_GS2,
        direction=RGSADDLE_IRC_FORWARD,
    )
    seed = np.array([1.0, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    lanc = roll(
        lib,
        cfg,
        analytic_well,
        2,
        saddle,
        masses,
        seed,
        RGSADDLE_IRC_FORWARD,
        40,
        from_surface=True,
    )
    lanc_ok = abs(lanc["positions"][0, 0]) > 1e-8
    print(
        json.dumps(
            {
                "kind": "gs2_from_surface",
                "x": float(lanc["positions"][0, 0]),
                "energy": lanc["energy"],
                "ok": bool(lanc_ok),
            },
            indent=2,
        )
    )
    if not lanc_ok:
        failed += 1
    # The minimum-mode refinement climbs from the wall back to the barrier top.
    start = saddle.copy()
    start[0] = 0.2
    top = refine_ts(lib, analytic_well, 2, start, 40)
    top_ok = top["at_saddle"] and abs(top["positions"][0, 0]) < 0.02
    print(
        json.dumps(
            {
                "kind": "minmode_refinement",
                "x": float(top["positions"][0, 0]),
                "fmax": top["fmax"],
                "outer_steps": top["outer_steps"],
                "ok": bool(top_ok),
            },
            indent=2,
        )
    )
    if not top_ok:
        failed += 1
    print("analytic-well C ABI", "passed" if failed == 0 else "FAILED")
    return 0 if failed == 0 else 1


def load_sidecar(pt2: Path) -> dict:
    """Read the export sidecar next to the .pt2 (UmaPot metadata contract)."""
    side = pt2.with_suffix(".json")
    if not side.is_file():
        return {}
    return json.loads(side.read_text())


def load_aoti(path: Path):
    """Load a rgpot UmaPot AOTI .pt2 through the pixi torch.

    torch 2.8 exposes the loader as torch._inductor.package.load_package.
    """

    path = str(path)
    last = None
    for spec in (
        "torch._inductor.package.load_package",
        "torch._inductor.aoti_load_package",
        "torch._export.aoti_load_package",
        "torch.export.aoti_load_package",
    ):
        mod, _, name = spec.rpartition(".")
        try:
            fn = getattr(__import__(mod, fromlist=[name]), name)
            return fn(path)
        except Exception as exc:
            last = exc
            continue
    raise RuntimeError(f"could not load AOTI package {path}: {last}")


def vesin_fairchem_edges(xyz, box, cutoff: float, max_neighbors: int):
    """Fairchem convention: edge_index = [neighbor, center], drop self-loops."""
    import numpy as np
    import vesin

    nl = vesin.NeighborList(cutoff=float(cutoff), full_list=True)
    i, j, S = nl.compute(points=xyz, box=box, periodic=True, quantities="ijS")
    n_index = np.asarray(j, dtype=np.int64)
    c_index = np.asarray(i, dtype=np.int64)
    shifts = np.asarray(S, dtype=np.float64)
    dvec = xyz[n_index] - xyz[c_index] + shifts @ box
    dist = np.linalg.norm(dvec, axis=1)
    keep = dist >= 1e-8
    n_index, c_index, shifts, dist = (
        n_index[keep],
        c_index[keep],
        shifts[keep],
        dist[keep],
    )
    if max_neighbors > 0 and n_index.size:
        keep_idx = []
        for center in np.unique(c_index):
            idx = np.where(c_index == center)[0]
            order = np.argsort(dist[idx])[: int(max_neighbors)]
            keep_idx.append(idx[order])
        if keep_idx:
            sel = np.concatenate(keep_idx)
            n_index, c_index, shifts = n_index[sel], c_index[sel], shifts[sel]
    if n_index.size == 0:
        raise RuntimeError("vesin produced no edges")
    return np.stack([n_index, c_index], axis=0), shifts


def aoti_eval_fn(pt2: Path, numbers, charge: int, spin: int):
    """rgpot UmaPot graph: vesin edges + AOTI run. Energy eV, grad eV/A."""
    import numpy as np
    import torch

    model = load_aoti(pt2)
    meta = load_sidecar(pt2)
    cutoff = float(meta.get("cutoff", 6.0))
    max_neighbors = int(meta.get("max_neighbors", 300) or 300)
    molecular_box = float(meta.get("molecular_box", 0.0) or 0.0)
    dtype = torch.float64 if meta.get("pos_dtype") == "float64" else torch.float32
    z = np.asarray(numbers, dtype=np.int64)
    n = int(z.size)

    def eval_eg(pos):
        xyz = np.asarray(pos, dtype=np.float64).reshape(n, 3)
        if molecular_box > 0.0:
            L = molecular_box
            xyz = xyz + (0.5 * L - xyz.mean(axis=0))
            box = np.eye(3) * L
        else:
            # export_uma_aoti._ensure_box: empty xyz cell becomes a 25 A cube.
            box = np.eye(3) * 25.0
        edge_index, shifts = vesin_fairchem_edges(xyz, box, cutoff, max_neighbors)
        pos_t = torch.tensor(xyz, dtype=dtype)
        z_t = torch.tensor(z, dtype=torch.int64)
        cell = torch.tensor(box, dtype=dtype).unsqueeze(0)
        pbc = torch.tensor([[True, True, True]])
        ei = torch.tensor(edge_index, dtype=torch.int64)
        cell_offsets = torch.tensor(shifts, dtype=dtype)
        charge_t = torch.tensor([int(charge)], dtype=torch.int64)
        spin_t = torch.tensor([int(spin)], dtype=torch.int64)
        batch = torch.zeros(n, dtype=torch.int64)
        natoms = torch.tensor([n], dtype=torch.int64)
        inputs = [
            pos_t,
            z_t,
            cell,
            pbc,
            ei,
            cell_offsets,
            charge_t,
            spin_t,
            batch,
            natoms,
        ]
        with torch.inference_mode():
            if hasattr(model, "run"):
                out = model.run(inputs)
            elif callable(model):
                out = model(*inputs)
            else:
                raise TypeError(type(model))
        if isinstance(out, (tuple, list)):
            energy = float(torch.as_tensor(out[0]).detach().cpu().reshape(-1)[0])
            forces = (
                torch.as_tensor(out[1])
                .detach()
                .cpu()
                .to(torch.float64)
                .reshape(-1)
                .numpy()
            )
        else:
            raise RuntimeError(f"unexpected AOTI output {type(out)}")
        return energy, -forces

    return eval_eg


def refine_ts(lib, eval_eg, n_atoms, saddle, max_steps: int):
    """RgMinMode Lanczos+LBFGS from the Baker XYZ onto the UMA TS."""
    import numpy as np

    x = _point(saddle, n_atoms)
    mode = np.zeros_like(x)
    mode[0] = 1.0
    cfg = MinModeConfig(
        version=stated_version(lib),
        flags=0,
        kind=RGSADDLE_MINMODE_LANCZOS,
        method=RGSADDLE_METHOD_LBFGS,
        dr=1e-3,
        rotation_tol=1e-2,
        max_rotations=20,
        krylov_dim=8,
        force_tol=FMAX,
        max_move=0.2,
    )
    surface = _Surface(eval_eg, n_atoms)
    surf = SurfaceFn(surface)
    sess = lib.rgsaddle_minmode_create(
        ctypes.byref(cfg),
        int(n_atoms),
        x.ctypes.data_as(POINTER(c_double)),
        mode.ctypes.data_as(POINTER(c_double)),
    )
    if not sess:
        raise RuntimeError("rgsaddle_minmode_create returned NULL")
    report = Report()
    steps = 0
    try:
        for _ in range(max_steps):
            rc = lib.rgsaddle_minmode_step(sess, surf, None, ctypes.byref(report))
            surface.check()
            if rc != RGSADDLE_OK:
                raise RuntimeError(f"minmode_step rc={rc}")
            steps += 1
            if report.status == 1:
                break
        out = np.zeros(int(n_atoms) * 3, dtype=np.float64)
        rc = lib.rgsaddle_minmode_position(sess, out.ctypes.data_as(POINTER(c_double)))
        if rc != RGSADDLE_OK:
            raise RuntimeError(f"minmode_position rc={rc}")
        energy, g = eval_eg(out)
        return {
            "positions": out.reshape(int(n_atoms), 3).copy(),
            "energy": float(energy),
            "fmax": float(np.max(np.abs(g))),
            "curvature": float(report.curvature),
            "at_saddle": bool(report.status),
            "outer_steps": steps,
            "calls": surface.calls + 1,
        }
    finally:
        lib.rgsaddle_minmode_free(sess)


def uma_fairchem_eval_fn(atoms):
    import numpy as np

    def eval_eg(pos):
        atoms.set_positions(np.asarray(pos).reshape(-1, 3))
        e = float(atoms.get_potential_energy())
        g = -atoms.get_forces().reshape(-1)
        return e, g

    return eval_eg


def kabsch_rotate(mobile, target) -> np.ndarray:
    """Rotate `mobile` onto `target` after removing both centroids."""
    import numpy as np

    p = np.asarray(mobile, dtype=float)
    q = np.asarray(target, dtype=float)
    p0 = p - p.mean(axis=0)
    q0 = q - q.mean(axis=0)
    v, _s, w = np.linalg.svd(p0.T @ q0)
    if (np.linalg.det(v) * np.linalg.det(w)) < 0.0:
        v[:, -1] = -v[:, -1]
    return p0 @ (v @ w) + q.mean(axis=0)


def baker_reaction_mode(saddle, reac, prod) -> np.ndarray:
    """Kabsch-aligned product minus reactant, as a 3N kick at the saddle."""
    import numpy as np

    reac_al = kabsch_rotate(reac, saddle)
    prod_al = kabsch_rotate(prod, saddle)
    mode = (prod_al - reac_al).reshape(-1)
    n = float(np.linalg.norm(mode))
    if n < 1e-12:
        raise RuntimeError("Baker reactant and product coincide after Kabsch")
    return (mode / n).reshape(saddle.shape)


def assign_baker(fwd_pos, rev_pos, reac, prod):
    d_f_r = kabsch_rmsd(fwd_pos, reac)
    d_f_p = kabsch_rmsd(fwd_pos, prod)
    d_r_r = kabsch_rmsd(rev_pos, reac)
    d_r_p = kabsch_rmsd(rev_pos, prod)
    # A match is one branch in the reactant basin and the other in
    # the product basin, whichever sign the imaginary mode carries.
    crossed = (d_f_r < d_f_p and d_r_p < d_r_r) or (d_f_p < d_f_r and d_r_r < d_r_p)
    return {
        "fwd_to_reactant_A": d_f_r,
        "fwd_to_product_A": d_f_p,
        "rev_to_reactant_A": d_r_r,
        "rev_to_product_A": d_r_p,
        "matches_baker_reaction": bool(crossed),
    }


def run_cell(
    lib,
    label,
    saddle_path,
    endpoints_dir,
    eval_eg,
    kinds,
    dx,
    max_steps,
    refine_steps: int = 0,
    seed_kind: str = "lanczos",
):
    import numpy as np

    ForceGate = _force_gate()
    charge, spin = BAKER_CHARGE_SPIN.get(label, DEFAULT_CHARGE_SPIN)
    atoms = _con_io().read_structure(saddle_path)
    atoms.info["charge"] = charge
    atoms.info["spin"] = spin
    masses = atoms.get_masses()
    saddle = atoms.get_positions().copy()
    seed = np.zeros_like(saddle)
    seed[0, 0] = 1.0
    refine = None
    if refine_steps > 0:
        refine = refine_ts(lib, eval_eg, len(atoms), saddle, refine_steps)
        saddle = refine["positions"]
        print(
            json.dumps(
                {
                    "label": label,
                    "refine_ts": {
                        "energy_eV": refine["energy"],
                        "fmax": refine["fmax"],
                        "curvature": refine["curvature"],
                        "at_saddle": refine["at_saddle"],
                        "outer_steps": refine["outer_steps"],
                        "calls": refine["calls"],
                    },
                },
                indent=2,
            ),
            flush=True,
        )

    endpoints = {
        path.name: frame
        for path, frame in _con_io().select_endpoint_frames(endpoints_dir / label)
    }
    reac = np.asarray(endpoints["reactant.con"].xyz)
    prod = np.asarray(endpoints["product.con"].xyz)
    from_surface = seed_kind == "lanczos"
    if seed_kind == "baker":
        seed = baker_reaction_mode(saddle, reac, prod)
    rows = []
    for kind_name in kinds:
        cfg = IrcConfig(
            version=stated_version(lib),
            flags=0,
            dx=dx,
            force_tol=FMAX,
            force_gate=int(ForceGate.MAX_FORCE_ON_ATOM),
            max_move=0.2,
            max_inner=10,
            kind=KIND_CODE[kind_name],
            direction=RGSADDLE_IRC_FORWARD,
        )
        atoms.set_positions(saddle)
        fwd = roll(
            lib,
            cfg,
            eval_eg,
            len(atoms),
            saddle,
            masses,
            seed,
            RGSADDLE_IRC_FORWARD,
            max_steps,
            from_surface=from_surface,
        )
        atoms.set_positions(saddle)
        rev = roll(
            lib,
            cfg,
            eval_eg,
            len(atoms),
            saddle,
            masses,
            seed,
            RGSADDLE_IRC_REVERSE,
            max_steps,
            from_surface=from_surface,
        )
        rec = {
            "label": label,
            "kind": kind_name,
            "irc_config": {
                "config_abi": [cfg.version.major, cfg.version.minor],
                "runtime_abi": divmod(lib.rgsaddle_abi_version(), 1 << 16),
                "kind": cfg.kind,
                "force_gate": cfg.force_gate,
                "max_inner": cfg.max_inner,
                "dx": cfg.dx,
                "force_tol": cfg.force_tol,
            },
            "charge": charge,
            "spin": spin,
            "fmax_tol": FMAX,
            "seed": seed_kind,
            "refined_ts": None
            if refine is None
            else {
                "energy_eV": refine["energy"],
                "fmax": refine["fmax"],
                "curvature": refine["curvature"],
                "at_saddle": refine["at_saddle"],
                "outer_steps": refine["outer_steps"],
                "calls": refine["calls"],
            },
            "forward": {
                "energy_eV": fwd["energy"],
                "arc": fwd["arc"],
                "fmax": fwd["fmax"],
                "at_minimum": fwd["at_minimum"],
                "outer_steps": fwd["outer_steps"],
                "calls": fwd["calls"],
            },
            "reverse": {
                "energy_eV": rev["energy"],
                "arc": rev["arc"],
                "fmax": rev["fmax"],
                "at_minimum": rev["at_minimum"],
                "outer_steps": rev["outer_steps"],
                "calls": rev["calls"],
            },
        }
        rec.update(assign_baker(fwd["positions"], rev["positions"], reac, prod))
        rows.append(rec)
        print(json.dumps(rec, indent=2), flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saddle-dir", type=Path, default=None)
    ap.add_argument("--endpoints-dir", type=Path, default=None)
    ap.add_argument(
        "--lib",
        type=Path,
        default=None,
        help="librgsaddle to open (default: default_rgsaddle_library())",
    )
    ap.add_argument("--labels", nargs="+", default=["01_hcn", "03_h2co"])
    ap.add_argument(
        "--kind",
        choices=["gs2", "morokuma", "both"],
        default="both",
        help="GS2 is Gonzalez-Schlegel / Sella. Morokuma is the IRCDriver PC.",
    )
    ap.add_argument("--dx", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument(
        "--refine-ts",
        type=int,
        default=0,
        metavar="N",
        help="RgMinMode Lanczos+LBFGS steps from the Baker XYZ before IRC",
    )
    ap.add_argument(
        "--seed",
        choices=["lanczos", "baker"],
        default="lanczos",
        help="lanczos = rgsaddle from_surface imag mode; baker = Kabsch prod-reac",
    )
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--task", default="omol")
    ap.add_argument(
        "--backend",
        choices=["aoti", "fairchem"],
        default="aoti",
        help="aoti = rgpot UmaPot .pt2 through pixi torch+vesin",
    )
    ap.add_argument(
        "--pt2-dir",
        type=Path,
        default=Path("bench_data/uma"),
        help="Directory of uma-s-1p1-omol-<label>.pt2 packages",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Drive the C ABI on the analytic well. No UMA.",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    lib = load_lib(
        args.lib if args.lib is not None else Path(default_rgsaddle_library())
    )
    if args.self_test:
        return self_test(lib)

    if args.saddle_dir is None or args.endpoints_dir is None:
        ap.error("--saddle-dir and --endpoints-dir are required without --self-test")

    kinds = ["gs2", "morokuma"] if args.kind == "both" else [args.kind]
    rows = []
    for label in args.labels:
        xyz = args.saddle_dir / f"{label}.xyz"
        if not xyz.is_file():
            raise FileNotFoundError(xyz)
        atoms = _con_io().read_structure(xyz)
        charge, spin = BAKER_CHARGE_SPIN.get(label, DEFAULT_CHARGE_SPIN)
        atoms.info["charge"] = charge
        atoms.info["spin"] = spin
        if args.backend == "fairchem":
            from relax_baker_endpoints_uma import uma_calculator

            atoms.calc = uma_calculator(args.model, args.task)
            eval_eg = uma_fairchem_eval_fn(atoms)
        else:
            pkg = baker_uma_aoti_package_label(label)
            pt2_dir = args.pt2_dir
            pt2 = pt2_dir / f"uma-s-1p1-omol-{pkg}.pt2"
            if not pt2.is_file():
                raise FileNotFoundError(pt2)
            eval_eg = aoti_eval_fn(pt2, atoms.get_atomic_numbers(), charge, spin)
        print(f"=== {label} backend={args.backend}", flush=True)
        rows.extend(
            run_cell(
                lib,
                label,
                xyz,
                args.endpoints_dir,
                eval_eg,
                kinds,
                args.dx,
                args.max_steps,
                refine_steps=args.refine_ts,
                seed_kind=args.seed,
            )
        )
    payload = {"cells": rows, "model": args.model, "task": args.task, "fmax": FMAX}
    print(json.dumps(payload, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if all(r["matches_baker_reaction"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
