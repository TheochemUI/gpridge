# SPDX-License-Identifier: MIT
"""ASE access to the UMA package evaluated by the rgpot engine C ABI."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sysconfig
import weakref
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes


def _advise_extension_pages(root: Path) -> None:
    """Ask the kernel to read the extension libraries ahead of import torch.

    libtorch_cpu is already mapped by the search. Re-reading it, or walking
    the rest of the tree, makes the reference tail slower. One readahead of
    the extension library stays inside this constructor.
    """
    if not hasattr(os, "posix_fadvise"):
        return
    for name in ("lib/libtorch_python.so", "lib/libc10.so"):
        path = root / name
        if not path.is_file():
            continue
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
        finally:
            os.close(fd)


class UmaEngineCalculator(Calculator):
    """Evaluate an AOTI package with the same native oracle as gprn/gprd."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        model: str | Path,
        engine: str | Path,
        schema: str | Path,
        *,
        charge: int = 0,
        spin: int = 1,
        task: str = "omol",
    ):
        super().__init__()
        if spin < 1:
            raise ValueError("spin must be a positive multiplicity")

        # Importing torch first binds the engine to the Python process's
        # torch ABI. Its reductions use the campaign's single-thread policy.
        _advise_extension_pages(Path(sysconfig.get_paths()["purelib"]) / "torch")
        import torch

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)

        self.model = str(Path(model).resolve(strict=True))
        self.engine = str(Path(engine).resolve(strict=True))
        config_text = (
            f"(modelPath = {json.dumps(self.model)}, "
            f'taskName = {json.dumps(task)}, device = "cpu", '
            f"charge = {int(charge)}, spin = {int(spin)})"
        )
        config = subprocess.run(
            ["capnp", "encode", str(Path(schema).resolve(strict=True)), "UmaParams"],
            input=config_text.encode(),
            capture_output=True,
            check=True,
        ).stdout
        if not config or len(config) % 8:
            raise ValueError("UmaParams must be a framed Cap'n Proto word array")

        self._library = ctypes.CDLL(self.engine)
        lib = self._library
        lib.rgpot_engine_abi_version.argtypes = []
        lib.rgpot_engine_abi_version.restype = ctypes.c_int
        if lib.rgpot_engine_abi_version() != 1:
            raise RuntimeError("unsupported rgpot engine ABI")
        lib.rgpot_engine_available.argtypes = []
        lib.rgpot_engine_available.restype = ctypes.c_int
        if not lib.rgpot_engine_available():
            raise RuntimeError("UMA engine is unavailable")

        lib.rgpot_engine_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_char),
            ctypes.c_size_t,
        ]
        lib.rgpot_engine_create.restype = ctypes.c_void_p
        lib.rgpot_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.rgpot_engine_destroy.restype = None
        double_ptr = ctypes.POINTER(ctypes.c_double)
        lib.rgpot_engine_force.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            double_ptr,
            ctypes.POINTER(ctypes.c_int),
            double_ptr,
            double_ptr,
            double_ptr,
            double_ptr,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.rgpot_engine_force.restype = ctypes.c_int

        words = (ctypes.c_uint64 * (len(config) // 8)).from_buffer_copy(config)
        error = ctypes.create_string_buffer(4096)
        self._handle = lib.rgpot_engine_create(words, len(config), error, len(error))
        if not self._handle:
            raise RuntimeError(error.value.decode(errors="replace"))
        self._release = weakref.finalize(self, lib.rgpot_engine_destroy, self._handle)
        self.oracle_calls = 0

    def close(self):
        self._release()
        self._handle = None

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if self._handle is None:
            raise RuntimeError("UMA engine calculator is closed")
        positions = np.ascontiguousarray(self.atoms.positions, dtype=np.float64)
        numbers = np.ascontiguousarray(self.atoms.numbers, dtype=np.intc)
        box = np.ascontiguousarray(self.atoms.cell.array, dtype=np.float64)
        forces = np.empty_like(positions)
        energy = ctypes.c_double()
        variance = ctypes.c_double()
        double_ptr = ctypes.POINTER(ctypes.c_double)
        status = self._library.rgpot_engine_force(
            self._handle,
            len(numbers),
            positions.ctypes.data_as(double_ptr),
            numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            forces.ctypes.data_as(double_ptr),
            ctypes.byref(energy),
            ctypes.byref(variance),
            box.ctypes.data_as(double_ptr),
            None,
            None,
        )
        self.oracle_calls += 1
        if status:
            raise RuntimeError(f"UMA oracle evaluation failed with status {status}")
        if not np.isfinite(energy.value) or not np.isfinite(forces).all():
            raise RuntimeError("UMA oracle returned non-finite energy or forces")
        self.results = {"energy": energy.value, "forces": forces}
