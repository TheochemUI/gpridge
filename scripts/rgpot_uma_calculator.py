# SPDX-License-Identifier: MIT
"""ASE access to the UMA package evaluated by the rgpot engine C ABI."""

from __future__ import annotations

import ctypes
import json
import subprocess
import weakref
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes


def _load_libtorch_beside_the_engine() -> None:
    """Load the libtorch.so of the torch the engine linked.

    The compiled model of a package needs libtorch.so. The engine links only
    libtorch_cpu and libc10, and this process has no run path into torch, so
    the loader would not find it; a Python torch would have loaded it. It is
    opened from the directory the engine's libtorch_cpu was loaded from, and
    globally, so the model's dependency resolves to it.
    """
    with open("/proc/self/maps") as maps:
        for line in maps:
            path = line.split()[-1]
            if path.endswith("/libtorch_cpu.so"):
                ctypes.CDLL(
                    str(Path(path).with_name("libtorch.so")), mode=ctypes.RTLD_GLOBAL
                )
                return
    raise RuntimeError("the UMA engine did not load libtorch_cpu.so")


def _single_thread_torch() -> None:
    """Set one intra-op and one inter-op thread on the C++ torch in the process.

    The engine has loaded libtorch_cpu, so opening it again by name returns
    that library. at::set_num_threads and at::set_num_interop_threads are its
    exported C++ entry points; the inter-op count can only be set before the
    pool starts, as with torch.set_num_interop_threads.
    """
    library = ctypes.CDLL("libtorch_cpu.so")
    set_threads = library._ZN2at15set_num_threadsEi
    set_threads.argtypes = [ctypes.c_int]
    set_threads.restype = None
    set_threads(1)
    get_interop = library._ZN2at23get_num_interop_threadsEv
    get_interop.argtypes = []
    get_interop.restype = ctypes.c_int
    if get_interop() != 1:
        set_interop = library._ZN2at23set_num_interop_threadsEi
        set_interop.argtypes = [ctypes.c_int]
        set_interop.restype = None
        set_interop(1)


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
        # An engine built against a C++ torch (an installed module) needs no
        # Python torch; the policy is then set on the torch the engine loads.
        try:
            import torch
        except ImportError:
            torch = None
        else:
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
        if torch is None:
            _load_libtorch_beside_the_engine()
            _single_thread_torch()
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
        lib.rgpot_engine_last_error.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char),
            ctypes.c_size_t,
        ]
        lib.rgpot_engine_last_error.restype = ctypes.c_size_t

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
        self.results.clear()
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
            # Read the message on this handle before another call clears it.
            last_error = self._library.rgpot_engine_last_error
            length = last_error(self._handle, None, 0)
            message = f"UMA oracle evaluation failed with status {status}"
            if length:
                error = ctypes.create_string_buffer(length + 1)
                last_error(self._handle, error, len(error))
                message += f" ({error.value.decode(errors='replace')})"
            raise RuntimeError(message)
        if not np.isfinite(energy.value) or not np.isfinite(forces).all():
            raise RuntimeError("UMA oracle returned non-finite energy or forces")
        self.results = {"energy": energy.value, "forces": forces}
