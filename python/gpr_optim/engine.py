# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Python side of the rgpot learning-engine C ABI.

The surrogate's learn-on-the-fly policy lives in C++ behind
``libgpr_engine.so``: a two-sided variance gate in multiples of the
model's own likelihood noise, a convergence certificate that forces a
ground-truth call before a driver may claim convergence, and a split
between acquiring a row and incorporating it. Reaching that through the
same C ABI eOn loads means ASE and eOn run one policy rather than two
implementations that drift apart.

The host supplies the oracle as a callback, so the engine never owns a
loop: anything that can hold a potential can hold this.
"""

import ctypes
import os
from ctypes.util import find_library

import numpy as np

from gpr_optim.errors import EngineError

# A wheel installs libgpr_engine next to this module (meson.build).
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_PACKAGED_NAMES = ("libgpr_engine.so", "libgpr_engine.dylib")

# Acquire reasons, mirroring rgpot_engine_acquire_reason.
ACQUIRE_VARIANCE = 1
ACQUIRE_CERTIFY = 2
ACQUIRE_BATCH = 3
ACQUIRE_REJECT = 4

_ORACLE_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,  # return: 0 ok, >0 recoverable, <0 fatal
    ctypes.c_void_p,  # ctx
    ctypes.c_long,  # nAtoms
    ctypes.POINTER(ctypes.c_double),  # positions
    ctypes.POINTER(ctypes.c_int),  # atomicNrs
    ctypes.POINTER(ctypes.c_double),  # forces (out)
    ctypes.POINTER(ctypes.c_double),  # energy (out)
    ctypes.POINTER(ctypes.c_double),  # box
)
_ACQUIRE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int)
_UPDATE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_ulonglong)


class _Callbacks(ctypes.Structure):
    _fields_ = [
        ("ctx", ctypes.c_void_p),
        ("oracle", _ORACLE_FN),
        ("on_acquire", _ACQUIRE_FN),
        ("on_model_update", _UPDATE_FN),
    ]


def _default_library_path():
    explicit = os.environ.get("GPR_ENGINE_LIBRARY")
    if explicit:
        return explicit
    for name in _PACKAGED_NAMES:
        packaged = os.path.join(_PACKAGE_DIR, name)
        if os.path.isfile(packaged):
            return packaged
    found = find_library("gpr_engine")
    return found or "libgpr_engine.so"


class _GprGate(ctypes.Structure):
    """Mirror of RgpotEngineGprGate in rgpot_engine_c_abi.h.

    Interim, as the C header says: the config arm becomes a capnp
    GprParams message once Potentials.capnp carries a nested
    PotentialSpec. Field order and types must track that header, and
    the magic word is what lets the engine tell the two apart.
    """

    _fields_ = [
        ("magic", ctypes.c_uint),
        ("version", ctypes.c_uint),
        ("sigma_lo_factor", ctypes.c_double),
        ("sigma_hi_factor", ctypes.c_double),
        ("certify_below_force", ctypes.c_double),
        ("refit_training_revisions", ctypes.c_ulonglong),
    ]


_GPR_GATE_MAGIC = 0x47505247
_GPR_GATE_VERSION = 1
# Mirrors ActiveGPConfig, so passing one setting does not silently reset
# the others to zero.
_GPR_GATE_DEFAULTS = (1.0, 20.0, 0.0, 5)


def _pack_gate(sigma_lo, sigma_hi, certify, refit):
    """Build the config blob, or None when the caller set nothing."""
    if all(v is None for v in (sigma_lo, sigma_hi, certify, refit)):
        return None
    lo_d, hi_d, cert_d, refit_d = _GPR_GATE_DEFAULTS
    return _GprGate(
        magic=_GPR_GATE_MAGIC,
        version=_GPR_GATE_VERSION,
        sigma_lo_factor=float(lo_d if sigma_lo is None else sigma_lo),
        sigma_hi_factor=float(hi_d if sigma_hi is None else sigma_hi),
        certify_below_force=float(cert_d if certify is None else certify),
        refit_training_revisions=int(refit_d if refit is None else refit),
    )


class ActiveGPEngine:
    """The learning surrogate, reached through its C ABI.

    Parameters
    ----------
    oracle : callable
        ``oracle(positions, atomic_numbers, box) -> (energy, forces)``
        with ``positions`` and ``forces`` shaped ``(N, 3)``. Raising is
        reported to the engine as a recoverable failure, which leaves
        the row unlearned rather than corrupting the model.
    library : str, optional
        Path to ``libgpr_engine.so``. Defaults to ``GPR_ENGINE_LIBRARY``,
        then the copy a wheel installs inside the package, then the
        loader's search path.
    sigma_lo_factor, sigma_hi_factor : float, optional
        The two-sided gate, in multiples of the model's own likelihood
        noise. Below the low factor the model answers; above the high
        one the geometry is not learned from.
    certify_below_force : float, optional
        A predicted force magnitude under this (eV/Angstrom) forces a
        ground-truth call, so a driver that is about to declare
        convergence is checked against the oracle rather than trusted.
        Drivers stop on a force criterion, so leaving this unset lets a
        driver converge on an unbacked answer.
    refit_training_revisions : int, optional
        Refit cadence in training-set appends.

    Notes
    -----
    Passing none of the four leaves the engine on its own defaults.
    """

    def __init__(
        self,
        oracle,
        library=None,
        sigma_lo_factor=None,
        sigma_hi_factor=None,
        certify_below_force=None,
        refit_training_revisions=None,
    ):
        self._oracle = oracle
        self._lib = ctypes.CDLL(library or _default_library_path())
        self._bind()
        self.model_updates = 0
        self.acquisitions = 0

        gate = _pack_gate(
            sigma_lo_factor,
            sigma_hi_factor,
            certify_below_force,
            refit_training_revisions,
        )
        errbuf = ctypes.create_string_buffer(512)
        if gate is None:
            handle = self._lib.rgpot_engine_create(None, 0, errbuf, 512)
        else:
            handle = self._lib.rgpot_engine_create(
                ctypes.byref(gate), ctypes.sizeof(gate), errbuf, 512
            )
        if not handle:
            raise EngineError(
                "rgpot_engine_create failed: " + errbuf.value.decode(errors="replace")
            )
        self._handle = handle

        # Keep strong references: ctypes does not, and a collected
        # trampoline is a segfault the first time the engine delegates.
        self._c_oracle = _ORACLE_FN(self._invoke_oracle)
        self._c_acquire = _ACQUIRE_FN(self._note_acquire)
        self._c_update = _UPDATE_FN(self._note_update)
        callbacks = _Callbacks(None, self._c_oracle, self._c_acquire, self._c_update)
        self._callbacks = callbacks
        rc = self._lib.rgpot_engine_set_callbacks(handle, ctypes.byref(callbacks))
        if rc != 0:
            raise EngineError("rgpot_engine_set_callbacks rejected the oracle", rc)

    def _bind(self):
        lib = self._lib
        lib.rgpot_engine_abi_version.restype = ctypes.c_int
        lib.rgpot_engine_create.restype = ctypes.c_void_p
        lib.rgpot_engine_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.rgpot_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.rgpot_engine_set_callbacks.restype = ctypes.c_int
        lib.rgpot_engine_set_callbacks.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Callbacks),
        ]
        lib.rgpot_engine_model_state.restype = ctypes.c_ulonglong
        lib.rgpot_engine_model_state.argtypes = [ctypes.c_void_p]
        # Full argtypes matter here: without them ctypes narrows pointer
        # arguments to int and truncates addresses above 2^31.
        lib.rgpot_engine_force.restype = ctypes.c_int
        lib.rgpot_engine_force.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.rgpot_engine_hint.restype = ctypes.c_int
        lib.rgpot_engine_hint.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]

    # -- host callbacks -------------------------------------------------
    def _invoke_oracle(self, _ctx, n_atoms, positions, atomic_nrs, forces, energy, box):
        try:
            n = int(n_atoms)
            pos = np.ctypeslib.as_array(positions, shape=(n, 3))
            znums = np.ctypeslib.as_array(atomic_nrs, shape=(n,))
            cell = np.ctypeslib.as_array(box, shape=(3, 3)).copy() if box else None
            true_energy, true_forces = self._oracle(pos.copy(), znums.copy(), cell)
            out = np.ctypeslib.as_array(forces, shape=(n, 3))
            out[:] = np.asarray(true_forces, dtype=np.float64).reshape(n, 3)
            energy[0] = float(true_energy)
            return 0
        except Exception:  # a failed oracle is recoverable, not fatal
            return 1

    def _note_acquire(self, _ctx, _reason):
        self.acquisitions += 1

    def _note_update(self, _ctx, model_state):
        self.model_updates = int(model_state)

    # -- potential surface ----------------------------------------------
    @property
    def model_state(self):
        """Surface epoch. Changes only when an incorporation moved the
        posterior, so host quasi-Newton history keys on it."""
        return int(self._lib.rgpot_engine_model_state(self._handle))

    def incorporate(self):
        """Fit acquired observations and advance the model's surface epoch.

        Calls with no pending observations leave the epoch unchanged.
        """
        error = ctypes.create_string_buffer(1024)
        rc = self._lib.rgpot_engine_hint(self._handle, None, 0, error, len(error))
        if rc != 0:
            detail = error.value.decode("utf-8", errors="replace")
            raise EngineError(f"rgpot_engine_hint returned {rc}: {detail}", rc)

    def force(self, positions, atomic_numbers, box=None, *, incorporate=True):
        """Energy, forces and predictive variance at one geometry.

        The engine answers from the posterior where it is resolved and
        calls the oracle where it is not; the caller cannot tell which
        happened except through ``acquisitions`` and the variance.

        The call ends an incorporation boundary by default. Pass
        ``incorporate=False`` for evaluations sharing one fixed posterior,
        then call :meth:`incorporate` at the host's update boundary.
        """
        pos = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 3)
        n = pos.shape[0]
        znums = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
        cell = np.ascontiguousarray(
            np.eye(3) * 0.0 if box is None else box, dtype=np.float64
        )
        forces = np.zeros((n, 3), dtype=np.float64)
        energy = ctypes.c_double(0.0)
        variance = ctypes.c_double(0.0)
        rc = self._lib.rgpot_engine_force(
            self._handle,
            ctypes.c_long(n),
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            znums.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            forces.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(energy),
            ctypes.byref(variance),
            cell.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            None,
            None,
        )
        if rc != 0:
            raise EngineError(f"rgpot_engine_force returned {rc}", rc)
        if incorporate:
            self.incorporate()
        return energy.value, forces, variance.value

    def close(self):
        """Destroy the native engine handle. Safe to call more than once."""
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.rgpot_engine_destroy(handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
