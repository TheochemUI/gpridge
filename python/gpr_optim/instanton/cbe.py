# SPDX-License-Identifier: MIT
"""Analytic-gradient CBE potential (i-PI 3.3.1 ch52008, NDER=1)."""

from __future__ import annotations

import ctypes
import os

import numpy as np

AMU = 1822.8885
MASSES = np.repeat(
    np.array([1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794]) * AMU, 3
)
KB = 3.1668152e-6
# kappa(inf) quoted for the analytic-gradient ladder.
REFERENCE = {300.0: 9.71242073746, 150.0: 93922.5727066}


_READY = False


def _flush_fortran_unit(unit):
    """Flush one Fortran unit. No-op when libgfortran is not loaded."""

    number = ctypes.c_int(int(unit))
    for name in ("libgfortran.so.5", "libgfortran.so"):
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        library._gfortran_flush_i4(ctypes.byref(number))
        return


def load(library):
    global _READY
    lib = ctypes.CDLL(str(library))
    lib.cbe_init.restype = None
    lib.cbe_eval.restype = None
    if _READY:

        def raw_again(x, deriv, _lib=lib):
            return _eval(_lib, x, deriv)

        return raw_again
    _READY = True
    null = os.open(os.devnull, os.O_WRONLY)
    saved, saved2 = os.dup(1), os.dup(2)
    os.dup2(null, 1)
    os.dup2(null, 2)
    lib.cbe_init()
    # POTLIB writes its banner into the Fortran unit buffer, which is flushed
    # at process exit. Flush unit 6 while standard output still points at
    # /dev/null, or the banner appears after this function returns.
    _flush_fortran_unit(6)
    os.dup2(saved, 1)
    os.dup2(saved2, 2)
    os.close(saved)
    os.close(saved2)
    os.close(null)

    return lambda x, deriv, _lib=lib: _eval(_lib, x, deriv)


def _eval(lib, x, deriv):
    x = np.asarray(x, dtype=np.float64).reshape(-1, 18)
    buf = np.asfortranarray(x.T)
    energy = np.zeros(x.shape[0])
    grad = np.zeros((18, x.shape[0]), order="F")
    lib.cbe_eval(
        ctypes.c_int(x.shape[0]),
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        energy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(0 if deriv < 1 else 1),
    )
    return energy, np.ascontiguousarray(grad.T), None


def analytic_hessian(raw, x, step=1e-5):
    x = np.asarray(x, dtype=np.float64).reshape(-1, 18)
    n, d = x.shape
    eye = np.eye(d)
    acc = np.empty((n, d, d))
    for axis in range(d):
        _, gp, _ = raw(x + step * eye[axis], 1)
        _, gm, _ = raw(x - step * eye[axis], 1)
        acc[:, axis, :] = (gp - gm) / (2.0 * step)
    return 0.5 * (acc + np.transpose(acc, (0, 2, 1)))
