#!/usr/bin/env python3
"""Dest rgmin L-BFGS over a flat f64 buffer.

The Baker endpoint relaxer reaches dest through this module. ASE stays
the documented fallback when librgmin is not on RGMIN_LIBRARY / the
loader path.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import (
    CFUNCTYPE,
    POINTER,
    c_char_p,
    c_double,
    c_int32,
    c_int64,
    c_size_t,
    c_uint8,
    c_uint16,
    c_uint32,
    c_uint64,
    c_void_p,
)


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", c_void_p),
        ("device_type", c_int32),
        ("device_id", c_int32),
        ("ndim", c_int32),
        ("dtype_code", c_uint8),
        ("dtype_bits", c_uint8),
        ("dtype_lanes", c_uint16),
        ("shape", POINTER(c_int64)),
        ("strides", POINTER(c_int64)),
        ("byte_offset", c_uint64),
    ]


class _DLManaged(ctypes.Structure):
    _fields_ = [
        ("ver_major", c_uint32),
        ("ver_minor", c_uint32),
        ("manager_ctx", c_void_p),
        ("deleter", c_void_p),
        ("flags", c_uint64),
        ("dl_tensor", _DLTensor),
    ]


class _Control(ctypes.Structure):
    _fields_ = [
        ("maxiter", c_size_t),
        ("gtol", c_double),
        ("istep", c_double),
        ("memory", c_size_t),
        ("maxmove", c_double),
    ]


class _Report(ctypes.Structure):
    _fields_ = [
        ("value", c_double),
        ("steps", c_size_t),
        ("grad_norm", c_double),
    ]


XTS_SUCCESS = 0
XTS_LBFGS = 3

_Eval = CFUNCTYPE(c_int32, c_void_p, c_void_p, POINTER(c_double))
_Grad = CFUNCTYPE(c_int32, c_void_p, c_void_p, c_void_p)


def _load():
    path = os.environ.get("RGMIN_LIBRARY", "librgmin.so")
    return ctypes.CDLL(path)


def _vec(tensor_ptr):
    import numpy as np

    managed = ctypes.cast(tensor_ptr, POINTER(_DLManaged)).contents
    t = managed.dl_tensor
    n = int(t.shape[0]) if t.shape else 0
    addr = t.data + int(t.byte_offset)
    return np.ctypeslib.as_array(ctypes.cast(addr, POINTER(c_double)), shape=(n,))


def minimize(x, energy_and_grad, *, maxiter=200, gtol=1e-6, memory=20, maxmove=0.0):
    """Minimize in place. x is a writable 1-D float64 numpy array."""
    import numpy as np

    lib = _load()
    lib.rgmin_tensor_borrow_cpu_f64.restype = c_void_p
    lib.rgmin_tensor_borrow_cpu_f64.argtypes = [POINTER(c_double), c_size_t]
    lib.rgmin_tensor_free.argtypes = [c_void_p]
    # Without argtypes ctypes passes the tensor pointer as c_int and
    # truncates the 64-bit address; the full signature also documents
    # the ABI.
    lib.rgmin_minimize.argtypes = [
        _Eval,
        _Grad,
        c_void_p,
        c_void_p,
        POINTER(_Control),
        c_int32,
        POINTER(_Report),
    ]
    lib.rgmin_minimize.restype = c_int32
    lib.rgmin_last_error.restype = c_char_p

    buf = np.ascontiguousarray(x, dtype=np.float64)
    xt = lib.rgmin_tensor_borrow_cpu_f64(
        buf.ctypes.data_as(POINTER(c_double)), buf.size
    )
    if not xt:
        raise RuntimeError("rgmin_tensor_borrow_cpu_f64 failed")

    cached = {"w": None, "e": None, "g": None}

    def at(w):
        if cached["w"] is not None and np.array_equal(cached["w"], w):
            return cached["e"], cached["g"]
        e, g = energy_and_grad(w)
        cached["w"] = np.array(w, copy=True)
        cached["e"] = float(e)
        cached["g"] = np.asarray(g, dtype=np.float64).copy()
        return cached["e"], cached["g"]

    def eval_cb(_user, xten, value_out):
        e, _g = at(_vec(xten))
        value_out[0] = float(e)
        return XTS_SUCCESS

    def grad_cb(_user, xten, gten):
        _e, g = at(_vec(xten))
        gout = _vec(gten)
        gout[:] = g
        return XTS_SUCCESS

    ev = _Eval(eval_cb)
    gv = _Grad(grad_cb)
    ctrl = _Control(maxiter, float(gtol), 1.0, int(memory), float(maxmove))
    out = _Report()
    st = lib.rgmin_minimize(
        ev, gv, None, xt, ctypes.byref(ctrl), XTS_LBFGS, ctypes.byref(out)
    )
    lib.rgmin_tensor_free(xt)
    x[:] = buf
    if st != XTS_SUCCESS:
        err = lib.rgmin_last_error()
        raise RuntimeError(err.decode() if err else f"rgmin_minimize status {st}")
    return {
        "value": float(out.value),
        "steps": int(out.steps),
        "grad_norm": float(out.grad_norm),
    }
