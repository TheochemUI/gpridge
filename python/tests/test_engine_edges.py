# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Failure paths of the ctypes engine bridge, against a stand-in library.

The stand-in answers every C call with a configured return value, so each
test fixes one status from the library and checks what the bridge raises.
"""

from __future__ import annotations

import ctypes
from unittest import mock

import numpy as np
import pytest

from gpridge import engine as engine_module
from gpridge.engine import ActiveGPEngine
from gpridge.errors import EngineError, GPRidgeError


@pytest.fixture
def library(monkeypatch):
    lib = mock.MagicMock()
    lib.rgpot_engine_create.return_value = 0x1000
    lib.rgpot_engine_set_callbacks.return_value = 0
    lib.rgpot_engine_hint.return_value = 0
    monkeypatch.setattr(engine_module.ctypes, "CDLL", lambda path: lib)
    return lib


def _oracle(positions, atomic_numbers, box):
    return 0.0, np.zeros_like(positions)


def test_default_library_comes_from_the_environment_then_the_loader(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(engine_module, "_PACKAGE_DIR", str(tmp_path))
    monkeypatch.setenv("GPR_ENGINE_LIBRARY", "/opt/lib/libgpr_engine.so")
    assert engine_module._default_library_path() == "/opt/lib/libgpr_engine.so"
    monkeypatch.delenv("GPR_ENGINE_LIBRARY")
    monkeypatch.setattr(engine_module, "find_library", lambda name: "libfound.so")
    assert engine_module._default_library_path() == "libfound.so"
    monkeypatch.setattr(engine_module, "find_library", lambda name: None)
    assert engine_module._default_library_path() == "libgpr_engine.so"


@pytest.mark.parametrize("name", ["libgpr_engine.so", "libgpr_engine.dylib"])
def test_a_packaged_library_comes_before_the_loader(monkeypatch, tmp_path, name):
    (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(engine_module, "_PACKAGE_DIR", str(tmp_path))
    monkeypatch.delenv("GPR_ENGINE_LIBRARY", raising=False)
    monkeypatch.setattr(engine_module, "find_library", lambda name: "libfound.so")
    assert engine_module._default_library_path() == str(tmp_path / name)


def test_engine_failures_are_engine_errors_with_the_code(library):
    library.rgpot_engine_hint.return_value = -2
    engine = ActiveGPEngine(_oracle)
    with pytest.raises(EngineError) as caught:
        engine.incorporate()
    assert caught.value.code == -2
    assert isinstance(caught.value, GPRidgeError)


def test_creation_failure_reports_the_library_message(library):
    library.rgpot_engine_create.return_value = None
    with pytest.raises(RuntimeError, match="rgpot_engine_create failed"):
        ActiveGPEngine(_oracle)


def test_rejected_callbacks_are_an_error(library):
    library.rgpot_engine_set_callbacks.return_value = 2
    with pytest.raises(RuntimeError, match="rejected the oracle"):
        ActiveGPEngine(_oracle)


def test_incorporate_reports_a_failed_hint(library):
    engine = ActiveGPEngine(_oracle)
    library.rgpot_engine_hint.return_value = 7
    with pytest.raises(RuntimeError, match="rgpot_engine_hint returned 7"):
        engine.incorporate()
    library.rgpot_engine_hint.return_value = 0
    engine.incorporate()


def test_force_reports_a_failed_status(library):
    engine = ActiveGPEngine(_oracle)
    library.rgpot_engine_force.return_value = 5
    with pytest.raises(RuntimeError, match="rgpot_engine_force returned 5"):
        engine.force(np.zeros((2, 3)), [1, 1])


def test_close_releases_the_handle_once_and_a_failing_destroy_is_swallowed(library):
    engine = ActiveGPEngine(_oracle, certify_below_force=0.01)
    engine.close()
    engine.close()
    assert library.rgpot_engine_destroy.call_count == 1
    again = ActiveGPEngine(_oracle)
    library.rgpot_engine_destroy.side_effect = OSError("gone")
    again.__del__()
    assert ctypes is not None


def test_abi_mismatch_and_buffer_validation_and_null_box(library):
    library.rgpot_engine_abi_version.return_value = 99
    with pytest.raises(EngineError, match="rgpot_engine_abi_version"):
        ActiveGPEngine(_oracle)
    library.rgpot_engine_abi_version.return_value = 1

    library.rgpot_engine_force.return_value = 0
    engine = ActiveGPEngine(_oracle)
    # Null box passes None rather than a zero 3x3 cell.
    engine.force(np.zeros((2, 3)), [1, 1], box=None)
    assert library.rgpot_engine_force.call_args[0][7] is None
    # Flat (3N,) positions and flat (9,) / (3, 3) box work.
    engine.force(np.zeros(6), [1, 1], box=np.eye(3).reshape(9))
    assert library.rgpot_engine_force.call_args[0][7] is not None
    engine.force(np.zeros((2, 3)), [1, 1], box=np.eye(3))
    assert library.rgpot_engine_force.call_args[0][7] is not None

    with pytest.raises(EngineError, match="positions must have shape"):
        engine.force(np.zeros((3, 2)), [1, 1])
    with pytest.raises(EngineError, match="positions contain a non-finite"):
        engine.force(np.array([[0.0, np.nan, 0.0]]), [1])
    with pytest.raises(EngineError, match="atomic_numbers must have length"):
        engine.force(np.zeros((2, 3)), [1])
    with pytest.raises(EngineError, match="box must have shape"):
        engine.force(np.zeros((2, 3)), [1, 1], box=np.zeros((2, 2)))
    with pytest.raises(EngineError, match="box contains a non-finite"):
        engine.force(np.zeros((2, 3)), [1, 1], box=np.full((3, 3), np.inf))

    # _invoke_oracle validation: null pointers, flat forces, bad shape, non-finite.
    pos = np.zeros((2, 3), dtype=np.float64)
    z = np.array([1, 1], dtype=np.int32)
    f = np.zeros((2, 3), dtype=np.float64)
    e = (ctypes.c_double * 1)(0.0)
    pos_p = pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    z_p = z.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    f_p = f.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    assert engine._invoke_oracle(None, 0, pos_p, z_p, f_p, e, None) == 1
    assert engine._invoke_oracle(None, 2, None, z_p, f_p, e, None) == 1

    flat_engine = ActiveGPEngine(lambda p, zn, b: (1.5, np.ones(6)))
    assert flat_engine._invoke_oracle(None, 2, pos_p, z_p, f_p, e, None) == 0
    assert e[0] == pytest.approx(1.5)
    assert np.all(f == 1.0)

    bad_shape = ActiveGPEngine(lambda p, zn, b: (1.0, np.zeros((3, 2))))
    assert bad_shape._invoke_oracle(None, 2, pos_p, z_p, f_p, e, None) == 1

    nan_engine = ActiveGPEngine(lambda p, zn, b: (float("nan"), np.zeros((2, 3))))
    assert nan_engine._invoke_oracle(None, 2, pos_p, z_p, f_p, e, None) == 1
