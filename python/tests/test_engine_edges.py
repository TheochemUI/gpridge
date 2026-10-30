# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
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

from gpr_optim import engine as engine_module
from gpr_optim.engine import ActiveGPEngine
from gpr_optim.errors import EngineError, GPRidgeError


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
