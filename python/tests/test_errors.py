# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The exception hierarchy and its use by _core."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import gpr_optim
import gpr_optim._core as core
from gpr_optim import errors

HEADER = Path(__file__).resolve().parents[2] / "gpr" / "capi" / "gpr_optim_c.h"

STATUS_CLASSES = [
    errors.NullHandleError,
    errors.InvalidArgumentError,
    errors.NotTrainedError,
    errors.AllocationError,
    errors.CholeskyError,
    errors.OptimizerError,
    errors.NotConvergedError,
    errors.SizeLimitError,
    errors.OracleError,
    errors.UnsupportedError,
    errors.ABIError,
    errors.InternalError,
    errors.OutOfSupportError,
    errors.UnitMismatchError,
]


def test_every_c_status_code_has_one_class():
    codes = {
        name: int(value)
        for name, value in re.findall(
            r"^\s*(GPR_ERR_\w+)\s*=\s*(-?\d+)", HEADER.read_text(), re.M
        )
    }
    assert {cls.status_name: cls.status for cls in STATUS_CLASSES} == codes
    for cls in STATUS_CLASSES:
        assert errors.error_for_status(cls.status) is cls
    assert errors.error_for_status(-12345) is errors.InternalError


@pytest.mark.parametrize(
    "cls, builtin",
    [
        (errors.NullHandleError, ValueError),
        (errors.InvalidArgumentError, ValueError),
        (errors.SizeLimitError, ValueError),
        (errors.NotTrainedError, ValueError),
        (errors.CholeskyError, RuntimeError),
        (errors.OptimizerError, RuntimeError),
        (errors.NotConvergedError, RuntimeError),
        (errors.OracleError, RuntimeError),
        (errors.UnsupportedError, NotImplementedError),
        (errors.ABIError, RuntimeError),
        (errors.InternalError, RuntimeError),
        (errors.AllocationError, MemoryError),
        (errors.EngineError, RuntimeError),
        (errors.OutOfSupportError, ValueError),
        (errors.UnitMismatchError, ValueError),
    ],
)
def test_each_class_keeps_its_builtin_base(cls, builtin):
    with pytest.raises(builtin) as caught:
        raise cls("boom")
    assert isinstance(caught.value, errors.GPRidgeError)


def test_engine_error_carries_the_engine_code():
    error = errors.EngineError("rgpot_engine_force returned -2", -2)
    assert error.code == -2
    assert errors.EngineError("create failed").code is None


def test_classes_are_exported_from_the_package():
    for name in errors.__all__[:-1]:
        assert getattr(gpr_optim, name) is getattr(errors, name)
        assert name in gpr_optim.__all__


def test_binding_argument_checks_raise_invalid_argument():
    with pytest.raises(errors.InvalidArgumentError, match="linalg mode"):
        core.set_linalg_mode("neither")
    with pytest.raises(errors.InvalidArgumentError, match="at least 1"):
        core.set_linalg_threads(0)
    with pytest.raises(errors.InvalidArgumentError, match="Unknown parameter key"):
        core._validate_parameters({"not_a_parameter": 1})


def test_cpp_invalid_argument_is_translated():
    gpr = core.GaussianProcessRegression()
    with pytest.raises(errors.InvalidArgumentError, match="length scale count"):
        gpr.set_length_scales([1.0] * 97)


def test_untrained_alpha_raises_not_trained():
    with pytest.raises(errors.NotTrainedError, match="until the model has"):
        core.GaussianProcessRegression().get_alpha()


def test_matching_abi_raises_nothing():
    assert core.check_abi() is None
