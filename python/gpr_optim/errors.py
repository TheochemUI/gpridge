# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Exception hierarchy for GPRidge.

Every error the library raises on purpose derives from
:class:`GPRidgeError`. The subclasses mirror the ``GPR_ERR_*`` status
codes of the C API (``gpr/capi/gpr_optim_c.h``) and carry the code as
:attr:`GPRidgeError.status`, so one classification serves C, C++ and
Python callers.

Each subclass also derives from the built-in exception that the same
failure raised before this hierarchy existed (``ValueError`` for a bad
argument, ``RuntimeError`` for a failed computation, ``MemoryError`` for
an allocation failure), so an ``except ValueError`` or ``except
RuntimeError`` written against older releases keeps catching it.

The compiled ``_core`` extension translates C++ exceptions with the
same rules as ``status_from_exception`` in ``gpr_optim_c.cpp``:

====================================  =========================
C++ exception                         Python exception
====================================  =========================
``std::bad_alloc``                    :class:`AllocationError`
``std::length_error``                 :class:`SizeLimitError`
``std::invalid_argument``             :class:`InvalidArgumentError`
``std::domain_error``                 :class:`InvalidArgumentError`
any other ``std::exception``          :class:`InternalError`
====================================  =========================

The ctypes bridge to ``libgpr_engine`` (:mod:`gpr_optim.engine`) speaks
the rgpot engine ABI, whose status codes are not the ``GPR_ERR_*`` set;
its failures raise :class:`EngineError` with the engine's return code.

This module imports nothing compiled, so it is available even when the
``_core`` extension is not.
"""

from __future__ import annotations

__all__ = [
    "GPRidgeError",
    "NullHandleError",
    "InvalidArgumentError",
    "NotTrainedError",
    "AllocationError",
    "CholeskyError",
    "OptimizerError",
    "NotConvergedError",
    "SizeLimitError",
    "OracleError",
    "UnsupportedError",
    "ABIError",
    "OutOfSupportError",
    "UnitMismatchError",
    "InternalError",
    "EngineError",
    "status_name",
    "error_for_status",
]


class GPRidgeError(Exception):
    """Base class of every error GPRidge raises on purpose.

    ``status`` is the matching ``GPR_ERR_*`` code (``0`` when the error
    has no C counterpart) and ``status_name`` its symbolic name.
    """

    status: int = 0
    status_name: str = ""


class NullHandleError(GPRidgeError, ValueError):
    """``GPR_ERR_NULL_HANDLE``: a required handle or object was absent."""

    status = -1
    status_name = "GPR_ERR_NULL_HANDLE"


class InvalidArgumentError(GPRidgeError, ValueError):
    """``GPR_ERR_INVALID_ARG``: a size, shape, key or value out of range."""

    status = -2
    status_name = "GPR_ERR_INVALID_ARG"


class NotTrainedError(GPRidgeError, ValueError):
    """``GPR_ERR_NOT_TRAINED``: the model has no training data.

    A ``ValueError``, as ``get_alpha`` on an untrained model raised before.
    """

    status = -3
    status_name = "GPR_ERR_NOT_TRAINED"


class AllocationError(GPRidgeError, MemoryError):
    """``GPR_ERR_ALLOC``: a memory allocation failed."""

    status = -4
    status_name = "GPR_ERR_ALLOC"


class CholeskyError(GPRidgeError, RuntimeError):
    """``GPR_ERR_CHOLESKY``: the covariance matrix is not positive definite."""

    status = -5
    status_name = "GPR_ERR_CHOLESKY"


class OptimizerError(GPRidgeError, RuntimeError):
    """``GPR_ERR_OPTIMIZER``: the hyperparameter optimizer failed."""

    status = -6
    status_name = "GPR_ERR_OPTIMIZER"


class NotConvergedError(GPRidgeError, RuntimeError):
    """``GPR_ERR_NOT_CONVERGED``: a search ended without converging."""

    status = -7
    status_name = "GPR_ERR_NOT_CONVERGED"


class SizeLimitError(GPRidgeError, ValueError):
    """``GPR_ERR_SIZE_LIMIT``: the problem exceeds an index limit."""

    status = -8
    status_name = "GPR_ERR_SIZE_LIMIT"


class OracleError(GPRidgeError, RuntimeError):
    """``GPR_ERR_ORACLE``: the oracle failed past the search's bound."""

    status = -9
    status_name = "GPR_ERR_ORACLE"


class UnsupportedError(GPRidgeError, NotImplementedError):
    """``GPR_ERR_UNSUPPORTED``: the feature is absent from this build."""

    status = -10
    status_name = "GPR_ERR_UNSUPPORTED"


class ABIError(GPRidgeError, RuntimeError):
    """``GPR_ERR_ABI``: header and library disagree."""

    status = -11
    status_name = "GPR_ERR_ABI"


class OutOfSupportError(GPRidgeError, ValueError):
    """``GPR_ERR_OUT_OF_SUPPORT``: a query's posterior energy standard
    deviation exceeds the caller's ``max_energy_std``."""

    status = -12
    status_name = "GPR_ERR_OUT_OF_SUPPORT"


class UnitMismatchError(GPRidgeError, ValueError):
    """``GPR_ERR_UNIT_MISMATCH``: inputs that must share a unit were
    computed in different ones, such as prefactor halves with different
    ``omega_scale``."""

    status = -13
    status_name = "GPR_ERR_UNIT_MISMATCH"


class InternalError(GPRidgeError, RuntimeError):
    """``GPR_ERR_INTERNAL``: any other failure inside the library."""

    status = -99
    status_name = "GPR_ERR_INTERNAL"


class EngineError(GPRidgeError, RuntimeError):
    """A failure reported by ``libgpr_engine`` over the rgpot engine ABI.

    ``code`` is the engine's return value (``None`` when the call
    returned a null handle instead of a code).
    """

    status_name = "RGPOT_ENGINE_ERROR"

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


_BY_STATUS = {
    cls.status: cls
    for cls in (
        NullHandleError,
        InvalidArgumentError,
        NotTrainedError,
        AllocationError,
        CholeskyError,
        OptimizerError,
        NotConvergedError,
        SizeLimitError,
        OracleError,
        UnsupportedError,
        ABIError,
        OutOfSupportError,
        UnitMismatchError,
        InternalError,
    )
}


def error_for_status(status: int) -> type[GPRidgeError]:
    """The exception class for a ``GPR_ERR_*`` code.

    Unknown codes map to :class:`InternalError`, as the C API reports
    them.
    """
    return _BY_STATUS.get(int(status), InternalError)


def status_name(status: int) -> str:
    """Short static name of a ``GPR_*`` status code (``gpr_status_name``)."""
    code = int(status)
    if code == 0:
        return "GPR_SUCCESS"
    cls = _BY_STATUS.get(code)
    if cls is not None:
        return cls.status_name
    return "GPR_ERR_UNKNOWN"
