# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Gaussian-process free-energy surrogate on collective variables.

:class:`FreeEnergySurrogate` learns a free energy :math:`F(s)` from values
and, optionally, gradients :math:`\\nabla F` at points of a
collective-variable space, and estimates an overdamped Kramers-Langer rate
along a path with its posterior uncertainty. The library converts no units:
:math:`F`, its noise variances, ``beta`` and ``diffusion`` share whatever
units the caller uses. The surrogate does not see a bias potential; convert
a metadynamics bias, an umbrella-sampling window or a histogram to
:math:`F` first. A mean force, as thermodynamic integration or adaptive
biasing reports it, is :math:`-\\nabla F`; negate it into ``grad_F``.

Example::

    fes = FreeEnergySurrogate(2)
    fes.train(s, F, F_noise_var=var_F, grad_F=-mean_force,
              grad_noise_var=var_mean_force)
    F_mean, _, F_var = fes.predict(grid, with_variance=True)
    report = fes.rate_path(path, 0, len(path) - 1, beta=1.0,
                           diffusion=[1.0, 1.0])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gpr_optim import _core

__all__ = ["FreeEnergySurrogate", "RateReport", "noise_from_weights"]


@dataclass(frozen=True)
class RateReport:
    """Posterior summary of a Kramers-Langer rate along a path.

    Means and sample standard deviations are over the accepted draws, and
    the bounds are the equal-tailed interval of the requested mass.
    """

    barrier_mean: float
    barrier_std: float
    barrier_lower: float
    barrier_upper: float
    prefactor_mean: float
    prefactor_std: float
    rate_mean: float
    rate_std: float
    rate_lower: float
    rate_upper: float
    samples_requested: int
    samples_accepted: int
    saddle_gradient_norm: float


def _rows(name: str, value: ArrayLike, dimension: int) -> NDArray[np.float64]:
    array = np.ascontiguousarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != dimension:
        raise ValueError(
            f"{name} must have shape (n, {dimension}), got {array.shape}"
        )
    return array


def _vector(name: str, value: ArrayLike, length: int) -> NDArray[np.float64]:
    array = np.ascontiguousarray(value, dtype=np.float64)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    return array


def noise_from_weights(
    weights: ArrayLike, reference_variance: float, min_relative_weight: float
) -> NDArray[np.float64]:
    """Noise variances that scale as the inverse relative sample weight.

    The largest weight gets ``reference_variance``; a weight below
    ``min_relative_weight`` times the largest is treated as that floor. The
    approximation ignores correlation between samples.
    """
    w = np.ascontiguousarray(weights, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError(f"weights must be one-dimensional, got shape {w.shape}")
    return _core.fes_noise_from_weights(w, reference_variance, min_relative_weight)


class FreeEnergySurrogate:
    """GP surrogate of a free energy over ``dimension`` collective variables.

    The prior is a squared-exponential kernel with one length scale, or one
    per coordinate when ``ard`` is true, around the mean of the observed
    :math:`F`. ``noise_variance`` and ``jitter_variance`` add to every
    :math:`F` noise variance. ``gradient_noise_variance`` holds one variance
    per coordinate added to each observed gradient component, in the unit of
    :math:`F` squared per unit of that coordinate squared; ``None`` divides
    ``noise_variance + jitter_variance`` by the squared spread of the
    training points along each coordinate. ``signal_variance`` fixes the
    signal variance, which is otherwise fitted with the length scales.
    """

    def __init__(
        self,
        dimension: int,
        *,
        ard: bool = False,
        noise_variance: float | None = None,
        jitter_variance: float | None = None,
        gradient_noise_variance: ArrayLike | None = None,
        signal_variance: float | None = None,
        max_iter: int | None = None,
        tol_func: float | None = None,
        tol_sol: float | None = None,
    ) -> None:
        config = _core.FESConfig()
        config.ard = 1 if ard else 0
        gradient_noise = (
            None
            if gradient_noise_variance is None
            else _vector("gradient_noise_variance", gradient_noise_variance, dimension)
        )
        self._core = _core.FreeEnergySurrogate(
            dimension,
            config,
            sigma2=noise_variance,
            jitter_sigma2=jitter_variance,
            magn_sigma2=signal_variance,
            max_iter=max_iter,
            tol_func=tol_func,
            tol_sol=tol_sol,
            grad_noise_var=gradient_noise,
        )

    @property
    def dimension(self) -> int:
        """Number of collective variables."""
        return self._core.dimension

    @property
    def n_observations(self) -> int:
        """Training points of the last successful :meth:`train`."""
        return self._core.n_observations

    def train(
        self,
        s: ArrayLike,
        F: ArrayLike,
        *,
        F_noise_var: ArrayLike | None = None,
        grad_F: ArrayLike | None = None,
        grad_noise_var: ArrayLike | None = None,
        grad_present: ArrayLike | None = None,
    ) -> None:
        """Replace the training data and fit the hyperparameters.

        ``grad_F`` is the gradient :math:`\\nabla F`, the negative of the
        mean force. ``s`` and ``grad_F`` have shape ``(n, dimension)``.
        ``grad_noise_var``
        is required with ``grad_F`` and has the same shape, and
        ``grad_present`` marks the rows whose gradient is observed; without
        it every row is. A failed train keeps the previous posterior.
        """
        d = self.dimension
        points = _rows("s", s, d)
        n = points.shape[0]
        values = _vector("F", F, n)
        noise = None if F_noise_var is None else _vector("F_noise_var", F_noise_var, n)
        if grad_F is None:
            if grad_noise_var is not None or grad_present is not None:
                raise ValueError("grad_noise_var and grad_present need grad_F")
            self._core.train(points, values, noise)
            return
        if grad_noise_var is None:
            raise ValueError("grad_F needs grad_noise_var")
        gradients = _rows("grad_F", grad_F, d)
        gradient_noise = _rows("grad_noise_var", grad_noise_var, d)
        if gradients.shape[0] != n or gradient_noise.shape[0] != n:
            raise ValueError("grad_F and grad_noise_var need one row per point")
        if grad_present is None:
            present = np.ones(n, dtype=np.uint8)
        else:
            mask = np.asarray(grad_present)
            if mask.shape != (n,):
                raise ValueError(
                    f"grad_present must have shape ({n},), got {mask.shape}"
                )
            if mask.dtype != np.bool_ and not np.all((mask == 0) | (mask == 1)):
                raise ValueError("grad_present must hold only 0 and 1")
            present = np.ascontiguousarray(mask, dtype=np.uint8)
        self._core.train(points, values, noise, gradients, gradient_noise, present)

    def predict(
        self, s: ArrayLike, *, with_gradient: bool = False, with_variance: bool = False
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None]:
        """Posterior mean of :math:`F`, its gradient and its latent variance.

        The gradient and variance are ``None`` unless requested. The
        variance excludes observation noise.
        """
        points = _rows("s", s, self.dimension)
        return self._core.predict(points, with_gradient, with_variance)

    def rate_path(
        self,
        path: ArrayLike,
        reactant_index: int,
        product_index: int,
        *,
        beta: float,
        diffusion: ArrayLike,
        posterior_samples: int = 2048,
        seed: int = 0,
        credible_mass: float = 0.95,
        saddle_tolerance: float = 1e-6,
    ) -> RateReport:
        """Kramers-Langer rate from ``reactant_index`` to ``product_index``.

        The saddle is the stationary point of the posterior mean with one
        negative Hessian eigenvalue, searched from the highest interior
        path point until the gradient in length-scale units is at most
        ``saddle_tolerance`` times the prior standard deviation. No such
        point on the path raises
        :class:`~gpr_optim.errors.NotConvergedError`. Each posterior draw
        samples :math:`F` and its Hessian at the reactant and the saddle
        jointly and counts only when its barrier is positive, the reactant
        Hessian is positive definite and the saddle has one negative
        eigenvalue. A mean barrier that is not positive, or fewer than 90%
        counted draws, raise :class:`~gpr_optim.errors.UnsupportedError`.

        ``diffusion`` is the diagonal of the diffusion tensor, one entry per
        collective variable in its squared unit per time; the unstable rate
        is the negative eigenvalue of ``beta * diag(diffusion) @ H``.
        """
        points = _rows("path", path, self.dimension)
        diffusion_diagonal = _vector("diffusion", diffusion, self.dimension)
        config = _core.FESRateConfig()
        config.posterior_samples = posterior_samples
        config.seed = seed
        config.beta = beta
        config.credible_mass = credible_mass
        config.saddle_tolerance = saddle_tolerance
        report = self._core.rate_path(
            points, reactant_index, product_index, diffusion_diagonal, config
        )
        return RateReport(
            barrier_mean=report.barrier_mean,
            barrier_std=report.barrier_std,
            barrier_lower=report.barrier_lower,
            barrier_upper=report.barrier_upper,
            prefactor_mean=report.prefactor_mean,
            prefactor_std=report.prefactor_std,
            rate_mean=report.rate_mean,
            rate_std=report.rate_std,
            rate_lower=report.rate_lower,
            rate_upper=report.rate_upper,
            samples_requested=report.samples_requested,
            samples_accepted=report.samples_accepted,
            saddle_gradient_norm=report.saddle_gradient_norm,
        )
