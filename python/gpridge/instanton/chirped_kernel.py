# SPDX-License-Identifier: MIT
"""Goswami chirped imaginary-time and kink-warped phase-space GP kernels.

This module extends :mod:`gpridge.instanton.circle_hess` and
:mod:`gpridge.instanton.cokriging` to the chirped imaginary-time maps introduced
for deep-tunnelling spectral instantons:

1. :class:`ChirpSchedule` -- uniform, barrier-sinh, and Goswami
   deformed-cosine (:math:`\\tau_0`-matched) imaginary-time reparameterizations
   :math:`\\tau(u) : [0, 1] \\to [0, P]` with positive metric
   :math:`a(u) = d\\tau/du > 0`.
2. :class:`ChirpedPathHessianGP` -- generalizes
   :class:`gpridge.instanton.circle_hess.PathHessianGP` from
   the uniform cosine coordinate :math:`\\cos(2\\pi\\tau/\\beta)` to the Goswami chirped
   coordinate :math:`\\xi(\\tau) = \\cos(\\pi u(\\tau))`, resolving the
   :math:`O(\\tau_0)` barrier-crossing kink at arbitrarily large :math:`\\beta`
   while preserving exact bounce reflection symmetry
   :math:`\\tau \\leftrightarrow \\beta - \\tau`.
3. :func:`chirped_action_bayesian_quadrature` and
   :func:`goswami_factor_two_moment` -- closed-form Bayesian quadrature for the
   chirped Euclidean potential half-action
   :math:`S_V = \\int_0^1 a(u)\\,V(Q(u))\\,du` and the two-moment conformal
   Abel--Dunham Goswami factor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .cokriging import cov_e_hform, cov_f_hform, cov_hh_form


@dataclass(frozen=True)
class ChirpSchedule:
    """Smooth monotone imaginary-time reparameterization :math:`\\tau(u)` on :math:`u \\in [0, 1]`."""

    kind: str = "uniform"
    alpha: float = 0.0
    delta1: float = 0.0
    delta2: float = 0.0
    delta3: float = 0.0
    u0: float = 0.0

    @classmethod
    def uniform(cls) -> "ChirpSchedule":
        return cls(kind="uniform")

    @classmethod
    def barrier_sinh(cls, alpha: float, u0: float = 0.0) -> "ChirpSchedule":
        if not (math.isfinite(alpha) and alpha > 0.0 and 0.0 <= u0 < 1.0):
            raise ValueError("barrier_sinh requires alpha > 0 and u0 in [0, 1)")
        return cls(kind="barrier_sinh", alpha=float(alpha), u0=float(u0))

    @classmethod
    def barrier_sinh_matched(
        cls, half_period: float, omega_ref: float
    ) -> "ChirpSchedule":
        """Match the instanton barrier-core width :math:`\\tau_{\\mathrm{core}} = \\pi\\sqrt{3}/\\omega_{\\mathrm{ref}}` at :math:`u=0`."""
        if not (half_period > 0.0 and omega_ref > 0.0):
            raise ValueError("half_period and omega_ref must be positive")
        tau_core = math.pi * math.sqrt(3.0) / omega_ref
        target = half_period / tau_core
        if target <= 1.000001:
            return cls.uniform()
        lo, hi = 1e-6, 50.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if math.sinh(mid) / mid < target:
                lo = mid
            else:
                hi = mid
        return cls.barrier_sinh(0.5 * (lo + hi), 0.0)

    @classmethod
    def goswami(
        cls,
        half_period: float,
        omega_ref: float = 2.0,
        delta1: float = 0.25,
        delta2: float = 0.05,
    ) -> "ChirpSchedule":
        """Goswami deformed-cosine hyperbolic chirp schedule."""
        if not (
            half_period > 0.0 and omega_ref > 0.0 and abs(delta1) + abs(delta2) <= 0.95
        ):
            raise ValueError("invalid goswami parameters")
        tau_core = math.pi * math.sqrt(3.0) / omega_ref
        theta_prime_0 = 1.0 - delta1 - delta2
        target = (half_period / tau_core) * theta_prime_0
        if target <= 1.000001:
            return cls.uniform()
        lo, hi = 1e-6, 50.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if math.sinh(mid) / mid < target:
                lo = mid
            else:
                hi = mid
        return cls(
            kind="goswami_deformed_cosine",
            alpha=0.5 * (lo + hi),
            delta1=float(delta1),
            delta2=float(delta2),
            u0=0.0,
        )

    @classmethod
    def goswami_deformed_cosine(
        cls,
        half_period: float,
        omega_ref: float = 2.0,
        delta1: float = 0.25,
        delta2: float = 0.05,
    ) -> "ChirpSchedule":
        """Alias for :meth:`goswami`."""
        return cls.goswami(half_period, omega_ref, delta1, delta2)

    @classmethod
    def goswami_warren(
        cls,
        half_period: float,
        omega_ref: float = 2.0,
        delta1: float = 0.25,
        delta2: float = 0.05,
    ) -> "ChirpSchedule":
        """Alias for :meth:`goswami`."""
        return cls.goswami(half_period, omega_ref, delta1, delta2)

    @classmethod
    def goswami_harmonic3(
        cls,
        half_period: float,
        omega_ref: float = 2.0,
        delta1: float = 0.25,
        delta2: float = 0.08,
        delta3: float = -0.02,
    ) -> "ChirpSchedule":
        """Three-harmonic Goswami deformed-cosine hyperbolic chirp schedule."""
        if not (
            half_period > 0.0
            and omega_ref > 0.0
            and abs(delta1) + abs(delta2) + abs(delta3) <= 0.95
        ):
            raise ValueError("invalid goswami_harmonic3 parameters")
        tau_core = math.pi * math.sqrt(3.0) / omega_ref
        theta_prime_0 = 1.0 - delta1 - delta2 - delta3
        target = (half_period / tau_core) * theta_prime_0
        if target <= 1.000001:
            return cls.uniform()
        lo, hi = 1e-6, 50.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if math.sinh(mid) / mid < target:
                lo = mid
            else:
                hi = mid
        return cls(
            kind="goswami_deformed_cosine",
            alpha=0.5 * (lo + hi),
            delta1=float(delta1),
            delta2=float(delta2),
            delta3=float(delta3),
            u0=0.0,
        )

    def _deformed_v(self, u: float) -> tuple[float, float]:
        if self.kind == "goswami_deformed_cosine":
            v = (
                u
                - (self.delta1 / math.pi) * math.sin(math.pi * u)
                - (self.delta2 / (2.0 * math.pi)) * math.sin(2.0 * math.pi * u)
                - (self.delta3 / (3.0 * math.pi)) * math.sin(3.0 * math.pi * u)
            )
            dv = (
                1.0
                - self.delta1 * math.cos(math.pi * u)
                - self.delta2 * math.cos(2.0 * math.pi * u)
                - self.delta3 * math.cos(3.0 * math.pi * u)
            )
            return v, dv
        return u, 1.0

    def _hyperbolic_parts(self, u: float, half_period: float) -> tuple[float, float]:
        """Return tau and dtau/du without overflowing sinh or cosh.

        tau/P = (sinh C - sinh(-A)) / (sinh B - sinh(-A)) with
        A = alpha * u0, B = alpha * (1 - u0), and C = alpha * (v(u) - u0).
        math.sinh and math.cosh raise OverflowError past ~710, and
        alpha * cosh(alpha) becomes inf near 704 while alpha * coth(alpha)
        is still the finite derivative.  A huge half-period overflows the
        same product at moderate alpha.  Arguments that fit in the unscaled
        expression use it unchanged.
        """
        v, dv = self._deformed_v(u)
        amplitude = self.alpha
        origin = self.u0
        offset = amplitude * origin
        right = amplitude * (1.0 - origin)
        center = amplitude * (v - origin)
        largest = max(abs(offset), abs(right), abs(center))
        scaled = largest > 700.0
        if (
            not scaled
            and half_period > 0.0
            and amplitude != 0.0
            and largest > 0.0
            and math.log(half_period) + math.log(abs(amplitude)) + largest > 700.0
        ):
            scaled = True
        if not scaled:
            left = math.sinh(-amplitude * origin)
            right_sinh = math.sinh(amplitude * (1.0 - origin))
            center_sinh = math.sinh(amplitude * (v - origin))
            denominator = right_sinh - left
            tau = half_period * (center_sinh - left) / denominator
            slope = (
                half_period
                * amplitude
                * math.cosh(amplitude * (v - origin))
                * dv
                / denominator
            )
            return tau, slope
        scale = largest

        def scaled_sinh(value: float) -> float:
            return 0.5 * (math.exp(value - scale) - math.exp(-value - scale))

        def scaled_cosh(value: float) -> float:
            magnitude = abs(value)
            return 0.5 * (math.exp(magnitude - scale) + math.exp(-magnitude - scale))

        denominator = scaled_sinh(right) - scaled_sinh(-offset)
        ratio = (scaled_sinh(center) - scaled_sinh(-offset)) / denominator
        slope = amplitude * scaled_cosh(center) * dv / denominator
        return half_period * ratio, half_period * slope

    def tau(self, u: float, half_period: float) -> float:
        if self.kind == "uniform" or self.alpha == 0.0:
            return u * half_period
        value, _slope = self._hyperbolic_parts(u, half_period)
        return value

    def dtau_du(self, u: float, half_period: float) -> float:
        if self.kind == "uniform" or self.alpha == 0.0:
            return half_period
        _value, slope = self._hyperbolic_parts(u, half_period)
        return slope

    def invert_tau(self, tau_target: float, half_period: float) -> float:
        if tau_target <= 0.0:
            return 0.0
        if tau_target >= half_period:
            return 1.0
        if self.kind == "uniform" or self.alpha == 0.0:
            return float(np.clip(tau_target / half_period, 0.0, 1.0))
        lo, hi = 0.0, 1.0
        u = float(np.clip(tau_target / half_period, 0.0, 1.0))
        for _ in range(64):
            f = self.tau(u, half_period) - tau_target
            # Residual against tau, not against the period.  For alpha >= 40
            # the wing satisfies tau(u) << 1 ulp of P, so the old absolute
            # test accepted the uniform guess and returned the wrong coordinate.
            if abs(f) <= 1e-15 * tau_target:
                break
            if f < 0.0:
                lo = u
            else:
                hi = u
            df = self.dtau_du(u, half_period)
            cand = u - f / df if df > 0.0 else 0.5 * (lo + hi)
            u = cand if (lo < cand < hi) else 0.5 * (lo + hi)
        return u


class ChirpedPathHessianGP:
    """Warped circle Hessian GP in the Goswami coordinate :math:`\\xi(\\tau) = \\cos(\\pi u(\\tau))`."""

    def __init__(
        self,
        schedule: ChirpSchedule,
        half_period: float,
        d: int,
        length: float = 0.4,
        jitter: float = 1e-10,
    ) -> None:
        half_period = float(half_period)
        if not math.isfinite(half_period) or half_period <= 0.0:
            raise ValueError("half_period must be positive")
        self.schedule = schedule
        self.half_period = half_period
        self.d = int(d)
        self.length = float(length)
        self.jitter = float(jitter)
        self._phis: list[float] = []
        self._values: list[np.ndarray] = []
        self._chol: tuple[np.ndarray, bool] | None = None
        self._alpha: np.ndarray | None = None
        self._sigma2: np.ndarray | None = None

    @property
    def n_samples(self) -> int:
        return len(self._phis)

    def warped_angle_from_tau(self, tau: float) -> float:
        beta = 2.0 * self.half_period
        wrapped = float(tau) % beta
        folded = beta - wrapped if wrapped > self.half_period else wrapped
        u = self.schedule.invert_tau(folded, self.half_period)
        return math.pi * max(0.0, min(1.0, u))

    def add_tau(self, taus: np.ndarray, hessians: np.ndarray) -> int:
        taus = np.asarray(taus, dtype=np.float64).reshape(-1)
        hessians = np.asarray(hessians, dtype=np.float64).reshape(
            len(taus), self.d * self.d
        )
        added = 0
        for tau, h_row in zip(taus, hessians):
            phi = self.warped_angle_from_tau(float(tau))
            if any(abs(phi - p) < 1e-8 for p in self._phis):
                continue
            self._phis.append(phi)
            self._values.append(h_row.copy())
            added += 1
        if added > 0:
            self._chol = None
            self._alpha = None
        return added

    def _design(self, ell: float) -> np.ndarray:
        c = np.cos(np.asarray(self._phis, dtype=np.float64))
        diff = (c[:, None] - c[None, :]) / ell
        K = np.exp(-0.5 * diff * diff)
        K[np.diag_indices_from(K)] += self.jitter
        return K

    def fit(self, grid: np.ndarray | None = None) -> float:
        n = self.n_samples
        if n == 0:
            raise RuntimeError("ChirpedPathHessianGP.fit: no samples")
        if n < 2:
            self.length = 0.5
            self._factor(self.length)
            return self.length
        if grid is None:
            grid = np.geomspace(0.05, 1.5, 8)
        Y = np.vstack(self._values)
        best_ell = self.length
        best_score = -np.inf
        for ell in grid:
            ell = float(ell)
            if not math.isfinite(ell) or ell <= 0.0:
                continue
            K = self._design(ell)
            try:
                cf = cho_factor(K, lower=True, check_finite=False)
                alpha = cho_solve(cf, Y, check_finite=False)
            except np.linalg.LinAlgError:
                continue
            s2 = np.maximum(np.sum(Y * alpha, axis=0) / n, 1e-18)
            logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
            score = float(np.sum(-0.5 * n * np.log(s2) - 0.5 * logdet))
            if math.isfinite(score) and score > best_score:
                best_score = score
                best_ell = ell
        self.length = best_ell
        self._factor(best_ell)
        return self.length

    def _factor_once(self, ell: float):
        Y = np.vstack(self._values)
        K = self._design(ell)
        chol = cho_factor(K, lower=True, check_finite=False)
        alpha = cho_solve(chol, Y, check_finite=False)
        return chol, alpha

    def _factor(self, ell: float) -> None:
        try:
            self._chol, self._alpha = self._factor_once(ell)
        except np.linalg.LinAlgError:
            # The grid search skips a length whose solve is singular.
            # The chosen length is factored again, outside that guard.
            # Retry the documented 0.4 length unless that is this length,
            # or there is only one sample (fit uses 0.5 there).
            if self.n_samples < 2 or ell == 0.4:
                raise
            self.length = 0.4
            self._chol, self._alpha = self._factor_once(0.4)
        Y = np.vstack(self._values)
        self._sigma2 = np.maximum(
            np.sum(Y * self._alpha, axis=0) / len(self._phis), 0.0
        )

    def predict_tau(self, query_taus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._alpha is None:
            self.fit()
        assert (
            self._chol is not None
            and self._alpha is not None
            and self._sigma2 is not None
        )
        q_taus = np.asarray(query_taus, dtype=np.float64).reshape(-1)
        train_phis = np.asarray(self._phis, dtype=np.float64)
        q_phis = np.array(
            [self.warped_angle_from_tau(float(t)) for t in q_taus], dtype=np.float64
        )
        for i, qp in enumerate(q_phis):
            close = np.abs(train_phis - qp) < 1e-8
            if np.any(close):
                q_phis[i] = train_phis[int(np.argmax(close))]
        cq = np.cos(q_phis)
        ct = np.cos(train_phis)
        cross = np.exp(-0.5 * ((cq[:, None] - ct[None, :]) / self.length) ** 2)
        mean = (cross @ self._alpha).reshape(len(q_taus), self.d, self.d)
        mean = 0.5 * (mean + np.swapaxes(mean, -1, -2))
        v = solve_triangular(self._chol[0], cross.T, lower=True, check_finite=False)
        var_unit = np.maximum(1.0 - np.sum(v * v, axis=0), 0.0)
        std = np.sqrt(var_unit * float(np.mean(self._sigma2)))
        return mean, std


def chirped_action_bayesian_quadrature(
    energy_cov_post: np.ndarray,
    node_energies_mean: np.ndarray,
    lobatto_weights_u: np.ndarray,
    metric_dtau_du: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Closed-form Bayesian quadrature of :math:`S_V = \\int_0^1 a(u)\\,V(Q(u))\\,du`."""
    w_u = np.asarray(lobatto_weights_u, dtype=np.float64).reshape(-1)
    a_u = np.asarray(metric_dtau_du, dtype=np.float64).reshape(-1)
    e_mean = np.asarray(node_energies_mean, dtype=np.float64).reshape(-1)
    cov = np.asarray(energy_cov_post, dtype=np.float64)
    w_a = w_u * a_u
    sv_mean = float(np.dot(w_a, e_mean))
    sv_var = max(0.0, float(w_a @ cov @ w_a))
    node_var = np.maximum(0.0, np.diag(cov))
    acquisition = (w_a * w_a) * node_var
    return {
        "potential_half_action_mean": sv_mean,
        "potential_half_action_variance": sv_var,
        "potential_half_action_std": math.sqrt(sv_var),
        "node_energy_variance": node_var,
        "node_acquisition_score": acquisition,
        "most_uncertain_node": int(np.argmax(acquisition)),
    }


def goswami_factor_two_moment(
    energy: float,
    barrier_energy: float,
    reactant_energy: float,
    one_way_action: float,
    half_period: float,
    moment_i3: float | None = None,
    hbar: float = 1.0,
) -> dict[str, float]:
    """Two-moment conformal Abel-Dunham Goswami factor."""
    delta_v = barrier_energy - reactant_energy
    delta_e_top = barrier_energy - energy
    delta_e_react = energy - reactant_energy
    if not (
        delta_v > 0.0
        and delta_e_top > 0.0
        and delta_e_react > 0.0
        and hbar > 0.0
        and math.isfinite(hbar)
        and math.isfinite(half_period)
        and half_period > 0.0
    ):
        raise ValueError(
            "invalid energies, half_period, or hbar for goswami_factor_two_moment"
        )
    eps = delta_e_top / delta_v
    r = math.sqrt(max(0.0, min(1.0, delta_e_react / delta_v)))
    zeta = (1.0 - r) / (1.0 + r)
    s0 = 2.0 * one_way_action
    eta1 = one_way_action / (2.0 * delta_e_top * half_period)
    d1 = 1.0 - 2.0 * eta1
    if moment_i3 is not None:
        if not math.isfinite(one_way_action) or one_way_action == 0.0:
            raise ValueError(
                "one_way_action must be finite and non-zero when moment_i3 is set"
            )
        eta2 = moment_i3 / (3.0 * delta_e_top * one_way_action)
        d2 = 1.0 - 2.0 * eta2
        eckart_null = d1 - 3.0 * d2
        q1 = 3.0 * (4.0 * d2 - d1)
        x_inv = 0.25 * (math.sqrt(max(0.0, 1.0 + 8.0 * q1)) - 1.0)
        z0_inv = 0.25 * (math.sqrt(max(0.0, 1.0 + 8.0 * zeta)) - 1.0)
        w_anh = (x_inv / z0_inv) + 40.0 * (eckart_null / eps) if z0_inv > 1e-15 else 0.0
        w_anh = max(0.0, min(4.0, w_anh))
    else:
        eta2 = float("nan")
        eckart_null = 0.0
        w_anh = max(0.0, min(1.0, d1 / zeta)) if zeta > 1e-12 else 0.0

    alpha_e = 2.0 * delta_e_react * half_period / hbar
    b0 = 0.5 * s0 / hbar + alpha_e
    d_eff = math.sqrt(max(0.0, 4.0 * b0 * b0 - math.pi * math.pi))
    one_minus_exp = 1.0 - math.exp(-2.0 * alpha_e)
    if alpha_e > 1e-12 and w_anh > 0.0 and one_minus_exp > 0.0:
        cosh_tail = 2.0 * math.log1p(math.exp(-d_eff))
        delta_sigma = w_anh * (
            d_eff - 2.0 * b0 + cosh_tail - 2.0 * math.log(one_minus_exp)
        )
    else:
        delta_sigma = 0.0

    sigma_eff = s0 / hbar + delta_sigma
    log_one_plus_exp = (
        sigma_eff + math.exp(-sigma_eff)
        if sigma_eff > 40.0
        else math.log1p(math.exp(sigma_eff))
    )
    log_g = s0 / hbar - log_one_plus_exp
    return {
        "log_g": log_g,
        "g": math.exp(log_g),
        "transmission": math.exp(-log_one_plus_exp),
        "eta_shape": eta1,
        "eta2_shape": eta2,
        "eckart_null_residual": eckart_null,
        "anharmonic_weight": w_anh,
        "delta_sigma_dunham": delta_sigma,
        "sigma_eff": sigma_eff,
    }


__all__ = [
    "ChirpSchedule",
    "ChirpedPathHessianGP",
    "chirped_action_bayesian_quadrature",
    "goswami_factor_two_moment",
    "cov_e_hform",
    "cov_f_hform",
    "cov_hh_form",
]
