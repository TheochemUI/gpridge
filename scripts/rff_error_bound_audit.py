#!/usr/bin/env python3
"""Audit an a-priori RFF bound for the gradient-enhanced Sexpat kernel.

This is an analysis tool, not a feature-count selector.  It evaluates the
explicit covering/Hoeffding specialization documented in
``docs/orgmode/development/design/rff_error_bound_feasibility.org`` and can
measure finite-feature kernel and posterior errors on deterministic synthetic
problems.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class UniformBound:
    derivative_order: int
    tolerance: float
    log10_features: float
    frequency_cap: float
    tail_bias: float
    covering_radius: float


def gaussian_frequency_moment_log(
    order: int, dimension: int, min_length_scale: float
) -> float:
    """Return log E[||omega||**order] for the isotropic worst case.

    Sexpat samples each frequency coordinate with variance ``2 / ell**2``.
    Replacing every ARD length by the smallest one stochastically dominates
    the frequency norm.
    """

    if order < 0 or dimension <= 0 or min_length_scale <= 0.0:
        raise ValueError("invalid Gaussian-frequency moment arguments")
    if order == 0:
        return 0.0
    return (
        order * math.log(2.0 / min_length_scale)
        + math.lgamma(0.5 * (dimension + order))
        - math.lgamma(0.5 * dimension)
    )


def _logaddexp(left: float, right: float) -> float:
    high = max(left, right)
    return high + math.log1p(math.exp(-abs(left - right)))


def _bound_terms(
    log_features: float,
    derivative_order: int,
    tolerance: float,
    dimension: int,
    min_length_scale: float,
    domain_diameter: float,
    delta: float,
    signal_variance: float,
) -> tuple[float, float, float, float] | None:
    """Return (log required D, B, tail bias, covering radius)."""

    order = derivative_order
    # A union bound over all D Gaussian frequencies assigns delta/4 to the
    # spectral-tail event.  ||z|| <= sqrt(p) + sqrt(2t) with probability
    # at least 1-exp(-t).
    frequency_cap = (
        math.sqrt(2.0)
        / min_length_scale
        * (
            math.sqrt(dimension)
            + math.sqrt(2.0 * (math.log(4.0 / delta) + log_features))
        )
    )
    log_tail_bias = math.log(2.0 * signal_variance) + 0.5 * (
        gaussian_frequency_moment_log(2 * order, dimension, min_length_scale)
        + math.log(delta / 4.0)
        - log_features
    )
    tail_bias = math.exp(log_tail_bias)
    concentration_tolerance = 0.5 * tolerance - tail_bias
    if concentration_tolerance <= 0.0:
        return None

    # The derivative error is Lipschitz on Q x Q once sampled frequencies are
    # capped.  The exact derivative contributes the corresponding moment.
    log_lipschitz = math.log(2.0 * math.sqrt(2.0) * signal_variance) + _logaddexp(
        (order + 1) * math.log(frequency_cap),
        gaussian_frequency_moment_log(order + 1, dimension, min_length_scale),
    )
    log_covering_radius = math.log(0.5 * tolerance) - log_lipschitz
    covering_radius = math.exp(log_covering_radius)

    # Q x Q lies in a 2p-dimensional ball of radius sqrt(2) R.  There are
    # 1, 2p and p^2 relevant coordinate derivatives at orders 0, 1 and 2.
    coordinate_count = (1, 2 * dimension, dimension * dimension)[order]
    log_cover_argument = (
        math.log(2.0 * math.sqrt(2.0) * domain_diameter) - log_covering_radius
    )
    log_one_plus = (
        log_cover_argument
        if log_cover_argument > 50.0
        else math.log1p(math.exp(log_cover_argument))
    )
    log_cover_count = 2.0 * dimension * log_one_plus
    concentration_log = math.log(8.0 * coordinate_count / delta) + log_cover_count

    # A truncated summand lies in [-2 a B^s, 2 a B^s].  Hoeffding at every
    # net point, followed by the coordinate and net union bounds, gives this
    # sufficient feature count.
    log_required = (
        math.log(8.0 * signal_variance * signal_variance)
        + 2.0 * order * math.log(frequency_cap)
        - 2.0 * math.log(concentration_tolerance)
        + math.log(concentration_log)
    )
    return log_required, frequency_cap, tail_bias, covering_radius


def uniform_feature_bound(
    derivative_order: int,
    tolerance: float,
    dimension: int,
    min_length_scale: float,
    domain_diameter: float,
    delta: float,
    signal_variance: float = 1.0,
) -> UniformBound:
    """Solve the implicit uniform RFF feature inequality in log space."""

    if derivative_order not in (0, 1, 2):
        raise ValueError("only kernel derivatives of orders 0, 1 and 2 are used")
    if (
        tolerance <= 0.0
        or dimension <= 0
        or min_length_scale <= 0.0
        or domain_diameter <= 0.0
        or not 0.0 < delta < 1.0
        or signal_variance <= 0.0
    ):
        raise ValueError("invalid uniform-bound arguments")

    low = 0.0
    high = 200.0
    while True:
        terms = _bound_terms(
            high,
            derivative_order,
            tolerance,
            dimension,
            min_length_scale,
            domain_diameter,
            delta,
            signal_variance,
        )
        if terms is not None and terms[0] <= high:
            break
        high *= 2.0
        if high > 4096.0:
            raise OverflowError("RFF feature bound exceeded exp(4096)")

    for _ in range(160):
        middle = 0.5 * (low + high)
        terms = _bound_terms(
            middle,
            derivative_order,
            tolerance,
            dimension,
            min_length_scale,
            domain_diameter,
            delta,
            signal_variance,
        )
        if terms is not None and terms[0] <= middle:
            high = middle
        else:
            low = middle
    required = _bound_terms(
        high,
        derivative_order,
        tolerance,
        dimension,
        min_length_scale,
        domain_diameter,
        delta,
        signal_variance,
    )
    assert required is not None
    return UniformBound(
        derivative_order=derivative_order,
        tolerance=tolerance,
        log10_features=high / math.log(10.0),
        frequency_cap=required[1],
        tail_bias=required[2],
        covering_radius=required[3],
    )


def _uniform_ball(
    rng: np.random.Generator, count: int, dimension: int, radius: float
) -> np.ndarray:
    points = rng.normal(size=(count, dimension))
    points /= np.linalg.norm(points, axis=1)[:, None]
    radial = rng.random(count) ** (1.0 / dimension)
    return radius * radial[:, None] * points


def empirical_derivative_errors(
    feature_counts: Iterable[int],
    dimension: int,
    length_scale: float,
    domain_diameter: float,
    signal_variance: float,
    seed: int,
    points: int = 8,
    coordinates: int = 24,
) -> list[dict[str, float | int]]:
    """Measure sampled kernel/first/mixed-second derivative errors."""

    counts = sorted({int(value) for value in feature_counts})
    if not counts or counts[0] <= 0:
        raise ValueError("feature counts must be positive")
    rng = np.random.Generator(np.random.MT19937(seed))
    x = _uniform_ball(rng, points, dimension, 0.5 * domain_diameter)
    omega = rng.normal(
        scale=math.sqrt(2.0) / length_scale,
        size=(counts[-1], dimension),
    )
    phase = rng.uniform(0.0, 2.0 * math.pi, size=counts[-1])
    first_coordinates = rng.choice(
        dimension, size=min(coordinates, dimension), replace=False
    )
    mixed_coordinates = np.column_stack(
        (
            rng.integers(0, dimension, size=coordinates),
            rng.integers(0, dimension, size=coordinates),
        )
    )
    projected = x @ omega.T + phase
    output: list[dict[str, float | int]] = []
    inverse_l2 = 1.0 / (length_scale * length_scale)
    for count in counts:
        max_kernel = 0.0
        max_first = 0.0
        max_second = 0.0
        w = omega[:count]
        for left in range(points):
            ul = projected[left, :count]
            for right in range(points):
                ur = projected[right, :count]
                delta_x = x[left] - x[right]
                exact_kernel = signal_variance * math.exp(
                    -inverse_l2 * float(delta_x @ delta_x)
                )
                approx_kernel = (
                    2.0 * signal_variance / count * float(np.cos(ul) @ np.cos(ur))
                )
                max_kernel = max(max_kernel, abs(approx_kernel - exact_kernel))

                weight_first = np.sin(ul) * np.cos(ur)
                approx_first = (
                    -2.0
                    * signal_variance
                    / count
                    * (w[:, first_coordinates].T @ weight_first)
                )
                exact_first = (
                    -2.0 * inverse_l2 * delta_x[first_coordinates] * exact_kernel
                )
                max_first = max(
                    max_first, float(np.max(np.abs(approx_first - exact_first)))
                )

                weight_second = np.sin(ul) * np.sin(ur)
                for first, second in mixed_coordinates:
                    approx_second = (
                        2.0
                        * signal_variance
                        / count
                        * float((w[:, first] * w[:, second]) @ weight_second)
                    )
                    exact_second = exact_kernel * (
                        (2.0 * inverse_l2 if first == second else 0.0)
                        - 4.0
                        * inverse_l2
                        * inverse_l2
                        * delta_x[first]
                        * delta_x[second]
                    )
                    max_second = max(max_second, abs(approx_second - exact_second))
        output.append(
            {
                "features": count,
                "max_kernel_error": max_kernel,
                "max_first_derivative_error": max_first,
                "max_mixed_second_derivative_error": max_second,
            }
        )
    return output


def _joint_features(
    x: np.ndarray, omega: np.ndarray, phase: np.ndarray, signal_variance: float
) -> np.ndarray:
    count, dimension = x.shape
    features = omega.shape[0]
    scale = math.sqrt(2.0 * signal_variance / features)
    projected = x @ omega.T + phase
    result = np.empty((count * (dimension + 1), features))
    result[:count] = scale * np.cos(projected)
    for row in range(count):
        result[count + row * dimension : count + (row + 1) * dimension] = (
            -scale * np.sin(projected[row])[None, :] * omega.T
        )
    return result


def _joint_exact(
    left: np.ndarray,
    right: np.ndarray,
    length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    nl, dimension = left.shape
    nr = right.shape[0]
    result = np.empty((nl * (dimension + 1), nr * (dimension + 1)))
    inverse_l2 = 1.0 / (length_scale * length_scale)
    identity = np.eye(dimension)
    for i in range(nl):
        row = np.r_[i, nl + i * dimension + np.arange(dimension)]
        for j in range(nr):
            column = np.r_[j, nr + j * dimension + np.arange(dimension)]
            delta_x = left[i] - right[j]
            kernel = signal_variance * math.exp(-inverse_l2 * float(delta_x @ delta_x))
            block = np.empty((dimension + 1, dimension + 1))
            block[0, 0] = kernel
            block[1:, 0] = -2.0 * inverse_l2 * delta_x * kernel
            block[0, 1:] = 2.0 * inverse_l2 * delta_x * kernel
            block[1:, 1:] = kernel * (
                2.0 * inverse_l2 * identity
                - 4.0 * inverse_l2 * inverse_l2 * np.outer(delta_x, delta_x)
            )
            result[np.ix_(row, column)] = block
    return result


def empirical_posterior_errors(
    feature_counts: Iterable[int],
    dimension: int,
    length_scale: float,
    domain_diameter: float,
    signal_variance: float,
    energy_noise: float,
    gradient_noise: float,
    seed: int,
) -> list[dict[str, float | int]]:
    """Compare exact and finite-feature posterior means on a feasible subset."""

    counts = sorted({int(value) for value in feature_counts})
    rng = np.random.Generator(np.random.MT19937(seed + 1))
    train = _uniform_ball(rng, 4, dimension, 0.5 * domain_diameter)
    query = train[:2] + 0.01 * _uniform_ball(rng, 2, dimension, 1.0)
    center = _uniform_ball(rng, 1, dimension, 0.25 * domain_diameter)[0]
    inverse_l2 = 1.0 / (length_scale * length_scale)
    displacement = train - center
    energy = np.exp(-inverse_l2 * np.sum(displacement * displacement, axis=1))
    gradient = -2.0 * inverse_l2 * displacement * energy[:, None]
    targets = np.r_[energy, gradient.reshape(-1)]

    exact_train = _joint_exact(train, train, length_scale, signal_variance)
    noise = np.r_[
        np.full(train.shape[0], energy_noise),
        np.full(train.shape[0] * dimension, gradient_noise),
    ]
    exact_train.flat[:: exact_train.shape[0] + 1] += noise
    exact_cross = _joint_exact(query, train, length_scale, signal_variance)
    exact_prediction = exact_cross @ np.linalg.solve(exact_train, targets)

    omega = rng.normal(
        scale=math.sqrt(2.0) / length_scale,
        size=(counts[-1], dimension),
    )
    phase = rng.uniform(0.0, 2.0 * math.pi, size=counts[-1])
    output: list[dict[str, float | int]] = []
    query_energy_rows = query.shape[0]
    for count in counts:
        train_features = _joint_features(
            train, omega[:count], phase[:count], signal_variance
        )
        query_features = _joint_features(
            query, omega[:count], phase[:count], signal_variance
        )
        approximate_train = train_features @ train_features.T
        approximate_train.flat[:: approximate_train.shape[0] + 1] += noise
        approximate_prediction = (
            query_features
            @ train_features.T
            @ np.linalg.solve(approximate_train, targets)
        )
        difference = approximate_prediction - exact_prediction
        output.append(
            {
                "features": count,
                "max_energy_prediction_error": float(
                    np.max(np.abs(difference[:query_energy_rows]))
                ),
                "max_force_prediction_error": float(
                    np.max(np.abs(difference[query_energy_rows:]))
                ),
            }
        )
    return output


def tls_audit(empirical: bool = False) -> dict[str, object]:
    geometries = 811
    cartesian_dimension = 135
    moving_atoms = cartesian_dimension // 3
    descriptor_dimension = moving_atoms * (moving_atoms - 1) // 2
    rows = geometries * (cartesian_dimension + 1)
    force_tolerance = 0.0514221
    energy_noise = 1.0e-6
    gradient_noise = 1.0e-4
    length_scale = 0.29
    domain_diameter = 1.0
    delta = 0.01
    signal_variance = 1.0
    jacobian_bound = 1.0  # Optimistic finite surrogate; no global bound exists.

    direct_tolerances = (
        math.sqrt(energy_noise),
        min(force_tolerance, math.sqrt(gradient_noise)) / jacobian_bound,
        min(force_tolerance, math.sqrt(gradient_noise))
        / (jacobian_bound * jacobian_bound),
    )
    direct = [
        uniform_feature_bound(
            order,
            direct_tolerances[order],
            descriptor_dimension,
            length_scale,
            domain_diameter,
            delta,
            signal_variance,
        )
        for order in range(3)
    ]
    stability_tolerance = min(energy_noise, gradient_noise) / (2.0 * rows)
    posterior = [
        uniform_feature_bound(
            order,
            stability_tolerance,
            descriptor_dimension,
            length_scale,
            domain_diameter,
            delta,
            signal_variance,
        )
        for order in range(3)
    ]
    active_log10 = max(bound.log10_features for bound in direct)
    posterior_log10 = max(bound.log10_features for bound in posterior)
    result: dict[str, object] = {
        "assumptions": {
            "geometries": geometries,
            "cartesian_dimension": cartesian_dimension,
            "moving_atoms": moving_atoms,
            "descriptor_dimension": descriptor_dimension,
            "joint_rows": rows,
            "signal_variance": signal_variance,
            "min_length_scale": length_scale,
            "descriptor_domain_diameter": domain_diameter,
            "confidence": 1.0 - delta,
            "energy_noise_variance": energy_noise,
            "gradient_noise_variance": gradient_noise,
            "force_tolerance": force_tolerance,
            "optimistic_descriptor_jacobian_l1_bound": jacobian_bound,
        },
        "dense_exact": {
            "full_gram_bytes": rows * rows * 8,
            "lower_triangle_bytes": rows * (rows + 1) // 2 * 8,
            "cholesky_flops": rows**3 / 3.0,
            "geometry_tiles_per_triangle": geometries * (geometries + 1) // 2,
            "coefficients_per_full_matvec": rows * rows,
        },
        "direct_kernel_derivative_bounds": [asdict(value) for value in direct],
        "posterior_stability_tolerance": stability_tolerance,
        "posterior_stability_bounds": [asdict(value) for value in posterior],
        "selected_direct_log10_features": active_log10,
        "selected_direct_log10_normal_matrix_bytes": (
            math.log10(8.0) + 2.0 * active_log10
        ),
        "selected_posterior_log10_features": posterior_log10,
        "selected_posterior_log10_normal_matrix_bytes": (
            math.log10(8.0) + 2.0 * posterior_log10
        ),
        "rff_replacement_gate_log10_ratio": (
            math.log10(2.0) + active_log10 - math.log10(rows)
        ),
    }
    if empirical:
        counts = (512, 2048, 8192)
        result["empirical_derivative_errors"] = empirical_derivative_errors(
            counts,
            descriptor_dimension,
            length_scale,
            domain_diameter,
            signal_variance,
            seed=42,
        )
        result["empirical_posterior_errors"] = empirical_posterior_errors(
            counts,
            cartesian_dimension,
            length_scale,
            domain_diameter,
            signal_variance,
            energy_noise,
            gradient_noise,
            seed=42,
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--empirical",
        action="store_true",
        help="also run deterministic sampled derivative and posterior checks",
    )
    parser.add_argument("--output", help="write JSON to this path")
    args = parser.parse_args()
    payload = json.dumps(tls_audit(empirical=args.empirical), indent=2) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(payload)
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
