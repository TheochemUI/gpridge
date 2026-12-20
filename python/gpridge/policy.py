# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Training policies for the accelerated searches.

A policy decides whether a search calls the true potential, which measured
rows enter the training set, and whether the hyperparameters are refit.
``None`` leaves every decision with the engine. :class:`DefaultPolicy` asks
the same questions and returns the engine's answers.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "DefaultPolicy",
    "DistanceDedupPolicy",
    "FreezeHyperparametersPolicy",
    "SizeCapPolicy",
    "VarianceThresholdPolicy",
    "farthest_point_indices",
]


def _flat(row):
    if isinstance(row, dict) and "positions" in row:
        row = row["positions"]
    elif hasattr(row, "positions"):
        row = row.positions
    return np.asarray(row, dtype=float).reshape(-1)


def _squared_distance(left, right):
    if left.shape != right.shape or left.size == 0:
        return math.inf
    delta = left - right
    return float(delta @ delta)


def farthest_point_indices(rows, max_size):
    """Indices of a farthest-point subset, in the original order.

    Row 0 stays. Each later row is the one whose Euclidean distance to the
    nearest kept row is largest. Ties among finite distances take the lowest
    index. A non-finite row and a NaN distance are skipped. ``max_size``
    is at least 1. A set that is already small enough is returned unchanged.
    """
    points = [_flat(row) for row in rows]
    n = len(points)
    if max_size >= n:
        return list(range(n))
    if n == 0 or max_size <= 0:
        return []
    chosen = [False] * n
    nearest = [math.inf] * n
    chosen[0] = True
    kept = [0]
    for i in range(1, n):
        nearest[i] = _squared_distance(points[i], points[0])
    while len(kept) < max_size:
        best = -1
        best_distance = -1.0
        for i in range(1, n):
            if chosen[i]:
                continue
            if not np.isfinite(points[i]).all():
                continue
            distance = nearest[i]
            if math.isnan(distance):
                continue
            if best < 0 or distance > best_distance:
                best = i
                best_distance = distance
        if best < 0:
            break
        chosen[best] = True
        kept.append(best)
        for i in range(1, n):
            if chosen[i]:
                continue
            distance = _squared_distance(points[i], points[best])
            nearest[i] = min(nearest[i], distance)
    return sorted(kept)


class DefaultPolicy:
    """The engine's own answers, as a policy object."""

    def should_call_oracle(self, state):
        return bool(state.engine_would_call_oracle)

    def select_training_points(self, candidates, current_set):
        del current_set
        return list(range(len(candidates)))

    def should_retrain_hyperparameters(self, state):
        return bool(state.engine_would_retrain)

    def should_rebuild_factor(self, state):
        return bool(state.engine_would_rebuild_factor)

    def retain_training_rows(self, rows):
        return list(range(len(rows)))


class SizeCapPolicy:
    """Keep at most ``max_size`` training rows.

    New rows are admitted. The stored set is then reduced to ``max_size``
    by :func:`farthest_point_indices`. ``max_size`` is an integer of at least 1.
    """

    def __init__(self, max_size):
        if isinstance(max_size, bool) or not isinstance(max_size, int):
            raise TypeError("max_size must be an integer of at least 1")
        if max_size < 1:
            raise ValueError("max_size must be an integer of at least 1")
        self.max_size = max_size

    def retain_training_rows(self, rows):
        return farthest_point_indices(rows, self.max_size)


class DistanceDedupPolicy:
    """Drop a candidate closer than ``min_distance`` to a kept row.

    The distance is the Euclidean norm of the flat position difference, in
    the same length unit as the coordinates. A candidate is kept when that
    distance is greater than or equal to ``min_distance``, measured against
    the current training set and against candidates accepted earlier in the
    same call. A non-finite candidate is refused. ``min_distance`` is finite
    and positive, and its square is finite and positive.
    """

    def __init__(self, min_distance):
        distance = float(min_distance)
        squared = distance * distance
        if not (
            math.isfinite(distance)
            and distance > 0.0
            and math.isfinite(squared)
            and squared > 0.0
        ):
            raise ValueError("min_distance must be finite and positive")
        self.min_distance = distance

    def select_training_points(self, candidates, current_set):
        limit = self.min_distance * self.min_distance
        accepted = [_flat(row) for row in current_set]
        indices = []
        for i, candidate in enumerate(candidates):
            point = _flat(candidate)
            if not np.isfinite(point).all():
                continue
            close = any(_squared_distance(point, kept) < limit for kept in accepted)
            if close:
                continue
            indices.append(i)
            accepted.append(point)
        return indices


class VarianceThresholdPolicy:
    """Call the oracle only when the posterior energy variance is high.

    ``variance_threshold`` is the energy variance, in eV^2, above which a
    call the engine already wants is allowed. A variance that is not finite
    (no posterior yet) defers to the engine. A call the engine declined is
    not forced. The comparison is strict: a variance equal to the threshold
    does not call.
    """

    def __init__(self, variance_threshold):
        threshold = float(variance_threshold)
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError("variance_threshold must be finite and non-negative")
        self.variance_threshold = threshold

    def should_call_oracle(self, state):
        if not state.engine_would_call_oracle:
            return False
        variance = float(state.posterior_variance)
        if not math.isfinite(variance):
            return True
        return variance > self.variance_threshold


class FreezeHyperparametersPolicy:
    """Stop hyperparameter optimisation after ``freeze_after_oracle_calls``.

    While ``state.oracle_calls`` is strictly below that count, a refit the
    engine already wants still runs. At the count, and after it, the search
    factors the model at the hyperparameters it already has. Zero freezes
    before the first fit: the seeded hyperparameters are kept and no
    optimiser run is started. A refit the engine declined stays declined.
    ``freeze_after_oracle_calls`` is an integer of at least 0.
    """

    def __init__(self, freeze_after_oracle_calls):
        if isinstance(freeze_after_oracle_calls, bool) or not isinstance(
            freeze_after_oracle_calls, int
        ):
            raise TypeError(
                "freeze_after_oracle_calls must be an integer of at least 0"
            )
        if freeze_after_oracle_calls < 0:
            raise ValueError(
                "freeze_after_oracle_calls must be an integer of at least 0"
            )
        self.freeze_after_oracle_calls = freeze_after_oracle_calls

    def should_retrain_hyperparameters(self, state):
        if not state.engine_would_retrain:
            return False
        return state.oracle_calls < self.freeze_after_oracle_calls
