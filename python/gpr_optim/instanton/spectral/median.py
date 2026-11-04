"""Eleven-run median and the shortest exact binomial interval with coverage at least 95%."""

import math

import numpy as np


def _binom_tail(n, k):
    """P(X <= k) for X ~ Binomial(n, 1/2), plus the point mass, as an exact rational via integers."""
    total = 1 << n
    acc = sum(math.comb(n, j) for j in range(k + 1))
    return acc / total


def median_interval(samples):
    x = np.sort(np.asarray(samples, dtype=np.float64))
    n = x.size
    if n < 1 or n % 2 == 0:
        raise ValueError("the interval below is stated for an odd number of runs")
    median = float(x[n // 2])
    # [x[k], x[n-1-k]] covers the median with probability
    # sum_{j=k}^{n-1-k} C(n,j) / 2^n = 1 - 2 P(X <= k-1).
    chosen = None
    for k in range(0, n // 2):
        coverage = 1.0 if k == 0 else 1.0 - 2.0 * _binom_tail(n, k - 1)
        if coverage >= 0.95:
            chosen = (k, coverage)
        else:
            break
    k, coverage = chosen
    return {
        "n": int(n),
        "median": median,
        "low": float(x[k]),
        "high": float(x[n - 1 - k]),
        "order_statistic_low": int(k + 1),
        "order_statistic_high": int(n - k),
        "coverage": float(coverage),
        "samples_sorted": [float(v) for v in x],
    }
