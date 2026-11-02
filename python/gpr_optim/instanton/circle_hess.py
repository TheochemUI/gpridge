# SPDX-License-Identifier: MIT
"""Fluctuation Hessian as a band-limited Gaussian process on the circle.

The mass-weighted Cartesian Hessian along a cosine instanton is an even
function of the imaginary-time angle. Conditioning a Gaussian process whose
covariance is diagonal in the cosine basis, with infinite prior variance on
modes 0, ..., M-1 and zero prior variance above that band, on noiseless
samples at the Clenshaw-Curtis nodes θ_j = π j / M, returns the trigonometric
interpolant as the posterior mean. The Hill matrix is built from that mean.
The last retained cosine coefficient is the scale of the omitted tail.
"""

from __future__ import annotations

import numpy as np

from cc_galerkin import cc_grid, project_force


def posterior_mean(beta, theta_query, hessians):
    """hessians (M+1, d, d) at the Clenshaw-Curtis nodes -> values at theta_query.

    Returns the predicted Hessians and the max absolute entry of the highest
    retained cosine coefficient, which is the tail scale of this prior.
    """
    hessians = np.asarray(hessians, dtype=np.float64)
    m_nodes = hessians.shape[0] - 1
    theta, _, weights = cc_grid(m_nodes, beta)
    if theta.shape[0] != hessians.shape[0]:
        raise ValueError("Hessian samples are not a Clenshaw-Curtis grid")
    flat = hessians.reshape(hessians.shape[0], -1)
    integ = project_force(flat, theta, weights, m_nodes + 1)
    series = integ.copy()
    series[0] /= beta
    series[1:] *= 2.0 / beta
    basis = np.cos(np.outer(np.asarray(theta_query, dtype=np.float64), np.arange(m_nodes + 1)))
    predicted = (basis @ series).reshape(theta_query.shape[0], hessians.shape[1], hessians.shape[2])
    tail = float(np.max(np.abs(series[-1]))) if series.shape[0] else 0.0
    return predicted, tail
