# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""Exact conditioning of correlated surrogate eigenvalue errors.

For E = W diag(e) W.T, independent e_k do not give independent E_ab.
The unique symmetric entries have loading B_(ab),k = W_ak W_bk and
covariance B V B.T. Independent coupling errors add a diagonal D.
Conditioning C = D + B V B.T must retain its off-diagonal covariances.

The checks use exact rational arithmetic. A two-dimensional counterexample
compares the stated eigenvalue-error prior with independent entry marginals.
A second check verifies conditioning through a latent system of order d,
without factoring the full covariance of d(d+1)/2 matrix entries.
"""

import sympy as sp


def condition(covariance, observation, noise, residual):
    cross = covariance * observation.T
    gain = cross * (observation * cross + noise).inv()
    return gain * residual, covariance - gain * cross.T


def main():
    rotation = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
    entries = [(0, 0), (0, 1), (1, 1)]
    loading = sp.Matrix([
        [rotation[a, k] * rotation[b, k] for k in range(2)]
        for a, b in entries
    ])
    covariance = loading * loading.T
    assert covariance[0, 2] == sp.Rational(1, 2)
    equal_diagonals = sp.Matrix([[1, 0, -1]])
    assert equal_diagonals * covariance * equal_diagonals.T == sp.zeros(1)

    # The first column observes E_00 and E_10 with variance 1/10 each.
    observation = sp.Matrix([[1, 0, 0], [0, 1, 0]])
    noise = sp.eye(2) / 10
    residual = sp.Matrix([1, 0])
    mean, posterior = condition(covariance, observation, noise, residual)
    diagonal = sp.diag(*covariance.diagonal())
    diagonal_mean, diagonal_posterior = condition(
        diagonal, observation, noise, residual)
    assert mean == sp.Matrix([sp.Rational(5, 6), 0, sp.Rational(5, 6)])
    assert diagonal_mean == sp.Matrix([sp.Rational(5, 6), 0, 0])
    assert posterior[2, 2] == sp.Rational(1, 12)
    assert diagonal_posterior[2, 2] == sp.Rational(1, 2)
    assert equal_diagonals * posterior * equal_diagonals.T == sp.zeros(1)
    assert (equal_diagonals * diagonal_posterior * equal_diagonals.T)[0] == sp.Rational(7, 12)

    # A latent Gaussian solve retains both eigenvalue and coupling errors.
    eigenvalue_covariance = sp.diag(sp.Rational(3, 2), sp.Rational(5, 3))
    coupling_covariance = sp.diag(sp.Rational(2, 5), sp.Rational(1, 5), sp.Rational(2, 5))
    full = coupling_covariance + loading * eigenvalue_covariance * loading.T
    exact_mean, exact_covariance = condition(full, observation, noise, residual)
    measured_loading = observation * loading
    effective_noise = observation * coupling_covariance * observation.T + noise
    local_gain = coupling_covariance * observation.T * effective_noise.inv()
    latent_covariance = (
        eigenvalue_covariance.inv()
        + measured_loading.T * effective_noise.inv() * measured_loading
    ).inv()
    latent_mean = latent_covariance * measured_loading.T * effective_noise.inv() * residual
    remaining_loading = loading - local_gain * measured_loading
    factored_mean = local_gain * residual + remaining_loading * latent_mean
    factored_covariance = (
        coupling_covariance - local_gain * observation * coupling_covariance
        + remaining_loading * latent_covariance * remaining_loading.T
    )
    assert factored_mean == exact_mean
    assert factored_covariance == exact_covariance
    assert exact_covariance == exact_covariance.T
    assert all(exact_covariance[:n, :n].det() > 0 for n in range(1, 4))
    print("Correlated eigenvalue-error conditioning verified exactly.")
    print("Unmeasured E_11: exact mean 5/6 and variance 1/12; independent-entry mean 0 and variance 1/2.")
    print("Latent conditioning agrees exactly with the full Gaussian posterior.")


if __name__ == "__main__":
    main()
