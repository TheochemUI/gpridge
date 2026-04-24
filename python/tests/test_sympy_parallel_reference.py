"""SymPy-generated reference values for parallel correctness tests.

This script generates mathematically exact reference values for:
- RBF kernel covariance matrices
- Marginal likelihood computation (for ARDGridSearch)
- BMA weight computation

These values serve as ground truth for verifying that parallel implementations
produce correct results regardless of thread scheduling.
"""

import numpy as np
import sympy as sp
from sympy import Matrix, exp, log, pi, sqrt, symbols


def rbf_kernel_sympy(x1: np.ndarray, x2: np.ndarray, ls: float) -> np.ndarray:
    """Compute RBF kernel symbolically and evaluate numerically.

    K(x_i, x_j) = exp(-0.5 * ||x_i - x_j||^2 / ls^2)

    Args:
        x1: First input array (n1,)
        x2: Second input array (n2,)
        ls: Length scale

    Returns:
        Covariance matrix (n1, n2)
    """
    n1, n2 = len(x1), len(x2)
    K = np.zeros((n1, n2))

    # Use SymPy for exact computation
    ls_sym = sp.Rational(str(ls))
    for i in range(n1):
        for j in range(n2):
            x1_sym = sp.Rational(str(x1[i]))
            x2_sym = sp.Rational(str(x2[j]))
            d_sq = (x1_sym - x2_sym) ** 2
            k_ij = exp(-sp.Rational(1, 2) * d_sq / ls_sym**2)
            K[i, j] = float(k_ij.evalf(50))  # High precision

    return K


def gp_marginal_likelihood_sympy(
    K: np.ndarray, y: np.ndarray, noise: float
) -> float:
    """Compute GP marginal log-likelihood symbolically.

    log p(y|X,theta) = -0.5 * (y^T K^{-1} y + log|K| + n*log(2*pi))

    This is the negative log marginal likelihood (NLML) that ARDGridSearch minimizes.

    Args:
        K: Covariance matrix (n, n) without noise
        y: Target values (n,)
        noise: Noise variance to add to diagonal

    Returns:
        NLML value
    """
    n = len(y)

    # Add noise to diagonal
    K_noisy = K + noise * np.eye(n)

    # Convert to SymPy matrix for exact computation
    K_sym = Matrix(K_noisy.tolist())
    y_sym = Matrix(y.tolist())

    # Compute determinant and inverse symbolically
    det_K = K_sym.det()
    K_inv = K_sym.inv()

    # Data fit term: y^T K^{-1} y
    data_fit = (y_sym.T * K_inv * y_sym)[0, 0]

    # Complexity term: log|K|
    complexity = log(det_K)

    # Constant term
    const = n * log(2 * pi)

    # NLML
    nlml = sp.Rational(1, 2) * (data_fit + complexity + const)

    return float(nlml.evalf(50))


def bma_weights_sympy(log_likelihoods: list[float]) -> np.ndarray:
    """Compute BMA weights from log-likelihoods using log-sum-exp.

    w_i = exp(-NLML_i) / sum_j exp(-NLML_j)

    Uses SymPy for numerically stable computation.

    Args:
        log_likelihoods: List of NLML values (lower is better)

    Returns:
        Normalized weights summing to 1
    """
    n = len(log_likelihoods)

    # Log-sum-exp for numerical stability
    max_ll = min(log_likelihoods)  # NLML: lower is better

    # Convert to SymPy
    exp_terms = []
    for ll in log_likelihoods:
        ll_sym = sp.Rational(str(ll - max_ll))
        exp_terms.append(exp(-ll_sym))

    # Sum and normalize
    total = sum(exp_terms)
    weights = [float((e / total).evalf(50)) for e in exp_terms]

    return np.array(weights)


def generate_test_reference_data():
    """Generate reference data for ParallelCorrectnessTest."""

    # Same synthetic data as in ParallelCorrectnessTest
    n = 10
    x = np.linspace(0, 4, n)
    y = np.sin(x) + 0.01 * (np.arange(n) % 3 - 1)

    print("# Reference data for ParallelCorrectnessTest")
    print("# Generated with SymPy high-precision arithmetic")
    print()

    # Test case 1: ARDGridSearch with specific grid point
    ls = 1.0
    noise = 1e-4

    K = rbf_kernel_sympy(x, x, ls)
    nlml = gp_marginal_likelihood_sympy(K, y, noise)

    print(f"# ARDGridSearch reference (ls={ls}, noise={noise})")
    print(f"nlml_reference = {nlml:.15e}")
    print()

    # Test case 2: BMA with 4 grid points
    log_ls_grid = [-0.5, 0.0, 0.25, 0.5]
    log_noise_grid = [-5.0, -4.0, -3.0, -2.0]

    nlml_values = []
    for log_ls in log_ls_grid:
        for log_noise in log_noise_grid:
            ls_val = 10**log_ls
            noise_val = 10**log_noise
            K = rbf_kernel_sympy(x, x, ls_val)
            nlml = gp_marginal_likelihood_sympy(K, y, noise_val)
            nlml_values.append(nlml)

    weights = bma_weights_sympy(nlml_values)

    print("# BMA reference weights (4x4 grid)")
    print(f"bma_weights_reference = {weights.tolist()}")
    print(f"bma_weights_sum = {sum(weights):.15e}")
    print()

    # Return for programmatic access
    return {
        "x": x,
        "y": y,
        "nlml_reference": nlml_values[0],
        "bma_weights": weights,
    }


def test_reference_data_consistency():
    """Verify that reference data is self-consistent."""
    data = generate_test_reference_data()

    # Check BMA weights sum to 1
    assert abs(sum(data["bma_weights"]) - 1.0) < 1e-10, "BMA weights must sum to 1"

    # Check all weights are positive
    assert all(w >= 0 for w in data["bma_weights"]), "BMA weights must be non-negative"

    print("Reference data consistency check: PASSED")


if __name__ == "__main__":
    generate_test_reference_data()
    test_reference_data_consistency()
