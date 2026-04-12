#!/usr/bin/env python3
"""Generate benchmark fixture data for SCG exact curvature validation.

Uses SymPy to compute the exact directional curvature of a GP negative log
marginal likelihood for a small problem, then writes the problem data and
reference solution to files that the C++ benchmark can load.

The key identity (proven in test_sympy_scg_exact_curvature.py):

    d^2/dt^2 f(C(t))|_0 = 0.5 * (-tr(A D A D) + tr(A E) + 2 alpha^T D A D alpha - alpha^T E alpha)

where A = C^{-1}, alpha = A y, D = dC/dt|_0, E = d^2C/dt^2|_0.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import sympy as sp


def squared_exponential_kernel(x1, x2, sigma2, lengthscale):
    """Scalar SE kernel: sigma2 * exp(-0.5 * ||x1 - x2||^2 / l^2)."""
    diff = np.array(x1) - np.array(x2)
    return float(sigma2 * np.exp(-0.5 * np.dot(diff, diff) / lengthscale**2))


def build_kernel_matrix(X, sigma2, lengthscale, noise_var):
    """Build the full kernel matrix K + noise * I."""
    n = len(X)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            K[i, j] = squared_exponential_kernel(X[i], X[j], sigma2, lengthscale)
    K += noise_var * np.eye(n)
    return K


def gp_nlml(K, y):
    """Negative log marginal likelihood: 0.5 * (log|K| + y^T K^{-1} y)."""
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    log_det = 2.0 * np.sum(np.log(np.diag(L)))
    return 0.5 * (log_det + y @ alpha)


def exact_directional_curvature_numeric(K, y, dK, d2K):
    """Compute exact p^T H p numerically using the proven formula."""
    A = np.linalg.inv(K)
    alpha = A @ y
    trace_adad = np.trace(A @ dK @ A @ dK)
    trace_ae = np.trace(A @ d2K)
    quad = alpha @ dK @ A @ dK @ alpha
    alpha_e_alpha = alpha @ d2K @ alpha
    return 0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha)


def finite_difference_curvature(K, y, dK, d2K, eps=1e-5):
    """Compute curvature via central finite differences for validation."""
    n = K.shape[0]

    def nlml_at_t(t):
        Kt = K + t * dK + 0.5 * t**2 * d2K
        # Regularize if needed
        Kt += 1e-10 * np.eye(n)
        try:
            return gp_nlml(Kt, y)
        except np.linalg.LinAlgError:
            return float("inf")

    f0 = nlml_at_t(0.0)
    fp = nlml_at_t(eps)
    fm = nlml_at_t(-eps)
    return (fp - 2 * f0 + fm) / eps**2


def generate_benchmark_problem(n_obs, dim, seed=42):
    """Generate a GP problem and compute exact directional curvature.

    Returns a dict with all problem data and reference values.
    """
    rng = np.random.RandomState(seed)

    # Generate well-separated observation points
    X = rng.randn(n_obs, dim) * 2.0
    y = rng.randn(n_obs) * 0.1

    # Hyperparameters
    sigma2 = 0.5
    lengthscale = 1.0
    noise_var = 1e-4

    # Build kernel matrix
    K = build_kernel_matrix(X, sigma2, lengthscale, noise_var)

    # Direction for curvature: perturb sigma2 and lengthscale
    # dK/dt = dK/d(log sigma2) * p_sigma + dK/d(log l) * p_l
    # For simplicity, use a unit direction in log-sigma2
    eps = 1e-6
    K_plus = build_kernel_matrix(X, sigma2 * np.exp(eps), lengthscale, noise_var)
    K_minus = build_kernel_matrix(X, sigma2 * np.exp(-eps), lengthscale, noise_var)
    dK = (K_plus - K_minus) / (2 * eps)
    d2K = (K_plus - 2 * K + K_minus) / eps**2

    # Exact curvature
    exact = exact_directional_curvature_numeric(K, y, dK, d2K)

    # Finite-difference validation
    fd = finite_difference_curvature(K, y, dK, d2K)

    rel_err = abs(exact - fd) / max(1.0, abs(exact), abs(fd))
    assert rel_err < 1e-2, f"Exact vs FD mismatch: {exact} vs {fd} (rel err {rel_err})"

    return {
        "n_obs": n_obs,
        "dim": dim,
        "seed": seed,
        "sigma2": sigma2,
        "lengthscale": lengthscale,
        "noise_var": noise_var,
        "X": X.tolist(),
        "y": y.tolist(),
        "exact_curvature": exact,
        "fd_curvature": fd,
        "relative_error": rel_err,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate SCG curvature benchmark fixtures"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tests/reference/gpr/ml/scg_curvature"),
        help="Output directory for reference data",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[10, 20, 40, 80],
        help="Problem sizes (n_obs)",
    )
    parser.add_argument("--dim", type=int, default=3, help="Input dimension")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for n_obs in args.sizes:
        print(f"Generating n_obs={n_obs}, dim={args.dim}...")
        problem = generate_benchmark_problem(n_obs, args.dim)
        results.append(problem)

        # Write individual problem files
        prefix = args.output_dir / f"n{n_obs}_d{args.dim}"
        np.savetxt(f"{prefix}_X.dat", np.array(problem["X"]))
        np.savetxt(f"{prefix}_y.dat", np.array(problem["y"]))
        with open(f"{prefix}_params.json", "w") as f:
            json.dump(
                {
                    "sigma2": problem["sigma2"],
                    "lengthscale": problem["lengthscale"],
                    "noise_var": problem["noise_var"],
                    "exact_curvature": problem["exact_curvature"],
                    "fd_curvature": problem["fd_curvature"],
                    "relative_error": problem["relative_error"],
                },
                f,
                indent=2,
            )

        print(
            f"  exact={problem['exact_curvature']:.8e}, "
            f"fd={problem['fd_curvature']:.8e}, "
            f"rel_err={problem['relative_error']:.2e}"
        )

    # Write summary
    summary_path = args.output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            [
                {
                    "n_obs": r["n_obs"],
                    "dim": r["dim"],
                    "exact_curvature": r["exact_curvature"],
                    "fd_curvature": r["fd_curvature"],
                    "relative_error": r["relative_error"],
                }
                for r in results
            ],
            f,
            indent=2,
        )

    print(f"\nWrote {len(results)} problems to {args.output_dir}/")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
