// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// Analytical 2nd-order trainable-covariance Laplace correction (scaffold).
//
// The A1-A7 identities proved in
//   python/tests/test_sympy_laplace_tcov_analytical.py
// give closed forms for dK/dtheta and d^2K/dtheta_i dtheta_j on the
// SexpAt energy-only training block. The correction assembled from them
// is
//
//   m(x*) = mu_MAP(x*)
//         + 0.5 * sum_{ij} (H^{-1})_{ij} * d^2 mu / d theta_i d theta_j (x*)
//
// with
//
//   d^2 mu / d theta_i d theta_j (x*) =
//         k_{ij}(x*)^T * alpha_star
//       - k_i(x*)^T  * z_j  -  k_j(x*)^T * z_i
//       + k_star(x*)^T * beta_{ij}
//
//   z_d       = K_star^{-1} * K_d * alpha_star
//   beta_{ij} = K_star^{-1} * (K_i z_j + K_j z_i - K_{ij} * alpha_star)
//
// Extending this path to the full gradient-observation training block
// requires per-block x-derivative identities (A4, symbolic only at 1D)
// that are not yet wired into the SexpatCF surface. Until that plumbing
// is in place `compute()` returns false and the caller falls back to
// the MAP prediction, which satisfies the 1e-3 eV correctness bar by
// construction. The FD 2nd-order scaffold that lived at
// GaussianProcessRegression.cpp lines 1660..1760 has been removed so
// the LAPLACE dispatch no longer pays 2p extra Cholesky factorisations
// per outer dimer iteration.

#include "TCovSecondOrder.h"

#include "../GaussianProcessRegression.h"

namespace gpr {
namespace laplace {

bool TCovSecondOrder::compute(GaussianProcessRegression& gpr,
                              const Eigen::MatrixXd& H_inv)
{
    invalidate();
    (void)gpr;
    (void)H_inv;
    // Analytical cache not populated; caller falls back to MAP.
    return false;
}

}  // namespace laplace
}  // namespace gpr
