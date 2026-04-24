// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_LAPLACE_NEUMANN_SOLVER_H_
#define GPR_ML_LAPLACE_NEUMANN_SOLVER_H_

#include <Eigen/Dense>
#include <optional>

#include "../../../data_types/EigenHelpers.h"
#include "KernelBaseCache.h"
#include "MapAnchor.h"

namespace gpr {
class GaussianProcessRegression;  // fwd
}

namespace gpr {
namespace laplace {

/// Neumann-series warm-start for the posterior mean weights at a CCD
/// grid point. For
///
///     K_theta_k = K_star + DeltaK_k
///
/// first-order expansion gives
///
///     alpha_k = alpha_star + K_star^{-1} (y - K_theta_k * alpha_star)
///
/// Per grid point we need:
///   (1) K_theta_k * alpha_star  [matvec at current kernel state]
///   (2) K_star^{-1} * residual  [two triangular solves on cached L_star]
///
/// This solver collaborates with KernelBaseCache to amortise (1) across
/// grid points sharing an ls pattern. (2) reuses the MAP factor stored
/// in ScalapackState (or the member L in non-SCALAPACK mode).
///
/// Error bound (first-order): ||alpha_k - alpha_k_exact|| / ||alpha_k||
/// <= || K_star^{-1} DeltaK_k ||. For CCD points at radius sqrt(p+2)
/// in standardised z-space this stays below 0.5 for typical
/// well-conditioned posteriors.
///
/// Second-order refinement (optional, gated on residual norm): one
/// additional triangular solve per grid point, squaring the error.
/// Enabled by setMaxIterations(2).
class NeumannSolver {
public:
    explicit NeumannSolver(const MapAnchor& anchor,
                           KernelBaseCache& kernel_base_cache) noexcept
        : anchor_(anchor), kernel_base_cache_(kernel_base_cache) {}

    /// Compute alpha_k for grid point k. Requires the GPR's kernel state
    /// to be set to theta_k before this call (use ScopedKernelState).
    /// Returns std::nullopt if the solver cannot proceed (anchor invalid,
    /// empty training set, etc.).
    [[nodiscard]] std::optional<Eigen::VectorXd> solveFor(
        std::size_t k, GaussianProcessRegression& gpr);

    /// Relative residual tolerance for triggering the second Neumann
    /// iteration. If ||residual|| / ||y|| > tolerance, a second step is
    /// applied. Default: skip second step (tolerance = +inf).
    void setResidualTolerance(double tol) noexcept { residual_tolerance_ = tol; }

private:
    const MapAnchor& anchor_;
    KernelBaseCache& kernel_base_cache_;
    double residual_tolerance_{std::numeric_limits<double>::infinity()};
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_NEUMANN_SOLVER_H_
