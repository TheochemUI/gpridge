// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// UA-NEB and UA-Dimer: geometry-preserving saddle search under anisotropic
// force uncertainty. Yu and Wang, DOI 10.48550/arxiv.2605.24401.
//
// A surrogate does not err equally in every direction. The NEB tangent
// projection and the dimer rotation are both built from Euclidean
// orthogonality, which treats a direction the model knows well and one it has
// never sampled as interchangeable. These replace the Euclidean projection
// with the one orthogonal in the Sigma^{-1} metric, Sigma being the force
// covariance:
//
//     P = I - tau (tau^T Sigma^{-1} tau)^{-1} tau^T Sigma^{-1}
//
// P is an oblique projector: P tau = 0 and P^2 = P, and P F is Sigma^{-1}-
// orthogonal to the tangent rather than Euclidean-orthogonal to it. At
// Sigma = I it is exactly the usual I - tau tau^T, so the classical method is
// the isotropic special case.
//
// "Geometry-preserving" is the property that matters for correctness: P is
// applied to the force, never to the geometry, and P annihilates nothing but
// the tangent component. A configuration where the mean force vanishes is
// still stationary after projection, whatever Sigma says, so the saddle
// equations of the mean potential are untouched and only the path taken to
// them changes.

#ifndef GPR_ML_UNCERTAINTY_AWARE_SADDLE_H_
#define GPR_ML_UNCERTAINTY_AWARE_SADDLE_H_

#include <Eigen/Core>

namespace gpr {
namespace uasaddle {

/// The oblique projector that removes the tangent direction in the metric
/// induced by the inverse force covariance.
///
/// `force_covariance` must be symmetric positive definite; it is used through
/// a solve, never inverted explicitly. `tangent` need not be normalized -- the
/// projector is invariant to its scale. Throws std::invalid_argument on a
/// shape mismatch, a non-finite input, or a tangent with no Sigma^{-1} norm.
[[nodiscard]] Eigen::MatrixXd obliqueNormalProjector(
    const Eigen::VectorXd& tangent, const Eigen::MatrixXd& force_covariance);

/// P F, without forming P. This is the UA-NEB replacement for
/// F - (F . tau) tau.
[[nodiscard]] Eigen::VectorXd projectPerpendicular(
    const Eigen::VectorXd& force, const Eigen::VectorXd& tangent,
    const Eigen::MatrixXd& force_covariance);

/// The isotropic projection, kept alongside so callers and tests can state the
/// comparison directly: F - (F . tau_hat) tau_hat.
[[nodiscard]] Eigen::VectorXd projectPerpendicularIsotropic(
    const Eigen::VectorXd& force, const Eigen::VectorXd& tangent);

/// The diagonal case, which is the one a GP actually hands over: a per-degree
/// of-freedom force variance rather than a dense covariance. Sigma^{-1} tau is
/// then elementwise, so the projection costs O(D) and needs no factorization,
/// while still being anisotropic. Entries that are not positive fall back to
/// the mean of the positive ones, so a single unresolved component cannot
/// dominate the metric.
[[nodiscard]] Eigen::VectorXd projectPerpendicularDiagonal(
    const Eigen::VectorXd& force, const Eigen::VectorXd& tangent,
    const Eigen::VectorXd& force_variance);

/// UA-Dimer rotational force. The classical form is
///
///     Theta = -2 [ (F1 - F2) - ((F1 - F2) . n_hat) n_hat ]
///
/// with n_hat the dimer axis; the uncertainty-aware form removes the axial
/// component in the Sigma^{-1} metric instead, so the rotation is driven by
/// curvature the model actually resolves rather than by the direction of
/// largest raw force difference.
[[nodiscard]] Eigen::VectorXd covarianceWeightedRotationForce(
    const Eigen::VectorXd& force_one, const Eigen::VectorXd& force_two,
    const Eigen::VectorXd& axis, const Eigen::MatrixXd& force_covariance);

/// Effective uncertainty seen along a direction, sqrt(d^T Sigma d) / ||d||.
/// Reported so a caller can say which directions the anisotropy is acting on.
[[nodiscard]] double directionalUncertainty(
    const Eigen::VectorXd& direction, const Eigen::MatrixXd& force_covariance);

}  // namespace uasaddle
}  // namespace gpr

#endif  // GPR_ML_UNCERTAINTY_AWARE_SADDLE_H_
