// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_POSTERIOR_DERIVATIVES_H_
#define GPR_ML_POSTERIOR_DERIVATIVES_H_

#include <Eigen/Dense>
#include <optional>
#include <string>
#include <vector>

#include "GaussianProcessRegression.h"

namespace gpr::posterior {

/// @brief Outcome of a derivative primitive. The C API maps each value to one
/// status code; nothing here returns a NaN in place of a failure.
enum class DerivativeStatus {
    Ok,
    InvalidArgument,
    NotTrained,
    /// The fitted mean has no analytic Hessian contraction.
    Unsupported,
    /// A point's posterior energy standard deviation exceeds the caller's
    /// threshold.
    OutOfSupport,
};

/// @brief Unit tags carried through the primitives. They name the units the GP
/// was trained in; no value is converted.
enum class EnergyUnit {
    Native = 0,
    Ev = 1,
    Hartree = 2,
    KcalPerMol = 3,
    KjPerMol = 4
};

/// @brief Length unit tags carried through the derivative primitives.
enum class LengthUnit { Native = 0, Angstrom = 1, Bohr = 2, Nanometer = 3 };

/// @brief Options for batched posterior derivative primitives.
struct DerivativeOptions {
    EnergyUnit energy_unit = EnergyUnit::Native;
    LengthUnit length_unit = LengthUnit::Native;
    /// Apply P H P, P the projector off the rigid translations and
    /// rotations of the moving coordinates. Off by default.
    bool project_rigid = false;
    /// Refuse every point whose posterior energy standard deviation is
    /// above this value. Nonpositive disables the check.
    double max_energy_std = 0.0;
    /// Displacement of the covariance stencil behind the curvature
    /// uncertainty, in the training length unit. Nonpositive selects
    /// defaultVarianceStep().
    double variance_step = 0.0;
};

/// @brief Default finite-difference step for posterior curvature variance.
[[nodiscard]] inline constexpr double defaultVarianceStep() noexcept
{
    return 1e-3;
}

/// @brief Relative tolerance under which a negative posterior variance is
/// binary64 round-off.
///
/// A posterior variance is prior - k^T K^{-1} k. Its round-off is about
/// eps cond(K) times the prior scale of the same functional: the background
/// kernel's energy variance at the point for an energy, and
/// (sum_i abs(w_i) sqrt(K_ii))^2 for a stencil functional w, the
/// Cauchy-Schwarz bound of abs(w^T K w) over the prior marginals K_ii.
/// sqrt(eps) admits cond(K) up to about 6.7e7. This is the only place a
/// negative variance may become zero; see roundoffVariance.
inline constexpr double kNegativeVarianceTolerance = 0x1p-26;

/// @brief `variance` when it is finite and nonnegative, zero when it is
/// negative by at most kNegativeVarianceTolerance * prior_scale, and empty
/// otherwise. An empty result is refused with Unsupported by every
/// primitive: a materially negative variance is never in support and never
/// a converged spread. A prior_scale that is not finite and positive admits
/// no negative value.
[[nodiscard]] std::optional<double> roundoffVariance(
    double variance, double prior_scale) noexcept;

/// @brief Report returned by a batched posterior derivative primitive.
struct DerivativeReport {
    DerivativeStatus status = DerivativeStatus::Ok;
    std::string message;
    EnergyUnit energy_unit = EnergyUnit::Native;
    LengthUnit length_unit = LengthUnit::Native;
    int n_points = 0;
    bool projected = false;
    /// Largest posterior energy standard deviation over the points, and
    /// the point that has it. Filled on success and on OutOfSupport.
    double max_energy_std = 0.0;
    int max_energy_std_point = -1;
    /// Largest ||H t|| over the points for unit rigid translations and
    /// rotations t, on the unprojected Hessian. -1 when not requested.
    double max_translation_residual = -1.0;
    double max_rotation_residual = -1.0;
    /// conditionFixed only: 1 when the training factor was bordered in
    /// place, 0 when it was refactored at the same hyperparameters (a
    /// backend without an appendable factor), -1 for other calls.
    int factor_appended = -1;

    /// @brief True when the call succeeded.
    [[nodiscard]] bool ok() const noexcept
    {
        return status == DerivativeStatus::Ok;
    }
};

/// @brief Unit rigid generators of 3N coordinates as columns: three
/// translations, then rotations about the x, y and z axes through the
/// centroid. A rotation that does not move any atom (one atom, or an axis a
/// linear geometry lies on) is a zero column.
[[nodiscard]] Eigen::MatrixXd rigidGenerators(const Eigen::VectorXd& positions);

/// @brief Orthogonal projector onto the physical vibrational complement of the
/// rigid motions of `positions` under `config`.
[[nodiscard]] Eigen::MatrixXd rigidProjector(const Eigen::VectorXd& positions,
                                             const AtomsConfiguration& config);

/// @brief I - Q Q^T for an orthonormal basis Q of the nonzero rigid generators.
[[nodiscard]] Eigen::MatrixXd rigidProjector(const Eigen::VectorXd& positions);

/// @brief Full posterior-mean Hessians at the rows of `points`, symmetrized.
/// `residuals`, when given, receives one row per point: ||H t|| for the
/// six unit generators of rigidGenerators, -1 where a generator vanishes.
DerivativeReport meanHessians(GaussianProcessRegression& gp,
                              const Eigen::MatrixXd& points,
                              const DerivativeOptions& options,
                              std::vector<Eigen::MatrixXd>& hessians,
                              Eigen::MatrixXd* residuals = nullptr);

/// @brief Posterior-mean Hessian actions. directions[b] holds k rows, each one
/// vector at point b; actions[b] receives H(x_b) v as the same k rows.
DerivativeReport meanHessianActions(
    GaussianProcessRegression& gp, const Eigen::MatrixXd& points,
    const std::vector<Eigen::MatrixXd>& directions,
    const DerivativeOptions& options, std::vector<Eigen::MatrixXd>& actions);

/// @brief Posterior covariance of M_ij = v_i^T H w_j at each point. left[b]
/// holds the v_i as rows and right[b] the w_j. covariance[b] is (kl kr)^2 with
/// entry index i * kr + j. The curvature is the central difference of the
/// posterior gradient process along each w_j, so this is the covariance of
/// that stencil: a probabilistic estimate with O(h^2) truncation in
/// variance_step, not a bound. Forms the 2 kr (d + 1) joint posterior
/// covariance block per point (O(kr^2 d^2) memory). The three Hessian
/// uncertainty functions refuse with Unsupported, outputs untouched, when
/// a result overflows, is NaN, or flushes a nonzero value below the normal
/// double range (direction norms far from 1 scale it by their fourth power).
DerivativeReport hessianBilinearCovariance(
    GaussianProcessRegression& gp, const Eigen::MatrixXd& points,
    const std::vector<Eigen::MatrixXd>& left,
    const std::vector<Eigen::MatrixXd>& right, const DerivativeOptions& options,
    std::vector<Eigen::MatrixXd>& covariance);

/// @brief Diagonal posterior variances of v_i^T H v_i at each point.
/// Computes one stencil functional at a time, avoiding a k^2 covariance
/// matrix when callers need only each mode's variance.
DerivativeReport hessianBilinearVariances(
    GaussianProcessRegression& gp, const Eigen::MatrixXd& points,
    const std::vector<Eigen::MatrixXd>& directions,
    const DerivativeOptions& options, std::vector<Eigen::VectorXd>& variances);

/// @brief Posterior variance of tr(A dH) at each point for a symmetric A per
/// point, the same estimate as hessianBilinearCovariance on the
/// eigenvectors of A (O(rank(A)^2 d^2) joint-covariance memory).
DerivativeReport hessianTraceVariance(
    GaussianProcessRegression& gp, const Eigen::MatrixXd& points,
    const std::vector<Eigen::MatrixXd>& weights,
    const DerivativeOptions& options, Eigen::VectorXd& variances);

/// @brief Posterior energy and gradient variance at the rows of `points`.
DerivativeReport posteriorVariances(GaussianProcessRegression& gp,
                                    const Eigen::MatrixXd& points,
                                    const DerivativeOptions& options,
                                    Eigen::VectorXd& energy_variance,
                                    Eigen::MatrixXd& gradient_variance);

/// @brief Joint posterior covariance of the energy and gradient channels over
/// the rows of `points`. `covariance` is square of order
/// points.rows() * (1 + points.cols()), in the channel order of
/// GaussianProcessRegression::calculateObservationPosteriorCovariance: the
/// energy of every row, then gradient column c of every row at index
/// (1 + c) * points.rows() + row. This is the latent covariance of that
/// function: it carries no likelihood noise and no reported-variance
/// calibration, so its diagonal is not the output of posteriorVariances.
/// Refuses with Unsupported, output untouched, when the model returns a
/// matrix of another shape or a non-finite entry.
DerivativeReport posteriorJointCovariance(GaussianProcessRegression& gp,
                                          const Eigen::MatrixXd& points,
                                          const DerivativeOptions& options,
                                          Eigen::MatrixXd& covariance);

/// @brief Condition the fitted posterior on the rows of `added` at its current
/// hyperparameters, then predict mean and variance at `queries`. The
/// training factor is bordered in place when the backend allows it and
/// refactored at the same hyperparameters otherwise; the report says which.
/// Neither refits a hyperparameter. `training` is the observation set the
/// posterior was fitted on; it is extended whenever the rows are taken,
/// including an OutOfSupport return for the queries.
DerivativeReport conditionFixed(GaussianProcessRegression& gp,
                                Observation& training, const Observation& added,
                                const Eigen::MatrixXd& queries,
                                const DerivativeOptions& options,
                                Eigen::VectorXd& energy,
                                Eigen::MatrixXd& gradient,
                                Eigen::VectorXd& energy_variance,
                                Eigen::MatrixXd& gradient_variance);

/// @brief Exact Hessian-vector-product callback at a fixed point: writes
/// H(x) * v into `hv` and returns true on success.
using HessianAction =
    std::function<bool(const Eigen::VectorXd& direction, Eigen::VectorXd& hv)>;

/// @brief Condition on `added` and optionally record an exact Hessian or
/// Hessian-vector-product callback at the fixed point (`added.R.rows() == 1`).
/// An invalid shape, non-finite entry, or asymmetric Hessian / HVP is
/// rejected with `DerivativeStatus::InvalidArgument` before mutating `gp` or
/// `training` (no silent fallback to GP curvature).
DerivativeReport conditionFixed(
    GaussianProcessRegression& gp, Observation& training,
    const Observation& added, const Eigen::MatrixXd* fixed_hessian,
    const HessianAction* hvp, const Eigen::MatrixXd& queries,
    const DerivativeOptions& options, Eigen::VectorXd& energy,
    Eigen::MatrixXd& gradient, Eigen::VectorXd& energy_variance,
    Eigen::MatrixXd& gradient_variance);

/// @brief Condition on `added` and record an exact Hessian at the fixed point.
DerivativeReport conditionFixed(
    GaussianProcessRegression& gp, Observation& training,
    const Observation& added, const Eigen::MatrixXd& fixed_hessian,
    const Eigen::MatrixXd& queries, const DerivativeOptions& options,
    Eigen::VectorXd& energy, Eigen::MatrixXd& gradient,
    Eigen::VectorXd& energy_variance, Eigen::MatrixXd& gradient_variance);

/// @brief Condition on `added` and record an HVP callback at the fixed point.
DerivativeReport conditionFixed(
    GaussianProcessRegression& gp, Observation& training,
    const Observation& added, const HessianAction& hvp,
    const Eigen::MatrixXd& queries, const DerivativeOptions& options,
    Eigen::VectorXd& energy, Eigen::MatrixXd& gradient,
    Eigen::VectorXd& energy_variance, Eigen::MatrixXd& gradient_variance);

/// @brief Record a user-supplied exact Hessian conditioned at `point`.
void setConditionedHessian(GaussianProcessRegression& gp,
                           const Eigen::VectorXd& point,
                           const Eigen::MatrixXd& hessian);
/// @brief Clear all conditioned exact Hessians stored on `gp`.
void clearConditionedHessians(GaussianProcessRegression& gp) noexcept;
/// @brief Look up a conditioned exact Hessian at `point`.
[[nodiscard]] bool findConditionedHessian(const GaussianProcessRegression& gp,
                                          const Eigen::VectorXd& point,
                                          Eigen::MatrixXd& hessian_out);

}  // namespace gpr::posterior

#endif
