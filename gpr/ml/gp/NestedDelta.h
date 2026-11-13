// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#ifndef GPR_ML_GP_NESTED_DELTA_H_
#define GPR_ML_GP_NESTED_DELTA_H_

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gpr::nested {

/// Images whose positions differ by more than `threshold` in Euclidean norm.
[[nodiscard]] std::vector<char> imagesMoved(const Eigen::MatrixXd& before,
                                            const Eigen::MatrixXd& after,
                                            double threshold);

/// Fraction of squared mass with observation indices at most `bandwidth`
/// apart. Rows are blocked by `channels` (observation-major: image i owns
/// rows [i * channels, (i + 1) * channels)).
[[nodiscard]] double blockBandMass(const Eigen::MatrixXd& matrix, int channels,
                                   int bandwidth);

/// Lower Cholesky of L L^T - u u^T. False when a pivot would leave the
/// factor indefinite.
[[nodiscard]] bool rankOneDowndateLower(Eigen::MatrixXd& lower,
                                        const Eigen::VectorXd& vector);

/// Replace the factor of `K_old` with a factor of `K_new` when `K_new - K_old`
/// is zero outside `moved_rows` and their columns. False leaves `lower`
/// unchanged. A successful factor solves within 1e-12 of a dense refactor
/// on the matrices the unit test builds.
[[nodiscard]] bool differenceUpdateLower(Eigen::MatrixXd& lower,
                                         const Eigen::MatrixXd& K_old,
                                         const Eigen::MatrixXd& K_new,
                                         const std::vector<int>& moved_rows);

/// Largest relative column residual of L L^T against `covariance`.
[[nodiscard]] double factorColumnResidual(const Eigen::MatrixXd& lower,
                                          const Eigen::MatrixXd& covariance);

/// K(theta) + sum_p dtheta_p * dK/dtheta_p. The derivative blocks are the
/// kernel's hyperparameter derivatives at the old parameters.
[[nodiscard]] Eigen::MatrixXd perturbCovariance(
    const Eigen::MatrixXd& covariance,
    const std::vector<Eigen::MatrixXd>& derivative_blocks,
    const Eigen::VectorXd& dtheta);

struct IterativeSolve {
    Eigen::VectorXd x;
    int iterations = 0;
    double residual = 0.0;
    bool converged = false;
};

/// Solve K_new x = b by iterative refinement from the old factor. The old
/// factor is the preconditioner. Converged means the explicit residual is
/// at most `rtol` times ||b||.
[[nodiscard]] IterativeSolve solveDrift(const Eigen::MatrixXd& K_new,
                                        const Eigen::MatrixXd& L_old,
                                        const Eigen::VectorXd& b,
                                        double rtol = 1e-12);

struct BandedSolve {
    Eigen::MatrixXd lower;
    Eigen::VectorXd x;
    int bandwidth = 0;
    int iterations = 0;
    double residual = 0.0;
    bool converged = false;
};

/// Smallest observation bandwidth in 0..`max_bandwidth` whose outside
/// squared mass is at most `mass_limit`. -1 when none qualifies.
[[nodiscard]] int negligibleBandwidth(const Eigen::MatrixXd& matrix,
                                     int channels, int max_bandwidth,
                                     double mass_limit);

/// Banded Cholesky (LAPACK dpbtrf) of the observation-blocked matrix, then
/// iterative correction against the full matrix until the residual meets
/// `rtol` (1e-10 is the agreement the search requires).
[[nodiscard]] BandedSolve solveBandedCorrected(const Eigen::MatrixXd& matrix,
                                               const Eigen::VectorXd& rhs,
                                               int channels, int bandwidth,
                                               double rtol = 1e-10);

/// Squared-mass fraction inside an arc-length order. `positions` has one
/// row per observation; matrix rows are observation-major with `channels`.
[[nodiscard]] double arcBandMass(const Eigen::MatrixXd& matrix,
                                 const Eigen::MatrixXd& positions, int channels,
                                 int bandwidth);

struct AssemblyReuse {
    const Eigen::VectorXd* theta = nullptr;
    const Eigen::MatrixXd* features = nullptr;
    const Eigen::MatrixXd* gram = nullptr;
    std::size_t reused_pairs = 0;
    bool updated = false;
};

}  // namespace gpr::nested

#endif
