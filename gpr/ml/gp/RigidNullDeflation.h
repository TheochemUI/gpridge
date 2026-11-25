// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_ML_GP_RIGIDNULLDEFLATION_H_
#define GPR_ML_GP_RIGIDNULLDEFLATION_H_

#include <Eigen/Dense>
#include <cstddef>
#include <string>
#include <vector>

#include "gpr/auxiliary/MinImage.h"
#include "structures/Structures.h"

namespace gpr {

/// Diagnostic record for the deterministic rigid-motion nullspace deflation
/// decision on the most recent Cholesky or HS-SVD training factorization.
struct RigidDeflationDiagnostic {
    bool requested = false;
    bool applied = false;
    std::string reason = "not_evaluated";
    Eigen::Index full_rows = 0;
    Eigen::Index deflated_rows = 0;
    Eigen::Index rigid_modes = 0;
    Eigen::Index geometries = 0;
    double kernel_null_norm = 0.0;
    double kernel_relative_null_norm = 0.0;
    double kernel_schur_null_error = 0.0;
    double kernel_relative_schur_null_error = 0.0;
};

namespace detail {

struct RigidDeflationGeometryBlock {
    Eigen::Index full_row_offset = 0;
    Eigen::Index deflated_row_offset = 0;
    Eigen::Index full_grad_dim = 0;
    Eigen::Index rigid_modes = 0;
    Eigen::Index deflated_grad_dim = 0;
    double grad_noise_variance = 0.0;
    EigenMatrix R;  // D x r_i orthonormal rigid-motion basis
    EigenMatrix B;  // D x d_i orthonormal complement ([R, B] orthogonal)
};

/// Block-diagonal orthogonal projector T = blockdiag_i([1, B_i^T]^T) and its
/// rigid complement U = blockdiag_i([0, R_i^T]^T) in either observation-tiled
/// factor order (factor_order = true) or channel-major natural order
/// (factor_order = false).
struct RigidDeflationState {
    bool active = false;
    bool factor_order = true;
    Eigen::Index full_rows = 0;
    Eigen::Index deflated_rows = 0;
    Eigen::Index num_geometries = 0;
    Eigen::Index grad_dim = 0;
    std::vector<RigidDeflationGeometryBlock> blocks;

    // Closed-form rigid-subspace terms for NLML, gradient, and LOO.
    double rigid_nlml_logdet_term = 0.0;  // sum_i 0.5*r_i*log(2*pi*sigma_i^2)
    double rigid_logdet_only = 0.0;       // sum_i r_i*log(sigma_i^2)
    double rigid_quad_term = 0.0;         // sum_i ||R_i^T g_i||^2 / sigma_i^2
    double rigid_alpha_sq_norm = 0.0;     // sum_i ||R_i^T g_i||^2 / sigma_i^4
    double rigid_inv_trace = 0.0;         // sum_i r_i / sigma_i^2
    double rigid_inv_sq_trace = 0.0;      // sum_i r_i / sigma_i^4
    double rigid_alpha_weighted_sq_norm = 0.0;  // sum_i ||R_i^T g_i||^2 /
                                                // sigma_i^6
    Eigen::VectorXd a_rigid;                    // U * Sigma_R^{-1} * U^T * y

    void reset() noexcept;

    [[nodiscard]] bool isActiveForFullOrder(
        Eigen::Index expected_full_rows) const noexcept
    {
        return active && full_rows == expected_full_rows;
    }

    [[nodiscard]] Eigen::Index activeOrderFor(
        Eigen::Index expected_full_rows) const noexcept
    {
        return isActiveForFullOrder(expected_full_rows) ? deflated_rows
                                                        : expected_full_rows;
    }

    // Project N x K matrix on the left: T^T * M -> N_r x K.
    [[nodiscard]] EigenMatrix projectRows(const EigenMatrix& full_mat) const;
    // Project N-vector: T^T * v -> N_r.
    [[nodiscard]] Eigen::VectorXd projectVector(
        const Eigen::VectorXd& full_vec) const;
    // Project symmetric N x N matrix: T^T * M * T -> N_r x N_r.
    [[nodiscard]] EigenMatrix projectSymmetric(
        const EigenMatrix& full_sym) const;

    // Lift N_r x K matrix on the left with zero rigid component: T * M_r -> N x
    // K.
    [[nodiscard]] EigenMatrix liftRowsZeroRigid(
        const EigenMatrix& deflated_mat) const;
    // Lift N_r-vector with zero rigid component: T * v_r -> N.
    [[nodiscard]] Eigen::VectorXd liftVectorZeroRigid(
        const Eigen::VectorXd& deflated_vec) const;

    // Lift full solve result: T * solved_r + U * Sigma_R^{-1} * U^T * rhs_full.
    [[nodiscard]] Eigen::VectorXd liftSolvedVector(
        const Eigen::VectorXd& rhs_full, const Eigen::VectorXd& solved_r) const;
    [[nodiscard]] EigenMatrix liftSolvedColumns(
        const EigenMatrix& rhs_full, const EigenMatrix& solved_r) const;

    // Lift full inverse: T * inv_r * T^T + U * Sigma_R^{-1} * U^T.
    [[nodiscard]] EigenMatrix liftInverse(const EigenMatrix& inv_r) const;

    // Rigid-block part of the NLML curvature bilinear form
    //   -1/2 tr(A D_a A D_b) + 1/2 tr(A E_ab)
    //   + (D_a alpha)^T A (D_b alpha) - 1/2 alpha^T E_ab alpha
    // with A = Sigma_R^{-1}, alpha = a_rigid, and the noise-only derivatives
    // D_a = first_a * I, D_b = first_b * I, E_ab = second_ab * I on U.
    // Closed form, so U Sigma_R^{-1} U^T never meets a full-space vector.
    [[nodiscard]] double rigidCurvature(double first_a, double first_b,
                                        double second_ab) const noexcept
    {
        return -0.5 * first_a * first_b * rigid_inv_sq_trace +
               0.5 * second_ab * rigid_inv_trace +
               first_a * first_b * rigid_alpha_weighted_sq_norm -
               0.5 * second_ab * rigid_alpha_sq_norm;
    }

    // Full N-element diagonal of C^{-1} given L_r (factor_order = true).
    [[nodiscard]] Eigen::VectorXd fullInverseDiagonalFromFactor(
        const EigenMatrix& lower_r) const;

    // Compute and cache a_rigid and rigid scalar terms from y (in layout
    // order).
    void updateTargetStats(const Eigen::VectorXd& y_layout);

    [[nodiscard]] double nlmlPenalty() const noexcept
    {
        return rigid_nlml_logdet_term + 0.5 * rigid_quad_term;
    }
};

/// Build orthonormal rigid-motion basis R (D x r_i) and its orthogonal
/// complement B (D x (D - r_i)) for a single geometry of D = 3 * A Cartesian
/// moving-atom coordinates.
bool buildRigidMotionBasisForGeometry(const Eigen::RowVectorXd& coords,
                                      const double cell[9], EigenMatrix& R_out,
                                      EigenMatrix& B_out);

/// Check all eligibility preconditions (free atoms, complete Cartesian
/// layout, uniform per-block gradient noise, positive noise variances) and
/// populate `state` and `diag`. Does not perform the kernel nullspace check.
bool prepareRigidDeflationState(
    bool enabled, bool factor_order, const AtomsConfiguration& conf_info,
    const EigenMatrix& x_layout, const Eigen::VectorXd& x_ind_layout,
    const Eigen::VectorXd& diag_noise_layout, double uniform_extra_noise,
    bool unsupported_kernel_or_likelihood, RigidDeflationState& state,
    RigidDeflationDiagnostic& diag);

/// Verify ||K_signal * R||_F <= rel_tol * max(1e-30, ||K_signal_grad||_F)
/// on the assembled signal kernel (without diagonal likelihood/jitter), and
/// compare the Schur-complement coupling bound sum_i ||K_i R_i||_F^2 /
/// sigma_i^2 against rel_tol * max(1e-30, ||K_signal_grad||_F) to report either
/// "deflated_exact" or "deflated_projected".
bool verifySignalKernelRigidNullspace(const EigenMatrix& signal_kernel,
                                      const RigidDeflationState& state,
                                      RigidDeflationDiagnostic& diag,
                                      double rel_tol = 1e-10);

/// Verify both left (tail_state) and right (old_state) rigid-motion nullspace
/// residuals on an appended cross-covariance block K_cross
/// (tail_state.full_rows x old_state.full_rows) in factor order.
bool verifyCrossBlockRigidNullspace(const EigenMatrix& cross_kernel,
                                    const RigidDeflationState& tail_state,
                                    const RigidDeflationState& old_state,
                                    RigidDeflationDiagnostic& diag,
                                    double rel_tol = 1e-10);

inline constexpr bool kCompiledWithScalapack =
#ifdef GPR_LINALG_SCALAPACK
    true;
#else
    false;
#endif

/// Reject configurations where rigid-null deflation cannot be satisfied
/// without silent fallback (ScaLAPACK distributed factorization or
/// Marchildon-Zingg principled_nugget, whose coordinate-dependent
/// eta * diag(K) couples rigid and internal subspaces).
void validateRigidNullDeflationConfiguration(
    bool use_rigid_null_deflation, bool principled_nugget,
    bool scalapack_backend = kCompiledWithScalapack);

}  // namespace detail
}  // namespace gpr

#endif /* GPR_ML_GP_RIGIDNULLDEFLATION_H_ */
