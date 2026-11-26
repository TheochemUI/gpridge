// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_RFFMODEL_H_
#define GPR_ML_RFFMODEL_H_

#include <Eigen/Dense>
#include <memory>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "../auxiliary/InverseDistanceDescriptor.h"
#include "../covariance_functions/SexpatCF.h"
#include "../linalg/KernelInverse.h"

namespace gpr {

namespace linalg {
class MpiCommunicator;
class DistributedState;
}  // namespace linalg

/**
 * @brief Random Fourier Features (RFF) approximation to the SE kernel.
 *
 * Approximates the SexpatCF kernel with D_rff random cosine features,
 * then solves Bayesian linear regression in the feature space. Training
 * cost is O(N * D * D_rff + D_rff^3), prediction is O(D_rff * D) per
 * test point -- compared to O((N*(D+1))^3) for exact GP.
 *
 * The spectral density of the SE kernel with effective variance
 * 1/(2*l^2) per feature is N(0, 2/l^2). Per-pairtype ARD lengthscales
 * are applied: each feature f has pairtype p(f), and
 * W[:,f] ~ N(0, 2/l_p^2).
 *
 * Workflow:
 *   1. Train exact GP on subset to optimize hyperparameters
 *   2. Call build() with trained kernel and all training data
 *   3. Call calculatePotential() / calculateVariance() for prediction
 *
 * @note The factor-of-2 convention: dist_at computes
 *   d = sqrt(sum 2*s2*delta^2), and the kernel is k = sigma^2 * exp(-0.5*d^2).
 *   Expanding: k = sigma^2 * exp(-sum s2*delta^2) where s2 = 1/l^2.
 *   This is an SE kernel with effective variance 1/(2*l^2) per feature,
 *   so the spectral density is N(0, 2*s2*I) = N(0, 2/l^2 * I).
 *
 * @see InverseDistanceDescriptor for the feature map from Cartesian
 *   coordinates to inverse distances.
 * @see SexpatCF for the exact kernel this approximates.
 */
class RFFModel {
public:
    RFFModel() = default;
    explicit RFFModel(
        std::shared_ptr<const linalg::MpiCommunicator> communication);

    enum class NormalEquationBackend {
        Eigen,
        Cutlass,
    };

    /**
     * @brief Build the RFF model from trained hyperparameters and data.
     *
     * @param kernel Trained SexpatCF with optimized magnSigma2 and
     *   lengthScale values.
     * @param conf_info Configuration argument retained for callers. The
     *   kernel configuration defines the descriptor and its reference chart.
     * @param training_data All training observations (R, E, G).
     * @param D_rff Number of random features.
     * @param noise_var Energy-channel noise variance for each joint
     *   observation.
     * @param grad_noise_var Gradient-channel noise variance for each joint
     *   observation.
     */
    void build(SexpatCF& kernel, const AtomsConfiguration& conf_info,
               const Observation& training_data, int D_rff,
               double noise_var = 1e-6, double grad_noise_var = 1e-4);

    /**
     * @brief Predict energy and gradient at test configurations.
     *
     * Fills image.E and image.G from the RFF model.
     *
     * @param[in,out] image Observation with R set; E and G are filled.
     */
    void calculatePotential(Observation& image) const;

    /**
     * @brief Predict energy/gradient variance at test configurations.
     *
     * Fills image.E and image.G with predictive variances.
     *
     * @param[in,out] image Observation with R set; E and G filled with
     *   variances.
     */
    void calculateVariance(Observation& image) const;

    /// Prepared analytic Hessian state at one geometry x:
    /// H(x) = (W J_phi)^T diag(-c * alpha_cos * cos(u)) (W J_phi)
    ///        + sum_p g_{phi, p} * d^2(phi_p)/dx^2.
    struct PreparedMeanHessian {
        EigenMatrix WJ;
        Eigen::VectorXd cos_weights;
        std::vector<InverseDistanceDescriptor::WeightedPairCurvatureBlock>
            pair_curvature_blocks;
        Eigen::Index dof = 0;
        bool valid = false;
    };

    /// Prepare exact analytic mean-Hessian factors at one geometry (1 x D).
    [[nodiscard]] bool prepareMeanHessian(const Coord& R,
                                          PreparedMeanHessian& prepared) const;

    /// Apply prepared RFF mean Hessian to one direction (D,).
    [[nodiscard]] bool applyMeanHessianVector(
        const PreparedMeanHessian& prepared, const Eigen::VectorXd& direction,
        Eigen::VectorXd& hessian_vector) const;

    /// Apply prepared RFF mean Hessian to a block of directions (D x K).
    [[nodiscard]] bool applyMeanHessianBlock(
        const PreparedMeanHessian& prepared, const Eigen::MatrixXd& directions,
        Eigen::MatrixXd& hessian_block) const;

    /// Assemble full symmetric RFF mean Hessian (D x D) directly from
    /// prepared low-rank + sparse pair-curvature factors.
    [[nodiscard]] bool assembleMeanHessian(const PreparedMeanHessian& prepared,
                                           Eigen::MatrixXd& hessian) const;

    /// Convenience single-geometry analytic HVP.
    [[nodiscard]] bool calculateMeanHessianVector(
        const Coord& R, const Eigen::VectorXd& direction,
        Eigen::VectorXd& hessian_vector) const;

    /// Convenience single-geometry full analytic Hessian matrix (D x D).
    [[nodiscard]] bool calculateMeanHessian(const Coord& R,
                                            Eigen::MatrixXd& hessian) const;
    /**
     * @brief Exact Hessian of the predicted energy at x applied to v.
     *
     * Differentiates calculatePotential's mean twice: the cosine features
     * through the descriptor Jacobian, plus the descriptor curvature along
     * v weighted by the feature gradient. False before build() or for a
     * shape mismatch.
     */
    [[nodiscard]] bool meanHessianVector(const Eigen::VectorXd& x,
                                         const Eigen::VectorXd& v,
                                         Eigen::VectorXd& action) const;

    bool isBuilt() const
    {
        return built_;
    }
    [[nodiscard]] NormalEquationBackend normalEquationBackend() const noexcept
    {
        return normal_equation_backend_;
    }
    [[nodiscard]] const char* normalEquationBackendName() const noexcept
    {
        switch (normal_equation_backend_) {
            case NormalEquationBackend::Eigen:
                return "eigen";
            case NormalEquationBackend::Cutlass:
                return "cutlass";
        }
        return "unknown";
    }

private:
    std::shared_ptr<const linalg::MpiCommunicator> communication_;
    std::shared_ptr<linalg::DistributedState> distributed_state_;
    bool built_ = false;
    int D_rff_ = 0;
    NormalEquationBackend normal_equation_backend_ =
        NormalEquationBackend::Eigen;

    EigenMatrix W_;      // (D_rff x d_feat) frequency matrix
    Eigen::VectorXd b_;  // (D_rff,) random phases
    double c_ = 0.0;     // sigma * sqrt(2/D_rff)

    Eigen::VectorXd alpha_;  // (D_rff + 1,) BLR weights (last entry = const)

    // KernelInverse over the BLR system A = sum_r Z_r^T diag(prec_r) Z_r + I.
    // Held by unique_ptr so the concrete impl is selected at build()-time:
    //   * scalapack build, np > 1 -> ScalapackPDPotrfInverse: A is scattered
    //     through the BLACS grid, factorised via pdpotrf, and consumed by
    //     pdtrsm-distributed solves. Per-instance L_dist_ keeps the RFF
    //     factorisation off the DistributedState singleton L cache that the
    //     GP-side cholesky_distributed owns (the cache pollution that
    //     SEGV'd calculateVarianceLaplaceDelta in PR-pre-A6).
    //   * eigen build OR np == 1 -> DenseLLTInverse: rank-local Eigen LLT;
    //     threaded BLAS via EIGEN_USE_BLAS gives single-rank parallelism.
    // Both impls satisfy the same interface (solve / solve_mat / log_det /
    // trace_inv_times); calculatePotential / calculateVariance consume them
    // through the abstract base, no #ifdef leakage into the predict path.
    std::unique_ptr<linalg::KernelInverse> inverse_;

    double e_ref_ = 0.0;  // training_data.E(0, 0); subtracted before
                          // BLR fit, added back to predict mean for
                          // numerical stability (matches ChemGP's
                          // RFF integration in chemgp-core/src/predict.rs).

    AtomsConfiguration conf_info_;
    double far_field_radius_ = 0.0;
};

}  // namespace gpr

#endif  // GPR_ML_RFFMODEL_H_
