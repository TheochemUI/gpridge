// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "../linalg/LocalExecutor.h"
#include "KernelOperator.h"

namespace gpr {

namespace linalg {
class DistributedState;
}

/// A Schur-complement projection at one hyperparameter point. Parameter
/// derivatives can be consumed in bounded batches using the same weights.
class ConditionalKernelProjection {
public:
    ConditionalKernelProjection();
    ~ConditionalKernelProjection();
    ConditionalKernelProjection(ConditionalKernelProjection&&) noexcept;
    ConditionalKernelProjection& operator=(
        ConditionalKernelProjection&&) noexcept;
    [[nodiscard]] bool prepare(
        const Eigen::MatrixXd& joint, Eigen::Index anchor_rows,
        Eigen::Index query_rows, Eigen::Index dimensions,
        const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
        const std::shared_ptr<linalg::DistributedState>& execution = {});
    /// Condition the sum of two covariances without storing their joint sum.
    /// An empty fixed covariance contributes zero.
    [[nodiscard]] bool prepare(
        const Eigen::MatrixXd& joint, const Eigen::MatrixXd& fixed,
        Eigen::Index anchor_rows, Eigen::Index query_rows,
        Eigen::Index dimensions, const Eigen::VectorXd& anchor_noise,
        Eigen::MatrixXd& covariance,
        const std::shared_ptr<linalg::DistributedState>& execution = {});
    /// Assemble anchor, cross, and query blocks separately. The anchor block
    /// becomes the factor storage without retaining a full joint matrix.
    [[nodiscard]] bool prepare(
        const KernelOperator& kernel, const Coord& anchors, const Coord& query,
        const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
        const std::shared_ptr<linalg::DistributedState>& execution = {});
    [[nodiscard]] Eigen::MatrixXd derivative(
        const Eigen::MatrixXd& matrix) const;
    /// Frobenius adjoint on symmetric joint covariance perturbations. Applying
    /// it once to a likelihood weight avoids a projection per parameter.
    [[nodiscard]] Eigen::MatrixXd adjoint(
        const Eigen::MatrixXd& conditional_weight) const;
    /// Rows of the adjoint for a contiguous range of geometry samples.
    /// Each channel contains count rows, while columns retain the full
    /// channel-major joint layout. Storage is proportional to count.
    [[nodiscard]] Eigen::MatrixXd adjointRows(
        const Eigen::MatrixXd& conditional_weight, Eigen::Index first,
        Eigen::Index count) const;
    /// Rows of the observation lift T with anchor rows -Caa^-1 Caq and
    /// query rows I, so dC = T^T dK T for fixed anchor noise. The requested
    /// geometry range appears in each channel; columns are query channels.
    [[nodiscard]] Eigen::MatrixXd observationLiftRows(Eigen::Index first,
                                                      Eigen::Index count) const;
    /// Consume this fitted projection as a rank-local prediction operator.
    /// Distributed factors transfer collectively once on their process group.
    /// The kernel and anchors must define the joint matrix supplied to prepare.
    [[nodiscard]] std::shared_ptr<const KernelOperator> intoKernel(
        std::shared_ptr<const KernelOperator> kernel, Coord anchors) &&;

private:
    template <typename Derived>
    bool prepareJoint(
        const Eigen::MatrixBase<Derived>& joint, Eigen::Index anchor_rows,
        Eigen::Index query_rows, Eigen::Index dimensions,
        const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
        const std::shared_ptr<linalg::DistributedState>& execution);
    bool prepareBlocks(
        Eigen::MatrixXd aa, const Eigen::MatrixXd& aq,
        const Eigen::MatrixXd& qq, const Eigen::VectorXd& anchor_noise,
        Eigen::MatrixXd& covariance,
        const std::shared_ptr<linalg::DistributedState>& execution);
    template <typename Derived>
    void blocks(const Eigen::MatrixBase<Derived>& matrix, Eigen::MatrixXd& aa,
                Eigen::MatrixXd& aq, Eigen::MatrixXd& qq,
                bool include_anchor = true) const;
    Eigen::Index anchor_rows_ = 0, query_rows_ = 0, dimensions_ = 0;
    Eigen::MatrixXd weights_;
    struct Factor;
    std::unique_ptr<Factor> factor_;
    bool valid_ = false;
};

/// Condition an additive kernel on zero energy/gradient observations at fixed
/// anchors. Anchor variances express the permitted residual at measured rows.
/// The factor belongs to this fitted covariance operator, not to a query.
class ConditionedKernel final : public KernelOperator {
public:
    ConditionedKernel(std::shared_ptr<const KernelOperator> kernel,
                      Coord anchors, Eigen::VectorXd noise);
    ~ConditionedKernel() override;

    [[nodiscard]] CrossCovarianceFunction prepareCrossCovariance(
        const Eigen::MatrixXd& training) const override;

    [[nodiscard]] MeanHessianFunction prepareMeanHessianVector(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanHessianMatrixFunction prepareMeanHessianMatrix(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanFunction prepareMean(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const override;
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left,
        const Eigen::MatrixXd& right) const override;
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const override;
    [[nodiscard]] Eigen::VectorXd jointEnergyGradientDiagonal(
        const Eigen::MatrixXd& positions) const override;
    [[nodiscard]] Eigen::VectorXd applyJointCrossCovariance(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        const Eigen::VectorXd& weights) const override;
    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;
    [[nodiscard]] MeanCurvature meanCurvature() const noexcept override;

private:
    friend class ConditionalKernelProjection;
    friend RefusalAwareHessianPreparation makeRefusalAwareKernelMeanHessian(
        std::shared_ptr<const KernelOperator> kernel,
        const Eigen::MatrixXd& training, const Eigen::VectorXd& weights,
        bool* all_exact, bool* has_exact_or_refusal);
    struct State;
    explicit ConditionedKernel(std::unique_ptr<State> state);
    [[nodiscard]] const std::shared_ptr<const KernelOperator>& childKernel()
        const noexcept;
    [[nodiscard]] std::pair<Coord, Eigen::VectorXd> meanExpansion(
        const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const;
    std::unique_ptr<State> state_;
};

/// Project covariance and parameter derivatives using the same Schur
/// complement. Joint rows are channel-major with anchors first in each
/// channel. Anchor noise is fixed with respect to the fitted parameters.
[[nodiscard]] bool conditionKernelMatrix(
    const Eigen::MatrixXd& joint,
    const std::vector<Eigen::MatrixXd>& derivatives, Eigen::Index anchor_rows,
    Eigen::Index query_rows, Eigen::Index dimensions,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    std::vector<Eigen::MatrixXd>& conditional_derivatives);

[[nodiscard]] bool conditionKernelMatrix(
    const Eigen::MatrixXd& joint,
    const std::vector<Eigen::MatrixXd>& derivatives, Eigen::Index anchor_rows,
    Eigen::Index query_rows, Eigen::Index dimensions,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    std::vector<Eigen::MatrixXd>& conditional_derivatives,
    const linalg::LocalExecutor& execution);

}  // namespace gpr
