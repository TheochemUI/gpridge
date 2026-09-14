// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands

#include "ConditionedKernel.h"

#include <Eigen/Cholesky>
#include <stdexcept>
#include <utility>

#include "../auxiliary/MatrixComparison.h"

namespace gpr {
namespace {
Eigen::MatrixXd channelRows(const Eigen::MatrixXd& joint, Eigen::Index rows,
                            Eigen::Index channel)
{
    if (channel < -1 || (channel + 2) * rows > joint.rows())
        throw std::invalid_argument("invalid conditioned covariance channel");
    return joint.middleRows((channel + 1) * rows, rows);
}

Eigen::MatrixXd symmetric(const Eigen::MatrixXd& matrix)
{
    return 0.5 * (matrix + matrix.transpose());
}

Eigen::MatrixXd conditionalCovariance(const Eigen::MatrixXd& query,
                                     const Eigen::MatrixXd& anchor_query,
                                     const Eigen::MatrixXd& weights)
{
    return symmetric(query - anchor_query.transpose() * weights);
}
}  // namespace

struct ConditionedKernel::State {
    std::shared_ptr<const KernelOperator> kernel;
    Coord anchors;
    Eigen::LLT<Eigen::MatrixXd> factor;
};

ConditionedKernel::ConditionedKernel(
    std::shared_ptr<const KernelOperator> kernel, Coord anchors,
    Eigen::VectorXd noise)
    : state_(std::make_unique<State>())
{
    if (!kernel || anchors.rows() == 0 || anchors.cols() == 0 ||
        !anchors.allFinite() ||
        noise.size() != anchors.rows() * (anchors.cols() + 1) ||
        !noise.allFinite() || (noise.array() < 0.0).any())
        throw std::invalid_argument("invalid conditioned kernel anchors");
    Eigen::MatrixXd covariance = kernel->jointEnergyGradientCovariance(anchors);
    covariance.diagonal() += noise;
    state_->factor.compute(covariance);
    if (state_->factor.info() != Eigen::Success)
        throw std::invalid_argument("conditioned kernel anchors are singular");
    state_->kernel = std::move(kernel);
    state_->anchors = std::move(anchors);
}

ConditionedKernel::~ConditionedKernel() = default;

Eigen::MatrixXd ConditionedKernel::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left, const Eigen::MatrixXd& right) const
{
    if (detail::matrixExactlyEqual(left, right))
        return jointEnergyGradientCovariance(left);
    const auto& state = *state_;
    const Eigen::MatrixXd la =
        state.kernel->jointEnergyGradientCrossCovariance(left, state.anchors);
    const Eigen::MatrixXd ar =
        state.kernel->jointEnergyGradientCrossCovariance(state.anchors, right);
    return state.kernel->jointEnergyGradientCrossCovariance(left, right) -
           la * state.factor.solve(ar);
}

Eigen::MatrixXd ConditionedKernel::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    const auto& state = *state_;
    const Eigen::MatrixXd anchor_query =
        state.kernel->jointEnergyGradientCrossCovariance(positions,
                                                         state.anchors)
            .transpose();
    const Eigen::MatrixXd weights = state.factor.solve(anchor_query);
    return conditionalCovariance(
        state.kernel->jointEnergyGradientCovariance(positions), anchor_query,
        weights);
}

Eigen::MatrixXd ConditionedKernel::covarianceBlock(
    const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
    Eigen::Index left_channel, Eigen::Index right_channel) const
{
    const auto& state = *state_;
    const Eigen::MatrixXd la = channelRows(
        state.kernel->jointEnergyGradientCrossCovariance(left, state.anchors),
        left.rows(), left_channel);
    const Eigen::MatrixXd ra = channelRows(
        state.kernel->jointEnergyGradientCrossCovariance(right, state.anchors),
        right.rows(), right_channel);
    return state.kernel->covarianceBlock(left, right, left_channel,
                                         right_channel) -
           la * state.factor.solve(ra.transpose());
}

bool ConditionedKernel::meanHessianVector(const Coord& training,
                                          const Eigen::VectorXd& weights,
                                          const Eigen::VectorXd& position,
                                          const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& action) const
{
    const auto& state = *state_;
    const Eigen::MatrixXd cross =
        state.kernel->jointEnergyGradientCrossCovariance(state.anchors,
                                                         training);
    const Eigen::VectorXd anchor_weights = state.factor.solve(cross * weights);
    Eigen::VectorXd correction;
    if (!state.kernel->meanHessianVector(training, weights, position, direction,
                                         action) ||
        !state.kernel->meanHessianVector(state.anchors, anchor_weights,
                                         position, direction, correction))
        return false;
    action -= correction;
    return action.allFinite();
}

bool conditionKernelMatrix(
    const Eigen::MatrixXd& joint,
    const std::vector<Eigen::MatrixXd>& derivatives, Eigen::Index anchor_rows,
    Eigen::Index query_rows, Eigen::Index dimensions,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    std::vector<Eigen::MatrixXd>& conditional_derivatives)
{
    return conditionKernelMatrix(joint, derivatives, anchor_rows, query_rows,
                                 dimensions, anchor_noise, covariance,
                                 conditional_derivatives,
                                 linalg::LocalExecutor{});
}

bool conditionKernelMatrix(
    const Eigen::MatrixXd& joint,
    const std::vector<Eigen::MatrixXd>& derivatives, Eigen::Index anchor_rows,
    Eigen::Index query_rows, Eigen::Index dimensions,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    std::vector<Eigen::MatrixXd>& conditional_derivatives,
    const linalg::LocalExecutor& execution)
{
    const Eigen::Index rows = anchor_rows + query_rows;
    const Eigen::Index na = anchor_rows * (dimensions + 1);
    const Eigen::Index nq = query_rows * (dimensions + 1);
    if (anchor_rows <= 0 || query_rows <= 0 || dimensions <= 0 ||
        joint.rows() != na + nq || joint.cols() != na + nq ||
        !joint.allFinite() || anchor_noise.size() != na ||
        !anchor_noise.allFinite() || (anchor_noise.array() < 0.0).any())
        return false;
    auto blocks = [&](const Eigen::MatrixXd& matrix, Eigen::MatrixXd& aa,
                      Eigen::MatrixXd& aq, Eigen::MatrixXd& qq) {
        aa.resize(na, na);
        aq.resize(na, nq);
        qq.resize(nq, nq);
        for (Eigen::Index a = 0; a <= dimensions; ++a)
            for (Eigen::Index b = 0; b <= dimensions; ++b) {
                aa.block(a * anchor_rows, b * anchor_rows, anchor_rows,
                         anchor_rows) =
                    matrix.block(a * rows, b * rows, anchor_rows, anchor_rows);
                aq.block(a * anchor_rows, b * query_rows, anchor_rows,
                         query_rows) =
                    matrix.block(a * rows, b * rows + anchor_rows, anchor_rows,
                                 query_rows);
                qq.block(a * query_rows, b * query_rows, query_rows,
                         query_rows) =
                    matrix.block(a * rows + anchor_rows, b * rows + anchor_rows,
                                 query_rows, query_rows);
            }
    };
    Eigen::MatrixXd aa, aq, qq;
    blocks(joint, aa, aq, qq);
    aa.diagonal() += anchor_noise;
    const Eigen::LLT<Eigen::MatrixXd> factor(aa);
    if (factor.info() != Eigen::Success) return false;
    const Eigen::MatrixXd weights = factor.solve(aq);
    covariance = conditionalCovariance(qq, aq, weights);
    conditional_derivatives.clear();
    for (const auto& derivative: derivatives) {
        if (derivative.rows() != joint.rows() ||
            derivative.cols() != joint.cols() || !derivative.allFinite())
            return false;
    }
    conditional_derivatives.resize(derivatives.size());
    execution.forEach(derivatives.size(), [&](std::size_t index) {
        Eigen::MatrixXd daa, daq, dqq;
        blocks(derivatives[index], daa, daq, dqq);
        const Eigen::MatrixXd cross = daq.transpose() * weights;
        conditional_derivatives[index] =
            symmetric(dqq - cross - cross.transpose() +
                      weights.transpose() * daa * weights);
    });
    return covariance.allFinite();
}

}  // namespace gpr
