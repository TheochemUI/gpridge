// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "ConditionedKernel.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../auxiliary/MatrixComparison.h"
#include "../linalg/CholeskyPanels.h"
#include "../linalg/ExactSchur.h"
#include "../linalg/ScalapackPDPotrfInverse.h"
#include "../linalg/TrainingCholesky.h"
#include "../ml/PhaseTimers.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../linalg/DistributedState.h"
#endif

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
                                      const Eigen::MatrixXd& whitened)
{
    return symmetric(query - whitened.transpose() * whitened);
}

bool validOnAllRanks(bool valid,
                     const std::shared_ptr<linalg::DistributedState>& execution)
{
#ifdef GPR_LINALG_SCALAPACK
    if (execution) {
        if (!execution->communication()) execution->initialize();
        const auto context = execution->communication()->view();
        if (context.is_distributed()) {
            int accepted = valid;
            MPI_Allreduce(MPI_IN_PLACE, &accepted, 1, MPI_INT, MPI_MIN,
                          context.comm);
            return accepted != 0;
        }
    }
#else
    (void)execution;
#endif
    return valid;
}
}  // namespace

struct ConditionedKernel::State {
    std::shared_ptr<const KernelOperator> kernel;
    Coord anchors;
    linalg::CholeskyPanels lower;
    bool observation_major = false;
    CrossCovarianceFunction anchor_covariance;

    template <typename Derived>
    Eigen::Matrix<double, Eigen::Dynamic, Derived::ColsAtCompileTime>
    factorRows(const Eigen::MatrixBase<Derived>& right) const
    {
        Eigen::Matrix<double, Eigen::Dynamic, Derived::ColsAtCompileTime>
            result(right.rows(), right.cols());
        if (observation_major) {
            const Eigen::Index channels = anchors.cols() + 1;
            for (Eigen::Index row = 0; row < right.rows(); ++row)
                result.row(row) = right.row((row % channels) * anchors.rows() +
                                            row / channels);
        } else {
            result = right;
        }
        return result;
    }

    template <typename Derived>
    Eigen::Matrix<double, Eigen::Dynamic, Derived::ColsAtCompileTime> whiten(
        const Eigen::MatrixBase<Derived>& right) const
    {
        auto result = factorRows(right);
        lower.forwardSolveInPlace(result);
        return result;
    }

    template <typename Derived>
    Eigen::Matrix<double, Eigen::Dynamic, Derived::ColsAtCompileTime> solve(
        const Eigen::MatrixBase<Derived>& right) const
    {
        auto result = factorRows(right);
        lower.solveInPlace(result);
        if (observation_major) {
            Eigen::VectorXd ordered(result.rows());
            const Eigen::Index channels = anchors.cols() + 1;
            for (Eigen::Index column = 0; column < result.cols(); ++column) {
                ordered = result.col(column);
                for (Eigen::Index row = 0; row < result.rows(); ++row)
                    result((row % channels) * anchors.rows() + row / channels,
                           column) = ordered(row);
            }
        }
        return result;
    }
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
    Eigen::MatrixXd lower = kernel->jointEnergyGradientCovariance(anchors);
    lower.diagonal() += noise;
    const bool factored =
        linalg::trainingCholeskySelected(lower.rows())
            ? linalg::trainingCholeskyLower(lower)
            : Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>>(lower).info() ==
                  Eigen::Success;
    if (!factored)
        throw std::invalid_argument("conditioned kernel anchors are singular");
    state_->lower = linalg::CholeskyPanels::fromLower(lower);
    state_->kernel = std::move(kernel);
    state_->anchors = std::move(anchors);
    state_->anchor_covariance =
        makeKernelCrossCovariance(state_->kernel, state_->anchors);
}

ConditionedKernel::ConditionedKernel(std::unique_ptr<State> state)
    : state_(std::move(state))
{
}

ConditionedKernel::~ConditionedKernel() = default;

KernelOperator::CrossCovarianceFunction
ConditionedKernel::prepareCrossCovariance(const Eigen::MatrixXd& training) const
{
    const auto& state = *state_;
    const Eigen::MatrixXd whitened_training =
        state.whiten(state.anchor_covariance(training).transpose());
    return [cross = makeKernelCrossCovariance(state.kernel, training),
            anchors = state.anchor_covariance, whitened_training,
            lower = state.lower, observation_major = state.observation_major,
            channels = state.anchors.cols() + 1,
            anchor_rows = state.anchors.rows()](
               const Eigen::MatrixXd& query) -> Eigen::MatrixXd {
        Eigen::MatrixXd right = anchors(query).transpose();
        if (observation_major) {
            Eigen::MatrixXd ordered(right.rows(), right.cols());
            for (Eigen::Index row = 0; row < right.rows(); ++row)
                ordered.row(row) =
                    right.row((row % channels) * anchor_rows + row / channels);
            right = std::move(ordered);
        }
        lower.forwardSolveInPlace(right);
        return cross(query) - right.transpose() * whitened_training;
    };
}

Eigen::MatrixXd ConditionedKernel::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left, const Eigen::MatrixXd& right) const
{
    if (detail::matrixExactlyEqual(left, right))
        return jointEnergyGradientCovariance(left);
    const auto& state = *state_;
    const Eigen::MatrixXd left_white =
        state.whiten(state.anchor_covariance(left).transpose());
    const Eigen::MatrixXd right_white =
        state.whiten(state.anchor_covariance(right).transpose());
    return state.kernel->jointEnergyGradientCrossCovariance(left, right) -
           left_white.transpose() * right_white;
}

Eigen::MatrixXd ConditionedKernel::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    const auto& state = *state_;
    const Eigen::MatrixXd anchor_query =
        state.anchor_covariance(positions).transpose();
    const Eigen::MatrixXd whitened = state.whiten(anchor_query);
    return conditionalCovariance(
        state.kernel->jointEnergyGradientCovariance(positions), whitened);
}

Eigen::VectorXd ConditionedKernel::energyDiagonal(
    const Eigen::MatrixXd& positions) const
{
    if (positions.cols() <= 0 || !positions.allFinite())
        throw std::invalid_argument(
            "conditioned kernel positions have invalid shape or values");
    if (positions.rows() == 0) return Eigen::VectorXd(0);
    const auto& state = *state_;
    const Eigen::MatrixXd anchor_energy = state.anchor_covariance(positions)
                                              .topRows(positions.rows())
                                              .transpose();
    const Eigen::MatrixXd whitened = state.whiten(anchor_energy);
    return linalg::borderedCholeskyDiagonalWith(
        state.kernel->energyDiagonal(positions), whitened, [&] {
            return linalg::denseCholeskySchurRelativeError(
                state.lower.toLower());
        });
}

Eigen::VectorXd ConditionedKernel::jointEnergyGradientDiagonal(
    const Eigen::MatrixXd& positions) const
{
    if (positions.cols() <= 0 || !positions.allFinite())
        throw std::invalid_argument(
            "conditioned kernel positions have invalid shape or values");
    if (positions.rows() == 0) return Eigen::VectorXd(0);
    const auto& state = *state_;
    const Eigen::MatrixXd anchor_query =
        state.anchor_covariance(positions).transpose();
    const Eigen::MatrixXd whitened = state.whiten(anchor_query);
    return linalg::borderedCholeskyDiagonalWith(
        state.kernel->jointEnergyGradientDiagonal(positions), whitened, [&] {
            return linalg::denseCholeskySchurRelativeError(
                state.lower.toLower());
        });
}

Eigen::MatrixXd ConditionedKernel::covarianceBlock(
    const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
    Eigen::Index left_channel, Eigen::Index right_channel) const
{
    const auto& state = *state_;
    const Eigen::MatrixXd la =
        channelRows(state.anchor_covariance(left), left.rows(), left_channel);
    const Eigen::MatrixXd ra = channelRows(state.anchor_covariance(right),
                                           right.rows(), right_channel);
    const Eigen::MatrixXd left_white = state.whiten(la.transpose());
    const Eigen::MatrixXd right_white = state.whiten(ra.transpose());
    return state.kernel->covarianceBlock(left, right, left_channel,
                                         right_channel) -
           left_white.transpose() * right_white;
}

Eigen::VectorXd ConditionedKernel::applyJointCrossCovariance(
    const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
    const Eigen::VectorXd& weights) const
{
    return prepareMean(right, weights)(left);
}

KernelOperator::MeanFunction ConditionedKernel::prepareMean(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const auto [positions, combined] = meanExpansion(training, weights);
    return makeKernelMean(state_->kernel, positions, combined);
}

KernelOperator::MeanHessianFunction ConditionedKernel::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const auto [positions, combined] = meanExpansion(training, weights);
    return makeAnalyticKernelMeanHessianVector(state_->kernel, positions,
                                               combined);
}

KernelOperator::MeanHessianPreparation ConditionedKernel::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    // Exact only when the child prepares its own Hessian. The generic
    // wrapper is not an analytic contraction.
    const auto [positions, combined] = meanExpansion(training, weights);
    return state_->kernel->prepareMeanHessian(positions, combined);
}

const std::shared_ptr<const KernelOperator>& ConditionedKernel::childKernel()
    const noexcept
{
    return state_->kernel;
}

std::pair<Coord, Eigen::VectorXd> ConditionedKernel::meanExpansion(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const auto& state = *state_;
    if (training.cols() != state.anchors.cols() ||
        weights.size() != training.rows() * (training.cols() + 1) ||
        !training.allFinite() || !weights.allFinite())
        throw std::invalid_argument("invalid conditioned mean training data");
    const Eigen::VectorXd anchor_weights =
        state.solve(state.kernel->applyJointCrossCovariance(state.anchors,
                                                            training, weights));
    const Eigen::Index rows = training.rows() + state.anchors.rows();
    Eigen::MatrixXd positions(rows, training.cols());
    positions.topRows(training.rows()) = training;
    positions.bottomRows(state.anchors.rows()) = state.anchors;
    Eigen::VectorXd combined(rows * (training.cols() + 1));
    for (Eigen::Index channel = 0; channel <= training.cols(); ++channel) {
        combined.segment(channel * rows, training.rows()) =
            weights.segment(channel * training.rows(), training.rows());
        combined.segment(channel * rows + training.rows(),
                         state.anchors.rows()) =
            -anchor_weights.segment(channel * state.anchors.rows(),
                                    state.anchors.rows());
    }
    return {std::move(positions), std::move(combined)};
}

bool ConditionedKernel::meanHessianVector(const Coord& training,
                                          const Eigen::VectorXd& weights,
                                          const Eigen::VectorXd& position,
                                          const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& action) const
{
    if (auto prepare = prepareMeanHessian(training, weights)) {
        const auto apply = prepare(position);
        return apply && apply(direction, action);
    }
    const auto& state = *state_;
    const Eigen::VectorXd anchor_weights =
        state.solve(state.kernel->applyJointCrossCovariance(state.anchors,
                                                            training, weights));
    Eigen::VectorXd correction;
    if (!state.kernel->meanHessianVector(training, weights, position, direction,
                                         action) ||
        !state.kernel->meanHessianVector(state.anchors, anchor_weights,
                                         position, direction, correction))
        return false;
    action -= correction;
    return action.allFinite();
}

KernelOperator::MeanCurvature ConditionedKernel::meanCurvature() const noexcept
{
    return state_->kernel->meanCurvature();
}

bool conditionKernelMatrix(
    const Eigen::MatrixXd& joint,
    const std::vector<Eigen::MatrixXd>& derivatives, Eigen::Index anchor_rows,
    Eigen::Index query_rows, Eigen::Index dimensions,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    std::vector<Eigen::MatrixXd>& conditional_derivatives)
{
    return conditionKernelMatrix(
        joint, derivatives, anchor_rows, query_rows, dimensions, anchor_noise,
        covariance, conditional_derivatives, linalg::LocalExecutor{});
}

struct ConditionalKernelProjection::Factor {
    Eigen::MatrixXd lower;
    bool observation_major = false;
#ifdef GPR_LINALG_SCALAPACK
    std::unique_ptr<linalg::ScalapackPDPotrfInverse> distributed;
#endif
};

ConditionalKernelProjection::ConditionalKernelProjection() = default;
ConditionalKernelProjection::~ConditionalKernelProjection() = default;
ConditionalKernelProjection::ConditionalKernelProjection(
    ConditionalKernelProjection&&) noexcept = default;
ConditionalKernelProjection& ConditionalKernelProjection::operator=(
    ConditionalKernelProjection&&) noexcept = default;

template <typename Derived>
bool ConditionalKernelProjection::prepareJoint(
    const Eigen::MatrixBase<Derived>& joint, Eigen::Index anchor_rows,
    Eigen::Index query_rows, Eigen::Index dimensions,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    const std::shared_ptr<linalg::DistributedState>& execution)
{
    valid_ = false;
    factor_.reset();
    const Eigen::Index na = anchor_rows * (dimensions + 1);
    const Eigen::Index nq = query_rows * (dimensions + 1);
    if (!validOnAllRanks(
            anchor_rows > 0 && query_rows > 0 && dimensions > 0 &&
                joint.rows() == na + nq && joint.cols() == na + nq &&
                joint.allFinite() && anchor_noise.size() == na &&
                anchor_noise.allFinite() && (anchor_noise.array() >= 0.0).all(),
            execution))
        return false;
    anchor_rows_ = anchor_rows;
    query_rows_ = query_rows;
    dimensions_ = dimensions;
    Eigen::MatrixXd aa, aq, qq;
    bool include_anchor = true;
#ifdef GPR_LINALG_SCALAPACK
    if (execution) {
        // Redistribution reads the dense source on the root alone. Cross
        // and query blocks remain available for each rank's contractions.
        execution->initialize();
        include_anchor = execution->is_root();
    }
#endif
    blocks(joint, aa, aq, qq, include_anchor);
    return prepareBlocks(std::move(aa), aq, qq, anchor_noise, covariance,
                         execution);
}

bool ConditionalKernelProjection::prepare(
    const Eigen::MatrixXd& joint, Eigen::Index anchor_rows,
    Eigen::Index query_rows, Eigen::Index dimensions,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    const std::shared_ptr<linalg::DistributedState>& execution)
{
    return prepareJoint(joint, anchor_rows, query_rows, dimensions,
                        anchor_noise, covariance, execution);
}

bool ConditionalKernelProjection::prepare(
    const Eigen::MatrixXd& joint, const Eigen::MatrixXd& fixed,
    Eigen::Index anchor_rows, Eigen::Index query_rows, Eigen::Index dimensions,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    const std::shared_ptr<linalg::DistributedState>& execution)
{
    if (!validOnAllRanks(fixed.size() == 0 || (fixed.rows() == joint.rows() &&
                                               fixed.cols() == joint.cols()),
                         execution)) {
        valid_ = false;
        factor_.reset();
        return false;
    }
    if (fixed.size() == 0)
        return prepare(joint, anchor_rows, query_rows, dimensions, anchor_noise,
                       covariance, execution);
    return prepareJoint(joint + fixed, anchor_rows, query_rows, dimensions,
                        anchor_noise, covariance, execution);
}

bool ConditionalKernelProjection::prepare(
    const KernelOperator& kernel, const Coord& anchors, const Coord& query,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    const std::shared_ptr<linalg::DistributedState>& execution)
{
    valid_ = false;
    factor_.reset();
    if (!validOnAllRanks(
            anchors.rows() > 0 && query.rows() > 0 && anchors.cols() > 0 &&
                anchors.cols() == query.cols() && anchors.allFinite() &&
                query.allFinite() &&
                anchor_noise.size() == anchors.rows() * (anchors.cols() + 1) &&
                anchor_noise.allFinite() && (anchor_noise.array() >= 0.0).all(),
            execution))
        return false;
    anchor_rows_ = anchors.rows();
    query_rows_ = query.rows();
    dimensions_ = anchors.cols();
#ifdef GPR_LINALG_SCALAPACK
    if (execution) {
        // Whole observation tiles share kernel geometry and belong to their
        // factor owners. No rank materializes the dense anchor covariance.
        const Eigen::Index channels = dimensions_ + 1;
        const Eigen::Index order = anchor_rows_ * channels;
        if (order > std::numeric_limits<int>::max()) return false;
        ++PhaseTimers::projection_count;
        PhaseTimers::projection_max_anchor_rows = std::max(
            PhaseTimers::projection_max_anchor_rows, static_cast<long>(order));
        execution->initialize(static_cast<int>(channels));
        int descriptor[9];
        auto local = execution->alloc_local(
            static_cast<int>(order), static_cast<int>(order), descriptor);
        if (local.empty()) local.resize(1, 0.0);
        int valid = 1;
        try {
            ScopedPhaseTimer timer(PhaseTimers::projection_assembly_seconds,
                                   "projection anchor assembly");
            const auto prepared_tiles =
                kernel.prepareJointCovarianceTiles(anchors);
            const bool whole_tiles = execution->block_size() == channels;
            for (Eigen::Index i = 0; i < anchor_rows_; ++i) {
                for (Eigen::Index j = 0; j <= i; ++j) {
                    const int row_start = static_cast<int>(i * channels);
                    const int col_start = static_cast<int>(j * channels);
                    bool owned =
                        execution->owns_global_entry(row_start, col_start);
                    if (!whole_tiles && !owned)
                        for (Eigen::Index a = 0; a < channels && !owned; ++a)
                            for (Eigen::Index b = 0; b < channels; ++b)
                                if (execution->owns_global_entry(
                                        row_start + a, col_start + b)) {
                                    owned = true;
                                    break;
                                }
                    if (!owned) continue;
                    const Eigen::MatrixXd tile =
                        prepared_tiles
                            ? prepared_tiles(i, j)
                            : kernel.jointEnergyGradientCrossCovariance(
                                  anchors.middleRows(i, 1),
                                  anchors.middleRows(j, 1));
                    if (tile.rows() != channels || tile.cols() != channels ||
                        !tile.allFinite()) {
                        valid = 0;
                        continue;
                    }
                    if (whole_tiles) {
                        // An observation tile occupies one process block.
                        // Its columns are contiguous in the local matrix;
                        // ownership and local offsets are constant per tile.
                        const int local_row = execution->local_index_for_global(
                            row_start, execution->block_size(),
                            execution->myrow(), execution->nprow());
                        const int local_col = execution->local_index_for_global(
                            col_start, execution->block_size(),
                            execution->mycol(), execution->npcol());
                        for (Eigen::Index b = 0; b < channels; ++b) {
                            double* column =
                                local.data() + local_row +
                                static_cast<std::size_t>(local_col + b) *
                                    descriptor[8];
                            for (Eigen::Index a = i == j ? b : 0; a < channels;
                                 ++a)
                                column[a] =
                                    tile(a, b) +
                                    (i == j && a == b
                                         ? anchor_noise(a * anchor_rows_ + i)
                                         : 0.0);
                        }
                        continue;
                    }
                    for (Eigen::Index a = 0; a < channels; ++a)
                        for (Eigen::Index b = 0; b < channels; ++b) {
                            const int row = row_start + a, col = col_start + b;
                            if (row < col ||
                                !execution->owns_global_entry(row, col))
                                continue;
                            const int local_row =
                                execution->local_index_for_global(
                                    row, execution->block_size(),
                                    execution->myrow(), execution->nprow());
                            const int local_col =
                                execution->local_index_for_global(
                                    col, execution->block_size(),
                                    execution->mycol(), execution->npcol());
                            local[local_row +
                                  static_cast<std::size_t>(local_col) *
                                      descriptor[8]] =
                                tile(a, b) +
                                (row == col ? anchor_noise(a * anchor_rows_ + i)
                                            : 0.0);
                        }
                }
            }
        } catch (const std::exception&) {
            valid = 0;
        }
        if (execution->nprocs() > 1)
            MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN,
                          execution->world_comm());
        if (!valid) return false;
        factor_ = std::make_unique<Factor>();
        factor_->observation_major = true;
        factor_->distributed =
            std::make_unique<linalg::ScalapackPDPotrfInverse>(execution);
        {
            ScopedPhaseTimer timer(PhaseTimers::projection_factor_seconds,
                                   "projection factor");
            if (!factor_->distributed->factorise(std::move(local), descriptor,
                                                 static_cast<int>(order)))
                return false;
        }
        Eigen::MatrixXd aq, qq;
        try {
            ScopedPhaseTimer timer(PhaseTimers::projection_cross_seconds,
                                   "projection cross covariance");
            aq = kernel.jointEnergyGradientCrossCovariance(anchors, query);
            qq = kernel.jointEnergyGradientCovariance(query);
            const Eigen::Index query_order = query_rows_ * channels;
            valid = aq.rows() == order && aq.cols() == query_order &&
                    qq.rows() == query_order && qq.cols() == query_order &&
                    aq.allFinite() && qq.allFinite();
        } catch (const std::exception&) {
            valid = 0;
        }
        if (execution->nprocs() > 1)
            MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN,
                          execution->world_comm());
        if (!valid) return false;
        Eigen::MatrixXd ordered(aq.rows(), aq.cols());
        for (Eigen::Index row = 0; row < order; ++row)
            ordered.row(row) =
                aq.row((row % channels) * anchor_rows_ + row / channels);
        {
            ScopedPhaseTimer timer(PhaseTimers::projection_solve_seconds,
                                   "projection solve");
            ordered = factor_->distributed->solve_mat(ordered);
        }
        weights_.resize(aq.rows(), aq.cols());
        for (Eigen::Index row = 0; row < order; ++row)
            weights_.row((row % channels) * anchor_rows_ + row / channels) =
                ordered.row(row);
        {
            ScopedPhaseTimer timer(PhaseTimers::projection_schur_seconds,
                                   "projection Schur complement");
            covariance = symmetric(qq - aq.transpose() * weights_);
        }
        valid_ = covariance.allFinite() && weights_.allFinite();
        return valid_;
    }
#endif
    return prepareBlocks(
        kernel.jointEnergyGradientCovariance(anchors),
        kernel.jointEnergyGradientCrossCovariance(anchors, query),
        kernel.jointEnergyGradientCovariance(query), anchor_noise, covariance,
        execution);
}

bool ConditionalKernelProjection::prepareBlocks(
    Eigen::MatrixXd aa, const Eigen::MatrixXd& aq, const Eigen::MatrixXd& qq,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    const std::shared_ptr<linalg::DistributedState>& execution)
{
    const Eigen::Index na = anchor_rows_ * (dimensions_ + 1);
    const Eigen::Index nq = query_rows_ * (dimensions_ + 1);
    bool anchor_shape_valid = aa.rows() == na && aa.cols() == na;
#ifdef GPR_LINALG_SCALAPACK
    if (execution) {
        if (na > std::numeric_limits<int>::max()) return false;
        execution->initialize();
        anchor_shape_valid =
            anchor_shape_valid || (!execution->is_root() && aa.size() == 0);
    }
#endif
    if (!validOnAllRanks(anchor_shape_valid && aq.rows() == na &&
                             aq.cols() == nq && qq.rows() == nq &&
                             qq.cols() == nq && aa.allFinite() &&
                             aq.allFinite() && qq.allFinite(),
                         execution))
        return false;
    ++PhaseTimers::projection_count;
    PhaseTimers::projection_max_anchor_rows = std::max(
        PhaseTimers::projection_max_anchor_rows, static_cast<long>(na));
    factor_ = std::make_unique<Factor>();
    Eigen::MatrixXd whitened;
    if (aa.size()) aa.diagonal() += anchor_noise;
#ifdef GPR_LINALG_SCALAPACK
    if (execution) {
        factor_->distributed =
            std::make_unique<linalg::ScalapackPDPotrfInverse>(execution);
        int descriptor[9];
        auto values = execution->scatter(aa, static_cast<int>(na),
                                         static_cast<int>(na), descriptor);
        aa.resize(0, 0);
        {
            ScopedPhaseTimer timer(PhaseTimers::projection_factor_seconds,
                                   "projection factor");
            if (!factor_->distributed->factorise(std::move(values), descriptor,
                                                 static_cast<int>(na)))
                return false;
        }
        {
            ScopedPhaseTimer timer(PhaseTimers::projection_solve_seconds,
                                   "projection solve");
            weights_ = factor_->distributed->solve_mat(aq);
        }
    } else
#else
    if (execution)
        throw std::invalid_argument(
            "distributed kernel conditioning is unavailable");
#endif
    {
        factor_->lower = std::move(aa);
        if (linalg::trainingCholeskySelected(na)) {
            {
                ScopedPhaseTimer timer(PhaseTimers::projection_factor_seconds,
                                       "projection factor");
                if (!linalg::trainingCholeskyLower(factor_->lower))
                    return false;
            }
            ScopedPhaseTimer timer(PhaseTimers::projection_solve_seconds,
                                   "projection solve");
            whitened = factor_->lower.triangularView<Eigen::Lower>().solve(aq);
            weights_ = whitened;
            factor_->lower.transpose()
                .triangularView<Eigen::Upper>()
                .solveInPlace(weights_);
        } else {
            const auto local = [&] {
                ScopedPhaseTimer timer(PhaseTimers::projection_factor_seconds,
                                       "projection factor");
                return Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>>(factor_->lower);
            }();
            if (local.info() != Eigen::Success) return false;
            {
                ScopedPhaseTimer timer(PhaseTimers::projection_solve_seconds,
                                       "projection solve");
                whitened =
                    factor_->lower.triangularView<Eigen::Lower>().solve(aq);
                weights_ = local.solve(aq);
            }
        }
    }
    {
        ScopedPhaseTimer timer(PhaseTimers::projection_schur_seconds,
                               "projection Schur complement");
        covariance = whitened.size() == 0
                         ? symmetric(qq - aq.transpose() * weights_)
                         : conditionalCovariance(qq, whitened);
    }
    valid_ = covariance.allFinite() && weights_.allFinite();
    return valid_;
}

std::shared_ptr<const KernelOperator> ConditionalKernelProjection::intoKernel(
    std::shared_ptr<const KernelOperator> kernel, Coord anchors) &&
{
    if (!valid_ || !factor_ || !kernel || anchors.rows() != anchor_rows_ ||
        anchors.cols() != dimensions_ || !anchors.allFinite())
        throw std::invalid_argument("invalid fitted kernel projection");
    auto state = std::make_unique<ConditionedKernel::State>();
    state->observation_major = factor_->observation_major;
#ifdef GPR_LINALG_SCALAPACK
    if (factor_->distributed)
        state->lower = factor_->distributed->lowerFactorPanels();
    else
#endif
        state->lower = linalg::CholeskyPanels::fromLower(factor_->lower);
    state->kernel = std::move(kernel);
    state->anchors = std::move(anchors);
    state->anchor_covariance =
        makeKernelCrossCovariance(state->kernel, state->anchors);
    auto result = std::shared_ptr<const KernelOperator>(
        new ConditionedKernel(std::move(state)));
    factor_.reset();
    weights_.resize(0, 0);
    valid_ = false;
    return result;
}

template <typename Derived>
void ConditionalKernelProjection::blocks(
    const Eigen::MatrixBase<Derived>& matrix, Eigen::MatrixXd& aa,
    Eigen::MatrixXd& aq, Eigen::MatrixXd& qq, bool include_anchor) const
{
    const Eigen::Index rows = anchor_rows_ + query_rows_;
    const Eigen::Index na = anchor_rows_ * (dimensions_ + 1);
    const Eigen::Index nq = query_rows_ * (dimensions_ + 1);
    if (include_anchor)
        aa.resize(na, na);
    else
        aa.resize(0, 0);
    aq.resize(na, nq);
    qq.resize(nq, nq);
    for (Eigen::Index a = 0; a <= dimensions_; ++a)
        for (Eigen::Index b = 0; b <= dimensions_; ++b) {
            if (include_anchor)
                aa.block(a * anchor_rows_, b * anchor_rows_, anchor_rows_,
                         anchor_rows_) =
                    matrix.block(a * rows, b * rows, anchor_rows_,
                                 anchor_rows_);
            aq.block(a * anchor_rows_, b * query_rows_, anchor_rows_,
                     query_rows_) =
                matrix.block(a * rows, b * rows + anchor_rows_, anchor_rows_,
                             query_rows_);
            qq.block(a * query_rows_, b * query_rows_, query_rows_,
                     query_rows_) =
                matrix.block(a * rows + anchor_rows_, b * rows + anchor_rows_,
                             query_rows_, query_rows_);
        }
}

Eigen::MatrixXd ConditionalKernelProjection::derivative(
    const Eigen::MatrixXd& matrix) const
{
    const Eigen::Index channels =
        (anchor_rows_ + query_rows_) * (dimensions_ + 1);
    if (!valid_ || matrix.rows() != channels || matrix.cols() != channels ||
        !matrix.allFinite())
        throw std::invalid_argument("invalid conditioned kernel derivative");
    Eigen::MatrixXd aa, aq, qq;
    blocks(matrix, aa, aq, qq);
    const Eigen::MatrixXd cross = aq.transpose() * weights_;
    return symmetric(qq - cross - cross.transpose() +
                     weights_.transpose() * aa * weights_);
}

Eigen::MatrixXd ConditionalKernelProjection::adjoint(
    const Eigen::MatrixXd& conditional_weight) const
{
    const Eigen::Index nq = query_rows_ * (dimensions_ + 1);
    if (!valid_ || conditional_weight.rows() != nq ||
        conditional_weight.cols() != nq || !conditional_weight.allFinite())
        throw std::invalid_argument("invalid conditioned kernel weight");
    const Eigen::MatrixXd qq = symmetric(conditional_weight);
    const Eigen::MatrixXd aq = -weights_ * qq;
    const Eigen::Index rows = anchor_rows_ + query_rows_;
    const Eigen::Index channels = rows * (dimensions_ + 1);
    Eigen::MatrixXd result(channels, channels);
    for (Eigen::Index a = 0; a <= dimensions_; ++a) {
        // A channel of anchor rows bounds the product workspace without
        // retaining another full anchor matrix beside the joint adjoint.
        const Eigen::MatrixXd aa_rows =
            -aq.middleRows(a * anchor_rows_, anchor_rows_) *
            weights_.transpose();
        for (Eigen::Index b = 0; b <= dimensions_; ++b) {
            result.block(a * rows, b * rows, anchor_rows_, anchor_rows_) =
                aa_rows.middleCols(b * anchor_rows_, anchor_rows_);
            result.block(a * rows, b * rows + anchor_rows_, anchor_rows_,
                         query_rows_) =
                aq.block(a * anchor_rows_, b * query_rows_, anchor_rows_,
                         query_rows_);
            result.block(a * rows + anchor_rows_, b * rows, query_rows_,
                         anchor_rows_) =
                aq.block(b * anchor_rows_, a * query_rows_, anchor_rows_,
                         query_rows_)
                    .transpose();
            result.block(a * rows + anchor_rows_, b * rows + anchor_rows_,
                         query_rows_, query_rows_) =
                qq.block(a * query_rows_, b * query_rows_, query_rows_,
                         query_rows_);
        }
    }
    for (Eigen::Index j = 0; j < channels; ++j)
        for (Eigen::Index i = j + 1; i < channels; ++i) {
            const double value = 0.5 * (result(i, j) + result(j, i));
            result(i, j) = value;
            result(j, i) = value;
        }
    return result;
}

Eigen::MatrixXd ConditionalKernelProjection::observationLiftRows(
    Eigen::Index first, Eigen::Index count) const
{
    const Eigen::Index rows = anchor_rows_ + query_rows_;
    const Eigen::Index nq = query_rows_ * (dimensions_ + 1);
    if (!valid_ || first < 0 || count < 0 || first > rows ||
        count > rows - first)
        throw std::invalid_argument(
            "invalid conditioned observation lift rows");
    Eigen::MatrixXd lift = Eigen::MatrixXd::Zero(count * (dimensions_ + 1), nq);
    const Eigen::Index anchor_count =
        first < anchor_rows_ ? std::min(count, anchor_rows_ - first) : 0;
    const Eigen::Index query_count = count - anchor_count;
    const Eigen::Index query_first = first + anchor_count - anchor_rows_;
    for (Eigen::Index channel = 0; channel <= dimensions_; ++channel) {
        if (anchor_count)
            lift.middleRows(channel * count, anchor_count) =
                -weights_.middleRows(channel * anchor_rows_ + first,
                                     anchor_count);
        for (Eigen::Index row = 0; row < query_count; ++row)
            lift(channel * count + anchor_count + row,
                 channel * query_rows_ + query_first + row) = 1.0;
    }
    return lift;
}

Eigen::MatrixXd ConditionalKernelProjection::adjointRows(
    const Eigen::MatrixXd& conditional_weight, Eigen::Index first,
    Eigen::Index count) const
{
    const Eigen::Index rows = anchor_rows_ + query_rows_;
    const Eigen::Index nq = query_rows_ * (dimensions_ + 1);
    if (!valid_ || first < 0 || count < 0 || first > rows ||
        count > rows - first || conditional_weight.rows() != nq ||
        conditional_weight.cols() != nq || !conditional_weight.allFinite())
        throw std::invalid_argument("invalid conditioned kernel weight rows");
    const Eigen::MatrixXd qq = symmetric(conditional_weight);
    const Eigen::Index local_rows = count * (dimensions_ + 1);
    Eigen::MatrixXd query_weight(local_rows, nq);
    const Eigen::Index anchor_count =
        first < anchor_rows_ ? std::min(count, anchor_rows_ - first) : 0;
    const Eigen::Index query_count = count - anchor_count;
    const Eigen::Index query_first = first + anchor_count - anchor_rows_;
    for (Eigen::Index a = 0; a <= dimensions_; ++a) {
        if (anchor_count)
            query_weight.middleRows(a * count, anchor_count).noalias() =
                -weights_.middleRows(a * anchor_rows_ + first, anchor_count) *
                qq;
        if (query_count)
            query_weight.middleRows(a * count + anchor_count, query_count) =
                qq.middleRows(a * query_rows_ + query_first, query_count);
    }
    Eigen::MatrixXd result(local_rows, rows * (dimensions_ + 1));
    for (Eigen::Index b = 0; b <= dimensions_; ++b) {
        result.middleCols(b * rows, anchor_rows_).noalias() =
            -query_weight *
            weights_.middleRows(b * anchor_rows_, anchor_rows_).transpose();
        result.middleCols(b * rows + anchor_rows_, query_rows_) =
            query_weight.middleCols(b * query_rows_, query_rows_);
    }
    return result;
}

bool conditionKernelMatrix(
    const Eigen::MatrixXd& joint,
    const std::vector<Eigen::MatrixXd>& derivatives, Eigen::Index anchor_rows,
    Eigen::Index query_rows, Eigen::Index dimensions,
    const Eigen::VectorXd& anchor_noise, Eigen::MatrixXd& covariance,
    std::vector<Eigen::MatrixXd>& conditional_derivatives,
    const linalg::LocalExecutor& execution)
{
    ConditionalKernelProjection projection;
    if (!projection.prepare(joint, anchor_rows, query_rows, dimensions,
                            anchor_noise, covariance))
        return false;
    conditional_derivatives.clear();
    for (const auto& derivative: derivatives)
        if (derivative.rows() != joint.rows() ||
            derivative.cols() != joint.cols() || !derivative.allFinite())
            return false;
    conditional_derivatives.resize(derivatives.size());
    execution.forEach(derivatives.size(), [&](std::size_t index) {
        conditional_derivatives[index] =
            projection.derivative(derivatives[index]);
    });
    return true;
}

}  // namespace gpr
