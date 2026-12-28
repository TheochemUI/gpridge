// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ManifoldEnergyForceKernel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "../linalg/CollectiveAssembly.h"
#include "../linalg/CompensatedSum.h"
#include "../linalg/LocalExecutor.h"
#include "../linalg/SafeMath.h"
#include "../ml/PhaseTimers.h"

namespace gpr {

namespace {

struct CompensatedSum {
    double sum = 0.0;
    double correction = 0.0;

    void add(double value)
    {
        const double next = sum + value;
        // TwoSum recovers the rounding error without an operand-size branch.
        const double recovered_value = next - sum;
        correction +=
            (sum - (next - recovered_value)) + (value - recovered_value);
        sum = next;
    }
};

template <typename Left, typename Right>
CompensatedSum compensatedProductSum(const Eigen::MatrixBase<Left>& left,
                                     const Eigen::MatrixBase<Right>& right)
{
    CompensatedSum result;
    for (Eigen::Index column = 0; column < left.cols(); ++column)
        for (Eigen::Index row = 0; row < left.rows(); ++row)
            result.add(left(row, column) * right(row, column));
    return result;
}

void requirePositiveFinite(double value, const char* name)
{
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be positive and finite");
    }
}

struct SeAmplitude {
    double kernel = 0.0;
    double s = 0.0;
    bool vanished = false;
};

SeAmplitude seAmplitude(double magnitude, double a, double r2)
{
    SeAmplitude out;
    if (!std::isfinite(magnitude) || !std::isfinite(a) || !(a >= 0.0) ||
        !std::isfinite(r2) || !(r2 >= 0.0)) {
        out.vanished = true;
        return out;
    }
    if (magnitude == 0.0 || a == 0.0 || r2 == 0.0) {
        out.kernel = magnitude;
        return out;
    }
    if (!(a <= std::numeric_limits<double>::max() / r2)) {
        out.vanished = true;
        return out;
    }
    out.s = a * r2;
    out.kernel = magnitude * gpr::safemath::expCertified(-0.5 * out.s);
    if (!std::isfinite(out.kernel) || !std::isfinite(out.s)) {
        out.vanished = true;
        out.kernel = 0.0;
        out.s = 0.0;
    }
    return out;
}

}  // namespace

ManifoldEnergyForceKernel::ManifoldEnergyForceKernel(
    std::shared_ptr<const geometry::CoordinateChart> chart,
    double magnitude_variance, double length_scale)
    : chart_(std::move(chart))
{
    if (!chart_ || !chart_->valid()) {
        throw std::invalid_argument(
            "manifold energy-force kernel requires a valid chart");
    }
    setMagnitudeVariance(magnitude_variance);
    setLengthScale(length_scale);
    if (dynamic_cast<const geometry::AffineCoordinateChart*>(chart_.get())) {
        const Eigen::MatrixXd jacobian = chart_->jacobian(chart_->anchor());
        const Eigen::Index dimensions = jacobian.cols();
        affine_metric_.resize(dimensions, dimensions);
        for (Eigen::Index b = 0; b < dimensions; ++b)
            for (Eigen::Index c = 0; c < dimensions; ++c)
                affine_metric_(c, b) = jacobian.col(c).dot(jacobian.col(b));
    }
}

void ManifoldEnergyForceKernel::setMagnitudeVariance(double value)
{
    requirePositiveFinite(value, "kernel magnitude variance");
    magnitude_variance_ = value;
}

void ManifoldEnergyForceKernel::setLengthScale(double value)
{
    requirePositiveFinite(value, "kernel length scale");
    if (!(value * value > 0.0)) {
        throw std::invalid_argument(
            "kernel length scale must be positive and finite");
    }
    length_scale_ = value;
}

void ManifoldEnergyForceKernel::validateChannel(Eigen::Index channel,
                                                Eigen::Index dimensions) const
{
    if (channel < -1 || channel >= dimensions) {
        throw std::invalid_argument(
            "manifold covariance channel is outside the geometry dimension");
    }
}

std::vector<ManifoldEnergyForceKernel::ChartPoint>
ManifoldEnergyForceKernel::evaluatePoints(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (positions.cols() != dimensions || !positions.allFinite()) {
        throw std::invalid_argument(
            "manifold covariance positions have invalid shape or values");
    }
    std::vector<ChartPoint> points;
    points.reserve(static_cast<std::size_t>(positions.rows()));
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Eigen::VectorXd x = positions.row(row).transpose();
        ChartPoint point{chart_->coordinates(x), chart_->jacobian(x)};
        if (point.coordinates.size() != chart_->rank() ||
            point.jacobian.rows() != chart_->rank() ||
            point.jacobian.cols() != dimensions ||
            !point.coordinates.allFinite() || !point.jacobian.allFinite()) {
            throw std::runtime_error(
                "internal coordinate chart evaluation is invalid");
        }
        points.push_back(std::move(point));
    }
    return points;
}

double ManifoldEnergyForceKernel::covariance(const ChartPoint& left,
                                             const ChartPoint& right,
                                             Eigen::Index left_channel,
                                             Eigen::Index right_channel) const
{
    const Eigen::VectorXd delta = left.coordinates - right.coordinates;
    const double a = 1.0 / (length_scale_ * length_scale_);
    const double separation = gpr::safemath::blueNorm2(delta);
    const SeAmplitude amp =
        seAmplitude(magnitude_variance_, a, separation * separation);
    const double kernel = amp.vanished ? 0.0 : amp.kernel;
    const double r2 = amp.vanished ? 0.0 : separation * separation;
    const double left_delta =
        left_channel < 0 ? 0.0 : left.jacobian.col(left_channel).dot(delta);
    const double right_delta =
        right_channel < 0 ? 0.0 : right.jacobian.col(right_channel).dot(delta);
    const double tangent_inner =
        left_channel < 0 || right_channel < 0
            ? 0.0
            : left.jacobian.col(left_channel)
                  .dot(right.jacobian.col(right_channel));
    return covarianceEntry(kernel, a, amp.vanished ? 0.0 : amp.s, left_delta,
                           right_delta, tangent_inner, left_channel,
                           right_channel, derivative_);
}

double ManifoldEnergyForceKernel::covarianceEntry(
    double kernel, double a, double s, double left_delta, double right_delta,
    double tangent_inner, Eigen::Index left_channel, Eigen::Index right_channel,
    Derivative derivative)
{
    // With a = 1/l^2, d_L = J_L . delta, d_R = J_R . delta, t = J_L . J_R:
    //   EE = k, EG = k a d_R, GE = -k a d_L, GG = k (a t - a^2 d_L d_R).
    // d/dlog sigma^2 multiplies every entry by 1 (the tensor itself). For
    // d/dlog l use da/dlog l = -2a and dk/dlog l = k a r^2, which gives
    //   EE' = k a r^2, EG' = k a d_R (a r^2 - 2), GE' = -k a d_L (a r^2 - 2),
    //   GG' = k [a t (a r^2 - 2) - a^2 d_L d_R (a r^2 - 4)].
    // Hyperparameter derivatives commute with the chart pull-back, so the
    // same Jacobian sandwich applies to every mode.
    // Second derivative in log l (scripts/derive_chart_second_derivatives.py):
    //   EE'' = k s (s - 2), EG'' = k a d_R (s^2 - 6 s + 4),
    //   GE'' = -k a d_L (s^2 - 6 s + 4),
    //   GG'' = k [a t (s^2 - 6 s + 4) - a^2 d_L d_R (s^2 - 10 s + 16)].
    const bool dl = derivative == Derivative::LogLengthScale;
    const bool dl2 = derivative == Derivative::LogLengthScale2;
    const double q2 = s * s - 6.0 * s + 4.0;
    if (left_channel < 0 && right_channel < 0) {
        return dl2 ? kernel * s * (s - 2.0) : (dl ? kernel * s : kernel);
    }

    if (left_channel < 0) {
        return kernel * a * right_delta * (dl2 ? q2 : (dl ? (s - 2.0) : 1.0));
    }
    if (right_channel < 0) {
        return -kernel * a * left_delta * (dl2 ? q2 : (dl ? (s - 2.0) : 1.0));
    }

    if (dl2) {
        return kernel *
               (a * tangent_inner * q2 -
                a * a * left_delta * right_delta * (s * s - 10.0 * s + 16.0));
    }
    if (!dl) {
        return kernel * (a * tangent_inner - a * a * left_delta * right_delta);
    }
    return kernel * (a * tangent_inner * (s - 2.0) -
                     a * a * left_delta * right_delta * (s - 4.0));
}

Eigen::MatrixXd ManifoldEnergyForceKernel::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    validateChannel(left_channel, dimensions);
    validateChannel(right_channel, dimensions);
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    Eigen::MatrixXd block(left_positions.rows(), right_positions.rows());
    for (Eigen::Index i = 0; i < block.rows(); ++i) {
        for (Eigen::Index j = 0; j < block.cols(); ++j) {
            block(i, j) = covariance(left[static_cast<std::size_t>(i)],
                                     right[static_cast<std::size_t>(j)],
                                     left_channel, right_channel);
        }
    }
    return block;
}

Eigen::MatrixXd ManifoldEnergyForceKernel::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    const auto points = evaluatePoints(positions);
    return assembleJointEnergyGradientCovariance(points, points, dimensions,
                                                 linalg::MpiContext::local(),
                                                 linalg::LocalExecutor(1));
}

Eigen::MatrixXd ManifoldEnergyForceKernel::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    return assembleJointEnergyGradientCovariance(left, right, dimensions,
                                                 linalg::MpiContext::local(),
                                                 linalg::LocalExecutor(1));
}

Eigen::MatrixXd ManifoldEnergyForceKernel::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution) const
{
    std::array<Eigen::MatrixXd, 1> result;
    linalg::assembleCollectively(context, result, [&] {
        const auto points = evaluatePoints(positions);
        result.front() = assembleJointEnergyGradientCovariance(
            points, points, chart_->anchor().size(), context, execution);
    });
    return std::move(result.front());
}

ManifoldEnergyForceKernel::JointCovarianceTileFunction
ManifoldEnergyForceKernel::prepareJointCovarianceTiles(
    const Eigen::MatrixXd& positions) const
{
    return [kernel = *this, points = evaluatePoints(positions)](
               Eigen::Index i, Eigen::Index j) -> Eigen::MatrixXd {
        const auto rows = static_cast<Eigen::Index>(points.size());
        if (i < 0 || j < 0 || i >= rows || j >= rows)
            throw std::out_of_range("chart covariance tile index is invalid");
        const std::span<const ChartPoint> span(points);
        return kernel.assembleJointEnergyGradientCovariance(
            span.subspan(i, 1), span.subspan(j, 1),
            kernel.chart_->anchor().size(), linalg::MpiContext::local(),
            linalg::LocalExecutor(1));
    };
}

Eigen::MatrixXd
ManifoldEnergyForceKernel::assembleJointEnergyGradientCovariance(
    std::span<const ChartPoint> left, std::span<const ChartPoint> right,
    Eigen::Index dimensions, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution) const
{
    const Eigen::Index n_left = static_cast<Eigen::Index>(left.size());
    const Eigen::Index n_right = static_cast<Eigen::Index>(right.size());
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(n_left * (dimensions + 1),
                                                   n_right * (dimensions + 1));
    visitJointEnergyGradientCovariance(
        left, right, dimensions, context, execution,
        [&](std::size_t, Eigen::Index row, Eigen::Index col, double value) {
            result(row, col) = value;
        });
    return result;
}

template <typename Entry>
void ManifoldEnergyForceKernel::visitJointEnergyGradientCovariance(
    std::span<const ChartPoint> left, std::span<const ChartPoint> right,
    Eigen::Index dimensions, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution, const Entry& entry) const
{
    const Eigen::Index n_left = static_cast<Eigen::Index>(left.size());
    const Eigen::Index n_right = static_cast<Eigen::Index>(right.size());
    const double a = 1.0 / (length_scale_ * length_scale_);
    // An affine chart has a constant Jacobian. The cached metric serves all
    // distributed observation tiles and every hyperparameter derivative;
    // each entry retains covarianceBlock's scalar contraction order.
    const std::size_t pairs = left.size() * right.size();
    const auto rank = static_cast<std::size_t>(context.rank);
    const auto ranks = static_cast<std::size_t>(context.nprocs);
    const std::size_t owned = rank < pairs ? 1 + (pairs - 1 - rank) / ranks : 0;
    const auto workers =
        std::min(owned, static_cast<std::size_t>(execution.concurrency()));
    PhaseTimers::chart_assembly_tiles.fetch_add(owned,
                                                std::memory_order_relaxed);
    execution.forEach(workers, [&](std::size_t worker) {
        Eigen::VectorXd left_delta(dimensions), right_delta(dimensions);
        for (std::size_t local = worker; local < owned; local += workers) {
            const std::size_t pair = rank + local * ranks;
            const Eigen::Index i =
                static_cast<Eigen::Index>(pair % left.size());
            const Eigen::Index j =
                static_cast<Eigen::Index>(pair / left.size());
            const auto& right_point = right[static_cast<std::size_t>(j)];
            const auto& left_point = left[static_cast<std::size_t>(i)];
            const Eigen::VectorXd delta =
                left_point.coordinates - right_point.coordinates;
            const double separation = gpr::safemath::blueNorm2(delta);
            const SeAmplitude amp =
                seAmplitude(magnitude_variance_, a, separation * separation);
            const double kernel = amp.vanished ? 0.0 : amp.kernel;
            const double s = amp.vanished ? 0.0 : amp.s;
            const auto emit = [&](Eigen::Index row, Eigen::Index col, double dl,
                                  double dr, double tangent, Eigen::Index c,
                                  Eigen::Index b) {
                if constexpr (std::is_invocable_v<Entry, std::size_t,
                                                  Eigen::Index, Eigen::Index,
                                                  double, double>) {
                    entry(worker, row, col,
                          covarianceEntry(kernel, a, s, dl, dr, tangent, c, b,
                                          Derivative::LogMagnitudeVariance),
                          covarianceEntry(kernel, a, s, dl, dr, tangent, c, b,
                                          Derivative::LogLengthScale));
                } else {
                    entry(worker, row, col,
                          covarianceEntry(kernel, a, s, dl, dr, tangent, c, b,
                                          derivative_));
                }
            };
            // One geometry pair supplies all observation channels. Scalar
            // contractions preserve the block evaluator's accumulation order.
            for (Eigen::Index channel = 0; channel < dimensions; ++channel) {
                left_delta(channel) =
                    left_point.jacobian.col(channel).dot(delta);
                right_delta(channel) =
                    right_point.jacobian.col(channel).dot(delta);
            }
            emit(i, j, 0.0, 0.0, 0.0, -1, -1);
            for (Eigen::Index channel = 0; channel < dimensions; ++channel) {
                emit((channel + 1) * n_left + i, j, left_delta(channel), 0.0,
                     0.0, channel, -1);
                emit(i, (channel + 1) * n_right + j, 0.0, right_delta(channel),
                     0.0, -1, channel);
            }
            for (Eigen::Index b = 0; b < dimensions; ++b)
                for (Eigen::Index c = 0; c < dimensions; ++c)
                    emit((c + 1) * n_left + i, (b + 1) * n_right + j,
                         left_delta(c), right_delta(b),
                         affine_metric_.size() > 0
                             ? affine_metric_(c, b)
                             : left_point.jacobian.col(c).dot(
                                   right_point.jacobian.col(b)),
                         c, b);
        }
    });
}

double ManifoldEnergyForceKernel::contractJointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, const Eigen::MatrixXd& weight,
    const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution) const
{
    std::array<Eigen::MatrixXd, 2> pair_terms{
        Eigen::MatrixXd::Zero(left_positions.rows(), right_positions.rows()),
        Eigen::MatrixXd::Zero(left_positions.rows(), right_positions.rows())};
    linalg::assembleCollectively(context, pair_terms, [&] {
        const Eigen::Index dimensions = chart_->anchor().size();
        if (weight.rows() != left_positions.rows() * (dimensions + 1) ||
            weight.cols() != right_positions.rows() * (dimensions + 1) ||
            !weight.allFinite())
            throw std::invalid_argument("invalid joint covariance weight");
        if (left_positions.rows() == 0 || right_positions.rows() == 0) return;
        const auto left = evaluatePoints(left_positions);
        const auto right = evaluatePoints(right_positions);
        const Eigen::Index n_left = left_positions.rows();
        const Eigen::Index n_right = right_positions.rows();
        visitJointEnergyGradientCovariance(
            left, right, dimensions, context, execution,
            [&](std::size_t, Eigen::Index row, Eigen::Index col, double value) {
                const Eigen::Index i = row % n_left;
                const Eigen::Index j = col % n_right;
                linalg::CompensatedSum partial{pair_terms[0](i, j),
                                               pair_terms[1](i, j)};
                partial.add(weight(row, col) * value);
                pair_terms[0](i, j) = partial.sum;
                pair_terms[1](i, j) = partial.corr;
            });
    });
    linalg::CompensatedSum total;
    for (Eigen::Index j = 0; j < pair_terms[0].cols(); ++j)
        for (Eigen::Index i = 0; i < pair_terms[0].rows(); ++i) {
            total.add(pair_terms[0](i, j));
            total.add(pair_terms[1](i, j));
        }
    return total.value();
}

ManifoldEnergyForceKernel::JointContraction
ManifoldEnergyForceKernel::prepareJointContraction(
    const Eigen::MatrixXd& positions, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution) const
{
    std::vector<ChartPoint> points;
    std::array<Eigen::MatrixXd, 0> no_tensors;
    linalg::assembleCollectively(context, no_tensors,
                                 [&] { points = evaluatePoints(positions); });
    return [kernel = *this, points = std::move(points), context, execution](
               Eigen::Index first, const Eigen::MatrixXd& weight,
               Derivative derivative) {
        const Eigen::Index dimensions = kernel.chart_->anchor().size();
        const Eigen::Index channels = dimensions + 1;
        const Eigen::Index rows = static_cast<Eigen::Index>(points.size());
        std::array<Eigen::MatrixXd, 2> pair_terms;
        linalg::assembleCollectively(context, pair_terms, [&] {
            if (first < 0 || first > rows || weight.rows() % channels != 0 ||
                weight.rows() / channels > rows - first ||
                weight.cols() != rows * channels || !weight.allFinite())
                throw std::invalid_argument(
                    "invalid prepared covariance weight");
            const auto count =
                static_cast<std::size_t>(weight.rows() / channels);
            const Eigen::Index n_left = static_cast<Eigen::Index>(count);
            for (auto& terms: pair_terms)
                terms = Eigen::MatrixXd::Zero(n_left, rows);
            if (n_left == 0 || rows == 0) return;
            const std::span<const ChartPoint> all(points);
            auto selected = kernel;
            selected.setDerivative(derivative);
            selected.visitJointEnergyGradientCovariance(
                all.subspan(static_cast<std::size_t>(first), count), all,
                dimensions, context, execution,
                [&](std::size_t, Eigen::Index row, Eigen::Index col,
                    double value) {
                    const Eigen::Index i = row % n_left;
                    const Eigen::Index j = col % rows;
                    linalg::CompensatedSum partial{pair_terms[0](i, j),
                                                   pair_terms[1](i, j)};
                    partial.add(weight(row, col) * value);
                    pair_terms[0](i, j) = partial.sum;
                    pair_terms[1](i, j) = partial.corr;
                });
        });
        linalg::CompensatedSum total;
        for (Eigen::Index j = 0; j < pair_terms[0].cols(); ++j)
            for (Eigen::Index i = 0; i < pair_terms[0].rows(); ++i) {
                total.add(pair_terms[0](i, j));
                total.add(pair_terms[1](i, j));
            }
        return total.value();
    };
}

Eigen::Vector2d
ManifoldEnergyForceKernel::contractJointLogHyperparameterDerivatives(
    const Eigen::MatrixXd& positions, const JointWeightRows& weight_rows,
    const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution) const
{
    Eigen::MatrixXd contributions;
    std::array<Eigen::MatrixXd, 0> no_tensors;
    linalg::assembleCollectively(context, no_tensors, [&] {
        if (!weight_rows || context.nprocs <= 0 || context.rank < 0 ||
            context.rank >= context.nprocs)
            throw std::invalid_argument("invalid joint contraction ownership");
        const auto points = evaluatePoints(positions);
        const std::span<const ChartPoint> all(points);
        const auto local = linalg::MpiContext::local();
        const linalg::LocalExecutor serial(1);
        const Eigen::Index rows = positions.rows();
        const Eigen::Index channels = positions.cols() + 1;
        contributions = Eigen::MatrixXd::Zero(rows, 4);
        const Eigen::Index first_owned = rows * context.rank / context.nprocs;
        const Eigen::Index end_owned =
            rows * (context.rank + 1) / context.nprocs;
        constexpr Eigen::Index batch_rows = 16;
        for (Eigen::Index first = first_owned; first < end_owned;
             first += batch_rows) {
            const Eigen::Index count = std::min(batch_rows, end_owned - first);
            const Eigen::MatrixXd weight = weight_rows(first, count);
            if (weight.rows() != count * channels ||
                weight.cols() != rows * channels || !weight.allFinite())
                throw std::invalid_argument("invalid joint contraction rows");
            // Each geometry owns its complete column traversal. Neither rank
            // nor thread partitioning changes the order of its products.
            execution.forEach(
                static_cast<std::size_t>(count), [&](std::size_t offset) {
                    const auto row = static_cast<Eigen::Index>(offset);
                    CompensatedSum magnitude, length;
                    visitJointEnergyGradientCovariance(
                        all.subspan(static_cast<std::size_t>(first + row), 1),
                        all, positions.cols(), local, serial,
                        [&](std::size_t, Eigen::Index channel, Eigen::Index col,
                            double dm, double dl) {
                            const double w = weight(channel * count + row, col);
                            magnitude.add(w * dm);
                            length.add(w * dl);
                        });
                    contributions.row(first + row) << magnitude.sum,
                        magnitude.correction, length.sum, length.correction;
                });
        }
    });
    // One rank contributes to each row. Preserve the compensation through
    // communication, then combine rows in their common geometry order.
    linalg::replicate_owned_values(contributions.data(), contributions.size(),
                                   context);
    Eigen::Vector2d result;
    for (Eigen::Index parameter = 0; parameter < 2; ++parameter) {
        CompensatedSum total;
        for (Eigen::Index row = 0; row < contributions.rows(); ++row) {
            total.add(contributions(row, 2 * parameter));
            total.add(contributions(row, 2 * parameter + 1));
        }
        result(parameter) = total.sum + total.correction;
    }
    return result;
}

Eigen::Vector2d
ManifoldEnergyForceKernel::contractJointLogHyperparameterDerivatives(
    const Eigen::MatrixXd& positions, const JointWeightRows& left_factors,
    const JointWeightRows& right_factors, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution) const
{
    struct ProjectedFactor {
        Eigen::VectorXd energy;
        Eigen::MatrixXd gradient;
    };
    Eigen::MatrixXd contributions;
    std::array<Eigen::MatrixXd, 0> no_tensors;
    linalg::assembleCollectively(context, no_tensors, [&] {
        if (affine_metric_.size() == 0)
            throw std::invalid_argument(
                "factored contraction requires an affine chart");
        if (!left_factors || !right_factors || context.nprocs <= 0 ||
            context.rank < 0 || context.rank >= context.nprocs)
            throw std::invalid_argument(
                "invalid factored contraction ownership");
        const auto points = evaluatePoints(positions);
        const Eigen::Index rows = positions.rows();
        const Eigen::Index dimensions = positions.cols();
        const Eigen::Index first_owned = rows * context.rank / context.nprocs;
        const Eigen::Index end_owned =
            rows * (context.rank + 1) / context.nprocs;
        const Eigen::Index owned = end_owned - first_owned;
        contributions = Eigen::MatrixXd::Zero(rows, 4);
        if (!owned) return;
        Eigen::Index factor_columns = -1;
        const auto project = [&](const JointWeightRows& factors,
                                 Eigen::Index row) {
            const Eigen::MatrixXd factor = factors(row, 1);
            if (factor.rows() != dimensions + 1 ||
                (factor_columns >= 0 && factor.cols() != factor_columns) ||
                !factor.allFinite())
                throw std::invalid_argument("invalid joint weight factor rows");
            factor_columns = factor.cols();
            ProjectedFactor result;
            result.energy = factor.row(0).transpose();
            result.gradient.noalias() =
                points[static_cast<std::size_t>(row)].jacobian *
                factor.bottomRows(dimensions);
            return result;
        };
        std::vector<ProjectedFactor> left;
        left.reserve(static_cast<std::size_t>(owned));
        for (Eigen::Index row = first_owned; row < end_owned; ++row)
            left.push_back(project(left_factors, row));
        std::vector<std::array<CompensatedSum, 2>> sums(
            static_cast<std::size_t>(owned));
        const double a = 1.0 / (length_scale_ * length_scale_);
        constexpr Eigen::Index batch_rows = 16;
        PhaseTimers::chart_assembly_tiles.fetch_add(
            static_cast<std::size_t>(owned * rows), std::memory_order_relaxed);
        for (Eigen::Index first = 0; first < rows; first += batch_rows) {
            const Eigen::Index count = std::min(batch_rows, rows - first);
            std::vector<ProjectedFactor> right;
            right.reserve(static_cast<std::size_t>(count));
            for (Eigen::Index row = first; row < first + count; ++row)
                right.push_back(project(right_factors, row));
            execution.forEach(
                static_cast<std::size_t>(owned), [&](std::size_t offset) {
                    const Eigen::Index i =
                        first_owned + static_cast<Eigen::Index>(offset);
                    const auto& l = left[offset];
                    auto& magnitude = sums[offset][0];
                    auto& length = sums[offset][1];
                    Eigen::VectorXd p(factor_columns), z(factor_columns);
                    for (Eigen::Index row = 0; row < count; ++row) {
                        const Eigen::Index j = first + row;
                        const auto& r = right[static_cast<std::size_t>(row)];
                        const Eigen::VectorXd delta =
                            points[static_cast<std::size_t>(i)].coordinates -
                            points[static_cast<std::size_t>(j)].coordinates;
                        const double separation =
                            gpr::safemath::blueNorm2(delta);
                        const SeAmplitude amp = seAmplitude(
                            magnitude_variance_, a, separation * separation);
                        const double kernel = amp.vanished ? 0.0 : amp.kernel;
                        const double s = amp.vanished ? 0.0 : amp.s;
                        p.noalias() = l.gradient.transpose() * delta;
                        z.noalias() = r.gradient.transpose() * delta;
                        const auto ee =
                            compensatedProductSum(l.energy, r.energy);
                        const auto eg = compensatedProductSum(l.energy, z);
                        const auto ge = compensatedProductSum(p, r.energy);
                        const auto gg =
                            compensatedProductSum(l.gradient, r.gradient);
                        const auto outer = compensatedProductSum(p, z);
                        const auto add = [](CompensatedSum& target,
                                            const CompensatedSum& value,
                                            const auto& scale) {
                            target.add(scale(value.sum));
                            target.add(scale(value.correction));
                        };
                        // The factor contraction keeps each differential block:
                        // EE, EG, GE, the chart metric and the directional
                        // product. Scaling from the weight inward avoids
                        // forming a^2 first.
                        add(magnitude, ee,
                            [&](double x) { return kernel * x; });
                        add(magnitude, eg,
                            [&](double x) { return kernel * (a * x); });
                        add(magnitude, ge,
                            [&](double x) { return -kernel * (a * x); });
                        add(magnitude, gg,
                            [&](double x) { return kernel * (a * x); });
                        add(magnitude, outer,
                            [&](double x) { return -kernel * (a * (a * x)); });
                        add(length, ee,
                            [&](double x) { return kernel * (s * x); });
                        add(length, eg, [&](double x) {
                            return kernel * (a * ((s - 2.0) * x));
                        });
                        add(length, ge, [&](double x) {
                            return -kernel * (a * ((s - 2.0) * x));
                        });
                        add(length, gg, [&](double x) {
                            return kernel * (a * ((s - 2.0) * x));
                        });
                        add(length, outer, [&](double x) {
                            return -kernel * (a * (a * ((s - 4.0) * x)));
                        });
                    }
                });
        }
        for (Eigen::Index offset = 0; offset < owned; ++offset) {
            const auto& sum = sums[static_cast<std::size_t>(offset)];
            contributions.row(first_owned + offset) << sum[0].sum,
                sum[0].correction, sum[1].sum, sum[1].correction;
        }
    });
    linalg::replicate_owned_values(contributions.data(), contributions.size(),
                                   context);
    Eigen::Vector2d result;
    for (Eigen::Index parameter = 0; parameter < 2; ++parameter) {
        CompensatedSum total;
        for (Eigen::Index row = 0; row < contributions.rows(); ++row) {
            total.add(contributions(row, 2 * parameter));
            total.add(contributions(row, 2 * parameter + 1));
        }
        result(parameter) = total.sum + total.correction;
    }
    return result;
}

Eigen::MatrixXd ManifoldEnergyForceKernel::jointEnergyForceCovariance(
    const Eigen::MatrixXd& positions) const
{
    Eigen::MatrixXd result = jointEnergyGradientCovariance(positions);
    const Eigen::Index n = positions.rows();
    const Eigen::Index energy_channels = n;
    if (result.rows() > energy_channels) {
        result.block(energy_channels, 0, result.rows() - energy_channels,
                     result.cols()) *= -1.0;
        result.block(0, energy_channels, result.rows(),
                     result.cols() - energy_channels) *= -1.0;
    }
    return result;
}

}  // namespace gpr
