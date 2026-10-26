// SPDX-License-Identifier: MIT
#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpr::quantum {

struct DerivativeObservation {
    Eigen::VectorXd point;
    std::vector<unsigned char> orders;
};

struct DerivativePrediction {
    double mean{};
    double variance{};
};

struct DerivativeJetPrediction {
    double energy{};
    Eigen::VectorXd gradient;
    Eigen::MatrixXd hessian;
};

inline double squaredExponentialDerivativeCovariance(
    const DerivativeObservation& left, const DerivativeObservation& right,
    const Eigen::VectorXd& lengthScales, double signalVariance)
{
    const Eigen::Index dimensions = lengthScales.size();
    if (dimensions == 0 || left.point.size() != dimensions ||
        right.point.size() != dimensions ||
        left.orders.size() != static_cast<std::size_t>(dimensions) ||
        right.orders.size() != static_cast<std::size_t>(dimensions) ||
        !left.point.allFinite() || !right.point.allFinite() ||
        !lengthScales.allFinite() || (lengthScales.array() <= 0.0).any() ||
        !(signalVariance > 0.0) || !std::isfinite(signalVariance)) {
        throw std::invalid_argument(
            "Finite derivative observations and positive SE parameters "
            "required");
    }
    for (Eigen::Index dimension = 0; dimension < dimensions; ++dimension) {
        if (left.orders[dimension] > 2 || right.orders[dimension] > 2) {
            throw std::invalid_argument(
                "Energy, gradient and Hessian observations are supported");
        }
    }

    const Eigen::VectorXd delta = left.point - right.point;
    double exponent = 0.0;
    double derivative = 1.0;
    unsigned int rightOrder = 0;
    for (Eigen::Index dimension = 0; dimension < dimensions; ++dimension) {
        const double inverseLengthSquared =
            1.0 / (lengthScales[dimension] * lengthScales[dimension]);
        const double scaledDelta = delta[dimension] * inverseLengthSquared;
        exponent += delta[dimension] * scaledDelta;
        const unsigned int totalOrder =
            static_cast<unsigned int>(left.orders[dimension]) +
            static_cast<unsigned int>(right.orders[dimension]);
        rightOrder += right.orders[dimension];

        const double first = -scaledDelta;
        double previous = 1.0;
        double current = first;
        if (totalOrder == 1) {
            derivative *= current;
        } else if (totalOrder > 1) {
            for (unsigned int order = 1; order < totalOrder; ++order) {
                const double next =
                    first * current - static_cast<double>(order) *
                                          inverseLengthSquared * previous;
                previous = current;
                current = next;
            }
            derivative *= current;
        }
    }
    if ((rightOrder & 1U) != 0U) derivative = -derivative;
    return signalVariance * std::exp(-0.5 * exponent) * derivative;
}

class DenseDerivativeGaussianProcess {
public:
    DenseDerivativeGaussianProcess(Eigen::VectorXd lengthScales,
                                   double signalVariance)
        : lengthScales_(std::move(lengthScales)),
          signalVariance_(signalVariance)
    {
        if (lengthScales_.size() == 0 || !lengthScales_.allFinite() ||
            (lengthScales_.array() <= 0.0).any() || !(signalVariance_ > 0.0) ||
            !std::isfinite(signalVariance_)) {
            throw std::invalid_argument(
                "Finite positive kernel parameters required");
        }
    }

    void fit(const std::vector<DerivativeObservation>& observations,
             const Eigen::VectorXd& values,
             const Eigen::VectorXd& noiseVariances)
    {
        if (observations.empty() ||
            values.size() != static_cast<Eigen::Index>(observations.size()) ||
            noiseVariances.size() != values.size() || !values.allFinite() ||
            !noiseVariances.allFinite() ||
            (noiseVariances.array() < 0.0).any()) {
            throw std::invalid_argument(
                "Matching finite observations and nonnegative noise variances "
                "required");
        }
        Eigen::MatrixXd covariance(values.size(), values.size());
        for (Eigen::Index row = 0; row < values.size(); ++row) {
            for (Eigen::Index column = 0; column <= row; ++column) {
                const double entry = squaredExponentialDerivativeCovariance(
                    observations[static_cast<std::size_t>(row)],
                    observations[static_cast<std::size_t>(column)],
                    lengthScales_, signalVariance_);
                covariance(row, column) = entry;
                covariance(column, row) = entry;
            }
        }
        covariance.diagonal() += noiseVariances;
        Eigen::LLT<Eigen::MatrixXd> factor(covariance);
        if (factor.info() != Eigen::Success) {
            throw std::runtime_error(
                "Derivative GP covariance factorization failed");
        }
        observations_ = observations;
        factor_ = std::move(factor);
        alpha_ = factor_.solve(values);
        if (factor_.info() != Eigen::Success || !alpha_.allFinite()) {
            observations_.clear();
            alpha_.resize(0);
            throw std::runtime_error("Derivative GP covariance solve failed");
        }
        const double logDeterminant =
            2.0 *
            factor_.matrixL().toDenseMatrix().diagonal().array().log().sum();
        logMarginalLikelihood_ = -0.5 * values.dot(alpha_) -
                                 0.5 * logDeterminant -
                                 0.5 * static_cast<double>(values.size()) *
                                     std::log(2.0 * std::acos(-1.0));
        if (!std::isfinite(logMarginalLikelihood_)) {
            observations_.clear();
            alpha_.resize(0);
            throw std::runtime_error(
                "Derivative GP marginal likelihood is nonfinite");
        }
    }

    [[nodiscard]] DerivativePrediction predict(
        const DerivativeObservation& query) const
    {
        if (observations_.empty() ||
            alpha_.size() != static_cast<Eigen::Index>(observations_.size())) {
            throw std::logic_error(
                "Derivative GP must be fitted before prediction");
        }
        Eigen::VectorXd cross(alpha_.size());
        for (Eigen::Index row = 0; row < alpha_.size(); ++row) {
            cross[row] = squaredExponentialDerivativeCovariance(
                query, observations_[static_cast<std::size_t>(row)],
                lengthScales_, signalVariance_);
        }
        const Eigen::VectorXd solved = factor_.solve(cross);
        if (factor_.info() != Eigen::Success || !solved.allFinite()) {
            throw std::runtime_error("Derivative GP posterior solve failed");
        }
        const double prior = squaredExponentialDerivativeCovariance(
            query, query, lengthScales_, signalVariance_);
        const double posteriorVariance = prior - cross.dot(solved);
        const double tolerance = 256.0 *
                                 std::numeric_limits<double>::epsilon() *
                                 std::max(1.0, std::abs(prior));
        if (!std::isfinite(posteriorVariance) ||
            posteriorVariance < -tolerance) {
            throw std::runtime_error(
                "Derivative GP posterior variance is negative");
        }
        return {cross.dot(alpha_), std::max(0.0, posteriorVariance)};
    }

    [[nodiscard]] DerivativeJetPrediction predictJet(
        const Eigen::VectorXd& point) const
    {
        if (observations_.empty() || point.size() != lengthScales_.size() ||
            !point.allFinite()) {
            throw std::invalid_argument(
                "Fitted derivative GP and finite compatible query required");
        }
        const Eigen::Index dimensions = point.size();
        std::vector<DerivativeObservation> queries;
        queries.reserve(static_cast<std::size_t>(
            1 + dimensions + dimensions * (dimensions + 1) / 2));
        const std::vector<unsigned char> energyOrders(
            static_cast<std::size_t>(dimensions), 0);
        queries.push_back({point, energyOrders});
        for (Eigen::Index axis = 0; axis < dimensions; ++axis) {
            auto orders = energyOrders;
            orders[static_cast<std::size_t>(axis)] = 1;
            queries.push_back({point, std::move(orders)});
        }
        std::vector<std::pair<Eigen::Index, Eigen::Index>> hessianAxes;
        hessianAxes.reserve(
            static_cast<std::size_t>(dimensions * (dimensions + 1) / 2));
        for (Eigen::Index row = 0; row < dimensions; ++row) {
            for (Eigen::Index column = row; column < dimensions; ++column) {
                auto orders = energyOrders;
                ++orders[static_cast<std::size_t>(row)];
                ++orders[static_cast<std::size_t>(column)];
                queries.push_back({point, std::move(orders)});
                hessianAxes.emplace_back(row, column);
            }
        }

        Eigen::MatrixXd cross(static_cast<Eigen::Index>(observations_.size()),
                              static_cast<Eigen::Index>(queries.size()));
        for (Eigen::Index row = 0; row < cross.rows(); ++row) {
            for (Eigen::Index column = 0; column < cross.cols(); ++column) {
                cross(row, column) = squaredExponentialDerivativeCovariance(
                    queries[static_cast<std::size_t>(column)],
                    observations_[static_cast<std::size_t>(row)], lengthScales_,
                    signalVariance_);
            }
        }
        const Eigen::VectorXd means = cross.transpose() * alpha_;
        if (!means.allFinite()) {
            throw std::runtime_error(
                "Derivative GP jet posterior is nonfinite");
        }
        DerivativeJetPrediction result;
        result.energy = means[0];
        result.gradient = means.segment(1, dimensions);
        result.hessian = Eigen::MatrixXd::Zero(dimensions, dimensions);
        const Eigen::Index hessianStart = 1 + dimensions;
        for (std::size_t index = 0; index < hessianAxes.size(); ++index) {
            const auto [row, column] = hessianAxes[index];
            const double value =
                means[hessianStart + static_cast<Eigen::Index>(index)];
            result.hessian(row, column) = value;
            result.hessian(column, row) = value;
        }
        return result;
    }

    [[nodiscard]] std::size_t observationCount() const noexcept
    {
        return observations_.size();
    }

    [[nodiscard]] double logMarginalLikelihood() const noexcept
    {
        return logMarginalLikelihood_;
    }

private:
    Eigen::VectorXd lengthScales_;
    double signalVariance_{};
    std::vector<DerivativeObservation> observations_;
    Eigen::LLT<Eigen::MatrixXd> factor_;
    Eigen::VectorXd alpha_;
    double logMarginalLikelihood_ = -std::numeric_limits<double>::infinity();
};

}  // namespace gpr::quantum
