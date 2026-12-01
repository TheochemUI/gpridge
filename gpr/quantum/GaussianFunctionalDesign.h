// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gpr::quantum::functionaldesign {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
struct Measurement {
    std::vector<Eigen::Index> channels;
    Matrix noise;
    double cost = 1;
};
struct Score {
    double priorVariance = 0;
    double posteriorVariance = 0;
    double varianceReduction = 0;
    double informationGain = 0;
    double reductionPerCost = 0;
};
struct Covariance {
    Matrix matrix;
    double tolerance = 0;
};
inline Covariance checkedCovariance(const Matrix &input,
                                    double inheritedRoundoff = 0)
{
    if (input.rows() == 0 || input.rows() != input.cols() ||
        !input.allFinite() || !std::isfinite(inheritedRoundoff) ||
        inheritedRoundoff < 0)
        throw std::invalid_argument(
            "Finite nonempty square Gaussian covariance required");
    Covariance result;
    const double scale = input.cwiseAbs().maxCoeff();
    result.tolerance =
        inheritedRoundoff +
        128 * std::numeric_limits<double>::epsilon() * input.rows() * scale;
    if (!std::isfinite(result.tolerance))
        throw std::overflow_error(
            "Gaussian covariance roundoff exceeds output range");
    if ((input - input.transpose()).cwiseAbs().maxCoeff() > result.tolerance)
        throw std::invalid_argument("Symmetric Gaussian covariance required");
    result.matrix = .5 * input + .5 * input.transpose();
    Eigen::SelfAdjointEigenSolver<Matrix> solver(result.matrix,
                                                 Eigen::EigenvaluesOnly);
    if (solver.info() != Eigen::Success ||
        solver.eigenvalues().minCoeff() < -result.tolerance)
        throw std::invalid_argument(
            "Positive semidefinite Gaussian covariance required");
    return result;
}
inline double functionalVariance(const Covariance &covariance,
                                 const Vector &weights)
{
    if (weights.size() != covariance.matrix.rows() || !weights.allFinite())
        throw std::invalid_argument(
            "Finite matching Gaussian functional weights required");
    const long double value = weights.cast<long double>().dot(
        covariance.matrix.cast<long double>() * weights.cast<long double>());
    const double error = covariance.tolerance * weights.squaredNorm();
    if (!std::isfinite(value) || value < -error)
        throw std::runtime_error("Gaussian functional variance is unresolved");
    const double result = static_cast<double>(std::max(0.L, value));
    if (!std::isfinite(result) || !std::isfinite(error))
        throw std::overflow_error(
            "Gaussian functional variance exceeds output range");
    return result;
}
inline Matrix measurementFactor(const Covariance &covariance,
                                const Measurement &measurement)
{
    const auto count = static_cast<Eigen::Index>(measurement.channels.size());
    if (count == 0 || measurement.noise.rows() != count ||
        measurement.noise.cols() != count || !std::isfinite(measurement.cost) ||
        !(measurement.cost > 0))
        throw std::invalid_argument(
            "Matching nonempty Gaussian measurement and positive cost "
            "required");
    const auto noise = checkedCovariance(measurement.noise);
    Matrix marginal = noise.matrix;
    Matrix cross(count, covariance.matrix.rows());
    std::vector<bool> seen(covariance.matrix.rows(), false);
    for (Eigen::Index i = 0; i < count; ++i) {
        const auto channel = measurement.channels[i];
        if (channel < 0 || channel >= covariance.matrix.rows() || seen[channel])
            throw std::invalid_argument(
                "Distinct in-range Gaussian measurement channels required");
        seen[channel] = true;
        cross.row(i) = covariance.matrix.row(channel);
    }
    for (Eigen::Index i = 0; i < count; ++i)
        for (Eigen::Index j = 0; j < count; ++j)
            marginal(i, j) += covariance.matrix(measurement.channels[i],
                                                measurement.channels[j]);
    if (!marginal.allFinite())
        throw std::overflow_error(
            "Gaussian measurement covariance exceeds output range");
    std::vector<Eigen::Index> support;
    for (Eigen::Index i = 0; i < count; ++i) {
        if (marginal(i, i) > 0)
            support.push_back(i);
        else if (marginal(i, i) < -(covariance.tolerance + noise.tolerance) ||
                 cross.row(i).cwiseAbs().maxCoeff() > covariance.tolerance)
            throw std::domain_error(
                "Zero-variance Gaussian measurement has unresolved cross "
                "covariance");
    }
    if (support.empty()) return Matrix(covariance.matrix.rows(), 0);
    const auto dimension = static_cast<Eigen::Index>(support.size());
    Matrix correlation(dimension, dimension),
        scaledCross(dimension, cross.cols());
    for (Eigen::Index i = 0; i < dimension; ++i) {
        const double scale = std::sqrt(marginal(support[i], support[i]));
        scaledCross.row(i) = cross.row(support[i]) / scale;
        for (Eigen::Index j = 0; j < dimension; ++j)
            correlation(i, j) = (marginal(support[i], support[j]) / scale) /
                                std::sqrt(marginal(support[j], support[j]));
    }
    const auto observed = checkedCovariance(correlation);
    Eigen::LLT<Matrix> factor(observed.matrix);
    if (factor.info() == Eigen::Success &&
        factor.matrixL()
                .toDenseMatrix()
                .diagonal()
                .array()
                .square()
                .minCoeff() > observed.tolerance) {
        const Matrix result = factor.matrixL().solve(scaledCross);
        if (!result.allFinite())
            throw std::overflow_error(
                "Gaussian conditioning factor exceeds output range");
        return result.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Matrix> spectrum(observed.matrix);
    if (spectrum.info() != Eigen::Success)
        throw std::domain_error(
            "Gaussian measurement support eigensolve failed");
    const auto rank =
        (spectrum.eigenvalues().array() > observed.tolerance).count();
    Matrix result(covariance.matrix.rows(), rank);
    Eigen::Index column = 0;
    for (Eigen::Index j = 0; j < dimension; ++j)
        if (spectrum.eigenvalues()[j] > observed.tolerance)
            result.col(column++) = scaledCross.transpose() *
                                   spectrum.eigenvectors().col(j) /
                                   std::sqrt(spectrum.eigenvalues()[j]);
    if (!result.allFinite())
        throw std::overflow_error(
            "Gaussian conditioning factor exceeds output range");
    return result;
}
inline Score scoreFactor(const Covariance &covariance, const Vector &weights,
                         const Matrix &factor, double cost)
{
    Score result;
    result.priorVariance = functionalVariance(covariance, weights);
    if (factor.rows() != weights.size() || !factor.allFinite() ||
        !std::isfinite(cost) || !(cost > 0))
        throw std::invalid_argument(
            "Finite matching Gaussian conditioning factor and positive cost "
            "required");
    const auto projection =
        (factor.cast<long double>().transpose() * weights.cast<long double>())
            .eval();
    const long double reduction = projection.squaredNorm();
    const double roundoff = covariance.tolerance * weights.squaredNorm() +
                            128 * std::numeric_limits<double>::epsilon() *
                                (result.priorVariance + double(reduction));
    if (!std::isfinite(reduction) || !std::isfinite(roundoff) ||
        reduction > static_cast<long double>(result.priorVariance) + roundoff)
        throw std::runtime_error(
            "Gaussian measurement violates the functional Schur bound");
    result.varianceReduction =
        std::min(result.priorVariance, double(reduction));
    result.posteriorVariance = result.priorVariance - result.varianceReduction;
    result.reductionPerCost = result.varianceReduction / cost;
    if (!std::isfinite(result.reductionPerCost))
        throw std::overflow_error(
            "Gaussian measurement score exceeds output range");
    if (result.priorVariance > 0) {
        const double fraction = result.varianceReduction / result.priorVariance;
        result.informationGain = fraction == 1
                                     ? std::numeric_limits<double>::infinity()
                                     : -.5 * std::log1p(-fraction);
    }
    return result;
}
// Scores condition a fixed GP posterior for a linear band functional.
// Refitting hyperparameters requires recomputing the covariance and scores.
// This covariance describes model uncertainty; nuclear fluctuations are
// separate.
inline std::vector<Score> scoreMeasurements(
    const Matrix &covariance, const Vector &weights,
    const std::vector<Measurement> &measurements)
{
    const auto checked = checkedCovariance(covariance);
    (void)functionalVariance(checked, weights);
    std::vector<Score> result;
    result.reserve(measurements.size());
    for (const auto &measurement: measurements)
        result.push_back(scoreFactor(checked, weights,
                                     measurementFactor(checked, measurement),
                                     measurement.cost));
    return result;
}
struct BatchSelection {
    std::vector<std::size_t> measurements;
    std::vector<Score> scores;
    Matrix conditionalCovariance;
    double covarianceRoundoffTolerance = 0;
};

// Gaussian conditional covariance is independent of the observed values.
// Independent measurement noises therefore permit selection of a parallel
// batch using successive Schur updates at fixed kernel parameters.
inline BatchSelection greedyMeasurements(
    const Matrix &covariance, const Vector &weights,
    const std::vector<Measurement> &measurements, std::size_t budget)
{
    if (budget > measurements.size())
        throw std::invalid_argument(
            "Measurement budget exceeds the candidate count");
    auto current = checkedCovariance(covariance);
    (void)functionalVariance(current, weights);
    BatchSelection result;
    std::vector<bool> selected(measurements.size(), false);
    const auto absoluteWeights = weights.cast<long double>().cwiseAbs().eval();
    long double functionalWork = absoluteWeights.dot(
        current.matrix.cast<long double>().cwiseAbs() * absoluteWeights);
    Eigen::Index maximumFactorColumns = 0;
    for (std::size_t step = 0; step < budget; ++step) {
        const long double functionalRoundoff =
            128 * std::numeric_limits<double>::epsilon() *
            (current.matrix.rows() + maximumFactorColumns) * functionalWork;
        if (functionalVariance(current, weights) <= functionalRoundoff) break;
        std::size_t chosen = measurements.size();
        Score best;
        Matrix chosenFactor;
        for (std::size_t j = 0; j < measurements.size(); ++j)
            if (!selected[j]) {
                const Matrix factor =
                    measurementFactor(current, measurements[j]);
                const auto score =
                    scoreFactor(current, weights, factor, measurements[j].cost);
                if (chosen == measurements.size() ||
                    score.reductionPerCost > best.reductionPerCost) {
                    chosen = j;
                    best = score;
                    chosenFactor = factor;
                }
            }
        if (best.varianceReduction == 0) break;
        selected[chosen] = true;
        result.measurements.push_back(chosen);
        result.scores.push_back(best);
        const auto absoluteProjection =
            (chosenFactor.cast<long double>().cwiseAbs().transpose() *
             absoluteWeights)
                .eval();
        functionalWork += absoluteProjection.squaredNorm();
        maximumFactorColumns =
            std::max(maximumFactorColumns, chosenFactor.cols());
        const Matrix correction = chosenFactor * chosenFactor.transpose();
        const Matrix absoluteProduct =
            chosenFactor.cwiseAbs() * chosenFactor.cwiseAbs().transpose();
        const double rounding =
            128 * std::numeric_limits<double>::epsilon() *
            current.matrix.rows() *
            (current.matrix.cwiseAbs().maxCoeff() +
             std::max<Eigen::Index>(1, chosenFactor.cols()) *
                 absoluteProduct.maxCoeff());
        current = checkedCovariance(current.matrix - correction,
                                    current.tolerance + rounding);
    }
    result.conditionalCovariance = std::move(current.matrix);
    result.covarianceRoundoffTolerance = current.tolerance;
    return result;
}
}  // namespace gpr::quantum::functionaldesign
