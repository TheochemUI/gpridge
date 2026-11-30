// SPDX-License-Identifier: MIT
#include <Eigen/LU>
#include <iostream>

#include "gpr/quantum/GaussianFunctionalDesign.h"

namespace functionaldesigntest {
using namespace gpr::quantum::functionaldesign;
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}
Matrix prior()
{
    const Vector direction = Vector::LinSpaced(6, .1, .6);
    return Matrix::Identity(6, 6) + direction * direction.transpose();
}
Vector weights()
{
    Vector result(6);
    result[0] = 1;
    result[1] = -.25;
    result[2] = .4;
    result[3] = 0;
    result[4] = .75;
    result[5] = -.15;
    return result;
}
std::vector<Measurement> measurements()
{
    std::vector<Measurement> result(3);
    result[0].channels.push_back(0);
    result[0].channels.push_back(2);
    result[0].noise = Matrix::Zero(2, 2);
    result[0].noise(0, 0) = .03;
    result[0].noise(1, 1) = .07;
    result[0].noise(0, 1) = .005;
    result[0].noise(1, 0) = .005;
    result[0].cost = 1.4;
    result[1].channels.push_back(1);
    result[1].channels.push_back(3);
    result[1].channels.push_back(5);
    result[1].noise = .04 * Matrix::Identity(3, 3);
    result[2].channels.push_back(4);
    result[2].noise = Matrix::Constant(1, 1, .02);
    result[2].cost = .5;
    return result;
}
double oraclePosterior(const Matrix &covariance, const Vector &target,
                       const Measurement &measurement)
{
    const auto count = static_cast<Eigen::Index>(measurement.channels.size());
    Matrix joint = Matrix::Zero(count + 1, count + 1);
    joint(0, 0) = target.dot(covariance * target);
    for (Eigen::Index i = 0; i < count; ++i) {
        joint(0, i + 1) = target.dot(covariance.col(measurement.channels[i]));
        joint(i + 1, 0) = joint(0, i + 1);
        for (Eigen::Index j = 0; j < count; ++j)
            joint(i + 1, j + 1) =
                covariance(measurement.channels[i], measurement.channels[j]) +
                measurement.noise(i, j);
    }
    const Matrix precision = joint.inverse();
    return 1 / precision(0, 0);
}
void referenceChecks()
{
    const auto covariance = prior();
    const auto target = weights();
    const auto queries = measurements();
    const auto scores = scoreMeasurements(covariance, target, queries);
    double maximumError = 0;
    std::size_t expected = 0;
    std::size_t actual = 0;
    double best = -1;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const double conditional =
            oraclePosterior(covariance, target, queries[i]);
        const double error =
            std::abs(scores[i].posteriorVariance - conditional);
        maximumError = std::max(maximumError, error);
        require(error < 1e-11,
                "Functional conditioning disagrees with augmented precision "
                "inversion");
        require(std::abs(scores[i].priorVariance - 2.014525) < 1e-12,
                "Prior functional contraction differs");
        require(
            std::abs(scores[i].varianceReduction + scores[i].posteriorVariance -
                     scores[i].priorVariance) < 1e-12,
            "Functional variance does not decompose");
        require(std::abs(scores[i].informationGain -
                         .5 * std::log(scores[i].priorVariance / conditional)) <
                    1e-11,
                "Gaussian mutual information differs");
        const double expectedScore =
            (scores[i].priorVariance - conditional) / queries[i].cost;
        require(std::abs(scores[i].reductionPerCost - expectedScore) < 1e-11,
                "Measurement cost scaling differs");
        if (expectedScore > best) {
            best = expectedScore;
            expected = i;
        }
        if (scores[i].reductionPerCost > scores[actual].reductionPerCost)
            actual = i;
    }
    require(actual == expected, "Cost-normalized native query ranking differs");
    std::cout.precision(17);
    std::cout << "precision_oracle_error=" << maximumError
              << "\nselected_measurement=" << actual << '\n';
}
void scalingChecks()
{
    const auto covariance = prior();
    const auto target = weights();
    auto queries = measurements();
    const auto base = scoreMeasurements(covariance, target, queries);
    const auto scaled = scoreMeasurements(covariance, -3 * target, queries);
    for (auto &query: queries)
        query.noise *= 100;
    const auto noisy = scoreMeasurements(covariance, target, queries);
    for (std::size_t i = 0; i < base.size(); ++i) {
        require(std::abs(scaled[i].priorVariance - 9 * base[i].priorVariance) <
                    1e-11,
                "Functional prior scaling differs");
        require(std::abs(scaled[i].varianceReduction -
                         9 * base[i].varianceReduction) < 1e-11,
                "Functional information reduction scaling differs");
        require(std::abs(scaled[i].informationGain - base[i].informationGain) <
                    1e-11,
                "Mutual information depends on target units");
        require(noisy[i].varianceReduction < base[i].varianceReduction,
                "Increasing measurement noise did not reduce information");
    }
}
void conditioningChecks()
{
    const auto covariance = prior();
    const auto target = weights();
    auto queries = measurements();
    const auto joint = scoreMeasurements(covariance, target, queries);
    queries.resize(1);
    queries[0].channels.resize(1);
    queries[0].noise = Matrix::Constant(1, 1, .03);
    const auto energy = scoreMeasurements(covariance, target, queries);
    require(joint[0].varianceReduction > energy[0].varianceReduction + 1e-3,
            "Joint energy-force information was discarded");
    const auto zero = scoreMeasurements(covariance, Vector::Zero(6), queries);
    require(zero[0].priorVariance == 0 && zero[0].varianceReduction == 0 &&
                zero[0].informationGain == 0,
            "A zero band functional acquires information");
    Matrix duplicate = Matrix::Ones(2, 2);
    Vector cancellation(2);
    cancellation[0] = 1;
    cancellation[1] = -1;
    queries[0].noise(0, 0) = .01;
    const auto cancelled = scoreMeasurements(duplicate, cancellation, queries);
    require(
        cancelled[0].priorVariance == 0 && cancelled[0].varianceReduction == 0,
        "Identical signed query channels did not cancel");
}
void requireInvalid(const Matrix &covariance, const Vector &target,
                    const std::vector<Measurement> &queries)
{
    bool rejected = false;
    try {
        (void)scoreMeasurements(covariance, target, queries);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Invalid Gaussian measurement input was accepted");
}
void invalidChecks()
{
    const auto covariance = prior();
    const auto target = weights();
    const auto queries = measurements();
    requireInvalid(-covariance, target, queries);
    requireInvalid(covariance, Vector::Zero(5), queries);
    auto invalid = queries;
    invalid[0].channels[1] = invalid[0].channels[0];
    requireInvalid(covariance, target, invalid);
    invalid = queries;
    invalid[0].channels[0] = 6;
    requireInvalid(covariance, target, invalid);
    invalid = queries;
    invalid[0].noise *= -1;
    requireInvalid(covariance, target, invalid);
    invalid = queries;
    invalid[0].cost = 0;
    requireInvalid(covariance, target, invalid);
}
void greedyChecks()
{
    const auto covariance = prior();
    const auto target = weights();
    const auto candidates = measurements();
    const auto batch = greedyMeasurements(covariance, target, candidates, 2);
    require(batch.measurements.size() == 2,
            "Greedy information budget differs");
    Matrix precision = covariance.inverse();
    std::vector<bool> used(candidates.size(), false);
    for (std::size_t step = 0; step < batch.measurements.size(); ++step) {
        const Matrix conditional = precision.inverse();
        const double before = target.dot(conditional * target);
        std::size_t expected = candidates.size();
        double best = -1;
        for (std::size_t j = 0; j < candidates.size(); ++j)
            if (!used[j]) {
                const double gain =
                    (before -
                     oraclePosterior(conditional, target, candidates[j])) /
                    candidates[j].cost;
                if (std::isgreater(gain, best)) {
                    best = gain;
                    expected = j;
                }
            }
        require(batch.measurements[step] == expected,
                "Parallel selection differs from the independent sequential "
                "precision oracle");
        const auto &measurement = candidates[expected];
        const Matrix noisePrecision = measurement.noise.inverse();
        for (Eigen::Index i = 0; i < noisePrecision.rows(); ++i)
            for (Eigen::Index j = 0; j < noisePrecision.cols(); ++j)
                precision(measurement.channels[i], measurement.channels[j]) +=
                    noisePrecision(i, j);
        used[expected] = true;
    }
    const Matrix expected = precision.inverse();
    const double error = (batch.conditionalCovariance - expected).norm();
    require(error < 1e-12,
            "Parallel batch covariance differs from independent joint "
            "precision conditioning");
    require(greedyMeasurements(covariance, Vector::Zero(6), candidates, 2)
                .measurements.empty(),
            "A zero functional consumes a measurement budget");
    require(greedyMeasurements(covariance, target, candidates, 0)
                .measurements.empty(),
            "A zero measurement budget is not empty");
    bool rejected = false;
    try {
        (void)greedyMeasurements(covariance, target, candidates,
                                 candidates.size() + 1);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Excessive greedy measurement budget was accepted");
    std::cout << "parallel_precision_covariance_error=" << error << std::endl;
}
}  // namespace functionaldesigntest
int main()
{
    try {
        functionaldesigntest::referenceChecks();
        functionaldesigntest::scalingChecks();
        functionaldesigntest::conditioningChecks();
        functionaldesigntest::invalidChecks();
        functionaldesigntest::greedyChecks();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
