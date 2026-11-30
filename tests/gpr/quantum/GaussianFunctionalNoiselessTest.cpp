// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GaussianFunctionalDesign.h"
using namespace gpr::quantum::functionaldesign;
int main()
{
    try {
        std::vector<Measurement> singular(2);
        singular[0].channels.push_back(0);
        singular[0].channels.push_back(1);
        singular[0].noise = Matrix::Zero(2, 2);
        singular[1].channels.push_back(0);
        singular[1].noise = Matrix::Zero(1, 1);
        const auto observed = greedyMeasurements(Matrix::Ones(2, 2),
                                                 Vector::Ones(2), singular, 2);
        if (observed.measurements.size() != 1 ||
            observed.conditionalCovariance.norm() >= 1e-12 ||
            observed.scores.front().posteriorVariance >= 1e-12)
            throw std::runtime_error(
                "A noiseless observation of a singular Gaussian must resolve "
                "its entire functional");
        std::vector<Measurement> redundant(3);
        for (Eigen::Index j = 0; j < 3; ++j) {
            redundant[j].channels.push_back(j == 2 ? 1 : 0);
            redundant[j].noise = Matrix::Zero(1, 1);
        }
        Vector target(3);
        target[0] = 1;
        target[1] = 1;
        target[2] = 0;
        const auto independent =
            greedyMeasurements(Matrix::Identity(3, 3), target, redundant, 3);
        Matrix remaining = Matrix::Zero(3, 3);
        remaining(2, 2) = 1;
        if (independent.measurements.size() != 2 ||
            independent.measurements[0] != 0 ||
            independent.measurements[1] != 2 ||
            (independent.conditionalCovariance - remaining).norm() >= 1e-12)
            throw std::runtime_error(
                "Redundant measurements must preserve the budget and the "
                "independent unobserved coordinate");
        const Vector direction = Vector::LinSpaced(6, .1, .6);
        const Matrix covariance =
            Matrix::Identity(6, 6) + direction * direction.transpose();
        std::vector<Measurement> complete(2);
        for (Eigen::Index j = 0; j < 6; ++j)
            complete[0].channels.push_back(j);
        complete[0].noise = Matrix::Zero(6, 6);
        complete[1].channels.push_back(0);
        complete[1].noise = Matrix::Zero(1, 1);
        const auto exact = greedyMeasurements(
            covariance, Vector::LinSpaced(6, -.3, .7), complete, 2);
        if (exact.measurements.size() != 1 ||
            exact.conditionalCovariance.norm() >= 1e-12)
            throw std::runtime_error(
                "Roundoff must not create information after complete Gaussian "
                "observation");
        Matrix disparate = Matrix::Zero(3, 3);
        disparate(0, 0) = 1;
        disparate(1, 1) = 1e-16;
        disparate(2, 2) = 1e16;
        Vector functional(3);
        functional << 1, 1e8, 1e-8;
        std::vector<Measurement> scalar(3);
        for (Eigen::Index j = 0; j < 3; ++j) {
            scalar[j].channels.push_back(j);
            scalar[j].noise = Matrix::Zero(1, 1);
        }
        const auto gains = scoreMeasurements(disparate, functional, scalar);
        for (const auto& gain: gains)
            if (std::abs(gain.varianceReduction - 1) > 1e-12)
                throw std::runtime_error(
                    "Independent informative channels must survive changes of "
                    "units");
        const auto resolved =
            greedyMeasurements(disparate, functional, scalar, 3);
        if (resolved.measurements.size() != 3 ||
            functionalVariance(
                checkedCovariance(resolved.conditionalCovariance,
                                  resolved.covarianceRoundoffTolerance),
                functional) > 1e-12)
            throw std::runtime_error(
                "Observable-unit stopping must preserve all three informative "
                "measurements");
        Matrix correlated(3, 3);
        correlated << 2, .6, .2, .6, 3, .4, .2, .4, 4;
        Vector weights(3);
        weights << .7, -.3, .4;
        Vector units(3);
        units << 1e-8, 1e8, .5;
        std::vector<Measurement> noisy(1);
        noisy[0].channels.push_back(0);
        noisy[0].channels.push_back(1);
        noisy[0].noise.resize(2, 2);
        noisy[0].noise << .08, .02, .02, .12;
        auto scaled = noisy;
        for (Eigen::Index i = 0; i < 2; ++i)
            for (Eigen::Index j = 0; j < 2; ++j)
                scaled[0].noise(i, j) *= units[i] * units[j];
        const auto baseScore =
            scoreMeasurements(correlated, weights, noisy).front();
        const auto scaledScore =
            scoreMeasurements(
                units.asDiagonal() * correlated * units.asDiagonal(),
                weights.cwiseQuotient(units), scaled)
                .front();
        if (std::abs(baseScore.varianceReduction -
                     scaledScore.varianceReduction) > 1e-12 ||
            std::abs(baseScore.posteriorVariance -
                     scaledScore.posteriorVariance) > 1e-12)
            throw std::runtime_error(
                "Correlated measurement noise must transform with observation "
                "units");
        std::cout << "noiseless_posterior_norm="
                  << exact.conditionalCovariance.norm() << '\n'
                  << "unit_scaled_selected_measurements="
                  << resolved.measurements.size() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
