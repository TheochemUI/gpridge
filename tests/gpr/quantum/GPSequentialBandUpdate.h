// SPDX-License-Identifier: MIT
#pragma once
#include "GPSequentialBandFixture.h"
namespace sequentialbandtest {
inline void verifyUpdate(LineIntegralGPModel& model,
                         const std::vector<Vector>& queries,
                         const PotentialEvaluation& native, int node)
{
    const Matrix prior = model.posteriorObservationCovariance(queries);
    const Vector noise = model.observationNoiseDiagonal(queries);
    const Vector before = channels(model.evaluate(queries));
    Measurement measurement;
    measurement.noise = Matrix::Zero(7, 7);
    Matrix cross(21, 7), marginal = Matrix::Zero(7, 7);
    const std::vector<PotentialEvaluation> newValues(1, native);
    const Vector observed = channels(newValues);
    Vector innovation(7);
    for (Eigen::Index j = 0; j < 7; ++j) {
        const auto channel = 3 * j + node;
        measurement.channels.push_back(channel);
        measurement.noise(j, j) = noise[channel];
        cross.col(j) = prior.col(channel);
        innovation[j] = observed[j] - before[channel];
        for (Eigen::Index k = 0; k < 7; ++k)
            marginal(j, k) = prior(channel, 3 * k + node);
        marginal(j, j) += noise[channel];
    }
    Vector target = Vector::Zero(21);
    target.head(3) << 1., -.25, .5;
    const auto score =
        scoreMeasurements(prior, target,
                          std::vector<Measurement>(1, measurement))
            .front();
    Eigen::LLT<Matrix> factor(marginal);
    require(factor.info() == Eigen::Success,
            "Measurement factorization failed");
    const Matrix expected = prior - cross * factor.solve(cross.transpose());
    const Vector expectedMean = before + cross * factor.solve(innovation);
    const std::vector<Vector> newPoints(1, queries[node]);
    require(model.conditionNativeBatch(newPoints, newValues),
            "Native conditioning failed");
    const Matrix actual = model.posteriorObservationCovariance(queries);
    const Vector actualMean = channels(model.evaluate(queries));
    const double tolerance = 2e-6 * std::max(1e-9, prior.norm());
    const double covarianceError = (actual - expected).norm();
    const double meanError = (actualMean - expectedMean).cwiseAbs().maxCoeff();
    require(covarianceError < tolerance,
            "Native covariance differs from Schur prediction");
    require(meanError < 1e-7,
            "Native mean differs from conditional prediction");
    require(std::abs(target.dot(actual * target) - score.posteriorVariance) <
                tolerance,
            "Acquisition variance differs from native posterior update");
    std::cout.precision(17);
    std::cout << "sequential_covariance_error=" << covarianceError
              << "\nsequential_mean_error=" << meanError << '\n';
}
}  // namespace sequentialbandtest
