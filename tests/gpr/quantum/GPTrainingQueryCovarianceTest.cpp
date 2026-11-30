// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>

#include "GPSequentialBandFixture.h"

namespace {
using namespace sequentialbandtest;
void verify(const Vector& masses, double noise)
{
    const MassMetric metric(masses, Vector::Zero(6));
    auto parameters = sequentialbandtest::parameters();
    parameters.sigma2.value = noise;
    parameters.gp_sigma2.value = noise;
    parameters.jitter_sigma2.value = 1e-4;
    parameters.max_iter.value = 1;
    LineIntegralGPModel model(parameters, configuration(), metric);
    std::vector<Vector> training;
    std::vector<PotentialEvaluation> values;
    for (double distance: {.8, .81, .82, 1.1, 1.11, 1.12, 1.6, 2.2}) {
        training.push_back(metric.weighted(geometry(distance)));
        values.push_back(measured(distance, metric));
    }
    model.refit(training, values);
    const std::vector<Vector> query = {
        training.front(), metric.weighted(geometry(.8001)),
        metric.weighted(geometry(.95)), metric.weighted(geometry(1.4))};
    const Matrix covariance = model.posteriorObservationCovariance(query);
    const Eigen::Index count = query.size();
    for (Eigen::Index dimension = 0; dimension <= 6; ++dimension) {
        const Eigen::Index measuredChannel = dimension * count;
        require(covariance(measuredChannel, measuredChannel) >= 0.,
                "A native training channel has negative posterior variance");
        for (Eigen::Index other = 0; other < covariance.rows(); ++other) {
            const double bound =
                std::max(0., covariance(measuredChannel, measuredChannel)) *
                std::max(0., covariance(other, other));
            const double squared = covariance(measuredChannel, other) *
                                   covariance(measuredChannel, other);
            require(squared <= bound * (1. + 2e-8) + 1e-29,
                    "Training-query covariance violates Cauchy-Schwarz");
        }
    }
    Vector weights(count);
    weights << -1., .5, .25, .25;
    const double fromMatrix =
        weights.dot(covariance.topLeftCorner(count, count) * weights);
    const double functional =
        model.posteriorEnergyFunctionalVariance(query, weights);
    require(std::abs(fromMatrix - functional) <=
                2e-12 * std::max(1., std::abs(fromMatrix)),
            "Mixed training functional and covariance disagree");
    std::cout << "noise=" << noise << " mixed_training_covariance=passed\n";
}
}  // namespace
int main()
{
    try {
        Vector masses(6);
        masses.head(3).setConstant(4.);
        masses.tail(3).setConstant(16.);
        for (double noise: {1e-16, 1e-12, 1e-5}) {
            verify(Vector::Ones(6), noise);
            verify(masses, noise);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
