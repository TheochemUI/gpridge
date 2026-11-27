// SPDX-License-Identifier: MIT
#include "GPSequentialBandFixture.h"
namespace {
using namespace sequentialbandtest;
void verify(const Vector& masses, bool periodic)
{
    const MassMetric metric(masses, Vector::Zero(6));
    auto config = configuration();
    if (periodic) config.cell[0] = config.cell[4] = config.cell[8] = 20.;
    auto p = parameters();
    p.sigma2.value = .1;
    p.jitter_sigma2.value = 1e-8;
    p.max_iter.value = 1;
    LineIntegralGPModel model(p, config, metric);
    std::vector<Vector> training;
    std::vector<PotentialEvaluation> values;
    for (double r: {.8, 1.1, 1.6, 2.2}) {
        training.push_back(metric.weighted(geometry(r)));
        values.push_back(measured(r, metric));
    }
    model.refit(training, values);
    const Vector measuredPoint = training.front();
    const Vector nearby = metric.weighted(geometry(.8 + 1e-4));
    require(!model.hasObservation(nearby),
            "A distinct geometry is an owned measurement");
    const Matrix covariance =
        model.posteriorObservationCovariance({measuredPoint});
    const Vector displacement = nearby - measuredPoint;
    const double expected =
        displacement.dot(covariance.bottomRightCorner(6, 6) * displacement);
    Vector weights(2);
    weights << -1., 1.;
    const double actual = model.posteriorEnergyFunctionalVariance(
        {measuredPoint, nearby}, weights);
    require(expected > 0,
            "Finite observation noise must leave gradient uncertainty");
    require(actual > 0,
            "Distinct native geometries share a training-channel covariance");
    require(std::abs(actual - expected) <= .02 * expected + 1e-17,
            "Nearby energy uncertainty disagrees with the gradient covariance");
    if (periodic) {
        Vector shifted = metric.physical(measuredPoint);
        shifted[0] += 20.;
        shifted = metric.weighted(shifted);
        require(model.hasObservation(shifted),
                "A periodic copy loses native ownership");
        const double same = model.posteriorEnergyFunctionalVariance(
            {measuredPoint, shifted}, weights);
        require(std::abs(same) < 1e-12,
                "A periodic copy gains energy-contrast uncertainty");
    }
    std::cout.precision(17);
    std::cout << "nearby_energy_variance=" << actual
              << " gradient_Taylor_variance=" << expected << '\n';
}
}  // namespace
int main()
{
    try {
        verify(Vector::Ones(6), false);
        Vector masses(6);
        masses.head(3).setConstant(4);
        masses.tail(3).setConstant(16);
        verify(masses, true);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
