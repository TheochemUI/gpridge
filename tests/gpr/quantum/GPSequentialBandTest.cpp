// SPDX-License-Identifier: MIT
#include "GPSequentialBandUpdate.h"
namespace sequentialbandtest {
void archived(const Vector& masses, bool spectral = true)
{
    MassMetric metric(masses, geometry(1.1));
    LineIntegralGPModel restored(parameters(), configuration(), metric, true,
                                 spectral);
    LineIntegralGPModel oracle(parameters(), configuration(), metric, true,
                               spectral);
    std::vector<Vector> archive, required, queries;
    std::vector<PotentialEvaluation> values;
    Vector radii(7);
    radii << .8, 2.2, .9, 1., 1.1, 2.35, 2.5;
    for (Eigen::Index site = 0; site < radii.size(); ++site) {
        const double r = radii[site];
        archive.push_back(metric.weighted(geometry(r)));
        values.push_back(measured(r, metric));
    }
    required.push_back(archive[0]);
    required.push_back(archive[1]);
    queries.push_back(metric.weighted(geometry(1.3)));
    queries.push_back(metric.weighted(geometry(1.8)));
    restored.addObservations(archive, values);
    oracle.addObservations(archive, values);
    restored.refitArchivedLocal(required, required, 2);
    oracle.refitArchivedLocal(required, required, 2);
    require(restored.conditionArchivedAround(required, 2) == 2,
            "Archive restoration loses its balanced native budget");
    std::vector<Vector> selected;
    selected.push_back(archive[2]);
    selected.push_back(archive[5]);
    std::vector<PotentialEvaluation> observed;
    observed.push_back(values[2]);
    observed.push_back(values[5]);
    require(oracle.conditionNativeBatch(selected, observed),
            "Explicit archive oracle conditioning failed");
    require(
        restored.observations() == 7 && restored.fittedObservations() == 4,
        "Archive conditioning changes ownership or refits the whole archive");
    const auto actual = restored.evaluate(queries);
    const auto expected = oracle.evaluate(queries);
    for (std::size_t j = 0; j < queries.size(); ++j)
        require(std::abs(actual[j].energy - expected[j].energy) < 1e-11 &&
                    (actual[j].gradient - expected[j].gradient).norm() < 1e-11,
                "Balanced archive restoration differs from its exact native "
                "posterior");
    require(
        (restored.posteriorObservationCovariance(queries) -
         oracle.posteriorObservationCovariance(queries))
                .norm() < 1e-11,
        "Archived conditioning changes the fixed-kernel Gaussian covariance");
    require(restored.conditionArchivedAround(required, 100) == 3 &&
                restored.fittedObservations() == 7 &&
                restored.observations() == 7,
            "Archive restoration duplicates native observations or exceeds "
            "ownership");
    require(restored.conditionArchivedAround(required, 2) == 0,
            "A fully conditioned archive invents additional measurements");
}
void run(const Vector& masses)
{
    MassMetric metric(masses, geometry(1.1));
    LineIntegralGPModel model(parameters(), configuration(), metric);
    bool refused = false;
    try {
        model.conditionNativeBatch(std::vector<Vector>(),
                                   std::vector<PotentialEvaluation>());
    } catch (const std::logic_error&) {
        refused = true;
    }
    require(refused, "Unfitted native conditioning was accepted");
    std::vector<Vector> training, queries;
    std::vector<PotentialEvaluation> values, native;
    for (int j = 0; j < 4; ++j) {
        const double r = .9 + .2 * j;
        training.push_back(metric.weighted(geometry(r)));
        values.push_back(measured(r, metric));
    }
    for (int j = 0; j < 3; ++j) {
        const double r = 1. + .2 * j;
        queries.push_back(metric.weighted(geometry(r)));
        native.push_back(measured(r, metric));
    }
    model.refit(training, values);
    for (int step = 0; step < 2; ++step) {
        const int node = step + 1;
        verifyUpdate(model, queries, native[node], node);
        require(model.fittedObservations() == 5 + step,
                "Native conditioning loses cumulative measurements");
        const auto count = model.observations();
        const std::vector<Vector> point(1, queries[node]);
        const std::vector<PotentialEvaluation> value(1, native[node]);
        require(model.conditionNativeBatch(point, value),
                "Repeated measurement failed");
        require(model.observations() == count,
                "Repeated measurement is counted twice");
    }
}
}  // namespace sequentialbandtest
int main()
{
    try {
        sequentialbandtest::run(Eigen::VectorXd::Ones(6));
        sequentialbandtest::archived(Eigen::VectorXd::Ones(6));
        sequentialbandtest::archived(Eigen::VectorXd::Ones(6), false);
        Eigen::VectorXd masses(6);
        masses.head(3).setConstant(4);
        masses.tail(3).setConstant(16);
        sequentialbandtest::run(masses);
        sequentialbandtest::archived(masses);
        sequentialbandtest::archived(masses, false);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
