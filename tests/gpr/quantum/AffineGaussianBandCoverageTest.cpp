#include <iostream>
#include <stdexcept>

#include "gpr/quantum/AffineGaussianArcModel.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

int main()
try {
    const MassMetric metric(V::Ones(1), V::Zero(1));
    const M well = M::Identity(1, 1);
    AffineGaussianArcOptions options;
    options.initialLength = options.minimumLength = options.maximumLength = 2.;
    options.maximumFitEvaluations = 1;
    options.archiveSelection =
        AffineGaussianArcOptions::ArchiveSelection::BalancedBand;
    std::vector<V> points;
    std::vector<PotentialEvaluation> values;
    for (const double x: {0., 10., 20., .01, .02, .03, 9.9, 19.9}) {
        points.push_back(V::Constant(1, x));
        values.push_back({.5 * x * x + .01 * std::sin(x),
                          V::Constant(1, x + .01 * std::cos(x))});
    }
    const std::vector<V> ring{points[0], points[1], points[2], points[1],
                              points[0]};
    const std::vector<PotentialEvaluation> native{
        values[0], values[1], values[2], values[1], values[0]};
    auto defaultOptions = options;
    defaultOptions.archiveSelection =
        AffineGaussianArcOptions::ArchiveSelection::Nearest;
    AffineGaussianArcModel nearest(metric, well, defaultOptions);
    nearest.addObservations(points, values);
    nearest.refitLocal(ring, native, 6);
    if (nearest.fittedArchiveIndices() !=
        std::vector<std::size_t>{0, 1, 2, 3, 4, 5})
        throw std::runtime_error(
            "Nearest selection does not preserve the native search default");
    AffineGaussianArcModel model(metric, well, options);
    model.addObservations(points, values);
    model.refitLocal(ring, native, 6);
    const std::vector<std::size_t> expected{0, 1, 2, 3, 6, 7};
    if (model.fittedArchiveIndices() != expected ||
        model.fittedObservations() != 6)
        throw std::runtime_error(
            "An endpoint archive cluster consumes another band site's "
            "neighbour");
    model.refitLocal({points[0], points[1], points[2]},
                     {values[0], values[1], values[2]}, 6);
    if (model.fittedArchiveIndices() != expected)
        throw std::runtime_error(
            "Reflected duplicate nodes change archive coverage");
    model.refitLocal(ring, native, 8);
    auto owners = model.fittedArchiveIndices();
    std::sort(owners.begin(), owners.end());
    if (owners != std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7})
        throw std::runtime_error(
            "Archive exhaustion loses or duplicates a measured site");
    model.refitLocal(ring, native, 3);
    if (model.fittedArchiveIndices() != std::vector<std::size_t>{0, 1, 2})
        throw std::runtime_error(
            "A required-site budget adds unrequested neighbours");
    bool refused = false;
    try {
        model.refitLocal(ring, native, 2);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    if (!refused)
        throw std::runtime_error(
            "An insufficient budget excludes a native band site");
    std::cout << "distinct_band_sites=3 balanced_fit_sites=6 "
                 "reflected_duplicates_invariant=1 "
                 "archive_exhaustion_checked=1 insufficient_budget_refused=1\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
