// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

#include "bench/quantum/LineIntegralBenchmark.h"

namespace {
using namespace gpr::quantum;
using V = Eigen::VectorXd;
std::size_t checks{};
void check(bool condition, const std::string& message)
{
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
template <class F>
void rejects(F&& function, const std::string& message)
{
    bool rejected = false;
    try {
        function();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, message);
}
V point(double x, double y = 0, double z = 0)
{
    return (V(3) << x, y, z).finished();
}

void resampling()
{
    const std::vector<V> path{point(0), point(2), point(2, 2)};
    const auto sampled = bench::massArcResample(path, 5);
    const std::vector<V> expected{point(0), point(1), point(2), point(2, 1),
                                  point(2, 2)};
    check(sampled.size() == expected.size(),
          "Mass arc resampling preserves requested node count");
    for (std::size_t j = 0; j < expected.size(); ++j)
        check((sampled[j] - expected[j]).norm() == 0,
              "Resampling follows ordered arc segments including a corner");
    const auto straight =
        bench::massArcResample({point(0), point(1), point(3)}, 4);
    for (std::size_t j = 0; j < straight.size(); ++j)
        check((straight[j] - point(double(j))).norm() == 0,
              "Nonuniform input images are redistributed by mass arc length");
    rejects(
        [&] {
            (void)bench::massArcResample({point(0), point(0), point(1)}, 5);
        },
        "Coincident adjacent points are not silently removed");
    auto invalid = path;
    invalid[1][0] = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)bench::massArcResample(invalid, 5); },
            "Nonfinite spatial coordinates are rejected");
}
void ringResidual()
{
    const V masses = point(2, 5, 7);
    const std::vector<V> path{point(1), point(0, 1), point(0, 1), point(1)};
    std::vector<PotentialEvaluation> native;
    for (std::size_t j = 0; j < path.size(); ++j) {
        const V delta = 2 * path[j] - path[(j + 3) % 4] - path[(j + 1) % 4];
        native.push_back({0., -(masses.array() * delta.array()).matrix()});
    }
    auto measured = bench::nativeRingGradientResidual(path, native, masses, 4.);
    check(measured.cartesianNorm == 0 && measured.maximumMassNorm == 0,
          "Physical gradient and full-ring mass spring cancel exactly");
    check(measured.action == 7.,
          "Full-ring action counts both traversals with the physical mass "
          "matrix");
    native.front().gradient += point(.3, .4);
    measured = bench::nativeRingGradientResidual(path, native, masses, 4.);
    check(std::abs(measured.cartesianNorm - .5) < 1e-14,
          "SI reference diagnostic is the Cartesian whole-ring gradient norm");
    check(std::abs(measured.maximumMassNorm -
                   std::sqrt(.3 * .3 / 2 + .4 * .4 / 5)) < 1e-14,
          "Mass-coordinate bead diagnostic has its distinct mass scaling");
    auto invalid = path;
    invalid[1] = V::Zero(2);
    rejects(
        [&] {
            (void)bench::nativeRingGradientResidual(invalid, native, masses,
                                                    4.);
        },
        "Neighbour dimensions are validated before Eigen arithmetic");
    auto badMass = masses;
    badMass[0] = 0;
    rejects(
        [&] {
            (void)bench::nativeRingGradientResidual(path, native, badMass, 4.);
        },
        "Zero mass cannot qualify a molecular ring");
}
LineIntegralNEBResult triangular()
{
    LineIntegralNEBResult result;
    result.path = {point(-1), point(0), point(1)};
    result.native = {{0., point(1)}, {1., point(0)}, {0., point(-1)}};
    result.state = evaluateLineIntegralNEB(result.path, result.native, 0.);
    result.converged = true;
    return result;
}
void quadrature()
{
    auto path = triangular();
    std::size_t evaluations = 0;
    auto native = [&](const V& q) {
        ++evaluations;
        return 1 - std::abs(q[0]);
    };
    const auto coarse = bench::refineSpatialQuadrature(path, 0., 1, .5, native);
    const double period = 4 * std::sqrt(2.);
    const double action = 8 * std::sqrt(2.) / 3.;
    check(std::abs(coarse.period - period) < 1e-14,
          "Spatial period includes the outward and returning traversal");
    check(std::abs(coarse.abbreviatedAction - action) < 1e-14,
          "Round-trip abbreviated action uses the full orbit");
    check(std::abs(coarse.temperature - 1 / (.5 * period)) < 1e-14,
          "Temperature is measured from the period and Boltzmann constant");
    check(evaluations == 0 && coarse.nativeEnergyCalls == 0,
          "Native endpoint values are reused in coarse quadrature");
    const auto fine = bench::refineSpatialQuadrature(path, 0., 4, .5, native);
    check(std::abs(fine.period - period) < 1e-14 &&
              std::abs(fine.abbreviatedAction - action) < 1e-14,
          "Piecewise-linear native potentials are exactly integrated under "
          "subdivision");
    check(evaluations == 6 && fine.nativeEnergyCalls == 6,
          "Only newly inserted quadrature sites incur native energy calls");
    path.native.front().gradient = point(2);
    path.native.back().gradient = point(-2);
    const auto parabola = [](const V& q) { return 1 - q[0] * q[0]; };
    const auto parabolic =
        bench::refineSpatialQuadrature(path, 0., 16, 1., parabola);
    const double exact = std::numbers::pi * std::sqrt(2.);
    check(std::abs(parabolic.period - exact) < std::abs(coarse.period - exact),
          "Native fixed-geometry refinement resolves the continuum period");
    check(std::abs(parabolic.abbreviatedAction - exact) <
              std::abs(coarse.abbreviatedAction - exact),
          "Native fixed-geometry refinement resolves the continuum action");
    auto invalid = path;
    invalid.native.front().energy = 1e-5;
    rejects(
        [&] {
            (void)bench::refineSpatialQuadrature(invalid, 0., 2, 1., parabola);
        },
        "Finite-ring endpoint energy cannot silently replace the turning "
        "contour");
    rejects(
        [&] {
            (void)bench::refineSpatialQuadrature(path, 0., 2, 1.,
                                                 [](const V&) { return -1.; });
        },
        "A native interior leaving the forbidden region invalidates "
        "quadrature");
}
void stopping()
{
    auto exact = triangular();
    check(bench::spatialResiduals(exact).satisfies(),
          "Stationary spatial path satisfies every published force criterion");
    LineIntegralNEBResult path;
    for (std::size_t j = 0; j < 10; ++j) {
        const double x = -1 + 2 * double(j) / 9;
        path.path.push_back(point(x));
        path.native.push_back({1 - x * x, point(-2 * x)});
    }
    path.state = evaluateLineIntegralNEB(path.path, path.native, 0.);
    path.state.force.front().setZero();
    path.state.force.back().setZero();
    // Purely transverse forces: the state's transverse sum is theirs.
    path.state.transverseForceSum = 0.;
    for (std::size_t j = 1; j + 1 < path.path.size(); ++j) {
        path.state.force[j] = point(0, .0007);
        path.state.transverseForceSum += path.state.force[j].norm();
    }
    const auto residual = bench::spatialResiduals(path);
    check(residual.interiorMaximum < 1e-3 && residual.endpointMaximum == 0 &&
              residual.transverseSum > 5e-3 && !residual.satisfies(),
          "Maximum bead force alone cannot pass the sum-of-transverse-forces "
          "criterion");
}
struct ExactSelectiveModel {
    using Variance = LineIntegralGPModel::PointVariance;
    std::vector<V> owned;
    std::vector<PotentialEvaluation> nativeValues;
    // False models a surrogate that keeps no reusable native rows.
    bool reusesNative = true;
    static PotentialEvaluation value(const V& q)
    {
        V gradient = V::Zero(q.size());
        gradient[0] = -2 * q[0];
        return {1 - q[0] * q[0], gradient};
    }
    void addNativeObservations(const std::vector<V>& points,
                               const std::vector<PotentialEvaluation>& values)
    {
        if (points.size() != values.size())
            throw std::invalid_argument("Native point and value counts differ");
        owned.insert(owned.end(), points.begin(), points.end());
        nativeValues.insert(nativeValues.end(), values.begin(), values.end());
    }
    void fitArchivedBand(const std::vector<V>&, const std::vector<V>&,
                         std::size_t)
    {
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& points)
    {
        std::vector<PotentialEvaluation> result;
        for (const auto& q: points)
            result.push_back(value(q));
        return result;
    }
    std::vector<Variance> posteriorPointVariance(const std::vector<V>& points)
    {
        return std::vector<Variance>(points.size());
    }
    bool ownsNativeObservation(const V& point) const
    {
        return std::any_of(owned.begin(), owned.end(), [&](const V& q) {
            return (q - point).norm() < 1e-12;
        });
    }
    bool nativeObservation(const V& point, PotentialEvaluation& value) const
    {
        if (!reusesNative) return false;
        for (std::size_t index = 0; index < owned.size(); ++index) {
            if ((owned[index] - point).norm() < 1e-12) {
                value = nativeValues[index];
                return true;
            }
        }
        return false;
    }
};
void selectiveEndpointProjection(bool reusesNative)
{
    std::vector<V> initial{point(-.8), point(0), point(.8)};
    ExactSelectiveModel model;
    model.reusesNative = reusesNative;
    std::size_t nativeGradientCalls = 0;
    LineIntegralNEBOptions path;
    path.energy = 0.;
    path.forceTolerance = 1e-7;
    path.energyTolerance = 1e-9;
    GPLineIntegralNEBOptions options;
    options.path = path;
    options.maximumOuterIterations = 2;
    options.innerIterations = 100;
    options.maximumProposalDisplacement = .1;
    const auto result = bench::optimizeSelectiveSpatialGP(
        initial,
        [&](const std::vector<V>& points) {
            nativeGradientCalls += points.size();
            std::vector<PotentialEvaluation> values;
            for (const auto& q: points)
                values.push_back(ExactSelectiveModel::value(q));
            return values;
        },
        model, options, 3);
    check(result.native.converged,
          "Selective optimization natively qualifies a projected turning "
          "contour");
    check(std::abs(result.native.native.front().energy - path.energy) <
                  path.energyTolerance &&
              std::abs(result.native.native.back().energy - path.energy) <
                  path.energyTolerance,
          "Both selective endpoint energies satisfy the requested contour");
    check(std::abs(result.native.path.front()[0] + 1) < 1e-10 &&
              std::abs(result.native.path.back()[0] - 1) < 1e-10,
          "Native endpoint gradients project both trial endpoints to the "
          "turning surface");
    // Three initial calls, then two capped updates of each endpoint. The
    // accepted band sits on those measured points, so a model that archives
    // them validates without new calls; one that does not re-measures all
    // three.
    check(result.fullBandValidations == 1 &&
              result.native.evaluations == nativeGradientCalls,
          "One full-band native acceptance, every native call counted");
    check(nativeGradientCalls == (reusesNative ? 7u : 10u),
          reusesNative
              ? "Full-band acceptance reuses archived native observations"
              : "Full-band acceptance measures points with no archived row");
}

struct StrictSelectiveModel : ExactSelectiveModel {
    bool allImagesOutsideTrust = false;
    std::vector<std::vector<V>> requiredFits;
    void fitArchivedBand(const std::vector<V>&, const std::vector<V>& required,
                         std::size_t maximumSites)
    {
        std::vector<V> unique;
        for (const auto& point: required) {
            if (!ownsNativeObservation(point))
                throw std::invalid_argument(
                    "Required GP site has no native observation owner");
            if (std::none_of(unique.begin(), unique.end(), [&](const V& q) {
                    return (q - point).norm() < 1e-12;
                }))
                unique.push_back(point);
        }
        if (unique.size() > maximumSites)
            throw std::invalid_argument(
                "Required native observations exceed the fitting budget");
        requiredFits.push_back(required);
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& points)
    {
        std::vector<PotentialEvaluation> result(points.size());
        for (std::size_t node = 0; node < points.size(); ++node)
            if (!nativeObservation(points[node], result[node]))
                result[node] = value(points[node]);
        return result;
    }
    std::vector<Variance> posteriorPointVariance(const std::vector<V>& points)
    {
        std::vector<Variance> result(points.size());
        if (allImagesOutsideTrust && points.size() > 2)
            result[1].massGradientTrace = 1.;
        return result;
    }
    double nearestNativeDistance(const V& point) const
    {
        return allImagesOutsideTrust || point[0] < 0 ? .2 : .001;
    }
};

void selectiveEndpointArchiveRequirements(bool allImagesOutsideTrust)
{
    const std::vector<V> initial{point(-1), point(0, .1), point(1)};
    StrictSelectiveModel model;
    model.allImagesOutsideTrust = allImagesOutsideTrust;
    std::vector<std::vector<V>> nativeBatches;
    std::size_t nativeGradientCalls = 0;
    GPLineIntegralNEBOptions options;
    options.maximumOuterIterations = 1;
    options.innerIterations = 1;
    options.path.timeStep = .1;
    options.path.forceTolerance = 1e-7;
    options.path.energyTolerance = 1e-9;
    const auto result = bench::optimizeSelectiveSpatialGP(
        initial,
        [&](const std::vector<V>& points) {
            nativeBatches.push_back(points);
            nativeGradientCalls += points.size();
            std::vector<PotentialEvaluation> values;
            for (const auto& q: points) {
                auto value = ExactSelectiveModel::value(q);
                if (allImagesOutsideTrust) {
                    value.energy += q[1] * q[1];
                    value.gradient[1] += 2 * q[1];
                }
                values.push_back(value);
            }
            return values;
        },
        model, options, initial.size());
    check(result.selectiveNativeQueries == 1 && nativeBatches.size() >= 2,
          "A moved endpoint triggers one selective native batch");
    check(result.fullBandValidations == 1 &&
              result.native.evaluations == nativeGradientCalls &&
              result.native.batchEvaluations == nativeBatches.size(),
          "Final band validation counts every selective and contour call");
    check(model.requiredFits.size() == 2,
          "The selected batch refits its archived native observations");
    if (allImagesOutsideTrust) {
        check(nativeBatches[1].size() == initial.size(),
              "Both endpoints join the selected interior native query");
        check(nativeBatches.size() == 3 && nativeBatches[2].size() == 2,
              "Measured endpoint residuals receive native contour corrections");
        check(model.requiredFits[1].size() == initial.size(),
              "Corrected endpoint anchors and the queried interior fit the "
              "band-sized budget");
        for (const auto endpoint: {std::size_t{0}, initial.size() - 1}) {
            check(std::abs(result.native.native[endpoint].energy) <
                      options.path.energyTolerance,
                  "Measured endpoint corrections satisfy the native contour");
            check((result.native.path[endpoint] -
                   nativeBatches[1][endpoint]).norm() > 1e-12,
                  "The fitted endpoint anchor uses the corrected coordinate");
            check(std::any_of(model.requiredFits[1].begin(),
                              model.requiredFits[1].end(), [&](const V& q) {
                                  return (q - result.native.path[endpoint])
                                             .norm() < 1e-12;
                              }),
                  "Corrected endpoints replace their measured trial sites");
        }
        check(nativeGradientCalls == 8,
              "Full-band validation reuses the queried interior and corrected "
              "native endpoints");
    } else {
        check(nativeBatches[1].size() == 1 && nativeBatches[1][0][0] < 0,
              "The endpoint inside the trust radius remains outside the "
              "selective query");
        check(model.requiredFits[1].size() == 2,
              "A GP-only companion endpoint is absent from native fit "
              "requirements");
        check(nativeGradientCalls == 6,
              "Final validation measures the GP-only companion endpoint and "
              "interior while reusing the selected endpoint");
    }
}

struct TrustBoundaryModel {
    std::vector<V> owned;
    bool ownsNativeObservation(const V& value) const
    {
        return std::any_of(owned.begin(), owned.end(), [&](const V& point) {
            return (point - value).norm() < 1e-12;
        });
    }
    double nearestNativeDistance(const V& value) const
    {
        return std::abs(value[0]) > .5 ? .2 : .001;
    }
};

void selectiveEndpointTrustQueries()
{
    std::vector<V> path;
    path.push_back(point(-1));
    path.push_back(point(0));
    path.push_back(point(1));
    TrustBoundaryModel model;
    auto required = bench::selectiveEndpointTrustQueries(path, model, .01);
    check(required.size() == 2 && required[0] == 0 && required[1] == 2,
          "Both GP-only endpoints outside the native trust radius are queried");
    model.owned.push_back(path.front());
    required = bench::selectiveEndpointTrustQueries(path, model, .01);
    check(required.size() == 1 && required[0] == 2,
          "An endpoint already owned by the native archive needs no query");
    rejects(
        [&] { (void)bench::selectiveEndpointTrustQueries(path, model, 0.); },
        "A nonpositive native trust radius is rejected");
}
}  // namespace

int main()
{
    try {
        resampling();
        ringResidual();
        quadrature();
        stopping();
        selectiveEndpointProjection(true);
        selectiveEndpointProjection(false);
        selectiveEndpointTrustQueries();
        selectiveEndpointArchiveRequirements(false);
        selectiveEndpointArchiveRequirements(true);
        std::cout << checks << " spatial benchmark diagnostics checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
