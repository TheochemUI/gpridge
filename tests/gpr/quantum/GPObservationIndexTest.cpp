// SPDX-License-Identifier: MIT
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/quantum/GPLineIntegralNEB.h"

namespace {
using V = Eigen::VectorXd;
using gpr::quantum::LineIntegralGPModel;
using gpr::quantum::MassMetric;
using gpr::quantum::PotentialEvaluation;

std::size_t checks = 0;

void check(bool condition, const std::string& message)
{
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

gpr::AtomsConfiguration configuration(int boundary, int atoms = 2)
{
    gpr::AtomsConfiguration result;
    result.atoms_mov.type.resize(1, atoms);
    result.atoms_mov.type.setZero();
    result.atoms_froz_active.positions.resize(1, 6);
    result.atoms_froz_active.positions << -3., 0., 0., 3., 0., 0.;
    result.atoms_froz_active.type.resize(1, 2);
    result.atoms_froz_active.type.setConstant(1);
    result.pairtype.resize(2, 2);
    result.pairtype << -1, 0, 0, -1;
    result.n_pt = 1;
    for (double& entry: result.cell)
        entry = 0.;
    if (boundary == 1) {
        result.cell[0] = result.cell[4] = result.cell[8] = 100.;
    } else if (boundary == 2 || boundary == 3) {
        result.cell[0] = 10.;
        result.cell[3] = 8.;
        result.cell[4] = 3.;
        if (boundary == 2) result.cell[8] = 9.;
    } else if (boundary == 4) {
        result.cell[0] = 10.;
        result.cell[1] = 2.;
        result.cell[2] = 1.;
    }
    return result;
}

gpr::InputParameters parameters()
{
    gpr::InputParameters p;
    p.jitter_sigma2.value = 1e-12;
    p.sigma2.value = 1e-12;
    p.magnSigma2.value = 1.;
    p.max_iter.value = 20;
    p.report_level.value = 0;
    p.optimization_alg.value = "SCG_opt";
    return p;
}

// The exhaustive predicate preserves coordinate-scale tolerance and exact
// minimum-image ownership independently of candidate-index selection.
struct ExhaustiveArchive {
    gpr::geometry::PairBox box;
    std::vector<V> retained;

    explicit ExhaustiveArchive(const gpr::AtomsConfiguration& config)
        : box(config.cell)
    {
    }

    bool same(const V& previous, const V& x) const
    {
        const V delta =
            gpr::geometry::flatMinimumImageDisplacement(&box, previous, x);
        const double scale = std::max(
            {1., previous.cwiseAbs().maxCoeff(), x.cwiseAbs().maxCoeff()});
        const double tolerance = std::max(
            1e-12, 128 * std::numeric_limits<double>::epsilon() * scale);
        return delta.cwiseAbs().maxCoeff() <= tolerance;
    }

    bool contains(const V& x) const
    {
        for (const auto& previous: retained)
            if (same(previous, x)) return true;
        return false;
    }

    bool insert(const V& x)
    {
        if (contains(x)) return false;
        retained.push_back(x);
        return true;
    }
};

V latticeShift(const gpr::AtomsConfiguration& config, int atoms,
               double coefficient)
{
    V result = V::Zero(3 * atoms);
    for (int atom = 0; atom < atoms; ++atom)
        for (int axis = 0; axis < 3; ++axis)
            result[3 * atom + axis] =
                coefficient * (atom + 1) *
                (2 * config.cell[axis] + config.cell[3 + axis] -
                 config.cell[6 + axis]);
    return result;
}

void compareBatch(LineIntegralGPModel& model, ExhaustiveArchive& oracle,
                  const MassMetric& metric, const std::vector<V>& points,
                  const std::string& label)
{
    std::vector<V> weighted;
    std::vector<PotentialEvaluation> values;
    std::size_t inserted = 0;
    for (std::size_t j = 0; j < points.size(); ++j) {
        weighted.push_back(metric.weighted(points[j]));
        const V physical = metric.physical(weighted.back());
        inserted += oracle.insert(physical);
        values.push_back(
            {10. + double(j), V::Constant(metric.dimension(), .1 + double(j))});
    }
    check(model.addObservations(weighted, values) == inserted,
          label + ": inserted count differs from exhaustive ownership");
    check(model.observations() == Eigen::Index(oracle.retained.size()),
          label + ": archive size differs from exhaustive ownership");
    for (const auto& point: points) {
        const V q = metric.weighted(point);
        check(model.hasObservation(q) == oracle.contains(metric.physical(q)),
              label + ": queried membership differs");
        V absent = point;
        absent[absent.size() - 1] += .031;
        const V qa = metric.weighted(absent);
        check(model.hasObservation(qa) == oracle.contains(metric.physical(qa)),
              label + ": perturbed membership differs");
    }
    for (const auto& point: oracle.retained) {
        const V q = metric.weighted(point);
        check(model.hasObservation(q) == oracle.contains(metric.physical(q)),
              label + ": retained membership differs");
    }
}

void compareBoundarySequences()
{
    for (int boundary = 0; boundary < 5; ++boundary) {
        const auto config = configuration(boundary);
        V masses(6);
        masses << 2., 2., 2., 7., 7., 7.;
        V origin(6);
        origin << .2, -.1, .4, -.3, .25, .1;
        const MassMetric metric(masses, origin);
        LineIntegralGPModel model(parameters(), config, metric);
        ExhaustiveArchive oracle(config);
        const V shift = latticeShift(config, 2, 1.);
        for (int j = 0; j < 16; ++j) {
            V point(6);
            point << .125 + .017 * j, .25 + .013 * (j % 5),
                .375 - .011 * (j % 7), 1.125 - .019 * j, -.5 + .023 * (j % 3),
                .75 + .007 * j;
            V rounded = point;
            rounded[j % 6] += 5e-13;
            V distinct = point;
            distinct[j % 6] += 4e-12;
            for (const V& candidate:
                 std::vector<V>{point, rounded, distinct, V(point + shift)}) {
                compareBatch(model, oracle, metric, {candidate},
                             "boundary " + std::to_string(boundary) +
                                 ", sequential point " + std::to_string(j));
            }
        }
        V edge(6);
        edge << 5., 1.5, 4.5, -5., -1.5, -4.5;
        V below = edge, above = edge;
        below[0] =
            std::nextafter(edge[0], -std::numeric_limits<double>::infinity());
        above[0] =
            std::nextafter(edge[0], std::numeric_limits<double>::infinity());
        compareBatch(model, oracle, metric,
                     {edge, below, above, V(edge + shift), edge},
                     "image-boundary same-batch duplicates");

        for (int exponent: {20, 36, 44}) {
            V large = edge;
            large[0] += std::ldexp(1., exponent);
            large[5] -= std::ldexp(1., exponent);
            V smallChange = large, resolvedChange = large;
            smallChange[0] += std::ldexp(1., exponent - 47);
            resolvedChange[0] += std::ldexp(1., exponent - 41);
            const V translated =
                large + latticeShift(config, 2, std::ldexp(1., 15));
            compareBatch(
                model, oracle, metric,
                {large, smallChange, resolvedChange, translated, large},
                "large-offset batch " + std::to_string(exponent));
        }
    }
}

void compareNontransitiveOwnership()
{
    for (int boundary: {0, 2, 3}) {
        const auto config = configuration(boundary, 1);
        const MassMetric metric(V::Ones(3), V::Zero(3));
        V a = V::Zero(3), b = a, c = a;
        b[0] = .75e-12;
        c[0] = 1.5e-12;
        ExhaustiveArchive premise(config);
        check(premise.same(a, b) && premise.same(b, c) && !premise.same(a, c),
              "nontransitive duplicate premise");
        for (const auto& order:
             std::vector<std::vector<V>>{{a, b, c}, {b, a, c}, {c, b, a}}) {
            LineIntegralGPModel batch(parameters(), config, metric);
            ExhaustiveArchive batchOracle(config);
            compareBatch(batch, batchOracle, metric, order,
                         "nontransitive batch ownership");
            LineIntegralGPModel sequential(parameters(), config, metric);
            ExhaustiveArchive sequentialOracle(config);
            for (const auto& point: order)
                compareBatch(sequential, sequentialOracle, metric, {point},
                             "nontransitive sequential ownership");
            check(batch.observations() == sequential.observations(),
                  "batch and sequential first-owner counts differ");
        }
    }
}

void compareRadiusCollisions()
{
    for (int boundary: {0, 1}) {
        const auto config = configuration(boundary, 1);
        const MassMetric metric(V::Ones(3), V::Zero(3));
        LineIntegralGPModel model(parameters(), config, metric);
        ExhaustiveArchive oracle(config);
        std::vector<V> points{V::Zero(3)};
        for (const std::array<double, 3>& xyz:
             std::vector<std::array<double, 3>>{{3., 4., 0.},
                                                {4., 3., 0.},
                                                {-3., 4., 0.},
                                                {3., -4., 0.},
                                                {3., 0., 4.},
                                                {0., 3., 4.}}) {
            V point(3);
            point << xyz[0], xyz[1], xyz[2];
            points.push_back(point);
        }
        compareBatch(model, oracle, metric, points, "equal-radius geometries");
        check(model.observations() == Eigen::Index(points.size()),
              "equal-radius distinct geometries were merged");
        std::reverse(points.begin(), points.end());
        compareBatch(model, oracle, metric, points,
                     "equal-radius duplicate batch");
    }
}

void verifyEarliestValues()
{
    const auto config = configuration(0, 1);
    const MassMetric metric(V::Ones(3), V::Zero(3));
    LineIntegralGPModel model(parameters(), config, metric);
    LineIntegralGPModel reference(parameters(), config, metric);
    V anchor(3), query(3);
    anchor << -.8, .1, .4;
    query << 1.1, .2, .3;
    V first = query, second = query;
    first[0] += .75e-12;
    second[0] -= .75e-12;
    ExhaustiveArchive oracle(config);
    check(oracle.same(first, query) && oracle.same(second, query) &&
              !oracle.same(first, second),
          "earliest-owner tolerance premise");
    auto value = [](const V& x) {
        double energy = 0.;
        V gradient = V::Zero(3);
        for (double position: {-3., 3.}) {
            V delta = x;
            delta[0] -= position;
            const double r = delta.norm();
            energy += 1. / r;
            gradient -= delta / (r * r * r);
        }
        return PotentialEvaluation{energy, gradient};
    };
    const auto owned = value(first);
    const PotentialEvaluation replacement{100., V::Constant(3, 7.)};
    check(model.addObservations(
              {anchor, first, second, query},
              {value(anchor), owned, replacement, replacement}) == 3,
          "same-batch first-owner count");
    model.refitLocal({query}, {replacement}, 1);
    reference.refit({first}, {owned});
    check(model.fittedObservations() == 1 && model.hasFittedObservation(first),
          "earliest matching archive row was not selected");
    check(!model.hasFittedObservation(second),
          "radius-sorted order replaced insertion-order ownership");
    V held(3);
    held << 1.25, .35, .45;
    const auto expected = reference.evaluate({held}).front();
    auto compare = [&] {
        const auto actual = model.evaluate({held}).front();
        check(std::abs(actual.energy - expected.energy) < 1e-12,
              "duplicate replaced the first measured energy");
        check((actual.gradient - expected.gradient).norm() < 1e-12,
              "duplicate replaced the first measured gradient");
    };
    compare();
    check(model.addObservations({query}, {replacement}) == 0,
          "duplicate inserted after fitting");
    check(model.fittedObservations() == 1,
          "duplicate invalidated an unchanged fitted posterior");
    compare();
}

void verifySeparatedGeometryCost()
{
    for (int boundary: {0, 1}) {
        const auto config = configuration(boundary);
        const MassMetric metric(V::Ones(6), V::Zero(6));
        LineIntegralGPModel model(parameters(), config, metric);
        constexpr std::size_t count = 10000, batchSize = 500;
        const auto before = model.observationIdentityComparisons();
        for (std::size_t batch = 0; batch < count; batch += batchSize) {
            std::vector<V> points;
            std::vector<PotentialEvaluation> values;
            for (std::size_t j = batch; j < batch + batchSize; ++j) {
                V point(6);
                point << .1 + .001 * double(j), .2, .3, 1.2, -.5, .7;
                points.push_back(point);
                values.push_back({double(j), V::Zero(6)});
            }
            check(model.addObservations(points, values) == batchSize,
                  "separated geometry batch lost observations");
            check(model.observations() == Eigen::Index(batch + batchSize),
                  "separated archive size");
            for (const auto& point: points)
                check(model.hasObservation(point),
                      "separated geometry membership");
        }
        const auto comparisons =
            model.observationIdentityComparisons() - before;
        check(comparisons < 100000,
              "separated archive performs excessive identity comparisons: " +
                  std::to_string(comparisons));
        std::cout << "boundary " << boundary << ": " << count
                  << " separated geometries, " << comparisons
                  << " identity comparisons\n";
    }
}
}  // namespace

int main()
{
    try {
        compareBoundarySequences();
        compareNontransitiveOwnership();
        compareRadiusCollisions();
        verifyEarliestValues();
        verifySeparatedGeometryCost();
        std::cout << checks << " observation-index ownership checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
