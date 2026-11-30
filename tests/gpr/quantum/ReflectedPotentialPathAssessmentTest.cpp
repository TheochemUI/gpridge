// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/ReflectedPotentialPath.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

namespace {
std::size_t checks{};
void check(bool condition, const char* message)
{
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
void near(double actual, double expected, const char* message)
{
    check(
        std::abs(actual - expected) <= 2e-13 * std::max(1., std::abs(expected)),
        message);
}
template <class Operation>
void rejects(Operation operation, const char* message)
{
    bool rejected = false;
    try {
        operation();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, message);
}
void geometryMatches(const PotentialPathResult& result,
                     const std::vector<V>& half, const MassMetric& metric)
{
    check(result.path.size() == 2 * half.size() &&
              result.physicalPath.size() == 2 * half.size(),
          "Assessment must reconstruct the full reflected ring");
    for (std::size_t j = 0; j < result.path.size(); ++j) {
        const auto index = j < half.size() ? j : 2 * half.size() - 1 - j;
        check((result.path[j].array() == half[index].array()).all(),
              "Assessment must preserve exact supplied mass coordinates");
        const V physical = metric.physical(half[index]);
        check(
            (result.physicalPath[j].array() == physical.array()).all(),
            "Physical reconstruction must use the unchanged mass coordinates");
    }
}
void noEvaluations(const PotentialPathResult& result)
{
    check(
        result.evaluations == 0 && result.batchEvaluations == 0 &&
            result.hessianEvaluations == 0 &&
            result.searchHessianEvaluations == 0 && result.iterations == 0 &&
            result.acceptedSteps == 0 && result.fluctuationSegments.empty(),
        "Assessment must not count evaluations, search steps or fluctuations");
}
}  // namespace

int main()
{
    try {
        const V masses = (V(2) << 2., 7.).finished();
        const V roots = masses.array().sqrt();
        const V origin = (V(2) << 1.125, -2.25).finished();
        const V center = (V(2) << -.25, .75).finished();
        const MassMetric metric(masses, origin);
        const M stiffness = (M(2, 2) << 2., .3, .3, 5.).finished();
        auto quadratic = [&](const V& x) {
            const V delta = x - center;
            return PotentialEvaluation{.125 + .5 * delta.dot(stiffness * delta),
                                       V(stiffness * delta)};
        };
        const std::vector<V> half{(V(2) << .3, -.7).finished(),
                                  (V(2) << -.4, .2).finished(),
                                  (V(2) << .9, .8).finished()};
        const auto original = half;
        std::vector<PotentialEvaluation> values;
        for (const auto& q: half)
            values.push_back(quadratic(metric.physical(q)));
        PathConstraints zeroGauge;
        zeroGauge.target = V::Zero(0);
        zeroGauge.normals.assign(half.size(), M(2, 0));
        PotentialPathOptions options;
        options.duration = 4.25;
        options.hbar = 2.5;
        options.energyShift = .375;
        options.forceTolerance = 1e-12;
        options.maximumIterations = 0;
        const auto assessed = assessReflectedPotentialPath(half, metric, values,
                                                           zeroGauge, options);
        geometryMatches(assessed, half, metric);
        noEvaluations(assessed);
        check(!assessed.converged && !assessed.fullStationarityQualified &&
                  !assessed.conditionalStationarityQualified,
              "Nonstationary supplied values cannot qualify convergence");
        std::vector<V> full = half;
        for (auto j = half.size(); j > 0; --j)
            full.push_back(half[j - 1]);
        const double h = options.duration / full.size();
        double action = 0, force = 0;
        for (std::size_t j = 0; j < full.size(); ++j) {
            const auto previous = (j + full.size() - 1) % full.size();
            const auto next = (j + 1) % full.size();
            const V x = origin + full[j].cwiseQuotient(roots);
            const auto value = quadratic(x);
            const V residual =
                value.gradient.cwiseQuotient(roots) +
                (2 * full[j] - full[previous] - full[next]) / (h * h);
            force = std::max(force, residual.norm());
            action += h * (value.energy - options.energyShift) +
                      (full[next] - full[j]).squaredNorm() / (2 * h);
            check((assessed.fullGradient[j] - residual).norm() < 1e-12,
                  "Assessment gradients must match independent full-ring "
                  "equations");
            check(
                (assessed.conditionalGradient[j] - residual).norm() < 1e-12,
                "Conditional residuals must retain the full supplied gradient");
            near(assessed.energies[j], value.energy,
                 "Assessment must retain supplied physical energies");
        }
        near(assessed.fullForce, force,
             "Assessment force must match independent full-ring residuals");
        near(assessed.action, action,
             "Assessment action must match independent full-ring action");
        near(assessed.actionOverHbar, action / options.hbar,
             "Assessment must apply the supplied action unit");
        std::size_t nativeCalls = 0;
        PathPotential potential;
        potential.evaluate = [&](const V& x) {
            ++nativeCalls;
            return quadratic(x);
        };
        potential.hessian = [](const V&) -> M {
            throw std::runtime_error(
                "Zero-iteration comparison cannot request curvature");
        };
        const auto optimized = optimizeReflectedPotentialPath(
            half, metric, potential, zeroGauge, options);
        check(
            nativeCalls == half.size() && optimized.evaluations == nativeCalls,
            "Zero-iteration optimizer comparison must count its native values");
        near(assessed.fullForce, optimized.fullForce,
             "Supplied-value and optimizer residuals must agree");
        near(assessed.action, optimized.action,
             "Supplied-value and optimizer actions must agree");
        for (std::size_t j = 0; j < half.size(); ++j)
            check((half[j].array() == original[j].array()).all(),
                  "Assessment must leave caller-owned coordinates unchanged");

        const V equilibrium = roots.cwiseProduct(center - origin);
        const std::vector<V> stationary(half.size(), equilibrium);
        std::vector<PotentialEvaluation> stationaryValues;
        for (const auto& q: stationary)
            stationaryValues.push_back(quadratic(metric.physical(q)));
        PathConstraints gauge;
        gauge.normals.assign(half.size(), M::Zero(2, 1));
        gauge.target = V::Zero(1);
        for (std::size_t j = 0; j < half.size(); ++j) {
            gauge.normals[j](0, 0) = 1 / std::sqrt(double(half.size()));
            gauge.target += gauge.normals[j].transpose() * stationary[j];
        }
        const auto feasible = assessReflectedPotentialPath(
            stationary, metric, stationaryValues, gauge, options);
        check(feasible.converged && feasible.fullStationarityQualified &&
                  feasible.conditionalStationarityQualified &&
                  feasible.failure.empty(),
              "Feasible stationary supplied values must qualify convergence");
        near(feasible.fullForce, 0.,
             "Uniform quadratic minimum must have zero residual");
        near(feasible.constraintResidual, 0.,
             "Stationary gauge must be feasible");
        near(feasible.action, options.duration * (.125 - options.energyShift),
             "Uniform stationary action must retain the physical energy shift");
        geometryMatches(feasible, stationary, metric);
        noEvaluations(feasible);

        auto infeasibleGauge = gauge;
        infeasibleGauge.target[0] += .25;
        const auto infeasible = assessReflectedPotentialPath(
            stationary, metric, stationaryValues, infeasibleGauge, options);
        check(!infeasible.converged && !infeasible.fullStationarityQualified &&
                  !infeasible.conditionalStationarityQualified &&
                  !infeasible.failure.empty() &&
                  infeasible.fullForce <= options.forceTolerance,
              "Gauge infeasibility must prevent convergence at a stationary "
              "potential");
        near(infeasible.constraintResidual, .25,
             "Assessment must measure the supplied gauge violation without "
             "projection");
        near(infeasible.action, feasible.action,
             "Gauge assessment must not change the supplied action");
        geometryMatches(infeasible, stationary, metric);
        noEvaluations(infeasible);

        auto badValues = values;
        badValues.pop_back();
        rejects(
            [&] {
                assessReflectedPotentialPath(half, metric, badValues, zeroGauge,
                                             options);
            },
            "Mismatched supplied value counts must be rejected");
        badValues = values;
        badValues[0].gradient = V::Zero(1);
        rejects(
            [&] {
                assessReflectedPotentialPath(half, metric, badValues, zeroGauge,
                                             options);
            },
            "Mismatched physical gradient dimensions must be rejected");
        badValues = values;
        badValues[0].energy = std::numeric_limits<double>::infinity();
        rejects(
            [&] {
                assessReflectedPotentialPath(half, metric, badValues, zeroGauge,
                                             options);
            },
            "Nonfinite supplied energies must be rejected");
        badValues = values;
        badValues[0].gradient[0] = std::numeric_limits<double>::quiet_NaN();
        rejects(
            [&] {
                assessReflectedPotentialPath(half, metric, badValues, zeroGauge,
                                             options);
            },
            "Nonfinite supplied gradients must be rejected");
        auto badPath = half;
        badPath[0][0] = std::numeric_limits<double>::quiet_NaN();
        rejects(
            [&] {
                assessReflectedPotentialPath(badPath, metric, values, zeroGauge,
                                             options);
            },
            "Nonfinite supplied coordinates must be rejected");
        auto badGauge = gauge;
        badGauge.normals[0](0, 0) *= 2.;
        rejects(
            [&] {
                assessReflectedPotentialPath(half, metric, values, badGauge,
                                             options);
            },
            "Nonorthonormal gauge columns must be rejected");
        badGauge = zeroGauge;
        badGauge.normals[0] = M(1, 0);
        rejects(
            [&] {
                assessReflectedPotentialPath(half, metric, values, badGauge,
                                             options);
            },
            "Mismatched gauge dimensions must be rejected");
        auto badOptions = options;
        badOptions.retainQuadratic = true;
        rejects(
            [&] {
                assessReflectedPotentialPath(half, metric, values, zeroGauge,
                                             badOptions);
            },
            "Fluctuation retention must be rejected by primitive assessment");
        badOptions = options;
        badOptions.harmonicReferenceHessian = M::Identity(2, 2);
        rejects(
            [&] {
                assessReflectedPotentialPath(half, metric, values, zeroGauge,
                                             badOptions);
            },
            "Reference-discretized actions must be rejected by primitive "
            "assessment");
        badOptions = options;
        badOptions.duration = 0.;
        rejects(
            [&] {
                assessReflectedPotentialPath(half, metric, values, zeroGauge,
                                             badOptions);
            },
            "Nonpositive duration must be rejected");

        std::cout << checks
                  << " reflected supplied-value, full-ring, exact-coordinate "
                     "and gauge checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
