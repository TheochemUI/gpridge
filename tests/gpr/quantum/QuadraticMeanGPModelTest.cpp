// SPDX-License-Identifier: MIT
#include <iostream>
#include <limits>

#include "gpr/quantum/NativeGPPath.h"
#include "gpr/quantum/QuadraticMeanGPModel.h"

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
template <class Operation>
void rejects(Operation operation, const char* message)
{
    bool rejected = false;
    try {
        operation();
    } catch (const std::logic_error&) {
        rejected = true;
    }
    check(rejected, message);
}
V reference()
{
    return (V(2) << 1.25, -.75).finished();
}
V meanGradient()
{
    return (V(2) << .5, -.25).finished();
}
M meanHessian()
{
    return (M(2, 2) << 2., .3, .3, -1.5).finished();
}
PotentialEvaluation residualValue(const V& q)
{
    const double a = q[0] - 1.25, b = q[1] + .75;
    return {.2 * a * a * a + .4 * a * b + .1 * std::pow(b, 4),
            (V(2) << .6 * a * a + .4 * b, .4 * a + .4 * b * b * b).finished()};
}
PotentialEvaluation nativeValue(const V& q)
{
    const double a = q[0] - 1.25, b = q[1] + .75;
    return {3.5 + .5 * a - .25 * b + a * a + .7 * a * b - .75 * b * b +
                .2 * a * a * a + .1 * std::pow(b, 4),
            (V(2) << .5 + 2 * a + .7 * b + .6 * a * a,
             -.25 + .7 * a - 1.5 * b + .4 * b * b * b)
                .finished()};
}
M nativeHessian(const V& q)
{
    const double a = q[0] - 1.25, b = q[1] + .75;
    return (M(2, 2) << 2 + 1.2 * a, .7, .7, -1.5 + 1.2 * b * b).finished();
}
struct PolynomialModel {
    struct PointVariance {
        double energy{}, massGradientTrace{}, cartesianGradientTrace{};
    };
    std::vector<V> points, lastTargets, lastRequired;
    std::vector<PotentialEvaluation> values;
    std::size_t comparisons{}, fits{}, lastBudget{};
    bool fitted{};

    bool nativeObservation(const V& q, PotentialEvaluation& value) const
    {
        for (std::size_t j = 0; j < points.size(); ++j)
            if ((points[j].array() == q.array()).all()) {
                value = values[j];
                return true;
            }
        return false;
    }
    std::size_t addObservations(const std::vector<V>& q,
                                const std::vector<PotentialEvaluation>& input)
    {
        const auto before = points.size();
        for (std::size_t j = 0; j < q.size(); ++j) {
            PotentialEvaluation existing;
            ++comparisons;
            if (nativeObservation(q[j], existing)) continue;
            points.push_back(q[j]);
            values.push_back(input[j]);
            fitted = false;
        }
        return points.size() - before;
    }
    void refitLocal(const std::vector<V>& q,
                    const std::vector<PotentialEvaluation>& input,
                    std::size_t maximumSites)
    {
        if (q.empty() || q.size() > maximumSites)
            throw std::invalid_argument("Native fitting budget is invalid");
        addObservations(q, input);
        fitted = true;
        ++fits;
    }
    void refitArchivedLocal(const std::vector<V>& targets,
                            const std::vector<V>& required,
                            std::size_t maximumSites)
    {
        if (required.size() > maximumSites)
            throw std::invalid_argument("Required sites exceed budget");
        for (const auto& q: required) {
            PotentialEvaluation value;
            if (!nativeObservation(q, value))
                throw std::invalid_argument("Required native owner is absent");
        }
        lastTargets = targets;
        lastRequired = required;
        lastBudget = maximumSites;
        fitted = true;
        ++fits;
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
    {
        if (!q.empty() && !fitted)
            throw std::logic_error("Residual observations require fitting");
        std::vector<PotentialEvaluation> result;
        for (const auto& point: q)
            result.push_back(residualValue(point));
        return result;
    }
    std::function<bool(const V&, V&)> prepareHessian(const V& q)
    {
        if (!fitted) return {};
        const double a = q[0] - 1.25, b = q[1] + .75;
        const M hessian = (M(2, 2) << 1.2 * a, .4, .4, 1.2 * b * b).finished();
        return [hessian](const V& direction, V& result) {
            result = hessian * direction;
            return true;
        };
    }
    std::vector<PointVariance> posteriorPointVariance(const std::vector<V>& q)
    {
        if (!q.empty() && !fitted) throw std::logic_error("Unfitted variance");
        return std::vector<PointVariance>(q.size(), {.125, .5, 1.5});
    }
    std::size_t observations() const
    {
        return points.size();
    }
    std::size_t fittedObservations() const
    {
        return fitted ? points.size() : 0;
    }
    std::size_t observationIdentityComparisons() const
    {
        return comparisons;
    }
    bool hasFittedObservation(const V& q) const
    {
        PotentialEvaluation value;
        return fitted && nativeObservation(q, value);
    }
    double nearestNativeDistance(const V& q) const
    {
        double distance = std::numeric_limits<double>::infinity();
        for (const auto& point: points)
            distance = std::min(distance, (point - q).norm());
        return distance;
    }
    bool hyperparametersConverged() const
    {
        return fitted;
    }
    std::size_t directionalPairTiles() const
    {
        return 13;
    }
    bool hasConditionedResidual() const
    {
        return false;
    }
};
}  // namespace

int main()
{
    try {
        PolynomialModel residual;
        QuadraticMeanGPModel model(residual, reference(), 3.5, meanGradient(),
                                   meanHessian());
        const V a = reference() + (V(2) << .2, -.3).finished(),
                b = reference() + (V(2) << -.4, .6).finished(),
                c = reference() + (V(2) << .7, .3).finished(),
                query = reference() + (V(2) << .35, -.4).finished();
        const std::vector<V> initial{a, b};
        const std::vector<PotentialEvaluation> returned{nativeValue(a),
                                                        nativeValue(b)};
        check(model.addObservations(initial, returned) == 2,
              "Native sites must enter the residual fit once");
        check(model.observations() == 2 && model.fittedObservations() == 0,
              "Native ownership must remain distinct from fitted state");
        for (std::size_t j = 0; j < initial.size(); ++j) {
            const auto expected = residualValue(initial[j]);
            check(
                std::abs(residual.values[j].energy - expected.energy) < 1e-13 &&
                    (residual.values[j].gradient - expected.gradient).norm() <
                        1e-13,
                "Underlying fitting targets must subtract the entire "
                "deterministic mean");
            PotentialEvaluation owned;
            check(
                model.nativeObservation(initial[j], owned) &&
                    owned.energy == returned[j].energy &&
                    (owned.gradient.array() == returned[j].gradient.array())
                        .all(),
                "Native observation lookup must return exact original labels");
        }
        rejects([&] { model.evaluate({query}); },
                "New native labels cannot bypass the fitting lifecycle");
        rejects([&] { model.posteriorPointVariance({query}); },
                "Unfitted residual labels cannot supply uncertainty");
        check(!model.prepareHessian(query),
              "An unfitted model cannot supply curvature");
        check(model.evaluate({}).empty() &&
                  model.posteriorPointVariance({}).empty(),
              "Empty predictions must remain empty");
        model.refitLocal(initial, returned, 4);
        const auto predicted = model.evaluate({query}).front();
        const auto exact = nativeValue(query);
        check(std::abs(predicted.energy - exact.energy) < 1e-13 &&
                  (predicted.gradient - exact.gradient).norm() < 1e-13,
              "Restored energy and gradient must equal the independent "
              "polynomial");
        check(model.ownsNativeObservation(a) && model.hasObservation(b) &&
                  !model.ownsNativeObservation(query),
              "Predictions cannot create native ownership");
        check(model.hasFittedObservation(a) &&
                  model.hyperparametersConverged() &&
                  model.directionalPairTiles() == 13 &&
                  !model.hasConditionedResidual() &&
                  model.observationIdentityComparisons() ==
                      residual.observationIdentityComparisons(),
              "Fitted-state and diagnostic APIs must forward to the residual "
              "model");
        check(
            model.nearestNativeDistance(a) == 0,
            "Native trust distance must retain the underlying geometry metric");
        const auto variance = model.posteriorPointVariance({a, query});
        const auto underlyingVariance =
            residual.posteriorPointVariance({a, query});
        for (std::size_t j = 0; j < variance.size(); ++j)
            check(variance[j].energy == underlyingVariance[j].energy &&
                      variance[j].massGradientTrace ==
                          underlyingVariance[j].massGradientTrace &&
                      variance[j].cartesianGradientTrace ==
                          underlyingVariance[j].cartesianGradientTrace,
                  "A deterministic mean must leave posterior variances "
                  "unchanged");
        const V direction = (V(2) << .2, -.6).finished();
        V response;
        const auto action = model.prepareHessian(query);
        check(bool(action) && action(direction, response),
              "A fitted residual must supply the restored Hessian action");
        check((response - nativeHessian(query) * direction).norm() < 1e-13,
              "Restored curvature must add the exact mean Hessian action");
        constexpr double step = 1e-5;
        const auto probes = model.evaluate(
            {V(query + step * direction), V(query - step * direction)});
        check(
            (response - (probes[0].gradient - probes[1].gradient) / (2 * step))
                    .norm() < 1e-8,
            "Hessian action must differentiate the restored scalar posterior");
        V invalidResponse;
        check(!action(V::Zero(1), invalidResponse),
              "Hessian actions must reject mismatched direction dimensions");
        auto contradictory = returned.front();
        contradictory.energy += 1.;
        check(model.addObservations({a}, {contradictory}) == 0,
              "Duplicate native sites cannot append residual training targets");
        PotentialEvaluation original;
        check(
            model.nativeObservation(a, original) &&
                original.energy == returned.front().energy &&
                (original.gradient.array() == returned.front().gradient.array())
                    .all(),
            "Duplicate inputs cannot replace original native labels");
        check(model.addObservations({c}, {nativeValue(c)}) == 1 &&
                  model.fittedObservations() == 0,
              "New native data must invalidate fitted predictions");
        rejects([&] { model.evaluate({query}); },
                "Invalidated restored means require refitting");
        rejects([&] { model.posteriorPointVariance({query}); },
                "Invalidated residual uncertainties require refitting");
        check(!model.prepareHessian(query),
              "Invalidated models cannot supply Hessian actions");
        model.refitArchivedLocal({a, query, c}, {c}, 3);
        check(model.fittedObservations() == 3 &&
                  model.hasFittedObservation(c) &&
                  residual.lastTargets.size() == 3 &&
                  residual.lastRequired.size() == 1 && residual.lastBudget == 3,
              "Archived-band fitting must preserve targets, owners and budget");
        check(!model.ownsNativeObservation(query),
              "Unevaluated archived-band targets cannot gain native labels");

        PolynomialModel ownedResidual;
        QuadraticMeanGPModel owned(ownedResidual, reference(), 3.5,
                                   meanGradient(), meanHessian());
        const MassMetric metric((V(2) << 4., 9.).finished(),
                                (V(2) << 1., -2.).finished());
        std::size_t nativeCalls = 0;
        PathPotential native;
        native.evaluate = [&](const V& x) {
            ++nativeCalls;
            auto value = nativeValue(metric.weighted(x));
            value.gradient = metric.roots().cwiseProduct(value.gradient);
            return value;
        };
        NativeGPPath owner(owned, metric, native, 4);
        const std::vector<V> physical{metric.physical(a), metric.physical(b)};
        const auto nativeValues = owner.potential().evaluateBatch(physical);
        const auto before = nativeCalls;
        const auto surrogate = owner.surrogatePotential();
        const auto restored = surrogate.evaluateBatch(physical);
        check(nativeCalls == before && owned.observations() == 2,
              "NativeGPPath must use restored GP predictions without native "
              "calls");
        for (std::size_t j = 0; j < physical.size(); ++j)
            check(
                std::abs(restored[j].energy - nativeValues[j].energy) < 1e-12 &&
                    (restored[j].gradient - nativeValues[j].gradient).norm() <
                        1e-12,
                "Physical prediction units must compose with NativeGPPath");
        const M expectedPhysical = metric.roots().asDiagonal() *
                                   nativeHessian(metric.weighted(physical[0])) *
                                   metric.roots().asDiagonal();
        check(
            (surrogate.searchHessian(physical[0]) - expectedPhysical).norm() <
                1e-12,
            "Physical search curvature must contain the restored mean Hessian");

        PolynomialModel empty;
        rejects(
            [&] {
                QuadraticMeanGPModel bad(empty, reference(), 3.5, V::Zero(1),
                                         meanHessian());
            },
            "Mean gradients must match reference dimensions");
        M asymmetric = meanHessian();
        asymmetric(0, 1) += .1;
        rejects(
            [&] {
                QuadraticMeanGPModel bad(empty, reference(), 3.5,
                                         meanGradient(), asymmetric);
            },
            "Mean Hessians must be symmetric");
        M nonfinite = meanHessian();
        nonfinite(0, 0) = std::numeric_limits<double>::infinity();
        rejects(
            [&] {
                QuadraticMeanGPModel bad(empty, reference(), 3.5,
                                         meanGradient(), nonfinite);
            },
            "Mean Hessians must be finite");
        rejects(
            [&] {
                QuadraticMeanGPModel bad(
                    empty, reference(),
                    std::numeric_limits<double>::quiet_NaN(), meanGradient(),
                    meanHessian());
            },
            "Mean energies must be finite");
        rejects(
            [&] {
                QuadraticMeanGPModel bad(residual, reference(), 3.5,
                                         meanGradient(), meanHessian());
            },
            "Existing absolute targets cannot become residual targets");
        rejects([&] { model.evaluate({V::Zero(3)}); },
                "Prediction dimensions must match the mean reference");
        auto malformed = nativeValue(a);
        malformed.gradient = V::Zero(1);
        rejects([&] { model.addObservations({a}, {malformed}); },
                "Native gradient dimensions must match the mean");
        check(model.observations() == 3,
              "Invalid observations must not alter native ownership");
        std::cout << checks
                  << " quadratic mean, exact native labels, derivatives and "
                     "variance checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
