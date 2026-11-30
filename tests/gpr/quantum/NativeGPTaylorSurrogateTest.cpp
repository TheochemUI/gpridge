// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <iostream>
#include <limits>

#include "gpr/quantum/NativeGPPath.h"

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
double remainder(const V& r)
{
    return .2 * std::pow(r[0], 3) + .15 * r[0] * r[1] * r[1] +
           .05 * std::pow(r[2], 4);
}
V remainderGradient(const V& r)
{
    return (V(3) << .6 * r[0] * r[0] + .15 * r[1] * r[1], .3 * r[0] * r[1],
            .2 * std::pow(r[2], 3))
        .finished();
}
M remainderHessian(const V& r)
{
    M result = M::Zero(3, 3);
    result(0, 0) = 1.2 * r[0];
    result(0, 1) = result(1, 0) = .3 * r[1];
    result(1, 1) = .3 * r[0];
    result(2, 2) = .6 * r[2] * r[2];
    return result;
}
struct PolynomialModel {
    V reference;
    bool fitted{};
    std::size_t fits{}, referencePredictions{}, preparations{};
    explicit PolynomialModel(V anchor) : reference(std::move(anchor)) { }
    double scale() const
    {
        return 1 + .25 * fits;
    }
    V linear() const
    {
        return (V(3) << 1. + fits, -2. * fits, .5 + fits).finished();
    }
    M quadratic() const
    {
        M result = M::Zero(3, 3);
        result.diagonal() << 4. + fits, -5. + 2 * fits, 1.5 + 3 * fits;
        result(0, 1) = result(1, 0) = .2 * fits;
        return result;
    }
    void addObservations(const std::vector<V>& points,
                         const std::vector<PotentialEvaluation>&)
    {
        if (!points.empty()) fitted = false;
    }
    void refitLocal(const std::vector<V>&,
                    const std::vector<PotentialEvaluation>&, std::size_t)
    {
        ++fits;
        fitted = true;
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& points)
    {
        if (!points.empty() && !fitted)
            throw std::logic_error("Polynomial observations require fitting");
        std::vector<PotentialEvaluation> result;
        for (const auto& q: points) {
            if ((q.array() == reference.array()).all()) ++referencePredictions;
            const V r = q - reference;
            result.push_back({100. + 2 * fits + linear().dot(r) +
                                  .5 * r.dot(quadratic() * r) +
                                  scale() * remainder(r),
                              V(linear() + quadratic() * r +
                                scale() * remainderGradient(r))});
        }
        return result;
    }
    std::function<bool(const V&, V&)> prepareHessian(const V& q)
    {
        if (!fitted) return {};
        ++preparations;
        const M hessian =
            quadratic() + scale() * remainderHessian(q - reference);
        return [hessian](const V& direction, V& result) {
            result = hessian * direction;
            return true;
        };
    }
};
}  // namespace

int main()
{
    try {
        const V masses = (V(3) << 4., 9., 16.).finished();
        const V origin = (V(3) << .25, -.5, .75).finished();
        const V reference = (V(3) << 1.2, -.3, -.4).finished();
        const MassMetric metric(masses, origin);
        const double nativeEnergy = 7.25;
        const V nativeGradient = (V(3) << 2e-9, -3e-9, 4e-9).finished();
        const M nativeHessian =
            (M(3, 3) << -2., .1, 0., .1, 3., 0., 0., 0., 5.).finished();
        const PotentialEvaluation nativeReference{nativeEnergy, nativeGradient};
        auto expected = [&](const V& x, double scale) {
            const V delta = x - reference;
            const V r = metric.roots().cwiseProduct(delta);
            return PotentialEvaluation{
                nativeEnergy + nativeGradient.dot(delta) +
                    .5 * delta.dot(nativeHessian * delta) +
                    scale * remainder(r),
                V(nativeGradient + nativeHessian * delta +
                  scale * metric.roots().cwiseProduct(remainderGradient(r)))};
        };
        auto expectedHessian = [&](const V& x, double scale) -> M {
            const V r = metric.roots().cwiseProduct(x - reference);
            return nativeHessian + scale * metric.roots().asDiagonal() *
                                       remainderHessian(r) *
                                       metric.roots().asDiagonal();
        };
        std::size_t nativeCalls = 0, physicalHessianCalls = 0;
        PathPotential native;
        native.evaluate = [&](const V& x) {
            ++nativeCalls;
            return expected(x, 1.25);
        };
        native.hessian = [&](const V& x) {
            ++physicalHessianCalls;
            return expectedHessian(x, 1.25);
        };
        PolynomialModel model(metric.weighted(reference));
        NativeGPPath owner(model, metric, native, 4, 1);
        rejects([&] { owner.taylorSurrogatePotential(nativeReference); },
                "Taylor surrogates require an installed native curvature "
                "reference");
        owner.calibrateSearchCurvature(reference, nativeHessian);
        const auto taylor = owner.taylorSurrogatePotential(nativeReference);
        check(!taylor.hessian && bool(taylor.searchHessian),
              "Taylor search curvature cannot own a physical fluctuation "
              "Hessian");
        check(taylor.evaluateBatch({}).empty() && nativeCalls == 0 &&
                  physicalHessianCalls == 0 && model.fits == 0,
              "Creating an empty Taylor prediction cannot evaluate any "
              "potential");
        rejects([&] { taylor.evaluate(reference); },
                "Taylor predictions retain the native-observation fitting "
                "lifecycle");
        const auto physical = owner.potential();
        const V query = reference + (V(3) << .07, -.04, .025).finished();
        physical.evaluateBatch({reference, query});
        const auto before = nativeCalls;
        const auto atReference = taylor.evaluate(reference);
        check(
            atReference.energy == nativeEnergy &&
                (atReference.gradient.array() == nativeGradient.array()).all(),
            "Taylor reference energy and physical gradient must equal native "
            "labels exactly");
        check(model.fits == 1 && owner.fits() == 1,
              "The first Taylor prediction must fit the owned native "
              "observations");
        const auto cachedReferencePredictions = model.referencePredictions;
        const auto predicted = taylor.evaluate(query);
        const auto exact = expected(query, model.scale());
        check(std::abs(predicted.energy - exact.energy) < 1e-12 &&
                  (predicted.gradient - exact.gradient).norm() < 1e-12,
              "Native jet replacement must retain independent polynomial "
              "variation");
        taylor.evaluate(query);
        check(model.referencePredictions == cachedReferencePredictions &&
                  owner.referenceSearchHessians() == 1,
              "A fixed fit must reuse the GP reference energy, gradient and "
              "curvature");
        const auto batch = taylor.evaluateBatch({query, reference});
        check(batch.size() == 2 && batch[1].energy == nativeEnergy &&
                  (batch[1].gradient.array() == nativeGradient.array()).all(),
              "Taylor batch predictions must share the same exact native jet");
        const M atReferenceHessian = taylor.searchHessian(reference);
        check((atReferenceHessian - nativeHessian).norm() < 1e-12,
              "Taylor reference curvature must equal the native physical "
              "Hessian");
        Eigen::SelfAdjointEigenSolver<M> eig(atReferenceHessian);
        check(eig.info() == Eigen::Success &&
                  (eig.eigenvalues().array() < 0).count() == 1,
              "The scalar Taylor surrogate must retain the native index-one "
              "reference");
        const M queryHessian = taylor.searchHessian(query);
        check((queryHessian - expectedHessian(query, model.scale())).norm() <
                  1e-12,
              "Taylor search curvature must retain the GP Hessian variation");
        constexpr double step = 1e-5;
        V energyDifference(3);
        M gradientDifference(3, 3);
        for (Eigen::Index axis = 0; axis < 3; ++axis) {
            const V offset = step * V::Unit(3, axis);
            const auto probes =
                taylor.evaluateBatch({V(query + offset), V(query - offset)});
            energyDifference[axis] =
                (probes[0].energy - probes[1].energy) / (2 * step);
            gradientDifference.col(axis) =
                (probes[0].gradient - probes[1].gradient) / (2 * step);
        }
        check((energyDifference - predicted.gradient).norm() < 1e-8,
              "Taylor energy finite differences must equal its physical "
              "gradient");
        check(
            (gradientDifference - queryHessian).norm() < 1e-7,
            "Taylor gradient finite differences must equal its search Hessian");
        check(nativeCalls == before && physicalHessianCalls == 0,
              "Taylor scalar, gradient and Hessian predictions cannot call "
              "native callbacks");

        const V newPoint = reference + (V(3) << -.1, .05, -.03).finished();
        physical.evaluate(newPoint);
        const auto afterObservation = nativeCalls;
        check(!model.fitted,
              "Native observations must invalidate the polynomial posterior");
        taylor.searchHessian(query);
        const auto referenceCount = model.referencePredictions;
        const auto refitted = taylor.evaluate(query);
        const auto refittedExact = expected(query, model.scale());
        check(model.fits == 2 && owner.referenceSearchHessians() == 2 &&
                  model.referencePredictions == referenceCount + 1,
              "A refit must refresh both the reference jet and curvature "
              "correction");
        check(std::abs(refitted.energy - refittedExact.energy) < 1e-12 &&
                  (refitted.gradient - refittedExact.gradient).norm() < 1e-12 &&
                  std::abs(refitted.energy - predicted.energy) > 1e-8,
              "Taylor predictions must use the refitted higher-order GP "
              "variation");
        const auto refittedReference = taylor.evaluate(reference);
        check(refittedReference.energy == nativeEnergy &&
                  (refittedReference.gradient.array() == nativeGradient.array())
                      .all() &&
                  (taylor.searchHessian(reference) - nativeHessian).norm() <
                      1e-12,
              "Refitting cannot change the native reference energy, gradient "
              "or Hessian");
        check(nativeCalls == afterObservation && physicalHessianCalls == 0,
              "Refreshing the native jet cannot request native values or "
              "Hessians");
        const auto plain = owner.surrogatePotential().evaluate(reference);
        check(plain.energy != nativeEnergy,
              "The existing scalar GP potential must retain its unmodified "
              "behavior");
        check(
            (physical.hessian(query) - expectedHessian(query, 1.25)).norm() <
                    1e-12 &&
                physicalHessianCalls == 1,
            "The existing physical Hessian callback must remain native-owned");

        auto invalid = nativeReference;
        invalid.gradient = V::Zero(2);
        rejects([&] { owner.taylorSurrogatePotential(invalid); },
                "Taylor reference gradients must match physical dimensions");
        invalid = nativeReference;
        invalid.energy = std::numeric_limits<double>::infinity();
        rejects([&] { owner.taylorSurrogatePotential(invalid); },
                "Taylor reference energies must be finite");
        invalid = nativeReference;
        invalid.gradient[0] = std::numeric_limits<double>::quiet_NaN();
        rejects([&] { owner.taylorSurrogatePotential(invalid); },
                "Taylor reference gradients must be finite");
        rejects([&] { taylor.evaluate(V::Zero(2)); },
                "Taylor query dimensions must match the physical reference");
        V nonfinite = query;
        nonfinite[0] = std::numeric_limits<double>::infinity();
        rejects([&] { taylor.evaluate(nonfinite); },
                "Taylor query coordinates must be finite");
        owner.calibrateSearchCurvature(reference,
                                       M(nativeHessian + M::Identity(3, 3)));
        rejects([&] { taylor.evaluate(reference); },
                "A Taylor potential cannot attach old native labels to a "
                "replaced calibration");
        rejects([&] { taylor.searchHessian(reference); },
                "A Taylor search Hessian must retain its bound calibration");
        const auto replaced = owner.taylorSurrogatePotential(nativeReference);
        check(replaced.evaluate(reference).energy == nativeEnergy &&
                  (replaced.searchHessian(reference) - nativeHessian -
                   M::Identity(3, 3))
                          .norm() < 1e-12,
              "A recreated Taylor potential must honor its replacement native "
              "jet");
        check(nativeCalls == afterObservation && physicalHessianCalls == 1,
              "Calibration replacement and invalid inputs cannot create native "
              "calls");
        std::cout << checks
                  << " native Taylor jet, physical derivative, cache and "
                     "ownership checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
