// SPDX-License-Identifier: MIT
#include <iostream>
#include <limits>

#include "gpr/quantum/NativeGPPath.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct ReferenceModel {
    std::vector<V> archive;
    std::size_t fits{}, prepared{};
    M base, variation;
    void addObservations(const std::vector<V>& q,
                         const std::vector<PotentialEvaluation>&)
    {
        archive.insert(archive.end(), q.begin(), q.end());
    }
    void refitLocal(const std::vector<V>&,
                    const std::vector<PotentialEvaluation>&, std::size_t)
    {
        ++fits;
    }
    std::function<bool(const V&, V&)> prepareHessian(const V& q)
    {
        ++prepared;
        const M h = base + q[0] * variation +
                    double(fits) * M::Identity(q.size(), q.size());
        return [h](const V& direction, V& result) {
            result = h * direction;
            return true;
        };
    }
};
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool yes, const char* message) {
            ++checks;
            if (!yes) throw std::runtime_error(message);
        };
        auto refuses = [&](const auto& call) {
            bool no = false;
            try {
                call();
            } catch (const std::invalid_argument&) {
                no = true;
            }
            check(no, "Invalid search reference must be rejected");
        };
        V masses(3), origin(3), reference(3), query(3);
        masses << 1, 4, 9;
        origin << .2, -.3, .4;
        reference << .5, .1, -.2;
        query << .8, -.4, .3;
        MassMetric metric(masses, origin);
        M nativeH = M::Zero(3, 3);
        nativeH.diagonal() << -4, 3, 5;
        nativeH(0, 1) = nativeH(1, 0) = .2;
        std::size_t nativeCalls = 0, physicalCalls = 0;
        PathPotential native;
        native.evaluate = [&](const V& x) {
            ++nativeCalls;
            return PotentialEvaluation{.5 * x.dot(nativeH * x), V(nativeH * x)};
        };
        native.hessian = [&](const V&) {
            ++physicalCalls;
            return nativeH;
        };
        ReferenceModel model;
        model.base = M::Identity(3, 3);
        model.variation = M::Zero(3, 3);
        model.variation.diagonal() << .3, .4, .5;
        NativeGPPath owner(model, metric, native, 4, 1);
        check(!owner.hasSearchCurvatureReference(),
              "Reference calibration must be disabled by default");
        owner.calibrateSearchCurvature(reference, nativeH);
        check(owner.hasSearchCurvatureReference() && nativeCalls == 0 &&
                  physicalCalls == 0 && model.prepared == 0,
              "Installing a search reference must not perform any native or GP "
              "call");
        auto potential = owner.potential();
        const std::vector<V> points{reference, query, V::Zero(3)};
        const auto measured = potential.evaluateBatch(points);
        for (std::size_t j = 0; j < points.size(); ++j) {
            check(measured[j].energy == .5 * points[j].dot(nativeH * points[j]),
                  "Calibration must preserve native energies");
            check((measured[j].gradient - nativeH * points[j]).norm() == 0,
                  "Calibration must preserve native gradients");
        }
        check((potential.searchHessian(reference) - nativeH).norm() < 1e-13,
              "The search matrix at its reference must equal the native "
              "reference Hessian");
        check(owner.searchHessians() == 2 &&
                  owner.referenceSearchHessians() == 1 && model.prepared == 2,
              "Both query and reference GP Hessians must be counted");
        const M expected =
            nativeH +
            metric.roots().asDiagonal() *
                M((metric.weighted(query)[0] - metric.weighted(reference)[0]) *
                  model.variation) *
                metric.roots().asDiagonal();
        check((potential.searchHessian(query) - expected).norm() < 1e-13,
              "Calibrated search curvature must retain the GP curvature "
              "difference in physical units");
        check(owner.searchHessians() == 3 &&
                  owner.referenceSearchHessians() == 1 && model.fits == 1,
              "A fixed posterior must reuse its reference offset");
        check(
            (potential.hessian(query) - nativeH).norm() == 0 &&
                physicalCalls == 1,
            "Search calibration must not replace the native physical Hessian");
        potential.evaluate(V::Ones(3));
        check((potential.searchHessian(query) - expected).norm() < 1e-13,
              "Refitting must recompute the reference offset when the GP "
              "Hessian changes");
        check(owner.searchHessians() == 5 &&
                  owner.referenceSearchHessians() == 2 && model.prepared == 5 &&
                  model.fits == 2,
              "Each fitted posterior must own its reference GP Hessian");
        check(
            nativeCalls == 4 && model.archive.size() == 4,
            "Reference curvature queries must not create native observations");
        for (std::size_t j = 0; j < points.size(); ++j)
            check(
                (model.archive[j] - metric.weighted(points[j])).norm() < 1e-14,
                "Calibration must preserve every native observation");

        const M anotherH = nativeH + 2 * M::Identity(3, 3);
        owner.calibrateSearchCurvature(query, anotherH);
        check((potential.searchHessian(query) - anotherH).norm() < 1e-13,
              "Recalibration must replace the search reference");
        check(owner.searchHessians() == 7 &&
                  owner.referenceSearchHessians() == 3 && model.fits == 2 &&
                  nativeCalls == 4,
              "Recalibration must invalidate only the cached GP reference "
              "correction");
        refuses([&] { owner.calibrateSearchCurvature(V::Zero(2), nativeH); });
        refuses([&] {
            owner.calibrateSearchCurvature(reference, M::Identity(2, 2));
        });
        V invalid = reference;
        invalid[0] = std::numeric_limits<double>::quiet_NaN();
        refuses([&] { owner.calibrateSearchCurvature(invalid, nativeH); });
        M invalidH = nativeH;
        invalidH(0, 0) = std::numeric_limits<double>::infinity();
        refuses([&] { owner.calibrateSearchCurvature(reference, invalidH); });
        invalidH = nativeH;
        invalidH(0, 1) += .01;
        refuses([&] { owner.calibrateSearchCurvature(reference, invalidH); });
        check((potential.searchHessian(query) - anotherH).norm() < 1e-13,
              "Rejected calibration input must preserve the valid reference");
        check(owner.referenceSearchHessians() == 3 && model.prepared == 8 &&
                  owner.searchHessians() == 8,
              "Rejected calibration input must not invalidate the reference "
              "cache");
        std::cout << checks
                  << " native reference calibration, refit invalidation, "
                     "physical units and ownership checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
