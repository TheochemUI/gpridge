// SPDX-License-Identifier: MIT
#include <iostream>
#include <limits>
#include <stdexcept>

#include "gpr/quantum/NativeGPPath.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

struct RecordingModel {
    std::vector<V> archive, anchors;
    std::vector<PotentialEvaluation> values, anchorValues;
    std::size_t fits{}, budget{};
    M hessian;

    void addObservations(const std::vector<V>& q,
                         const std::vector<PotentialEvaluation>& observed)
    {
        archive.insert(archive.end(), q.begin(), q.end());
        values.insert(values.end(), observed.begin(), observed.end());
    }

    void refitLocal(const std::vector<V>& q,
                    const std::vector<PotentialEvaluation>& observed,
                    std::size_t maximumSites)
    {
        ++fits;
        anchors = q;
        anchorValues = observed;
        budget = maximumSites;
    }

    std::function<bool(const V&, V&)> prepareHessian(const V&)
    {
        return [this](const V& direction, V& result) {
            result = hessian * direction;
            return true;
        };
    }
};

int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool condition, const char* message) {
            ++checks;
            if (!condition) throw std::runtime_error(message);
        };
        V masses(3), origin(3);
        masses << 1, 4, 9;
        origin << .2, -.3, .4;
        MassMetric metric(masses, origin);
        M physical = M::Zero(3, 3);
        physical.diagonal() << -2, 3, 5;
        physical(0, 1) = physical(1, 0) = .4;
        PathPotential native;
        native.evaluate = [&](const V& x) {
            return PotentialEvaluation{.5 * x.dot(physical * x),
                                       V(physical * x)};
        };
        native.hessian = [&](const V&) { return physical; };
        std::vector<V> first;
        for (int j = 0; j < 8; ++j) {
            V x(3);
            x << .1 * j, .02 * j * j, -.03 * j;
            first.push_back(x);
        }

        RecordingModel model;
        model.hessian = metric.hessian(physical);
        NativeGPPath owner(model, metric, native, 6, 2);
        auto potential = owner.potential();
        const auto measured = potential.evaluateBatch(first);
        check(model.archive.size() == 8 && model.fits == 0,
              "Every measured site must enter the archive before fitting");
        check(
            (potential.searchHessian(first.front()) - physical).norm() < 1e-13,
            "A history reserve must preserve the mass-coordinate curvature");
        check(model.fits == 1 && model.anchors.size() == 4 && model.budget == 6,
              "Two reserved sites must remain outside four mandatory anchors");
        for (std::size_t j = 0; j < first.size(); ++j) {
            check((model.archive[j] - metric.weighted(first[j])).norm() < 1e-14,
                  "Anchor thinning must retain every owned native geometry");
            check((model.values[j].gradient -
                   metric.gradient(measured[j].gradient))
                          .norm() < 1e-14,
                  "Anchor thinning must retain every owned native gradient");
            check(model.values[j].energy == measured[j].energy,
                  "Anchor thinning must retain every owned native energy");
        }
        potential.searchHessian(first.back());
        check(model.fits == 1, "A native batch requires one fit");

        std::vector<V> second{V::Constant(3, .8), V::Constant(3, .9),
                              V::Constant(3, 1.)};
        potential.evaluateBatch(second);
        potential.searchHessian(second.front());
        check(model.anchors.size() == 3 && model.budget == 6 && model.fits == 2,
              "A small native batch must retain every current anchor");
        check(model.archive.size() == 11 && model.values.size() == 11,
              "Refitting must preserve both native observation batches");
        for (std::size_t j = 0; j < first.size(); ++j)
            check((model.archive[j] - metric.weighted(first[j])).norm() < 1e-14,
                  "A second native batch must retain the existing archive");
        check((potential.hessian(first.front()) - physical).norm() == 0,
              "Reserved search capacity must not replace physical curvature");

        RecordingModel defaultModel;
        defaultModel.hessian = metric.hessian(physical);
        NativeGPPath defaultOwner(defaultModel, metric, native, 6);
        auto defaultPotential = defaultOwner.potential();
        defaultPotential.evaluateBatch(first);
        defaultPotential.searchHessian(first.front());
        check(defaultModel.anchors.size() == 6 && defaultModel.budget == 6,
              "The default reservation must preserve all six fitting anchors");

        RecordingModel singleModel;
        singleModel.hessian = metric.hessian(physical);
        NativeGPPath singleOwner(singleModel, metric, native, 2, 1);
        auto singlePotential = singleOwner.potential();
        singlePotential.evaluateBatch(first);
        singlePotential.searchHessian(first.front());
        check(singleModel.anchors.size() == 1 && singleModel.budget == 2,
              "A valid maximal reservation must retain one native anchor");
        for (const std::size_t reserve:
             {std::size_t{6}, std::size_t{7},
              std::numeric_limits<std::size_t>::max()}) {
            bool refused = false;
            try {
                NativeGPPath invalid(model, metric, native, 6, reserve);
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            check(refused,
                  "A reservation at or above the fit budget must fail");
        }
        std::cout << checks
                  << " reserved fitting capacity, native archive retention and "
                     "physical curvature checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
