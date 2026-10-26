// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
struct MeasuredPoint {
    V position;
    PotentialEvaluation value;
};
int main()
{
    try {
        std::vector<MeasuredPoint> history;
        auto exact = [](const std::vector<V>& points, double bias) {
            std::vector<PotentialEvaluation> out;
            for (const auto& q: points) {
                const double y = q[1] - bias;
                V gradient(3);
                gradient << -q[0], 4 * y, 4 * q[2];
                out.push_back({1 - .5 * q[0] * q[0] + 2 * (y * y + q[2] * q[2]),
                               gradient});
            }
            return out;
        };
        auto native = [&](const std::vector<V>& points) {
            auto values = exact(points, 0.);
            for (std::size_t j = 0; j < points.size(); ++j)
                history.push_back({points[j], values[j]});
            return values;
        };
        struct Model {
            std::vector<MeasuredPoint>& history;
            std::function<std::vector<PotentialEvaluation>(
                const std::vector<V>&, double)>
                exact;
            std::size_t refits{}, checked{}, firstTrainingSize{};
            void refit(const std::vector<V>& points,
                       const std::vector<PotentialEvaluation>& values)
            {
                if (points.size() != values.size())
                    throw std::runtime_error(
                        "Native learning batch dimensions differ");
                if (refits == 0) firstTrainingSize = points.size();
                for (const auto& measurement: history) {
                    bool found = false;
                    for (std::size_t j = 0; j < points.size(); ++j)
                        if ((points[j] - measurement.position).norm() < 1e-12) {
                            if (std::abs(values[j].energy -
                                         measurement.value.energy) < 1e-12 &&
                                (values[j].gradient -
                                 measurement.value.gradient)
                                        .norm() < 1e-12)
                                found = true;
                        }
                    if (!found)
                        throw std::runtime_error(
                            "Returned native observation omitted from GP "
                            "training");
                    ++checked;
                }
                ++refits;
            }
            std::vector<PotentialEvaluation> evaluate(
                const std::vector<V>& points)
            {
                return exact(points, refits == 1 ? .3 : 0.);
            }
        } model{history, exact};
        std::vector<V> seed;
        for (int j = 0; j < 9; ++j) {
            V q(3);
            q << -1.2 + .3 * j, .04, 0;
            seed.push_back(q);
        }
        GPLineIntegralNEBOptions options;
        options.path.forceTolerance = 1e-5;
        options.path.energyTolerance = 1e-7;
        options.path.spring = 2;
        options.path.contour = 5;
        options.innerIterations = 200;
        options.maximumOuterIterations = 64;
        options.maximumProposalDisplacement = .3;
        const auto result =
            optimizeGPLineIntegralNEB(seed, native, model, options);
        if (!result.native.converged)
            throw std::runtime_error(
                "Native learning path does not converge: " +
                result.native.failure);
        if (model.firstTrainingSize <= seed.size())
            throw std::runtime_error(
                "Contour correction observations are absent");
        if (model.refits <= 1)
            throw std::runtime_error(
                "Biased model requires new measured training points");
        if (result.native.evaluations != history.size())
            throw std::runtime_error(
                "Native learning evaluation counter differs");
        if (result.refits != model.refits)
            throw std::runtime_error("Native learning fit counter differs");
        std::cout << "refits=" << model.refits
                  << " native_calls=" << history.size()
                  << " checked_observations=" << model.checked
                  << " native_force=" << result.native.state.maximumForce
                  << " endpoint_error="
                  << result.native.state.endpointEnergyError << '\n';
        std::cout << "All returned native observations, contour corrections "
                     "and biased-model recovery checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
