// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPArcTailOptimizer.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct ExactModel {
    std::size_t fits{}, observed{};
    void addObservations(const std::vector<V>& q,
                         const std::vector<PotentialEvaluation>&)
    {
        observed += q.size();
    }
    void refit(const std::vector<V>&, const std::vector<PotentialEvaluation>&)
    {
        ++fits;
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
    {
        std::vector<PotentialEvaluation> values;
        for (const auto& point: q) {
            const double x = point[0];
            values.push_back(
                {.5 * x * x * (1 - x), V::Constant(1, x - 1.5 * x * x)});
        }
        return values;
    }
};
int main()
{
    try {
        auto check = [](bool value, const char* text) {
            if (!value) throw std::runtime_error(text);
        };
        constexpr int n = 65;
        const double hbar = .06465415129579072, temperature = 5.;
        const double period = hbar / (8.617333262145177e-5 * temperature);
        const double radius = .01,
                     duration = 4 * std::acosh(std::sqrt(1 / radius));
        ArcTailAction action(M::Identity(1, 1), period, hbar,
                             std::vector<double>(n - 1, 1. / (n - 1)));
        PathConstraints cuts;
        cuts.normals.assign(n, M::Zero(1, 2));
        cuts.normals.front()(0, 0) = 1;
        cuts.normals.back()(0, 1) = 1;
        cuts.target = V::Constant(2, radius);
        std::vector<V> seed;
        for (int j = 0; j < n; ++j) {
            const double t = (double(j) / (n - 1) - .5) * duration;
            seed.push_back(V::Constant(1, 1 / std::pow(std::cosh(t / 2), 2)));
        }
        ExactModel model;
        std::size_t calls = 0, batches = 0;
        ArcTailPotential native;
        native.evaluate = [&](const auto& q) {
            calls += q.size();
            ++batches;
            return model.evaluate(q);
        };
        native.searchHessians = [](const auto& q) {
            std::vector<M> result;
            for (const auto& p: q)
                result.push_back(M::Constant(1, 1, 1 - 3 * p[0]));
            return result;
        };
        GPArcTailOptions options;
        options.native.requireFullStationarity = false;
        options.native.forceTolerance = 2e-9;
        options.native.energyTolerance = 2e-11;
        options.native.maximumStep = .2;
        options.maximumProposalDisplacement = .2;
        options.innerIterations = 256;
        std::size_t retained = 0;
        const auto result = optimizeGPArcTail(
            action, seed, duration, cuts, native, model, options,
            [&](const auto& state) {
                ++retained;
                check(state.native.arcDuration > 0 &&
                          state.native.arcDuration < period,
                      "Native arc must remain inside the fixed 5 K period");
            });
        check(result.native.converged,
              "Fixed-period GP arc did not converge on native values");
        check(result.native.conditionalStationarityQualified &&
                  !result.native.fullStationarityQualified,
              "Constrained arc must retain its physical stationarity "
              "distinction");
        check(std::abs(result.native.evaluation.action - 8. / 15) < .002,
              "Cubic native action does not match its known limit");
        check(result.nativeEvaluations == calls &&
                  result.nativeBatches == batches,
              "Native callback accounting differs");
        check(model.observed == calls,
              "Every returned batch must enter the model, including the final "
              "native band");
        check(model.fits == result.refits && model.fits > 0 &&
                  result.surrogateEvaluations > 0,
              "Surrogate work is not accounted for");
        check(retained >= 2,
              "Native initial and final checkpoints are required");
        const auto ownedCalls = calls;
        const auto baseline = optimizeArcTail(action, seed, duration, cuts,
                                              native, options.native);
        check(baseline.converged,
              "Direct native arc control does not converge");
        check(calls - ownedCalls > ownedCalls,
              "Exact model control must reduce native force requests");
        std::cout << "temperature_K=" << temperature << " period=" << period
                  << " action=" << result.native.evaluation.action
                  << " native_values=" << ownedCalls
                  << " direct_native_values=" << calls - ownedCalls
                  << " fits=" << result.refits << " full_stationarity="
                  << result.native.fullStationarityQualified << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
