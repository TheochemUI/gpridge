// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        auto nativeValues = [](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> values;
            for (const auto& p: q) {
                const double x = p[0], y = p[1];
                V g(2);
                g << -x + 100 * x * y * y, 100 * x * x * y + 4 * y;
                values.push_back(
                    {1 - .5 * x * x + 50 * x * x * y * y + 2 * y * y, g});
            }
            return values;
        };
        struct Model {
            decltype(nativeValues)& exact;
            std::size_t fits{};
            std::vector<V> returned;
            std::vector<PotentialEvaluation> measurements;
            void refit(const std::vector<V>& q,
                       const std::vector<PotentialEvaluation>& v)
            {
                if (q.size() != v.size())
                    throw std::runtime_error(
                        "Native training dimensions differ");
                for (std::size_t k = 0; k < returned.size(); ++k) {
                    bool found = false;
                    for (std::size_t j = 0; j < q.size(); ++j)
                        if ((q[j] - returned[k]).norm() < 1e-12 &&
                            std::abs(v[j].energy - measurements[k].energy) <
                                1e-12 &&
                            (v[j].gradient - measurements[k].gradient).norm() <
                                1e-12)
                            found = true;
                    if (!found)
                        throw std::runtime_error(
                            "Rejected turning measurements missing from GP "
                            "training");
                }
                ++fits;
            }
            std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q)
            {
                if (fits != 1) return exact(q);
                std::vector<PotentialEvaluation> values;
                for (const auto& p: q) {
                    const double y = p[1] - .3;
                    V g(2);
                    g << -p[0], 4 * y;
                    values.push_back({1 - .5 * p[0] * p[0] + 2 * y * y, g});
                }
                return values;
            }
        } model{nativeValues};
        std::vector<V> seed;
        for (int j = 0; j < 9; ++j) {
            V p(2);
            p << -1.2 + .3 * j, .005;
            seed.push_back(p);
        }
        GPLineIntegralNEBOptions options;
        options.path.forceTolerance = 1e-5;
        options.path.energyTolerance = 1e-7;
        options.path.spring = 2;
        options.path.contour = 5;
        options.innerIterations = 2000;
        options.maximumOuterIterations = 64;
        options.maximumProposalDisplacement = .5;
        options.proposalAcceptance =
            LineIntegralProposalAcceptance::AdmissibleBand;
        std::size_t calls = 0, reversedFit = 0;
        bool sawReversed = false;
        auto native = [&](const std::vector<V>& q) {
            if (sawReversed && model.fits == reversedFit)
                throw std::runtime_error(
                    "Reversed native band accepted without a GP refit");
            auto values = nativeValues(q);
            calls += q.size();
            model.returned.insert(model.returned.end(), q.begin(), q.end());
            model.measurements.insert(model.measurements.end(), values.begin(),
                                      values.end());
            if (q.size() == seed.size() && model.fits > 0) {
                const auto state =
                    evaluateLineIntegralNEB(q, values, 0., 2., 5.);
                if (!state.turningOrientationsQualified) {
                    sawReversed = true;
                    reversedFit = model.fits;
                }
            }
            return values;
        };
        const auto result =
            optimizeGPLineIntegralNEB(seed, native, model, options);
        if (!sawReversed)
            throw std::runtime_error(
                "Control never measures a reversed native band");
        if (!result.native.converged ||
            !result.native.state.turningOrientationsQualified)
            throw std::runtime_error(
                "Native turning recovery does not converge: " +
                result.native.failure);
        if (model.fits <= 1 || model.fits != result.refits ||
            calls != result.native.evaluations)
            throw std::runtime_error(
                "Native turning recovery accounting differs");
        std::cout << "Rejected reversed native proposal, retained its full "
                     "training data, and converged with "
                  << calls << " native values and " << model.fits << " fits\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
