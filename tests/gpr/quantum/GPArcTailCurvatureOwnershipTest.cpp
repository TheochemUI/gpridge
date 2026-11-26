// SPDX-License-Identifier: MIT
#include <functional>
#include <iostream>

#include "gpr/quantum/GPArcTailOptimizer.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

namespace {
void check(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
struct GradientModel {
    std::size_t predictions{};
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& points)
    {
        predictions += points.size();
        std::vector<PotentialEvaluation> values;
        for (const auto& point: points) {
            const double x = point[0], y = point[1];
            V gradient(2);
            gradient << x + y + .3 * x * x + .05 * y * y,
                x + 3 * y + .1 * x * y;
            values.push_back({.5 * x * x + x * y + 1.5 * y * y +
                                  .1 * x * x * x + .05 * x * y * y,
                              gradient});
        }
        return values;
    }
    static M hessian(const V& point)
    {
        M result(2, 2);
        result << 1 + .6 * point[0], 1 + .1 * point[1], 1 + .1 * point[1],
            3 + .1 * point[0];
        return result;
    }
};
struct PreparedModel : GradientModel {
    std::size_t preparations{}, actions{};
    std::function<bool(const V&, V&)> prepareHessian(const V& point)
    {
        ++preparations;
        const M curvature = hessian(point);
        return [this, curvature](const V& direction, V& response) {
            ++actions;
            response = curvature * direction;
            return true;
        };
    }
};
struct UnavailableModel : GradientModel {
    std::function<bool(const V&, V&)> prepareHessian(const V&)
    {
        return {};
    }
};
struct InvalidPreparedModel : GradientModel {
    std::function<bool(const V&, V&)> prepareHessian(const V&)
    {
        return [](const V& direction, V& response) {
            M curvature(2, 2);
            curvature << 1, 2, 0, 3;
            response = curvature * direction;
            return true;
        };
    }
};
template <class Model>
std::vector<M> search(Model& model, const std::vector<V>& points,
                      GPArcTailResult& counts)
{
    auto evaluate = [&](const std::vector<V>& probes) {
        counts.surrogateEvaluations += probes.size();
        return model.evaluate(probes);
    };
    return detail::gpArcTailSearchHessians(model, points, evaluate, 1e-4,
                                           counts);
}
std::vector<PotentialEvaluation> cubic(const std::vector<V>& points)
{
    std::vector<PotentialEvaluation> values;
    for (const auto& point: points) {
        const double x = point[0];
        values.push_back(
            {.5 * x * x * (1 - x), V::Constant(1, x - 1.5 * x * x)});
    }
    return values;
}
struct CubicModel {
    std::size_t observed{}, fits{}, predictions{}, preparations{}, actions{};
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
        predictions += q.size();
        return cubic(q);
    }
    std::function<bool(const V&, V&)> prepareHessian(const V& point)
    {
        ++preparations;
        const double curvature = 1 - 3 * point[0];
        return [this, curvature](const V& direction, V& response) {
            ++actions;
            response = curvature * direction;
            return true;
        };
    }
};
}  // namespace

int main()
{
    try {
        std::vector<V> points(2, V(2));
        points[0] << .2, -.4;
        points[1] << -.1, .3;
        GradientModel differences;
        GPArcTailResult differenceCounts;
        const auto differenced = search(differences, points, differenceCounts);
        for (std::size_t j = 0; j < points.size(); ++j)
            check((differenced[j] - GradientModel::hessian(points[j])).norm() <
                      1e-10,
                  "Model-gradient Hessian differs from coupled polynomial "
                  "curvature");
        check(differences.predictions == 8 &&
                  differenceCounts.surrogateEvaluations == 8,
              "Two-dimensional model-gradient curvature must count four "
              "predictions per point");
        check(differenceCounts.surrogateHessianEvaluations == 2 &&
                  differenceCounts.surrogateFiniteDifferenceHessians == 2 &&
                  differenceCounts.surrogateHessianActions == 0,
              "Model-gradient Hessian work is not separately accounted for");

        PreparedModel prepared;
        GPArcTailResult preparedCounts;
        const auto exact = search(prepared, points, preparedCounts);
        for (std::size_t j = 0; j < points.size(); ++j)
            check(
                (exact[j] - GradientModel::hessian(points[j])).norm() < 1e-14,
                "Prepared posterior curvature differs from its exact Hessian");
        check(
            prepared.preparations == 2 && prepared.actions == 4 &&
                prepared.predictions == 0,
            "Prepared posterior curvature must use one action per coordinate");
        check(preparedCounts.surrogateHessianActions == 4 &&
                  preparedCounts.surrogateHessianEvaluations == 2 &&
                  preparedCounts.surrogateFiniteDifferenceHessians == 0 &&
                  preparedCounts.surrogateEvaluations == 0,
              "Prepared posterior curvature must not consume "
              "gradient-difference predictions");
        GradientModel richardson_probe;
        auto richardson_column = [&](const V& point, Eigen::Index column) {
            auto central = [&](double h) {
                V plus = point, minus = point;
                plus[column] += h;
                minus[column] -= h;
                const V plus_gradient =
                    richardson_probe.evaluate({plus}).front().gradient;
                const V minus_gradient =
                    richardson_probe.evaluate({minus}).front().gradient;
                return ((plus_gradient - minus_gradient) / (2. * h)).eval();
            };
            constexpr double h = 1e-3;
            const V fine = central(h / 2.);
            const V coarse = central(h);
            return ((4. * fine - coarse) / 3.).eval();
        };
        for (std::size_t j = 0; j < points.size(); ++j) {
            for (Eigen::Index column = 0; column < points[j].size(); ++column) {
                check((exact[j].col(column) -
                       richardson_column(points[j], column))
                              .norm() < 1e-9,
                      "Prepared posterior curvature differs from Richardson "
                      "extrapolation of the model gradient");
            }
        }

        UnavailableModel unavailable;
        GPArcTailResult unavailableCounts;
        bool refused = false;
        try {
            (void)search(unavailable, points, unavailableCounts);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        check(refused && unavailable.predictions == 0 &&
                  unavailableCounts.surrogateFiniteDifferenceHessians == 0,
              "An empty prepared Hessian must fail instead of differencing "
              "model gradients");

        InvalidPreparedModel invalid;
        GPArcTailResult invalidCounts;
        bool rejected = false;
        try {
            (void)search(invalid, points, invalidCounts);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "Asymmetric posterior Hessian action must be rejected");

        constexpr int n = 33;
        constexpr double radius = .01, hbar = .06465415129579072,
                         temperature = 5.;
        const double period = hbar / (8.617333262145177e-5 * temperature);
        const double duration = 4 * std::acosh(std::sqrt(1 / radius));
        ArcTailAction action(M::Identity(1, 1), period, hbar,
                             std::vector<double>(n - 1, 1. / (n - 1)));
        PathConstraints cuts;
        cuts.normals.assign(n, M::Zero(1, 2));
        cuts.normals.front()(0, 0) = 1.;
        cuts.normals.back()(0, 1) = 1.;
        cuts.target = V::Constant(2, radius);
        std::vector<V> seed;
        for (int j = 0; j < n; ++j) {
            const double t = (double(j) / (n - 1) - .5) * duration;
            seed.push_back(V::Constant(1, 1 / std::pow(std::cosh(t / 2), 2)));
        }
        CubicModel model;
        std::size_t nativeValues = 0, nativeBatches = 0,
                    nativeSearchHessians = 0, nativePhysicalActions = 0;
        ArcTailPotential native;
        native.evaluate = [&](const auto& q) {
            nativeValues += q.size();
            ++nativeBatches;
            return cubic(q);
        };
        native.searchHessians = [&](const std::vector<V>& q) -> std::vector<M> {
            nativeSearchHessians += q.size();
            throw std::runtime_error(
                "The surrogate requested native search curvature");
        };
        native.physicalHessianActions = [&](const auto& q,
                                            const auto& directions) {
            std::vector<V> response;
            nativePhysicalActions += q.size();
            for (std::size_t j = 0; j < q.size(); ++j)
                response.push_back((1 - 3 * q[j][0]) * directions[j]);
            return response;
        };
        GPArcTailOptions options;
        options.native.requireFullStationarity = false;
        options.native.forceTolerance = 2e-9;
        options.native.energyTolerance = 2e-11;
        options.native.maximumStep = .2;
        options.maximumProposalDisplacement = .2;
        const auto result = optimizeGPArcTail(action, seed, duration, cuts,
                                              native, model, options);
        check(result.native.converged,
              "Posterior-curvature arc failed native conditional stationarity");
        check(nativeSearchHessians == 0,
              "GP proposal curvature must never use native search Hessians");
        check(result.native.conditionalStationarityQualified &&
                  !result.native.fullStationarityQualified,
              "Posterior proposals must preserve native cut-stationarity "
              "qualification");
        check(std::abs(result.native.evaluation.action - 8. / 15) < .002,
              "Posterior-curvature native cubic action differs from its "
              "continuum limit");
        check(!result.native.evaluation.fluctuationHessianPhysical,
              "Posterior search curvature cannot certify a physical "
              "fluctuation Hessian");
        check(result.nativeEvaluations == nativeValues &&
                  result.nativeBatches == nativeBatches &&
                  model.observed == nativeValues && nativeValues >= 2 * n,
              "Every native return must retain observation ownership and "
              "accounting");
        check(result.physicalHessianActions == nativePhysicalActions &&
                  nativePhysicalActions > 0,
              "Native physical derivative ownership must remain independent of "
              "GP search curvature");
        check(model.fits == result.refits &&
                  model.predictions == result.surrogateEvaluations &&
                  model.preparations == result.surrogateHessianEvaluations &&
                  model.actions == result.surrogateHessianActions &&
                  model.actions > 0 &&
                  result.surrogateFiniteDifferenceHessians == 0,
              "Inner posterior derivatives and predictions must retain "
              "distinct costs");
        std::cout << "action=" << result.native.evaluation.action
                  << " native_values=" << nativeValues
                  << " native_physical_actions=" << nativePhysicalActions
                  << " posterior_hessians="
                  << result.surrogateHessianEvaluations
                  << " posterior_actions=" << result.surrogateHessianActions
                  << " model_predictions=" << result.surrogateEvaluations
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
