// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <benchmark/benchmark.h>

#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../gpr/neb/LocalGP.h"

namespace {

// The substrate moves along with the active atoms. Both models see the
// same 16 full inputs and differ only in how many forces they retain.
struct Window {
    static constexpr Eigen::Index dimensions = 24;
    static constexpr int observations = 16;

    static Eigen::VectorXd position(int sample)
    {
        Eigen::VectorXd x(dimensions);
        for (Eigen::Index i = 0; i < dimensions; ++i)
            x(i) = static_cast<double>(((i + 5) * (sample + 3)) % 37 - 18) /
                   64.0;
        return x;
    }

    static std::vector<Eigen::Index> indices(Eigen::Index active)
    {
        std::vector<Eigen::Index> dofs(active);
        std::iota(dofs.begin(), dofs.end(), Eigen::Index{0});
        return dofs;
    }

    explicit Window(Eigen::Index active) : gp(dimensions, indices(active))
    {
        gp.setWindow(observations);
        gp.setHyperparameters(1.0, 1.0);
        for (int i = 0; i < observations; ++i) {
            const auto x = position(i);
            if (!gp.add(x, 0.5 * x.squaredNorm(), x.head(active)))
                throw std::runtime_error("invalid local GP observation");
        }
        gp.condition();
        if (!gp.ready() || gp.size() != observations)
            throw std::runtime_error("invalid local GP window");
    }

    gpr::neb::LocalCartesianGP gp;
    Eigen::VectorXd query = position(observations);
};

enum class Task { Value, Derivatives, Variance, Predict, Fit };

template <Task task>
void localGP(benchmark::State& state)
{
    Window window(state.range(0));
    auto& gp = window.gp;
    Eigen::Vector2d derivatives;
    Eigen::VectorXd forces;
    for (auto _: state) {
        double value;
        if constexpr (task == Task::Value)
            value = gp.negativeLogMarginalLikelihood();
        else if constexpr (task == Task::Derivatives) {
            value = gp.objective(Eigen::Vector2d::Zero(), derivatives);
            benchmark::DoNotOptimize(derivatives.data());
        } else if constexpr (task == Task::Variance)
            value = gp.energyVariance(window.query);
        else if constexpr (task == Task::Predict) {
            gp.predict(window.query, value, forces);
            benchmark::DoNotOptimize(forces.data());
        } else
            value = gp.fit(0);
        benchmark::DoNotOptimize(value);
    }
}

BENCHMARK_TEMPLATE(localGP, Task::Value)->Arg(3)->Arg(21);
BENCHMARK_TEMPLATE(localGP, Task::Derivatives)->Arg(3)->Arg(21);
BENCHMARK_TEMPLATE(localGP, Task::Variance)->Arg(3)->Arg(21);
BENCHMARK_TEMPLATE(localGP, Task::Predict)->Arg(3)->Arg(21);
BENCHMARK_TEMPLATE(localGP, Task::Fit)->Arg(3)->Arg(21);

// Print binary64 values losslessly for comparisons between builds.
void report(Eigen::Index active)
{
    Window window(active);
    auto& gp = window.gp;
    Eigen::Vector2d derivatives;
    Eigen::VectorXd gradient;
    std::cout << std::hexfloat << active << ' '
              << gp.negativeLogMarginalLikelihood() << ' '
              << gp.objective(Eigen::Vector2d::Zero(), derivatives) << ' '
              << derivatives.transpose() << '\n';
    for (const int steps: {0, 5}) {
        const double fit = gp.fit(steps);
        double energy;
        gp.predict(window.query, energy, gradient);
        std::cout << steps << ' ' << fit << ' ' << gp.signalVariance() << ' '
                  << gp.lengthScale() << ' ' << energy << ' '
                  << gp.energyVariance(window.query) << ' '
                  << gradient.transpose() << '\n';
    }
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string_view(argv[1]) == "--values") {
        for (int active: {0, 3, 21})
            report(active);
        return 0;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
