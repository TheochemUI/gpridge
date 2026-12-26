// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <benchmark/benchmark.h>

#include <iostream>
#include <string_view>

#ifdef GPR_BENCH_FEATOMIC
#include "../gpr/covariance_functions/FeatomicEnvironmentDescriptor.h"
using Soap = gpr::FeatomicEnvironmentDescriptor;
#else
#include "../gpr/covariance_functions/RgdescEnvironmentDescriptor.h"
using Soap = gpr::RgdescEnvironmentDescriptor;
#endif

namespace {

// Each oxygen is frozen. Increasing the number of separated molecules
// increases the number of environments at fixed local coordination.
template <bool Sparse>
void soapEnvironment(benchmark::State& state)
{
    const auto count = static_cast<Eigen::Index>(state.range(0));
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 9 * count);
    cfg.atomicNrs.resize(1, 3 * count);
    cfg.is_frozen.resize(1, 3 * count);
    cfg.atoms_mov.type.setZero(1, 2 * count);
    Eigen::VectorXd moving(6 * count);
    for (Eigen::Index i = 0; i < count; ++i) {
        const double x = 7.0 * i;
        cfg.positions.middleCols(9 * i, 9) << x, 0, 0, x + 0.96, 0, 0, x - 0.24,
            0.93, 0;
        cfg.atomicNrs.middleCols(3 * i, 3) << 8, 1, 1;
        cfg.is_frozen.middleCols(3 * i, 3) << FROZEN_ATOM, MOVING_ATOM,
            MOVING_ATOM;
        moving.segment<6>(6 * i) =
            cfg.positions.middleCols(9 * i + 3, 6).transpose();
    }
    const auto descriptor = [&] {
        if constexpr (Sparse)
            return Soap::forConfigurationSupported(cfg);
        else
            return Soap::forConfiguration(cfg);
    }();
    const auto sample = descriptor(moving);
    state.counters["features"] = sample.values.cols();
    state.counters["centers"] = sample.values.rows();
    for (auto _: state) {
        auto result = descriptor(moving);
        benchmark::DoNotOptimize(result.values.data());
        benchmark::DoNotOptimize(result.jacobians.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * 3 * count);
}

BENCHMARK_TEMPLATE(soapEnvironment, true)->Arg(4)->Arg(24)->UseRealTime();
BENCHMARK_TEMPLATE(soapEnvironment, false)->Arg(4)->Arg(24)->UseRealTime();

// Exercise absent chemical pairs, moving and frozen atoms, and images of a
// slab. Report every value in coordinate order for cross-build comparisons.
void report()
{
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 12);
    cfg.positions << 0, 0, 0, 0.96, 0, 0, 4.9, 4.8, 1.2, -0.24, 0.93, 0;
    cfg.atomicNrs.resize(1, 4);
    cfg.atomicNrs << 8, 1, 6, 1;
    cfg.is_frozen.resize(1, 4);
    cfg.is_frozen << FROZEN_ATOM, MOVING_ATOM, MOVING_ATOM, MOVING_ATOM;
    cfg.atoms_mov.type.setZero(1, 3);
    std::cout << std::hexfloat;
    for (const double side: {0.0, 6.0}) {
        cfg.cell[0] = cfg.cell[4] = side;
        auto descriptor = Soap::forConfigurationSupported(cfg, 3.0);
        for (const double x: {0.4, 4.9, 6.4}) {
            Eigen::VectorXd moving = cfg.positions.rightCols(9).transpose();
            moving(3) = x;
            auto result = descriptor(moving);
            std::cout << side << ' ' << x << ' ' << result.dimensions << '\n';
            for (Eigen::Index atom = 0; atom < result.values.rows(); ++atom) {
                std::cout << result.atomic_numbers[atom] << ' ';
                for (auto dof: result.support[atom])
                    std::cout << dof << ' ';
                std::cout << '\n'
                          << result.values.row(atom) << '\n'
                          << result.jacobians[atom] << '\n';
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string_view(argv[1]) == "--values") {
        report();
        return 0;
    }
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
