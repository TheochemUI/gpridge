// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <benchmark/benchmark.h>

#include "../gpr/covariance_functions/RgdescEnvironmentDescriptor.h"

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
    using Soap = gpr::RgdescEnvironmentDescriptor;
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

}  // namespace

BENCHMARK_MAIN();
