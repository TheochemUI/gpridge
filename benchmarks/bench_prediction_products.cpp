// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <benchmark/benchmark.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "gpr/linalg/CompensatedSum.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/LocalExecutor.h"

namespace {

// A column represents one energy or one Cartesian force component. The
// reference accumulator always reconstructs the complete product.
void predictionProducts(benchmark::State& state)
{
    using namespace gpr::linalg;
    const auto rows = static_cast<int>(state.range(0));
    const auto cols = static_cast<int>(state.range(1));
    const auto threads = static_cast<int>(state.range(2));
    const int saved = configuredLinalgThreads();
    configureLinalgThreads(threads);
    std::vector<double> weights(rows), matrix(std::size_t(rows) * cols);
    std::vector<double> expected(cols), result(cols);
    for (int i = 0; i < rows; ++i)
        weights[i] = std::cos(0.13 * (i + 1));
    for (int j = 0; j < cols; ++j) {
        ExactSum sum;
        for (int i = 0; i < rows; ++i) {
            const double k = std::sin(0.07 * i + 0.03 * j);
            matrix[std::size_t(j) * rows + i] = k;
            sum.addProduct(k, weights[i]);
        }
        expected[j] = sum.value();
    }
    for (auto _: state) {
        contractPredictionMatrix(matrix.data(), rows, cols, weights.data(),
                                 result.data(), ProductMode::Compensated);
        benchmark::DoNotOptimize(result.data());
    }
    configureLinalgThreads(saved);
    for (int j = 0; j < cols; ++j) {
        if (std::bit_cast<std::uint64_t>(result[j]) !=
            std::bit_cast<std::uint64_t>(expected[j]))
            throw std::runtime_error("prediction differs from exact product");
    }
}

constexpr auto shapes = [](auto* bench) {
    for (int workers: {1, 2, 4, 8}) {
        if (workers > 1 && !gpr::linalg::LocalExecutor::parallelAvailable())
            break;
        for (int rows: {14, 128, 512, 2048})
            for (int cols: {7, 31, 64, 301})
                bench->Args({rows, cols, workers});
    }
};

BENCHMARK(predictionProducts)->Apply(shapes)->UseRealTime();

}  // namespace

// Skip BENCHMARK_MAIN(), whose ASLR re-exec runs after libgomp's constructor
// pins place 0 under OMP_PROC_BIND and inherits that single-core mask across
// execv.
int main(int argc, char** argv)
{
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
