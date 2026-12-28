// SPDX-License-Identifier: MIT
// Micro-benchmark for Distance::dist_at() hot path.
//
// Compare scalar vs Highway SIMD using Google Benchmark.
// Build: meson setup -Dwith_tests=true [-Duse_highway=true]
// Run:   ./benchmarks/bench_distance --benchmark_repetitions=5

#include <benchmark/benchmark.h>

#include <Eigen/Dense>
#include <random>
#include <string>

#include "../backend/Macros.h"
#include "../gpr/auxiliary/Distance.h"
#include "../gpr/auxiliary/ProblemSetUp.h"
#include "../structures/Structures.h"

namespace {

// Create a synthetic AtomsConfiguration with n_mov moving atoms.
gpr::AtomsConfiguration make_config(int n_mov, int n_fro = 0)
{
    gpr::AtomsConfiguration cfg;
    int n_total = n_mov + n_fro;

    cfg.positions.resize(1, 3 * n_total);
    cfg.positions.setRandom();
    cfg.is_frozen.resize(1, n_total);
    for (int i = 0; i < n_mov; ++i)
        cfg.is_frozen(0, i) = MOVING_ATOM;
    for (int i = n_mov; i < n_total; ++i)
        cfg.is_frozen(0, i) = FROZEN_ATOM;

    cfg.type.resize(1, n_total);
    cfg.type.setZero();

    cfg.n_pt = 1;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;

    cfg.atoms_mov.resize(n_mov);
    cfg.atoms_mov.type.resize(1, n_mov);
    cfg.atoms_mov.type.setZero();
    for (int i = 0; i < n_mov; ++i)
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));

    if (n_fro > 0) {
        cfg.atoms_froz_active.resize(n_fro);
        cfg.atoms_froz_active.type.resize(1, n_fro);
        cfg.atoms_froz_active.type.setZero();
        for (int i = 0; i < n_fro; ++i)
            gpr::coord::set(cfg.atoms_froz_active.positions, 0, i,
                            gpr::coord::at(cfg.positions, n_mov + i));
    }

    return cfg;
}

// Generate random coordinate matrix (n_obs x 3*n_atoms).
gpr::Coord make_coords(int n_obs, int n_atoms, unsigned seed = 42)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);
    gpr::Coord x(n_obs, 3 * n_atoms);
    for (int i = 0; i < x.size(); ++i)
        *(x.data() + i) = dist(rng);
    // Ensure no degenerate (zero-length) bonds by adding offset
    for (int r = 0; r < n_obs; ++r)
        for (int a = 0; a < n_atoms; ++a)
            x(r, 3 * a) += 3.0 * a;
    return x;
}

void BM_dist_at(benchmark::State& state)
{
    int n_obs = state.range(0);
    int n_mov = state.range(1);
    int n_fro = state.range(2);

    auto cfg = make_config(n_mov, n_fro);
    auto x1 = make_coords(n_obs, n_mov, 42);
    auto x2 = make_coords(n_obs, n_mov, 99);

    gpr::FieldMatrixd lengthscale(1, 1);
    lengthscale(0, 0) = 1.0;

    gpr::FieldMatrixd dist_out;
    aux::Distance dist_calc;

    for (auto _: state) {
        dist_calc.dist_at(x1, x2, cfg, lengthscale, dist_out);
        benchmark::DoNotOptimize(dist_out.data());
    }

    state.SetItemsProcessed(state.iterations() * n_obs * n_obs);
    state.SetLabel("n_obs=" + std::to_string(n_obs) + " n_mov=" +
                   std::to_string(n_mov) + " n_fro=" + std::to_string(n_fro));
}

// Typical CuH2 system: 2 moving H, varying frozen Cu atoms
// The cached path, which is what the hyperparameter loop actually runs.
// Optimize.cpp and INLA.cpp wrap that loop in cacheDistances /
// clearDistanceCache: the geometry is fixed while the lengthscales move, so
// every iteration takes dist_at_cached_sq against a warm cache. BM_dist_at
// above measures the cache-miss path instead, so the loop that dominates a
// real fit had no coverage at all.
void BM_dist_at_cached(benchmark::State& state)
{
    int n_obs = state.range(0);
    int n_mov = state.range(1);
    int n_fro = state.range(2);

    auto cfg = make_config(n_mov, n_fro);
    auto x1 = make_coords(n_obs, n_mov, 42);
    auto x2 = make_coords(n_obs, n_mov, 99);

    gpr::FieldMatrixd lengthscale(1, 1);
    lengthscale(0, 0) = 1.0;

    gpr::FieldMatrixd dist_out;
    aux::Distance dist_calc;
    // Warm the cache once, as the optimiser does before its loop.
    dist_calc.cacheInverseDistances(x1, x2, cfg);

    double ls = 1.0;
    for (auto _: state) {
        // Move the lengthscale each iteration, as the optimiser does; the
        // geometry is unchanged so the cache stays valid.
        ls = (ls > 1.5) ? 0.75 : ls + 0.01;
        lengthscale(0, 0) = ls;
        dist_calc.dist_at_cached_sq(x1, x2, cfg, lengthscale, dist_out);
        benchmark::DoNotOptimize(dist_out.data());
    }

    state.SetLabel("n_obs=" + std::to_string(n_obs) +
                   " n_mov=" + std::to_string(n_mov) +
                   " n_fro=" + std::to_string(n_fro) + " cached");
}

// The prediction path: a fixed training set of n_train rows against a small
// query that moves every call. This is the shape that dominates a converged
// run -- tens of thousands of calls, each one query row against the whole
// training set -- and the one a cache keyed on the (x1, x2) pair serves
// worst, since the moved query discards the training reciprocals with it.
void BM_dist_at_moving_query(benchmark::State& state)
{
    int n_train = state.range(0);
    int n_query = state.range(1);
    int n_mov = state.range(2);
    int n_fro = state.range(3);

    auto cfg = make_config(n_mov, n_fro);
    auto x2 = make_coords(n_train, n_mov, 99);
    auto query = make_coords(n_query, n_mov, 42);

    gpr::FieldMatrixd lengthscale(1, 1);
    lengthscale(0, 0) = 1.0;

    gpr::FieldMatrixd dist_out;
    aux::Distance dist_calc;

    double nudge = 0.0;
    for (auto _: state) {
        // Displace the query, leave the training set alone: the acquisition
        // loop walking a candidate against a fixed model.
        nudge = (nudge > 0.5) ? 0.0 : nudge + 1e-4;
        query(0, 0) += nudge;
        dist_calc.dist_at_cached_sq(query, x2, cfg, lengthscale, dist_out);
        benchmark::DoNotOptimize(dist_out.data());
    }

    state.SetLabel("n_train=" + std::to_string(n_train) + " n_query=" +
                   std::to_string(n_query) + " n_mov=" + std::to_string(n_mov) +
                   " n_fro=" + std::to_string(n_fro) + " moving-query");
}

BENCHMARK(BM_dist_at_moving_query)
    ->Args({200, 14, 2, 0})
    ->Args({800, 14, 2, 0})
    ->Args({1700, 14, 2, 0})
    ->Args({1700, 14, 6, 0})
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_dist_at_cached)
    ->Args({20, 2, 0})
    ->Args({40, 2, 0})
    ->Args({20, 2, 10})
    ->Args({40, 2, 10})
    ->Args({20, 2, 50})
    ->Args({40, 2, 50})
    ->Args({20, 2, 200})
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_dist_at)
    ->Args({5, 2, 0})  // 5 obs, 2 moving, 0 frozen
    ->Args({10, 2, 0})
    ->Args({20, 2, 0})
    ->Args({40, 2, 0})
    ->Args({5, 2, 10})  // with 10 frozen
    ->Args({10, 2, 10})
    ->Args({20, 2, 10})
    ->Args({40, 2, 10})
    ->Args({10, 2, 50})  // with 50 frozen
    ->Args({20, 2, 50})
    ->Args({40, 2, 50})
    ->Args({10, 2, 200})  // large frozen shell
    ->Args({20, 2, 200})
    ->Unit(benchmark::kMicrosecond);

}  // anonymous namespace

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
