// SPDX-License-Identifier: MIT
// Micro-benchmark: Rue et al. 2009 INLA-style Laplace approximation vs.
// BayesianModelAveraging (uniform tensor-product grid) vs. point-MAP
// reference, all on the same synthetic GP. Parametric over n_training.
//
// Purpose: pin the 10-20% wall-clock gate of
//   Laplace @ feat/laplace-approximation
// vs
//   BMA     @ feat/eessi-overlay (reference worktree)
// at matched predictive-moment accuracy.
//
// Build:   meson setup bbdir_test -Dwith_tests=true && meson compile -C
// bbdir_test Run via: benchmarks/scripts/bench_laplace_vs_bma.sh  (handles the
// worktree).

#include <benchmark/benchmark.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <random>
#include <tuple>

#include "../backend/Macros.h"
#include "../gpr/ml/BayesianModelAveraging.h"
#include "../gpr/ml/LaplaceINLA.h"

namespace {

struct GPData {
    Eigen::VectorXd x;  // inputs on [0, 1]
    Eigen::VectorXd y;  // sin(2 pi x) + small noise
};

GPData makeGP(int n, uint32_t seed = 42)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    GPData g;
    g.x.resize(n);
    for (int i = 0; i < n; ++i)
        g.x(i) = uni(rng);
    std::sort(g.x.data(), g.x.data() + n);

    g.y.resize(n);
    std::normal_distribution<double> nrm(0.0, 0.1);
    for (int i = 0; i < n; ++i)
        g.y(i) = std::sin(2 * M_PI * g.x(i)) + nrm(rng);
    return g;
}

// BMA-flavoured builder: takes (ls, noise_var) in LINEAR space (BMA's
// convention after BMA's internal pow(10, .)). Noise is NOT added to K here;
// BMA::predict adds it via K_XX.diagonal().array() += noise_var inside.
gpr::BayesianModelAveraging::KernelBuilder makeBmaKernel(const GPData& g)
{
    return
        [&g](double ls, double noise)
            -> std::tuple<gpr::EigenMatrix, gpr::EigenMatrix, Eigen::VectorXd> {
            (void)noise;
            const int n = static_cast<int>(g.x.size());
            gpr::EigenMatrix K(n, n);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    const double d = g.x(i) - g.x(j);
                    K(i, j) = std::exp(-0.5 * d * d / (ls * ls));
                }
            }
            return {K, K, Eigen::VectorXd::Ones(n)};
        };
}

// Laplace-flavoured builder: takes raw theta = (log_ls, log_noise) in NATURAL
// log. Contract (LaplaceINLA.h): last element is always log-noise.
gpr::LaplaceINLA::KernelBuilder makeLaplaceKernel(const GPData& g)
{
    return
        [&g](const Eigen::VectorXd& theta)
            -> std::tuple<gpr::EigenMatrix, gpr::EigenMatrix, Eigen::VectorXd> {
            const double ls = std::exp(theta(0));
            const int n = static_cast<int>(g.x.size());
            gpr::EigenMatrix K(n, n);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    const double d = g.x(i) - g.x(j);
                    K(i, j) = std::exp(-0.5 * d * d / (ls * ls));
                }
            }
            return {K, K, Eigen::VectorXd::Ones(n)};
        };
}

}  // namespace

// Point-MAP reference: single Cholesky of K + noise, solve for alpha, one
// predict. Gives us the "fast path" baseline so the benchmark summary can
// report Laplace's overhead vs. MAP in addition to the 10-20% gate
// against BMA.
static void BM_MAP_Predict(benchmark::State& state)
{
    const int n = static_cast<int>(state.range(0));
    GPData g = makeGP(n);
    const double ls = 1.0;
    const double noise = std::exp(-2.0);

    for (auto _: state) {
        gpr::EigenMatrix K(n, n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const double d = g.x(i) - g.x(j);
                K(i, j) = std::exp(-0.5 * d * d / (ls * ls));
            }
        }
        K.diagonal().array() += noise;
        Eigen::LLT<gpr::EigenMatrix> llt(K);
        Eigen::VectorXd alpha = llt.solve(g.y);
        Eigen::VectorXd mu = K * alpha;  // predict at training points
        benchmark::DoNotOptimize(mu);
    }
    state.SetItemsProcessed(state.iterations() * n);
}

// Both fits predict on the same 10 x 10 grid. The training kernel here
// depends on the length scale alone.
static void modelAveraging(benchmark::State& state, bool sweep)
{
    const int n = static_cast<int>(state.range(0));
    GPData g = makeGP(n);
    auto kb = makeBmaKernel(g);
    for (auto _: state) {
        gpr::BayesianModelAveraging bma;
        bma.setGrid(-1.0, 1.0, 10, -3.0, -1.0, 10);
        if (sweep) {
            bma.fitNoiseSweep(g.y, [&](double ls) -> gpr::EigenMatrix {
                return std::get<0>(kb(ls, 0.0));
            });
        } else {
            bma.fit(g.y, kb);
        }
        auto pred = bma.predict(g.y, kb);
        benchmark::DoNotOptimize(pred.mean);
    }
    state.SetItemsProcessed(state.iterations() * n);
}

static void BM_BMA_Fit_Predict(benchmark::State& state)
{
    modelAveraging(state, false);
}

static void BM_BMA_Sweep_Fit_Predict(benchmark::State& state)
{
    modelAveraging(state, true);
}

// Laplace-INLA: 1 + 2p + 2^p = 9 CCD points for p=2. Plus we do NOT add the
// Hessian assembly cost here -- assembleExactHessian lives on the GPR object,
// not directly on LaplaceINLA. The benchmark uses a fixed diagonal H as a
// stand-in; the Hessian cost in the real pipeline is p(p+1)/2 directional
// oracle calls + cached alpha, which is bounded by ~3x a single GP gradient
// evaluation at p=2 and is accounted for separately.
static void BM_LaplaceINLA_Fit_Predict(benchmark::State& state)
{
    const int n = static_cast<int>(state.range(0));
    GPData g = makeGP(n);
    auto kb = makeLaplaceKernel(g);
    auto flat_prior = [](const Eigen::VectorXd&) { return 0.0; };
    const Eigen::Vector2d theta_star(0.0, -2.0);
    Eigen::Matrix2d H;
    H << 5.0, 0.0, 0.0, 5.0;

    for (auto _: state) {
        gpr::LaplaceINLA inla;
        inla.setTheta0(theta_star);
        inla.setHessian(H);
        inla.buildGrid();
        inla.fit(g.y, kb, flat_prior);
        auto pred = inla.predict(g.y, kb);
        benchmark::DoNotOptimize(pred.mean);
    }
    state.SetItemsProcessed(state.iterations() * n);
}

BENCHMARK(BM_MAP_Predict)
    ->Arg(50)
    ->Arg(100)
    ->Arg(200)
    ->Arg(400)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_BMA_Fit_Predict)
    ->Arg(50)
    ->Arg(100)
    ->Arg(200)
    ->Arg(400)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_BMA_Sweep_Fit_Predict)
    ->Arg(50)
    ->Arg(100)
    ->Arg(200)
    ->Arg(400)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_LaplaceINLA_Fit_Predict)
    ->Arg(50)
    ->Arg(100)
    ->Arg(200)
    ->Arg(400)
    ->Unit(benchmark::kMillisecond);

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
