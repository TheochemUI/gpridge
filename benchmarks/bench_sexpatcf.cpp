// SPDX-License-Identifier: MIT
// Micro-benchmark for SexpatCF covariance matrix construction.

#include <benchmark/benchmark.h>

#include <Eigen/Dense>
#include <random>

#include "../backend/Macros.h"
#include "../gpr/covariance_functions/SexpatCF.h"
#include "../structures/Structures.h"

namespace {

// Create synthetic coordinate data for n_obs observations of n_mov atoms.
gpr::Coord make_coords(int n_obs, int n_mov, unsigned seed = 42)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    gpr::Coord x(n_obs, 3 * n_mov);
    for (int i = 0; i < x.size(); ++i)
        *(x.data() + i) = dist(rng);
    // Separate atoms to avoid degenerate distances
    for (int r = 0; r < n_obs; ++r)
        for (int a = 0; a < n_mov; ++a)
            x(r, 3 * a) += 3.0 * a;
    return x;
}

gpr::AtomsConfiguration make_config(int n_mov)
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.resize(n_mov);
    cfg.atoms_mov.type.resize(1, n_mov);
    cfg.atoms_mov.type.setZero();
    cfg.n_pt = 1;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    return cfg;
}

void BM_calculateCovarianceMatrix(benchmark::State& state)
{
    int n_obs = state.range(0);
    int n_mov = state.range(1);

    auto cfg = make_config(n_mov);
    auto x1 = make_coords(n_obs, n_mov, 42);
    auto x2 = make_coords(n_obs, n_mov, 99);

    gpr::SexpatCF cf;
    cf.setConfInfo(cfg);
    cf.setMagnSigma2(1.0);
    // Resize and fill lengthScale to match n_pt
    cf.getLengthScaleRef().resize(1, cfg.n_pt);
    cf.setLengthScale(1.0);

    gpr::FieldMatrixd C;

    for (auto _: state) {
        cf.calculateCovarianceMatrix(x1, x2, C);
        benchmark::DoNotOptimize(C.data());
    }

    state.SetItemsProcessed(state.iterations() * n_obs * n_obs);
}

BENCHMARK(BM_calculateCovarianceMatrix)
    ->Args({5, 2})
    ->Args({10, 2})
    ->Args({20, 2})
    ->Args({40, 2})
    ->Args({10, 4})
    ->Args({20, 4})
    ->Unit(benchmark::kMicrosecond);

// Gradient-enhanced K_gg derivative-block assembly: the GP-NEB hot path
// (calculateGradOfCovMatrixWithDerivatives2 -> ginput3 ->
// calculateGradientBetweenMovingAtoms + the exp() factor). This is what the
// per-NLML / per-predict gradient work hammers; benchmark it directly on
// synthetic data so the assembly optimisations are measured without an
// oracle / NEB driver in the loop.
void BM_gradKggDerivativeBlock(benchmark::State& state)
{
    int n_obs = state.range(0);
    int n_mov = state.range(1);

    auto cfg = make_config(n_mov);
    auto x1 = make_coords(n_obs, n_mov, 42);
    auto x2 = make_coords(n_obs, n_mov, 99);

    gpr::SexpatCF cf;
    cf.setConfInfo(cfg);
    cf.setMagnSigma2(1.0);
    cf.getLengthScaleRef().resize(1, cfg.n_pt);
    cf.setLengthScale(1.0);

    // Two distinct Cartesian derivative dimensions (1-based atom-component
    // indices) -> the ginput3 cross-derivative path.
    gpr::FieldMatrixIdx dims1(1, 1), dims2(1, 1);
    dims1(0, 0) = 1;
    dims2(0, 0) = (3 * n_mov >= 4) ? 4 : 2;

    std::vector<gpr::FieldMatrixd> DKff;

    for (auto _: state) {
        cf.calculateGradOfCovMatrixWithDerivatives2(x1, x2, dims1, dims2, DKff);
        benchmark::DoNotOptimize(DKff.data());
        benchmark::ClobberMemory();
    }

    state.SetItemsProcessed(state.iterations() * n_obs * n_obs);
}

BENCHMARK(BM_gradKggDerivativeBlock)
    ->Args({5, 2})
    ->Args({10, 2})
    ->Args({20, 2})
    ->Args({40, 2})
    ->Args({10, 4})
    ->Args({20, 4})
    ->Unit(benchmark::kMicrosecond);

// Hyperparameter-gradient of the value kernel (calculateGradOfCovMatrix ->
// ginput4 path): the dK/dtheta blocks summed per pairtype.
void BM_gradKff(benchmark::State& state)
{
    int n_obs = state.range(0);
    int n_mov = state.range(1);

    auto cfg = make_config(n_mov);
    auto x1 = make_coords(n_obs, n_mov, 42);
    auto x2 = make_coords(n_obs, n_mov, 99);

    gpr::SexpatCF cf;
    cf.setConfInfo(cfg);
    cf.setMagnSigma2(1.0);
    cf.getLengthScaleRef().resize(1, cfg.n_pt);
    cf.setLengthScale(1.0);

    std::vector<gpr::FieldMatrixd> DKff;

    for (auto _: state) {
        cf.calculateGradOfCovMatrix(x1, x2, DKff);
        benchmark::DoNotOptimize(DKff.data());
        benchmark::ClobberMemory();
    }

    state.SetItemsProcessed(state.iterations() * n_obs * n_obs);
}

BENCHMARK(BM_gradKff)
    ->Args({10, 2})
    ->Args({40, 2})
    ->Args({20, 4})
    ->Unit(benchmark::kMicrosecond);

// Predict-mean path (predictMeanAlphaK, Schmitz/Chmiela alpha-K exact per-pair
// mean). This is where the compensated (Neumaier) accumulation lives; A/B it
// against plain double (-DGPR_PLAIN_PREDICT_SUM) to measure the CompSum
// overhead directly, without an oracle/NEB in the loop. n_test=8 = band images.
void BM_predictMeanAlphaK(benchmark::State& state)
{
    int n_train = state.range(0);
    int n_mov = state.range(1);
    const int n_test = 8;
    const int D = 3 * n_mov;

    auto cfg = make_config(n_mov);
    auto x_train = make_coords(n_train, n_mov, 42);
    auto x_test = make_coords(n_test, n_mov, 99);

    gpr::SexpatCF cf;
    cf.setConfInfo(cfg);
    cf.setMagnSigma2(1.0);
    cf.getLengthScaleRef().resize(1, cfg.n_pt);
    cf.setLengthScale(1.0);

    std::mt19937 rng(7);
    std::uniform_real_distribution<double> ad(-1.0e4, 1.0e4);
    Eigen::VectorXd alpha_E(n_train);
    for (int i = 0; i < n_train; ++i)
        alpha_E(i) = ad(rng);
    Eigen::VectorXd alpha_G_flat(static_cast<Eigen::Index>(D + 1) * n_train);
    for (Eigen::Index i = 0; i < alpha_G_flat.size(); ++i)
        alpha_G_flat(i) = ad(rng);

    Eigen::VectorXd mu_E_out(n_test);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        mu_G_out(n_test, D);

    for (auto _: state) {
        mu_E_out.setZero();
        mu_G_out.setZero();
        cf.predictMeanAlphaK(x_train, x_test, alpha_E, alpha_G_flat, mu_E_out,
                             mu_G_out);
        benchmark::DoNotOptimize(mu_E_out.data());
        benchmark::DoNotOptimize(mu_G_out.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(n_test) *
                            n_train);
}

BENCHMARK(BM_predictMeanAlphaK)
    ->Args({20, 2})
    ->Args({40, 2})
    ->Args({80, 2})
    ->Args({40, 4})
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
