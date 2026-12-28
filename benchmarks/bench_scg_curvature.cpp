// SPDX-License-Identifier: MIT
// Benchmark for SCG optimization with exact vs finite-difference curvature.
// Uses the same fixture as SCGTest to ensure valid coordinate layout.

#include <benchmark/benchmark.h>

#include <Eigen/Dense>

#include "../gpr/ml/GaussianProcessRegression.h"
#include "../gpr/ml/RgminScg.h"
#include "../managers/io/FileManager.h"
#include "../structures/Structures.h"

namespace {

// Reuse SCG test fixture setup for valid coordinate layout
struct SCGFixture {
    gpr::GaussianProcessRegression model;
    Eigen::VectorXd w;
    Eigen::VectorXd y;
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;

    SCGFixture()
    {
        gpr::EigenMatrix tmp_matrix(14, 7);
        gpr::FieldMatrixd tmp;
        gpr::AtomsConfiguration conf_info;
        gpr::PriorBase parameters;
        gpr::GPRSetup gpr_parameters;
        gpr::io::FileManager io_manager;

        w.resize(3);
        y.resize(14);
        x.resize(14, 6);
        x_ind.resize(14);

        model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
        conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
        conf_info.atoms_froz_active.type.resize(1, 26);
        conf_info.atoms_mov.type.resize(1, 2);
        conf_info.pairtype.resize(2, 2);

        w << -18.7861445569979e+000, -7.02546595438817e+000,
            -7.02546595438817e+000;

        y << 0.00000000000000e+000, 370.498489473903e-006,
            22.2174753484639e-003, 21.4452456338877e-003,
            -22.2402530044595e-003, -33.1231900862804e-003,
            18.5353722102027e-003, 28.3157675762483e-003,
            -17.3837548235882e-003, -15.8030003032378e-003,
            21.9137885404279e-003, 20.8628464314946e-003,
            -25.8161071576406e-003, -38.3251019392285e-003;

        tmp.resize(14, 7);
        io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat", tmp);
        tmp_matrix = tmp;
        x = tmp_matrix.block(0, 0, 14, 6);
        x_ind = tmp_matrix.col(6);

        io_manager.readFromPlainFile(
            "tests/reference/gpr/ml/ConfigurationFrozen.dat",
            conf_info.atoms_froz_active.positions);

        conf_info.atoms_mov.type.setConstant(0);
        conf_info.atoms_froz_active.type.setConstant(1);
        conf_info.pairtype(0, 0) = 0;
        conf_info.pairtype(0, 1) = 1;
        conf_info.pairtype(1, 0) = 1;
        conf_info.pairtype(1, 1) = EMPTY;
        conf_info.n_pt = 2;

        model.getLikGaussian().setSigma2(10.0000000000000e-009);
        parameters.setMu(0.);
        parameters.setS2(1.);
        parameters.setNu(20.);
        model.getSexpAtCovarianceFunction().setPriorParametersGaussian(
            parameters);
        model.getSexpAtCovarianceFunction().setPriorParametersSqrtt(parameters);
        model.getSexpAtCovarianceFunction().setMagnSigma2(
            6.93874748072254e-009);
        model.getSexpAtCovarianceFunction().setLengthScale(
            888.953211438594e-006);
        model.getSexpAtCovarianceFunction().setConfInfo(conf_info);
        model.getConstantCovarianceFunction().setConstSigma2(1.);
        gpr_parameters.jitter_sigma2 = 0.;
        model.setParameters(gpr_parameters);
    }
};

// Benchmark: evaluateEnergyAndGradient (the per-iteration SCG cost)
void BM_EnergyAndGradient(benchmark::State& state)
{
    SCGFixture fix;
    double energy = 0.0;
    Eigen::VectorXd gradient;

    for (auto _: state) {
        gpr::EnergyAndGradient eg(energy, gradient);
        fix.model.evaluateEnergyAndGradient(fix.w, fix.x, fix.x_ind, fix.y, eg);
        benchmark::DoNotOptimize(energy);
        benchmark::DoNotOptimize(gradient.data());
    }
    state.SetItemsProcessed(state.iterations());
}

BENCHMARK(BM_EnergyAndGradient)->Unit(benchmark::kMicrosecond);

// Benchmark: evaluateDirectionalCurvature (the exact curvature cost)
void BM_DirectionalCurvature(benchmark::State& state)
{
    SCGFixture fix;

    // Evaluate once to decompose the covariance matrix
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient eg(energy, gradient);
    fix.model.evaluateEnergyAndGradient(fix.w, fix.x, fix.x_ind, fix.y, eg);

    // Direction = negative gradient (typical SCG search direction)
    Eigen::VectorXd direction = -gradient;

    double curvature = 0.0;

    for (auto _: state) {
        fix.model.evaluateDirectionalCurvature(fix.x_ind, fix.x, fix.y,
                                               direction, curvature);
        benchmark::DoNotOptimize(curvature);
    }
    state.SetItemsProcessed(state.iterations());
}

BENCHMARK(BM_DirectionalCurvature)->Unit(benchmark::kMicrosecond);

// One analytic NLML Hessian-vector product at the factor the gradient built.
void BM_NlmlHessianVector(benchmark::State& state)
{
    SCGFixture fix;

    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient eg(energy, gradient);
    fix.model.evaluateEnergyAndGradient(fix.w, fix.x, fix.x_ind, fix.y, eg);

    const Eigen::VectorXd direction = -gradient;
    Eigen::VectorXd product;
    if (!fix.model.evaluateNlmlHessianVector(fix.x_ind, fix.x, fix.y, direction,
                                             product)) {
        state.SkipWithError("NLML Hessian-vector product failed");
        return;
    }

    for (auto _: state) {
        bool ready = fix.model.evaluateNlmlHessianVector(
            fix.x_ind, fix.x, fix.y, direction, product);
        benchmark::DoNotOptimize(ready);
        benchmark::DoNotOptimize(product.data());
    }
    state.SetItemsProcessed(state.iterations());
}

BENCHMARK(BM_NlmlHessianVector)->Unit(benchmark::kMicrosecond);

// Benchmark: full SCG optimization
// Arg: curvature_mode (0=EXACT, 1=FINITE_DIFFERENCE, 2=NLML_HESSIAN_VECTOR)
void BM_SCGOptimization(benchmark::State& state)
{
    const auto mode = static_cast<gpr::ScgCurvatureMode>(state.range(0));
    const int max_iter = state.range(1);

    for (auto _: state) {
        state.PauseTiming();
        SCGFixture fix;
        funcmin::RgminScg scg;
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = max_iter;
        settings.common.report_level = 0;
        settings.common.tolerance_func = 1e-8;
        settings.common.tolerance_sol = 1e-8;
        settings.lambda = 10.0;
        settings.lambda_limit = 1e20;
        settings.curvature_mode = mode;
        scg.setAlgorithmSettings(settings);
        Eigen::VectorXd w = fix.w;
        state.ResumeTiming();

        scg.optimize(fix.x, fix.x_ind, fix.y, w,
                     &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                     fix.model, /*barrier_strength=*/0);

        benchmark::DoNotOptimize(w.data());
    }
    state.SetItemsProcessed(state.iterations());
}

BENCHMARK(BM_SCGOptimization)
    ->Args({0, 50})  // EXACT, 50 iterations
    ->Args({1, 50})  // FINITE_DIFFERENCE, 50 iterations
    ->Args({2, 50})  // NLML_HESSIAN_VECTOR, 50 iterations
    ->Unit(benchmark::kMillisecond);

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
