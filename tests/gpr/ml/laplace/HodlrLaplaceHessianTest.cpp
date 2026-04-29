// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// HODLR vs dense agreement test for the Laplace observed-information
// Hessian assembled via assembleExactHessian. Pin the architectural
// claim that switching gpr::GaussianProcessRegression::setApproxMode
// from NONE (cached dense Cholesky factor L) to HODLR (stack-local
// gpr::linalg::hodlr::HodlrFactor on the recomputed training covariance
// K) leaves the polarisation-derived p x p Hessian Frobenius-close to
// its dense reference.
//
// The test:
//
//   1. Builds a deterministic synthetic GP fixture with n_obs = 30
//      observations of 2 movable atoms (D=3 spatial dims), giving a
//      stacked target/training-covariance dimension of n = 7 * n_obs =
//      210 -- comfortably above the 200-row floor in the spec.
//   2. Drives assembleExactHessian (the public entry point that
//      fitLaplaceFromScratch invokes internally) twice: once with
//      ApproxMode::NONE and once with ApproxMode::HODLR.
//   3. Asserts ||H_NONE - H_HODLR||_F / ||H_NONE||_F < 1e-5.
//   4. Reports wall time before / after for the per-call Hessian
//      assembly so the bench-expectation comparison can be cross-
//      checked from the test log.
//
// 1e-5 is the budget the dimer/Laplace acceptance bar in the
// HodlrCurvatureProbe.h docstring sets for the Frobenius-norm
// agreement. Bound is conservative w.r.t. the production HODLR
// tol=1e-8 because each probe accumulates two independent
// solve_mat-derived terms (trace_adad and trace_ae) across the
// p(p+1)/2 polarisation entries.
//
// HodlrSVGDOracleTest covers the SVGD/oracle path; this test covers
// the Laplace/Hessian path. Both consumers share the HodlrFactor
// math layer but exercise it through different per-call entry points.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

#include "../../../../backend/Macros.h"
#include "../../../../gpr/Enums.h"  // for ApproxMode
#include "../../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../../structures/Structures.h"

namespace gpr {
namespace tests {
namespace {

// Synthetic GP problem with n_obs observations on a 1D-stretched dimer.
// Same shape contract as the ScalapackScalingTest fixture (block_size=7
// per observation, single pair type) so the kernel assembly path is the
// canonical SexpAt + ConstantCF + LikGaussian stack the HODLR backend
// is calibrated against.
struct LaplaceHessianFixture {
    int n_obs = 0;
    gpr::AtomsConfiguration cfg;
    gpr::Observation obs;
};

void buildLaplaceHessianFixture(LaplaceHessianFixture& data, int n_obs)
{
    data.n_obs = n_obs;

    data.cfg.positions.resize(1, 6);
    data.cfg.positions.setZero();
    data.cfg.positions(0, 5) = 3.0;
    data.cfg.is_frozen.resize(1, 2);
    data.cfg.is_frozen.setConstant(MOVING_ATOM);
    data.cfg.id.resize(1, 2);
    data.cfg.id(0, 0) = 0;
    data.cfg.id(0, 1) = 1;
    data.cfg.atomicNrs.resize(1, 2);
    data.cfg.atomicNrs.setConstant(1);
    data.cfg.type.resize(1, 2);
    data.cfg.type.setZero();
    data.cfg.atoms_mov.resize(2);
    data.cfg.atoms_mov.type.resize(1, 2);
    data.cfg.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < 2; ++i) {
        gpr::coord::set(data.cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(data.cfg.positions, i));
    }
    data.cfg.pairtype.resize(1, 1);
    data.cfg.pairtype(0, 0) = 0;
    data.cfg.n_pt = 1;

    data.obs.R.resize(n_obs, 6);
    data.obs.E.resize(n_obs, 1);
    data.obs.G.resize(n_obs, 6);
    for (int i = 0; i < n_obs; ++i) {
        const double t = 2.5 + 0.05 * i;
        data.obs.R(i, 0) = 0.0;
        data.obs.R(i, 1) = 0.0;
        data.obs.R(i, 2) = 0.0;
        data.obs.R(i, 3) = 0.0;
        data.obs.R(i, 4) = 0.0;
        data.obs.R(i, 5) = t;
        const double dr = t - 2.9;
        data.obs.E(i, 0) = 0.5 * dr * dr;
        const double f = dr / std::max(t, 1e-10);
        data.obs.G(i, 0) = 0.0;
        data.obs.G(i, 1) = 0.0;
        data.obs.G(i, 2) = -f;
        data.obs.G(i, 3) = 0.0;
        data.obs.G(i, 4) = 0.0;
        data.obs.G(i, 5) = f;
    }
}

void buildHighDimensionalLaplaceFixture(LaplaceHessianFixture& data,
                                        int n_obs, int n_atoms)
{
    data.n_obs = n_obs;
    const int D = 3 * n_atoms;

    data.cfg.positions.resize(1, D);
    data.cfg.is_frozen.resize(1, n_atoms);
    data.cfg.is_frozen.setConstant(MOVING_ATOM);
    data.cfg.id.resize(1, n_atoms);
    data.cfg.atomicNrs.resize(1, n_atoms);
    data.cfg.atomicNrs.setConstant(29);
    data.cfg.type.resize(1, n_atoms);
    data.cfg.type.setZero();
    data.cfg.atoms_mov.resize(n_atoms);
    data.cfg.atoms_mov.type.resize(1, n_atoms);
    data.cfg.atoms_mov.type.setZero();
    for (int a = 0; a < n_atoms; ++a) {
        data.cfg.id(0, a) = a;
        data.cfg.positions(0, 3 * a) = 0.2 * static_cast<double>(a);
        data.cfg.positions(0, 3 * a + 1) =
            std::sin(0.13 * static_cast<double>(a));
        data.cfg.positions(0, 3 * a + 2) =
            std::cos(0.11 * static_cast<double>(a));
        gpr::coord::set(data.cfg.atoms_mov.positions, 0, a,
                        gpr::coord::at(data.cfg.positions, a));
    }
    data.cfg.pairtype.resize(1, 1);
    data.cfg.pairtype(0, 0) = 0;
    data.cfg.n_pt = 1;

    data.obs.R.resize(n_obs, D);
    data.obs.E.resize(n_obs, 1);
    data.obs.G.resize(n_obs, D);
    for (int i = 0; i < n_obs; ++i) {
        const double phase = 0.17 * static_cast<double>(i + 1);
        double energy = 0.0;
        for (int a = 0; a < n_atoms; ++a) {
            for (int d = 0; d < 3; ++d) {
                const int col = 3 * a + d;
                const double amp =
                    0.01 * std::sin(phase + 0.07 * col);
                data.obs.R(i, col) = data.cfg.positions(0, col) + amp;
                data.obs.G(i, col) = -amp;
                energy += 0.5 * amp * amp;
            }
        }
        data.obs.E(i, 0) = energy;
    }
}

// Common GP InputParameters for the Hessian fixture. Hyperparameters
// match the ScalapackScalingTest defaults: well-conditioned PD kernel
// at the synthetic dimer geometries above.
gpr::InputParameters makeLaplaceHessianParameters()
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-6;
    params.sigma2.value = 1e-8;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 5;
    params.tolerance_func.value = 1e-4;
    params.tolerance_sol.value = 1e-4;
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    params.check_derivative.value = "false";
    params.report_level.value = 0;
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 20;
    return params;
}

}  // namespace

class HodlrLaplaceHessianTest : public ::testing::Test {};

// Drives a fully-initialised GP through assembleExactHessian once per
// approx-mode branch and returns (H, ms_per_call) so the test body can
// compare them. Sharing the helper keeps the two timing windows symmetric
// (same fixture + same warm-up + same N_REPEATS averaging logic).
struct HessianRun {
    Eigen::MatrixXd H;
    double ms_per_call = 0.0;
    bool ok = false;
};

struct LaplacePredictionRun {
    gpr::Observation mean;
    gpr::Observation variance;
    bool ok = false;
};

HessianRun runHessianAssembly(const LaplaceHessianFixture& data,
                              const gpr::InputParameters& params,
                              gpr::ApproxMode mode,
                              int n_repeats)
{
    HessianRun out;

    gpr::GaussianProcessRegression model;
    model.initialize(params, data.cfg);
    model.setHyperparameters(data.obs, data.cfg);
    model.setApproxMode(mode);
    // updateModelWithFullData runs decomposeCovarianceMatrix +
    // calculateMeanPrediction so b, L, alpha are all populated when
    // assembleExactHessian is called below.
    model.updateModelWithFullData(data.obs);

    aux::AuxiliaryFunctionality aux_func;
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    Eigen::VectorXd y;
    aux_func.assembleMatrixOfRepetitiveCoordinates(data.obs.R, x, x_ind);
    aux_func.assembleVectorFromEnergyAndGradient(data.obs, y);

    // Hyperparameter-vector length: 1 (log magnSigma2) + n_ls + 1 (log
    // noise). For the single-pair-type fixture above n_ls = 1, so p = 3.
    const int n_ls = static_cast<int>(
        model.getSexpAtCovarianceFunction().getLengthScaleRef().size());
    const int p = 1 + n_ls + 1;

    // Warm-up call so the first timed iteration does not absorb any
    // first-touch allocation cost (Eigen aligned heap pools, BLACS
    // descriptor cache under SCALAPACK, HODLR ACA workspace).
    {
        Eigen::MatrixXd H_warm;
        const bool warm_ok =
            model.assembleExactHessian(x_ind, x, y, p, H_warm);
        if (!warm_ok) {
            return out;  // ok = false
        }
    }

    Eigen::MatrixXd H_last;
    const auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < n_repeats; ++r) {
        if (!model.assembleExactHessian(x_ind, x, y, p, H_last)) {
            return out;  // ok = false
        }
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    out.ms_per_call =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / n_repeats;
    out.H = std::move(H_last);
    out.ok = true;
    return out;
}

Eigen::VectorXd flattenPrediction(const gpr::Observation& obs)
{
    Eigen::VectorXd flat(
        static_cast<Eigen::Index>(obs.E.size() + obs.G.size()));
    std::copy_n(obs.E.data(), obs.E.size(), flat.data());
    std::copy_n(obs.G.data(), obs.G.size(), flat.data() + obs.E.size());
    return flat;
}

bool predictionIsFinite(const gpr::Observation& obs)
{
    return Eigen::Map<const Eigen::VectorXd>(obs.E.data(), obs.E.size())
               .allFinite() &&
           Eigen::Map<const Eigen::VectorXd>(obs.G.data(), obs.G.size())
               .allFinite();
}

LaplacePredictionRun runLaplacePrediction(const LaplaceHessianFixture& data,
                                          const gpr::InputParameters& params,
                                          gpr::ApproxMode mode)
{
    LaplacePredictionRun out;

    gpr::GaussianProcessRegression model;
    model.initialize(params, data.cfg);
    model.setHyperparameters(data.obs, data.cfg);
    model.setApproxMode(mode);
    model.optimize(data.obs);
    model.updateModelWithFullData(data.obs);

    gpr::Observation query;
    query.R.resize(3, 6);
    query.R.setZero();
    query.R(0, 5) = 2.85;
    query.R(1, 5) = 3.05;
    query.R(2, 5) = 3.25;
    query.E.resize(1, query.R.rows());
    query.E.setZero();
    query.G.resize(query.R.rows(), query.R.cols());
    query.G.setZero();

    out.mean = query;
    out.variance = query;
    model.calculatePotentialLaplace(out.mean);
    model.calculateVarianceLaplace(out.variance);
    out.ok = predictionIsFinite(out.mean) && predictionIsFinite(out.variance);
    return out;
}

TEST_F(HodlrLaplaceHessianTest, HessianMatchesDenseWithin1e5OnSyntheticFixture)
{
    constexpr int N_OBS = 30;        // -> 7 * 30 = 210 stacked targets
    constexpr double FROB_TOL = 1e-5;
    constexpr int N_REPEATS = 5;     // wall-time averaging window

    LaplaceHessianFixture data;
    buildLaplaceHessianFixture(data, N_OBS);
    const auto params = makeLaplaceHessianParameters();

    // Dense reference. Fresh model per branch so neither path inherits
    // cached state from the other; they share input (data.obs, data.cfg,
    // params) but not the GP's internal members.
    const HessianRun dense_run =
        runHessianAssembly(data, params, gpr::ApproxMode::NONE, N_REPEATS);
    ASSERT_TRUE(dense_run.ok)
        << "Dense assembleExactHessian failed on the synthetic fixture; "
        << "test cannot validate the HODLR branch agreement.";

    // HODLR variant. Same synthetic inputs, fresh GP model.
    const HessianRun hodlr_run =
        runHessianAssembly(data, params, gpr::ApproxMode::HODLR, N_REPEATS);
    ASSERT_TRUE(hodlr_run.ok)
        << "HODLR assembleExactHessian failed on the synthetic fixture; "
        << "the HODLR backend should fall back to dense rather than fail "
        << "on a well-conditioned 210x210 SexpAt + ConstantCF + LikGaussian "
        << "kernel.";

    ASSERT_EQ(hodlr_run.H.rows(), dense_run.H.rows())
        << "Hessian dimension mismatch between dense and HODLR paths.";
    ASSERT_EQ(hodlr_run.H.cols(), dense_run.H.cols());

    const double frob_diff = (dense_run.H - hodlr_run.H).norm();
    const double frob_ref = dense_run.H.norm();
    ASSERT_GT(frob_ref, 0.0) << "Dense Hessian is identically zero.";
    const double frob_rel = frob_diff / frob_ref;

    std::cout << "  [HodlrLaplaceHessianTest] n_obs=" << N_OBS
              << " kernel_dim=" << (7 * N_OBS)
              << " H_dense_ms_per_call=" << dense_run.ms_per_call
              << " H_hodlr_ms_per_call=" << hodlr_run.ms_per_call
              << " frob_rel=" << frob_rel
              << " (tol=" << FROB_TOL << ")\n";

    EXPECT_LE(frob_rel, FROB_TOL)
        << "Laplace Hessian Frobenius relative error " << frob_rel
        << " exceeds tolerance " << FROB_TOL << " on a "
        << (7 * N_OBS) << "x" << (7 * N_OBS) << " kernel. "
        << "||H_dense||_F=" << frob_ref
        << " ||H_dense - H_hodlr||_F=" << frob_diff;
}

TEST_F(HodlrLaplaceHessianTest, LaplaceGridPredictionMatchesDenseWithHodlr)
{
    constexpr int N_OBS = 30;
    constexpr double REL_TOL = 1e-3;

    LaplaceHessianFixture data;
    buildLaplaceHessianFixture(data, N_OBS);
    const auto params = makeLaplaceHessianParameters();

    const LaplacePredictionRun dense_run =
        runLaplacePrediction(data, params, gpr::ApproxMode::NONE);
    ASSERT_TRUE(dense_run.ok);
    const LaplacePredictionRun hodlr_run =
        runLaplacePrediction(data, params, gpr::ApproxMode::HODLR);
    ASSERT_TRUE(hodlr_run.ok);

    ASSERT_EQ(dense_run.mean.E.cols(), hodlr_run.mean.E.cols());
    ASSERT_EQ(dense_run.mean.G.rows(), hodlr_run.mean.G.rows());
    ASSERT_EQ(dense_run.variance.E.cols(), hodlr_run.variance.E.cols());
    ASSERT_EQ(dense_run.variance.G.rows(), hodlr_run.variance.G.rows());

    const Eigen::VectorXd dense_mean = flattenPrediction(dense_run.mean);
    const Eigen::VectorXd hodlr_mean = flattenPrediction(hodlr_run.mean);
    const Eigen::VectorXd dense_var = flattenPrediction(dense_run.variance);
    const Eigen::VectorXd hodlr_var = flattenPrediction(hodlr_run.variance);

    const double mean_rel =
        (dense_mean - hodlr_mean).norm() / std::max(1.0, dense_mean.norm());
    const double var_rel =
        (dense_var - hodlr_var).norm() / std::max(1.0, dense_var.norm());

    EXPECT_LE(mean_rel, REL_TOL)
        << "Laplace grid mean dense/HODLR relative mismatch";
    EXPECT_LE(var_rel, REL_TOL)
        << "Laplace grid variance dense/HODLR relative mismatch";
}

TEST_F(HodlrLaplaceHessianTest,
       HighDimensionalLaplacePredictionMatchesDenseWithHodlr)
{
    constexpr int N_OBS = 6;
    constexpr int N_ATOMS = 16;
    constexpr double REL_TOL = 1e-3;

    LaplaceHessianFixture data;
    buildHighDimensionalLaplaceFixture(data, N_OBS, N_ATOMS);
    auto params = makeLaplaceHessianParameters();
    params.gp_sigma2.value = 1e-6;
    params.jitter_sigma2.value = 1e-5;
    params.sigma2.value = 1e-6;

    const LaplacePredictionRun dense_run =
        runLaplacePrediction(data, params, gpr::ApproxMode::NONE);
    ASSERT_TRUE(dense_run.ok);
    const LaplacePredictionRun hodlr_run =
        runLaplacePrediction(data, params, gpr::ApproxMode::HODLR);
    ASSERT_TRUE(hodlr_run.ok);

    ASSERT_EQ(dense_run.mean.E.cols(), hodlr_run.mean.E.cols());
    ASSERT_EQ(dense_run.mean.G.rows(), hodlr_run.mean.G.rows());
    ASSERT_EQ(dense_run.variance.E.cols(), hodlr_run.variance.E.cols());
    ASSERT_EQ(dense_run.variance.G.rows(), hodlr_run.variance.G.rows());

    const Eigen::VectorXd dense_mean = flattenPrediction(dense_run.mean);
    const Eigen::VectorXd hodlr_mean = flattenPrediction(hodlr_run.mean);
    const Eigen::VectorXd dense_var = flattenPrediction(dense_run.variance);
    const Eigen::VectorXd hodlr_var = flattenPrediction(hodlr_run.variance);

    const double mean_rel =
        (dense_mean - hodlr_mean).norm() / std::max(1.0, dense_mean.norm());
    const double var_rel =
        (dense_var - hodlr_var).norm() / std::max(1.0, dense_var.norm());

    std::cout << "  [HodlrLaplaceHessianTest] high_dim n_obs=" << N_OBS
              << " n_atoms=" << N_ATOMS
              << " kernel_dim=" << (N_OBS * (3 * N_ATOMS + 1))
              << " mean_rel=" << mean_rel
              << " var_rel=" << var_rel
              << " (tol=" << REL_TOL << ")\n";

    EXPECT_LE(mean_rel, REL_TOL)
        << "High-dimensional Laplace grid mean dense/HODLR relative mismatch";
    EXPECT_LE(var_rel, REL_TOL)
        << "High-dimensional Laplace grid variance dense/HODLR relative mismatch";
}

// Larger fixture (n_obs = 100 -> kernel_dim = 700) to push the dense
// per-probe O(N^3) cost up far enough that the HODLR factorisation
// overhead amortises. At n_obs=30 the kernel re-evaluation +
// HODLR-tree build dominate the per-probe savings; at n_obs=100 the
// p(p+1)/2 = 6 dense triangular solves on a 700x700 matrix start to
// outweigh the HODLR setup. The dense path also benefits from a
// across-call ScalapackState::cached_inv (single pdpotri amortised
// over both timing windows in this test process), so the reported
// dense ms_per_call is a lower bound; in production each Laplace fit
// pays the pdpotri once.
TEST_F(HodlrLaplaceHessianTest, HessianTimingScalesAtN700)
{
    constexpr int N_OBS = 100;       // -> 7 * 100 = 700 stacked targets
    constexpr double FROB_TOL = 1e-5;
    constexpr int N_REPEATS = 3;

    LaplaceHessianFixture data;
    buildLaplaceHessianFixture(data, N_OBS);
    const auto params = makeLaplaceHessianParameters();

    const HessianRun dense_run =
        runHessianAssembly(data, params, gpr::ApproxMode::NONE, N_REPEATS);
    ASSERT_TRUE(dense_run.ok)
        << "Dense assembleExactHessian failed at N_OBS=" << N_OBS;
    const HessianRun hodlr_run =
        runHessianAssembly(data, params, gpr::ApproxMode::HODLR, N_REPEATS);
    ASSERT_TRUE(hodlr_run.ok)
        << "HODLR assembleExactHessian failed at N_OBS=" << N_OBS;

    const double frob_diff = (dense_run.H - hodlr_run.H).norm();
    const double frob_ref = dense_run.H.norm();
    ASSERT_GT(frob_ref, 0.0);
    const double frob_rel = frob_diff / frob_ref;

    const double speedup =
        dense_run.ms_per_call / std::max(hodlr_run.ms_per_call, 1e-12);

    std::cout << "  [HodlrLaplaceHessianTest] n_obs=" << N_OBS
              << " kernel_dim=" << (7 * N_OBS)
              << " H_dense_ms_per_call=" << dense_run.ms_per_call
              << " H_hodlr_ms_per_call=" << hodlr_run.ms_per_call
              << " speedup=" << speedup
              << "x frob_rel=" << frob_rel
              << " (tol=" << FROB_TOL << ")\n";

    EXPECT_LE(frob_rel, FROB_TOL)
        << "Laplace Hessian Frobenius relative error " << frob_rel
        << " exceeds tolerance " << FROB_TOL << " at N_OBS=" << N_OBS;
}

}  // namespace tests
}  // namespace gpr
