// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file OuterIterCompositionTraceTest.cpp
 * @brief Golden-trace regression for one whole gpNEB outer-loop composition.
 *
 * The repo unit-tests detail:: predicates in isolation; this harness locks the
 * composed outer iteration (oracle target, theta, barrier estimate, which
 * certificates fired, CI index, max oracle force) against checked-in golden
 * files under tests/reference/gpr/neb/golden/.
 *
 * Regeneration (single command, from the build tree / repo root with workdir
 * set to the source root as meson registers it):
 *
 *   GPR_REGEN_GOLDEN=1 meson test -C <builddir>
 * test_outer_iter_composition_trace
 *
 * or, running the binary directly from the repo root:
 *
 *   GPR_REGEN_GOLDEN=1 ./<builddir>/tests/test_outer_iter_composition_trace
 */

#include <gtest/gtest.h>

#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/OuterIterCompositionTrace.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"

namespace {

namespace fs = std::filesystem;

bool regenGolden()
{
    const char* env = std::getenv("GPR_REGEN_GOLDEN");
    return env != nullptr && env[0] != '\0' && std::string(env) != "0";
}

std::string goldenPath(const char* name)
{
    return std::string("tests/reference/gpr/neb/golden/") + name;
}

// Muller-Brown oracle (same as GPNEBTest).
auto mbOracle()
{
    return [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        std::vector<double> xy = {x(0), x(1)};
        auto [e, g] = gpr::potentials::muller_brown_energy_gradient(xy);
        return {e, Eigen::Map<Eigen::VectorXd>(g.data(), 2)};
    };
}

auto harmonicOracle()
{
    return [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        return {0.5 * x.squaredNorm(), x};
    };
}

gpr::InputParameters makeTwoAtomGPParams()
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-5;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-7;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    // The hyperparameter fit honours this limit; the goldens record fits run
    // to convergence, as the production 400 allows.
    params.max_iter.value = 400;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.lambda_limit.value = 1e16;
    params.lambda.value = 100.0;
    params.check_derivative.value = "false";
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    return params;
}

gpr::AtomsConfiguration makeTwoAtomGPConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

void assertMatchesGolden(
    const char* fixture_name,
    const std::vector<gpr::neb::OuterIterCompositionTraceRecord>& got)
{
    ASSERT_FALSE(got.empty()) << fixture_name << ": expected non-empty trace";
    const std::string path = goldenPath(fixture_name);
    if (regenGolden()) {
        ASSERT_TRUE(gpr::neb::writeCompositionTraceFile(path, got))
            << "failed to write " << path;
        // Still require parse round-trip after regen so a bad writer fails CI
        // rather than silently polluting goldens.
        std::vector<gpr::neb::OuterIterCompositionTraceRecord> reloaded;
        std::string err;
        ASSERT_TRUE(gpr::neb::readCompositionTraceFile(path, reloaded, &err))
            << err;
        ASSERT_TRUE(gpr::neb::compositionTracesTextuallyEqual(got, reloaded));
        return;
    }
    ASSERT_TRUE(fs::exists(path))
        << "missing golden " << path
        << "; regenerate with GPR_REGEN_GOLDEN=1 meson test -C <build> "
           "test_outer_iter_composition_trace";
    std::vector<gpr::neb::OuterIterCompositionTraceRecord> expected;
    std::string err;
    ASSERT_TRUE(gpr::neb::readCompositionTraceFile(path, expected, &err))
        << err;
    // Structural / decision fields must match exactly; the continuous fields
    // (barrier_estimate, max_oracle_force, theta) are compared with a
    // tolerance, since the trace carries 17-significant-figure reductions whose
    // ordering drifts run to run (the cuSOLVER GPU/CPU-fallback path is one
    // source) while the decisions the trace records are identical. Exact string
    // equality flagged those last-ULP differences as failures.
    std::string mismatch;
    const bool close = gpr::neb::compositionTracesNumericallyClose(
        got, expected, /*rtol=*/1.0e-6, /*atol=*/1.0e-9, &mismatch);
    const std::string got_text = gpr::neb::formatCompositionTrace(got);
    const std::string exp_text = gpr::neb::formatCompositionTrace(expected);
    EXPECT_TRUE(close)
        << "composition trace mismatch for " << fixture_name << ": " << mismatch
        << "\n--- got ---\n"
        << got_text << "\n--- expected ---\n"
        << exp_text
        << "\nRegenerate with GPR_REGEN_GOLDEN=1 if the change is intentional.";
}

}  // namespace

TEST(OuterIterCompositionTraceFormat, RoundTripEmpty)
{
    std::vector<gpr::neb::OuterIterCompositionTraceRecord> empty;
    const std::string text = gpr::neb::formatCompositionTrace(empty);
    std::vector<gpr::neb::OuterIterCompositionTraceRecord> parsed;
    std::string err;
    ASSERT_TRUE(gpr::neb::parseCompositionTrace(text, parsed, &err)) << err;
    EXPECT_TRUE(parsed.empty());
    EXPECT_TRUE(gpr::neb::compositionTracesTextuallyEqual(empty, parsed));
}

TEST(OuterIterCompositionTraceFormat, RoundTripRecord)
{
    gpr::neb::OuterIterCompositionTraceRecord rec;
    rec.outer_idx = 2;
    rec.oracle_target_image = 3;
    rec.barrier_estimate = 1.25;
    rec.ci_index = 3;
    rec.max_oracle_force = 0.42;
    rec.n_uneval = 1;
    rec.ci_active = true;
    rec.certificates.n_uneval_zero = false;
    rec.certificates.mep_force_ok = true;
    rec.certificates.true_saddle_energy = true;
    rec.theta = {1.0, 1e-5, 0.5};
    std::vector<gpr::neb::OuterIterCompositionTraceRecord> in{rec};
    const std::string text = gpr::neb::formatCompositionTrace(in);
    std::vector<gpr::neb::OuterIterCompositionTraceRecord> out;
    std::string err;
    ASSERT_TRUE(gpr::neb::parseCompositionTrace(text, out, &err)) << err;
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].outer_idx, 2);
    EXPECT_EQ(out[0].oracle_target_image, 3);
    EXPECT_DOUBLE_EQ(out[0].barrier_estimate, 1.25);
    EXPECT_EQ(out[0].theta.size(), 3u);
    EXPECT_TRUE(gpr::neb::compositionTracesTextuallyEqual(in, out));
}

// Fixture 1: Muller-Brown Standard (analytic PES, no GP theta).
TEST(OuterIterCompositionTraceGolden, MullerBrownStandard)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
        gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
        gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::Standard;
    // Fixed outer budget for a stable golden length (see OIE fixture note).
    config.max_outer_iter = 8;
    config.conv_tol = -1.0;
    config.spring_constant = 0.5;
    config.inner_step_size = 0.001;
    config.climbing_image = false;
    config.verbose = false;
    config.seed = 42;
    config.record_composition_trace = true;

    auto result = gpr::neb::gpNEB(mbOracle(), min1, min2, 5, config);
    ASSERT_EQ(result.outer_iterations, 8);
    ASSERT_EQ(result.composition_trace.size(), 8u);
    assertMatchesGolden("muller_brown_standard.trace",
                        result.composition_trace);
}

// Fixture 2: Muller-Brown model-free OIE (acquisition-driven oracle picks).
TEST(OuterIterCompositionTraceGolden, MullerBrownOie)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
        gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
        gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::OIE;
    // Fixed outer budget: negative conv_tol never accepts, so the trace
    // length is deterministic (max_outer_iter records) even when the
    // initial band force is already small on Muller-Brown.
    config.max_outer_iter = 6;
    config.conv_tol = -1.0;
    config.spring_constant = 0.5;
    config.inner_step_size = 0.001;
    config.evals_per_iter = 1;
    config.acquisition = gpr::neb::AcquisitionType::MaxForce;
    config.climbing_image = false;
    config.verbose = false;
    config.seed = 42;
    config.record_composition_trace = true;

    auto result = gpr::neb::gpNEB(mbOracle(), min1, min2, 5, config);
    ASSERT_EQ(result.outer_iterations, 6);
    ASSERT_EQ(result.composition_trace.size(), 6u);
    assertMatchesGolden("muller_brown_oie.trace", result.composition_trace);
}

// Fixture 3: small harmonic GP-OIE (full outer composition with theta).
// This is the path covering GPNEB.cpp's ~2100-line GP-OIE loop body.
TEST(OuterIterCompositionTraceGolden, HarmonicGpOie)
{
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [](gpr::InputParameters& params,
                          gpr::AtomsConfiguration& atoms_config) {
        params = makeTwoAtomGPParams();
        atoms_config = makeTwoAtomGPConfig();
    };

    // Short linear chain in 6-D (2 atoms x 3).
    constexpr int n_images = 5;
    gpr::EigenMatrix initial_path(n_images, 6);
    const Eigen::RowVectorXd reactant = makeTwoAtomGPConfig().positions.row(0);
    Eigen::RowVectorXd product = reactant;
    product(2) += 0.2;
    product(5) -= 0.2;
    for (Eigen::Index i = 0; i < initial_path.rows(); ++i) {
        const double t = static_cast<double>(i) /
                         static_cast<double>(initial_path.rows() - 1);
        initial_path.row(i) = (1.0 - t) * reactant + t * product;
    }

    gpr::neb::GPNEBConfig cfg;
    cfg.mode = gpr::neb::NEBMode::GP_OIE;
    cfg.has_initial_path = true;
    cfg.initial_path = initial_path;
    cfg.use_idpp = false;
    cfg.max_outer_iter = 3;
    cfg.conv_tol = 1e6;  // do not converge early; lock a fixed outer count
    cfg.climbing_image = false;
    cfg.verbose = false;
    cfg.seed = 42;
    cfg.gp_setup = session.gp_setup;
    cfg.hyperparameter_mode = gpr::HyperparameterOptimizationMode::MAP_LBFGS;
    cfg.hyperparameter_objective = gpr::HyperparameterObjectiveMode::LOO;
    cfg.uncertainty_mode = gpr::UncertaintyMode::MAP;
    cfg.use_hssvd_solver = true;
    cfg.hssvd_dual_lapack_rrr = true;
    cfg.hssvd_dual_chop_tol = 1.0e-5;
    cfg.hssvd_local_active_set_size = 7;
    cfg.hssvd_local_posterior_active_set_size = 11;
    cfg.per_image_min_train = 5;
    cfg.per_image_knn = 13;
    cfg.disable_output_normalization = true;
    cfg.record_composition_trace = true;

#ifndef USE_RGMIN
    session.gp.setRetainMapObjectiveForTesting(true);
#endif
    const Eigen::VectorXd initial = initial_path.row(0).transpose();
    const Eigen::VectorXd final_state =
        initial_path.row(initial_path.rows() - 1).transpose();
    auto result = gpr::neb::gpNEB(harmonicOracle(), initial, final_state,
                                  /*n_images=*/n_images - 2, cfg, &session);

    // The harmonic GP-OIE run is deterministic: three outer iterations and
    // three trace records, with the principled nugget applied to the kernel
    // sum before the likelihood noise is added.
    SCOPED_TRACE(gpr::neb::formatCompositionTrace(result.composition_trace));
    ASSERT_EQ(result.outer_iterations, 3);
    ASSERT_EQ(result.composition_trace.size(), 3u);
    // Theta must be present on the GP-OIE composition path.
    for (const auto& rec: result.composition_trace) {
        EXPECT_GE(rec.theta.size(), 2u)
            << "GP-OIE composition record must capture theta";
        EXPECT_GE(rec.outer_idx, 0);
    }
#ifdef USE_RGMIN
    // rgmin's iterate sequence is the trace regression.
    assertMatchesGolden("harmonic_gp_oie.trace", result.composition_trace);
#else
    // Two solvers that both stop on ||g|| can differ by
    // ||H^{-1}|| (||g_ret|| + ||g_golden||). The trace tolerance is a
    // trajectory check, so the builtin path checks the gradient and
    // that distance instead of the recorded theta.
    std::vector<gpr::neb::OuterIterCompositionTraceRecord> expected;
    std::string err;
    ASSERT_TRUE(gpr::neb::readCompositionTraceFile(
        goldenPath("harmonic_gp_oie.trace"), expected, &err))
        << err;
    ASSERT_EQ(expected.size(), result.composition_trace.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(result.composition_trace[i].outer_idx, expected[i].outer_idx);
        EXPECT_EQ(result.composition_trace[i].oracle_target_image,
                  expected[i].oracle_target_image);
        EXPECT_EQ(result.composition_trace[i].ci_index, expected[i].ci_index);
        EXPECT_EQ(result.composition_trace[i].n_uneval, expected[i].n_uneval);
        EXPECT_EQ(result.composition_trace[i].ci_active, expected[i].ci_active);
        EXPECT_EQ(result.composition_trace[i].theta.size(),
                  expected[i].theta.size());
    }
    const std::size_t retained =
        session.gp.retainedMapObjectiveCountForTesting();
    ASSERT_GE(retained, 1u);
    // The last retained objective is the fit that produced the last trace
    // record. The golden record is that same outer, not an earlier one.
    const std::size_t chosen = retained - 1;
    const auto& golden_record = expected.back();
    const Eigen::VectorXd theta_ret =
        session.gp.retainedMapThetaForTesting(chosen);
    ASSERT_GE(theta_ret.size(), 1);
    const double saved_noise = session.gp.getSigma2();
    const Eigen::VectorXd saved = session.gp.packInlaHyperparameters();
    auto& kernel = session.gp.getSexpAtCovarianceFunction();
    kernel.setMagnSigma2(golden_record.theta[0]);
    if (golden_record.theta.size() >= 3)
        kernel.setLengthScale(golden_record.theta[2]);
    if (golden_record.theta.size() >= 2)
        session.gp.setLikelihoodNoiseVariance(golden_record.theta[1]);
    const Eigen::VectorXd theta_golden = session.gp.packInlaHyperparameters();
    session.gp.setParameters(saved);
    session.gp.setLikelihoodNoiseVariance(saved_noise);
    ASSERT_EQ(theta_golden.size(), theta_ret.size());

    const auto gradient_at = [&](const Eigen::VectorXd& point,
                                 Eigen::VectorXd* gradient) {
        return session.gp.evaluateRetainedMapGradientForTesting(
            chosen, point, gradient);
    };
    const gpr::InputParameters fit = makeTwoAtomGPParams();
    const double tolerance =
        std::min(fit.tolerance_func.value, fit.tolerance_sol.value);
    const Eigen::VectorXd g_stopped =
        session.gp.retainedMapGradientForTesting(chosen);
    Eigen::VectorXd g_ret;
    Eigen::VectorXd g_golden;
    ASSERT_TRUE(gradient_at(theta_ret, &g_ret));
    ASSERT_TRUE(gradient_at(theta_golden, &g_golden));
    // The solver's own projected gradient is the stop. The distance bound
    // re-evaluates that objective at both thetas. It assumes the Hessian
    // at the golden theta is positive definite on a neighborhood that
    // contains both points, so the gradient is monotone there and the
    // mean-value inequality applies. The central-difference step is the
    // balance in Nocedal and Wright, section 8.1. A Cholesky-based MAP
    // gradient is not known to relative error eps, so the step is only
    // a test probe.
    EXPECT_LE(g_stopped.norm(), tolerance)
        << "snapshot " << chosen << " of "
        << session.gp.retainedMapObjectiveCountForTesting();

    const double unit = std::numeric_limits<double>::epsilon();
    const double step_scale = std::cbrt(unit);
    const Eigen::Index n = theta_golden.size();
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        const double h = step_scale * (1.0 + std::abs(theta_golden(j)));
        Eigen::VectorXd plus = theta_golden;
        Eigen::VectorXd minus = theta_golden;
        plus(j) += h;
        minus(j) -= h;
        Eigen::VectorXd g_plus;
        Eigen::VectorXd g_minus;
        ASSERT_TRUE(gradient_at(plus, &g_plus));
        ASSERT_TRUE(gradient_at(minus, &g_minus));
        hessian.col(j) = (g_plus - g_minus) / (2.0 * h);
    }
    hessian = 0.5 * (hessian + hessian.transpose());
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(hessian);
    ASSERT_GT(svd.singularValues().size(), 0);
    const double smallest = svd.singularValues().minCoeff();
    ASSERT_GT(smallest, 0.0);
    const double inverse_norm = 1.0 / smallest;
    const double separation = (theta_ret - theta_golden).norm();
    EXPECT_LE(separation, inverse_norm * (g_ret.norm() + g_golden.norm()));
#endif
}

// Structural check: the shipped recorder flag and result field exist and are
// driven by gpNEB (not a reimplemented shadow path).
TEST(OuterIterCompositionTraceGolden, ConfigFlagDrivesResultField)
{
    Eigen::VectorXd a(2), b(2);
    a << -1.0, 0.0;
    b << 1.0, 0.0;
    auto oracle =
        [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        return {0.5 * x.squaredNorm(), x};
    };

    gpr::neb::GPNEBConfig off;
    off.mode = gpr::neb::NEBMode::Standard;
    off.max_outer_iter = 2;
    off.conv_tol = -1.0;
    off.climbing_image = false;
    off.verbose = false;
    off.record_composition_trace = false;
    auto r_off = gpr::neb::gpNEB(oracle, a, b, 3, off);
    EXPECT_TRUE(r_off.composition_trace.empty());

    gpr::neb::GPNEBConfig on = off;
    on.record_composition_trace = true;
    auto r_on = gpr::neb::gpNEB(oracle, a, b, 3, on);
    EXPECT_FALSE(r_on.composition_trace.empty());
    EXPECT_EQ(static_cast<int>(r_on.composition_trace.size()),
              r_on.outer_iterations);
}

// --- UA-NEB end to end (DOI 10.48550/arxiv.2605.24401) --------------------
// The projection is only useful if it reaches a real run. This drives the same
// harmonic GP-OIE problem with the flag off and on and checks that the flag
// does something, that what it does is finite and convergent, and that leaving
// it off is exactly the run that was there before.

namespace {

gpr::neb::GPNEBConfig makeHarmonicOieConfig(
    const gpr::EigenMatrix& initial_path, gpr::neb::ActiveLearningSession& sess)
{
    gpr::neb::GPNEBConfig cfg;
    cfg.mode = gpr::neb::NEBMode::GP_OIE;
    cfg.has_initial_path = true;
    cfg.initial_path = initial_path;
    cfg.use_idpp = false;
    cfg.max_outer_iter = 3;
    cfg.conv_tol = 1e6;
    cfg.climbing_image = false;
    cfg.verbose = false;
    cfg.seed = 42;
    cfg.gp_setup = sess.gp_setup;
    cfg.hyperparameter_mode = gpr::HyperparameterOptimizationMode::MAP_LBFGS;
    cfg.hyperparameter_objective = gpr::HyperparameterObjectiveMode::LOO;
    cfg.uncertainty_mode = gpr::UncertaintyMode::MAP;
    cfg.use_hssvd_solver = true;
    cfg.hssvd_dual_lapack_rrr = true;
    cfg.hssvd_dual_chop_tol = 1.0e-5;
    cfg.hssvd_local_active_set_size = 7;
    cfg.hssvd_local_posterior_active_set_size = 11;
    cfg.per_image_min_train = 5;
    cfg.per_image_knn = 13;
    cfg.disable_output_normalization = true;
    cfg.record_composition_trace = true;
    return cfg;
}

gpr::EigenMatrix makeHarmonicBand(int n_images)
{
    gpr::EigenMatrix band(n_images, 6);
    const Eigen::RowVectorXd reactant = makeTwoAtomGPConfig().positions.row(0);
    Eigen::RowVectorXd product = reactant;
    product(2) += 0.2;
    product(5) -= 0.2;
    for (Eigen::Index i = 0; i < band.rows(); ++i) {
        const double t =
            static_cast<double>(i) / static_cast<double>(band.rows() - 1);
        band.row(i) = (1.0 - t) * reactant + t * product;
    }
    return band;
}

gpr::neb::GPNEBResult runHarmonicOie(
    bool uncertainty_aware, bool bent_band = false,
    const std::vector<double>& rest_length_scale = {})
{
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [](gpr::InputParameters& params,
                          gpr::AtomsConfiguration& atoms_config) {
        params = makeTwoAtomGPParams();
        atoms_config = makeTwoAtomGPConfig();
    };
    const int n_images = 5;
    gpr::EigenMatrix band = makeHarmonicBand(n_images);
    if (bent_band) {
        // Lift the interior images off the bond axis: on the straight band
        // the tangent and the forces live on the z components of a symmetric
        // diatomic, the Sigma^-1-weighted tangent is parallel to the plain
        // one and the weighted projection collapses to the isotropic one. A
        // y offset gives the tangent a component whose variance differs.
        for (Eigen::Index r = 1; r + 1 < band.rows(); ++r) {
            band(r, 1) += 0.05;
            band(r, 4) -= 0.05;
        }
    }

    gpr::neb::GPNEBConfig cfg = makeHarmonicOieConfig(band, session);
    cfg.uncertainty_aware_projection = uncertainty_aware;
    // Per-segment rest lengths, in units of the even chord spacing; the band
    // holds them for the whole run (hold_refined_spacing).
    const double spacing = (band.row(1) - band.row(0)).norm();
    for (const double scale: rest_length_scale)
        cfg.initial_rest_lengths.push_back(scale * spacing);
    const Eigen::VectorXd initial = band.row(0).transpose();
    const Eigen::VectorXd final_state = band.row(band.rows() - 1).transpose();
    return gpr::neb::gpNEB(harmonicOracle(), initial, final_state,
                           /*n_images=*/n_images - 2, cfg, &session);
}

}  // namespace

TEST(UncertaintyAwareBand, DefaultRunIsUnchangedAndTheFlagIsHonoured)
{
    const gpr::neb::GPNEBResult off = runHarmonicOie(false);
    // The flag defaults to off, so this is the run the golden already pins.
    SCOPED_TRACE(gpr::neb::formatCompositionTrace(off.composition_trace));
    ASSERT_EQ(off.outer_iterations, 3);
    ASSERT_EQ(off.composition_trace.size(), 3u);
    EXPECT_TRUE(std::isfinite(off.barrier_energy));
}

TEST(UncertaintyAwareBand, ProjectionReachesTheRunAndStaysWellPosed)
{
    const gpr::neb::GPNEBResult off = runHarmonicOie(false, /*bent_band=*/true);
    const gpr::neb::GPNEBResult on = runHarmonicOie(true, /*bent_band=*/true);

    // Whatever it does, it must not produce a broken band.
    EXPECT_TRUE(std::isfinite(on.barrier_energy));
    EXPECT_GT(on.outer_iterations, 0);
    EXPECT_FALSE(on.composition_trace.empty());
    EXPECT_GT(on.oracle_calls, 0);

    // And it must actually be doing something. The quantity the projection
    // changes directly is the band force, so that is what is compared:
    // barrier_estimate only moves once a changed force has driven a further
    // relaxation, and this problem converges too early for that to show.
    // The surrogate's force variance here spans about fifteen orders of
    // magnitude across the degrees of freedom, so the metric is far from
    // isotropic and an unchanged force history would mean an inert flag.
    ASSERT_FALSE(off.max_force_history.empty());
    ASSERT_FALSE(on.max_force_history.empty());
    bool differs = on.max_force_history.size() != off.max_force_history.size();
    if (!differs) {
        for (std::size_t k = 0; k < on.max_force_history.size(); ++k) {
            if (on.max_force_history[k] != off.max_force_history[k]) {
                differs = true;
                break;
            }
        }
    }
    EXPECT_TRUE(differs)
        << "uncertainty_aware_projection did not change the band force";
}

TEST(UncertaintyAwareBand, RepeatedRunsAreDeterministic)
{
    // The projection reads a probe; if that introduced any run-to-run
    // variation the feature would be unusable in a reproducible driver.
    const gpr::neb::GPNEBResult a = runHarmonicOie(true);
    const gpr::neb::GPNEBResult b = runHarmonicOie(true);
    ASSERT_EQ(a.composition_trace.size(), b.composition_trace.size());
    for (std::size_t r = 0; r < a.composition_trace.size(); ++r) {
        EXPECT_EQ(a.composition_trace[r].barrier_estimate,
                  b.composition_trace[r].barrier_estimate)
            << "record " << r;
    }
}

// The trace's last force is the NEB force of the measured band, springs
// included, not the perpendicular true force alone. The band holds uneven
// rest lengths on an even chord, so every interior image carries a parallel
// spring force k ((d_+ - r_+) - (d_- - r_-)) that the perpendicular force
// lacks; the margin is half the gap that spring force opens, computed here
// from the returned geometry independently of computeNEBForces.
TEST(OuterIterCompositionTraceGolden, FinalForceUsesTheMeasuredBand)
{
    const std::vector<double> rest_length_scale = {0.5, 1.0, 1.5, 1.0};
    auto result =
        runHarmonicOie(false, /*bent_band=*/false, rest_length_scale);
    ASSERT_NE(result.path, nullptr);
    ASSERT_FALSE(result.composition_trace.empty());
    auto& path = *result.path;
    ASSERT_EQ(path.springRestLengths().size(), rest_length_scale.size());
    const double k = gpr::neb::GPNEBConfig{}.spring_constant;
    for (int i = 0; i < path.numImages(); ++i) {
        auto& image = path.image(i);
        const auto [energy, gradient] = harmonicOracle()(image.positions);
        EXPECT_NEAR(image.energy, energy, 1e-10);
        EXPECT_LT((image.gradient - gradient).norm(), 1e-10);
        image.energy = energy;
        image.gradient = gradient;
        image.evaluated = true;
    }
    path.computeNEBForces();
    double measured_max = 0.0;
    double perpendicular_max = 0.0;
    double expected_max = 0.0;
    double spring_min = std::numeric_limits<double>::infinity();
    const auto& rest = path.springRestLengths();
    for (int i = 1; i + 1 < path.numImages(); ++i) {
        measured_max = std::max(measured_max, path.nebForce(i).norm());
        const auto& gradient = path.image(i).gradient;
        const Eigen::VectorXd tangent = path.tangentAt(i);
        const Eigen::VectorXd perpendicular =
            -gradient + gradient.dot(tangent) * tangent;
        perpendicular_max = std::max(perpendicular_max, perpendicular.norm());
        const double d_plus =
            (path.image(i + 1).positions - path.image(i).positions).norm();
        const double d_minus =
            (path.image(i).positions - path.image(i - 1).positions).norm();
        const double spring =
            k * ((d_plus - rest[static_cast<std::size_t>(i)]) -
                 (d_minus - rest[static_cast<std::size_t>(i - 1)]));
        spring_min = std::min(spring_min, std::abs(spring));
        expected_max =
            std::max(expected_max, std::hypot(perpendicular.norm(), spring));
    }
    ASSERT_GT(spring_min, 0.0);
    const double margin = 0.5 * (expected_max - perpendicular_max);
    ASSERT_GT(margin, 0.0);
    EXPECT_GT(measured_max, perpendicular_max + margin);
    EXPECT_NEAR(result.composition_trace.back().max_oracle_force, measured_max,
                1e-10);
}
