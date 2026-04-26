// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// HODLR vs dense agreement test for the SCG hyperparameter oracle
// (evaluateEnergyAndGradient -- the FULL distributed wrapper that SCG
// hands to its line search, NOT the per-rank local oracle that the SVGD
// test exercises). Pin the architectural claim:
//
// switching gpr::GaussianProcessRegression::setApproxMode from NONE
// (dense Eigen LLT inside decomposeCovarianceMatrix + dense
// cholesky_inverse(L) inside evaluateGradient) to HODLR
// (gpr::linalg::hodlr::HodlrFactor on the decomposed kernel +
// HodlrFactor::solve_mat for invC) must keep the SCG inner-loop NLML
// gradient agreeing with the dense path within a 1e-4 relative L2
// budget across 30 random theta perturbations on the SCG fixture.
//
// The test:
//
//   1. Sets up the same SCG fixture used by SCGTest and the
//      HodlrSVGDOracleTest -- 14 stacked (E, G) targets, p = 3
//      hyperparameters, well-conditioned post-SCG state. Single source
//      of truth would be nicer but each fixture is inlined in its
//      consumer in this repo and we follow the convention.
//   2. Generates 30 hyperparameter perturbations w_k = w_star +
//      delta_k, delta_k ~ N(0, 0.05). The 0.05 stddev keeps the kernel
//      SPD (well within the SCG basin) while walking far enough to
//      exercise HODLR factorisation across different ACA-rank regimes.
//   3. For each w_k, calls evaluateEnergyAndGradient (the distributed
//      wrapper) once with ApproxMode::NONE and once with
//      ApproxMode::HODLR. Asserts:
//        - Energy agreement: |E_HODLR - E_NONE| <= 1e-4 * |E_NONE|.
//        - Gradient agreement (relative L2): ||g_HODLR - g_NONE||_2
//          <= 1e-4 * ||g_NONE||_2.
//
// The 1e-4 budget is one order tighter than the SVGD oracle test
// (1e-2) because the SCG path runs at lower ACA tolerances on the
// already-permuted training kernel (no per-call particle dispersion):
// the Hutchinson stochastic trace estimator that adds the per-particle
// 1e-2 noise floor in the SVGD path is NOT used here; the SCG
// gradient path consumes invC = solve_mat(I) directly, which has only
// the deterministic ACA truncation error.
//
// Path covered:
//   evaluateEnergyAndGradient -> evaluateEnergy -> decomposeCovarianceMatrix
//   (with HODLR factorise alongside dense L) -> evaluateGradient (HODLR
//   solve + solve_mat short-circuit replacing dense cholesky_inverse(L)).
//
// HodlrSVGDOracleTest covers the SVGD per-particle local oracle path
// (evaluateEnergyAndGradientLocal); this test covers the SCG/MAP
// distributed-wrapper path. Both are necessary because the wrappers
// differ in permutation handling and in which decompose path they
// route through.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <random>
#include <vector>

#include "../../../../backend/Macros.h"
#include "../../../../data_types/EigenHelpers.h"
#include "../../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../../managers/io/FileManager.h"
#include "../../../../structures/Structures.h"
#include "gpr/Enums.h"  // for ApproxMode

namespace gpr {
namespace tests {
namespace {

struct ScgOracleFixture {
    GaussianProcessRegression model;
    Eigen::VectorXd w_star;     ///< MAP hyperparameter (post-SCG ref).
    Eigen::VectorXd y;
    EigenMatrix x;
    Eigen::VectorXd x_ind;
};

// Mirror of the SCG fixture (matches setupScgFixture in SCGTest.cpp and
// setupOracleFixture in HodlrSVGDOracleTest.cpp). Single source of truth
// would be nicer but each consumer keeps its fixture inline in this
// repo; we follow the convention.
void setupScgOracleFixture(ScgOracleFixture& data)
{
    EigenMatrix tmp_matrix(14, 7);
    FieldMatrixd tmp;
    AtomsConfiguration conf_info;
    PriorBase parameters;
    GPRSetup gpr_parameters;
    io::FileManager io_manager;

    data.w_star.resize(3);
    data.y.resize(14);
    data.x.resize(14, 6);
    data.x_ind.resize(14);

    data.model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    // Reference-converged hyperparameter from SCGTest.optimization.
    data.w_star << -11.7150224969728e+000, 15.3888257106399e-003,
        -3.44764255084076e+000;

    data.y << 0.00000000000000e+000, 370.498489473903e-006,
        22.2174753484639e-003, 21.4452456338877e-003,
        -22.2402530044595e-003, -33.1231900862804e-003,
        18.5353722102027e-003, 28.3157675762483e-003,
        -17.3837548235882e-003, -15.8030003032378e-003,
        21.9137885404279e-003, 20.8628464314946e-003,
        -25.8161071576406e-003, -38.3251019392285e-003;

    tmp.resize(static_cast<Index_t>(tmp_matrix.rows()),
               static_cast<Index_t>(tmp_matrix.cols()));
    io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat", tmp);
    tmp_matrix = tmp;
    data.x = tmp_matrix.block(0, 0, 14, 6);
    data.x_ind = tmp_matrix.col(6);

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

    data.model.getLikGaussian().setSigma2(10.0000000000000e-009);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);

    data.model.getSexpAtCovarianceFunction().setPriorParametersGaussian(
        parameters);
    data.model.getSexpAtCovarianceFunction().setPriorParametersSqrtt(
        parameters);
    data.model.getSexpAtCovarianceFunction().setMagnSigma2(
        6.93874748072254e-009);
    data.model.getSexpAtCovarianceFunction().setLengthScale(
        888.953211438594e-006);
    data.model.getSexpAtCovarianceFunction().setConfInfo(conf_info);

    data.model.getConstantCovarianceFunction().setConstSigma2(1.);

    gpr_parameters.jitter_sigma2 = 0.;
    data.model.setParameters(gpr_parameters);
}

}  // namespace

class HodlrSCGOracleTest : public ::testing::Test {};

TEST_F(HodlrSCGOracleTest, GradientMatchesDenseAcross30RandomThetas)
{
    constexpr int N_PERTURB = 30;
    constexpr double SIGMA = 0.05;       // perturbation stddev per dim
    constexpr double GRAD_TOL = 1e-4;    // relative L2 budget
    constexpr double ENERGY_TOL = 1e-4;  // relative absolute budget

    ScgOracleFixture data;
    setupScgOracleFixture(data);

    std::mt19937 rng(2026);
    std::normal_distribution<double> nd(0.0, SIGMA);

    int n_finite_pairs = 0;
    int n_within_tol = 0;
    double max_grad_rel = 0.0;
    double max_energy_rel = 0.0;

    for (int k = 0; k < N_PERTURB; ++k) {
        Eigen::VectorXd w_k = data.w_star;
        for (int i = 0; i < w_k.size(); ++i) w_k(i) += nd(rng);

        // Dense reference (full distributed wrapper).
        data.model.setApproxMode(ApproxMode::NONE);
        Eigen::VectorXd grad_dense(w_k.size());
        double energy_dense = 0.0;
        EnergyAndGradient eg_dense(energy_dense, grad_dense);
        data.model.evaluateEnergyAndGradient(w_k, data.x, data.x_ind,
                                              data.y, eg_dense);

        // HODLR variant. setApproxMode mutates the per-call dispatch
        // inside decomposeCovarianceMatrix + evaluateGradient; no
        // other GPR state changes. Dense L is still assembled (so the
        // predict path keeps working downstream); only the
        // cholesky_inverse(L) call inside evaluateGradient is
        // short-circuited to HodlrFactor::solve_mat.
        data.model.setApproxMode(ApproxMode::HODLR);
        Eigen::VectorXd grad_hodlr(w_k.size());
        double energy_hodlr = 0.0;
        EnergyAndGradient eg_hodlr(energy_hodlr, grad_hodlr);
        data.model.evaluateEnergyAndGradient(w_k, data.x, data.x_ind,
                                              data.y, eg_hodlr);

        // Restore the default mode for any subsequent test in the suite.
        data.model.setApproxMode(ApproxMode::NONE);

        // Skip degenerate perturbations where either path returned NaN
        // (kernel went non-PD at the perturbed theta_k). Both paths
        // share the same fall-back, so a NaN in one implies a NaN in
        // the other; either way it carries no signal for the agreement
        // check.
        if (!std::isfinite(energy_dense) || !std::isfinite(energy_hodlr)) {
            continue;
        }
        const double grad_norm_dense = grad_dense.norm();
        if (grad_norm_dense == 0.0) {
            // Sized-zero gradient (the SCG-degenerate fallback path);
            // the absolute difference must also be zero in that case.
            EXPECT_EQ(grad_hodlr.norm(), 0.0)
                << "k=" << k << ": dense gradient is sized-zero but HODLR "
                << "returned ||g||=" << grad_hodlr.norm();
            continue;
        }
        ++n_finite_pairs;

        const double grad_rel = (grad_dense - grad_hodlr).norm() / grad_norm_dense;
        const double energy_rel =
            std::fabs(energy_dense - energy_hodlr)
            / std::max(std::fabs(energy_dense), 1e-30);
        max_grad_rel = std::max(max_grad_rel, grad_rel);
        max_energy_rel = std::max(max_energy_rel, energy_rel);

        if (grad_rel <= GRAD_TOL) ++n_within_tol;

        EXPECT_LE(grad_rel, GRAD_TOL)
            << "Perturbation k=" << k << ": gradient rel L2 " << grad_rel
            << " > " << GRAD_TOL << ". ||g_dense||=" << grad_norm_dense
            << " ||g_hodlr-g_dense||=" << (grad_dense - grad_hodlr).norm();
        EXPECT_LE(energy_rel, ENERGY_TOL)
            << "Perturbation k=" << k << ": energy rel " << energy_rel
            << " > " << ENERGY_TOL << ". E_dense=" << energy_dense
            << " E_hodlr=" << energy_hodlr;
    }

    // Report-level diagnostic: the test is meaningful only if at least
    // half of the perturbations produced a finite-finite pair.
    ASSERT_GE(n_finite_pairs, N_PERTURB / 2)
        << "Only " << n_finite_pairs << " of " << N_PERTURB
        << " perturbations produced a finite (E, g) pair on both backends. "
        << "The fixture's basin of SPD kernels is too narrow for the "
        << "perturbation stddev " << SIGMA << "; retune.";

    std::cout << "HodlrSCGOracleTest summary: " << n_within_tol << "/"
              << n_finite_pairs << " perturbations within "
              << GRAD_TOL
              << " relative L2 gradient; max grad rel=" << max_grad_rel
              << "; max energy rel=" << max_energy_rel << std::endl;
}

// Companion regression test that explicitly exercises the non-SCALAPACK
// HODLR code path inside the LOCAL oracle (evaluateEnergyAndGradient-
// Local). This is the SAME HodlrFactor primitive that
// decomposeCovarianceMatrix + evaluateGradient now use; pinning here
// provides direct coverage even on SCALAPACK builds where the
// distributed-wrapper test above is vacuous (the SCALAPACK
// decomposeCovarianceMatrix branch always wins, regardless of
// approx_mode_). Once the SCALAPACK branch is wired to honour
// approx_mode_ in a follow-up commit, both tests will exercise the
// HODLR path.
//
// Tolerance: 1e-2 relative L2 (matches HodlrSVGDOracleTest); the local
// oracle uses solve_mat(I) which carries the same ACA truncation error
// as the SCG path, but accumulates it through the SVGD particle loop.
TEST_F(HodlrSCGOracleTest, LocalOracleHodlrMatchesDenseAcrossPerturbations)
{
    constexpr int N_PERTURB = 30;
    constexpr double SIGMA = 0.05;
    constexpr double GRAD_TOL = 1e-2;
    constexpr double ENERGY_TOL = 1e-2;

    ScgOracleFixture data;
    setupScgOracleFixture(data);

    std::mt19937 rng(2027);
    std::normal_distribution<double> nd(0.0, SIGMA);

    int n_finite_pairs = 0;
    double max_grad_rel = 0.0;
    double max_energy_rel = 0.0;

    for (int k = 0; k < N_PERTURB; ++k) {
        Eigen::VectorXd w_k = data.w_star;
        for (int i = 0; i < w_k.size(); ++i) w_k(i) += nd(rng);

        data.model.setApproxMode(ApproxMode::NONE);
        Eigen::VectorXd grad_dense(w_k.size());
        double energy_dense = 0.0;
        EnergyAndGradient eg_dense(energy_dense, grad_dense);
        data.model.evaluateEnergyAndGradientLocal(w_k, data.x, data.x_ind,
                                                   data.y, eg_dense);

        data.model.setApproxMode(ApproxMode::HODLR);
        Eigen::VectorXd grad_hodlr(w_k.size());
        double energy_hodlr = 0.0;
        EnergyAndGradient eg_hodlr(energy_hodlr, grad_hodlr);
        data.model.evaluateEnergyAndGradientLocal(w_k, data.x, data.x_ind,
                                                   data.y, eg_hodlr);
        data.model.setApproxMode(ApproxMode::NONE);

        if (!std::isfinite(energy_dense) || !std::isfinite(energy_hodlr))
            continue;
        const double grad_norm_dense = grad_dense.norm();
        if (grad_norm_dense == 0.0) {
            EXPECT_EQ(grad_hodlr.norm(), 0.0);
            continue;
        }
        ++n_finite_pairs;

        const double grad_rel = (grad_dense - grad_hodlr).norm() / grad_norm_dense;
        const double energy_rel =
            std::fabs(energy_dense - energy_hodlr)
            / std::max(std::fabs(energy_dense), 1e-30);
        max_grad_rel = std::max(max_grad_rel, grad_rel);
        max_energy_rel = std::max(max_energy_rel, energy_rel);

        EXPECT_LE(grad_rel, GRAD_TOL)
            << "k=" << k << " local-oracle grad rel=" << grad_rel;
        EXPECT_LE(energy_rel, ENERGY_TOL)
            << "k=" << k << " local-oracle energy rel=" << energy_rel;
    }

    ASSERT_GE(n_finite_pairs, N_PERTURB / 2);
    std::cout << "HodlrSCGOracleTest local-oracle summary: max grad rel="
              << max_grad_rel << "; max energy rel=" << max_energy_rel
              << std::endl;
}

}  // namespace tests
}  // namespace gpr
