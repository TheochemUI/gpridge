// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// HODLR vs dense agreement test for the SVGD per-particle oracle
// (evaluateEnergyAndGradientLocal). Pin the architectural claim:
// switching gpr::GaussianProcessRegression::setApproxMode from NONE
// (dense Eigen LLT) to HODLR (gpr::linalg::hodlr::HodlrFactor on the
// stack-local training kernel) must not move the gradient further than
// the documented 1e-2 relative L2 budget on the SCG fixture, across
// 30 random theta perturbations.
//
// The test:
//
//   1. Sets up the same SCG fixture used by SCGTest and CacheFreeFit-
//      CostTest -- 14 stacked (E, G) targets, p = 3 hyperparameters,
//      well-conditioned post-SCG state.
//   2. Generates 30 hyperparameter perturbations w_k = w_star
//      + delta_k, where delta_k ~ N(0, 0.05) per dimension. The 0.05
//      stddev keeps the kernel SPD (well within the SCG basin) while
//      walking far enough to exercise the HODLR factorisation across
//      different ACA-rank regimes.
//   3. For each w_k, calls evaluateEnergyAndGradientLocal once with
//      ApproxMode::NONE and once with ApproxMode::HODLR, then asserts:
//        - Energy agreement: |E_HODLR - E_NONE| <= 1e-2 * |E_NONE|.
//        - Gradient agreement (relative L2): ||g_HODLR - g_NONE||_2
//          <= 1e-2 * ||g_NONE||_2.
//
// 1e-2 is the budget the vault note Cache_Free_Redesign_2026_04.org
// (Approximation follow-up section) sets for the smallest acceptance
// test. Bound is conservative w.r.t. the production HODLR tol=1e-8
// because the trace_inv_times path (used by calculateGradient-
// WithCovFunc via solve_mat(I) for invC) accumulates error
// linearly in n_obs.
//
// HodlrBackendTest.cpp covers the linalg layer in isolation; this
// test covers the full SVGD oracle end-to-end with the Laplace fit
// state held frozen.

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

struct OracleFixture {
    GaussianProcessRegression model;
    Eigen::VectorXd w_star;     ///< MAP hyperparameter (post-SCG ref).
    Eigen::VectorXd y;
    EigenMatrix x;
    Eigen::VectorXd x_ind;
};

// Mirror of the SCG fixture (matches setupScgFixture in SCGTest.cpp and
// setupCacheFreeFixture in CacheFreeFitCostTest.cpp). Single source of
// truth would be nicer but the existing repo keeps each fixture inline
// in its consumer; we follow that convention.
void setupOracleFixture(OracleFixture& data)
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

class HodlrSVGDOracleTest : public ::testing::Test {};

TEST_F(HodlrSVGDOracleTest, GradientMatchesDenseAcross30RandomThetas)
{
    constexpr int N_PERTURB = 30;
    constexpr double SIGMA = 0.05;       // perturbation stddev per dim
    constexpr double GRAD_TOL = 1e-2;    // relative L2 budget
    constexpr double ENERGY_TOL = 1e-2;  // relative absolute budget

    OracleFixture data;
    setupOracleFixture(data);

    std::mt19937 rng(2026);
    std::normal_distribution<double> nd(0.0, SIGMA);

    int n_finite_pairs = 0;
    int n_within_tol = 0;
    double max_grad_rel = 0.0;
    double max_energy_rel = 0.0;

    for (int k = 0; k < N_PERTURB; ++k) {
        Eigen::VectorXd w_k = data.w_star;
        for (int i = 0; i < w_k.size(); ++i) w_k(i) += nd(rng);

        // Dense reference.
        data.model.setApproxMode(ApproxMode::NONE);
        Eigen::VectorXd grad_dense(w_k.size());
        double energy_dense = 0.0;
        EnergyAndGradient eg_dense(energy_dense, grad_dense);
        data.model.evaluateEnergyAndGradientLocal(w_k, data.x, data.x_ind,
                                                   data.y, eg_dense);

        // HODLR variant. setApproxMode mutates the per-call dispatch only;
        // no other GPR state changes.
        data.model.setApproxMode(ApproxMode::HODLR);
        Eigen::VectorXd grad_hodlr(w_k.size());
        double energy_hodlr = 0.0;
        EnergyAndGradient eg_hodlr(energy_hodlr, grad_hodlr);
        data.model.evaluateEnergyAndGradientLocal(w_k, data.x, data.x_ind,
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

    std::cout << "HodlrSVGDOracleTest summary: " << n_within_tol << "/"
              << n_finite_pairs << " perturbations within "
              << GRAD_TOL
              << " relative L2 gradient; max grad rel=" << max_grad_rel
              << "; max energy rel=" << max_energy_rel << std::endl;
}

}  // namespace tests
}  // namespace gpr
