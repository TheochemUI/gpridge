// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "gpr/AtomicDimer.h"
#include "gpr/covariance_functions/KernelAlgebra.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "gpr/potentials/RgpotFactory.h"
#include "gpr/prior/PriorAlgebra.h"

namespace {

double derivativeStep(double param_scale)
{
    return std::cbrt(std::numeric_limits<double>::epsilon()) *
           std::max(1.0, param_scale);
}

double derivativeTolerance(double fine, double coarse)
{
    const double truncation = std::abs(fine - coarse);
    const double scale = std::max({1.0, std::abs(fine), std::abs(coarse)});
    return truncation +
           std::sqrt(std::numeric_limits<double>::epsilon()) * scale;
}

void evaluateTwoLevel2D(const Eigen::Vector2d& x, double& e_low,
                        Eigen::RowVector2d& g_low, double& e_high,
                        Eigen::RowVector2d& g_high)
{
    const double s1 = std::sin(2.2 * x[0]);
    const double c1 = std::cos(2.2 * x[0]);
    const double s2 = std::sin(1.8 * x[1]);
    const double c2 = std::cos(1.8 * x[1]);
    e_low = s1 * c2 + 0.3 * (x[0] * x[0] + x[1] * x[1]);
    g_low[0] = 2.2 * c1 * c2 + 0.6 * x[0];
    g_low[1] = -1.8 * s1 * s2 + 0.6 * x[1];

    constexpr double kRho = 1.65;
    const double sum = x[0] + x[1];
    const double disc = 0.25 * x[0] - 0.15 * x[1] + 0.12 * std::cos(sum) - 0.8;
    const double d_disc_0 = 0.25 - 0.12 * std::sin(sum);
    const double d_disc_1 = -0.15 - 0.12 * std::sin(sum);
    e_high = kRho * e_low + disc;
    g_high = kRho * g_low + Eigen::RowVector2d(d_disc_0, d_disc_1);
}

gpr::AtomsConfiguration argonDimerConfig()
{
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 6);
    cfg.positions << 0.0, 0.0, 0.0, 3.8, 0.0, 0.0;
    cfg.is_frozen.resize(1, 2);
    cfg.is_frozen << MOVING_ATOM, MOVING_ATOM;
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs << 18, 18;
    cfg.id.resize(1, 2);
    cfg.id << 0, 1;
    cfg.type.resize(1, 2);
    cfg.type << 0, 0;
    cfg.atoms_mov.positions = cfg.positions;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type << 0, 0;
    cfg.atoms_froz_active.type.resize(1, 0);
    cfg.atoms_froz_active.positions.resize(1, 0);
    cfg.atoms_froz_inactive.type.resize(1, 0);
    cfg.atoms_froz_inactive.positions.resize(1, 0);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype << 0;
    cfg.n_pt = 1;
    return cfg;
}

gpr::InputParameters quietGpParameters(double sigma2 = 1e-8)
{
    gpr::InputParameters params;
    params.report_level.value = 0;
    params.sigma2.value = sigma2;
    params.jitter_sigma2.value = sigma2;
    params.magnSigma2.value = 1.0;
    params.constSigma2.value = 0.0;
    return params;
}

}  // namespace

TEST(MultiFidelity, AnalyticMarginalLikelihoodGradientsMatchFiniteDifferences)
{
    Eigen::MatrixXd x_low(5, 2);
    x_low << -0.7, -0.5, -0.2, 0.4, 0.1, -0.6, 0.5, 0.2, 0.7, -0.3;
    Eigen::VectorXd e_low(5);
    Eigen::MatrixXd g_low(5, 2);

    Eigen::MatrixXd x_high(3, 2);
    x_high << -0.6, -0.4, 0.0, 0.1, 0.6, -0.2;
    Eigen::VectorXd e_high(3);
    Eigen::MatrixXd g_high(3, 2);

    double dummy_e = 0.0;
    Eigen::RowVector2d dummy_g;
    for (Eigen::Index i = 0; i < x_low.rows(); ++i) {
        Eigen::RowVector2d gl;
        evaluateTwoLevel2D(x_low.row(i).transpose(), e_low[i], gl, dummy_e,
                           dummy_g);
        g_low.row(i) = gl;
    }
    for (Eigen::Index i = 0; i < x_high.rows(); ++i) {
        Eigen::RowVector2d gh;
        evaluateTwoLevel2D(x_high.row(i).transpose(), dummy_e, dummy_g,
                           e_high[i], gh);
        g_high.row(i) = gh;
    }

    for (bool include_gradients: {false, true}) {
        for (bool matern_discrepancy: {false, true}) {
            gpr::KennedyOHaganConfig config;
            config.low_kernel = gpr::KohKernelFamily::SquaredExponential;
            config.discrepancy_kernel =
                matern_discrepancy ? gpr::KohKernelFamily::Matern52
                                   : gpr::KohKernelFamily::SquaredExponential;
            config.ard = true;
            config.learn_noise = true;
            config.low_noise_variance = 1e-4;
            config.high_noise_variance = 2e-4;

            gpr::KennedyOHaganModel model(config);
            if (include_gradients) {
                model.setData(x_low, e_low, g_low, x_high, e_high, g_high);
            } else {
                model.setScalarData(x_low, e_low, x_high, e_high);
            }

            Eigen::VectorXd theta = model.packParameters();
            // Perturb away from symmetric defaults so every partial derivative
            // is active.
            for (Eigen::Index k = 0; k < theta.size(); ++k) {
                theta[k] += 0.13 * std::sin(static_cast<double>(k + 1));
            }

            Eigen::VectorXd grad;
            const double nlml =
                model.negativeLogMarginalLikelihood(theta, &grad);
            ASSERT_TRUE(std::isfinite(nlml));
            ASSERT_EQ(grad.size(), theta.size());

            for (Eigen::Index k = 0; k < theta.size(); ++k) {
                const double h = derivativeStep(std::abs(theta[k]));
                const auto quotient = [&](double step) {
                    Eigen::VectorXd tp = theta;
                    Eigen::VectorXd tm = theta;
                    tp[k] += step;
                    tm[k] -= step;
                    return (model.negativeLogMarginalLikelihood(tp, nullptr) -
                            model.negativeLogMarginalLikelihood(tm, nullptr)) /
                           (2.0 * step);
                };
                const double fine = quotient(h);
                const double coarse = quotient(2.0 * h);
                EXPECT_NEAR(grad[k], fine, derivativeTolerance(fine, coarse))
                    << "grads=" << include_gradients
                    << " matern=" << matern_discrepancy << " param=" << k;
            }
        }
    }
}

TEST(MultiFidelity, MaternHyperparameterGradientIsFiniteAtSubnormalSeparation)
{
    gpr::KennedyOHaganConfig config;
    config.low_kernel = gpr::KohKernelFamily::Matern52;
    config.discrepancy_kernel = gpr::KohKernelFamily::Matern52;
    config.ard = true;
    config.low_noise_variance = 1e-4;
    config.high_noise_variance = 1e-4;

    Eigen::MatrixXd x_low(2, 2);
    x_low << 0.0, 0.0, 0.0, 1e-320;
    Eigen::Vector2d e_low(0.1, 0.1);
    Eigen::MatrixXd g_low = Eigen::MatrixXd::Zero(2, 2);
    Eigen::MatrixXd x_high(1, 2);
    x_high << 0.5, -0.4;
    Eigen::VectorXd e_high = Eigen::VectorXd::Constant(1, -0.2);
    Eigen::MatrixXd g_high = Eigen::MatrixXd::Zero(1, 2);

    gpr::KennedyOHaganModel model(config);
    model.setData(x_low, e_low, g_low, x_high, e_high, g_high);
    Eigen::VectorXd theta = model.packParameters();
    ASSERT_EQ(theta.size(), 7);
    // Keep both ARD length scales at one so the second low-low separation is
    // z = [0, 1e-320], rather than normalizing the tiny data spread away.
    theta[2] = 0.0;
    theta[3] = 0.0;
    theta[5] = 0.0;
    theta[6] = 0.0;
    Eigen::VectorXd gradient;
    const double nlml = model.negativeLogMarginalLikelihood(theta, &gradient);

    EXPECT_TRUE(std::isfinite(nlml));
    EXPECT_TRUE(gradient.allFinite());
}

TEST(MultiFidelity, ExactDecouplingAtZeroRhoAndInterpolationAtHighData)
{
    Eigen::MatrixXd x_low(4, 2);
    x_low << -0.5, -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5;
    Eigen::VectorXd e_low(4);
    e_low << 10.0, -20.0, 15.0, -5.0;

    Eigen::MatrixXd x_high(3, 2);
    x_high << -0.3, 0.2, 0.1, -0.4, 0.4, 0.3;
    Eigen::VectorXd e_high(3);
    e_high << 1.2, -0.7, 0.9;

    gpr::KennedyOHaganConfig cfg;
    cfg.rho = 0.0;
    cfg.low_noise_variance = 1e-10;
    cfg.high_noise_variance = 1e-12;
    gpr::KennedyOHaganModel koh_zero(cfg);
    koh_zero.setScalarData(x_low, e_low, x_high, e_high);
    ASSERT_TRUE(koh_zero.fit());

    // Changing low-fidelity targets when rho == 0 must not alter high
    // predictions.
    gpr::KennedyOHaganModel koh_zero_alt(cfg);
    koh_zero_alt.setScalarData(x_low, -3.7 * e_low, x_high, e_high);
    ASSERT_TRUE(koh_zero_alt.fit());

    Eigen::MatrixXd queries(2, 2);
    queries << -0.3, 0.2, 0.2, 0.0;
    Eigen::VectorXd mean1;
    Eigen::VectorXd var1;
    Eigen::VectorXd mean2;
    Eigen::VectorXd var2;
    koh_zero.predictScalar(queries, mean1, var1);
    koh_zero_alt.predictScalar(queries, mean2, var2);

    for (Eigen::Index i = 0; i < queries.rows(); ++i) {
        EXPECT_NEAR(mean1[i], mean2[i], 1e-12);
        EXPECT_NEAR(var1[i], var2[i], 1e-12);
    }
    // At high-fidelity training site queries.row(0) == x_high.row(0):
    EXPECT_NEAR(mean1[0], e_high[0], 1e-6);
    EXPECT_LT(var1[0], 1e-8);
}

TEST(MultiFidelity,
     SeededTwoLevelCoKrigingBeatsSingleFidelityAtEqualExpensiveCalls)
{
    // Held-out 7x7 evaluation grid on [-0.75, 0.75]^2.
    Eigen::MatrixXd x_test(49, 2);
    Eigen::VectorXd e_test(49);
    Eigen::MatrixXd g_test(49, 2);
    Eigen::Index idx = 0;
    for (int ix = 0; ix < 7; ++ix) {
        for (int iy = 0; iy < 7; ++iy) {
            const Eigen::Vector2d pt(-0.75 + 0.25 * ix, -0.75 + 0.25 * iy);
            x_test.row(idx) = pt.transpose();
            double el = 0.0;
            Eigen::RowVector2d gl;
            Eigen::RowVector2d gh;
            evaluateTwoLevel2D(pt, el, gl, e_test[idx], gh);
            g_test.row(idx) = gh;
            ++idx;
        }
    }

    constexpr int kNumSeeds = 8;
    constexpr int kExpensiveCalls = 4;
    constexpr int kCheapCalls = 16;

    double sum_sf_e_rmse = 0.0;
    double sum_mf_e_rmse = 0.0;
    double sum_sf_g_rmse = 0.0;
    double sum_mf_g_rmse = 0.0;
    int mf_energy_wins = 0;
    int mf_grad_wins = 0;

    for (int s = 0; s < kNumSeeds; ++s) {
        const std::uint64_t seed = 101ULL + static_cast<std::uint64_t>(s);
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> box(-0.75, 0.75);

        Eigen::MatrixXd x_high(kExpensiveCalls, 2);
        Eigen::VectorXd e_high(kExpensiveCalls);
        Eigen::MatrixXd g_high(kExpensiveCalls, 2);
        for (int i = 0; i < kExpensiveCalls; ++i) {
            const Eigen::Vector2d pt(box(rng), box(rng));
            x_high.row(i) = pt.transpose();
            double el = 0.0;
            Eigen::RowVector2d gl;
            Eigen::RowVector2d gh;
            evaluateTwoLevel2D(pt, el, gl, e_high[i], gh);
            g_high.row(i) = gh;
        }

        Eigen::MatrixXd x_low(kCheapCalls, 2);
        Eigen::VectorXd e_low(kCheapCalls);
        Eigen::MatrixXd g_low(kCheapCalls, 2);
        for (int i = 0; i < kCheapCalls; ++i) {
            const Eigen::Vector2d pt(box(rng), box(rng));
            x_low.row(i) = pt.transpose();
            Eigen::RowVector2d gl;
            double eh = 0.0;
            Eigen::RowVector2d gh;
            evaluateTwoLevel2D(pt, e_low[i], gl, eh, gh);
            g_low.row(i) = gl;
        }

        // Single-fidelity GP with the exact same kExpensiveCalls evaluations:
        // modeled via rho = 0 (decoupled single-fidelity discrepancy GP) with
        // learned discrepancy hyperparameters.
        gpr::KennedyOHaganConfig sf_cfg;
        sf_cfg.rho = 0.0;
        sf_cfg.learn_rho = false;
        sf_cfg.ard = true;
        sf_cfg.high_noise_variance = 1e-8;
        gpr::KennedyOHaganModel sf_model(sf_cfg);
        sf_model.setData(x_high.topRows(1), Eigen::VectorXd::Zero(1),
                         Eigen::MatrixXd::Zero(1, 2), x_high, e_high, g_high);
        ASSERT_TRUE(sf_model.optimizeHyperparameters());

        // Multi-fidelity Kennedy-O'Hagan co-kriging with learned rho, theta_L,
        // theta_delta.
        gpr::KennedyOHaganConfig mf_cfg;
        mf_cfg.rho = 1.0;
        mf_cfg.learn_rho = true;
        mf_cfg.ard = true;
        mf_cfg.low_noise_variance = 1e-8;
        mf_cfg.high_noise_variance = 1e-8;
        gpr::KennedyOHaganModel mf_model(mf_cfg);
        mf_model.setData(x_low, e_low, g_low, x_high, e_high, g_high);
        ASSERT_TRUE(mf_model.optimizeHyperparameters());

        Eigen::VectorXd sf_e_pred;
        Eigen::VectorXd sf_e_var;
        Eigen::MatrixXd sf_g_pred;
        Eigen::MatrixXd sf_g_var;
        sf_model.predict(x_test, sf_e_pred, sf_e_var, sf_g_pred, sf_g_var);

        Eigen::VectorXd mf_e_pred;
        Eigen::VectorXd mf_e_var;
        Eigen::MatrixXd mf_g_pred;
        Eigen::MatrixXd mf_g_var;
        mf_model.predict(x_test, mf_e_pred, mf_e_var, mf_g_pred, mf_g_var);

        const double sf_e_rmse = std::sqrt((sf_e_pred - e_test).squaredNorm() /
                                           static_cast<double>(e_test.size()));
        const double mf_e_rmse = std::sqrt((mf_e_pred - e_test).squaredNorm() /
                                           static_cast<double>(e_test.size()));
        const double sf_g_rmse = std::sqrt((sf_g_pred - g_test).squaredNorm() /
                                           static_cast<double>(g_test.size()));
        const double mf_g_rmse = std::sqrt((mf_g_pred - g_test).squaredNorm() /
                                           static_cast<double>(g_test.size()));

        sum_sf_e_rmse += sf_e_rmse;
        sum_mf_e_rmse += mf_e_rmse;
        sum_sf_g_rmse += sf_g_rmse;
        sum_mf_g_rmse += mf_g_rmse;
        if (mf_e_rmse < sf_e_rmse) ++mf_energy_wins;
        if (mf_g_rmse < sf_g_rmse) ++mf_grad_wins;

        std::printf(
            "[KOH-2D seed=%llu] rho_hat=%.4f | E_RMSE: SF=%.5f MF=%.5f | "
            "G_RMSE: SF=%.5f MF=%.5f\n",
            static_cast<unsigned long long>(seed), mf_model.rho(), sf_e_rmse,
            mf_e_rmse, sf_g_rmse, mf_g_rmse);
    }

    EXPECT_EQ(mf_energy_wins, kNumSeeds);
    EXPECT_EQ(mf_grad_wins, kNumSeeds);
    EXPECT_LT(sum_mf_e_rmse, 0.35 * sum_sf_e_rmse);
    EXPECT_LT(sum_mf_g_rmse, 0.35 * sum_sf_g_rmse);
}

TEST(MultiFidelity, SeededRgpotSurfaceCoKrigingRecoversScaledAtomisticSurface)
{
    const auto cfg = argonDimerConfig();
    const auto lj_surface = gpr::priors::PriorMean::rgpot("lj", cfg);

    // True expensive PES: E_H(r) = 1.35 * E_LJ(r) + 0.12 * (r - 1.15)^2 - 12.5
    const auto eval_expensive = [&](double bond_r, double& e_h,
                                    Eigen::VectorXd& g_h) {
        Eigen::VectorXd pos = Eigen::VectorXd::Zero(6);
        pos[3] = bond_r;
        double e_lj = 0.0;
        Eigen::VectorXd g_lj;
        lj_surface.get()->evaluate(pos, e_lj, g_lj);
        const double dr = bond_r - 1.15;
        e_h = 1.35 * e_lj + 0.12 * dr * dr - 12.5;
        g_h = 1.35 * g_lj;
        g_h[0] -= 0.24 * dr;
        g_h[3] += 0.24 * dr;
    };

    Eigen::MatrixXd x_test(12, 6);
    Eigen::VectorXd e_test(12);
    Eigen::MatrixXd g_test(12, 6);
    x_test.setZero();
    for (int i = 0; i < 12; ++i) {
        const double r = 0.96 + 0.045 * i;
        x_test(i, 3) = r;
        Eigen::VectorXd gh;
        eval_expensive(r, e_test[i], gh);
        g_test.row(i) = gh.transpose();
    }

    pot::resetOracleEvaluations();
    int wins = 0;
    double sf_total = 0.0;
    double mf_total = 0.0;

    for (int s = 0; s < 8; ++s) {
        std::mt19937_64 rng(201ULL + static_cast<std::uint64_t>(s));
        std::uniform_real_distribution<double> r_dist(0.95, 1.48);

        Eigen::MatrixXd x_high(4, 6);
        Eigen::VectorXd e_high(4);
        Eigen::MatrixXd g_high(4, 6);
        x_high.setZero();
        for (int i = 0; i < 4; ++i) {
            const double r = r_dist(rng);
            x_high(i, 3) = r;
            Eigen::VectorXd gh;
            eval_expensive(r, e_high[i], gh);
            g_high.row(i) = gh.transpose();
        }

        gpr::KennedyOHaganConfig sf_cfg;
        sf_cfg.rho = 0.0;
        sf_cfg.learn_rho = false;
        sf_cfg.high_noise_variance = 1e-8;
        gpr::KennedyOHaganModel sf_model(sf_cfg);
        sf_model.setData(x_high.topRows(1), Eigen::VectorXd::Zero(1),
                         Eigen::MatrixXd::Zero(1, 6), x_high, e_high, g_high);
        ASSERT_TRUE(sf_model.optimizeHyperparameters());

        gpr::KennedyOHaganConfig mf_cfg;
        mf_cfg.high_noise_variance = 1e-8;
        gpr::KennedyOHaganModel mf_model(mf_cfg);
        mf_model.setSurfaceData(lj_surface.get(), x_high, e_high, g_high);
        ASSERT_TRUE(mf_model.optimizeHyperparameters());

        Eigen::VectorXd sf_e;
        Eigen::VectorXd sf_v;
        Eigen::MatrixXd sf_g;
        Eigen::MatrixXd sf_gv;
        sf_model.predict(x_test, sf_e, sf_v, sf_g, sf_gv);

        Eigen::VectorXd mf_e;
        Eigen::VectorXd mf_v;
        Eigen::MatrixXd mf_g;
        Eigen::MatrixXd mf_gv;
        mf_model.predict(x_test, mf_e, mf_v, mf_g, mf_gv);

        const double sf_rmse = std::sqrt((sf_e - e_test).squaredNorm() / 12.0);
        const double mf_rmse = std::sqrt((mf_e - e_test).squaredNorm() / 12.0);
        sf_total += sf_rmse;
        mf_total += mf_rmse;
        if (mf_rmse < sf_rmse) ++wins;

        std::printf(
            "[KOH-rgpot seed=%d] rho_hat=%.4f | E_RMSE: SF=%.5f MF=%.5f\n",
            201 + s, mf_model.rho(), sf_rmse, mf_rmse);
    }

    EXPECT_EQ(pot::oracleEvaluations(), 0L);
    EXPECT_EQ(pot::priorEvaluations(), 160L);
    EXPECT_EQ(wins, 8);
    EXPECT_LT(mf_total, 0.2 * sf_total);
}

TEST(PosteriorCommittee, PoeGpoeBcmAndRbcmIdentitiesAndWeightLearning)
{
    const std::vector<gpr::GaussianExpert> experts = {{1.0, 0.4}, {3.0, 1.2}};
    const gpr::GaussianExpert prior{0.5, 2.0};

    const auto poe = gpr::productOfExperts(experts);
    const auto gpoe_unit =
        gpr::generalizedProductOfExperts(experts, {1.0, 1.0});
    EXPECT_NEAR(poe.mean, gpoe_unit.mean, 1e-15);
    EXPECT_NEAR(poe.variance, gpoe_unit.variance, 1e-15);

    const auto bcm = gpr::bayesianCommitteeMachine(experts, prior);
    const auto rbcm_unit =
        gpr::robustBayesianCommitteeMachine(experts, prior, {1.0, 1.0});
    EXPECT_NEAR(bcm.mean, rbcm_unit.mean, 1e-15);
    EXPECT_NEAR(bcm.variance, rbcm_unit.variance, 1e-15);

    // When sum(beta) == 1, rBCM prior correction (1 - sum(beta)) vanishes ->
    // equals gPoE.
    const auto gpoe_simplex =
        gpr::generalizedProductOfExperts(experts, {0.75, 0.25});
    const auto rbcm_simplex =
        gpr::robustBayesianCommitteeMachine(experts, prior, {0.75, 0.25});
    EXPECT_NEAR(gpoe_simplex.mean, rbcm_simplex.mean, 1e-15);
    EXPECT_NEAR(gpoe_simplex.variance, rbcm_simplex.variance, 1e-15);

    // Prior consistency: when all experts equal prior, BCM and rBCM return
    // prior.
    const std::vector<gpr::GaussianExpert> uninformative = {prior, prior,
                                                            prior};
    const auto bcm_prior = gpr::bayesianCommitteeMachine(uninformative, prior);
    const auto rbcm_prior =
        gpr::robustBayesianCommitteeMachine(uninformative, prior);
    EXPECT_NEAR(bcm_prior.mean, prior.mean, 1e-15);
    EXPECT_NEAR(bcm_prior.variance, prior.variance, 1e-15);
    EXPECT_NEAR(rbcm_prior.mean, prior.mean, 1e-15);
    EXPECT_NEAR(rbcm_prior.variance, prior.variance, 1e-15);

    // Adding an uninformative expert (equal to prior) leaves BCM and rBCM
    // unchanged.
    const auto bcm_plus =
        gpr::bayesianCommitteeMachine({experts[0], experts[1], prior}, prior);
    const auto rbcm_plus = gpr::robustBayesianCommitteeMachine(
        {experts[0], experts[1], prior}, prior);
    const auto rbcm_base = gpr::robustBayesianCommitteeMachine(experts, prior);
    EXPECT_NEAR(bcm_plus.mean, bcm.mean, 1e-14);
    EXPECT_NEAR(bcm_plus.variance, bcm.variance, 1e-14);
    EXPECT_NEAR(rbcm_plus.mean, rbcm_base.mean, 1e-14);
    EXPECT_NEAR(rbcm_plus.variance, rbcm_base.variance, 1e-14);

    // Learn simplex expert weights on calibration targets via NLPD
    // minimization.
    Eigen::VectorXd y_cal(10);
    Eigen::MatrixXd expert_means(10, 2);
    Eigen::MatrixXd expert_vars(10, 2);
    for (int i = 0; i < 10; ++i) {
        const double x = -1.0 + 0.2 * i;
        const double truth = std::sin(2.0 * x);
        y_cal[i] = truth;
        expert_means(i, 0) = truth + 0.01 * std::cos(x);  // accurate expert
        expert_vars(i, 0) = 0.02;
        expert_means(i, 1) = truth + 0.9;  // biased expert
        expert_vars(i, 1) = 0.05;
    }
    const Eigen::VectorXd learned_beta =
        gpr::learnExpertWeights(y_cal, expert_means, expert_vars);
    ASSERT_EQ(learned_beta.size(), 2);
    EXPECT_NEAR(learned_beta.sum(), 1.0, 1e-12);
    EXPECT_GT(learned_beta[0], 0.85);
}

TEST(PosteriorCommittee,
     BandToDimerPosteriorCarryoverCombinesGlobalAndLocalModels)
{
    const auto cfg = argonDimerConfig();
    // Double-well / barrier-like synthetic 1D bond profile embedded in 6D Ar2:
    // E(r) = -0.5 * (r - 1.30)^2 + 0.8 * (r - 1.30)^4, saddle at r = 1.30.
    const auto eval_barrier = [](double r, double& e, Eigen::RowVectorXd& g) {
        const double u = r - 1.30;
        e = -0.5 * u * u + 0.8 * u * u * u * u;
        const double de_dr = -u + 3.2 * u * u * u;
        g = Eigen::RowVectorXd::Zero(6);
        g[0] = -de_dr;
        g[3] = de_dr;
    };

    // Expert 0 (band GP): coarse chain across [0.85, 1.75], missing saddle
    // neighborhood.
    const std::vector<double> band_r = {0.85, 1.02, 1.58, 1.75};
    gpr::Observation band_obs;
    band_obs.R = Eigen::MatrixXd::Zero(4, 6);
    band_obs.E.resize(4, 1);
    band_obs.G.resize(4, 6);
    for (int i = 0; i < 4; ++i) {
        band_obs.R(i, 3) = band_r[static_cast<std::size_t>(i)];
        Eigen::RowVectorXd g;
        eval_barrier(band_r[static_cast<std::size_t>(i)], band_obs.E(i, 0), g);
        band_obs.G.row(i) = g;
    }

    // Expert 1 (local dimer GP): local probes near the saddle [1.24, 1.36].
    const std::vector<double> dimer_r = {1.24, 1.29, 1.35};
    gpr::Observation dimer_obs;
    dimer_obs.R = Eigen::MatrixXd::Zero(3, 6);
    dimer_obs.E.resize(3, 1);
    dimer_obs.G.resize(3, 6);
    for (int i = 0; i < 3; ++i) {
        dimer_obs.R(i, 3) = dimer_r[static_cast<std::size_t>(i)];
        Eigen::RowVectorXd g;
        eval_barrier(dimer_r[static_cast<std::size_t>(i)], dimer_obs.E(i, 0),
                     g);
        dimer_obs.G.row(i) = g;
    }

    auto band_gp = std::make_shared<gpr::GaussianProcessRegression>();
    band_gp->initialize(quietGpParameters(1e-8), cfg);
    band_gp->optimize(band_obs);

    auto dimer_gp = std::make_shared<gpr::GaussianProcessRegression>();
    dimer_gp->initialize(quietGpParameters(1e-8), cfg);
    dimer_gp->optimize(dimer_obs);

    gpr::PosteriorCommittee committee(gpr::ExpertMergeRule::RBCM);
    committee.addExpert(band_gp);
    committee.addExpert(dimer_gp);

    // Evaluate across both the outer reaction path AND the saddle region.
    const std::vector<double> test_r = {0.92, 1.08, 1.26, 1.30,
                                        1.33, 1.52, 1.68};
    double err_band = 0.0;
    double err_dimer = 0.0;
    double err_committee = 0.0;
    for (double r: test_r) {
        Eigen::VectorXd pos = Eigen::VectorXd::Zero(6);
        pos[3] = r;
        double e_true = 0.0;
        Eigen::RowVectorXd g_true;
        eval_barrier(r, e_true, g_true);

        gpr::Observation qb;
        qb.R = pos.transpose();
        band_gp->calculatePotentialDispatched(qb);

        gpr::Observation qd;
        qd.R = pos.transpose();
        dimer_gp->calculatePotentialDispatched(qd);

        double ec = 0.0;
        double vc = 0.0;
        Eigen::VectorXd gc;
        Eigen::VectorXd gvc;
        committee.predict(pos, ec, gc, vc, gvc);
        EXPECT_GT(vc, 0.0);
        EXPECT_TRUE(gvc.allFinite());

        err_band += (qb.G.row(0) - g_true).squaredNorm();
        err_dimer += (qd.G.row(0) - g_true).squaredNorm();
        err_committee += (gc.transpose() - g_true).squaredNorm();
    }

    EXPECT_LT(err_committee, err_band);
    EXPECT_LT(err_committee, err_dimer);

    // PotentialWrapper adapter and direct AtomicDimer carryPosterior check.
    pot::resetOracleEvaluations();
    auto wrapper = committee.asPotentialWrapper(cfg);
    std::vector<double> forces(6, 0.0);
    double u_out = 0.0;
    double e_rms = 0.0;
    double f_rms = 0.0;
    const double cell[9] = {};
    const int z[2] = {18, 18};
    const double pos_raw[6] = {0.0, 0.0, 0.0, 1.30, 0.0, 0.0};
    wrapper.forceWithUncertainty(2, pos_raw, z, forces.data(), &u_out, &e_rms,
                                 &f_rms, cell);
    EXPECT_EQ(pot::oracleEvaluations(), 1L);
    EXPECT_TRUE(std::isfinite(u_out));
    EXPECT_GE(e_rms, 0.0);
    EXPECT_GE(f_rms, 0.0);

    atmd::AtomicDimer dimer;
    gpr::Prior::carryPosterior().apply(dimer, *band_gp);
    EXPECT_EQ(dimer.getGPRModel(), band_gp.get());

    gpr::GaussianProcessRegression empty_gp;
    gpr::applyPriorMerge("off", empty_gp);
    EXPECT_FALSE(empty_gp.surfacePriorMean());
    EXPECT_THROW(gpr::applyPriorMerge("bcm", empty_gp),
                 gpr::UnsupportedPriorError);
    EXPECT_THROW(gpr::applyPriorMerge("hierarchical", empty_gp),
                 std::invalid_argument);
    EXPECT_THROW(gpr::applyPriorMerge("carry", empty_gp),
                 std::invalid_argument);
    EXPECT_THROW(gpr::applyPriorMerge("unknown-merge", empty_gp),
                 std::invalid_argument);
}

// Near-coincident low-fidelity rows set a 1e-160 initial length scale, so
// the high rows sit 1e160 length scales apart. The covariance blocks are
// formed from the scaled separation and stay exact (zero) instead of
// overflowing the squared distance. Energies only: the gradient blocks scale
// as variance / length^2, which is 1e320 here and not representable.
TEST(MultiFidelity, ExtremeScaledSeparationKeepsTheFitFinite)
{
    for (const auto family: {gpr::KohKernelFamily::SquaredExponential,
                             gpr::KohKernelFamily::Matern52}) {
        gpr::KennedyOHaganConfig config;
        config.low_kernel = family;
        config.discrepancy_kernel = family;
        config.ard = false;
        gpr::KennedyOHaganModel model(config);

        Eigen::MatrixXd x_low(2, 1);
        x_low << 0.0, 1e-160;
        Eigen::MatrixXd x_high(2, 1);
        x_high << 0.0, 1.0;
        model.setScalarData(x_low, Eigen::Vector2d(0.1, 0.2), x_high,
                            Eigen::Vector2d(0.3, 0.5));

        const Eigen::VectorXd theta = model.packParameters();
        Eigen::VectorXd gradient;
        EXPECT_TRUE(std::isfinite(
            model.negativeLogMarginalLikelihood(theta, &gradient)));
        EXPECT_TRUE(gradient.allFinite());
        ASSERT_TRUE(model.fit());

        Eigen::MatrixXd queries(2, 1);
        queries << 0.5, 1e-170;
        Eigen::VectorXd energy;
        Eigen::VectorXd energy_variance;
        model.predictScalar(queries, energy, energy_variance);
        EXPECT_TRUE(energy.allFinite());
        EXPECT_TRUE(energy_variance.allFinite());
    }
}
