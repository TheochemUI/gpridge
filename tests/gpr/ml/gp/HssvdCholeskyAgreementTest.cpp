// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/// Does the Cholesky path answer what the stable basis answers?
///
/// HS-SVD exists as a conditioning fix: StableBasis.h records cond(K)
/// 1.8e18 collapsing to cond(Psi) 1.000, and states that the nugget
/// alone does not remove the ill-conditioning at the representation
/// level. That claim is about the representation, and the GP's solve is
/// always shifted -- (K + sigma2 I)^-1, never K^-1 -- so it does not
/// follow either way whether the cheaper factorisation is good enough
/// here. It is an order and a half cheaper, so it is worth knowing.
///
/// The mean is the easy case and is not where the risk is. Posterior
/// variance is k** - k*' (K + sigma2 I)^-1 k*, a difference of nearly
/// equal quantities, and it decides which point gets acquired next.
/// Away from the data the two terms approach each other and whatever
/// cancellation the factorisation admits shows up there first, which is
/// why the extrapolation point below carries the tighter statement.
///
/// This test asserts agreement, not which is right. A failure says the
/// two paths disagree at that distance and by how much; it does not say
/// the Cholesky answer is the wrong one.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>

#include "gpr/linalg/ExactSchur.h"
#include "gpr/linalg/MpiContext.h"
#include "gpr/ml/GaussianProcessRegression.h"

namespace {

gpr::AtomsConfiguration twoAtomConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.9, 0.0, 0.0;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions.resize(1, 3 * n_atoms);
    cfg.atoms_mov.positions = cfg.positions;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

/// Training rows deliberately including a near-duplicate pair, which is
/// what the band actually accumulates and what drives cond(K) up.
gpr::Observation trainingSet()
{
    const int n = 6;
    const double r[n] = {0.80, 0.90, 0.9000001, 1.00, 1.15, 1.30};
    gpr::Observation obs;
    obs.R.resize(n, 6);
    obs.E.resize(n, 1);
    obs.G.resize(n, 6);
    obs.G.setZero();
    for (int i = 0; i < n; ++i) {
        obs.R.row(i) << 0.0, 0.0, 0.0, r[i], 0.0, 0.0;
        const double d = r[i] - 1.0;
        obs.E(i, 0) = 0.5 * d * d;  // harmonic, smooth
        obs.G(i, 3) = d;            // dE/dx on the second atom
    }
    return obs;
}

/// A model configured identically apart from the factorisation.
void configure(gpr::GaussianProcessRegression& gp, const gpr::Observation& obs,
               gpr::AtomsConfiguration& cfg, bool hssvd, int report_level = 0)
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-4;
    params.sigma2.value = 1e-4;
    params.jitter_sigma2.value = 1e-10;
    params.magnSigma2.value = 1.0;
    params.constSigma2.value = 1.0;
    params.report_level.value = report_level;
    gp.initialize(params, cfg);
    gp.setHssvdBackend(hssvd);
    if (hssvd) gp.setHssvdDualLapackRrr(true);
    gp.setHyperparameters(obs, cfg, false, false, false);
    gpr::GPRSetup setup;
    setup.sigma2 = 1e-4;
    setup.jitter_sigma2 = 1e-10;
    gp.setParameters(setup);
    gp.getLikGaussian().setSigma2(1e-4);
    gp.getConstantCovarianceFunction().setConstSigma2(1.0);
    // Explicit hyperparameters, so both paths see the same kernel and the
    // only difference between them is the factorisation.
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, cfg.n_pt);
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.0);
    gp.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    gp.getSexpAtCovarianceFunction().setConfInfo(cfg);
    gp.updateModelWithFullData(const_cast<gpr::Observation&>(obs));
}

gpr::EigenMatrix queryAt(double r)
{
    gpr::EigenMatrix q(1, 6);
    q << 0.0, 0.0, 0.0, r, 0.0, 0.0;
    return q;
}

struct Answer {
    double mean;
    double variance;
};

void expectExactMixtureHessian(gpr::GaussianProcessRegression& gp,
                               bool freeze_potential_calls,
                               bool fewer_training_applies_than_a_potential)
{
    const auto query = queryAt(2.5);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
    direction(3) = 1.0;

    gpr::Observation warm;
    warm.R = query;
    gp.calculatePotentialDispatched(warm);
    const auto calls = gp.getNumberOfPotentialCalls();
    const auto applies_before = gp.trainingGeometryApplyCallsForTesting();
    auto hessian = gp.prepareMeanHessian(query);
    Eigen::VectorXd action;
    if (!hessian(direction, action)) {
        ADD_FAILURE() << "mixture Hessian refused";
        return;
    }
    if (freeze_potential_calls)
        EXPECT_EQ(gp.getNumberOfPotentialCalls(), calls);
    if (fewer_training_applies_than_a_potential) {
        const auto hvp_applies =
            gp.trainingGeometryApplyCallsForTesting() - applies_before;
        const auto mid = gp.trainingGeometryApplyCallsForTesting();
        gpr::Observation one;
        one.R = query;
        gp.calculatePotentialDispatched(one);
        const auto pot_applies =
            gp.trainingGeometryApplyCallsForTesting() - mid;
        EXPECT_GT(pot_applies, hvp_applies);
    }

    auto central = [&](double step) {
        gpr::Observation plus;
        gpr::Observation minus;
        plus.R = query;
        minus.R = query;
        plus.R.row(0) += step * direction.transpose();
        minus.R.row(0) -= step * direction.transpose();
        gp.calculatePotentialDispatched(plus);
        gp.calculatePotentialDispatched(minus);
        return ((plus.G.row(0) - minus.G.row(0)) / (2.0 * step))
            .transpose()
            .eval();
    };
    constexpr double step = 1e-3;
    const Eigen::VectorXd richardson =
        (4.0 * central(step / 2.0) - central(step)) / 3.0;
    EXPECT_LE((action - richardson).norm(),
              1e-8 * std::max(1.0, richardson.norm()));

    gpr::Observation stencil;
    constexpr double fd_step = 1e-4;
    stencil.R.resize(4, 6);
    constexpr double shifts[] = {-2.0, -1.0, 1.0, 2.0};
    for (int i = 0; i < 4; ++i)
        stencil.R.row(i) =
            query.row(0) + shifts[i] * fd_step * direction.transpose();
    gp.calculatePotentialDispatched(stencil);
    const Eigen::VectorXd finite_difference =
        (8.0 * (stencil.G.row(2) - stencil.G.row(1)) -
         (stencil.G.row(3) - stencil.G.row(0)))
            .transpose() /
        (12.0 * fd_step);
    EXPECT_LE((action - finite_difference).norm(),
              1e-6 * std::max(1.0, finite_difference.norm()));
}

Answer answerAt(gpr::GaussianProcessRegression& gp, double r)
{
    gpr::Observation qm;
    qm.R = queryAt(r);
    gp.calculatePotentialDispatched(qm);
    gpr::Observation qv;
    qv.R = queryAt(r);
    gp.calculateVarianceDispatched(qv);
    return {qm.E.size() > 0 ? qm.E(0, 0) : std::nan(""),
            qv.E.size() > 0 ? qv.E(0, 0) : std::nan("")};
}

TEST(HssvdCholeskyAgreement, MeanAndVarianceAgreeAcrossDistances)
{
    const gpr::Observation obs = trainingSet();
    gpr::AtomsConfiguration cfg_a = twoAtomConfig();
    gpr::AtomsConfiguration cfg_b = twoAtomConfig();

    gpr::GaussianProcessRegression gp_hssvd;
    gpr::GaussianProcessRegression gp_chol;
    configure(gp_hssvd, obs, cfg_a, /*hssvd=*/true);
    configure(gp_chol, obs, cfg_b, /*hssvd=*/false);

    // On the data, between the data, and well outside it. The last is
    // where a difference in conditioning would surface first.
    struct Point {
        double r;
        const char* what;
        double mean_tol;
        double var_tol;
    };
    const Point points[] = {
        {0.90, "at a training point", 1e-6, 1e-6},
        {1.05, "between training points", 1e-6, 1e-6},
        {2.50, "far outside the data", 1e-5, 1e-5},
    };

    // The fixture has to be IN the regime this is about, or agreement
    // proves nothing. The stable basis reports its own conditioning: it
    // is 1 by construction when the basis is built, which is the claim
    // HS-SVD makes and the reason the raw kernel's conditioning does not
    // reach the solve. A basis that failed to build would report 0 and
    // the comparison below would be against nothing.
    const double basis_cond = gp_hssvd.hssvdBasisConditionNumberForTesting();
    ASSERT_GT(basis_cond, 0.0) << "hssvd basis did not build; nothing compared";
    EXPECT_NEAR(basis_cond, 1.0, 1e-8)
        << "stable basis is not orthonormal, so this fixture is not "
           "exercising the path the test is named for";

    for (const auto& p: points) {
        const Answer a = answerAt(gp_hssvd, p.r);
        const Answer b = answerAt(gp_chol, p.r);
        ASSERT_TRUE(std::isfinite(a.mean)) << p.what << ": hssvd mean";
        ASSERT_TRUE(std::isfinite(b.mean)) << p.what << ": cholesky mean";
        EXPECT_NEAR(a.mean, b.mean, p.mean_tol)
            << p.what << " (r=" << p.r << "): posterior mean";

        ASSERT_TRUE(std::isfinite(a.variance)) << p.what << ": hssvd var";
        ASSERT_TRUE(std::isfinite(b.variance)) << p.what << ": cholesky var";
        // Variance drives acquisition, so a disagreement here changes
        // which point is sampled next even when the mean is identical.
        EXPECT_NEAR(a.variance, b.variance, p.var_tol)
            << p.what << " (r=" << p.r << "): posterior variance"
            << " hssvd=" << a.variance << " cholesky=" << b.variance;
        // Neither path may report a negative variance, which is the
        // visible symptom of the cancellation this guards.
        EXPECT_GE(a.variance, -1e-12) << p.what << ": hssvd variance sign";
        EXPECT_GE(b.variance, -1e-12) << p.what << ": cholesky variance sign";
    }
}

TEST(HssvdCholeskyAgreement, IntegratedVarianceUsesTheSelectedPosterior)
{
    for (const bool hssvd: {false, true}) {
        for (const auto mode:
             {gpr::UncertaintyMode::EB, gpr::UncertaintyMode::LAPLACE}) {
            SCOPED_TRACE(hssvd);
            SCOPED_TRACE(static_cast<int>(mode));
            auto cfg = twoAtomConfig();
            gpr::GaussianProcessRegression gp;
            configure(gp, trainingSet(), cfg, hssvd);
            gp.setUncertaintyMode(mode);
            gp.resetLaplacePosteriorSignatureBuildsForTesting();
            gpr::Observation dispatched;
            dispatched.R = queryAt(2.5);
            gp.calculateVarianceDispatched(dispatched);
            EXPECT_GT(gp.laplacePosteriorSignatureBuildsForTesting(), 0U);

            gpr::Observation integrated;
            integrated.R = dispatched.R;
            gp.calculateVarianceLaplace(integrated);
            const double scale2 = gp.outputScale() * gp.outputScale();
            integrated.E *= scale2;
            integrated.G *= scale2;
            EXPECT_TRUE(dispatched.E.isApprox(integrated.E, 1e-10));
            EXPECT_TRUE(dispatched.G.isApprox(integrated.G, 1e-10));

            Eigen::RowVectorXd energy_variance;
            ASSERT_TRUE(gp.tryGateEnergyVariance(dispatched, energy_variance));
            ASSERT_EQ(energy_variance.size(), 1);
            EXPECT_NEAR(energy_variance(0), integrated.E(0, 0), 1e-10);
        }
    }
}

TEST(HssvdCholeskyAgreement, IntegratedMarginalsMatchBatchedJointCovariance)
{
    for (const bool pair_tiles: {false, true}) {
        for (const int geometry: {0, 1, 2}) {
            SCOPED_TRACE(::testing::Message() << "pair_tiles=" << pair_tiles
                                              << " geometry=" << geometry);
            auto cfg = twoAtomConfig();
            if (geometry == 1) {
                cfg.cell[0] = cfg.cell[4] = cfg.cell[8] = 12.0;
            } else if (geometry == 2) {
                cfg.pair_cutoff = 2.0;
                cfg.pair_cutoff_width = 0.5;
            }
            gpr::GaussianProcessRegression gp;
            const auto training = trainingSet();
            configure(gp, training, cfg, false);
            gp.setPairLocalTiles(pair_tiles);
            gp.setPrincipledNugget(true);
            gp.updateModelWithFullData(training);
            gp.setVarianceConvention(
                gpr::GaussianProcessRegression::VarianceConvention::Latent);
            gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
            const auto posterior = gp.retainHyperparameterPosterior();
            ASSERT_FALSE(posterior.empty());
            ASSERT_GT(posterior.points().size(), 1U);

            gpr::Observation query;
            query.R.resize(4, 6);
            query.R.row(0) = queryAt(0.9);
            query.R.row(1) = queryAt(1.05);
            query.R.row(2) = queryAt(2.5);
            query.R.row(3) = query.R.row(0);
            gpr::EigenMatrix joint;
            gp.calculateObservationPosteriorCovariance(query.R, joint);
            gp.calculateVarianceDispatched(query);
            ASSERT_EQ(joint.rows(), 28);
            ASSERT_EQ(joint.cols(), 28);
            ASSERT_EQ(query.E.size(), 4);
            ASSERT_EQ(query.G.rows(), 4);
            ASSERT_EQ(query.G.cols(), 6);
            ASSERT_TRUE(joint.allFinite());
            for (Eigen::Index row = 0; row < 4; ++row) {
                EXPECT_NEAR(query.E.data()[row], joint(row, row), 1e-10);
                for (Eigen::Index component = 0; component < 6; ++component) {
                    const Eigen::Index channel = 4 * (component + 1) + row;
                    EXPECT_NEAR(query.G(row, component),
                                joint(channel, channel), 1e-10);
                }
            }
        }
    }
}

TEST(HssvdCholeskyAgreement, TiedPosteriorMatchesItsBaseParameterization)
{
    for (const bool hssvd: {false, true}) {
        for (const auto mode:
             {gpr::UncertaintyMode::MAP, gpr::UncertaintyMode::EB,
              gpr::UncertaintyMode::LAPLACE}) {
            SCOPED_TRACE(hssvd);
            SCOPED_TRACE(static_cast<int>(mode));
            auto base_config = twoAtomConfig();
            base_config.n_base_pt = 1;
            base_config.pair_type_parent = {0};
            auto fine_config = base_config;
            fine_config.n_pt = 3;
            fine_config.pair_type_parent = {0, 0, 0};
            gpr::GaussianProcessRegression base, fine;
            configure(base, trainingSet(), base_config, hssvd);
            configure(fine, trainingSet(), fine_config, hssvd);
            ASSERT_TRUE(fine.lengthScaleTiesActive(3));
            base.setUncertaintyMode(mode);
            fine.setUncertaintyMode(mode);
            const auto expected = answerAt(base, 1.3);
            const auto actual = answerAt(fine, 1.3);
            EXPECT_NEAR(actual.mean, expected.mean, 1e-10);
            EXPECT_NEAR(actual.variance, expected.variance, 1e-10);
        }
    }
}

TEST(HssvdCholeskyAgreement, SharedHyperparametersPreserveConditionalMixture)
{
    for (const bool hssvd: {false, true}) {
        SCOPED_TRACE(hssvd);
        auto cfg = twoAtomConfig();
        auto all = trainingSet();
        gpr::GaussianProcessRegression source;
        configure(source, all, cfg, hssvd);
        source.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        const auto posterior = source.retainHyperparameterPosterior();
        ASSERT_FALSE(posterior.empty());
        ASSERT_EQ(posterior.points().size(), posterior.weights().size());
        ASSERT_GT(posterior.points().size(), 1U);

        gpr::Observation rows;
        rows.R = all.R.bottomRows(2);
        rows.E = all.E.bottomRows(2);
        rows.G = all.G.bottomRows(2);
        gpr::GaussianProcessRegression local;
        configure(local, rows, cfg, hssvd);
        local.synchronizeOutputTransformFrom(source);
        local.updateModelWithFullData(rows);
        local.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        ASSERT_TRUE(local.conditionOnHyperparameterPosterior(posterior));
        gpr::Observation actual;
        actual.R = queryAt(1.6);
        local.calculatePotentialDispatched(actual);
        gpr::EigenMatrix covariance;
        local.calculateObservationPosteriorCovariance(actual.R, covariance);

        Eigen::VectorXd mean = Eigen::VectorXd::Zero(7);
        Eigen::MatrixXd second = Eigen::MatrixXd::Zero(7, 7);
        double mass = 0.0;
        local.setUncertaintyMode(gpr::UncertaintyMode::MAP);
        for (std::size_t k = 0; k < posterior.points().size(); ++k) {
            local.setParameters(posterior.points()[k]);
            local.updateModelWithFullData(rows);
            gpr::Observation conditional;
            conditional.R = actual.R;
            local.calculatePotentialDispatched(conditional);
            Eigen::VectorXd value(7);
            value << conditional.E(0, 0), conditional.G.row(0).transpose();
            gpr::EigenMatrix conditional_covariance;
            local.calculateObservationPosteriorCovariance(
                actual.R, conditional_covariance);
            const double weight = posterior.weights()[k];
            mass += weight;
            mean += weight * value;
            second +=
                weight * (conditional_covariance + value * value.transpose());
        }
        EXPECT_NEAR(mass, 1.0, 1e-12);
        Eigen::VectorXd actual_mean(7);
        actual_mean << actual.E(0, 0), actual.G.row(0).transpose();
        EXPECT_TRUE(actual_mean.isApprox(mean, 1e-10));
        EXPECT_TRUE(
            covariance.isApprox(second - mean * mean.transpose(), 1e-10))
            << "maximum covariance error="
            << (covariance - second + mean * mean.transpose())
                   .cwiseAbs()
                   .maxCoeff()
            << " covariance norm=" << covariance.norm()
            << " expected norm=" << (second - mean * mean.transpose()).norm();
        local.restoreOutputTransform(source.outputMean(),
                                     2.0 * source.outputScale(), true);
        EXPECT_FALSE(local.conditionOnHyperparameterPosterior(posterior));
    }
}

TEST(HssvdCholeskyAgreement, SharedHyperparametersRequireTheDescriptorDomain)
{
    auto cfg = twoAtomConfig();
    const auto rows = trainingSet();
    gpr::GaussianProcessRegression source;
    configure(source, rows, cfg, false);
    source.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
    const auto posterior = source.retainHyperparameterPosterior();
    ASSERT_FALSE(posterior.empty());

    for (const bool change_cell: {false, true}) {
        SCOPED_TRACE(change_cell);
        auto destination = cfg;
        if (change_cell) {
            destination.cell[0] = 4.0;
            destination.cell[4] = 4.0;
            destination.cell[8] = 4.0;
        } else {
            destination.pair_cutoff = 1.4;
            destination.pair_cutoff_width = 0.7;
        }
        gpr::GaussianProcessRegression local;
        configure(local, rows, destination, false);
        local.synchronizeOutputTransformFrom(source);
        local.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        ASSERT_TRUE(local.packInlaHyperparameters().isApprox(
            source.packInlaHyperparameters(), 0.0));
        EXPECT_FALSE(local.conditionOnHyperparameterPosterior(posterior));
    }
}

TEST(HssvdCholeskyAgreement, SharedHyperparametersRequireTheSamePriorComponents)
{
    auto cfg = twoAtomConfig();
    const auto rows = trainingSet();
    gpr::GaussianProcessRegression source;
    configure(source, rows, cfg, false);
    source.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
    const auto posterior = source.retainHyperparameterPosterior();
    ASSERT_FALSE(posterior.empty());

    for (const bool change_mean: {false, true}) {
        SCOPED_TRACE(change_mean);
        gpr::GaussianProcessRegression local;
        configure(local, rows, cfg, false);
        local.synchronizeOutputTransformFrom(source);
        local.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        ASSERT_TRUE(local.conditionOnHyperparameterPosterior(posterior));
        if (change_mean) {
            local.setUseZBLPriorMean(!source.getUseZBLPriorMean());
        } else {
            local.setGeodesicHeatPrior(
                std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
                    rows.R, cfg,
                    local.getSexpAtCovarianceFunction()
                        .getAtomisticLengthScaleRef(),
                    0.2));
        }
        EXPECT_FALSE(local.conditionOnHyperparameterPosterior(posterior));
        EXPECT_TRUE(local.currentHyperparameterPosterior().empty());
    }
    source.setUseZBLPriorMean(!source.getUseZBLPriorMean());
    EXPECT_TRUE(source.currentHyperparameterPosterior().empty());
}

TEST(HssvdCholeskyAgreement, DimerCurvatureDifferentiatesTheMixtureMean)
{
    for (const bool hssvd: {false, true}) {
        SCOPED_TRACE(hssvd);
        auto cfg = twoAtomConfig();
        gpr::GaussianProcessRegression gp;
        configure(gp, trainingSet(), cfg, hssvd);
        gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        const auto query = queryAt(2.5);
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
        direction(3) = 1.0;

        gpr::Observation stencil;
        constexpr double step = 1e-4;
        stencil.R.resize(4, 6);
        constexpr double shifts[] = {-2.0, -1.0, 1.0, 2.0};
        for (int i = 0; i < 4; ++i)
            stencil.R.row(i) =
                query.row(0) + shifts[i] * step * direction.transpose();
        gp.calculatePotentialDispatched(stencil);
        ASSERT_GT(gp.laplacePosteriorSignatureBuildsForTesting(), 0U);
        const Eigen::VectorXd finite_difference =
            (8.0 * (stencil.G.row(2) - stencil.G.row(1)) -
             (stencil.G.row(3) - stencil.G.row(0)))
                .transpose() /
            (12.0 * step);
        auto hessian = gp.prepareMeanHessian(query);
        Eigen::VectorXd action;
        ASSERT_TRUE(hessian(direction, action));
        EXPECT_LE((action - finite_difference).norm(),
                  1e-6 * std::max(1.0, finite_difference.norm()));

        gp.setUncertaintyMode(gpr::UncertaintyMode::MAP);
        Eigen::VectorXd map_action;
        ASSERT_TRUE(gp.calculateMeanHessianVectorDispatched(query, direction,
                                                            map_action));
        EXPECT_GT((map_action - finite_difference).norm(), 1e-5)
            << "the fixture must distinguish the MAP and mixture curvature";
    }
}

TEST(HssvdCholeskyAgreement, LaplaceMeanHessianDoesNotDifferenceThePotential)
{
    for (const bool hssvd: {false, true}) {
        SCOPED_TRACE(hssvd);
        auto cfg = twoAtomConfig();
        gpr::GaussianProcessRegression gp;
        configure(gp, trainingSet(), cfg, hssvd);
        gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        const auto query = queryAt(2.5);
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
        direction(3) = 1.0;
        gpr::Observation warm;
        warm.R = query;
        gp.calculatePotentialDispatched(warm);
        const auto calls = gp.getNumberOfPotentialCalls();
        auto hessian = gp.prepareMeanHessian(query);
        Eigen::VectorXd action;
        ASSERT_TRUE(hessian(direction, action));
        EXPECT_EQ(gp.getNumberOfPotentialCalls(), calls);
    }
}

TEST(HssvdCholeskyAgreement, LaplaceMixtureWithoutAFactorRefusesTheHessian)
{
    auto cfg = twoAtomConfig();
    gpr::GaussianProcessRegression gp;
    configure(gp, trainingSet(), cfg, /*hssvd=*/false);
    gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
    const auto query = queryAt(2.5);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
    direction(3) = 1.0;
    Eigen::VectorXd action;
    ASSERT_TRUE(
        gp.calculateMeanHessianVectorDispatched(query, direction, action));
    ASSERT_EQ(action.size(), 6);

    // No rank contracts a factor, so the reduced status stays 0. A zero
    // product must not be reported as the mixture Hessian, and the stencil
    // does not replace a refused mixture.
    ASSERT_TRUE(gp.disableLaplaceFactorsForTesting());
    action = Eigen::VectorXd::Constant(6, 8.0);
    EXPECT_FALSE(
        gp.calculateMeanHessianVectorDispatched(query, direction, action));
    EXPECT_EQ(action.size(), 0);
    const auto prepared = gp.prepareMeanHessian(query);
    ASSERT_TRUE(prepared);
    action = Eigen::VectorXd::Constant(6, 8.0);
    EXPECT_FALSE(prepared(direction, action));
    EXPECT_EQ(action.size(), 0);
}

TEST(HssvdCholeskyAgreement, LaplaceMeanHessianMatchesRichardson)
{
    for (const bool hssvd: {false, true}) {
        SCOPED_TRACE(hssvd);
        auto cfg = twoAtomConfig();
        gpr::GaussianProcessRegression gp;
        configure(gp, trainingSet(), cfg, hssvd);
        gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        const auto query = queryAt(2.5);
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
        direction(3) = 1.0;
        auto hessian = gp.prepareMeanHessian(query);
        Eigen::VectorXd action;
        ASSERT_TRUE(hessian(direction, action));
        auto central = [&](double step) {
            gpr::Observation plus;
            gpr::Observation minus;
            plus.R = query;
            minus.R = query;
            plus.R.row(0) += step * direction.transpose();
            minus.R.row(0) -= step * direction.transpose();
            gp.calculatePotentialDispatched(plus);
            gp.calculatePotentialDispatched(minus);
            return ((plus.G.row(0) - minus.G.row(0)) / (2.0 * step))
                .transpose()
                .eval();
        };
        constexpr double step = 1e-3;
        const Eigen::VectorXd richardson =
            (4.0 * central(step / 2.0) - central(step)) / 3.0;
        EXPECT_LE((action - richardson).norm(),
                  1e-8 * std::max(1.0, richardson.norm()));
    }
}

TEST(HssvdCholeskyAgreement, LaplaceBlockMeanHessianMatchesRichardson)
{
    for (const bool hssvd: {false, true}) {
        SCOPED_TRACE(hssvd);
        auto cfg = twoAtomConfig();
        gpr::GaussianProcessRegression gp;
        configure(gp, trainingSet(), cfg, hssvd);
        gp.setUseAlphaKLaplaceMean(false);
        gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        expectExactMixtureHessian(gp, /*freeze_potential_calls=*/true,
                                  /*fewer_training_applies_than_a_potential=*/
                                  false);

        gpr::EigenMatrix bad(1, 3);
        bad.setZero();
        Eigen::VectorXd dir = Eigen::VectorXd::Ones(3);
        Eigen::VectorXd action;
        EXPECT_FALSE(gp.calculateMeanHessianVectorDispatched(bad, dir, action));
    }
}

TEST(HssvdCholeskyAgreement, SvgdMeanHessianMatchesRichardson)
{
    // The near-duplicate rows of trainingSet() make the hyperparameter
    // Hessian unusable, so the CCD particles leave the domain where a
    // factor exists and the potential falls back to MAP. Separated
    // distances keep a finite particle mixture.
    const double r[] = {0.80, 1.00, 1.20, 1.50};
    gpr::Observation obs;
    obs.R.resize(4, 6);
    obs.E.resize(4, 1);
    obs.G.resize(4, 6);
    obs.G.setZero();
    for (int i = 0; i < 4; ++i) {
        obs.R.row(i) << 0.0, 0.0, 0.0, r[i], 0.0, 0.0;
        const double d = r[i] - 1.0;
        obs.E(i, 0) = 0.5 * d * d;
        obs.G(i, 3) = d;
    }
    auto cfg = twoAtomConfig();
    gpr::GaussianProcessRegression gp;
    configure(gp, obs, cfg, /*hssvd=*/false);
    gp.getLikGaussian().setSigma2(1.0e-2);
    gp.updateModelWithFullData(obs);
    gp.setUncertaintyMode(gpr::UncertaintyMode::SVGD);
    expectExactMixtureHessian(
        gp, /*freeze_potential_calls=*/true,
        /*fewer_training_applies_than_a_potential=*/false);
}

TEST(HssvdCholeskyAgreement, SvgdMapFallbackMeanHessianMatchesRichardson)
{
    // trainingSet() has a repeated distance, so the particle factors are
    // rejected and the predictive mean is the MAP mean. The product is
    // that mean's contraction: the potential-call count stays put, which
    // the four-point stencil would increment.
    auto cfg = twoAtomConfig();
    gpr::GaussianProcessRegression gp;
    configure(gp, trainingSet(), cfg, /*hssvd=*/false);
    gp.setUncertaintyMode(gpr::UncertaintyMode::SVGD);
    expectExactMixtureHessian(
        gp, /*freeze_potential_calls=*/true,
        /*fewer_training_applies_than_a_potential=*/false);
}

TEST(HssvdCholeskyAgreement, SvgdFallbackHessianLeavesTheMapPosteriorIntact)
{
    // The fit is rejected for this design, so the Hessian is the MAP mean's.
    // Re-factoring the design for the fit must leave the posterior weights
    // those of the fitted targets: a device posterior that kept the
    // placeholder zero targets would read as a zero mean and a zero
    // Hessian, and the next prediction would be corrupted.
    auto cfg = twoAtomConfig();
    gpr::GaussianProcessRegression gp;
    configure(gp, trainingSet(), cfg, /*hssvd=*/false);
    const auto query = queryAt(2.5);
    gpr::Observation before;
    before.R = query;
    gp.calculatePotentialDispatched(before);
    ASSERT_GT(before.G.cwiseAbs().maxCoeff(), 0.0);

    gp.setUncertaintyMode(gpr::UncertaintyMode::SVGD);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
    direction(3) = 1.0;
    Eigen::VectorXd action;
    for (int repeat = 0; repeat < 2; ++repeat) {
        SCOPED_TRACE(repeat);
        ASSERT_TRUE(
            gp.calculateMeanHessianVectorDispatched(query, direction, action));
        EXPECT_GT(action.cwiseAbs().maxCoeff(), 0.0);
    }

    gpr::Observation after;
    after.R = query;
    gp.calculatePotentialDispatched(after);
    EXPECT_EQ(after.E, before.E);
    EXPECT_EQ(after.G, before.G);
    gpr::Observation map;
    map.R = query;
    gp.setUncertaintyMode(gpr::UncertaintyMode::MAP);
    gp.calculatePotentialDispatched(map);
    EXPECT_EQ(after.E, map.E);
    EXPECT_EQ(after.G, map.G);
}

TEST(HssvdCholeskyAgreement, BmaMeanHessianMatchesRichardson)
{
    auto cfg = twoAtomConfig();
    gpr::GaussianProcessRegression gp;
    configure(gp, trainingSet(), cfg, /*hssvd=*/false);
    gp.setUncertaintyMode(gpr::UncertaintyMode::BMA);
    expectExactMixtureHessian(gp, /*freeze_potential_calls=*/false,
                              /*fewer_training_applies_than_a_potential=*/true);
}

TEST(HssvdCholeskyAgreement, IntegratedVarianceFallbackKeepsOutputUnits)
{
    auto cfg = twoAtomConfig();
    gpr::GaussianProcessRegression gp;
    configure(gp, trainingSet(), cfg, /*hssvd=*/true);
    const double scale2 = gp.outputScale() * gp.outputScale();
    ASSERT_GT(std::abs(scale2 - 1.0), 0.1);
    gpr::Observation map;
    map.R = queryAt(2.5);
    gp.calculateVarianceDispatched(map);

    // The LOO objective has no NLML Hessian for Laplace integration.
    // Its conditional variance still has the fitted output transform.
    gp.setHyperparameterObjectiveMode(gpr::HyperparameterObjectiveMode::LOO);
    gp.setUncertaintyMode(gpr::UncertaintyMode::EB);
    gpr::Observation fallback;
    fallback.R = map.R;
    gp.calculateVarianceLaplace(fallback);
    EXPECT_TRUE((scale2 * fallback.E).isApprox(map.E, 1e-10));
    EXPECT_TRUE((scale2 * fallback.G).isApprox(map.G, 1e-10));
    gp.calculateVarianceDispatched(fallback);
    EXPECT_TRUE(fallback.E.isApprox(map.E, 1e-10));
    EXPECT_TRUE(fallback.G.isApprox(map.G, 1e-10));
}

TEST(HssvdCholeskyAgreement, IntegratedJointCovarianceMatchesItsMarginals)
{
    for (const bool hssvd: {false, true}) {
        for (const auto mode:
             {gpr::UncertaintyMode::EB, gpr::UncertaintyMode::LAPLACE}) {
            SCOPED_TRACE(hssvd);
            SCOPED_TRACE(static_cast<int>(mode));
            auto cfg = twoAtomConfig();
            gpr::GaussianProcessRegression gp;
            configure(gp, trainingSet(), cfg, hssvd);
            gp.setUncertaintyMode(mode);
            gp.setVarianceConvention(
                gpr::GaussianProcessRegression::VarianceConvention::Latent);
            gpr::Observation latent;
            latent.R.resize(2, 6);
            latent.R.row(0) = queryAt(2.5);
            latent.R.row(1) = queryAt(1.6);
            gp.calculateVarianceDispatched(latent);

            gpr::EigenMatrix covariance;
            gp.calculateObservationPosteriorCovariance(latent.R, covariance);
            ASSERT_EQ(covariance.rows(), 14);
            ASSERT_EQ(covariance.cols(), 14);
            for (int i = 0; i < 2; ++i) {
                EXPECT_NEAR(covariance(i, i), latent.E(0, i), 1e-11);
                for (int d = 0; d < 6; ++d)
                    EXPECT_NEAR(covariance(2 + 2 * d + i, 2 + 2 * d + i),
                                latent.G(i, d), 1e-11);
            }
            EXPECT_TRUE(covariance.isApprox(covariance.transpose(), 1e-12));
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(covariance);
            ASSERT_EQ(spectrum.info(), Eigen::Success);
            EXPECT_GE(spectrum.eigenvalues().minCoeff(), -1e-11);

            Eigen::VectorXd weights = Eigen::VectorXd::Zero(14);
            weights(0) = 0.3;
            weights(1) = -0.3;
            weights(8) = 1.0;
            weights(9) = -1.0;
            EXPECT_NEAR(
                gp.calculateObservationFunctionalVariance(latent.R, weights),
                weights.dot(covariance * weights), 1e-11);

            gp.setVarianceConvention(
                gpr::GaussianProcessRegression::VarianceConvention::Predictive);
            gpr::Observation predictive;
            predictive.R = latent.R;
            gp.calculateVarianceDispatched(predictive);
            const double noise = gp.outputScale() * gp.outputScale() *
                                 gp.likelihoodNoiseVariance();
            EXPECT_TRUE(
                (predictive.E - latent.E)
                    .isApprox(gpr::FieldMatrixd::Constant(1, 2, noise), 1e-8));
            EXPECT_TRUE(
                (predictive.G - latent.G)
                    .isApprox(gpr::FieldMatrixd::Constant(2, 6, noise), 1e-8));
        }
    }
}

// Puts std::clog back even when configure() throws before the test can.
struct ClogCapture {
    std::ostringstream buffer;
    std::streambuf* previous;
    ClogCapture() : previous(std::clog.rdbuf(buffer.rdbuf())) { }
    ~ClogCapture()
    {
        std::clog.rdbuf(previous);
    }
};

// The dual-kernel factorization keeps no Mercer multi-index, so numBasis()
// is 0. The report must not print that 0 as the basis size.
TEST(HssvdCholeskyAgreement, DualKernelReportDoesNotCallTheMercerBasisZero)
{
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    const gpr::Observation obs = trainingSet();
    gpr::GaussianProcessRegression gp;
    std::string log;
    {
        ClogCapture captured;
        configure(gp, obs, cfg, true, /*report_level=*/2);
        log = captured.buffer.str();
    }

    ASSERT_TRUE(gp.hssvdDualKernelActiveForTesting());
    const gpr::StableBasisND& basis = gp.hssvdBasisForTesting();
    ASSERT_GT(basis.rank(), 0);
    ASSERT_EQ(basis.numBasis(), 0);

    // LogManager emits only on MPI rank 0.
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    {
        int mpi_initialized = 0;
        MPI_Initialized(&mpi_initialized);
        if (mpi_initialized) {
            int rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            if (rank != 0) return;
        }
    }
#endif

    const auto at = log.find("dual kernel factorize done");
    ASSERT_NE(at, std::string::npos) << log;
    const auto end = log.find('\n', at);
    const std::string line =
        log.substr(at, end == std::string::npos ? std::string::npos : end - at);
    EXPECT_NE(line.find("rank=" + std::to_string(basis.rank())),
              std::string::npos)
        << line;
    EXPECT_NE(line.find("basis=none"), std::string::npos) << line;
    EXPECT_EQ(line.find("basis=0"), std::string::npos) << line;
}

class StableVarianceScope {
public:
    explicit StableVarianceScope(bool enabled)
        : previous_(gpr::linalg::stablePosteriorVarianceEnabled())
    {
        gpr::linalg::configureStablePosteriorVariance(enabled);
    }
    ~StableVarianceScope()
    {
        gpr::linalg::configureStablePosteriorVariance(previous_);
    }
    StableVarianceScope(const StableVarianceScope&) = delete;
    StableVarianceScope& operator=(const StableVarianceScope&) = delete;

private:
    bool previous_;
};

/// The Laplace factors are split over the ranks, and each rank sums its own
/// before one collective assembles the covariance. A stable variance that is
/// refused inside one rank's loop used to leave that rank alone outside the
/// collective, and the others waited in it for good. Every rank has to reach
/// the collective and then raise the same error; the launcher's timeout is the
/// check for a rank that does not.
TEST(HssvdCholeskyAgreement, StableLaplaceVarianceRaisesOnEveryRank)
{
    enum class Reduction { Covariance, Functional, Moments };
    for (const auto reduction:
         {Reduction::Covariance, Reduction::Functional, Reduction::Moments}) {
        SCOPED_TRACE(static_cast<int>(reduction));
        auto cfg = twoAtomConfig();
        gpr::GaussianProcessRegression gp;
        configure(gp, trainingSet(), cfg, false);
        gp.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        gp.setVarianceConvention(
            gpr::GaussianProcessRegression::VarianceConvention::Latent);
        const gpr::EigenMatrix positions = queryAt(1.05);
        Eigen::VectorXd weights = Eigen::VectorXd::Zero(7);
        weights(0) = 1.0;
        weights(3) = -0.5;
        const auto reduce = [&]() {
            switch (reduction) {
                case Reduction::Covariance: {
                    gpr::EigenMatrix covariance;
                    gp.calculateObservationPosteriorCovariance(positions,
                                                               covariance);
                    return covariance.allFinite();
                }
                case Reduction::Functional:
                    return std::isfinite(
                        gp.calculateObservationFunctionalVariance(positions,
                                                                  weights));
                case Reduction::Moments:
                default: {
                    gpr::Observation query;
                    query.R = positions;
                    gp.calculateVarianceLaplace(query);
                    return query.E.allFinite() && query.G.allFinite();
                }
            }
        };

        {
            const StableVarianceScope stable(true);
            ASSERT_NO_THROW(EXPECT_TRUE(reduce()))
                << "the unmodified factors must give a finite variance";
        }

        const bool owned = gp.scaleLaplaceFactorForTesting(0, 1.0e-3);
#ifndef GPR_LINALG_SCALAPACK
        ASSERT_TRUE(owned) << "one rank owns every factor";
#else
        (void)owned;
#endif
        {
            const StableVarianceScope stable(true);
            EXPECT_THROW(reduce(), gpr::linalg::StableVarianceError);
            EXPECT_THROW(reduce(), gpr::linalg::StableVarianceError)
                << "the refusal is repeatable, so no rank is left in a "
                   "half-finished collective";
        }
        {
            const StableVarianceScope stable(false);
            EXPECT_NO_THROW(static_cast<void>(reduce()))
                << "only the stable variance refuses a negative value";
        }
    }
}
}  // namespace
