// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <vector>

#include "gpr/ml/CurvatureConditioning.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "structures/Structures.h"

namespace {

gpr::AtomsConfiguration makeSystemConfig(bool with_frozen, bool periodic)
{
    gpr::AtomsConfiguration conf;
    const int n_moving = with_frozen ? 3 : 4;
    conf.atoms_mov.type.resize(1, n_moving);
    conf.atoms_mov.positions.resize(1, 3 * n_moving);
    const double coords[12] = {0.0,  0.15, -0.05, 1.35,  -0.20, 0.25,
                               0.55, 1.40, 0.35,  -0.60, 0.75,  1.50};
    for (int i = 0; i < n_moving; ++i) {
        conf.atoms_mov.type(0, i) = (i < 2) ? 0 : 1;
        for (int c = 0; c < 3; ++c)
            conf.atoms_mov.positions(0, 3 * i + c) = coords[3 * i + c];
    }
    if (with_frozen) {
        conf.atoms_froz_active.positions.resize(1, 6);
        conf.atoms_froz_active.positions << 1.75, -1.25, 0.90, -1.85, 0.85,
            -1.10;
        conf.atoms_froz_active.type.resize(1, 2);
        conf.atoms_froz_active.type << 1, 0;
    } else {
        conf.atoms_froz_active.positions.resize(0, 0);
        conf.atoms_froz_active.type.resize(0, 0);
    }
    conf.pairtype.resize(2, 2);
    conf.pairtype << 0, 1, 1, 2;
    conf.n_pt = 3;
    if (periodic) {
        conf.cell[0] = 8.0;
        conf.cell[4] = 8.0;
        conf.cell[8] = 8.0;
    }
    return conf;
}

void evaluateSyntheticPES(const gpr::Coord& R, double& E, Eigen::VectorXd& G)
{
    const Eigen::Index dof = R.cols();
    const Eigen::Index n_atoms = dof / 3;
    E = 0.0;
    G = Eigen::VectorXd::Zero(dof);
    for (Eigen::Index i = 0; i < n_atoms; ++i) {
        for (Eigen::Index j = i + 1; j < n_atoms; ++j) {
            const Eigen::Vector3d d = R.row(0).segment<3>(3 * i).transpose() -
                                      R.row(0).segment<3>(3 * j).transpose();
            const double r = d.norm();
            const double dr = r - 1.6;
            E += 1.2 * dr * dr;
            const Eigen::Vector3d g = (2.4 * dr / r) * d;
            G.segment<3>(3 * i) += g;
            G.segment<3>(3 * j) -= g;
        }
    }
    for (Eigen::Index d = 0; d < dof; ++d) {
        const double x = R(0, d);
        E += 0.15 * x * x + 0.04 * x * x * x;
        G(d) += 0.30 * x + 0.12 * x * x;
    }
}

void setupFixedHyperGP(gpr::GaussianProcessRegression& gp,
                       const gpr::AtomsConfiguration& conf,
                       const gpr::Observation& train, bool use_hssvd,
                       double sigma2, double magn_sigma2,
                       const Eigen::VectorXd& length_scales)
{
    gpr::InputParameters p;
    p.sigma2.value = sigma2;
    p.gp_sigma2.value = sigma2;
    p.jitter_sigma2.value = 0.0;
    p.magnSigma2.value = magn_sigma2;
    p.max_iter.value = 0;
    p.report_level.value = 0;
    p.optimization_alg.value = "SCG_opt";
    gp.initialize(p, conf);
    gp.setHssvdBackend(use_hssvd);
    gp.setPrincipledNugget(false);
    gp.setDisableOutputNormalization(true);
    gp.setHyperparameters(train, conf);
    auto& cf = gp.getSexpAtCovarianceFunction();
    cf.setMagnSigma2(magn_sigma2);
    cf.getLengthScaleRef().resize(
        1, static_cast<gpr::Index_t>(length_scales.size()));
    for (Eigen::Index i = 0; i < length_scales.size(); ++i)
        cf.getLengthScaleRef()(0, static_cast<gpr::Index_t>(i)) =
            length_scales(i);
    gp.optimize(train);
    // Pin exact requested hyperparameters and refactor the covariance matrix
    // without hyperparameter optimization.
    cf.setMagnSigma2(magn_sigma2);
    for (Eigen::Index i = 0; i < length_scales.size(); ++i)
        cf.getLengthScaleRef()(0, static_cast<gpr::Index_t>(i)) =
            length_scales(i);
    gp.getConstantCovarianceFunction().setConstSigma2(0.5);
    (void)gp.setLikelihoodNoiseVariance(sigma2 * 2.0);
    (void)gp.setLikelihoodNoiseVariance(sigma2, train);
}

double finiteStepCurvatureVariance(gpr::GaussianProcessRegression& gp,
                                   const gpr::Coord& R,
                                   const Eigen::VectorXd& dir, double step)
{
    const Eigen::Index dof = R.cols();
    gpr::Coord stencil(2, dof);
    stencil.row(0) = R.row(0) + step * dir.transpose();
    stencil.row(1) = R.row(0) - step * dir.transpose();
    Eigen::VectorXd weights = Eigen::VectorXd::Zero(2 * (dof + 1));
    for (Eigen::Index d = 0; d < dof; ++d) {
        weights(2 * (d + 1)) = dir(d) / (2.0 * step);
        weights(2 * (d + 1) + 1) = -weights(2 * (d + 1));
    }
    return gp.calculateObservationFunctionalVariance(stencil, weights);
}

}  // namespace

TEST(CurvatureAcquisitionTest,
     AnalyticCurvatureVarianceMatchesSmallStepFunctionalLimitAndHvpCovariance)
{
    const Eigen::Vector3d ls(0.8, 1.1, 1.4);
    for (bool with_frozen: {false, true}) {
        for (bool use_hssvd: {false, true}) {
            const auto conf = makeSystemConfig(with_frozen, /*periodic=*/false);
            const int dof = static_cast<int>(conf.atoms_mov.positions.cols());
            const gpr::Coord R0 = conf.atoms_mov.positions;

            gpr::Observation train;
            train.R.resize(3, dof);
            train.E.resize(1, 3);
            train.G.resize(3, dof);
            for (int i = 0; i < 3; ++i) {
                gpr::Coord Ri = R0;
                for (int d = 0; d < dof; ++d)
                    Ri(0, d) += 0.14 * i * std::cos(0.7 * d + 0.4 * i);
                double E = 0.0;
                Eigen::VectorXd G;
                evaluateSyntheticPES(Ri, E, G);
                train.R.row(i) = Ri.row(0);
                train.E(0, i) = E;
                train.G.row(i) = G.transpose();
            }

            gpr::GaussianProcessRegression gp;
            setupFixedHyperGP(gp, conf, train, use_hssvd, /*sigma2=*/1e-4,
                              /*magn_sigma2=*/1.8, ls);

            gpr::Coord Rq = R0;
            for (int d = 0; d < dof; ++d)
                Rq(0, d) += 0.08 * std::sin(0.9 * d + 0.2);
            Eigen::VectorXd v(dof);
            for (int d = 0; d < dof; ++d)
                v(d) = std::cos(1.1 * d - 0.3);
            v.normalize();

            const double var_analytic =
                gp.calculateDirectionalCurvatureVariance(Rq, v);
            ASSERT_TRUE(std::isfinite(var_analytic));
            EXPECT_GT(var_analytic, 0.0);

            // Must match small-step finite-difference functional variance.
            const double var_fd = finiteStepCurvatureVariance(gp, Rq, v, 1e-4);
            EXPECT_NEAR(var_analytic, var_fd, 1e-4 * std::max(1.0, var_fd));

            // Must equal v^T Cov[H(Rq) v | D] v identically.
            Eigen::MatrixXd cov_hvp;
            ASSERT_TRUE(gp.calculateHvpPosteriorCovariance(Rq, v, cov_hvp));
            EXPECT_LT((cov_hvp - cov_hvp.transpose()).cwiseAbs().maxCoeff(),
                      1e-12);
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(cov_hvp);
            EXPECT_GE(eig.eigenvalues().minCoeff(), -1e-10);
            EXPECT_NEAR(var_analytic, v.dot(cov_hvp * v), 1e-11);

            // Conditioning on a curvature observation at (Rq, v) with tiny
            // noise must drive Var[v^T H(Rq) v] down toward the obs noise.
            const double obs_noise = 1e-6;
            const auto obs =
                gpr::CurvatureObservation::fromDirectionalCurvature(Rq, v, 1.23,
                                                                    obs_noise);
            ASSERT_TRUE(gp.conditionOnCurvatureObservations({obs}));
            const double var_after =
                gp.calculateDirectionalCurvatureVariance(Rq, v);
            EXPECT_LT(var_after, obs_noise);
            EXPECT_GT(var_after, 0.0);
        }
    }
}

TEST(CurvatureAcquisitionTest,
     LookaheadCurvatureVarianceReductionMatchesActualPosteriorUpdate)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/true,
                                       /*periodic=*/false);
    const int dof = static_cast<int>(conf.atoms_mov.positions.cols());
    const gpr::Coord R0 = conf.atoms_mov.positions;
    const Eigen::Vector3d ls(0.9, 1.15, 1.35);
    const double sigma2 = 1e-3;
    const double magn_sigma2 = 1.6;

    gpr::Observation train;
    train.R.resize(2, dof);
    train.E.resize(1, 2);
    train.G.resize(2, dof);
    for (int i = 0; i < 2; ++i) {
        gpr::Coord Ri = R0;
        for (int d = 0; d < dof; ++d)
            Ri(0, d) += 0.18 * i * std::sin(0.8 * d + 0.2);
        double E = 0.0;
        Eigen::VectorXd G;
        evaluateSyntheticPES(Ri, E, G);
        train.R.row(i) = Ri.row(0);
        train.E(0, i) = E;
        train.G.row(i) = G.transpose();
    }

    gpr::GaussianProcessRegression gp;
    setupFixedHyperGP(gp, conf, train, /*use_hssvd=*/false, sigma2, magn_sigma2,
                      ls);

    gpr::Coord target_R = R0;
    for (int d = 0; d < dof; ++d)
        target_R(0, d) += 0.05 * std::cos(0.7 * d - 0.1);
    Eigen::MatrixXd target_dirs(dof, 2);
    for (int d = 0; d < dof; ++d) {
        target_dirs(d, 0) = std::sin(1.0 * d + 0.3);
        target_dirs(d, 1) = std::cos(0.9 * d - 0.4);
    }
    target_dirs.col(0).normalize();
    target_dirs.col(1).normalize();

    gpr::Coord candidates(3, dof);
    for (int m = 0; m < 3; ++m) {
        candidates.row(m) = target_R.row(0) +
                            (0.06 + 0.12 * m) * target_dirs.col(0).transpose();
    }

    // 1) ScalarCurvature target + joint gradient term.
    std::vector<gpr::CurvatureAcquisitionScore> scalar_scores;
    ASSERT_TRUE(gp.scoreCurvatureLookaheadCandidates(
        target_R, target_dirs, gpr::CurvatureObservationKind::ScalarCurvature,
        candidates, sigma2, scalar_scores, /*curvature_weight=*/1.0,
        /*gradient_weight=*/0.5));
    ASSERT_EQ(scalar_scores.size(), 3u);

    // 2) HvpVector target.
    std::vector<gpr::CurvatureAcquisitionScore> hvp_scores;
    ASSERT_TRUE(gp.scoreCurvatureLookaheadCandidates(
        target_R, target_dirs.leftCols(1),
        gpr::CurvatureObservationKind::HvpVector, candidates, sigma2,
        hvp_scores, /*curvature_weight=*/1.0, /*gradient_weight=*/0.0));
    ASSERT_EQ(hvp_scores.size(), 3u);

    // Compute exact BEFORE variances.
    const double base_curv_trace =
        gp.calculateDirectionalCurvatureVariance(target_R, target_dirs.col(0)) +
        gp.calculateDirectionalCurvatureVariance(target_R, target_dirs.col(1));
    Eigen::MatrixXd base_hvp_cov;
    ASSERT_TRUE(gp.calculateHvpPosteriorCovariance(target_R, target_dirs.col(0),
                                                   base_hvp_cov));
    const double base_hvp_trace = base_hvp_cov.trace();
    gp.setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    gpr::Observation base_grad_var;
    base_grad_var.R = target_R;
    gp.calculateVarianceDispatched(base_grad_var);
    const double base_grad_trace =
        base_grad_var.G.sum() / gp.reportedVarianceCalibrationFactor();

    for (int m = 0; m < 3; ++m) {
        EXPECT_NEAR(scalar_scores[m].target_curvature_variance, base_curv_trace,
                    1e-10);
        EXPECT_NEAR(scalar_scores[m].target_gradient_variance, base_grad_trace,
                    1e-10);
        EXPECT_NEAR(hvp_scores[m].target_curvature_variance, base_hvp_trace,
                    1e-10);
        EXPECT_NEAR(scalar_scores[m].total_score,
                    scalar_scores[m].curvature_variance_reduction +
                        0.5 * scalar_scores[m].gradient_variance_reduction,
                    1e-12);

        // Actually append candidate m to the training set with fixed
        // hyperparameters and verify predicted reduction == exact actual drop.
        gpr::Observation augmented;
        augmented.R.resize(3, dof);
        augmented.E.resize(1, 3);
        augmented.G.resize(3, dof);
        augmented.R.topRows(2) = train.R;
        augmented.E.leftCols(2) = train.E;
        augmented.G.topRows(2) = train.G;
        gpr::Coord Rm = candidates.row(m);
        double Em = 0.0;
        Eigen::VectorXd Gm;
        evaluateSyntheticPES(Rm, Em, Gm);
        augmented.R.row(2) = Rm.row(0);
        augmented.E(0, 2) = Em;
        augmented.G.row(2) = Gm.transpose();

        gpr::GaussianProcessRegression gp_after;
        setupFixedHyperGP(gp_after, conf, augmented, /*use_hssvd=*/false,
                          sigma2, magn_sigma2, ls);

        const double after_curv_trace =
            gp_after.calculateDirectionalCurvatureVariance(target_R,
                                                           target_dirs.col(0)) +
            gp_after.calculateDirectionalCurvatureVariance(target_R,
                                                           target_dirs.col(1));
        EXPECT_NEAR(scalar_scores[m].curvature_variance_reduction,
                    base_curv_trace - after_curv_trace, 1e-8);

        Eigen::MatrixXd after_hvp_cov;
        ASSERT_TRUE(gp_after.calculateHvpPosteriorCovariance(
            target_R, target_dirs.col(0), after_hvp_cov));
        EXPECT_NEAR(hvp_scores[m].curvature_variance_reduction,
                    base_hvp_trace - after_hvp_cov.trace(), 1e-8);

        gp_after.setVarianceConvention(
            gpr::GaussianProcessRegression::VarianceConvention::Latent);
        gpr::Observation after_grad_var;
        after_grad_var.R = target_R;
        gp_after.calculateVarianceDispatched(after_grad_var);
        const double after_grad_trace =
            after_grad_var.G.sum() /
            gp_after.reportedVarianceCalibrationFactor();
        EXPECT_NEAR(scalar_scores[m].gradient_variance_reduction,
                    base_grad_trace - after_grad_trace, 1e-8);
    }
}

TEST(CurvatureAcquisitionTest,
     HessianAwareAcquisitionSelectsIntermediateProbeOffSampledMidpoint)
{
    const auto conf = makeSystemConfig(/*with_frozen=*/true,
                                       /*periodic=*/false);
    const int dof = static_cast<int>(conf.atoms_mov.positions.cols());
    const gpr::Coord R0 = conf.atoms_mov.positions;
    const Eigen::Vector3d ls(0.85, 0.95, 1.05);
    const double sigma2 = 1e-5;

    // Training set ALREADY contains midpoint R0 (zero force uncertainty at R0,
    // but curvature along mode v is still uncertain!).
    gpr::Observation train;
    train.R.resize(1, dof);
    train.E.resize(1, 1);
    train.G.resize(1, dof);
    double E0 = 0.0;
    Eigen::VectorXd G0;
    evaluateSyntheticPES(R0, E0, G0);
    train.R.row(0) = R0.row(0);
    train.E(0, 0) = E0;
    train.G.row(0) = G0.transpose();

    gpr::GaussianProcessRegression gp;
    setupFixedHyperGP(gp, conf, train, /*use_hssvd=*/false, sigma2, 1.5, ls);

    Eigen::MatrixXd mode(dof, 1);
    for (int d = 0; d < dof; ++d)
        mode(d, 0) = std::sin(1.3 * d + 0.2);
    mode.col(0).normalize();

    const std::vector<double> steps = {0.0, 0.05, 0.20, 0.50, 2.50};
    gpr::Coord candidates(static_cast<Eigen::Index>(steps.size()), dof);
    for (std::size_t i = 0; i < steps.size(); ++i)
        candidates.row(static_cast<Eigen::Index>(i)) =
            R0.row(0) + steps[i] * mode.col(0).transpose();

    std::vector<gpr::CurvatureAcquisitionScore> scores;
    ASSERT_TRUE(gp.scoreCurvatureLookaheadCandidates(
        R0, mode, gpr::CurvatureObservationKind::ScalarCurvature, candidates,
        sigma2, scores));
    ASSERT_EQ(scores.size(), steps.size());

    // Re-evaluating the already-sampled midpoint gives essentially no new
    // curvature information; a far-away point also gives little information;
    // an intermediate step along the mode maximizes curvature variance
    // reduction.
    std::size_t best_idx = 0;
    for (std::size_t i = 1; i < scores.size(); ++i) {
        if (scores[i].curvature_variance_reduction >
            scores[best_idx].curvature_variance_reduction)
            best_idx = i;
    }
    EXPECT_GT(best_idx, 0u);
    EXPECT_LT(best_idx, steps.size() - 1u);
    EXPECT_GT(scores[best_idx].curvature_variance_reduction,
              10.0 * scores[0].curvature_variance_reduction);
    EXPECT_GT(scores[best_idx].curvature_variance_reduction,
              2.0 * scores.back().curvature_variance_reduction);
}
