// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "gpr/potentials/RgpotFactory.h"
#include "gpr/prior/SurfacePriorMean.h"

namespace {

double derivativeStep(double coordinate_scale)
{
    return std::cbrt(std::numeric_limits<double>::epsilon()) *
           std::max(1.0, coordinate_scale);
}

double derivativeTolerance(double fine, double coarse)
{
    const double truncation = std::abs(fine - coarse);
    const double scale = std::max({1.0, std::abs(fine), std::abs(coarse)});
    return truncation +
           std::sqrt(std::numeric_limits<double>::epsilon()) * scale;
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

gpr::InputParameters quietGpParameters(double sigma2 = 1e-10)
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

TEST(SurfacePriorMean, ConstantAndLinearPriorMeanOperatorsComposeAnalytically)
{
    const Eigen::VectorXd slope =
        (Eigen::VectorXd(6) << 0.4, -0.2, 0.1, -0.4, 0.2, -0.1).finished();
    const auto c_mean = gpr::priors::PriorMean::constant(1.5);
    const auto l_mean = gpr::priors::PriorMean::linear(slope, 0.4);
    const auto affine = 2.0 * c_mean + (-0.5) * l_mean;

    const Eigen::VectorXd x =
        (Eigen::VectorXd(6) << 0.1, -0.3, 0.2, 3.7, 0.2, -0.1).finished();
    double energy = 0.0;
    Eigen::VectorXd gradient;
    affine.get()->evaluate(x, energy, gradient);

    const double expected_energy = 2.0 * 1.5 - 0.5 * (0.4 + slope.dot(x));
    const Eigen::VectorXd expected_grad = -0.5 * slope;
    EXPECT_NEAR(energy, expected_energy,
                16.0 * std::numeric_limits<double>::epsilon() *
                    std::max(1.0, std::abs(expected_energy)));
    ASSERT_EQ(gradient.size(), 6);
    for (Eigen::Index i = 0; i < 6; ++i) {
        EXPECT_NEAR(gradient[i], expected_grad[i],
                    16.0 * std::numeric_limits<double>::epsilon());
    }

    const Eigen::VectorXd dir =
        (Eigen::VectorXd(6) << 0.3, -0.7, 0.5, -0.2, 0.4, 0.1).finished();
    const Eigen::VectorXd hvp = affine.get()->hessianVector(x, dir);
    EXPECT_DOUBLE_EQ(hvp.cwiseAbs().maxCoeff(), 0.0);
    EXPECT_TRUE(affine.get()->fixesEnergyOrigin());
}

TEST(SurfacePriorMean, ConstantPriorMeanRevertsToConfiguredConstantFarFromData)
{
    const auto cfg = argonDimerConfig();
    gpr::GaussianProcessRegression gp;
    gp.initialize(quietGpParameters(1e-10), cfg);
    constexpr double kPriorLevel = -4.25;
    gp.setSurfacePriorMean(gpr::priors::PriorMean::constant(kPriorLevel).get());

    gpr::Observation train;
    train.R.resize(2, 6);
    train.E.resize(2, 1);
    train.G.resize(2, 6);
    train.R.row(0) << 0.0, 0.0, 0.0, 1.10, 0.0, 0.0;
    train.R.row(1) << 0.0, 0.0, 0.0, 1.18, 0.0, 0.0;
    train.E << -1.20, -1.05;
    train.G.setZero();
    train.G(0, 3) = 1.8;
    train.G(0, 0) = -1.8;
    train.G(1, 3) = 1.9;
    train.G(1, 0) = -1.9;

    gp.setHyperparameters(train, cfg, true, true, true);
    gp.getSexpAtCovarianceFunction().setLengthScale(0.05);
    gp.updateModelWithFullData(train);

    // Interpolation at a training geometry.
    gpr::Observation at_train;
    at_train.R = train.R.row(0);
    gp.calculatePotentialDispatched(at_train);
    EXPECT_NEAR(at_train.E(0, 0), train.E(0, 0), 1e-4);

    // Far geometry in 1/r descriptor space: Sexpat kernel vanishes ->
    // kPriorLevel.
    gpr::Observation far_query;
    far_query.R.resize(1, 6);
    far_query.R << 0.0, 0.0, 0.0, 50.0, 0.0, 0.0;
    gp.calculatePotentialDispatched(far_query);
    EXPECT_NEAR(far_query.E(0, 0), kPriorLevel, 1e-6);
}

TEST(SurfacePriorMean, LinearPriorMeanModelsExactAffineSurfaceEverywhere)
{
    const auto cfg = argonDimerConfig();
    const Eigen::VectorXd slope =
        (Eigen::VectorXd(6) << 0.25, -0.4, 0.15, -0.25, 0.4, -0.15).finished();
    constexpr double intercept = -2.3;

    gpr::GaussianProcessRegression gp;
    gp.initialize(quietGpParameters(1e-10), cfg);
    gp.setSurfacePriorMean(
        gpr::priors::PriorMean::linear(slope, intercept).get());

    gpr::Observation train;
    train.R.resize(3, 6);
    train.E.resize(3, 1);
    train.G.resize(3, 6);
    train.R.row(0) << 0.0, 0.0, 0.0, 3.5, 0.0, 0.0;
    train.R.row(1) << 0.1, -0.1, 0.0, 3.8, 0.2, 0.0;
    train.R.row(2) << -0.1, 0.2, 0.1, 4.1, -0.1, 0.2;
    for (Eigen::Index i = 0; i < train.R.rows(); ++i) {
        train.E(i, 0) = intercept + slope.dot(train.R.row(i).transpose());
        train.G.row(i) = slope.transpose();
    }

    gp.optimize(train);

    gpr::Observation query;
    query.R.resize(1, 6);
    query.R << 1.2, -0.8, 0.5, 9.4, -1.1, 0.7;
    gp.calculatePotentialDispatched(query);
    const double expected_e = intercept + slope.dot(query.R.row(0).transpose());
    EXPECT_NEAR(query.E(0, 0), expected_e, 1e-8);
    for (Eigen::Index d = 0; d < 6; ++d) {
        EXPECT_NEAR(query.G(0, d), slope[d], 1e-8);
    }
}

TEST(SurfacePriorMean,
     CanonicalRgpotResidualPriorImprovesAccuracyWithoutCountingOracleCalls)
{
    const auto cfg = argonDimerConfig();
    pot::RgpotRequest lj_req;
    lj_req.potential = "lj";
    std::shared_ptr<rgpot::PotentialBase> lj_pot =
        pot::makeRgpotPotential(lj_req);
    ASSERT_NE(lj_pot, nullptr);

    const std::array<std::array<double, 3>, 3> zero_cell{};
    const auto evaluate_true = [&](const Eigen::VectorXd& r, double& e,
                                   Eigen::VectorXd& g) {
        rgpot::types::AtomMatrix pos(2, 3);
        for (int a = 0; a < 3; ++a) {
            pos(0, a) = r[a];
            pos(1, a) = r[3 + a];
        }
        const auto [e_lj, f_lj, var_lj] = (*lj_pot)(pos, {18, 18}, zero_cell);
        (void)var_lj;
        // True expensive surface = LJ(r) + smooth quadratic bond perturbation.
        const Eigen::Vector3d d = r.tail<3>() - r.head<3>();
        const double dist = d.norm();
        const double delta_r = dist - 1.15;
        const double e_corr = 0.08 * delta_r * delta_r;
        const Eigen::Vector3d g_corr = (0.16 * delta_r / dist) * d;
        e = e_lj + e_corr;
        g.resize(6);
        for (int a = 0; a < 3; ++a) {
            g[a] = -f_lj(0, a) - g_corr[a];
            g[3 + a] = -f_lj(1, a) + g_corr[a];
        }
    };

    // Sparse training geometries across the repulsive LJ wall and well.
    const std::vector<double> train_distances = {0.98, 1.18, 1.45};
    gpr::Observation train;
    train.R.resize(static_cast<Eigen::Index>(train_distances.size()), 6);
    train.E.resize(train.R.rows(), 1);
    train.G.resize(train.R.rows(), 6);
    for (Eigen::Index i = 0; i < train.R.rows(); ++i) {
        Eigen::VectorXd r = Eigen::VectorXd::Zero(6);
        r[3] = train_distances[static_cast<std::size_t>(i)];
        train.R.row(i) = r.transpose();
        double e = 0.0;
        Eigen::VectorXd g;
        evaluate_true(r, e, g);
        train.E(i, 0) = e;
        train.G.row(i) = g.transpose();
    }

    pot::resetOracleEvaluations();

    gpr::GaussianProcessRegression gp_no_prior;
    gp_no_prior.initialize(quietGpParameters(1e-8), cfg);
    gp_no_prior.optimize(train);

    gpr::GaussianProcessRegression gp_rgpot;
    gp_rgpot.initialize(quietGpParameters(1e-8), cfg);
    gp_rgpot.setSurfacePriorMean(
        gpr::priors::PriorMean::rgpot("lj", cfg).get());
    gp_rgpot.optimize(train);

    // Also test constructing directly from PotentialWrapper::from_rgpot.
    gpr::GaussianProcessRegression gp_wrapped;
    gp_wrapped.initialize(quietGpParameters(1e-8), cfg);
    gp_wrapped.setSurfacePriorMean(
        gpr::priors::PriorMean::potential(
            pot::PotentialWrapper::from_rgpot(lj_pot), cfg)
            .get());
    gp_wrapped.optimize(train);

    // Cheap prior evaluations must never increment the expensive oracle
    // counter.
    EXPECT_EQ(pot::oracleEvaluations(), 0L);
    EXPECT_EQ(pot::priorEvaluations(), 12L);

    const std::vector<double> test_distances = {0.94, 1.05, 1.12, 1.28, 1.38};
    double sq_err_no_prior = 0.0;
    double sq_err_rgpot = 0.0;
    double sq_grad_no_prior = 0.0;
    double sq_grad_rgpot = 0.0;
    for (double dist: test_distances) {
        Eigen::VectorXd r = Eigen::VectorXd::Zero(6);
        r[3] = dist;
        double e_true = 0.0;
        Eigen::VectorXd g_true;
        evaluate_true(r, e_true, g_true);

        gpr::Observation q0;
        q0.R = r.transpose();
        gp_no_prior.calculatePotentialDispatched(q0);

        gpr::Observation q1;
        q1.R = r.transpose();
        gp_rgpot.calculatePotentialDispatched(q1);

        gpr::Observation q2;
        q2.R = r.transpose();
        gp_wrapped.calculatePotentialDispatched(q2);

        EXPECT_NEAR(q1.E(0, 0), q2.E(0, 0), 1e-12);
        EXPECT_LE((q1.G - q2.G).cwiseAbs().maxCoeff(), 1e-12);

        sq_err_no_prior += (q0.E(0, 0) - e_true) * (q0.E(0, 0) - e_true);
        sq_err_rgpot += (q1.E(0, 0) - e_true) * (q1.E(0, 0) - e_true);
        sq_grad_no_prior += (q0.G.row(0).transpose() - g_true).squaredNorm();
        sq_grad_rgpot += (q1.G.row(0).transpose() - g_true).squaredNorm();
    }

    EXPECT_LT(sq_err_rgpot, 0.1 * sq_err_no_prior);
    EXPECT_LT(sq_grad_rgpot, 0.1 * sq_grad_no_prior);
    EXPECT_EQ(pot::oracleEvaluations(), 0L);
    EXPECT_EQ(pot::priorEvaluations(), 22L);

    // Verify GP + rgpot prior Hessian-vector product against central FD and
    // scale linearity.
    gpr::Coord query_coord(1, 6);
    query_coord << 0.0, 0.0, 0.0, 1.12, 0.05, -0.03;
    const Eigen::VectorXd base_dir =
        (Eigen::VectorXd(6) << -0.3, 0.2, -0.1, 0.3, -0.2, 0.1).finished();
    Eigen::VectorXd hvp_unit;
    ASSERT_TRUE(gp_rgpot.calculateMeanHessianVectorDispatched(
        query_coord, base_dir, hvp_unit));
    const auto prepared_hvp = gp_rgpot.prepareMeanHessian(query_coord);
    Eigen::VectorXd hvp_prepared;
    ASSERT_TRUE(prepared_hvp(base_dir, hvp_prepared));
    for (Eigen::Index d = 0; d < 6; ++d) {
        EXPECT_NEAR(hvp_prepared[d], hvp_unit[d], 1e-12);
    }

    const double nrm = base_dir.norm();
    const Eigen::VectorXd unit_dir = base_dir / nrm;
    const double h = derivativeStep(query_coord.cwiseAbs().maxCoeff());
    const auto fd_hvp = [&](double step) -> Eigen::VectorXd {
        gpr::Observation qp;
        gpr::Observation qm;
        qp.R = query_coord + step * unit_dir.transpose();
        qm.R = query_coord - step * unit_dir.transpose();
        gp_rgpot.calculatePotentialDispatched(qp);
        gp_rgpot.calculatePotentialDispatched(qm);
        return nrm * (qp.G.row(0).transpose() - qm.G.row(0).transpose()) /
               (2.0 * step);
    };
    const Eigen::VectorXd fine = fd_hvp(h);
    const Eigen::VectorXd coarse = fd_hvp(2.0 * h);
    for (Eigen::Index d = 0; d < 6; ++d) {
        EXPECT_NEAR(hvp_unit[d], fine[d],
                    derivativeTolerance(fine[d], coarse[d]));
    }

    // Scale linearity across small and large direction norms (no unnormalized
    // step bug).
    for (double scale: {1e-5, 1e3}) {
        Eigen::VectorXd hvp_scaled;
        ASSERT_TRUE(gp_rgpot.calculateMeanHessianVectorDispatched(
            query_coord, scale * base_dir, hvp_scaled));
        for (Eigen::Index d = 0; d < 6; ++d) {
            EXPECT_NEAR(hvp_scaled[d], scale * hvp_unit[d],
                        1e-10 * std::abs(scale) *
                            std::max(1.0, hvp_unit.cwiseAbs().maxCoeff()));
        }
    }
    EXPECT_EQ(pot::oracleEvaluations(), 0L);
    EXPECT_EQ(pot::priorEvaluations(), 34L);
}

TEST(SurfacePriorMean, CanonicalRgpotMorseAndZblSupportFrozenAtomFrames)
{
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 6);
    cfg.positions << 0.0, 0.0, 0.0, 1.35, 0.0, 0.0;
    cfg.is_frozen.resize(1, 2);
    cfg.is_frozen << MOVING_ATOM, FROZEN_ATOM;
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs << 6, 8;
    cfg.id.resize(1, 2);
    cfg.id << 0, 1;
    cfg.type.resize(1, 2);
    cfg.type << 0, 1;
    cfg.atoms_mov.positions = cfg.positions.leftCols(3);
    cfg.atoms_mov.type.resize(1, 1);
    cfg.atoms_mov.type << 0;
    cfg.atoms_froz_active.positions = cfg.positions.rightCols(3);
    cfg.atoms_froz_active.type.resize(1, 1);
    cfg.atoms_froz_active.type << 1;
    cfg.atoms_froz_inactive.type.resize(1, 0);
    cfg.atoms_froz_inactive.positions.resize(1, 0);
    cfg.pairtype.resize(2, 2);
    cfg.pairtype << 0, 0, 0, 0;
    cfg.n_pt = 1;

    for (const char* backend: {"morse", "zbl"}) {
        const auto surface = gpr::priors::PriorMean::rgpot(backend, cfg, 0.75);
        ASSERT_TRUE(surface);
        ASSERT_TRUE(surface.get()->active());

        const Eigen::VectorXd x =
            (Eigen::VectorXd(3) << 0.08, -0.04, 0.02).finished();
        double e = 0.0;
        Eigen::VectorXd g;
        surface.get()->evaluate(x, e, g);
        EXPECT_TRUE(std::isfinite(e));
        ASSERT_EQ(g.size(), 3);
        EXPECT_TRUE(g.allFinite());

        const double h = derivativeStep(x.cwiseAbs().maxCoeff());
        for (int axis = 0; axis < 3; ++axis) {
            const auto fd = [&](double step) {
                Eigen::VectorXd xp = x;
                Eigen::VectorXd xm = x;
                xp[axis] += step;
                xm[axis] -= step;
                double ep = 0.0;
                double em = 0.0;
                Eigen::VectorXd gp;
                Eigen::VectorXd gm;
                surface.get()->evaluate(xp, ep, gp);
                surface.get()->evaluate(xm, em, gm);
                return (ep - em) / (2.0 * step);
            };
            const double fine = fd(h);
            const double coarse = fd(2.0 * h);
            EXPECT_NEAR(g[axis], fine, derivativeTolerance(fine, coarse))
                << "backend=" << backend << " axis=" << axis;
        }
    }
    EXPECT_EQ(pot::oracleEvaluations(), 0L);
    EXPECT_EQ(pot::priorEvaluations(), 60L);
}

TEST(SurfacePriorMean, PinsExactEvaluationAndOracleCallCounts)
{
    pot::resetOracleEvaluations();
    long surface_calls = 0;
    auto counted = gpr::priors::PriorMean::custom(
        [&](const Eigen::Ref<const Eigen::VectorXd>& pos, double& e,
            Eigen::VectorXd& g) {
            ++surface_calls;
            e = 0.5 * pos.squaredNorm();
            g = pos;
        });

    gpr::Coord train_r(3, 6);
    train_r.setOnes();
    Eigen::VectorXd targets = Eigen::VectorXd::Zero(3 + 3 * 6);
    counted.get()->subtractFromTargets(train_r, 3, targets);
    EXPECT_EQ(surface_calls, 3L);

    surface_calls = 0;
    gpr::Observation obs;
    obs.R = Eigen::MatrixXd::Ones(2, 6);
    obs.E = Eigen::MatrixXd::Zero(2, 1);
    obs.G = Eigen::MatrixXd::Zero(2, 6);
    counted.get()->addToObservation(obs);
    EXPECT_EQ(surface_calls, 2L);

    surface_calls = 0;
    const Eigen::VectorXd x = Eigen::VectorXd::Ones(6);
    const Eigen::VectorXd zero_dir = Eigen::VectorXd::Zero(6);
    (void)counted.get()->hessianVector(x, zero_dir);
    EXPECT_EQ(surface_calls, 0L);

    const Eigen::VectorXd unit_dir = Eigen::VectorXd::Unit(6, 0);
    (void)counted.get()->hessianVector(x, unit_dir);
    EXPECT_EQ(surface_calls, 2L);
    EXPECT_EQ(pot::oracleEvaluations(), 0L);
    EXPECT_EQ(pot::priorEvaluations(), 0L);
}
