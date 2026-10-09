// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file LooObjectiveBackendTest.cpp
 * @brief Leave-one-out MAP objective on the harmonic two-atom fixture.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <limits>

#include "../../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../../gpr/ml/GaussianProcessRegression.h"

namespace {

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
    params.max_iter.value = 1;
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

struct Fixture {
    gpr::GaussianProcessRegression gp;
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    Eigen::VectorXd y;
    gpr::TrainingKernelGeometry geom;
};

void buildFixture(Fixture& f, double sigma2)
{
    const auto cfg = makeTwoAtomGPConfig();
    f.gp.initialize(makeTwoAtomGPParams(), cfg);
    f.gp.setHyperparameterObjectiveMode(gpr::HyperparameterObjectiveMode::LOO);
    f.gp.setHssvdBackend(true);
    f.gp.setHssvdObjectiveContractions(true);
    f.gp.setHssvdDualLapackRrr(true);
    f.gp.setHssvdDualChopTolerance(1.0e-5);
    f.gp.setDisableOutputNormalization(true);
    f.gp.setJitterSigma2(0.0);
    f.gp.getLikGaussian().setSigma2(sigma2);

    // Three images of the linear path: reactant, product, t = 0.75.
    const Eigen::RowVectorXd reactant = cfg.positions.row(0);
    Eigen::RowVectorXd product = reactant;
    product(2) += 0.2;
    product(5) -= 0.2;
    gpr::Observation obs;
    obs.R.resize(3, 6);
    obs.E.resize(3, 1);
    obs.G.resize(3, 6);
    const double ts[3] = {0.0, 1.0, 0.75};
    for (int i = 0; i < 3; ++i) {
        const Eigen::RowVectorXd r = (1.0 - ts[i]) * reactant + ts[i] * product;
        obs.R.row(i) = r;
        obs.E(i, 0) = 0.5 * r.squaredNorm();
        obs.G.row(i) = r;
    }
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(obs.R, f.x, f.x_ind);
    aux_func.assembleVectorFromEnergyAndGradient(obs, f.y);
    ASSERT_TRUE(f.gp.prepareTrainingKernelGeometry(f.x, f.x_ind, f.geom));
}

}  // namespace

TEST(LooObjectiveBackend, Diagnostic)
{
    Fixture f;
    buildFixture(f, 6.66233e-05);
    auto eval = [&](const Eigen::VectorXd& w, Eigen::VectorXd* g) {
        double e = 0.0;
        Eigen::VectorXd grad;
        gpr::EnergyAndGradient eg(e, grad);
        f.gp.evaluateLeaveOneOutEnergyAndGradientFromGeometry(
            w, f.geom, f.x, f.x_ind, f.y, eg);
        if (g) *g = grad;
        return e;
    };
    const double thetas[3][2] = {{-0.5135846712344959, -3.993602992420567},
                                 {-0.6378560944483358, -9.527773460934268},
                                 {-0.6664462784883396, -9.470120140989073}};
    for (const auto& t: thetas) {
        Eigen::VectorXd w(2);
        w << t[0], t[1];
        Eigen::VectorXd g;
        const double e = eval(w, &g);
        std::fprintf(stderr, "theta=[%.17g %.17g] E=%.17g G=[%.17g %.17g]\n",
                     w(0), w(1), e, g(0), g(1));
        for (const double h: {1e-3, 1e-4, 1e-5, 1e-6, 1e-7}) {
            Eigen::VectorXd fd(2);
            for (int j = 0; j < 2; ++j) {
                Eigen::VectorXd p = w, m = w;
                p(j) += h;
                m(j) -= h;
                fd(j) = (eval(p, nullptr) - eval(m, nullptr)) / (2.0 * h);
            }
            std::fprintf(stderr, "   h=%.0e FD=[%.10g %.10g]\n", h, fd(0),
                         fd(1));
        }
        double emin = std::numeric_limits<double>::infinity(), emax = -emin;
        double gmin = emin, gmax = emax;
        for (int k = 0; k < 12; ++k) {
            Eigen::VectorXd p = w;
            p(0) += k * 1e-15;
            Eigen::VectorXd gk;
            const double ek = eval(p, &gk);
            emin = std::min(emin, ek);
            emax = std::max(emax, ek);
            gmin = std::min(gmin, gk.norm());
            gmax = std::max(gmax, gk.norm());
        }
        std::fprintf(stderr, "   noise: E in [%.17g, %.17g] |G| in [%.6g, %.6g]\n",
                     emin, emax, gmin, gmax);
    }
}
