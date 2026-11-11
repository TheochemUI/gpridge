// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// A force-quiet climbing image of index 2. Develop's gpNEB and
// runOCINEBRefined report converged. The shared gate refuses it.
#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <string>

#include "../../../data_types/EigenHelpers.h"
#include "../../../gpr/ParameterDefaults.h"
#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/OCINEBController.h"
#include "../../../gpr/neb/VibrationalIndexGate.h"

namespace {

struct Surface {
    Eigen::VectorXd reference;
    Eigen::MatrixXd vibrational;
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);

    Surface()
    {
        reference.resize(9);
        reference << 0.0, 0.0, 0.0, 1.2, 0.1, 0.0, 0.2, 1.1, 0.05;
        vibrational = gpr::optim::vibrationalComplement(reference, masses);
    }

    Eigen::VectorXd position(double q0, double q1) const
    {
        Eigen::VectorXd q = Eigen::VectorXd::Zero(vibrational.cols());
        q(0) = q0;
        q(1) = q1;
        return reference + vibrational * q;
    }

    std::pair<double, Eigen::VectorXd> evaluate(const Eigen::VectorXd& x) const
    {
        const Eigen::VectorXd q = vibrational.transpose() * (x - reference);
        const double q0 = q(0);
        const double q1 = q(1);
        const double q2 = q.size() > 2 ? q(2) : 0.0;
        Eigen::VectorXd gq = Eigen::VectorXd::Zero(q.size());
        // (q0^2 - 1)^2 has a barrier at q0 = 0. q1 is a second negative mode
        // on the plane q1 = 0, which the band never leaves.
        gq(0) = 4.0 * q0 * q0 * q0 - 4.0 * q0;
        gq(1) = -0.4 * q1 + 2.0 * q1 * q1 * q1;
        if (gq.size() > 2) gq(2) = q2;
        const double energy = std::pow(q0 * q0 - 1.0, 2) - 0.2 * q1 * q1 +
                              0.5 * std::pow(q1, 4) + 0.5 * q2 * q2;
        return {energy, vibrational * gq};
    }
};

gpr::AtomsConfiguration atomsFor(const Eigen::VectorXd& positions)
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = static_cast<gpr::Index_t>(positions.size() / 3);
    cfg.positions.resize(1, positions.size());
    cfg.positions.row(0) = positions.transpose();
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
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
    cfg.atomic_masses = Eigen::VectorXd::Ones(n_atoms);
    return cfg;
}

gpr::InputParameters parameters()
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-5;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-6;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 8;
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

gpr::neb::GPNEBConfig bandConfig(const Surface& surface)
{
    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::GP_OIE;
    config.use_idpp = false;
    config.sidpp_geodesic = false;
    config.verbose = false;
    config.climbing_image = true;
    config.climbing_image_converged_only = true;
    config.conv_tol = 0.05;
    config.max_outer_iter = 1;
    config.spring_constant = 0.1;
    config.lbfgs_max_move = 0.05;
    config.ci_stencil_step = 1e-3;
    const Eigen::VectorXd reactant = surface.position(-1.0, 0.0);
    const Eigen::VectorXd product = surface.position(1.0, 0.0);
    const Eigen::VectorXd saddle = surface.position(0.0, 0.0);
    config.has_initial_path = true;
    config.initial_path.resize(3, reactant.size());
    config.initial_path.row(0) = reactant.transpose();
    config.initial_path.row(1) = saddle.transpose();
    config.initial_path.row(2) = product.transpose();
    config.gp_setup = [reactant](gpr::InputParameters& params,
                                 gpr::AtomsConfiguration& atoms) {
        params = parameters();
        atoms = atomsFor(reactant);
    };
    return config;
}

void report(const char* label, const gpr::neb::GPNEBResult& result, int calls)
{
    std::cout << label << " converged=" << (result.converged ? 1 : 0)
              << " index_refused=" << (result.index_refused ? 1 : 0)
              << " index_checked=" << (result.index_checked ? 1 : 0)
              << " negative=" << result.index_negative
              << " unresolved=" << result.index_unresolved
              << " true_calls=" << result.index_gate_true_calls
              << " oracle_calls=" << calls << "\n";
}

}  // namespace

TEST(VibrationalIndexPath, GpNebRefusesAnIndexTwoClimbingImage)
{
    Surface surface;
    ASSERT_EQ(surface.vibrational.cols(), 3);
    int calls = 0;
    auto oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        return surface.evaluate(x);
    };
    const auto config = bandConfig(surface);
    const auto result = gpr::neb::gpNEB(oracle, surface.position(-1.0, 0.0),
                                        surface.position(1.0, 0.0), 1, config);
    report("gpNEB", result, calls);
    EXPECT_FALSE(result.converged);
    EXPECT_TRUE(result.index_refused);
    EXPECT_GE(result.index_negative, 2);
}

TEST(VibrationalIndexPath, OcinebRefusesAnIndexTwoClimbingImage)
{
    Surface surface;
    int calls = 0;
    auto oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        return surface.evaluate(x);
    };
    const auto config = bandConfig(surface);
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = config.gp_setup;
    gpr::neb::OCINEBConfig oci;
    oci.use_mmf = false;
    const auto result = gpr::neb::runOCINEBRefined(
        oracle, surface.position(-1.0, 0.0), surface.position(1.0, 0.0), 1,
        config, oci, session);
    report("OCINEB", result.neb_result, calls);
    EXPECT_FALSE(result.neb_result.converged);
    EXPECT_FALSE(result.dimer_converged);
    EXPECT_TRUE(result.neb_result.index_refused);
    EXPECT_GE(result.neb_result.index_negative, 2);
}
