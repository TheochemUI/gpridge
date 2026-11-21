// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../../data_types/EigenHelpers.h"
#include "../../../gpr/ParameterDefaults.h"
#include "../../../gpr/neb/GPNEB.h"

namespace {

gpr::InputParameters twoAtomParams()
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

gpr::AtomsConfiguration twoAtomConfig(double bond)
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.0, 0.0, bond;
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
    for (gpr::Index_t i = 0; i < n_atoms; ++i) {
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    }
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

gpr::neb::GPNEBConfig stringConfig()
{
    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::GP_STRING;
    config.n_atoms = 2;
    config.moving_atoms = {1, 1};
    config.use_idpp = false;
    config.use_resolution_dedup = false;
    config.string_refine_steps = 0;
    config.string_opt_steps = 1;
    config.verbose = false;
    config.max_outer_iter = 40;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        atoms = twoAtomConfig(3.5);
    };
    return config;
}

}  // namespace

TEST(GrowingFreezingString, DefaultModeStaysGpOie)
{
    const gpr::neb::GPNEBConfig config;
    EXPECT_EQ(config.mode, gpr::neb::NEBMode::GP_OIE);
    EXPECT_EQ(config.string_style, gpr::neb::StringStyle::Freezing);
}

TEST(GrowingFreezingString, MissingSetupNamesGpSetup)
{
    const Eigen::VectorXd initial =
        twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::GP_STRING;
    config.n_atoms = 2;
    const auto oracle = [](const Eigen::VectorXd& positions)
        -> std::pair<double, Eigen::VectorXd> {
        return {0.0, Eigen::VectorXd::Zero(positions.size())};
    };
    try {
        gpr::neb::gpNEB(oracle, initial, final_state, 3, config, nullptr);
        FAIL() << "a string without gp_setup must not run";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("gp_setup"),
                  std::string::npos);
    }
}

TEST(GrowingFreezingString, FreezingStoresOneRowPerNode)
{
    const Eigen::VectorXd initial =
        twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    std::vector<Eigen::VectorXd> calls;
    const auto oracle = [&](const Eigen::VectorXd& positions)
        -> std::pair<double, Eigen::VectorXd> {
        calls.push_back(positions);
        const Eigen::Vector3d separation =
            positions.tail<3>() - positions.head<3>();
        Eigen::VectorXd gradient(positions.size());
        gradient.head<3>() = -separation;
        gradient.tail<3>() = separation;
        return {0.5 * separation.squaredNorm(), gradient};
    };
    auto config = stringConfig();
    config.string_style = gpr::neb::StringStyle::Freezing;
    config.lbfgs_max_move = 0.05;
    config.string_coordinate_bound = 0.05;
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 4, config, nullptr);
    ASSERT_NE(result.path, nullptr);
    const int images = result.path->numImages();
    EXPECT_GE(images, 3);
    EXPECT_LE(images, 6);
    EXPECT_EQ(result.oracle_calls, images);
    EXPECT_EQ(result.oracle_calls_endpoints, 2);
    EXPECT_EQ(result.oracle_calls_outer, images - 2);
    EXPECT_EQ(static_cast<int>(calls.size()), images);
    EXPECT_EQ(result.path->image(0).positions, initial);
    EXPECT_EQ(result.path->image(images - 1).positions, final_state);
    for (int image = 0; image < images; ++image) {
        int matches = 0;
        for (const auto& call: calls) {
            if (call == result.path->image(image).positions) ++matches;
        }
        EXPECT_EQ(matches, 1) << "image " << image;
    }
}

TEST(GrowingFreezingString, GrowingReoptimizesWhileFreezingInserts)
{
    const Eigen::VectorXd initial =
        twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.4;
    const auto oracle = [](const Eigen::VectorXd& positions)
        -> std::pair<double, Eigen::VectorXd> {
        const Eigen::Vector3d separation =
            positions.tail<3>() - positions.head<3>();
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        gradient(0) = positions(0) - 1.0;
        gradient.head<3>() += -0.01 * separation;
        gradient.tail<3>() += 0.01 * separation;
        const double energy = 0.5 * std::pow(positions(0) - 1.0, 2) +
                              0.005 * separation.squaredNorm();
        return {energy, gradient};
    };
    auto config = stringConfig();
    config.max_outer_iter = 4;
    config.lbfgs_max_move = 0.05;
    config.string_coordinate_bound = 0.05;
    config.conv_tol = 1e-4;
    config.trust_radius = 2.0;
    config.string_style = gpr::neb::StringStyle::Growing;
    const auto growing =
        gpr::neb::gpNEB(oracle, initial, final_state, 8, config, nullptr);
    config.string_style = gpr::neb::StringStyle::Freezing;
    const auto freezing =
        gpr::neb::gpNEB(oracle, initial, final_state, 8, config, nullptr);
    ASSERT_NE(growing.path, nullptr);
    ASSERT_NE(freezing.path, nullptr);
    EXPECT_EQ(growing.oracle_calls, 6);
    EXPECT_EQ(freezing.oracle_calls, 6);
    EXPECT_EQ(growing.oracle_calls_endpoints, 2);
    EXPECT_EQ(freezing.oracle_calls_endpoints, 2);
    EXPECT_LT(growing.path->numImages(), freezing.path->numImages());
}

TEST(GrowingFreezingString, ResolutionFloorDoesNotPurchaseAStoredGeometry)
{
    const Eigen::VectorXd initial =
        twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    int calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& positions)
        -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        const Eigen::Vector3d separation =
            positions.tail<3>() - positions.head<3>();
        Eigen::VectorXd gradient(positions.size());
        gradient.head<3>() = -separation;
        gradient.tail<3>() = separation;
        return {0.5 * separation.squaredNorm(), gradient};
    };
    auto config = stringConfig();
    config.use_resolution_dedup = true;
    config.string_opt_steps = 4;
    config.string_coordinate_bound = 1.0;
    config.lbfgs_max_move = 1.0;
    config.max_outer_iter = 8;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.magnSigma2.value = 1.0;
        params.sigma2.value = 1.0;
        params.max_iter.value = 0;
        atoms = twoAtomConfig(3.5);
    };
    try {
        const auto result = gpr::neb::gpNEB(oracle, initial, final_state, 4,
                                            config, nullptr);
        ASSERT_NE(result.path, nullptr);
        EXPECT_EQ(result.oracle_calls, result.path->numImages());
        EXPECT_GE(calls, 2);
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("resolution floor"), std::string::npos)
            << message;
        EXPECT_EQ(calls, 2) << message;
    }
}
