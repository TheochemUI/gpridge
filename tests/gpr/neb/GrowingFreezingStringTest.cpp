// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../../data_types/EigenHelpers.h"
#include "../../../gpr/ParameterDefaults.h"
#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/VibrationalIndexGate.h"
#include "../../../gpr/optimization/StencilIndex.h"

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
    EXPECT_EQ(images, 6);
    EXPECT_EQ(result.oracle_calls_endpoints, 2);
    EXPECT_EQ(result.oracle_calls_initial, 4);
    EXPECT_EQ(result.oracle_calls, result.oracle_calls_endpoints +
                                       result.oracle_calls_initial +
                                       result.oracle_calls_outer);
    EXPECT_EQ(static_cast<int>(calls.size()), result.oracle_calls);
    EXPECT_EQ(result.path->image(0).positions, initial);
    EXPECT_EQ(result.path->image(images - 1).positions, final_state);
    for (int image = 0; image < images; ++image) {
        int matches = 0;
        for (const auto& call: calls) {
            if (call == result.path->image(image).positions) ++matches;
        }
        EXPECT_EQ(matches, 1) << "image " << image;
    }
    for (std::size_t i = 0; i < calls.size(); ++i) {
        for (std::size_t j = i + 1; j < calls.size(); ++j) {
            EXPECT_GT((calls[i] - calls[j]).squaredNorm(), 1e-12)
                << "a stored row was purchased twice";
        }
    }
}

TEST(GrowingFreezingString, GrowingSchedulesSeededNodesOutsideIn)
{
    const Eigen::VectorXd initial =
        twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.4;
    const auto make_oracle = [](std::vector<Eigen::VectorXd>& calls) {
        return [&calls](const Eigen::VectorXd& positions)
                   -> std::pair<double, Eigen::VectorXd> {
            calls.push_back(positions);
            const Eigen::Vector3d separation =
                positions.tail<3>() - positions.head<3>();
            Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
            gradient(0) = positions(0) - 1.0;
            gradient.head<3>() += -0.01 * separation;
            gradient.tail<3>() += 0.01 * separation;
            const double energy = 0.5 * std::pow(positions(0) - 1.0, 2) +
                                  0.005 * separation.squaredNorm();
            return std::make_pair(energy, gradient);
        };
    };
    auto config = stringConfig();
    config.max_outer_iter = 4;
    config.lbfgs_max_move = 0.05;
    config.string_coordinate_bound = 0.05;
    config.conv_tol = 1e-4;
    config.trust_radius = 2.0;
    config.string_style = gpr::neb::StringStyle::Growing;
    std::vector<Eigen::VectorXd> growing_calls;
    const auto growing = gpr::neb::gpNEB(make_oracle(growing_calls), initial,
                                         final_state, 8, config, nullptr);
    config.string_style = gpr::neb::StringStyle::Freezing;
    std::vector<Eigen::VectorXd> freezing_calls;
    const auto freezing = gpr::neb::gpNEB(make_oracle(freezing_calls), initial,
                                          final_state, 8, config, nullptr);
    ASSERT_NE(growing.path, nullptr);
    ASSERT_NE(freezing.path, nullptr);
    EXPECT_EQ(growing.path->numImages(), 10);
    EXPECT_EQ(freezing.path->numImages(), 10);
    EXPECT_EQ(growing.oracle_calls_endpoints, 2);
    EXPECT_EQ(freezing.oracle_calls_endpoints, 2);
    EXPECT_EQ(growing.oracle_calls_initial, 8);
    EXPECT_EQ(freezing.oracle_calls_initial, 8);
    EXPECT_EQ(growing.oracle_calls_outer, 4);
    EXPECT_EQ(freezing.oracle_calls_outer, 4);
    EXPECT_EQ(growing.oracle_calls, 14);
    EXPECT_EQ(freezing.oracle_calls, 14);
    // Both styles use the same fixed-count seed. Growing's outside-in
    // scheduler visits the right frontier after the left; freezing visits
    // the next left-side node.
    ASSERT_GE(growing_calls.size(), 12u);
    ASSERT_GE(freezing_calls.size(), 12u);
    EXPECT_LT((growing_calls[11] - final_state).norm(),
              (growing_calls[11] - initial).norm());
    EXPECT_LT((freezing_calls[11] - initial).norm(),
              (freezing_calls[11] - final_state).norm());
    int moved = 0;
    for (int image = 1; image + 1 < growing.path->numImages(); ++image) {
        if (std::abs(growing.path->image(image).positions(0)) > 1e-4) ++moved;
    }
    EXPECT_GT(moved, 0);
}

TEST(GrowingFreezingString, ResolutionFloorDoesNotPurchaseAStoredGeometry)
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
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 4, config, nullptr);
    ASSERT_NE(result.path, nullptr);
    EXPECT_EQ(result.oracle_calls_endpoints, 2);
    EXPECT_EQ(result.oracle_calls, static_cast<int>(calls.size()));
    EXPECT_EQ(result.oracle_calls_initial, 4);
    for (std::size_t i = 0; i < calls.size(); ++i) {
        for (std::size_t j = i + 1; j < calls.size(); ++j) {
            EXPECT_GT((calls[i] - calls[j]).squaredNorm(), 1e-12)
                << "a stored row was purchased twice";
        }
    }
}

// Minima at atom1 = (0, 0, 1) and (1, 0, 1). The saddle is at
// (0.5, 0.1, 1), energy 0.0625, off the straight chord. The endpoints
// are not permutations of one geometry.
std::pair<double, Eigen::VectorXd> offChordOracle(const Eigen::VectorXd& p)
{
    const double x0 = p(0);
    const double y0 = p(1);
    const double z0 = p(2);
    const double x = p(3);
    const double y = p(4);
    const double z = p(5);
    const double v = y - 0.4 * x * (1.0 - x);
    const double energy = x * x * (x - 1.0) * (x - 1.0) + 5.0 * v * v +
                          2.0 * (z - 1.0) * (z - 1.0) +
                          2.0 * (x0 * x0 + y0 * y0 + z0 * z0);
    Eigen::VectorXd gradient(p.size());
    const double dv_dx = -0.4 + 0.8 * x;
    gradient(0) = 4.0 * x0;
    gradient(1) = 4.0 * y0;
    gradient(2) = 4.0 * z0;
    gradient(3) = 2.0 * x * (x - 1.0) * (2.0 * x - 1.0) + 10.0 * v * dv_dx;
    gradient(4) = 10.0 * v;
    gradient(5) = 4.0 * (z - 1.0);
    return {energy, gradient};
}

TEST(GrowingFreezingString, CertifiesOffChordSaddle)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    Eigen::VectorXd final_state(6);
    final_state << 0.0, 0.0, 0.0, 1.0, 0.0, 1.0;
    auto config = stringConfig();
    config.string_style = gpr::neb::StringStyle::Freezing;
    config.moving_atoms = {0, 1};
    config.conv_tol = 0.05;
    config.inner_conv_tol = 0.05;
    config.string_opt_steps = 4;
    config.string_refine_steps = 8;
    config.string_coordinate_bound = 0.2;
    config.lbfgs_max_move = 0.2;
    config.max_outer_iter = 80;
    config.trust_radius = 1.0;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.max_iter.value = 8;
        atoms = twoAtomConfig(1.0);
        atoms.is_frozen(0) = FROZEN_ATOM;
    };
    const auto result = gpr::neb::gpNEB(offChordOracle, initial, final_state, 4,
                                        config, nullptr);
    ASSERT_NE(result.path, nullptr);
    EXPECT_TRUE(result.converged)
        << result.oracle_calls << " calls, barrier " << result.barrier_energy
        << ", force " << result.returned_true_force << ", image "
        << result.max_energy_image << " at "
        << result.path->image(result.max_energy_image).positions.transpose()
        << " g "
        << result.path->image(result.max_energy_image).gradient.transpose();
    EXPECT_LE(result.returned_true_force, config.conv_tol);
    EXPECT_NEAR(result.barrier_energy, 0.0625, 0.02);
    const int saddle = result.max_energy_image;
    ASSERT_GT(saddle, 0);
    ASSERT_LT(saddle, result.path->numImages() - 1);
    EXPECT_GT(result.path->image(saddle).positions(4), 0.02);
}

TEST(GrowingFreezingString, IgnoresFrozenAtomGradientWhenCertifying)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    Eigen::VectorXd final_state(6);
    final_state << 0.0, 0.0, 0.0, 1.0, 0.0, 1.0;
    auto config = stringConfig();
    config.moving_atoms = {0, 1};
    config.conv_tol = 0.05;
    config.inner_conv_tol = 0.05;
    config.string_opt_steps = 4;
    config.string_refine_steps = 8;
    config.string_coordinate_bound = 0.2;
    config.lbfgs_max_move = 0.2;
    config.max_outer_iter = 80;
    config.trust_radius = 1.0;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.max_iter.value = 8;
        atoms = twoAtomConfig(1.0);
        atoms.is_frozen(0) = FROZEN_ATOM;
    };
    const auto oracle = [](const Eigen::VectorXd& positions) {
        auto sample = offChordOracle(positions);
        sample.second.head<3>() += Eigen::Vector3d(1.0, -2.0, 3.0);
        return sample;
    };
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 4, config, nullptr);
    ASSERT_NE(result.path, nullptr);
    EXPECT_TRUE(result.converged) << result.stop_diagnostic;
    EXPECT_LE(result.returned_true_force, config.conv_tol);
    const auto& gradient = result.path->image(result.max_energy_image).gradient;
    EXPECT_NEAR(gradient.head<3>().norm(), 0.0, 1e-12);
}

TEST(GrowingFreezingString, CertifiesStraightChordSaddleWithoutRefinement)
{
    Eigen::VectorXd initial = twoAtomConfig(1.0).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(3) = 1.0;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        const double x = positions(3);
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        gradient(3) = 2.0 * x * (x - 1.0) * (2.0 * x - 1.0);
        return std::make_pair(x * x * (x - 1.0) * (x - 1.0), gradient);
    };
    auto config = stringConfig();
    config.string_refine_steps = 0;
    config.max_outer_iter = 8;
    config.trust_radius = 2.0;
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
    ASSERT_NE(result.path, nullptr);
    EXPECT_TRUE(result.converged) << result.stop_diagnostic;
    EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::Converged);
    EXPECT_DOUBLE_EQ(result.returned_true_force, 0.0);
    EXPECT_NEAR(result.barrier_energy, 0.0625, 1e-12);
}

TEST(GrowingFreezingString, RefusesEnergyAbovePosteriorBound)
{
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    const auto oracle = [&](const Eigen::VectorXd& positions) {
        const double midpoint = 0.5 * (initial(5) + final_state(5));
        const double energy =
            std::abs(positions(5) - midpoint) < 1e-12 ? 100.0 : 0.0;
        return std::make_pair(energy, Eigen::VectorXd::Zero(positions.size()));
    };
    auto config = stringConfig();
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.magnSigma2.value = 1.0;
        params.sigma2.value = 1.0;
        params.max_iter.value = 0;
        atoms = twoAtomConfig(3.5);
    };
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::Refused);
    EXPECT_EQ(result.stop_diagnostic,
              "the true energy rose past the posterior bound");
    EXPECT_EQ(result.oracle_calls_initial, 1);
}

// Baker 01 HCN under Lennard-Jones. The labelled images pass C through N,
// and the linear chord reaches a pair distance of about 0.01 Angstrom.
// The contact domain must decline that geometry before it is stored, and
// the run must either certify or refuse with a bounded energy.
std::pair<double, Eigen::VectorXd> hcnLennardJones(
    const Eigen::VectorXd& positions)
{
    const double u0 = 1.0;
    const double psi = 1.0;
    const double cutoff = 15.0;
    const double a = std::pow(psi / cutoff, 6.0);
    const double shift = 4.0 * u0 * a * (a - 1.0);
    double energy = 0.0;
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
    const int n = static_cast<int>(positions.size() / 3);
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const Eigen::Vector3d delta =
                positions.segment<3>(3 * j) - positions.segment<3>(3 * i);
            const double r = delta.norm();
            if (!(r > 0.0) || r >= cutoff) continue;
            const double sr6 = std::pow(psi / r, 6.0);
            energy += 4.0 * u0 * sr6 * (sr6 - 1.0) - shift;
            const double dVdr =
                4.0 * u0 * ((-12.0) * sr6 * sr6 + 6.0 * sr6) / r;
            const Eigen::Vector3d g = dVdr * delta / r;
            gradient.segment<3>(3 * i) -= g;
            gradient.segment<3>(3 * j) += g;
        }
    }
    return {energy, gradient};
}

gpr::AtomsConfiguration hcnAtoms(const Eigen::VectorXd& positions)
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 3;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions.row(0) = positions.transpose();
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1, 2;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs << 6, 7, 1;
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < n_atoms; ++i) {
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    }
    cfg.pairtype.resize(3, 3);
    cfg.pairtype.setConstant(0);
    cfg.n_pt = 1;
    return cfg;
}

TEST(GrowingFreezingString, HcnChordStaysBounded)
{
    Eigen::VectorXd initial(9);
    initial << 12.49734736216627162, 12.49892801474515913, 12.54059929828148512,
        12.50115413363106498, 12.50036504272228832, 11.38209979880783251,
        12.50149850420264563, 12.50069809648255514, 13.61514544631068446;
    Eigen::VectorXd final_state(9);
    final_state << 12.49494206619795555, 12.49785670506728863,
        11.39214805359651095, 12.50035942026926428, 12.50014698082104658,
        12.56730997938942451, 12.50469851353276418, 12.50198746806166916,
        13.57838651041406308;
    double highest = -std::numeric_limits<double>::infinity();
    const auto oracle = [&](const Eigen::VectorXd& positions)
        -> std::pair<double, Eigen::VectorXd> {
        const auto sample = hcnLennardJones(positions);
        highest = std::max(highest, sample.first);
        return sample;
    };
    auto config = stringConfig();
    config.n_atoms = 3;
    config.moving_atoms = {1, 1, 1};
    config.string_style = gpr::neb::StringStyle::Freezing;
    config.string_refine_steps = 0;
    config.max_outer_iter = 12;
    config.gp_setup = [&](gpr::InputParameters& params,
                          gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.max_iter.value = 4;
        atoms = hcnAtoms(initial);
    };
    const auto freezing =
        gpr::neb::gpNEB(oracle, initial, final_state, 7, config, nullptr);
    config.string_style = gpr::neb::StringStyle::Growing;
    const auto growing =
        gpr::neb::gpNEB(oracle, initial, final_state, 7, config, nullptr);
    for (const auto& result: {&freezing, &growing}) {
        EXPECT_TRUE(std::isfinite(highest));
        // The unguarded midpoint is about 1e24 eV. Fifty is above any
        // geometry the contact domain admits and below that clash.
        EXPECT_LT(highest, 50.0) << result->stop_diagnostic;
        if (result->converged) {
            EXPECT_LE(result->returned_true_force, config.conv_tol);
            continue;
        }
        EXPECT_EQ(result->stop_reason, gpr::neb::GPNEBStopReason::Refused)
            << result->oracle_calls << " calls, barrier "
            << result->barrier_energy << ", force "
            << result->returned_true_force;
        EXPECT_FALSE(result->stop_diagnostic.empty());
        EXPECT_FALSE(result->converged);
    }
}

// The coordinate bound is below the displacement that counts as a step, so
// every proposal is rejected without a contact or energy decline. The chain
// stops before the iteration budget. That stop is IterationBudget, and the
// diagnostic stays empty: it is set only for a refusal, which is the only
// stop gprn prints as Refusal.
TEST(GrowingFreezingString, StallBeforeBudgetIsNotARefusal)
{
    const Eigen::VectorXd initial =
        twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        gradient(4) = 1.0;
        return std::make_pair(0.0, gradient);
    };
    auto config = stringConfig();
    config.string_refine_steps = 0;
    config.string_opt_steps = 1;
    config.string_coordinate_bound = 1e-8;
    config.lbfgs_max_move = 1e-8;
    config.max_outer_iter = 4;
    config.conv_tol = 0.05;
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::IterationBudget);
    EXPECT_TRUE(result.stop_diagnostic.empty());
    EXPECT_LT(result.outer_iterations, config.max_outer_iter);
}

// Two interior nodes lie on a straight chord. The left gradient is parallel
// to that chord, so the perpendicular force is under the tolerance and the
// node would freeze. The right node steps off the chord and tilts the left
// tangent; the same gradient then has a perpendicular part above the
// tolerance. A stale neighbour force leaves the left node on its seed.
TEST(GrowingFreezingString, RefreshesNeighbourPerpAfterAMove)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    Eigen::VectorXd final_state(6);
    final_state << 0.0, 0.0, 0.0, 1.0, 0.0, 1.0;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        const double x = positions(3);
        const double y = positions(4);
        const double shift = x - 1.0 / 3.0;
        const double v = y - 0.4 * shift;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        gradient(3) = 0.2 - 0.4 * v;
        gradient(4) = v;
        const double energy = 0.2 * x + 0.5 * v * v;
        return std::make_pair(energy, gradient);
    };
    auto config = stringConfig();
    config.moving_atoms = {0, 1};
    config.string_style = gpr::neb::StringStyle::Freezing;
    config.string_refine_steps = 0;
    config.string_opt_steps = 1;
    config.string_coordinate_bound = 0.05;
    config.lbfgs_max_move = 0.05;
    config.conv_tol = 0.01;
    config.max_outer_iter = 4;
    config.trust_radius = 1.0;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.max_iter.value = 8;
        atoms = twoAtomConfig(1.0);
        atoms.is_frozen(0) = FROZEN_ATOM;
    };
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 2, config, nullptr);
    ASSERT_NE(result.path, nullptr);
    ASSERT_EQ(result.path->numImages(), 4);
    const double off =
        std::hypot(result.path->image(1).positions(3) - 1.0 / 3.0,
                   result.path->image(1).positions(4));
    EXPECT_GT(off, 1e-3) << result.path->image(1).positions.transpose();
}

// The freezing sweep visits the lower index first. That move rotates the
// tangent at the next node before mayFreeze runs on it in the same pass.
// The next node's seed force lies along the chord, so a stale value is
// under the tolerance and the node would be skipped. The budget is two
// steps, one per node, so a later pass cannot repair that skip.
TEST(GrowingFreezingString, LaterNodeInTheSameSweepSeesRefreshedPerp)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    Eigen::VectorXd final_state(6);
    final_state << 0.0, 0.0, 0.0, 1.0, 0.0, 1.0;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        const double x = positions(3);
        const double y = positions(4);
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        double energy = 0.0;
        if (x < 0.5) {
            energy = 0.05 + 0.4 * y;
            gradient(4) = 0.4;
        } else {
            energy = 0.02;
            gradient(3) = 0.8;
        }
        return std::make_pair(energy, gradient);
    };
    auto config = stringConfig();
    config.moving_atoms = {0, 1};
    config.string_style = gpr::neb::StringStyle::Freezing;
    config.string_refine_steps = 0;
    config.string_opt_steps = 1;
    config.string_coordinate_bound = 0.1;
    config.lbfgs_max_move = 0.1;
    config.conv_tol = 0.01;
    config.max_outer_iter = 2;
    config.trust_radius = 2.0;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.max_iter.value = 4;
        atoms = twoAtomConfig(1.0);
        atoms.is_frozen(0) = FROZEN_ATOM;
    };
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 2, config, nullptr);
    ASSERT_NE(result.path, nullptr) << result.stop_diagnostic;
    ASSERT_EQ(result.path->numImages(), 4);
    const Eigen::VectorXd& later = result.path->image(2).positions;
    const double off = std::hypot(later(3) - 2.0 / 3.0, later(4));
    EXPECT_GT(off, 1e-3) << later.transpose() << " iterations "
                         << result.outer_iterations << " "
                         << result.stop_diagnostic;
    EXPECT_LE(result.outer_iterations, 2);
}

double posteriorEnergyVariance(gpr::neb::ActiveLearningSession& session,
                               const Eigen::VectorXd& positions)
{
    gpr::Observation variance;
    variance.R.resize(1, positions.size());
    variance.R.row(0) = positions.transpose();
    session.gp.calculateVarianceDispatched(variance);
    EXPECT_EQ(variance.E.rows(), 1);
    EXPECT_GE(variance.E.cols(), 1);
    return variance.E(0, 0);
}

// Polish appends the trial row and refits before the result is published.
// The variance on that result has to be the posterior at the polished
// geometry. The value cached when the node was last measured is the
// pre-polish posterior.
TEST(GrowingFreezingString, PolishPublishesPostPolishVariance)
{
    const Eigen::VectorXd initial =
        twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(3) += 1.0;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        const double x = positions(3);
        const double shift = x - 0.35;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        gradient(3) = -4.0 * shift;
        return std::make_pair(0.2 - 2.0 * shift * shift, gradient);
    };
    auto config = stringConfig();
    config.string_refine_steps = 3;
    config.max_outer_iter = 0;
    config.conv_tol = 0.01;
    config.lbfgs_max_move = 0.15;
    config.trust_radius = 5.0;
    config.ucb_kappa = 1.0;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.magnSigma2.value = 1.0;
        params.max_iter.value = 2;
        atoms = twoAtomConfig(3.5);
    };
    gpr::neb::ActiveLearningSession session;
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, &session);
    ASSERT_NE(result.path, nullptr);
    ASSERT_EQ(result.path->numImages(), 3);
    EXPECT_GT(result.oracle_calls_outer, 0) << result.stop_diagnostic;
    const int highest = result.path->highestEnergyImageIndex();
    ASSERT_GT(highest, 0);
    ASSERT_LT(highest, result.path->numImages() - 1);
    const double published = result.path->image(highest).posterior_variance;
    const double fresh =
        posteriorEnergyVariance(session, result.path->image(highest).positions);
    EXPECT_NEAR(published, fresh, 1e-8 * std::max(1.0, std::abs(fresh)))
        << "published " << published << " fresh " << fresh;
}

// alignMolecularFrames puts the interpolated images in the reactant frame.
// The product node has to be that same aligned geometry. The raw product
// is a rigid motion away from it.
TEST(GrowingFreezingString, SeedsProductInTheAlignedFrame)
{
    Eigen::VectorXd reactant(9);
    reactant << 0.0, 0.0, 0.0, 4.0, 0.3, 0.2, -0.6, 3.6, 0.4;
    Eigen::VectorXd internal = reactant;
    internal(6) += 0.4;
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(0.8, Eigen::Vector3d(0.2, 0.5, 0.8).normalized())
            .toRotationMatrix();
    const Eigen::Vector3d translation(2.5, -1.5, 1.2);
    Eigen::VectorXd raw(internal.size());
    for (int atom = 0; atom < 3; ++atom) {
        raw.segment<3>(3 * atom) =
            rotation * internal.segment<3>(3 * atom) + translation;
    }
    gpr::neb::NEBPath probe(reactant, raw, 1);
    probe.setMolecularRigidMotion(true);
    const Eigen::VectorXd aligned = probe.alignMolecularGeometry(reactant, raw);
    ASSERT_GT((aligned - raw).norm(), 1.0);

    const auto oracle = [](const Eigen::VectorXd& positions) {
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    auto config = stringConfig();
    config.n_atoms = 3;
    config.moving_atoms = {1, 1, 1};
    config.remove_molecular_rigid_motion = true;
    config.string_refine_steps = 0;
    config.max_outer_iter = 0;
    config.trust_radius = 5.0;
    config.gp_setup = [&](gpr::InputParameters& params,
                          gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.max_iter.value = 1;
        atoms = hcnAtoms(reactant);
        atoms.atomicNrs.setConstant(1);
    };
    const auto result =
        gpr::neb::gpNEB(oracle, reactant, raw, 2, config, nullptr);
    ASSERT_NE(result.path, nullptr) << result.stop_diagnostic;
    const int last = result.path->numImages() - 1;
    ASSERT_EQ(last, 3);
    EXPECT_LT((result.path->image(last).positions - aligned).norm(), 1e-8)
        << result.path->image(last).positions.transpose();
    const Eigen::VectorXd chord =
        result.path->image(last).positions - result.path->image(0).positions;
    const Eigen::VectorXd expected_mid =
        result.path->image(0).positions + chord / 3.0;
    EXPECT_LT((result.path->image(1).positions - expected_mid).norm(), 1e-8);
}

// The posterior energy bound is the range of energies already on the
// string, not only the two endpoints. An interior admitted earlier on the
// chord has to widen that range before the next image is judged.
TEST(GrowingFreezingString, SeedBoundIncludesAdmittedInteriors)
{
    const Eigen::VectorXd initial =
        twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(3) += 3.0;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        const double x = positions(3);
        const double u = 3.0 * x - x * x;
        const double v = -0.15 + 0.45 * x;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        gradient(3) = (3.0 - 2.0 * x) * v + u * 0.45;
        return std::make_pair(u * v, gradient);
    };
    auto config = stringConfig();
    config.string_refine_steps = 0;
    config.max_outer_iter = 0;
    config.trust_radius = 10.0;
    config.ucb_kappa = 1.0;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.magnSigma2.value = 1.0;
        params.sigma2.value = 1.0;
        params.max_iter.value = 0;
        atoms = twoAtomConfig(3.5);
    };
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 2, config, nullptr);
    ASSERT_NE(result.path, nullptr);
    EXPECT_EQ(result.path->numImages(), 4) << result.stop_diagnostic;
    EXPECT_NE(result.stop_reason, gpr::neb::GPNEBStopReason::Refused)
        << result.stop_diagnostic;
    EXPECT_NEAR(result.path->image(2).energy, 1.5, 1e-8);
}

// The step length follows the downhill force, which on a falling chord is
// the full true force. The explanation page used to shorten that step when
// the perpendicular part alone was under the tolerance.
TEST(GrowingFreezingString, ExplanationMatchesTheDownhillStep)
{
    std::ifstream page("docs/orgmode/explanation/gp_string.org");
    ASSERT_TRUE(page) << "docs/orgmode/explanation/gp_string.org";
    std::string line;
    int number = 0;
    std::string window;
    while (std::getline(page, line)) {
        ++number;
        if (number >= 100 && number <= 120) window += line + '\n';
    }
    EXPECT_EQ(window.find("perpendicular part"), std::string::npos) << window;
    EXPECT_NE(window.find("downhill force being followed"), std::string::npos)
        << window;
}

// Purchasing a seed image suspends resolution deduplication while the floor
// does not separate. A throw from that purchase has to put the flag back.
TEST(GrowingFreezingString, RestoresResolutionDedupIfSeedingThrows)
{
    const Eigen::VectorXd initial =
        twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    gpr::neb::ActiveLearningSession session;
    int calls = 0;
    bool saw_dedup_off = false;
    const auto oracle = [&](const Eigen::VectorXd& positions)
        -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        if (calls == 3) {
            saw_dedup_off = !session.resolution_dedup_enabled_;
            throw std::runtime_error("seed failed");
        }
        return {0.0, Eigen::VectorXd::Zero(positions.size())};
    };
    auto config = stringConfig();
    config.use_resolution_dedup = true;
    config.string_refine_steps = 0;
    config.max_outer_iter = 0;
    config.trust_radius = 5.0;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.magnSigma2.value = 0.0;
        params.max_iter.value = 0;
        atoms = twoAtomConfig(3.5);
    };
    try {
        gpr::neb::gpNEB(oracle, initial, final_state, 2, config, &session);
        FAIL() << "the seed purchase must throw";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("seed failed"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_TRUE(saw_dedup_off);
    EXPECT_TRUE(session.resolution_dedup_enabled_);
}

// Equal endpoint energies collapse the amplitude, so the resolution floor
// no longer separates. Dedup is on, as it is by default. The interior is
// above the posterior bound and has to be stored as a declined row. With
// the screen still on, that store throws instead of refusing the search.
TEST(GrowingFreezingString, CollapsedDeclineEndsRefused)
{
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    const auto oracle = [&](const Eigen::VectorXd& positions) {
        const double midpoint = 0.5 * (initial(5) + final_state(5));
        const double energy =
            std::abs(positions(5) - midpoint) < 1e-12 ? 100.0 : 0.0;
        return std::make_pair(energy, Eigen::VectorXd::Zero(positions.size()));
    };
    auto config = stringConfig();
    config.use_resolution_dedup = true;
    config.string_refine_steps = 0;
    config.max_outer_iter = 0;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.magnSigma2.value = 1.0;
        params.sigma2.value = 1e-8;
        params.max_iter.value = 20;
        atoms = twoAtomConfig(3.5);
    };
    try {
        const auto result =
            gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
        EXPECT_FALSE(result.converged);
        EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::Refused)
            << result.stop_diagnostic;
        EXPECT_EQ(result.stop_diagnostic,
                  "the true energy rose past the posterior bound");
    } catch (const std::runtime_error& error) {
        FAIL() << error.what();
    }
}

namespace {

// The library amplitude is 0. Equal endpoint energies collapse the fit, so
// the resolution floor does not separate and the configured amplitude does
// not state a band either. The posterior at the chord still has to decline
// a spike. A zero-force spike must not be published as Converged.
TEST(GrowingFreezingString, DefaultAmplitudeDeclinesEnergySpike)
{
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    const auto oracle = [&](const Eigen::VectorXd& positions) {
        const double midpoint = 0.5 * (initial(5) + final_state(5));
        const double energy =
            std::abs(positions(5) - midpoint) < 1e-12 ? 100.0 : 0.0;
        return std::make_pair(energy, Eigen::VectorXd::Zero(positions.size()));
    };
    auto config = stringConfig();
    config.use_resolution_dedup = true;
    config.string_refine_steps = 0;
    config.max_outer_iter = 0;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.sigma2.value = 1e-8;
        params.max_iter.value = 20;
        atoms = twoAtomConfig(3.5);
    };
    try {
        const auto result =
            gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
        EXPECT_FALSE(result.converged);
        EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::Refused)
            << result.stop_diagnostic;
        EXPECT_EQ(result.stop_diagnostic,
                  "the true energy rose past the posterior bound");
    } catch (const std::exception& error) {
        FAIL() << error.what();
    }
}

// One frozen atom outside the band, a periodic cell, and a pure slide of
// the two moving atoms. The tangent stays the slide. It must not be erased.
TEST(GrowingFreezingString, FrozenAtomKeepsPeriodicSlide)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    Eigen::VectorXd final_state = initial;
    final_state(0) += 1.0;
    final_state(3) += 1.0;
    auto config = stringConfig();
    config.cell = {20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0};
    config.frozen_positions.resize(3);
    config.frozen_positions << 10.0, 10.0, 10.0;
    config.frozen_atomic_numbers = {1};
    config.atomic_numbers = {1, 1};
    config.remove_molecular_rigid_motion = false;
    config.trust_ratio_at_limit = 0.0;
    config.trust_radius = 20.0;
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    int calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& positions) {
        ++calls;
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    try {
        const auto result =
            gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
        ASSERT_NE(result.path, nullptr) << result.stop_diagnostic;
        EXPECT_GT(calls, 0);
        const Eigen::VectorXd slide =
            result.path->image(result.path->numImages() - 1).positions -
            result.path->image(0).positions;
        EXPECT_GT(slide.norm(), 0.5) << slide.transpose();
    } catch (const std::exception& error) {
        FAIL() << error.what();
    }
}

// The interpolated image puts a moving atom on the frozen atom while the
// moving pair stays far apart. The contact floor has to decline that image.
TEST(GrowingFreezingString, FrozenAtomContactIsDeclined)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 4.0, 0.0, 0.0;
    Eigen::VectorXd final_state(6);
    final_state << 0.0, 4.0, 0.0, 4.0, 0.0, 0.0;
    const Eigen::Vector3d frozen(0.0, 2.0, 0.0);
    auto config = stringConfig();
    config.atomic_numbers = {1, 1};
    config.frozen_atomic_numbers = {1};
    config.frozen_positions.resize(3);
    config.frozen_positions << frozen(0), frozen(1), frozen(2);
    config.trust_ratio_at_limit = 0.4;
    config.trust_radius = 20.0;
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
    ASSERT_NE(result.path, nullptr) << result.stop_diagnostic;
    for (int image = 0; image < result.path->numImages(); ++image) {
        const Eigen::Vector3d atom =
            result.path->image(image).positions.head<3>();
        EXPECT_GT((atom - frozen).norm(), 0.2)
            << "image " << image << " sits on the frozen atom";
    }
}

// n_atoms == 0 is unset. GP-OIE leaves the contact floor off, so a chord
// that passes through itself is still purchased.
TEST(GrowingFreezingString, UnsetAtomCountLeavesContactFloorOff)
{
    // Not a rigid motion, and the midpoint is closer than the endpoint
    // floor GP-OIE would build. n_atoms == 0 must leave that floor off.
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 2.0, 0.2, 0.0;
    Eigen::VectorXd final_state(6);
    final_state << 0.0, 0.0, 0.0, -1.5, 0.2, 0.0;
    auto config = stringConfig();
    config.n_atoms = 0;
    config.trust_ratio_at_limit = 0.4;
    config.trust_radius = 20.0;
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.remove_molecular_rigid_motion = false;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
    ASSERT_NE(result.path, nullptr) << result.stop_diagnostic;
    ASSERT_EQ(result.path->numImages(), 3) << result.stop_diagnostic;
    const Eigen::Vector3d separation =
        result.path->image(1).positions.tail<3>() -
        result.path->image(1).positions.head<3>();
    EXPECT_LT(separation.norm(), 0.45) << separation.transpose();
}

// Atomic numbers that do not resolve still take GP-OIE's scalar endpoint
// bound. The same crossing is declined.
TEST(GrowingFreezingString, ScalarEndpointBoundWithoutAtomicNumbers)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 2.0, 0.2, 0.0;
    Eigen::VectorXd final_state(6);
    final_state << 0.0, 0.0, 0.0, -1.5, 0.2, 0.0;
    auto config = stringConfig();
    // n_atoms does not match the session, so no atomic numbers resolve.
    // The scalar endpoint bound still has to decline the close approach.
    config.n_atoms = 4;
    config.atomic_numbers.clear();
    config.trust_ratio_at_limit = 0.4;
    config.trust_radius = 20.0;
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.remove_molecular_rigid_motion = false;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        atoms = twoAtomConfig(3.5);
    };
    const auto oracle = [](const Eigen::VectorXd& positions) {
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    try {
        const auto result =
            gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
        ASSERT_NE(result.path, nullptr) << result.stop_diagnostic;
        if (result.path->numImages() < 3) return;
        const Eigen::Vector3d separation =
            result.path->image(1).positions.tail<3>() -
            result.path->image(1).positions.head<3>();
        EXPECT_GT(separation.norm(), 0.5) << separation.transpose();
    } catch (const std::exception& error) {
        FAIL() << error.what();
    }
}

// A training policy that declines the oracle is honored. The call is not
// made, and the refusal names the policy.
TEST(GrowingFreezingString, TrainingPolicyDeclineSkipsTheOracle)
{
    struct DeclineOracle : gpr::policy::TrainingPolicy {
        bool should_call_oracle(const gpr::policy::SearchState&) const override
        {
            return false;
        }
    };
    DeclineOracle policy;
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    int calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& positions) {
        ++calls;
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    auto config = stringConfig();
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.training_policy = &policy;
    try {
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
        FAIL() << "the policy decline must stop the search";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("training policy"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_EQ(calls, 0);
}

// A policy that admits no row is honored. The oracle still runs, and the
// measured geometry does not become a training row.
TEST(GrowingFreezingString, TrainingPolicyDeclineSkipsTheRow)
{
    struct DeclineRows : gpr::policy::TrainingPolicy {
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>&,
            const std::vector<Eigen::VectorXd>&) const override
        {
            return {};
        }
    };
    DeclineRows policy;
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    gpr::neb::ActiveLearningSession session;
    int calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& positions) {
        ++calls;
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    auto config = stringConfig();
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.training_policy = &policy;
    try {
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, &session);
    } catch (const std::runtime_error&) {
    }
    EXPECT_GT(calls, 0);
    EXPECT_EQ(session.training_obs.R.rows(), 0);
}

// A non-empty symmetry permutation is rejected for the string, with the
// same error the band raises for a mode that does not train it.
TEST(GrowingFreezingString, SymmetryPermutationIsRejected)
{
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    int calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& positions) {
        ++calls;
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    auto config = stringConfig();
    config.symmetry_permutation = {1, 0};
    config.max_outer_iter = 0;
    try {
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
        FAIL() << "a symmetry permutation must be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what())
                      .find("needs a session and mode GP_OIE or GP_AIE"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_EQ(calls, 0);
}

// A resumed search on a fitted session keeps the length scale. A cold
// start would re-derive it from the new row.
TEST(GrowingFreezingString, WarmResumeDoesNotReseedLength)
{
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    gpr::neb::ActiveLearningSession session;
    auto config = stringConfig();
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.trust_ratio_at_limit = 0.0;
    config.trust_radius = 20.0;
    config.theta_shift_skip_tol = 1.0e6;
    config.theta_shift_skip_auto = false;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.magnSigma2.value = 1.0;
        params.max_iter.value = 1;
        atoms = twoAtomConfig(3.5);
    };
    const auto oracle = [](const Eigen::VectorXd& positions) {
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    const auto first =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, &session);
    ASSERT_NE(first.path, nullptr);
    ASSERT_TRUE(session.gp.hasBeenOptimized());
    auto& length = session.gp.getSexpAtCovarianceFunction().getLengthScaleRef();
    ASSERT_GT(length.size(), 0);
    length.setConstant(9.0);
    session.gp.setFitTolerancesForTesting(1.0e6, 1.0e6);

    const int images = first.path->numImages();
    Eigen::MatrixXd path(images + 1, initial.size());
    for (int image = 0; image < images; ++image) {
        path.row(image) = first.path->image(image).positions.transpose();
    }
    Eigen::VectorXd extra = first.path->image(1).positions;
    extra(3) += 5.0;
    path.row(images) = extra.transpose();
    config.has_initial_path = true;
    config.initial_path = path;
    const auto second =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, &session);
    ASSERT_NE(second.path, nullptr) << second.stop_diagnostic;
    const auto& after =
        session.gp.getSexpAtCovarianceFunction().getLengthScaleRef();
    ASSERT_EQ(after.size(), length.size());
    for (Eigen::Index i = 0; i < after.size(); ++i) {
        EXPECT_NEAR(after(i), 9.0, 1.0e-6) << "component " << i;
    }
}

// Resuming a fitted chain does not reseed, so the posterior bound still
// declines a step whose true energy leaves the band.
TEST(GrowingFreezingString, ResumeAppliesPosteriorBound)
{
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.4;
    gpr::neb::ActiveLearningSession session;
    auto config = stringConfig();
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.string_opt_steps = 1;
    config.string_coordinate_bound = 0.2;
    config.lbfgs_max_move = 0.2;
    config.trust_ratio_at_limit = 0.0;
    config.trust_radius = 20.0;
    config.conv_tol = 0.05;
    config.use_resolution_dedup = false;
    config.theta_shift_skip_tol = 1.0e6;
    config.theta_shift_skip_auto = false;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.magnSigma2.value = 1.0;
        params.sigma2.value = 1.0;
        params.max_iter.value = 0;
        atoms = twoAtomConfig(3.5);
    };
    const auto chain_oracle = [](const Eigen::VectorXd& positions) {
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        gradient(3) = 1.0;
        return std::make_pair(0.0, gradient);
    };
    const auto first = gpr::neb::gpNEB(chain_oracle, initial, final_state, 1,
                                       config, &session);
    ASSERT_NE(first.path, nullptr) << first.stop_diagnostic;
    ASSERT_TRUE(session.gp.hasBeenOptimized());
    session.gp.setFitTolerancesForTesting(1.0e6, 1.0e6);
    const int images = first.path->numImages();
    Eigen::MatrixXd path(images, initial.size());
    std::vector<Eigen::VectorXd> stored;
    for (int image = 0; image < images; ++image) {
        stored.push_back(first.path->image(image).positions);
        path.row(image) = stored.back().transpose();
    }
    config.has_initial_path = true;
    config.initial_path = path;
    config.max_outer_iter = 1;
    const auto oracle = [&](const Eigen::VectorXd& positions)
        -> std::pair<double, Eigen::VectorXd> {
        for (const Eigen::VectorXd& row: stored) {
            if ((positions - row).norm() < 1e-8) {
                Eigen::VectorXd gradient =
                    Eigen::VectorXd::Zero(positions.size());
                gradient(3) = 1.0;
                return std::make_pair(0.0, gradient);
            }
        }
        return std::make_pair(100.0, Eigen::VectorXd::Zero(positions.size()));
    };
    try {
        const auto result =
            gpr::neb::gpNEB(oracle, initial, final_state, 1, config, &session);
        EXPECT_FALSE(result.converged);
        EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::Refused)
            << result.stop_diagnostic;
        EXPECT_EQ(result.stop_diagnostic,
                  "the true energy rose past the posterior bound");
    } catch (const std::exception& error) {
        FAIL() << error.what();
    }
}

// The Cartesian midpoint of these endpoints is an index-2 stationary
// point. A force-quiet string certifies it, walks the extra negative
// mode, and asks the search to continue.
struct IndexTwoSurface {
    Eigen::VectorXd reference;
    Eigen::MatrixXd vibrational;
    Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);

    IndexTwoSurface()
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
        gq(0) = 4.0 * q0 * q0 * q0 - 4.0 * q0;
        gq(1) = -0.1 * q1 + 0.004 * q1 * q1 * q1;
        if (gq.size() > 2) gq(2) = q2;
        const double energy = std::pow(q0 * q0 - 1.0, 2) - 0.05 * q1 * q1 +
                              0.001 * std::pow(q1, 4) + 0.5 * q2 * q2;
        return {energy, vibrational * gq};
    }
};

// Two negative curvatures everywhere the escape is allowed to walk.
// Past that ball the oracle is non-finite, so the min-mode walk stops
// while the stencil is still higher order and the force is under the
// tolerance. The certificate then refuses instead of continuing.
struct HigherOrderWell {
    Eigen::VectorXd reference;
    Eigen::MatrixXd vibrational;

    HigherOrderWell()
    {
        reference.resize(9);
        reference << 0.0, 0.0, 0.0, 1.2, 0.1, 0.0, 0.2, 1.1, 0.05;
        vibrational = gpr::optim::vibrationalComplement(
            reference, Eigen::VectorXd::Ones(3));
    }

    Eigen::VectorXd position(double q0) const
    {
        Eigen::VectorXd q = Eigen::VectorXd::Zero(vibrational.cols());
        q(0) = q0;
        return reference + vibrational * q;
    }

    std::pair<double, Eigen::VectorXd> evaluate(const Eigen::VectorXd& x) const
    {
        const Eigen::VectorXd displacement = x - reference;
        if (displacement.norm() > 0.4) {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            return {nan, Eigen::VectorXd::Constant(x.size(), nan)};
        }
        const Eigen::VectorXd q = vibrational.transpose() * displacement;
        const double q0 = q(0);
        const double q1 = q(1);
        const double q2 = q.size() > 2 ? q(2) : 0.0;
        Eigen::VectorXd gq = Eigen::VectorXd::Zero(q.size());
        gq(0) = -0.02 * q0;
        gq(1) = -0.02 * q1;
        if (gq.size() > 2) gq(2) = q2;
        const double energy = -0.01 * (q0 * q0 + q1 * q1) + 0.5 * q2 * q2;
        return {energy, vibrational * gq};
    }
};

gpr::AtomsConfiguration threeAtomConfig(const Eigen::VectorXd& positions)
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms =
        static_cast<gpr::Index_t>(positions.size() / 3);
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

gpr::InputParameters indexSurfaceParams()
{
    gpr::InputParameters params = twoAtomParams();
    params.max_iter.value = 4;
    return params;
}

gpr::neb::GPNEBConfig indexStringConfig(const Eigen::VectorXd& reactant)
{
    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::GP_STRING;
    config.n_atoms = 3;
    config.moving_atoms = {1, 1, 1};
    config.use_idpp = false;
    config.use_resolution_dedup = false;
    config.string_refine_steps = 0;
    config.string_opt_steps = 1;
    config.string_coordinate_bound = 0.2;
    config.lbfgs_max_move = 0.2;
    config.trust_radius = 20.0;
    // The contact domain is not what these tests decide. A ratio outside
    // (0, 1) leaves it disarmed.
    config.trust_ratio_at_limit = 0.0;
    config.verbose = false;
    config.conv_tol = 0.05;
    config.ci_stencil_step = 1e-3;
    config.force_stop_certificate = true;
    config.gp_setup = [reactant](gpr::InputParameters& params,
                                 gpr::AtomsConfiguration& atoms) {
        params = indexSurfaceParams();
        atoms = threeAtomConfig(reactant);
    };
    return config;
}

struct CoutCapture {
    std::stringstream buffer;
    std::streambuf* previous = nullptr;
    CoutCapture()
    {
        previous = std::cout.rdbuf(buffer.rdbuf());
    }
    ~CoutCapture()
    {
        std::cout.rdbuf(previous);
        std::cout << buffer.str();
    }
    std::string text() const
    {
        return buffer.str();
    }
};

void expectStopMatchesConvergence(const gpr::neb::GPNEBResult& result)
{
    if (result.converged) {
        EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::Converged);
        EXPECT_FALSE(result.index_refused);
    } else {
        EXPECT_NE(result.stop_reason, gpr::neb::GPNEBStopReason::Converged)
            << static_cast<int>(result.stop_reason);
    }
    EXPECT_FALSE(result.index_continue);
}

}  // namespace

// A continue decision with outer iterations left resumes the string from
// the stepped chain. The resumed search does not meet the force tolerance,
// so the stop is the iteration budget and the index is not refused.
TEST(GrowingFreezingString, IndexContinueKeepsSearchingWhileBudgetRemains)
{
    gpr::neb::resetForceStopStencilCache();
    IndexTwoSurface surface;
    ASSERT_GE(surface.vibrational.cols(), 2);
    auto oracle = [&](const Eigen::VectorXd& x) { return surface.evaluate(x); };
    auto config = indexStringConfig(surface.position(-1.0, 0.0));
    config.max_outer_iter = 2;
    std::string log;
    gpr::neb::GPNEBResult result;
    {
        CoutCapture capture;
        result = gpr::neb::gpNEB(oracle, surface.position(-1.0, 0.0),
                                 surface.position(1.0, 0.0), 1, config);
        log = capture.text();
    }
    EXPECT_NE(log.find("the band resumes"), std::string::npos) << log;
    EXPECT_FALSE(result.index_refused);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::IterationBudget)
        << static_cast<int>(result.stop_reason);
    expectStopMatchesConvergence(result);
    EXPECT_GT(result.outer_iterations, 0);
}

// The same continue with the library resolution screen left on. The stepped
// climbing image lies inside that floor of the row measured before the step.
TEST(GrowingFreezingString, IndexContinueWithDefaultResolutionDedup)
{
    gpr::neb::resetForceStopStencilCache();
    IndexTwoSurface surface;
    auto oracle = [&](const Eigen::VectorXd& x) { return surface.evaluate(x); };
    auto config = indexStringConfig(surface.position(-1.0, 0.0));
    config.use_resolution_dedup = true;
    config.max_outer_iter = 2;
    const Eigen::VectorXd reactant = surface.position(-1.0, 0.0);
    config.gp_setup = [reactant](gpr::InputParameters& params,
                                 gpr::AtomsConfiguration& atoms) {
        params = indexSurfaceParams();
        params.magnSigma2.value = 1.0;
        params.sigma2.value = 1.0e4;
        atoms = threeAtomConfig(reactant);
    };
    std::string log;
    gpr::neb::GPNEBResult result;
    gpr::neb::ActiveLearningSession session;
    {
        CoutCapture capture;
        result = gpr::neb::gpNEB(oracle, reactant, surface.position(1.0, 0.0),
                                 1, config, &session);
        log = capture.text();
    }
    EXPECT_NE(log.find("the band resumes"), std::string::npos) << log;
    EXPECT_FALSE(result.index_refused);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::IterationBudget)
        << static_cast<int>(result.stop_reason);
    expectStopMatchesConvergence(result);
    EXPECT_GT(result.outer_iterations, 0);
}

// The same continue is a budget stop when no outer iteration remains.
// The historical contact and posterior refusal is a different stop and
// is covered by the decline tests.
TEST(GrowingFreezingString, IndexContinueAtExhaustedBudgetStopsForBudget)
{
    gpr::neb::resetForceStopStencilCache();
    IndexTwoSurface surface;
    auto oracle = [&](const Eigen::VectorXd& x) { return surface.evaluate(x); };
    auto config = indexStringConfig(surface.position(-1.0, 0.0));
    config.max_outer_iter = 0;
    std::string log;
    gpr::neb::GPNEBResult result;
    {
        CoutCapture capture;
        result = gpr::neb::gpNEB(oracle, surface.position(-1.0, 0.0),
                                 surface.position(1.0, 0.0), 1, config);
        log = capture.text();
    }
    EXPECT_NE(log.find("the band resumes"), std::string::npos) << log;
    EXPECT_TRUE(result.index_refused);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::IterationBudget)
        << static_cast<int>(result.stop_reason);
    expectStopMatchesConvergence(result);
}

// A higher-order stencil that the certificate does not step out of is an
// index refusal while the outer budget remains. That is not Converged.
TEST(GrowingFreezingString, IndexRefusalStopsWhileBudgetRemains)
{
    gpr::neb::resetForceStopStencilCache();
    HigherOrderWell well;
    auto oracle = [&](const Eigen::VectorXd& x) { return well.evaluate(x); };
    auto config = indexStringConfig(well.position(-0.2));
    config.max_outer_iter = 4;
    config.conv_tol = 1e6;
    std::string log;
    gpr::neb::GPNEBResult result;
    {
        CoutCapture capture;
        result = gpr::neb::gpNEB(oracle, well.position(-0.2),
                                 well.position(0.2), 1, config);
        log = capture.text();
    }
    EXPECT_EQ(log.find("the band resumes"), std::string::npos) << log;
    EXPECT_NE(log.find("higher_order=1"), std::string::npos) << log;
    EXPECT_TRUE(result.index_refused);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.stop_reason, gpr::neb::GPNEBStopReason::IndexRefused)
        << static_cast<int>(result.stop_reason);
    expectStopMatchesConvergence(result);
}

// The Barzilai-Borwein length is clamped into [1e-4, bound]. A bound below
// 1e-4 used to invert that pair. std::clamp aborts on the inversion when
// the library is built with _GLIBCXX_ASSERTIONS. The second move is the
// one that has a previous step to scale, and every Cartesian component of
// an accepted step stays inside the configured bound.
TEST(GrowingFreezingString, CoordinateBoundBelowTheStepFloorStaysInsideIt)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    Eigen::VectorXd final_state(6);
    final_state << 0.0, 0.0, 0.0, 1.0, 0.0, 1.0;
    const double bound = 1e-5;
    const double curvature = 1000.0;
    const auto oracle = [=](const Eigen::VectorXd& positions) {
        const double y = positions(4);
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        gradient(4) = 10.0 + curvature * y;
        const double energy = 10.0 * y + 0.5 * curvature * y * y;
        return std::make_pair(energy, gradient);
    };
    auto config = stringConfig();
    config.moving_atoms = {0, 1};
    config.string_style = gpr::neb::StringStyle::Freezing;
    config.string_refine_steps = 0;
    config.string_opt_steps = 1;
    config.string_coordinate_bound = bound;
    config.lbfgs_max_move = bound;
    config.conv_tol = 0.5;
    config.max_outer_iter = 4;
    config.trust_radius = 2.0;
    config.remove_molecular_rigid_motion = false;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.max_iter.value = 4;
        atoms = twoAtomConfig(1.0);
        atoms.is_frozen(0) = FROZEN_ATOM;
    };
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
    ASSERT_NE(result.path, nullptr) << result.stop_diagnostic;
    ASSERT_GE(result.path->numImages(), 3) << result.stop_diagnostic;
    EXPECT_GE(result.outer_iterations, 1) << result.stop_diagnostic;
    const int last = result.path->numImages() - 1;
    const Eigen::VectorXd seed = 0.5 * (result.path->image(0).positions +
                                        result.path->image(last).positions);
    for (int image = 1; image + 1 < result.path->numImages(); ++image) {
        const Eigen::VectorXd delta =
            result.path->image(image).positions - seed;
        for (Eigen::Index axis = 0; axis < delta.size(); ++axis) {
            EXPECT_LE(std::abs(delta(axis)),
                      bound * config.max_outer_iter + 1e-12)
                << "image " << image << " axis " << axis;
        }
    }
}

// FreezeHyperparametersPolicy reads the oracle-call count published before
// each fit. That count is the live bucket sum. The aggregate written in
// finish() stays zero until the search returns, so a policy that only saw
// the aggregate would never freeze during the string.
TEST(GrowingFreezingString, FreezePolicySeesLiveOracleCalls)
{
    struct CountingFreeze : gpr::policy::FreezeHyperparametersPolicy {
        CountingFreeze() : FreezeHyperparametersPolicy(1) { }
        mutable int asked = 0;
        mutable int saw_positive = 0;
        mutable int froze = 0;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            ++asked;
            if (state.oracle_calls > 0) ++saw_positive;
            const bool allow =
                FreezeHyperparametersPolicy::should_retrain_hyperparameters(
                    state);
            if (!allow && state.engine_would_retrain && state.oracle_calls > 0)
                ++froze;
            return allow;
        }
    } policy;

    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        const Eigen::Vector3d separation =
            positions.tail<3>() - positions.head<3>();
        Eigen::VectorXd gradient(positions.size());
        gradient.head<3>() = -separation;
        gradient.tail<3>() = separation;
        return std::make_pair(0.5 * separation.squaredNorm(), gradient);
    };
    auto config = stringConfig();
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.training_policy = &policy;
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
    EXPECT_GT(policy.asked, 0);
    EXPECT_GT(policy.saw_positive, 0);
    EXPECT_GT(policy.froze, 0);
    EXPECT_GT(result.oracle_calls, 0);
}

// IndexContinueWithDefaultResolutionDedup sets sigma2 to 1e4. That floor
// is wider than the length scale, so resolutionFloorSeparates is false
// and the resume purchases the stepped image instead of copying a
// neighbour. A floor that does separate must not copy the neighbour's
// gradient onto the resumed image: the true force there is above the
// tolerance, and the search must not report Converged.
TEST(GrowingFreezingString, ResumeInsideResolutionFloorKeepsTheTrueForce)
{
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.4;
    gpr::neb::ActiveLearningSession session;
    auto config = stringConfig();
    config.use_resolution_dedup = true;
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.string_opt_steps = 1;
    config.conv_tol = 0.05;
    config.trust_radius = 20.0;
    config.trust_ratio_at_limit = 0.0;
    config.theta_shift_skip_tol = 1.0e6;
    config.theta_shift_skip_auto = false;
    config.gp_setup = [](gpr::InputParameters& params,
                         gpr::AtomsConfiguration& atoms) {
        params = twoAtomParams();
        params.magnSigma2.value = 1.0;
        params.sigma2.value = 1.0;
        params.max_iter.value = 0;
        atoms = twoAtomConfig(3.5);
    };
    const auto quiet = [](const Eigen::VectorXd& positions) {
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    const auto first =
        gpr::neb::gpNEB(quiet, initial, final_state, 1, config, &session);
    ASSERT_NE(first.path, nullptr) << first.stop_diagnostic;
    ASSERT_GE(first.path->numImages(), 3);
    ASSERT_TRUE(session.gp.hasBeenOptimized());
    session.gp.setFitTolerancesForTesting(1.0e6, 1.0e6);
    // The fitted noise sits above the length scale, so the screen does
    // not separate and the resume would purchase the image. Pin a floor
    // inside the length scale and rebuild the posterior on it.
    session.gp.getSexpAtCovarianceFunction().setLengthScale(1.0);
    session.gp.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    (void)session.gp.setLikelihoodNoiseVariance(1.0e-2, session.training_obs);
    session.conditionGPOnTrainingData();

    const double floor = session.observationResolutionFloor();
    const double length_min =
        session.gp.getSexpAtCovarianceFunction().getLengthScaleRef().minCoeff();
    ASSERT_GT(floor, 0.0);
    ASSERT_LE(floor, length_min);

    const Eigen::VectorXd stored = first.path->image(1).positions;
    Eigen::VectorXd nudged = stored;
    double delta = std::min(0.05, floor * 0.25);
    for (int attempt = 0; attempt < 16; ++attempt) {
        nudged = stored;
        nudged(3) += delta;
        if (session.nearestTrainingDistance(nudged) < floor &&
            gpr::neb::detail::findPositionRow(session.training_obs, nudged) <
                0) {
            break;
        }
        delta *= 0.5;
    }
    ASSERT_LT(session.nearestTrainingDistance(nudged), floor);
    ASSERT_LT(gpr::neb::detail::findPositionRow(session.training_obs, nudged),
              0);

    Eigen::MatrixXd path(first.path->numImages(), initial.size());
    for (int image = 0; image < first.path->numImages(); ++image) {
        path.row(image) = first.path->image(image).positions.transpose();
    }
    path.row(1) = nudged.transpose();
    config.has_initial_path = true;
    config.initial_path = path;

    const auto oracle = [&](const Eigen::VectorXd& positions)
        -> std::pair<double, Eigen::VectorXd> {
        if ((positions - nudged).squaredNorm() <= 1e-12) {
            Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
            gradient.head<3>() = Eigen::Vector3d(0.0, 0.0, -4.0);
            gradient.tail<3>() = Eigen::Vector3d(0.0, 0.0, 4.0);
            return {1.0, gradient};
        }
        return {0.0, Eigen::VectorXd::Zero(positions.size())};
    };
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, &session);
    ASSERT_NE(result.path, nullptr) << result.stop_diagnostic;
    EXPECT_FALSE(result.converged) << result.stop_diagnostic;
    EXPECT_NE(result.stop_reason, gpr::neb::GPNEBStopReason::Converged);
    EXPECT_GT(result.returned_true_force, config.conv_tol);
}

// The soft-mode step measures the climbing image and then resumes inside
// the resolution floor of the row measured before the step. That sample
// has to be the training row at the stepped geometry. Copying the
// neighbour leaves the true force above the tolerance and can still
// report Converged.
TEST(GrowingFreezingString, IndexContinueStoresTheSteppedForce)
{
    gpr::neb::resetForceStopStencilCache();
    IndexTwoSurface surface;
    std::vector<Eigen::VectorXd> calls;
    auto oracle = [&](const Eigen::VectorXd& x) {
        calls.push_back(x);
        return surface.evaluate(x);
    };
    auto config = indexStringConfig(surface.position(-1.0, 0.0));
    config.use_resolution_dedup = true;
    config.max_outer_iter = 0;
    const Eigen::VectorXd reactant = surface.position(-1.0, 0.0);
    config.gp_setup = [reactant](gpr::InputParameters& params,
                                 gpr::AtomsConfiguration& atoms) {
        params = indexSurfaceParams();
        params.magnSigma2.value = 1.0;
        params.sigma2.value = 1.0;
        params.max_iter.value = 0;
        atoms = threeAtomConfig(reactant);
    };
    std::string log;
    gpr::neb::GPNEBResult result;
    gpr::neb::ActiveLearningSession session;
    {
        CoutCapture capture;
        result = gpr::neb::gpNEB(oracle, reactant, surface.position(1.0, 0.0),
                                 1, config, &session);
        log = capture.text();
    }
    EXPECT_NE(log.find("the band resumes"), std::string::npos) << log;
    ASSERT_NE(result.path, nullptr);
    const int image = result.max_energy_image;
    ASSERT_GT(image, 0);
    ASSERT_LT(image, result.path->numImages() - 1);
    const Eigen::VectorXd stepped = result.path->image(image).positions;
    int visits = 0;
    for (const Eigen::VectorXd& call: calls) {
        if (gpr::neb::detail::positionsCoincide(call, stepped)) ++visits;
    }
    EXPECT_GE(visits, 1);
    // The outer budget is spent, so the string does not run again. The
    // force-stop sample is still the measurement at this geometry. It is
    // not a kernel row: the step sits inside the resolution floor.
    double stored_energy = 0.0;
    Eigen::VectorXd stored;
    EXPECT_TRUE(session.findExactForce(stepped, stored_energy, stored))
        << "visits=" << visits;
    if (stored.size() == stepped.size()) {
        const auto sample = surface.evaluate(stepped);
        EXPECT_LT((stored - sample.second).norm(), 1e-8);
    }
    EXPECT_LT(gpr::neb::detail::findPositionRow(session.training_obs, stepped),
              0);
}

// VarianceThresholdPolicy treats a non-finite posterior variance as
// "no posterior yet" and acquires. Once the string has a model, the
// published variance has to be that posterior, so a threshold above it
// declines the call.
TEST(GrowingFreezingString, VarianceThresholdSeesAFinitePosterior)
{
    struct Watch : gpr::policy::VarianceThresholdPolicy {
        Watch() : VarianceThresholdPolicy(1.0e6) { }
        mutable int finite = 0;
        mutable int acquired_when_finite = 0;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            const bool allow =
                VarianceThresholdPolicy::should_call_oracle(state);
            if (std::isfinite(state.posterior_variance)) {
                ++finite;
                if (allow) ++acquired_when_finite;
            }
            return allow;
        }
    } policy;

    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    const auto oracle = [](const Eigen::VectorXd& positions) {
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    auto config = stringConfig();
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.training_policy = &policy;
    try {
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("training policy"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_GT(policy.finite, 0);
    EXPECT_EQ(policy.acquired_when_finite, 0);
}

// Every policy decision and every refit reads the calls already made.
// The aggregate result.oracle_calls stays 0 until finish(), and a publish
// that still holds the pre-call buckets hides a completed endpoint.
TEST(GrowingFreezingString, EveryPolicyPublishUsesTheLiveOracleCount)
{
    struct Record : gpr::policy::TrainingPolicy {
        int* calls = nullptr;
        mutable std::vector<int> decisions;
        mutable int refits = 0;
        mutable int refit_mismatch = 0;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            decisions.push_back(state.oracle_calls);
            return true;
        }
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            ++refits;
            if (calls == nullptr || state.oracle_calls != *calls)
                ++refit_mismatch;
            return true;
        }
    } policy;

    int calls = 0;
    policy.calls = &calls;
    const auto oracle = [&](const Eigen::VectorXd& positions) {
        ++calls;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        gradient(5) = 1.0;
        return std::make_pair(0.0, gradient);
    };
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    auto config = stringConfig();
    config.max_outer_iter = 0;
    config.string_refine_steps = 1;
    config.training_policy = &policy;
    const auto result =
        gpr::neb::gpNEB(oracle, initial, final_state, 1, config, nullptr);
    ASSERT_GE(policy.decisions.size(), 2u);
    for (std::size_t i = 0; i < policy.decisions.size(); ++i) {
        EXPECT_EQ(policy.decisions[i], static_cast<int>(i));
    }
    EXPECT_GT(policy.refits, 0);
    EXPECT_EQ(policy.refit_mismatch, 0);
    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_EQ(calls, result.oracle_calls_to_convergence());
}

// The product is the last image of the published band. Buying it as
// image 1 collides with the first interior slot.
TEST(GrowingFreezingString, ProductOracleUsesTheLastImageIndex)
{
    Eigen::VectorXd initial = twoAtomConfig(3.5).positions.row(0).transpose();
    Eigen::VectorXd final_state = initial;
    final_state(5) += 0.3;
    std::vector<int> indices;
    auto config = stringConfig();
    config.max_outer_iter = 0;
    config.string_refine_steps = 0;
    config.oracle_evaluation_context =
        [&](const gpr::neb::NEBOracleEvaluationContext& context) {
            indices.push_back(context.image_index);
        };
    const auto oracle = [](const Eigen::VectorXd& positions) {
        return std::make_pair(0.0, Eigen::VectorXd::Zero(positions.size()));
    };
    const int interiors = 3;
    const auto result = gpr::neb::gpNEB(oracle, initial, final_state, interiors,
                                        config, nullptr);
    ASSERT_GE(indices.size(), 2u);
    EXPECT_EQ(indices[0], 0);
    EXPECT_EQ(indices[1], interiors + 1);
    ASSERT_NE(result.path, nullptr);
    EXPECT_EQ(result.path->numImages() - 1, interiors + 1);
}
