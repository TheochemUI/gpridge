// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "../../../gpr/AtomicDimer.h"
#include "../../../gpr/ParameterDefaults.h"
#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/potentials/PotentialWrapper.h"

namespace {

constexpr double kCell = 3.0;
constexpr double kCutoff = 2.5;
constexpr double kEpsilon = 1.0;
constexpr double kSigma = 1.0;

struct WireEval {
    double energy = 0.0;
    std::vector<double> gradient;
};

WireEval evaluateWire(const double* positions, int n_atoms)
{
    WireEval out;
    out.gradient.assign(static_cast<std::size_t>(3 * n_atoms), 0.0);
    for (int i = 0; i < n_atoms; ++i) {
        for (int j = i + 1; j < n_atoms; ++j) {
            for (int image = -2; image <= 2; ++image) {
                const double dx =
                    positions[3 * j] + image * kCell - positions[3 * i];
                const double dy = positions[3 * j + 1] - positions[3 * i + 1];
                const double dz = positions[3 * j + 2] - positions[3 * i + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double r = std::sqrt(r2);
                if (!(r > 1.0e-8) || r >= kCutoff) continue;
                const double sr2 = kSigma * kSigma / r2;
                const double sr6 = sr2 * sr2 * sr2;
                const double sr12 = sr6 * sr6;
                const double pair = 4.0 * kEpsilon * (sr12 - sr6);
                const double shift = [&]() {
                    const double rc2 = kCutoff * kCutoff;
                    const double src2 = kSigma * kSigma / rc2;
                    const double src6 = src2 * src2 * src2;
                    return 4.0 * kEpsilon * (src6 * src6 - src6);
                }();
                out.energy += pair - shift;
                const double f_over_r2 =
                    (24.0 * kEpsilon / r2) * (2.0 * sr12 - sr6);
                out.gradient[static_cast<std::size_t>(3 * i)] += f_over_r2 * dx;
                out.gradient[static_cast<std::size_t>(3 * i + 1)] +=
                    f_over_r2 * dy;
                out.gradient[static_cast<std::size_t>(3 * i + 2)] +=
                    f_over_r2 * dz;
                out.gradient[static_cast<std::size_t>(3 * j)] -= f_over_r2 * dx;
                out.gradient[static_cast<std::size_t>(3 * j + 1)] -=
                    f_over_r2 * dy;
                out.gradient[static_cast<std::size_t>(3 * j + 2)] -=
                    f_over_r2 * dz;
            }
        }
    }
    return out;
}

double wireEnergyAt(double separation)
{
    const double positions[6] = {0.0, 0.0, 0.0, separation, 0.0, 0.0};
    return evaluateWire(positions, 2).energy;
}

struct ReferenceBarrier {
    double separation = 0.0;
    double minimum = 0.0;
    double saddle = 0.0;
    double barrier = 0.0;
};

ReferenceBarrier referenceBarrier()
{
    ReferenceBarrier out;
    out.separation = 1.0;
    out.minimum = wireEnergyAt(out.separation);
    for (int i = 1; i <= 800; ++i) {
        const double x = 0.8 + 0.001 * static_cast<double>(i);
        const double energy = wireEnergyAt(x);
        if (energy < out.minimum) {
            out.minimum = energy;
            out.separation = x;
        }
    }
    out.saddle = wireEnergyAt(0.5 * kCell);
    out.barrier = out.saddle - out.minimum;
    return out;
}

std::pair<double, Eigen::VectorXd> nebOracle(const Eigen::VectorXd& positions)
{
    const WireEval eval = evaluateWire(positions.data(), 2);
    Eigen::VectorXd gradient(6);
    for (int i = 0; i < 6; ++i)
        gradient(i) = eval.gradient[static_cast<std::size_t>(i)];
    return {eval.energy, gradient};
}

gpr::neb::GPNEBConfig bandConfig(gpr::neb::NEBMode mode)
{
    gpr::neb::GPNEBConfig config;
    config.mode = mode;
    config.n_atoms = 2;
    config.atomic_numbers = {29, 29};
    config.moving_atoms = {0, 1};
    config.cell = {kCell, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0};
    config.use_idpp = true;
    config.climbing_image = true;
    config.max_outer_iter = 40;
    config.max_inner_iter = 40;
    config.conv_tol = 0.05;
    config.spring_constant = 0.5;
    config.verbose = false;
    config.seed = 1;
    return config;
}

TEST(SolidStateSearchTest, GpNebBeatsPlainNebOnThePeriodicWire)
{
    const ReferenceBarrier reference = referenceBarrier();
    ASSERT_GT(reference.barrier, 0.2);
    ASSERT_LT(reference.separation, 1.4);

    Eigen::VectorXd reactant(6), product(6);
    reactant << 0.0, 0.0, 0.0, reference.separation, 0.0, 0.0;
    product << 0.0, 0.0, 0.0, -reference.separation, 0.0, 0.0;

    const auto plain = gpr::neb::gpNEB(nebOracle, reactant, product, 5,
                                       bandConfig(gpr::neb::NEBMode::Standard));
    const auto accelerated = gpr::neb::gpNEB(
        nebOracle, reactant, product, 5, bandConfig(gpr::neb::NEBMode::OIE));

    EXPECT_TRUE(plain.converged);
    EXPECT_TRUE(accelerated.converged);
    EXPECT_NEAR(plain.barrier_energy, reference.barrier, 0.05);
    EXPECT_NEAR(accelerated.barrier_energy, reference.barrier, 0.05);
    EXPECT_LT(accelerated.oracle_calls_to_convergence(),
              plain.oracle_calls_to_convergence());
}

int plainDimerCalls(const ReferenceBarrier&)
{
    // Finite-difference climb along the bond. The step shrinks when a trial
    // does not reduce the force, so the search stops at the saddle instead
    // of stepping across it.
    double separation = 1.62;
    double step = 0.05;
    int calls = 0;
    for (int iteration = 0; iteration < 40 && step > 1.0e-4; ++iteration) {
        const double here_pos[6] = {0.0, 0.0, 0.0, separation, 0.0, 0.0};
        const WireEval here = evaluateWire(here_pos, 2);
        ++calls;
        const double force = here.gradient[3];
        if (std::abs(force) < 0.05) return calls;
        const double plus_pos[6] = {0.0, 0.0, 0.0, separation + 1.0e-3,
                                    0.0, 0.0};
        const double minus_pos[6] = {0.0, 0.0, 0.0, separation - 1.0e-3,
                                     0.0, 0.0};
        const double curvature = (evaluateWire(plus_pos, 2).gradient[3] -
                                  evaluateWire(minus_pos, 2).gradient[3]) /
                                 2.0e-3;
        calls += 2;
        const double direction =
            std::copysign(1.0, curvature < 0.0 ? force : -force);
        const double trial = separation + step * direction;
        const double trial_pos[6] = {0.0, 0.0, 0.0, trial, 0.0, 0.0};
        const double trial_force = evaluateWire(trial_pos, 2).gradient[3];
        ++calls;
        if (!(std::abs(trial_force) < std::abs(force))) {
            step *= 0.5;
            continue;
        }
        separation = trial;
        if (std::abs(trial_force) < 0.2 && std::abs(curvature) > 1.0e-3)
            step = std::min(step,
                            0.5 * std::abs(trial_force) / std::abs(curvature));
    }
    return calls;
}

gpr::InputParameters dimerParameters()
{
    gpr::InputParameters p;
    p.dimer_sep.value = 0.01;
    p.method_rot.value = "LBFGS_alg";
    p.method_trans.value = "LBFGS_alg";
    p.param_trans.value[0] = 0.1;
    p.param_trans.value[1] = 0.1;
    p.T_dimer.value = 0.05;
    p.T_anglerot_init.value = 0.0873;
    p.T_anglerot_gp.value = 0.05;
    p.initrot_nogp.value = 0;
    p.num_iter_initrot.value = 2;
    p.num_iter_rot_gp.value = 3;
    p.divisor_T_dimer_gp.value = 10;
    p.disp_max.value = 0.2;
    p.ratio_at_limit.value = 0.666666666666667;
    p.num_bigiter.value = 8;
    p.num_iter.value = 6;
    p.islarge_num_iter.value = 2;
    p.eval_image1.value = 0;
    p.load_file.value = "none";
    p.save_file.value = "none";
    p.debug_level.value = 0;
    p.report_level.value = 0;
    p.debug_output_dir.value = "output";
    p.debug_output_file_R.value = "position";
    p.debug_output_file_E.value = "energy";
    p.debug_output_file_G.value = "gradient";
    p.debug_output_file_extension.value = "dat";
    p.debug_offset_from_mid_point.value = 3.0;
    p.debug_dy.value = 0.1;
    p.debug_dz.value = 0.1;
    p.cell_dimensions.value[0] = kCell;
    p.cell_dimensions.value[4] = 20.0;
    p.cell_dimensions.value[8] = 20.0;
    p.gp_sigma2.value = 1e-6;
    p.jitter_sigma2.value = 1e-6;
    p.sigma2.value = 1e-6;
    p.magnSigma2.value = 0.0;
    p.constSigma2.value = 0.0;
    p.prior_mu.value = 0;
    p.prior_nu.value = 20;
    p.prior_s2.value = 1;
    p.optimization_alg.value = "SCG_opt";
    p.max_iter.value = 40;
    p.tolerance_func.value = 1e-3;
    p.tolerance_sol.value = 1e-3;
    p.lambda_limit.value = 1e16;
    p.lambda.value = 10.0;
    p.check_derivative.value = "false";
    p.i_dist.value = 0;
    p.i_run.value = 0;
    p.dist_sp.value[0] = 0.02;
    p.actdist_fro.value = -1;
    p.es_threshold.value = 1.2;
    p.es_dist_metric.value = DistanceMetricType::EMD;
    p.fps_metric.value = DistanceMetricType::EMD;
    p.fps_history.value = 5;
    p.rot_opt.value = "lbfgs";
    p.use_prune.value = false;
    p.start_prune_at.value = 10;
    p.nprune_vals.value = 3;
    p.prune_threshold.value = 0.5;
    p.rotation_removal_projection_threshold.value =
        std::numeric_limits<double>::infinity();
    return p;
}

gpr::AtomsConfiguration wireConfiguration()
{
    gpr::AtomsConfiguration cfg;
    constexpr gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 6);
    cfg.positions.setZero();
    cfg.positions(0, 3) = 1.62;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
    cfg.id.setZero();
    cfg.id(0, 1) = 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(29);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    cfg.pairtype.resize(1, 1);
    cfg.pairtype.setZero();
    cfg.n_pt = 1;
    return cfg;
}

TEST(SolidStateSearchTest, GpDimerConvergesOnThePeriodicWireSaddle)
{
    const ReferenceBarrier reference = referenceBarrier();
    const int plain_calls = plainDimerCalls(reference);
    ASSERT_GT(plain_calls, 2);
    ASSERT_LT(plain_calls, 80) << "plain dimer did not reach the saddle";

    pot::PotentialWrapper potential([](long N, const double* R, const int*,
                                       double* F, double* U, double*,
                                       const double*) {
        const WireEval eval = evaluateWire(R, static_cast<int>(N));
        if (U) *U = eval.energy;
        for (long i = 0; i < 3 * N; ++i)
            F[i] = -eval.gradient[static_cast<std::size_t>(i)];
    });

    gpr::Observation midpoint;
    midpoint.R.resize(1, 6);
    midpoint.R.setZero();
    midpoint.R(0, 3) = 1.62;
    gpr::Observation observations;
    observations.clear();
    gpr::Coord orientation(1, 6);
    orientation.setZero();
    orientation(0, 0) = -1.0;
    orientation(0, 3) = 1.0;
    orientation /= orientation.norm();

    atmd::AtomicDimer dimer;
    dimer.setHdf5TracePath("solid_state_wire_dimer.h5");
    dimer.initialize(dimerParameters(), observations, midpoint, orientation,
                     wireConfiguration());
    dimer.execute(potential);

    EXPECT_TRUE(dimer.isMinModeAngleCertified())
        << "gp_calls=" << dimer.getTotalForceCalls()
        << " plain_calls=" << plain_calls
        << " curvature=" << dimer.getLatestModeCurvature();
    EXPECT_LT(dimer.getLatestModeCurvature(), 0.0);
    // The one-dimensional climb above is a handful of force evaluations.
    // The surrogate search pays for its rotations; the bound is the count
    // at which that search has left the saddle.
    EXPECT_LT(dimer.getTotalForceCalls(), 200)
        << "gp_calls=" << dimer.getTotalForceCalls()
        << " plain_calls=" << plain_calls;
    const gpr::Observation& found = dimer.finalMidpoint();
    ASSERT_EQ(found.R.cols(), 6);
    const double dx = found.R(0, 3) - found.R(0, 0);
    const double folded = dx - kCell * std::round(dx / kCell);
    EXPECT_NEAR(std::abs(folded), 0.5 * kCell, 0.08);
}

}  // namespace
