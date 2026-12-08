// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "../../../gpr/AtomicDimer.h"
#include "../../../gpr/ParameterDefaults.h"
#include "../../../gpr/auxiliary/MinImage.h"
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

TEST(SolidStateSearchTest, LinkedSidppSeedConvergesThePeriodicWire)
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
    // The linked quick-min S-IDPP seed is already a converged band, so
    // plain NEB stops after the initial evaluation. The product lies on
    // the reactant minimum image, so that seed is the short periodic
    // chord. The outer search then returns the same barrier in four
    // acquisitions.
    EXPECT_EQ(plain.oracle_calls_endpoints, 2);
    EXPECT_EQ(plain.oracle_calls_initial, 5);
    EXPECT_EQ(plain.oracle_calls_outer, 0);
    EXPECT_EQ(accelerated.oracle_calls_endpoints, 2);
    EXPECT_EQ(accelerated.oracle_calls_initial, 0);
    EXPECT_EQ(accelerated.oracle_calls_outer, 4);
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

    EXPECT_TRUE(dimer.getConverged())
        << "gp_calls=" << dimer.getTotalForceCalls()
        << " plain_calls=" << plain_calls
        << " curvature=" << dimer.getLatestModeCurvature();
    EXPECT_LT(dimer.getFinalForceNormForConvergence(),
              dimer.getConvergenceForce());
    // The one-dimensional climb above is a handful of force evaluations.
    // The surrogate search pays for its rotations; the bound is the count
    // at which that search has left the saddle.
    EXPECT_LT(dimer.getTotalForceCalls(), 200)
        << "gp_calls=" << dimer.getTotalForceCalls()
        << " plain_calls=" << plain_calls;
    const gpr::Observation& found = dimer.finalMidpoint();
    ASSERT_EQ(found.R.cols(), 6);
    const double cell[9] = {kCell, 0.0, 0.0, 0.0, kCell, 0.0, 0.0, 0.0, kCell};
    const gpr::geometry::PairBox box(cell);
    const double left[3] = {found.R(0, 0), found.R(0, 1), found.R(0, 2)};
    const double right[3] = {found.R(0, 3), found.R(0, 4), found.R(0, 5)};
    double folded[3];
    box.displacement(left, right, folded);
    EXPECT_NEAR(std::abs(folded[0]), 0.5 * kCell, 0.08);
}

// An adatom over a fixed Lennard-Jones layer: the band carries only the
// adatom's three coordinates and the layer enters as fixed contacts. The
// box is periodic, but the fixed atoms pin the frame, so the adatom's chord
// is a real displacement and the springs must hold the images apart.
constexpr int kLayerX = 5;
constexpr int kLayerY = 4;
constexpr double kLayerOrigin = 12.0;

double layerSpacing()
{
    return std::pow(2.0, 1.0 / 6.0) * kSigma;
}

std::vector<Eigen::Vector3d> layerAtoms()
{
    std::vector<Eigen::Vector3d> atoms;
    for (int j = 0; j < kLayerY; ++j)
        for (int i = 0; i < kLayerX; ++i)
            atoms.emplace_back(kLayerOrigin + i * layerSpacing(),
                               kLayerOrigin + j * layerSpacing(), 15.0);
    return atoms;
}

std::pair<double, Eigen::VectorXd> adatomOracle(const Eigen::VectorXd& x)
{
    static const std::vector<Eigen::Vector3d> layer = layerAtoms();
    double energy = 0.0;
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(3);
    for (const Eigen::Vector3d& atom: layer) {
        const Eigen::Vector3d d = x.head<3>() - atom;
        const double r2 = d.squaredNorm();
        const double sr6 = std::pow(kSigma * kSigma / r2, 3);
        energy += 4.0 * kEpsilon * (sr6 * sr6 - sr6);
        gradient -= (24.0 * kEpsilon / r2) * (2.0 * sr6 * sr6 - sr6) * d;
    }
    return {energy, gradient};
}

// Height above the layer that minimizes the energy at in-plane (x, y).
Eigen::VectorXd relaxedAdatom(double x, double y)
{
    double lo = 15.3, hi = 16.6;
    const double ratio = 0.5 * (std::sqrt(5.0) - 1.0);
    const auto energy = [&](double z) {
        Eigen::VectorXd p(3);
        p << x, y, z;
        return adatomOracle(p).first;
    };
    for (int i = 0; i < 200; ++i) {
        const double a = hi - ratio * (hi - lo);
        const double b = lo + ratio * (hi - lo);
        if (energy(a) < energy(b))
            hi = b;
        else
            lo = a;
    }
    Eigen::VectorXd p(3);
    p << x, y, 0.5 * (lo + hi);
    return p;
}

gpr::neb::GPNEBConfig adatomBandConfig(gpr::neb::NEBMode mode)
{
    gpr::neb::GPNEBConfig config;
    config.mode = mode;
    config.n_atoms = 1;
    config.atomic_numbers = {10};
    config.moving_atoms = {1};
    config.cell = {30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0};
    const auto layer = layerAtoms();
    config.frozen_positions.resize(3 * static_cast<Eigen::Index>(layer.size()));
    for (std::size_t k = 0; k < layer.size(); ++k)
        config.frozen_positions.segment<3>(3 * static_cast<Eigen::Index>(k)) =
            layer[k];
    config.frozen_atomic_numbers.assign(layer.size(), 10);
    config.use_idpp = false;
    config.climbing_image = true;
    config.climbing_image_converged_only = false;
    config.max_outer_iter = 400;
    config.conv_tol = 0.05;
    config.verbose = false;
    config.seed = 1;
    return config;
}

TEST(SolidStateSearchTest, FixedLayerAdatomBandKeepsItsImagesApart)
{
    const double a = layerSpacing();
    const double row = kLayerOrigin + 1.5 * a;
    const Eigen::VectorXd reactant = relaxedAdatom(kLayerOrigin + 1.5 * a, row);
    const Eigen::VectorXd product = relaxedAdatom(kLayerOrigin + 2.5 * a, row);
    // By symmetry the hop saddle sits over the bridge between the hollows.
    const Eigen::VectorXd bridge = relaxedAdatom(kLayerOrigin + 2.0 * a, row);
    const double reference =
        adatomOracle(bridge).first - adatomOracle(reactant).first;
    ASSERT_GT(reference, 1.0);

    const auto result =
        gpr::neb::gpNEB(adatomOracle, reactant, product, 7,
                        adatomBandConfig(gpr::neb::NEBMode::Standard));
    ASSERT_NE(result.path, nullptr);
    EXPECT_TRUE(result.converged);
    EXPECT_NEAR(result.barrier_energy, reference, 1e-3);
    // The images advance along the hop: none collapses onto a basin.
    const int n = result.path->numImages();
    for (int i = 1; i < n; ++i) {
        const double advance = result.path->image(i).positions(0) -
                               result.path->image(i - 1).positions(0);
        EXPECT_GT(advance, 0.02 * a) << "image " << i;
        EXPECT_LT(advance, 0.35 * a) << "image " << i;
    }
}

}  // namespace
