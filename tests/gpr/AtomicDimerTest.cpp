/*
 * AtomicDimerTest.cpp
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimerTest.h"

#include <algorithm>
#include <limits>

#include "../../gpr/potentials/PotentialWrapper.h"
#include "../../managers/io/FileManager.h"
#include "EONPotential/Morse.h"
#include "data_types/EigenHelpers.h"

namespace gpr {
namespace tests {

namespace {

void initializeDimerForStartPathTest(atmd::AtomicDimer& dimer,
                                     const int num_bigiter_initloc,
                                     const gpr::Observation& middle_point_init,
                                     const gpr::Coord& orient_init,
                                     const bool assume_many_iterations = false)
{
    gpr::InputParameters params;
    params.num_bigiter_initloc.value = num_bigiter_initloc;
    params.num_iter.value = 5;
    params.num_bigiter.value = 5;
    params.islarge_num_iter.value = assume_many_iterations ? 1 : 2;

    gpr::Observation init_obs;
    gpr::AtomsConfiguration config;
    config.positions.resize(1, 6);
    config.positions.setZero();
    config.positions(0, 5) = 3.0;
    config.is_frozen.resize(1, 2);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, 2);
    config.id << 0, 1;
    config.type.resize(1, 2);
    config.type.setZero();
    config.atomicNrs.resize(1, 2);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, 1);
    config.pairtype(0, 0) = 0;
    config.n_pt = 1;
    config.atoms_mov.resize(2);
    config.atoms_mov.type.resize(1, 2);
    config.atoms_mov.type.setZero();
    gpr::coord::set(config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(config.atoms_mov.positions, 0, 1, {0.0, 0.0, 3.0});

    dimer.initialize(params, init_obs, middle_point_init, orient_init, config);
}

void appendHarmonicBondObservation(gpr::Observation& observed_data,
                                   const double z)
{
    gpr::Observation obs;
    obs.R.resize(1, 6);
    obs.R.setZero();
    obs.R(0, 5) = z;

    obs.E.resize(1, 1);
    obs.G.resize(1, 6);
    const double k = 1.0;
    const double r0 = 2.9;
    const double dr = z - r0;
    obs.E(0, 0) = 0.5 * k * dr * dr;
    obs.G.setZero();
    obs.G(0, 2) = k * dr;
    obs.G(0, 5) = -k * dr;

    observed_data.append(obs);
}

void initializeDimerForFirstStepTrustTest(atmd::AtomicDimer& dimer,
                                          const double force_tolerance = 0.05,
                                          const bool assume_many_iterations =
                                              false)
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.method_rot.value = "LBFGS_alg";
    params.method_trans.value = "LBFGS_alg";
    params.param_trans.value[0] = 0.1;
    params.param_trans.value[1] = 0.1;
    params.T_dimer.value = force_tolerance;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
    params.initrot_nogp.value = 1;
    params.num_iter_initrot.value = 0;
    params.num_iter_rot_gp.value = 0;
    params.divisor_T_dimer_gp.value = 10;
    params.disp_max.value = 0.5;
    params.ratio_at_limit.value = 0.666666666666667;
    params.num_bigiter.value = 1;
    params.num_iter.value = 2;
    params.islarge_num_iter.value = assume_many_iterations ? 1 : 2;
    params.gp_sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-6;
    params.sigma2.value = 1e-8;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 10;
    params.tolerance_func.value = 1e-4;
    params.tolerance_sol.value = 1e-4;
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    params.check_derivative.value = "false";
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.es_threshold.value = 1e-14;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    params.rot_opt.value = "lbfgs";
    params.use_prune.value = false;
    params.rotation_removal_projection_threshold.value =
        std::numeric_limits<double>::infinity();

    gpr::AtomsConfiguration config;
    config.positions.resize(1, 6);
    config.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    config.is_frozen.resize(1, 2);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, 2);
    config.id << 0, 1;
    config.type.resize(1, 2);
    config.type.setZero();
    config.atomicNrs.resize(1, 2);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, 1);
    config.pairtype(0, 0) = 0;
    config.n_pt = 1;
    config.atoms_mov.resize(2);
    config.atoms_mov.type.resize(1, 2);
    config.atoms_mov.type.setZero();
    gpr::coord::set(config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(config.atoms_mov.positions, 0, 1, {0.0, 0.0, 3.5});

    gpr::Observation init_obs;
    gpr::Observation init_mid;
    init_mid.R = config.positions;
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    dimer.initialize(params, init_obs, init_mid, orient, config);
}

}  // namespace

AtomicDimerTest::AtomicDimerTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.
}

AtomicDimerTest::~AtomicDimerTest() { }

void AtomicDimerTest::defineStartPath(
    const gpr::Coord& R_latest_conv, const gpr::Coord& orient_latest_conv,
    const gpr::Coord& orient_init_gpr, const gpr::Index_t outer_iter_idx,
    gpr::Coord& R_previous, gpr::Coord& orient_previous,
    gpr::Observation& middle_point, gpr::Coord& orient)
{
    dimer.defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr,
                          outer_iter_idx, R_previous, orient_previous,
                          middle_point, orient);
}

bool AtomicDimerTest::isInterAtomicDistanceTooBig(const gpr::Coord& R_new,
                                                  const gpr::Coord& R_all,
                                                  gpr::Index_t& num_es1)
{
    return dimer.isInterAtomicDistanceTooBig(R_new, R_all, num_es1);
}

void AtomicDimerTest::setObservedDataAndFitGPR(
    const gpr::Observation& observed_data)
{
    dimer.all_obs = observed_data;
    dimer.gpr_model->setHyperparameters(dimer.all_obs, dimer.atoms_config, true,
                                        true, true);
    dimer.gpr_model->updateModelWithFullData(dimer.all_obs);
}

bool AtomicDimerTest::maybeSkipAccurateViaVariance(gpr::Observation& obs)
{
    return dimer.maybeSkipAccurateViaVariance(obs);
}

double AtomicDimerTest::convergenceForceValue(
    const gpr::Observation& obs) const
{
    return dimer.convergenceForceValue(obs);
}

bool AtomicDimerTest::updateTrustCenterFromOracleForce(
    const gpr::Observation& candidate_middle_point,
    const gpr::Coord& candidate_orient,
    gpr::Observation& best_middle_point, gpr::Coord& best_orient,
    double& best_force, gpr::Coord& R_previous,
    gpr::Coord& orient_previous)
{
    return dimer.updateTrustCenterFromOracleForce(
        candidate_middle_point, candidate_orient, best_middle_point,
        best_orient, best_force, R_previous, orient_previous);
}

double AtomicDimerTest::performRotationAndTranslationWithGPR(
    const double stop_dimer_gp, gpr::Observation& middle_point,
    gpr::Coord& orient, gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
    gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
    gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
    const size_t& outer_iter_idx)
{
    return dimer.performRotationAndTranslationWithGPR(
        stop_dimer_gp, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1,
        outer_iter_idx);
}

bool AtomicDimerTest::shouldAbortDegenerateProbeBurst(
    gpr::Index_t consecutive_probes, double alignment_abort_tol)
{
    dimer.consecutive_degenerate_probes_ = consecutive_probes;
    dimer.alignment_abort_tol_ = alignment_abort_tol;
    return dimer.shouldAbortDegenerateProbeBurst();
}

void AtomicDimerTest::appendPhaseRecordForTest(double curvature)
{
    atmd::AtomicDimer::DimerPhaseRecord record;
    record.curvature = curvature;
    dimer.phase_history_.push_back(record);
}

void AtomicDimerTest::clearDimerForTest()
{
    dimer.clear();
}

TEST_F(AtomicDimerTest, InterfaceToEONPotential)
{
    gpr::Observation middle_point;
    gpr::AtomsConfiguration atom_config;
    gpr::vector3_reg box[3];
    io::FileManager io_manager;
    gpr::Index_t num_atoms = 2;
    Morse morse;
    pot::PotentialWrapper wrapped_morse(
        [&morse](long N, const double* R, const int* atomicNrs, double* F,
                 double* U, double* variance, const double* box) {
            morse.force(N, R, atomicNrs, F, U, variance, box);
        });
    double E_ref;
    gpr::Coord G_ref;

    middle_point.E.resize(1, 1);
    middle_point.R.resize(1, num_atoms * 3);
    G_ref.resize(1, num_atoms * 3);

    atom_config.positions.resize(1, num_atoms * 3);
    atom_config.is_frozen.resize(1, num_atoms);
    atom_config.id.resize(1, num_atoms);

    box[0] = Eigen::Vector3d(10., 0., 0.);
    box[1] = Eigen::Vector3d(0., 10., 0.);
    box[2] = Eigen::Vector3d(0., 0., 10.);

    middle_point.R(0, 0) = 0.;
    middle_point.R(0, 1) = 0.;
    middle_point.R(0, 2) = 0.40150089545845091;
    middle_point.R(0, 3) = 0.;
    middle_point.R(0, 4) = 0.;
    middle_point.R(0, 5) = 3.29849910454155237;

    atom_config.is_frozen.setConstant(MOVING_ATOM);

    for (gpr::Index_t n = 0; n < num_atoms; ++n)
        *(atom_config.id.data() + n) = n;

    io_manager.readFromPlainFile(
        "tests/reference/gpr/auxiliary/InputAtomsPositions.dat",
        atom_config.positions);

    dimer.setAtomsConfiguration(atom_config);
    dimer.callGeneralPotentialFromEON(box, middle_point, wrapped_morse);

    E_ref = -0.71016446199686;
    G_ref(0, 0) = 0.;
    G_ref(0, 1) = 0.;
    G_ref(0, 2) = -6.5505184668007e-06;
    G_ref(0, 3) = 0.;
    G_ref(0, 4) = 0.;
    G_ref(0, 5) = 6.5505184668007e-06;

    EXPECT_LE(fabs(*(middle_point.E.data()) - E_ref), threshold)
        << "Energy is not equal to the expected one.";
    for (gpr::Index_t n = 0; n < G_ref.size(); ++n)
        EXPECT_LE(fabs(*(middle_point.G.data() + n) - *(G_ref.data() + n)),
                  threshold)
            << "A component of the gradient is not equal to the expected one.";
}

TEST_F(AtomicDimerTest, ClearDropsPhaseHistory)
{
    appendPhaseRecordForTest(-2.0);
    ASSERT_EQ(dimer.getPhaseHistory().size(), static_cast<std::size_t>(1));

    clearDimerForTest();

    EXPECT_TRUE(dimer.getPhaseHistory().empty());
}

TEST_F(AtomicDimerTest, InitializeDropsPhaseHistory)
{
    appendPhaseRecordForTest(-2.0);
    ASSERT_EQ(dimer.getPhaseHistory().size(), static_cast<std::size_t>(1));

    gpr::Observation middle_point;
    middle_point.R.resize(1, 6);
    middle_point.R.setZero();
    middle_point.R(0, 5) = 3.0;

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    initializeDimerForStartPathTest(dimer, 0, middle_point, orient);

    EXPECT_TRUE(dimer.getPhaseHistory().empty());
}

TEST_F(AtomicDimerTest, DegenerateProbeHandbackRequiresBurstContext)
{
    EXPECT_FALSE(shouldAbortDegenerateProbeBurst(3, 0.0));
    EXPECT_FALSE(shouldAbortDegenerateProbeBurst(2, 0.8));
    EXPECT_TRUE(shouldAbortDegenerateProbeBurst(3, 0.8));
}

TEST_F(AtomicDimerTest, EvalImage1AddsForwardProbeWithWarmStartData)
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.method_rot.value = "LBFGS_alg";
    params.method_trans.value = "LBFGS_alg";
    params.param_trans.value[0] = 0.1;
    params.param_trans.value[1] = 0.1;
    params.T_dimer.value = 0.01;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
    params.initrot_nogp.value = 1;
    params.num_iter_initrot.value = 0;
    params.num_iter_rot_gp.value = 0;
    params.divisor_T_dimer_gp.value = 10;
    params.disp_max.value = 0.5;
    params.ratio_at_limit.value = 0.666666666666667;
    params.num_bigiter.value = 1;
    params.num_iter.value = 1;
    params.islarge_num_iter.value = 2;
    params.eval_image1.value = 1;
    params.gp_sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-6;
    params.sigma2.value = 1e-8;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 5;
    params.tolerance_func.value = 1e-4;
    params.tolerance_sol.value = 1e-4;
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    params.check_derivative.value = "false";
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.es_threshold.value = 1.2;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    params.rot_opt.value = "lbfgs";
    params.use_prune.value = false;
    params.start_prune_at.value = 10;
    params.rotation_removal_projection_threshold.value =
        std::numeric_limits<double>::infinity();

    gpr::AtomsConfiguration config;
    config.positions.resize(1, 6);
    config.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    config.is_frozen.resize(1, 2);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, 2);
    config.id << 0, 1;
    config.type.resize(1, 2);
    config.type.setZero();
    config.atomicNrs.resize(1, 2);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, 1);
    config.pairtype(0, 0) = 0;
    config.n_pt = 1;
    config.atoms_mov.resize(2);
    config.atoms_mov.type.resize(1, 2);
    config.atoms_mov.type.setZero();
    gpr::coord::set(config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(config.atoms_mov.positions, 0, 1, {0.0, 0.0, 3.5});

    gpr::Observation init_obs;
    appendHarmonicBondObservation(init_obs, 3.0);
    appendHarmonicBondObservation(init_obs, 3.2);

    gpr::Observation init_mid;
    init_mid.R = config.positions;
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    const gpr::Coord expected_probe = init_mid.R + orient * params.dimer_sep.value;

    dimer.initialize(params, init_obs, init_mid, orient, config);

    pot::PotentialWrapper potential(
        [](long N, const double* R, const int* /*atomicNrs*/, double* F,
           double* U, double* /*variance*/, const double* /*box*/) {
            U[0] = 0.0;
            for (long i = 0; i < 3 * N; ++i)
                F[i] = 0.0;
            F[5] = 1.0 + 0.01 * R[5];
        });
    dimer.execute(potential);

    const gpr::Coord& observed = dimer.getMidPointCoordForAllObservationPointsRef();
    bool found_probe = false;
    for (gpr::Index_t row = 0; row < observed.rows(); ++row) {
        if ((observed.row(row) - expected_probe.row(0)).norm() < 1e-12) {
            found_probe = true;
            break;
        }
    }
    EXPECT_TRUE(found_probe);
}

TEST_F(AtomicDimerTest, SyncFrozenAtomsWithGPR)
{
    // Setup Dimer with 1 moving atom and 1 frozen atom (initially inactive/far)
    gpr::InputParameters params;
    gpr::Observation init_obs, init_mid;
    gpr::Coord orient;
    gpr::AtomsConfiguration config;

    // 2 Atoms: Index 0 (Moving), Index 1 (Frozen)
    config.positions.resize(1, 6);
    gpr::coord::set(config.positions, 0, 0,
                    {0.0, 0.0, 0.0});  // Moving at origin
    gpr::coord::set(config.positions, 0, 1,
                    {10.0, 0.0, 0.0});  // Frozen far away

    config.is_frozen.resize(1, 2);
    *(config.is_frozen.data() + 0) = MOVING_ATOM;
    *(config.is_frozen.data() + 1) = FROZEN_ATOM;

    // Initialize atomic types (e.g., both type 0)
    config.type.resize(1, 2);
    config.type.setConstant(0);

    // Initialize pairtype matrix (1 pair type interaction)
    config.n_pt = 1;
    config.pairtype.resize(1, 1);
    config.pairtype.setConstant(0);  // Interaction 0-0 has ID 0

    // Initial setup puts frozen atom in 'inactive' list
    config.atoms_mov.resize(1);
    gpr::coord::set(config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});

    config.atoms_froz_inactive.resize(1);
    gpr::coord::set(config.atoms_froz_inactive.positions, 0, 0,
                    {10.0, 0.0, 0.0});

    // Initialize Dimer
    dimer.initialize(params, init_obs, init_mid, orient, config);

    // --- Trigger Activation ---
    // Move the moving atom close to the frozen one (e.g. at x=9.0, dist=1.0)
    // The default activation distance is usually > 1.0 (e.g., 5.0 in params)
    gpr::Coord R_new;
    R_new.resize(1, 3);
    gpr::coord::set(R_new, 0, 0, {9.0, 0.0, 0.0});

    // We need to call the internal update method.
    // Since it's private, we might need a friend class or exposed wrapper
    // for this specific unit test, or we simulate the step that calls it.
    // Assuming we can access it via a helper in the test fixture (friend):

    gpr::LBFGSInfo dummy_info;
    dimer.updateActiveFrozenAtoms(R_new, dummy_info, dummy_info);

    // --- ASSERTION ---
    // The AtomicDimer config should now have 1 active frozen atom
    // 1 atom * 3 coords
    EXPECT_EQ(dimer.atoms_config.atoms_froz_active.positions.size(), 3);

    // The GPR model inside should ALSO have 1 active frozen atom
    // Without the fix, this will be 0.
    auto* gpr = dimer.getGPRModel();
    // Accessing internal config via a getter or checking covariance function
    // state (Assuming we add a getter or friend access for testing) For this
    // test, let's assume we added `getAtomsConfig()` to GPR for inspection.
    EXPECT_EQ(gpr->getAtomsConfig().atoms_froz_active.positions.size(), 3);
}

TEST_F(AtomicDimerTest, FixedEMDThresholdControlsRelaxationStop)
{
    gpr::InputParameters params;
    params.num_iter.value = 5;
    params.num_bigiter.value = 5;
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.es_threshold.value = 2.0;

    gpr::AtomsConfiguration config;
    config.positions.resize(1, 6);
    config.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    config.is_frozen.resize(1, 2);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, 2);
    config.id << 0, 1;
    config.type.resize(1, 2);
    config.type.setZero();
    config.atomicNrs.resize(1, 2);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, 1);
    config.pairtype(0, 0) = 0;
    config.n_pt = 1;
    config.atoms_mov.resize(2);
    config.atoms_mov.type.resize(1, 2);
    config.atoms_mov.type.setZero();
    gpr::coord::set(config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(config.atoms_mov.positions, 0, 1, {1.0, 0.0, 0.0});

    gpr::Observation init_obs;
    gpr::Observation init_mid;
    init_mid.R = config.positions;
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 0) = 1.0;
    dimer.initialize(params, init_obs, init_mid, orient, config);

    gpr::Coord R_new(1, 6);
    R_new << 0.0, 1.0, 0.0, 1.0, 1.0, 0.0;
    gpr::Index_t num_es1 = 0;

    EXPECT_FALSE(isInterAtomicDistanceTooBig(R_new, config.positions, num_es1));
    EXPECT_EQ(num_es1, static_cast<gpr::Index_t>(0));
}

TEST_F(AtomicDimerTest,
       VarianceGateRequiresForceVarianceBelowConvergenceScale)
{
    constexpr double force_tolerance = 1e-12;
    initializeDimerForFirstStepTrustTest(dimer, force_tolerance);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.15;

    gpr::Observation variance_probe = probe;
    dimer.getGPRModel()->calculateVarianceDispatched(variance_probe);
    ASSERT_GT(variance_probe.E.size(), 0);
    ASSERT_GT(variance_probe.G.size(), 0);

    const double energy_var = variance_probe.E.cwiseAbs().maxCoeff();
    const double force_var_trace = variance_probe.G.cwiseAbs().sum();
    ASSERT_TRUE(std::isfinite(energy_var));
    ASSERT_TRUE(std::isfinite(force_var_trace));
    ASSERT_GT(force_var_trace, force_tolerance * force_tolerance);

    dimer.setVarianceAcceptTau(std::max(2.0 * energy_var, 1e-30));
    EXPECT_FALSE(maybeSkipAccurateViaVariance(probe));
    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 0);
}

TEST_F(AtomicDimerTest, AdaptiveEMDTrustUsesConfiguredSchedule)
{
    gpr::InputParameters params;
    params.num_iter.value = 5;
    params.num_bigiter.value = 5;
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.es_use_adaptive_threshold.value = true;
    params.es_t_min.value = 1.25;
    params.es_delta_explore.value = 0.0;
    params.es_half_life.value = 1;
    params.es_adaptive_A.value = 10.0;
    params.es_adaptive_floor.value = 0.0;

    gpr::AtomsConfiguration config;
    config.positions.resize(1, 6);
    config.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    config.is_frozen.resize(1, 2);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, 2);
    config.id << 0, 1;
    config.type.resize(1, 2);
    config.type.setZero();
    config.atomicNrs.resize(1, 2);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, 1);
    config.pairtype(0, 0) = 0;
    config.n_pt = 1;
    config.atoms_mov.resize(2);
    config.atoms_mov.type.resize(1, 2);
    config.atoms_mov.type.setZero();
    gpr::coord::set(config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(config.atoms_mov.positions, 0, 1, {1.0, 0.0, 0.0});

    gpr::Observation init_obs;
    gpr::Observation init_mid;
    init_mid.R = config.positions;
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 0) = 1.0;
    dimer.initialize(params, init_obs, init_mid, orient, config);

    gpr::Coord R_new(1, 6);
    R_new << 0.0, 1.0, 0.0, 1.0, 1.0, 0.0;
    gpr::Index_t num_es1 = 0;

    EXPECT_FALSE(isInterAtomicDistanceTooBig(R_new, config.positions, num_es1));
    EXPECT_EQ(num_es1, static_cast<gpr::Index_t>(0));
}

TEST_F(AtomicDimerTest, FirstGPRStepHonorsEMDTrustThreshold)
{
    initializeDimerForFirstStepTrustTest(dimer);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.5);
    const gpr::Coord initial_R = middle_point.R;

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    gpr::Coord R_latest_conv;
    gpr::Coord R_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;

    performRotationAndTranslationWithGPR(
        1e-12, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0);

    EXPECT_EQ(num_es1, static_cast<gpr::Index_t>(1));
    EXPECT_TRUE(middle_point.R.isApprox(initial_R, 1e-12))
        << "The EMD trust gate must reject the first surrogate step before "
           "the relaxation accepts it.";
}

TEST_F(AtomicDimerTest, TrustBoundaryStopStoresResumePointWithoutAcceptedDimer)
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, true);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.5);
    const gpr::Coord initial_R = middle_point.R;

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    const gpr::Coord initial_orient = orient;

    gpr::Coord R_latest_conv;
    gpr::Coord R_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;

    performRotationAndTranslationWithGPR(
        1e-12, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0);

    EXPECT_EQ(num_es1, static_cast<gpr::Index_t>(1));
    ASSERT_EQ(R_previous.rows(), initial_R.rows());
    ASSERT_EQ(R_previous.cols(), initial_R.cols());
    ASSERT_EQ(orient_previous.rows(), initial_orient.rows());
    ASSERT_EQ(orient_previous.cols(), initial_orient.cols());
    EXPECT_TRUE(R_previous.isApprox(initial_R, 1e-12));
    EXPECT_TRUE(orient_previous.isApprox(initial_orient, 1e-12));
}

TEST_F(AtomicDimerTest, TrustBoundaryStopUpdatesResumePointOverSurrogateDimer)
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, true);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.5);
    const gpr::Coord initial_R = middle_point.R;

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    const gpr::Coord initial_orient = orient;

    gpr::Coord R_latest_conv = initial_R;
    gpr::Coord R_previous;
    gpr::Coord orient_latest_conv = initial_orient;
    gpr::Coord orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;

    performRotationAndTranslationWithGPR(
        1e-12, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0);

    EXPECT_EQ(num_es1, static_cast<gpr::Index_t>(1));
    ASSERT_EQ(R_previous.rows(), initial_R.rows());
    ASSERT_EQ(R_previous.cols(), initial_R.cols());
    ASSERT_EQ(orient_previous.rows(), initial_orient.rows());
    ASSERT_EQ(orient_previous.cols(), initial_orient.cols());
    EXPECT_TRUE(R_previous.isApprox(initial_R, 1e-12));
    EXPECT_TRUE(orient_previous.isApprox(initial_orient, 1e-12));
}

TEST_F(AtomicDimerTest, SurrogateConvergenceDoesNotAcceptDimerBeforeOracleForce)
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, true);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.5);
    const gpr::Coord initial_R = middle_point.R;

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    const gpr::Coord initial_orient = orient;

    gpr::Coord R_latest_conv;
    gpr::Coord R_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;

    performRotationAndTranslationWithGPR(
        1e6, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0);

    EXPECT_EQ(num_es1, static_cast<gpr::Index_t>(0));
    EXPECT_EQ(R_latest_conv.size(), 0);
    EXPECT_EQ(orient_latest_conv.size(), 0);
    ASSERT_EQ(R_previous.rows(), initial_R.rows());
    ASSERT_EQ(R_previous.cols(), initial_R.cols());
    ASSERT_EQ(orient_previous.rows(), initial_orient.rows());
    ASSERT_EQ(orient_previous.cols(), initial_orient.cols());
    EXPECT_TRUE(R_previous.isApprox(initial_R, 1e-12));
    EXPECT_TRUE(orient_previous.isApprox(initial_orient, 1e-12));
}

TEST_F(AtomicDimerTest, TrueForceRegressionKeepsBestResumePoint)
{
    gpr::Observation best_middle_point;
    best_middle_point.R.resize(1, 3);
    best_middle_point.G.resize(1, 3);
    best_middle_point.E.resize(1, 1);
    best_middle_point.R << 1.0, 2.0, 3.0;
    best_middle_point.G << 0.2, 0.0, 0.0;
    best_middle_point.E << 0.0;
    gpr::Coord best_orient(1, 3);
    best_orient << 1.0, 0.0, 0.0;

    gpr::Observation candidate_middle_point;
    candidate_middle_point.R.resize(1, 3);
    candidate_middle_point.G.resize(1, 3);
    candidate_middle_point.E.resize(1, 1);
    candidate_middle_point.R << 4.0, 5.0, 6.0;
    candidate_middle_point.G << 1.0, 0.0, 0.0;
    candidate_middle_point.E << 1.0;
    gpr::Coord candidate_orient(1, 3);
    candidate_orient << 0.0, 1.0, 0.0;

    const gpr::Observation expected_best = best_middle_point;
    const gpr::Coord expected_best_orient = best_orient;
    double best_force = convergenceForceValue(best_middle_point);
    gpr::Coord R_previous;
    gpr::Coord orient_previous;

    const bool accepted = updateTrustCenterFromOracleForce(
        candidate_middle_point, candidate_orient, best_middle_point,
        best_orient, best_force, R_previous, orient_previous);

    EXPECT_FALSE(accepted);
    EXPECT_TRUE(best_middle_point.R.isApprox(expected_best.R));
    EXPECT_TRUE(best_middle_point.G.isApprox(expected_best.G));
    EXPECT_TRUE(best_orient.isApprox(expected_best_orient));
    EXPECT_DOUBLE_EQ(best_force, convergenceForceValue(expected_best));
    EXPECT_TRUE(R_previous.isApprox(expected_best.R));
    EXPECT_TRUE(orient_previous.isApprox(expected_best_orient));
}

TEST_F(AtomicDimerTest, TrueForceImprovementUpdatesBestResumePoint)
{
    gpr::Observation best_middle_point;
    best_middle_point.R.resize(1, 3);
    best_middle_point.G.resize(1, 3);
    best_middle_point.E.resize(1, 1);
    best_middle_point.R << 1.0, 2.0, 3.0;
    best_middle_point.G << 1.0, 0.0, 0.0;
    best_middle_point.E << 1.0;
    gpr::Coord best_orient(1, 3);
    best_orient << 1.0, 0.0, 0.0;

    gpr::Observation candidate_middle_point;
    candidate_middle_point.R.resize(1, 3);
    candidate_middle_point.G.resize(1, 3);
    candidate_middle_point.E.resize(1, 1);
    candidate_middle_point.R << 4.0, 5.0, 6.0;
    candidate_middle_point.G << 0.2, 0.0, 0.0;
    candidate_middle_point.E << 0.0;
    gpr::Coord candidate_orient(1, 3);
    candidate_orient << 0.0, 1.0, 0.0;

    double best_force = convergenceForceValue(best_middle_point);
    gpr::Coord R_previous;
    gpr::Coord orient_previous;

    const bool accepted = updateTrustCenterFromOracleForce(
        candidate_middle_point, candidate_orient, best_middle_point,
        best_orient, best_force, R_previous, orient_previous);

    EXPECT_TRUE(accepted);
    EXPECT_TRUE(best_middle_point.R.isApprox(candidate_middle_point.R));
    EXPECT_TRUE(best_middle_point.G.isApprox(candidate_middle_point.G));
    EXPECT_TRUE(best_orient.isApprox(candidate_orient));
    EXPECT_DOUBLE_EQ(best_force, convergenceForceValue(candidate_middle_point));
    EXPECT_TRUE(R_previous.isApprox(candidate_middle_point.R));
    EXPECT_TRUE(orient_previous.isApprox(candidate_orient));
}

TEST_F(AtomicDimerTest, DefineStartPathUsesInitialLocationForConfiguredWarmup)
{
    gpr::Coord R_latest_conv(1, 3);
    gpr::Coord orient_latest_conv(1, 3);
    gpr::Coord orient_init_gpr(1, 3);
    gpr::Coord R_previous;
    gpr::Coord orient_previous;
    gpr::Observation middle_point;
    gpr::Coord orient;

    R_latest_conv << 1.0, 2.0, 3.0;
    orient_latest_conv << 0.0, 1.0, 0.0;
    orient_init_gpr << 1.0, 0.0, 0.0;
    gpr::Observation middle_point_init;
    middle_point_init.R.resize(1, 3);
    middle_point_init.R << 7.0, 8.0, 9.0;
    initializeDimerForStartPathTest(dimer, 2, middle_point_init,
                                    orient_init_gpr);

    defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr, 0,
                    R_previous, orient_previous, middle_point, orient);

    EXPECT_TRUE(middle_point.R.isApprox(middle_point_init.R));
    EXPECT_TRUE(orient.isApprox(orient_init_gpr));
}

TEST_F(AtomicDimerTest, DefineStartPathUsesLatestAcceptedDimerAfterWarmup)
{
    gpr::Coord R_latest_conv(1, 3);
    gpr::Coord orient_latest_conv(1, 3);
    gpr::Coord orient_init_gpr(1, 3);
    gpr::Coord R_previous;
    gpr::Coord orient_previous;
    gpr::Observation middle_point;
    gpr::Coord orient;

    R_latest_conv << 1.0, 2.0, 3.0;
    orient_latest_conv << 0.0, 1.0, 0.0;
    orient_init_gpr << 1.0, 0.0, 0.0;
    gpr::Observation middle_point_init;
    middle_point_init.R.resize(1, 3);
    middle_point_init.R << 7.0, 8.0, 9.0;
    initializeDimerForStartPathTest(dimer, 1, middle_point_init,
                                    orient_init_gpr);

    defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr, 1,
                    R_previous, orient_previous, middle_point, orient);

    EXPECT_TRUE(middle_point.R.isApprox(R_latest_conv));
    EXPECT_TRUE(orient.isApprox(orient_latest_conv));
}

TEST_F(AtomicDimerTest, DefineStartPathResumesPreviousStopPoint)
{
    gpr::Coord R_latest_conv(1, 3);
    gpr::Coord orient_latest_conv(1, 3);
    gpr::Coord orient_init_gpr(1, 3);
    gpr::Coord R_previous(1, 3);
    gpr::Coord orient_previous(1, 3);
    gpr::Observation middle_point;
    gpr::Coord orient;

    R_latest_conv << 1.0, 2.0, 3.0;
    orient_latest_conv << 0.0, 1.0, 0.0;
    orient_init_gpr << 1.0, 0.0, 0.0;
    R_previous << 4.0, 5.0, 6.0;
    orient_previous << 0.0, 0.0, 1.0;
    const gpr::Coord expected_R_previous = R_previous;
    const gpr::Coord expected_orient_previous = orient_previous;
    gpr::Observation middle_point_init;
    middle_point_init.R.resize(1, 3);
    middle_point_init.R << 7.0, 8.0, 9.0;
    initializeDimerForStartPathTest(dimer, 0, middle_point_init,
                                    orient_init_gpr);

    defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr, 2,
                    R_previous, orient_previous, middle_point, orient);

    EXPECT_TRUE(middle_point.R.isApprox(expected_R_previous));
    EXPECT_TRUE(orient.isApprox(expected_orient_previous));
    EXPECT_EQ(R_previous.size(), 0);
    EXPECT_EQ(orient_previous.size(), 0);
}

TEST_F(AtomicDimerTest,
       DefineStartPathResumesStoredStopPointWithoutAcceptedDimer)
{
    gpr::Coord R_latest_conv;
    gpr::Coord orient_latest_conv;
    gpr::Coord orient_init_gpr(1, 3);
    gpr::Coord R_previous(1, 3);
    gpr::Coord orient_previous(1, 3);
    gpr::Observation middle_point;
    gpr::Coord orient;

    orient_init_gpr << 1.0, 0.0, 0.0;
    R_previous << 4.0, 5.0, 6.0;
    orient_previous << 0.0, 0.0, 1.0;
    const gpr::Coord expected_R_previous = R_previous;
    const gpr::Coord expected_orient_previous = orient_previous;
    gpr::Observation middle_point_init;
    middle_point_init.R.resize(1, 3);
    middle_point_init.R << 7.0, 8.0, 9.0;
    initializeDimerForStartPathTest(dimer, 0, middle_point_init,
                                    orient_init_gpr, true);

    defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr, 2,
                    R_previous, orient_previous, middle_point, orient);

    EXPECT_TRUE(middle_point.R.isApprox(expected_R_previous));
    EXPECT_TRUE(orient.isApprox(expected_orient_previous));
    EXPECT_EQ(R_previous.size(), 0);
    EXPECT_EQ(orient_previous.size(), 0);
}

TEST_F(AtomicDimerTest,
       DefineStartPathResumesStoredStopPointBeforeSurrogateDimer)
{
    gpr::Coord R_latest_conv(1, 3);
    gpr::Coord orient_latest_conv(1, 3);
    gpr::Coord orient_init_gpr(1, 3);
    gpr::Coord R_previous(1, 3);
    gpr::Coord orient_previous(1, 3);
    gpr::Observation middle_point;
    gpr::Coord orient;

    R_latest_conv << 1.0, 2.0, 3.0;
    orient_latest_conv << 0.0, 1.0, 0.0;
    orient_init_gpr << 1.0, 0.0, 0.0;
    R_previous << 4.0, 5.0, 6.0;
    orient_previous << 0.0, 0.0, 1.0;
    const gpr::Coord expected_R_previous = R_previous;
    const gpr::Coord expected_orient_previous = orient_previous;
    gpr::Observation middle_point_init;
    middle_point_init.R.resize(1, 3);
    middle_point_init.R << 7.0, 8.0, 9.0;
    initializeDimerForStartPathTest(dimer, 0, middle_point_init,
                                    orient_init_gpr, true);

    defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr, 2,
                    R_previous, orient_previous, middle_point, orient);

    EXPECT_TRUE(middle_point.R.isApprox(expected_R_previous));
    EXPECT_TRUE(orient.isApprox(expected_orient_previous));
    EXPECT_EQ(R_previous.size(), 0);
    EXPECT_EQ(orient_previous.size(), 0);
}

} /* namespace tests */
} /* namespace gpr */
