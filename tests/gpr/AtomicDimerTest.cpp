/*
 * AtomicDimerTest.cpp
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimerTest.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../gpr/auxiliary/Distance.h"
#include "../../gpr/prior/ZBLPriorMean.h"
#include "gpr/covariance_functions/ConditionedKernel.h"
#include "gpr/covariance_functions/KernelOperator.h"
#include "gpr/dimer/Dimer.h"
#include "gpr/linalg/ExactSchur.h"
#include "gpr/neb/OCINEBController.h"
#include "gpr/neb/RgSellaSaddle.h"
#include "gpr/optimization/ConsistentForceModel.h"
#include "gpr/optimization/PhysicalCurvatureBasis.h"
#include "gpr/optimization/RestrictedPartitionedRfo.h"
#include "gpr/optimization/RichardsonCurvature.h"
#include "gpr/optimization/SpectralResidualStep.h"
#include "gpr/optimization/SpectralTrustRegion.h"
#include "gpr/optimization/StencilIndex.h"
#include "readcon-core.h"
#ifdef USE_READCON_DB
#include "readcon-db.h"
#endif

#include "../../gpr/auxiliary/InternalCoordinates.h"
#include "../../gpr/potentials/PotentialWrapper.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>

#include "../../gpr/linalg/DistributedState.h"
#endif
#include "../../managers/io/FileManager.h"
#include "../../managers/io/ReadConLoader.h"
#include "EONPotential/Morse.h"
#include "data_types/EigenHelpers.h"

namespace gpr {
namespace tests {

namespace {

void initializeRecoveryCommunicator()
{
#ifdef GPR_HAVE_MPI
    gpr::linalg::DistributedState::instance().initialize();
#endif
}

std::string recoveryRootLog(std::string output)
{
#ifdef GPR_HAVE_MPI
    // Diagnostics have one writer; every rank verifies the same log witness
    // together with its own curvature state and convergence flag.
    std::uint64_t size = output.size();
    MPI_Bcast(&size, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if (size > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error(
            "recovery diagnostic exceeds MPI count range");
    output.resize(size);
    MPI_Bcast(output.data(), static_cast<int>(size), MPI_CHAR, 0,
              MPI_COMM_WORLD);
#endif
    return output;
}

std::uint64_t totalRecoveryCalls(std::size_t local_calls)
{
    const std::uint64_t local = local_calls;
    std::uint64_t total = local;
#ifdef GPR_HAVE_MPI
    MPI_Allreduce(&local, &total, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    return total;
}

void initializeDimerForStartPathTest(atmd::AtomicDimer& dimer,
                                     const int num_bigiter_initloc,
                                     const gpr::Observation& middle_point_init,
                                     const gpr::Coord& orient_init,
                                     const bool assume_many_iterations = false)
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
    params.num_bigiter_initloc.value = num_bigiter_initloc;
    params.num_iter.value = 5;
    params.num_bigiter.value = 5;
    params.islarge_num_iter.value = assume_many_iterations ? 1 : 0;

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

std::shared_ptr<const gpr::geometry::InternalCoordinateChart>
makeHarmonicBondChart()
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    Eigen::VectorXd anchor(6);
    anchor << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    auto internals = std::make_shared<InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1)});
    return std::make_shared<InternalCoordinateChart>(internals, anchor);
}

double forceToleranceAboveVarianceTrace(const double force_variance_trace)
{
    double tolerance = std::sqrt(std::max(force_variance_trace, 0.0));
    if (!(tolerance > 0.0))
        tolerance = std::sqrt(std::numeric_limits<double>::min());
    while (!(force_variance_trace < tolerance * tolerance))
        tolerance =
            std::nextafter(tolerance, std::numeric_limits<double>::infinity());
    return tolerance;
}

double varianceThresholdAbove(const double variance)
{
    double threshold = std::max(std::abs(variance), 0.0);
    if (!(threshold > 0.0)) threshold = std::numeric_limits<double>::min();
    while (!(variance < threshold))
        threshold =
            std::nextafter(threshold, std::numeric_limits<double>::infinity());
    return threshold;
}

void initializeDimerForFirstStepTrustTest(
    atmd::AtomicDimer& dimer, const double force_tolerance = 0.05,
    const bool assume_many_iterations = false,
    const double es_threshold = 1e-14,
    const gpr::Index_t inner_iteration_limit = 2, int report_level = 0)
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
    params.num_iter.value = inner_iteration_limit;
    params.islarge_num_iter.value = assume_many_iterations ? 1 : 0;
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
    params.es_threshold.value = es_threshold;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    params.rot_opt.value = "lbfgs";
    params.use_prune.value = false;
    if (report_level != 0) params.report_level.value = report_level;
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

gpr::AtomsConfiguration makeSingleTypeConfig(const gpr::Coord& positions)
{
    const Eigen::Index n_atoms = positions.cols() / 3;
    gpr::AtomsConfiguration config;
    config.positions = positions;
    config.is_frozen.resize(1, n_atoms);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, n_atoms);
    for (Eigen::Index atom = 0; atom < n_atoms; ++atom)
        config.id(0, atom) = static_cast<int>(atom);
    config.type.resize(1, n_atoms);
    config.type.setZero();
    config.atomicNrs.resize(1, n_atoms);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, n_atoms);
    config.pairtype.setZero();
    config.n_pt = 1;
    config.atoms_mov.resize(n_atoms);
    config.atoms_mov.type.resize(1, n_atoms);
    config.atoms_mov.type.setZero();
    for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
        gpr::coord::set(config.atoms_mov.positions, 0, atom,
                        {positions(0, 3 * atom + 0), positions(0, 3 * atom + 1),
                         positions(0, 3 * atom + 2)});
    }
    return config;
}

void appendTriatomicQuadraticObservation(gpr::Observation& observed_data,
                                         const gpr::Coord& reference,
                                         const Eigen::VectorXd& displacement)
{
    gpr::Observation obs;
    obs.R.resize(1, reference.cols());
    obs.R.row(0) = reference.row(0) + displacement.transpose();

    Eigen::VectorXd curvature(reference.cols());
    curvature << -1.7, 0.8, 1.2, 1.9, -0.6, 0.7, 0.5, 1.4, -0.9;
    const Eigen::VectorXd gradient = curvature.cwiseProduct(displacement);

    obs.E.resize(1, 1);
    obs.E(0, 0) = 0.5 * displacement.dot(gradient);
    obs.G.resize(1, reference.cols());
    obs.G.row(0) = gradient.transpose();
    observed_data.append(obs);
}

class StablePosteriorVarianceScope {
public:
    explicit StablePosteriorVarianceScope(const bool enabled)
        : previous_(gpr::linalg::stablePosteriorVarianceEnabled())
    {
        gpr::linalg::configureStablePosteriorVariance(enabled);
    }
    ~StablePosteriorVarianceScope()
    {
        gpr::linalg::configureStablePosteriorVariance(previous_);
    }
    StablePosteriorVarianceScope(const StablePosteriorVarianceScope&) = delete;
    StablePosteriorVarianceScope& operator=(
        const StablePosteriorVarianceScope&) = delete;

private:
    bool previous_;
};

void initializeTriatomicDimerForHssvdTest(
    atmd::AtomicDimer& dimer, const gpr::Coord& positions,
    gpr::GaussianProcessRegression* external_gp = nullptr,
    const gpr::Observation* init_obs_override = nullptr,
    const gpr::Observation* init_mid_override = nullptr)
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.num_iter.value = 2;
    params.num_bigiter.value = 1;
    params.num_iter_rot_gp.value = 0;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
    params.gp_sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-8;
    params.sigma2.value = 1e-8;
    params.magnSigma2.value = 1.0;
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
    params.es_threshold.value = 1e-14;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    params.use_prune.value = false;

    gpr::Coord orient(1, positions.cols());
    orient.setZero();
    orient(0, 3) = 1.0;
    orient(0, 6) = -1.0;
    orient /= orient.norm();

    gpr::Observation init_obs;
    gpr::Observation init_mid;
    init_mid.R = positions;
    if (init_obs_override != nullptr) init_obs = *init_obs_override;
    if (init_mid_override != nullptr) init_mid = *init_mid_override;
    gpr::AtomsConfiguration config = makeSingleTypeConfig(positions);
    if (external_gp != nullptr) {
        external_gp->initialize(params, config);
        dimer.attachExternalGP(external_gp);
    }
    dimer.initialize(params, init_obs, init_mid, orient, config);
}

}  // namespace

AtomicDimerTest::AtomicDimerTest()
{
    dimer.setHdf5TracePath("gpridge_atomic_dimer_test_out.h5");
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

bool AtomicDimerTest::projectInterAtomicTrustBoundaryForTest(
    const gpr::Coord& R_current, const gpr::Coord& R_trial,
    const gpr::Coord& R_all, gpr::Coord& R_projected)
{
    return dimer.projectInterAtomicTrustBoundary(R_current, R_trial, R_all,
                                                 R_projected);
}

bool AtomicDimerTest::limitTranslationAtSeed(const gpr::Coord& seed,
                                             const gpr::Coord& current,
                                             gpr::Coord& proposed)
{
    gpr::Observation start;
    start.R = seed;
    dimer.recordContactReferences(start);
    dimer.ratio_at_limit = 0.4;
    gpr::LBFGSInfo history;
    return dimer.limitTranslation(current, history, proposed);
}

bool AtomicDimerTest::retractTranslationForTest(const gpr::Coord& current,
                                                gpr::Coord& proposed)
{
    return dimer.retractTranslation(current, proposed);
}

TEST_F(AtomicDimerTest, RepeatedCompressionRetainsTheSeedDistanceFloor)
{
    gpr::Observation middle;
    middle.R = gpr::Coord::Zero(1, 6);
    middle.R(0, 5) = 3.0;
    middle.E = gpr::FieldMatrixd::Zero(1, 1);
    middle.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 5) = 1.0;
    initializeDimerForStartPathTest(dimer, 0, middle, orientation);
    const gpr::Coord seed = middle.R;
    gpr::Coord current = seed;
    const double floor = 0.4 * 3.0;
    for (int i = 0; i < 30; ++i) {
        gpr::Coord proposed = current;
        proposed(0, 2) += 0.4;
        proposed(0, 5) -= 0.4;
        limitTranslationAtSeed(seed, current, proposed);
        EXPECT_GE(
            (proposed.block<1, 3>(0, 0) - proposed.block<1, 3>(0, 3)).norm(),
            floor);
        current = proposed;
    }
    EXPECT_NEAR((current.block<1, 3>(0, 0) - current.block<1, 3>(0, 3)).norm(),
                floor, 1e-12);
    gpr::Coord proposed = current;
    proposed(0, 2) -= 0.1;
    proposed(0, 5) += 0.1;
    limitTranslationAtSeed(seed, current, proposed);
    EXPECT_GT((proposed.block<1, 3>(0, 0) - proposed.block<1, 3>(0, 3)).norm(),
              floor);
}

// The seed's shortest pair (H-H at 0.74 A) gives a scalar floor of 0.296 A;
// the ZBL prior's repulsion onset for H-H is 0.465 A, and the translation
// stops there instead.
TEST_F(AtomicDimerTest, CompressionRetainsTheElementPairFloor)
{
    gpr::Observation middle;
    middle.R = gpr::Coord::Zero(1, 6);
    middle.R(0, 5) = 0.74;
    middle.E = gpr::FieldMatrixd::Zero(1, 1);
    middle.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 5) = 1.0;
    initializeDimerForStartPathTest(dimer, 0, middle, orientation);
    const gpr::Coord seed = middle.R;
    const double onset = gpr::priors::ZBLPriorMean::repulsionOnsetRadius(1, 1);
    ASSERT_GT(onset, 0.4 * 0.74);
    gpr::Coord current = seed;
    for (int i = 0; i < 20; ++i) {
        gpr::Coord proposed = current;
        proposed(0, 2) += 0.05;
        proposed(0, 5) -= 0.05;
        limitTranslationAtSeed(seed, current, proposed);
        EXPECT_GE(
            (proposed.block<1, 3>(0, 0) - proposed.block<1, 3>(0, 3)).norm(),
            onset - 1e-12);
        current = proposed;
    }
    EXPECT_NEAR((current.block<1, 3>(0, 0) - current.block<1, 3>(0, 3)).norm(),
                onset, 1e-12);
    // Unknown atomic numbers fall back to the seed scalar bound.
    dimer.atoms_config.atomicNrs.setZero();
    current = seed;
    for (int i = 0; i < 20; ++i) {
        gpr::Coord proposed = current;
        proposed(0, 2) += 0.05;
        proposed(0, 5) -= 0.05;
        limitTranslationAtSeed(seed, current, proposed);
        current = proposed;
    }
    EXPECT_NEAR((current.block<1, 3>(0, 0) - current.block<1, 3>(0, 3)).norm(),
                0.4 * 0.74, 1e-12);
}

// An Ar-labelled Lennard-Jones dimer (sigma = 1 A) starts at 1.12 A, inside
// the 1.59 A covalent Ar-Ar onset. The start is a geometry the potential
// treats as ordinary, so the floor takes its scale from it (0.75 x 1.12 A)
// and a modest compression is not refused.
TEST_F(AtomicDimerTest, CompressionOfAnArgonContactFollowsTheStartGeometry)
{
    const double contact = std::pow(2.0, 1.0 / 6.0);
    gpr::Observation middle;
    middle.R = gpr::Coord::Zero(1, 6);
    middle.R(0, 5) = contact;
    middle.E = gpr::FieldMatrixd::Zero(1, 1);
    middle.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 5) = 1.0;
    initializeDimerForStartPathTest(dimer, 0, middle, orientation);
    dimer.atoms_config.atomicNrs.setConstant(18);
    ASSERT_GT(gpr::priors::ZBLPriorMean::repulsionOnsetRadius(18, 18), contact);
    const gpr::Coord seed = middle.R;
    gpr::Coord proposed = seed;
    proposed(0, 2) += 0.05;
    proposed(0, 5) -= 0.05;
    limitTranslationAtSeed(seed, seed, proposed);
    EXPECT_NEAR(
        (proposed.block<1, 3>(0, 0) - proposed.block<1, 3>(0, 3)).norm(),
        contact - 0.1, 1e-12);
    gpr::Coord current = seed;
    for (int i = 0; i < 20; ++i) {
        proposed = current;
        proposed(0, 2) += 0.05;
        proposed(0, 5) -= 0.05;
        limitTranslationAtSeed(seed, current, proposed);
        current = proposed;
    }
    EXPECT_NEAR((current.block<1, 3>(0, 0) - current.block<1, 3>(0, 3)).norm(),
                0.75 * contact, 1e-12);
}

// Seed observations never calibrate the floor: an archive can hold the
// collapsed contact an earlier search measured (H-H at 0.3 A here), and
// letting it loosen the floor would admit exactly what the floor blocks.
TEST_F(AtomicDimerTest, CompressedSeedRowDoesNotLoosenTheContactFloor)
{
    gpr::Observation middle;
    middle.R = gpr::Coord::Zero(1, 6);
    middle.R(0, 5) = 0.74;
    middle.E = gpr::FieldMatrixd::Zero(1, 1);
    middle.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 5) = 1.0;
    initializeDimerForStartPathTest(dimer, 0, middle, orientation);
    gpr::Observation collapsed = middle;
    collapsed.R(0, 5) = 0.3;
    seedArchiveForTest(collapsed, 1);
    const double onset = gpr::priors::ZBLPriorMean::repulsionOnsetRadius(1, 1);
    const gpr::Coord seed = middle.R;
    gpr::Coord current = seed;
    for (int i = 0; i < 20; ++i) {
        gpr::Coord proposed = current;
        proposed(0, 2) += 0.05;
        proposed(0, 5) -= 0.05;
        limitTranslationAtSeed(seed, current, proposed);
        current = proposed;
    }
    EXPECT_NEAR((current.block<1, 3>(0, 0) - current.block<1, 3>(0, 3)).norm(),
                onset, 1e-12);
}

TEST_F(AtomicDimerTest, TranslationRetractsAClashOntoTheInternalChart)
{
    gpr::Observation middle;
    middle.R = gpr::Coord::Zero(1, 6);
    middle.R(0, 3) = 1.5;
    middle.E = gpr::FieldMatrixd::Zero(1, 1);
    middle.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 3) = 1.0;
    initializeDimerForStartPathTest(dimer, 0, middle, orientation);
    gpr::Coord proposed = middle.R;
    proposed(0, 3) = 0.1;
    ASSERT_TRUE(retractTranslationForTest(middle.R, proposed));
    const double bond =
        (proposed.block<1, 3>(0, 0) - proposed.block<1, 3>(0, 3)).norm();
    EXPECT_GE(bond, 1.5 - 0.2 - 1.0e-9);
    EXPECT_LE(bond, 1.5 + 1.0e-9);
}

TEST_F(AtomicDimerTest, ZeroTranslationKeepsTheCycleCertificate)
{
    gpr::Coord current = gpr::Coord::Zero(1, 6);
    current(0, 3) = 1.5;
    gpr::Coord proposed = current;

    EXPECT_TRUE(retractTranslationForTest(current, proposed));
    EXPECT_TRUE((proposed.array() == current.array()).all());
}

void AtomicDimerTest::setObservedDataAndFitGPR(
    const gpr::Observation& observed_data)
{
    dimer.all_obs = observed_data;
    dimer.markObservedDataChanged();
    dimer.gpr_model->setHyperparameters(dimer.all_obs, dimer.atoms_config, true,
                                        true, true);
    dimer.gpr_model->updateModelWithFullData(dimer.all_obs);
}

bool AtomicDimerTest::maybeSkipAccurateViaVariance(gpr::Observation& obs)
{
    return dimer.maybeSkipAccurateViaVariance(obs);
}

gpr::Coord AtomicDimerTest::lowestModeFromGradientJacobian(
    const gpr::FieldMatrixd& gradient_jacobian, const gpr::Coord& R) const
{
    return dimer.lowestModeFromGradientJacobian(gradient_jacobian, R);
}

gpr::Coord AtomicDimerTest::estimateLowestModeFromGP(const gpr::Coord& R)
{
    return dimer.estimateLowestModeFromGP(R);
}

gpr::Coord AtomicDimerTest::estimateLowestModeFromGP(
    const gpr::Coord& R, const gpr::Coord& seed_orient)
{
    return dimer.estimateLowestModeFromGP(R, &seed_orient);
}

std::pair<gpr::Coord, double>
AtomicDimerTest::estimateLowestModeAndCurvatureFromGP(
    const gpr::Coord& R, const gpr::Coord& seed_orient)
{
    return dimer.estimateLowestModeAndCurvatureFromGP(R, &seed_orient);
}

double AtomicDimerTest::calculateCurvatureForTest(
    const gpr::Coord& orient, const gpr::Observation& approx_obs)
{
    return dimer.calculateCurvature(orient, approx_obs, true);
}

double AtomicDimerTest::performRotationAndTranslationWithGPR(
    const double stop_dimer_gp, gpr::Observation& middle_point,
    gpr::Coord& orient, gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
    gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
    gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
    const size_t& outer_iter_idx)
{
    bool require_midpoint_oracle = false;
    return dimer.performRotationAndTranslationWithGPR(
        stop_dimer_gp, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1,
        outer_iter_idx, require_midpoint_oracle);
}

void AtomicDimerTest::expectFirstSurrogateActionPreviewMatchesExecutedStep(
    bool use_hssvd)
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, false, 1e-14,
                                         /*inner_iteration_limit=*/0);
    dimer.setUseHssvdAnalyticCurvature(use_hssvd);
    if (use_hssvd) {
        dimer.setHssvdModeSelectionPolicy(
            atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative);
        dimer.setPreserveInitialAlignmentReference(true);
    }

    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.5);
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient.normalize();

    const atmd::DimerSurrogateActionCertificate preview =
        dimer.previewFirstSurrogateAction(middle_point, orient);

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
    const atmd::DimerSurrogateActionCertificate& executed =
        dimer.getFirstSurrogateActionCertificate();

    ASSERT_TRUE(preview.valid);
    ASSERT_TRUE(executed.valid);
    EXPECT_EQ(preview.termination, executed.termination);
    EXPECT_EQ(preview.proposal_action, executed.proposal_action);
    EXPECT_EQ(preview.residual_action, executed.residual_action);
    EXPECT_EQ(std::signbit(preview.curvature),
              std::signbit(executed.curvature));
    ASSERT_EQ(preview.mode.size(), executed.mode.size());
    EXPECT_NEAR(std::abs(gpr::field::flatDot(preview.mode, executed.mode)), 1.0,
                1e-12);
}

void AtomicDimerTest::verifyTranslationHistoryResetsAtPhaseBoundary()
{
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Observation observations;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observations, z);
    setObservedDataAndFitGPR(observations);

    gpr::Coord mode(1, 6);
    mode << 0.0, 0.0, -1.0, 0.0, 0.0, 1.0;
    mode.normalize();
    gpr::Coord origin(1, 6);
    origin << 0.0, 0.0, 0.0, 0.0, 0.0, 3.0;
    gpr::Observation midpoint;
    midpoint.R = origin + 0.2 * mode;
    const auto assign_gradient = [&] {
        const gpr::Coord displacement = midpoint.R - origin;
        midpoint.G = -2.0 * gpr::field::flatDot(displacement, mode) * mode;
    };
    assign_gradient();
    const gpr::Observation restart = midpoint;
    gpr::Coord step;
    gpr::LBFGSInfo warm_history;
    dimer.translateDimer(midpoint, mode, midpoint, -2.0, warm_history, step);
    midpoint.R = step;
    assign_gradient();
    dimer.translateDimer(midpoint, mode, midpoint, -2.0, warm_history, step);

    midpoint = restart;
    gpr::Coord latest, previous, latest_mode, previous_mode;
    gpr::Index_t esmax = 0, es1 = 0;
    performRotationAndTranslationWithGPR(
        std::numeric_limits<double>::max(), midpoint, mode, latest, previous,
        latest_mode, previous_mode, step, esmax, es1, 1);
    ASSERT_TRUE(midpoint.R.isApprox(restart.R, 1e-14));

    gpr::LBFGSInfo fresh_history;
    dimer.translateDimer(midpoint, mode, midpoint, -2.0, fresh_history, step);
    const gpr::Coord expected = restart.R + 0.01 * restart.G;
    EXPECT_LT((step - expected).norm(), 1e-12)
        << "The first step of a GP phase must not use another phase's secants";
}

void AtomicDimerTest::verifyKappaSaddleRefinement()
{
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Coord mode(1, 6);
    mode << 0.0, 0.0, -1.0, 0.0, 0.0, 1.0;
    mode.normalize();
    gpr::Coord translation(1, 6);
    translation << 1.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    translation.normalize();
    const gpr::Coord origin = dimer.atoms_config.positions;

    for (const bool periodic: {false, true}) {
        {
            SCOPED_TRACE(::testing::Message() << "periodic=" << periodic);
            for (int axis = 0; axis < 3; ++axis)
                dimer.atoms_config.cell[4 * axis] = periodic ? 30.0 : 0.0;
            dimer.kappa_dimer_beta_ = 0.0;
            gpr::LBFGSInfo history;
            dimer.resetTranslationHistory(history);
            gpr::Observation midpoint;
            midpoint.R = origin + 0.2 * mode;
            midpoint.G = -0.4 * mode;
            gpr::Coord step;
            dimer.translateDimer(midpoint, mode, midpoint, -2.0, history, step);
            midpoint.R = step;
            const gpr::Coord displacement = midpoint.R - origin;
            midpoint.G = -2.0 * gpr::field::flatDot(displacement, mode) * mode;
            dimer.translateDimer(midpoint, mode, midpoint, -2.0, history, step);

            // Negative curvature uses the ordinary dimer force. The
            // contour solver is not called.
            dimer.kappa_dimer_beta_ = 5.0;
            dimer.kappa_dimer_client_ =
                std::make_unique<gpr::neb::RgsaddleClient>();
            midpoint.R = origin;
            midpoint.G = 0.03 * mode + 2.0 * translation;
            ASSERT_NO_THROW(dimer.translateDimer(midpoint, mode, midpoint, -2.0,
                                                 history, step));
            const gpr::Coord expected = origin + 0.0003 * mode;
            EXPECT_LT((step - expected).norm(), 1e-12)
                << "Saddle refinement uses the projected ordinary force and "
                   "fresh translation history";
            EXPECT_EQ(dimer.getTotalForceCalls(), 0u);

            // The switch is the sign of the dimer curvature alone: a large
            // gradient at negative curvature is still on the ridge.
            midpoint.G = 0.2 * mode;
            ASSERT_NO_THROW(dimer.translateDimer(midpoint, mode, midpoint, -2.0,
                                                 history, step));
            EXPECT_EQ(dimer.getTotalForceCalls(), 0u);
            // Positive curvature asks the linked library for the contour
            // force. Free space returns that step. The periodic cell
            // refuses the solve, and the step stays the plain translation.
            midpoint.G = 0.03 * mode;
            gpr::LBFGSInfo refused_history;
            dimer.resetTranslationHistory(refused_history);
            ASSERT_NO_THROW(dimer.translateDimer(midpoint, mode, midpoint, 2.0,
                                                 refused_history, step));
            dimer.kappa_dimer_beta_ = 0.0;
            gpr::LBFGSInfo plain_history;
            dimer.resetTranslationHistory(plain_history);
            gpr::Coord plain_step;
            dimer.translateDimer(midpoint, mode, midpoint, 2.0, plain_history,
                                 plain_step);
            if (periodic) {
                EXPECT_LT((step - plain_step).norm(), 1e-12)
                    << "A refused kappa force takes the plain dimer step";
            } else {
                gpr::Coord contour(1, 6);
                contour << 0.0, 0.0, -0.00021213203435596428, 0.0, 0.0,
                    3.5002121320343558;
                EXPECT_LT((step - contour).norm(), 1e-12)
                    << "The linked kappa force is the contour step";
            }
            EXPECT_EQ(dimer.getTotalForceCalls(), 0u);
        }
    }
}

std::size_t AtomicDimerTest::performPureWithInitialApproxPredictDeltaForTest(
    const gpr::Coord& R, gpr::Coord& orient)
{
    return performPureWithApproxOrientCallDeltasForTest(R, orient, orient)
        .first;
}

std::size_t AtomicDimerTest::performPureWithApproxOrientPredictDeltaForTest(
    const gpr::Coord& R, const gpr::Coord& approx_orient, gpr::Coord& orient)
{
    return performPureWithApproxOrientCallDeltasForTest(R, approx_orient,
                                                        orient)
        .first;
}

std::size_t AtomicDimerTest::performPureWithInitialApproxHssvdHvpDeltaForTest(
    const gpr::Coord& R, gpr::Coord& orient)
{
    return performPureWithApproxOrientCallDeltasForTest(R, orient, orient)
        .second;
}

std::size_t AtomicDimerTest::performPureWithCertifiedApproxHssvdHvpDeltaForTest(
    const gpr::Coord& R, gpr::Coord& orient)
{
    dimer.setProfilePhaseTiming(true);
    gpr::Observation middle_point;
    middle_point.R = R;

    gpr::Observation approx_obs;
    approx_obs.R = R;
    gpr::Coord image1;
    dimer.updateLocation(orient, R, image1);
    gpr::field::appendRows(approx_obs.R, image1);
    approx_obs.G.resize(2, R.cols());
    approx_obs.G.row(0).setZero();
    approx_obs.G.row(1) = orient.row(0);
    approx_obs.E.resize(1, 2);
    approx_obs.E.setZero();

    gpr::LBFGSInfo rot_info;
    rot_info.clear();
    rot_info.num_cg_iter = R.cols();
    rot_info.num_lbfgs_iter = R.cols();
    gpr::LBFGSInfo trans_info;
    trans_info.clear();
    trans_info.num_cg_iter = R.cols();
    trans_info.num_lbfgs_iter = R.cols();

    const auto hvp_before =
        dimer.getGPRModel()->getHssvdHessianVectorCallsForTesting();
    gpr::Coord R_new;
    (void)dimer.performRotationAndTranslationPure(
        middle_point, approx_obs, orient, R_new, rot_info, trans_info);
    const auto hvp_after =
        dimer.getGPRModel()->getHssvdHessianVectorCallsForTesting();
    return hvp_after - hvp_before;
}

std::pair<std::size_t, std::size_t>
AtomicDimerTest::performPureWithInitialApproxModelPotentialAndHvpDeltasForTest(
    const gpr::Coord& R, gpr::Coord& orient)
{
    dimer.setProfilePhaseTiming(true);
    gpr::Observation middle_point;
    middle_point.R = R;

    gpr::Observation approx_obs;
    approx_obs.R = R;
    gpr::Coord image1;
    dimer.updateLocation(orient, R, image1);
    gpr::field::appendRows(approx_obs.R, image1);
    dimer.calculateApproximatePotential(approx_obs);

    gpr::LBFGSInfo rot_info;
    rot_info.clear();
    rot_info.num_cg_iter = R.cols();
    rot_info.num_lbfgs_iter = R.cols();
    gpr::LBFGSInfo trans_info;
    trans_info.clear();
    trans_info.num_cg_iter = R.cols();
    trans_info.num_lbfgs_iter = R.cols();

    auto* gp = dimer.getGPRModel();
    const auto potential_before =
        static_cast<std::size_t>(gp->getNumberOfPotentialCalls());
    const auto hvp_before = gp->getHssvdHessianVectorCallsForTesting();
    gpr::Coord R_new;
    (void)dimer.performRotationAndTranslationPure(
        middle_point, approx_obs, orient, R_new, rot_info, trans_info);
    const auto potential_after =
        static_cast<std::size_t>(gp->getNumberOfPotentialCalls());
    const auto hvp_after = gp->getHssvdHessianVectorCallsForTesting();
    return {potential_after - potential_before, hvp_after - hvp_before};
}

std::pair<std::size_t, std::size_t>
AtomicDimerTest::performPureWithApproxOrientCallDeltasForTest(
    const gpr::Coord& R, const gpr::Coord& approx_orient, gpr::Coord& orient)
{
    dimer.setProfilePhaseTiming(true);
    gpr::Observation middle_point;
    middle_point.R = R;

    gpr::Observation approx_obs;
    approx_obs.R = R;
    gpr::Coord image1;
    dimer.updateLocation(approx_orient, R, image1);
    gpr::field::appendRows(approx_obs.R, image1);
    dimer.calculateApproximatePotential(approx_obs);

    gpr::LBFGSInfo rot_info;
    rot_info.clear();
    rot_info.num_cg_iter = R.cols();
    rot_info.num_lbfgs_iter = R.cols();
    gpr::LBFGSInfo trans_info;
    trans_info.clear();
    trans_info.num_cg_iter = R.cols();
    trans_info.num_lbfgs_iter = R.cols();

    const auto calls_before =
        static_cast<std::size_t>(dimer.gp_predict_mean_calls_);
    const auto hvp_before =
        dimer.getGPRModel()->getHssvdHessianVectorCallsForTesting();
    gpr::Coord R_new;
    (void)dimer.performRotationAndTranslationPure(
        middle_point, approx_obs, orient, R_new, rot_info, trans_info);
    const auto calls_after =
        static_cast<std::size_t>(dimer.gp_predict_mean_calls_);
    const auto hvp_after =
        dimer.getGPRModel()->getHssvdHessianVectorCallsForTesting();
    return {calls_after - calls_before, hvp_after - hvp_before};
}

void AtomicDimerTest::setGPRRotationToleranceForTest(double angle)
{
    dimer.stop_citeria_gpr.angle_rotation = angle;
}

bool AtomicDimerTest::checkRotationalConvergenceForTest(
    const gpr::Coord& orient, const gpr::Coord& orient_old,
    double stop_criteria)
{
    return dimer.checkRotationalConvergence(orient, orient_old, stop_criteria);
}

void AtomicDimerTest::setGPRRotationIterationsForTest(gpr::Index_t iterations)
{
    dimer.max_iter_relax_rot.inner = iterations;
}

void AtomicDimerTest::setDimerForceToleranceForTest(double force)
{
    dimer.stop_citeria_dimer.force = force;
}

double AtomicDimerTest::initialRotationStopCriterionForTest() const
{
    return dimer.initialRotationStopCriterion();
}

bool AtomicDimerTest::shouldAbortDegenerateProbeBurst(
    gpr::Index_t consecutive_probes, double alignment_abort_tol)
{
    dimer.consecutive_degenerate_probes_ = consecutive_probes;
    dimer.alignment_abort_tol_ = alignment_abort_tol;
    return dimer.shouldAbortDegenerateProbeBurst();
}

bool AtomicDimerTest::appendObservationIfInformativeForTest(
    const gpr::Observation& observed_data)
{
    return dimer.appendObservationIfInformative(observed_data);
}

void AtomicDimerTest::appendConvergenceCertificateObservationForTest(
    const gpr::Observation& observed_data)
{
    dimer.appendConvergenceCertificateObservation(observed_data);
}

double AtomicDimerTest::effectiveEmdDedupThresholdForTest() const
{
    return dimer.effectiveEmdDedupThreshold();
}

void AtomicDimerTest::setEmdDedupThresholdForTest(double threshold)
{
    dimer.emd_dedup_threshold_ = threshold;
}

void AtomicDimerTest::setLatestModeCurvatureFromDimerScaleForTest()
{
    dimer.latest_mode_curvature_ =
        dimer.stop_citeria_dimer.force / dimer.emd_dedup_threshold_;
}

gpr::Index_t AtomicDimerTest::consecutiveDegenerateProbesForTest() const
{
    return dimer.consecutive_degenerate_probes_;
}

void AtomicDimerTest::setObservedDataForOptimizationTest(
    const gpr::Observation& observed_data)
{
    dimer.all_obs = observed_data;
    dimer.markObservedDataChanged();
    dimer.gpr_model->setHyperparameters(dimer.all_obs, dimer.atoms_config, true,
                                        true, true);
    dimer.setProfilePhaseTiming(true);
}

bool AtomicDimerTest::hasOptimizedCurrentObservedDataForTest() const
{
    return dimer.hasOptimizedCurrentObservedData();
}

void AtomicDimerTest::optimizeGPRModelForTest()
{
    dimer.optimizeGPRModel();
}

void AtomicDimerTest::synchronizeObservedDataForTest()
{
    dimer.synchronizeObservedData();
}

gpr::Index_t AtomicDimerTest::gpOptimizeCallsForTest() const
{
    return dimer.gp_optimize_calls_;
}

void AtomicDimerTest::appendPhaseRecordForTest(double curvature)
{
    atmd::AtomicDimer::DimerPhaseRecord record;
    record.curvature = curvature;
    dimer.phase_history_.push_back(record);
}

void AtomicDimerTest::assignFinalResultsForTest(
    const gpr::Observation& middle_point)
{
    dimer.assignFinalResults(middle_point, {0.0, gpr::Coord{}});
}

void AtomicDimerTest::clearDimerForTest()
{
    dimer.clear();
}

void AtomicDimerTest::verifyCurvatureStateReset(bool clear)
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer, 0.05);
    dimer.last_certificate_hessian_ = -Eigen::MatrixXd::Identity(6, 6);
    dimer.last_certificate_positions_ = dimer.atoms_config.positions;
    dimer.configured_force_criterion_ = 0.05;
    dimer.last_certificate_force_target_ = 0.001;
    dimer.stop_citeria_dimer.force = 0.001;
    if (clear) {
        dimer.clear();
        EXPECT_EQ(dimer.last_certificate_hessian_.size(), 0);
        EXPECT_EQ(dimer.last_certificate_positions_.size(), 0);
        EXPECT_FALSE(std::isfinite(dimer.configured_force_criterion_));
        EXPECT_FALSE(std::isfinite(dimer.last_certificate_force_target_));
        return;
    }
    initializeDimerForFirstStepTrustTest(dimer, 0.2);
    EXPECT_EQ(dimer.last_certificate_hessian_.size(), 0);
    EXPECT_EQ(dimer.last_certificate_positions_.size(), 0);
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_dimer.force, 0.2);
    EXPECT_FALSE(std::isfinite(dimer.last_certificate_force_target_));
    dimer.setRejectHigherIndexSurrogateConvergence(false);
    // An independent execution also discards an inherited curvature prior.
    dimer.last_certificate_hessian_ = -Eigen::MatrixXd::Identity(6, 6);
    dimer.last_certificate_positions_ = dimer.atoms_config.positions;
    pot::PotentialWrapper potential([](long n, const double* R, const int*,
                                       double* force, double* energy, double*,
                                       const double*) {
        const double displacement = R[5] - R[2] - 3.6;
        *energy = -0.5 * displacement * displacement;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = -displacement;
        force[5] = displacement;
    });
    dimer.execute(potential);
    EXPECT_EQ(dimer.last_certificate_hessian_.size(), 0);
    EXPECT_EQ(dimer.last_certificate_positions_.size(), 0);
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_dimer.force, 0.2);
    EXPECT_TRUE(dimer.getConverged());
    // The initial true force is already inside this search's tolerance, so
    // no curvature sample is taken.
    EXPECT_FALSE(dimer.getLatestModeCurvature() < 0.0);
}

TEST_F(AtomicDimerTest, ClearDropsCurvatureHistory)
{
    verifyCurvatureStateReset(true);
}

TEST_F(AtomicDimerTest, ReinitializedSearchUsesItsOwnForceTolerance)
{
    verifyCurvatureStateReset(false);
}

TEST_F(AtomicDimerTest, ExecuteRestoresTheCallersScgFallbackPolicy)
{
    initializeRecoveryCommunicator();
    for (const bool prior: {true, false}) {
        atmd::AtomicDimer search;
        initializeDimerForFirstStepTrustTest(search, 0.2);
        search.setRejectHigherIndexSurrogateConvergence(false);
        auto* model = search.getGPRModel();
        ASSERT_NE(model, nullptr);
        model->setRequireScgFallbackImprovement(prior);
        pot::PotentialWrapper potential([](long n, const double* R, const int*,
                                           double* force, double* energy,
                                           double*, const double*) {
            const double displacement = R[5] - R[2] - 3.6;
            *energy = -0.5 * displacement * displacement;
            std::fill(force, force + 3 * n, 0.0);
            force[2] = -displacement;
            force[5] = displacement;
        });
        search.execute(potential);
        EXPECT_EQ(model->requiresScgFallbackImprovement(), prior)
            << "prior=" << prior;
    }
}

void AtomicDimerTest::evaluateInitialMidpointForTest(
    gpr::Observation& midpoint, pot::PotentialWrapper& potential)
{
    dimer.evaluateAccurateEnergyAndForceAtMidPoint(midpoint, potential);
}

void AtomicDimerTest::purchaseSecantConsistencyForTest(
    const gpr::Coord& reference, pot::PotentialWrapper& potential)
{
    dimer.secant_hessian_ =
        gpr::optim::SecantHessian(gpr::optim::SecantHessianMethod::SR1);
    const Eigen::Index dof = reference.cols();
    Eigen::VectorXd first = reference.row(0).transpose();
    Eigen::VectorXd second = first;
    second(0) += 0.1;
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(dof);
    Eigen::VectorXd changed = zero;
    changed(0) = 1.0;
    EXPECT_FALSE(dimer.secant_hessian_.observe(first, zero, 0.0));
    EXPECT_TRUE(dimer.secant_hessian_.observe(second, changed, 0.05));
    dimer.secant_pairs_checked_ = 0;
    dimer.purchaseSecantConsistency(potential);
}

void AtomicDimerTest::verifyInitialRotationResidualFit()
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.T_dimer.value = 0.05;
    params.T_anglerot_init.value = 0.01;
    params.T_anglerot_gp.value = 0.01;
    params.magnSigma2.value = 1.2;
    params.constSigma2.value = 0.3;
    params.sigma2.value = params.gp_sigma2.value = 1e-6;
    params.jitter_sigma2.value = 0.0;
    params.prior_mu.value = 0.0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1.0;
    params.max_iter.value = 0;
    params.optimization_alg.value = "SCG_opt";
    params.tolerance_func.value = params.tolerance_sol.value = 0.01;
    params.lambda_limit.value = 1e20;
    params.lambda.value = 10.0;
    gpr::Observation old;
    old.R = gpr::Coord::Zero(1, 6);
    old.R(0, 3) = 0.9;
    old.E = gpr::EigenMatrix::Zero(1, 1);
    old.G = gpr::Coord::Zero(1, 6);
    gpr::AtomsConfiguration configuration;
    configuration.positions = old.R;
    configuration.atoms_mov.positions = old.R;
    configuration.atoms_mov.type.setZero(1, 2);
    configuration.type.setZero(1, 2);
    configuration.atomicNrs.setOnes(1, 2);
    configuration.is_frozen.setConstant(1, 2, MOVING_ATOM);
    configuration.id.resize(1, 2);
    configuration.id << 0, 1;
    configuration.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    configuration.n_pt = 1;
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 3) = 1.0;
    gpr::GaussianProcessRegression model;
    model.initialize(params, configuration);
    dimer.attachExternalGP(&model);
    dimer.initialize(params, old, old, orientation, configuration);
    model.setDisableOutputNormalization(true);
    model.setHssvdBackend(false);
    model.setActivePosteriorRefits(true);
    model.setHyperparameters(old, configuration, true, true, true);
    model.optimize(old);
    ASSERT_FALSE(model.failedOptim());
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = old.E;
    const auto rebuilds = model.fullDataRebuildsForTesting();
    const auto theta = model.getSexpAtCovarianceFunction().combineParameters();
    pot::PotentialWrapper potential([](long, const double* R, const int*,
                                       double* F, double* E, double*,
                                       const double*) {
        const double dx = R[3] - R[0] - 0.9;
        const double dy = R[4] - R[1];
        E[0] = 10 * dx * dy;
        std::fill(F, F + 6, 0.0);
        F[0] = 10 * dy;
        F[3] = -10 * dy;
        F[1] = 10 * dx;
        F[4] = -10 * dx;
    });
    gpr::Observation midpoint;
    midpoint.R = old.R;
    midpoint.R(0, 3) = 0.91;
    dimer.evaluateAccurateEnergyAndForce(midpoint, potential, false);
    dimer.image1.R = old.R;
    dimer.image1.R(0, 3) = 0.92;
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, potential, false);
    ASSERT_EQ(dimer.all_obs.R.rows(), 3);
    ASSERT_EQ(dimer.all_obs.E.size(), 3);
    ASSERT_EQ(dimer.all_obs.G.rows(), 3);
    EXPECT_NEAR(midpoint.G(0, 4), 0.1, 1e-13);
    dimer.use_gpr_initial_rotations_ = true;
    dimer.max_iter_init_rot.outer = 1;
    dimer.max_iter_init_rot.inner = 0;
    dimer.performInitialRotations(midpoint, orientation, potential);
    ASSERT_TRUE(model.hasActivePosterior());
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ((model.getSexpAtCovarianceFunction().combineParameters() - theta)
                  .norm(),
              0.0);
    gpr::Observation prediction;
    prediction.R = dimer.all_obs.R.bottomRows(2);
    model.calculatePotentialDispatched(prediction);
    EXPECT_LT((prediction.G - dimer.all_obs.G.bottomRows(2)).norm(), 5e-3);
}

TEST_F(AtomicDimerTest, InitialRotationsFitTheMeasuredCartesianResidual)
{
    verifyInitialRotationResidualFit();
}

TEST_F(AtomicDimerTest, SuppliedMidpointKeepsOneTrainingRowAndSharedEnergyZero)
{
    gpr::Coord reference(1, 9);
    reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Observation seed;
    seed.R = reference;
    seed.E = gpr::FieldMatrixd::Constant(1, 1, 4.0);
    seed.G = gpr::Coord::Constant(1, 9, 0.2);
    gpr::Observation observations = seed;
    auto second = seed;
    second.R(0, 3) += 0.1;
    second.E(0, 0) = 8.0;
    observations.append(second);
    initializeTriatomicDimerForHssvdTest(dimer, reference, nullptr,
                                         &observations, &seed);
    int calls = 0;
    pot::PotentialWrapper potential([&](long n, const double*, const int*,
                                        double* force, double* energy, double*,
                                        const double*) {
        ++calls;
        *energy = 9.0;
        std::fill(force, force + 3 * n, 0.25);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    evaluateInitialMidpointForTest(midpoint, potential);
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(dimer.getTotalForceCalls(), 0);
    ASSERT_EQ(dimer.getEnergyForAllObservationPointsRef().rows(), 2);
    EXPECT_DOUBLE_EQ(dimer.getEnergyForAllObservationPointsRef()(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(dimer.getEnergyForAllObservationPointsRef()(1, 0), 4.0);
    EXPECT_DOUBLE_EQ(midpoint.E(0, 0), 0.0);
    EXPECT_TRUE(midpoint.G.isApprox(seed.G, 0.0));
}

TEST_F(AtomicDimerTest, ImportedKernelKeepsItsEnergyOriginWithoutAPhysicalPrior)
{
    gpr::Coord reference(1, 9);
    reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Observation seed;
    seed.R = reference;
    seed.E = gpr::FieldMatrixd::Constant(1, 1, -50.0);
    seed.G = gpr::Coord::Zero(1, 9);
    gpr::Observation observations = seed;
    auto second = seed;
    second.R(0, 3) += 0.1;
    second.E(0, 0) = -49.0;
    observations.append(second);
    initializeTriatomicDimerForHssvdTest(dimer, reference, nullptr,
                                         &observations, &seed);
    auto* gp = dimer.getGPRModel();
    ASSERT_FALSE(gp->getUseZBLPriorMean());
    ASSERT_FALSE(gp->getUseFFPriorMean());
    gp->restoreOutputTransform(-49.5, 2.0, true);
    dimer.preserveSeedKernel();
    gp->updateModelWithFullData(observations);
    gpr::Observation expected, actual;
    expected.R = 0.5 * (seed.R + second.R);
    actual.R = expected.R;
    gp->calculatePotentialDispatched(expected);

    int calls = 0;
    pot::PotentialWrapper potential([&](long n, const double*, const int*,
                                        double* force, double* energy, double*,
                                        const double*) {
        ++calls;
        *energy = 9.0;
        std::fill(force, force + 3 * n, 0.25);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    evaluateInitialMidpointForTest(midpoint, potential);
    EXPECT_EQ(calls, 0);
    EXPECT_DOUBLE_EQ(dimer.getEnergyZeroLevel()(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(midpoint.E(0, 0), seed.E(0, 0));
    gpr::Observation retained;
    retained.R = dimer.getMidPointCoordForAllObservationPointsRef();
    retained.E = dimer.getEnergyForAllObservationPointsRef();
    retained.G = dimer.getGradientForAllObservationPointsRef();
    EXPECT_TRUE(retained.E.isApprox(observations.E, 0.0));
    EXPECT_TRUE(retained.G.isApprox(observations.G, 0.0));
    gp->updateModelWithFullData(retained);
    gp->calculatePotentialDispatched(actual);
    EXPECT_TRUE(actual.E.isApprox(expected.E, 1e-12));
    EXPECT_TRUE(actual.G.isApprox(expected.G, 1e-12));
}

TEST_F(AtomicDimerTest, InvalidSuppliedMidpointUsesTheOracleMeasurement)
{
    for (int invalid = 0; invalid < 4; ++invalid) {
        SCOPED_TRACE(invalid);
        gpr::Coord reference(1, 9);
        reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
        gpr::Observation seed;
        seed.R = reference;
        seed.E = gpr::FieldMatrixd::Constant(1, 1, 4.0);
        seed.G = gpr::Coord::Constant(1, 9, 0.2);
        if (invalid == 0) seed.G.resize(0, 0);
        if (invalid == 1)
            seed.G(0, 0) = std::numeric_limits<double>::quiet_NaN();
        if (invalid == 2)
            seed.E(0, 0) = std::numeric_limits<double>::infinity();
        initializeTriatomicDimerForHssvdTest(dimer, reference, nullptr, nullptr,
                                             &seed);
        int calls = 0;
        pot::PotentialWrapper potential([&](long n, const double*, const int*,
                                            double* force, double* energy,
                                            double*, const double*) {
            ++calls;
            *energy = 9.0;
            std::fill(force, force + 3 * n, 0.25);
        });
        gpr::Observation midpoint;
        midpoint.R = reference;
        if (invalid == 3) midpoint.R(0, 3) += 0.1;
        evaluateInitialMidpointForTest(midpoint, potential);
        EXPECT_EQ(calls, 1);
        ASSERT_EQ(midpoint.E.size(), 1);
        EXPECT_DOUBLE_EQ(midpoint.E(0, 0), 0.0);
        ASSERT_EQ(midpoint.G.rows(), 1);
        ASSERT_EQ(midpoint.G.cols(), 9);
        EXPECT_TRUE(
            midpoint.G.isApprox(gpr::Coord::Constant(1, 9, -0.25), 0.0));
    }
}

namespace {

gpr::optim::SecantHessianConfig dimerSecantConfig(bool seed_curvature)
{
    gpr::optim::SecantHessianConfig config;
    config.method = gpr::optim::SecantHessianMethod::Bofill;
    config.consistency_check = !seed_curvature;
    config.seed_curvature = seed_curvature;
    return config;
}

int pairsCounted(const atmd::AtomicDimer& dimer)
{
    const auto ledger = dimer.secantLedger();
    return ledger.pairs_accepted + ledger.pairs_rejected;
}

}  // namespace

TEST_F(AtomicDimerTest, SuppliedMidpointAddsNoSecantPairToTheLedger)
{
    gpr::Coord reference(1, 9);
    reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Observation seed;
    seed.R = reference;
    seed.E = gpr::FieldMatrixd::Constant(1, 1, 4.0);
    seed.G = gpr::Coord::Constant(1, 9, 0.2);
    gpr::Observation observations = seed;
    auto second = seed;
    second.R(0, 3) += 0.1;
    second.E(0, 0) = 8.0;
    second.G(0, 3) = 0.9;
    observations.append(second);
    initializeTriatomicDimerForHssvdTest(dimer, reference, nullptr,
                                         &observations, &seed);
    dimer.setSecantHessianConfig(dimerSecantConfig(false));
    const int replayed = pairsCounted(dimer);
    ASSERT_EQ(replayed, 1) << "the archive's second row pairs with its first";
    int calls = 0;
    pot::PotentialWrapper potential([&](long n, const double*, const int*,
                                        double* force, double* energy, double*,
                                        const double*) {
        ++calls;
        *energy = 9.0;
        std::fill(force, force + 3 * n, 0.25);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    evaluateInitialMidpointForTest(midpoint, potential);
    EXPECT_EQ(calls, 0) << "the supplied measurement is used as it is";
    EXPECT_EQ(pairsCounted(dimer), replayed)
        << "whoever supplied the midpoint measured and counted it";
}

TEST_F(AtomicDimerTest, SecantConsistencyProbeRespectsExhaustedOracleBudget)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    int calls = 0;
    pot::PotentialWrapper potential([&](long n, const double*, const int*,
                                        double* force, double* energy, double*,
                                        const double*) {
        ++calls;
        *energy = 0.0;
        std::fill(force, force + 3 * n, 0.0);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    evaluateInitialMidpointForTest(midpoint, potential);
    ASSERT_EQ(calls, 1);

    auto config = dimerSecantConfig(false);
    config.consistency_relative_tolerance = 0.0;
    dimer.setSecantHessianConfig(config);
    dimer.setMaxOracleCalls(1);
    purchaseSecantConsistencyForTest(reference, potential);

    EXPECT_EQ(calls, 1);
    EXPECT_EQ(dimer.secantLedger().hvp_calls, 0);
}

TEST_F(AtomicDimerTest, MeasuredMidpointAddsOneSecantPairToTheLedger)
{
    gpr::Coord reference(1, 9);
    reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Observation seed;
    seed.R = reference;
    seed.E = gpr::FieldMatrixd::Constant(1, 1, 4.0);
    seed.G = gpr::Coord::Constant(1, 9, 0.2);
    gpr::Observation observations = seed;
    auto second = seed;
    second.R(0, 3) += 0.1;
    second.E(0, 0) = 8.0;
    second.G(0, 3) = 0.9;
    observations.append(second);
    initializeTriatomicDimerForHssvdTest(dimer, reference, nullptr,
                                         &observations, nullptr);
    dimer.setSecantHessianConfig(dimerSecantConfig(false));
    const int replayed = pairsCounted(dimer);
    int calls = 0;
    pot::PotentialWrapper potential([&](long n, const double*, const int*,
                                        double* force, double* energy, double*,
                                        const double*) {
        ++calls;
        *energy = 9.0;
        std::fill(force, force + 3 * n, 0.25);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    evaluateInitialMidpointForTest(midpoint, potential);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(pairsCounted(dimer), replayed + 1);
}

TEST_F(AtomicDimerTest, SecantSeedKeepsTheOrientationBeforeAnyPairIsAccepted)
{
    gpr::Coord reference(1, 9);
    reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.setSecantHessianConfig(dimerSecantConfig(true));
    ASSERT_FALSE(dimer.secantHessian().available());
    gpr::Coord orient(1, 9);
    orient << 0, 0, 0, 0.6, 0.8, 0, 0, 0, 0;
    orient *= 2.5;
    const gpr::Coord before = orient;
    EXPECT_NO_THROW(seedOrientationFromSecantForTest(orient));
    EXPECT_TRUE(orient.isApprox(before, 0.0));
}

TEST_F(AtomicDimerTest, UnresolvedSecantModeKeepsTheOrientationAndItsLength)
{
    gpr::Coord reference(1, 9);
    reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Observation archive;
    archive.R.resize(3, 9);
    archive.E.resize(3, 1);
    archive.G.resize(3, 9);
    archive.G.setZero();
    for (int row = 0; row < 3; ++row) {
        archive.R.row(row) = reference;
        archive.R(row, 3) += 0.1 * row;
        const double x = archive.R(row, 3) - 1.0;
        archive.E(row, 0) = 2.0 * x * x;
        archive.G(row, 3) = 4.0 * x;
    }
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    seedArchiveForTest(archive, 3);
    dimer.setSecantHessianConfig(dimerSecantConfig(true));
    ASSERT_TRUE(dimer.secantHessian().available());
    gpr::Coord orient(1, 9);
    orient << 0, 0, 0, 0.6, 0.8, 0, 0, 0, 0;
    orient *= 2.5;
    const gpr::Coord before = orient;
    seedOrientationFromSecantForTest(orient);
    EXPECT_NEAR(orient.row(0).norm(), 2.5, 1.0e-14);
    EXPECT_TRUE(orient.isApprox(before, 1.0e-14)) << orient;
}

TEST_F(AtomicDimerTest, ResolvedSecantModeSeedsTheOrientationAtItsLength)
{
    gpr::Coord reference(1, 9);
    reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Observation archive;
    archive.R.resize(3, 9);
    archive.E.resize(3, 1);
    archive.G.resize(3, 9);
    archive.G.setZero();
    for (int row = 0; row < 3; ++row) {
        archive.R.row(row) = reference;
        archive.R(row, 3) += 0.1 * row;
        const double x = archive.R(row, 3) - 0.4;
        archive.E(row, 0) = -x * x;
        archive.G(row, 3) = -2.0 * x;
    }
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    seedArchiveForTest(archive, 3);
    dimer.setSecantHessianConfig(dimerSecantConfig(true));
    ASSERT_TRUE(dimer.secantHessian().available());
    gpr::Coord orient(1, 9);
    orient << 0, 0, 0, 0.6, 0.8, 0, 0, 0, 0;
    orient *= 2.5;
    seedOrientationFromSecantForTest(orient);
    gpr::Coord expected = gpr::Coord::Zero(1, 9);
    expected(0, 3) = 2.5;
    EXPECT_TRUE(orient.isApprox(expected, 1.0e-12)) << orient;
}

// An OCI-NEB burst seeds its dimer from the climbing image's own secant. The
// dimer replays the band's rows into a secant of its own, and that one may
// resolve a different mode; it must not replace the image's seed.
TEST_F(AtomicDimerTest, BurstDimerKeepsTheOrientationItsCallerSeeded)
{
    gpr::Coord reference(1, 9);
    reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Observation archive;
    archive.R.resize(3, 9);
    archive.E.resize(3, 1);
    archive.G.resize(3, 9);
    archive.G.setZero();
    for (int row = 0; row < 3; ++row) {
        archive.R.row(row) = reference;
        archive.R(row, 3) += 0.1 * row;
        const double x = archive.R(row, 3) - 0.4;
        archive.E(row, 0) = -x * x;
        archive.G(row, 3) = -2.0 * x;
    }
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    seedArchiveForTest(archive, 3);
    gpr::neb::detail::configureBurstDimerSecant(dimer, dimerSecantConfig(true));
    ASSERT_TRUE(dimer.secantHessian().available());
    ASSERT_EQ(gpr::optim::secantSeedDirection(dimer.secantHessian(),
                                              Eigen::VectorXd::Unit(9, 4))
                  .status,
              gpr::optim::SecantSeedStatus::Seeded)
        << "the replayed secant resolves a mode it could seed";
    gpr::Coord orient(1, 9);
    orient << 0, 0, 0, 0.6, 0.8, 0, 0, 0, 0;
    orient *= 2.5;
    const gpr::Coord before = orient;
    seedOrientationFromSecantForTest(orient);
    EXPECT_TRUE(orient.isApprox(before, 0.0)) << orient;
}

TEST(DimerPhaseBudgetTest, NonpositiveLimitIsConditionDriven)
{
    EXPECT_TRUE(atmd::dimerPhaseBudgetAllows(/*phase=*/0, /*limit=*/0));
    EXPECT_TRUE(atmd::dimerPhaseBudgetAllows(/*phase=*/1000, /*limit=*/0));
    EXPECT_TRUE(atmd::dimerPhaseBudgetAllows(/*phase=*/1000, /*limit=*/-1));
}

TEST(DimerPhaseBudgetTest, PositiveLimitStopsAtRequestedPhase)
{
    EXPECT_TRUE(atmd::dimerPhaseBudgetAllows(/*phase=*/18, /*limit=*/19));
    EXPECT_FALSE(atmd::dimerPhaseBudgetAllows(/*phase=*/19, /*limit=*/19));
}

TEST_F(AtomicDimerTest, FinalStateMatrixLogRequiresDebugOutput)
{
    EXPECT_FALSE(atmd::shouldLogDimerFinalState(DEBUG_L0));
    EXPECT_TRUE(atmd::shouldLogDimerFinalState(DEBUG_L1));
    EXPECT_TRUE(atmd::shouldLogDimerFinalState(DEBUG_L2));
    EXPECT_TRUE(atmd::shouldLogDimerFinalState(DEBUG_L3));
}

TEST(DimerCampaignSummaryTest, AlwaysEmitsSaddleEnergyAndConverged)
{
    std::ostringstream os;
    atmd::writeDimerCampaignSummary(os, -6232.319769, true);
    const std::string yes = os.str();
    EXPECT_NE(yes.find("Saddle energy (eV): -6232"), std::string::npos);
    EXPECT_NE(yes.find("Saddle energy zero-level (eV): 0"), std::string::npos);
    EXPECT_NE(yes.find("Converged: yes\n"), std::string::npos);
    os.str("");
    os.clear();
    atmd::writeDimerCampaignSummary(os, 2.26, false);
    const std::string no = os.str();
    EXPECT_NE(no.find("Saddle energy (eV): 2.26"), std::string::npos);
    EXPECT_NE(no.find("Converged: no\n"), std::string::npos);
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

TEST_F(AtomicDimerTest, InitialRotationToleranceUsesConfiguredCriterion)
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.T_anglerot_gp.value = 0.01;
    params.initrot_nogp.value = 1;
    params.num_iter_initrot.value = 0;

    gpr::AtomsConfiguration config;
    config.positions.resize(1, 6);
    config.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.0;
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
    const double configured_initial_rotation =
        std::acos(-1.0) / static_cast<double>(config.positions.cols());
    params.T_anglerot_init.value = configured_initial_rotation;

    gpr::Observation init_obs;
    gpr::Observation init_mid;
    init_mid.R = config.positions;
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();
    dimer.initialize(params, init_obs, init_mid, orient, config);

    EXPECT_DOUBLE_EQ(initialRotationStopCriterionForTest(),
                     configured_initial_rotation);
}

namespace {

struct ClogCapture {
    std::stringstream buffer;
    std::streambuf* previous;
    ClogCapture() : previous(std::clog.rdbuf(buffer.rdbuf())) { }
    ~ClogCapture()
    {
        std::clog.rdbuf(previous);
    }
    [[nodiscard]] std::string text() const
    {
        return buffer.str();
    }
};

struct DimerInitFixture {
    gpr::InputParameters params;
    gpr::AtomsConfiguration config;
    gpr::Observation init_obs;
    gpr::Observation init_mid;
    gpr::Coord orient;
};

DimerInitFixture makeDimerInitFixture()
{
    DimerInitFixture fixture;
    fixture.params.dimer_sep.value = 0.01;
    fixture.params.T_dimer.value = 0.2;
    fixture.params.T_anglerot_init.value = 0.0873;
    fixture.params.T_anglerot_gp.value = 0.01;
    fixture.params.es_threshold.value = 1.2;
    fixture.params.es_dist_metric.value = DistanceMetricType::EMD;
    fixture.config.positions.resize(1, 6);
    fixture.config.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    fixture.config.is_frozen.resize(1, 2);
    fixture.config.is_frozen.setConstant(MOVING_ATOM);
    fixture.config.id.resize(1, 2);
    fixture.config.id << 0, 1;
    fixture.config.type.resize(1, 2);
    fixture.config.type.setZero();
    fixture.config.atomicNrs.resize(1, 2);
    fixture.config.atomicNrs.setConstant(1);
    fixture.config.pairtype.resize(1, 1);
    fixture.config.pairtype(0, 0) = 0;
    fixture.config.n_pt = 1;
    fixture.config.atoms_mov.resize(2);
    fixture.config.atoms_mov.type.resize(1, 2);
    fixture.config.atoms_mov.type.setZero();
    gpr::coord::set(fixture.config.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    gpr::coord::set(fixture.config.atoms_mov.positions, 0, 1, {1.0, 0.0, 0.0});
    fixture.init_mid.R = fixture.config.positions;
    fixture.orient.resize(1, 6);
    fixture.orient.setZero();
    fixture.orient(0, 0) = 1.0;
    return fixture;
}

void initializeFixture(atmd::AtomicDimer& dimer,
                       const DimerInitFixture& fixture)
{
    dimer.initialize(fixture.params, fixture.init_obs, fixture.init_mid,
                     fixture.orient, fixture.config);
}

}  // namespace

void AtomicDimerTest::verifyPositiveDispMaxCapsFixedTrustThreshold()
{
    auto fixture = makeDimerInitFixture();
    gpr::Coord shifted(1, 6);
    shifted << 0.0, 1.0, 0.0, 1.0, 1.0, 0.0;

    fixture.params.disp_max.value = 0.0;
    fixture.params.es_threshold.value = 1.2;
    initializeFixture(dimer, fixture);
    const auto open = dimer.evaluateInterAtomicTrustDistance(
        shifted, fixture.config.positions);
    EXPECT_DOUBLE_EQ(fixture.params.es_threshold.value, 1.2);
    EXPECT_DOUBLE_EQ(dimer.early_params._threshold, 1.2);
    EXPECT_DOUBLE_EQ(open.threshold, 1.2);
    ASSERT_TRUE(std::isfinite(open.distance));
    ASSERT_GT(open.distance, 0.0);

    fixture.params.es_threshold.value = 4.0 * open.distance;
    fixture.params.disp_max.value = 0.5 * open.distance;
    initializeFixture(dimer, fixture);
    EXPECT_DOUBLE_EQ(dimer.early_params._threshold,
                     fixture.params.disp_max.value);
    gpr::Index_t stops = 0;
    EXPECT_TRUE(
        isInterAtomicDistanceTooBig(shifted, fixture.config.positions, stops));
    EXPECT_EQ(stops, static_cast<gpr::Index_t>(1));

    fixture.params.es_threshold.value = 0.5 * open.distance;
    fixture.params.disp_max.value = 4.0 * open.distance;
    initializeFixture(dimer, fixture);
    EXPECT_DOUBLE_EQ(dimer.early_params._threshold,
                     fixture.params.es_threshold.value);
    stops = 0;
    EXPECT_TRUE(
        isInterAtomicDistanceTooBig(shifted, fixture.config.positions, stops));

    fixture.params.es_threshold.value = 2.0 * open.distance;
    fixture.params.disp_max.value = 4.0 * open.distance;
    initializeFixture(dimer, fixture);
    EXPECT_DOUBLE_EQ(dimer.early_params._threshold,
                     fixture.params.es_threshold.value);
    stops = 0;
    EXPECT_FALSE(
        isInterAtomicDistanceTooBig(shifted, fixture.config.positions, stops));
}

void AtomicDimerTest::verifyMax1dLogRatioLimitStopsWhenReached()
{
    // Both bonds are powers of two, so each Euclidean length equals its
    // coordinate and |log(r/r_obs)| equals |log(ratio_at_limit)|.
    auto fixture = makeDimerInitFixture();
    fixture.params.es_dist_metric.value = DistanceMetricType::MAX_1D_LOG;
    fixture.params.ratio_at_limit.value = 0.5;
    fixture.params.disp_max.value = 0.0;
    fixture.params.es_use_adaptive_threshold.value = false;
    initializeFixture(dimer, fixture);

    const gpr::Coord& observed = fixture.config.positions;
    const double ratio = fixture.params.ratio_at_limit.value;
    gpr::Coord at_limit = observed;
    at_limit(0, 3) = ratio;
    const auto reached =
        dimer.evaluateInterAtomicTrustDistance(at_limit, observed);
    ASSERT_TRUE(std::isfinite(reached.distance));
    ASSERT_TRUE(std::isfinite(reached.threshold));
    EXPECT_EQ(reached.distance, reached.threshold);
    EXPECT_EQ(reached.threshold, std::fabs(std::log(ratio)));
    gpr::Index_t stops = 0;
    EXPECT_TRUE(isInterAtomicDistanceTooBig(at_limit, observed, stops));
    EXPECT_EQ(stops, static_cast<gpr::Index_t>(1));

    gpr::Coord inside = observed;
    inside(0, 3) = 0.75;
    const auto interior =
        dimer.evaluateInterAtomicTrustDistance(inside, observed);
    EXPECT_LT(interior.distance, interior.threshold);
    stops = 0;
    EXPECT_FALSE(isInterAtomicDistanceTooBig(inside, observed, stops));
    EXPECT_EQ(stops, static_cast<gpr::Index_t>(0));

    gpr::Coord outside = observed;
    outside(0, 3) = 0.25;
    const auto exterior =
        dimer.evaluateInterAtomicTrustDistance(outside, observed);
    EXPECT_GT(exterior.distance, exterior.threshold);
    stops = 0;
    EXPECT_TRUE(isInterAtomicDistanceTooBig(outside, observed, stops));
    EXPECT_EQ(stops, static_cast<gpr::Index_t>(1));

    // EMD still stops only when the midpoint is more than the cap.
    auto emd = makeDimerInitFixture();
    emd.params.disp_max.value = 0.0;
    emd.params.es_use_adaptive_threshold.value = false;
    emd.params.es_threshold.value = 4.0;
    initializeFixture(dimer, emd);
    gpr::Coord shifted(1, 6);
    shifted << 0.0, 1.0, 0.0, 1.0, 1.0, 0.0;
    const auto open =
        dimer.evaluateInterAtomicTrustDistance(shifted, emd.config.positions);
    ASSERT_TRUE(std::isfinite(open.distance));
    ASSERT_GT(open.distance, 0.0);
    emd.params.es_threshold.value = open.distance;
    initializeFixture(dimer, emd);
    const auto equal_emd =
        dimer.evaluateInterAtomicTrustDistance(shifted, emd.config.positions);
    EXPECT_DOUBLE_EQ(equal_emd.distance, equal_emd.threshold);
    stops = 0;
    EXPECT_FALSE(
        isInterAtomicDistanceTooBig(shifted, emd.config.positions, stops));
    EXPECT_EQ(stops, static_cast<gpr::Index_t>(0));
}

void AtomicDimerTest::verifySurrogateForceStopIgnoresUnreadMember()
{
    auto fixture = makeDimerInitFixture();
    fixture.params.T_dimer.value = 0.2;
    fixture.params.divisor_T_dimer_gp.value = 0;
    initializeFixture(dimer, fixture);

    gpr::Observation oracle;
    EXPECT_DOUBLE_EQ(dimer.surrogateForceTolerance(oracle), 0.02);
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_gpr.force, 0.0);
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_dimer.force, 0.2);

    fixture.params.divisor_T_dimer_gp.value = 10;
    initializeFixture(dimer, fixture);
    oracle.R = fixture.init_mid.R;
    oracle.G.resize(1, 6);
    oracle.G.setZero();
    oracle.G(0, 0) = 3.0;
    oracle.G(0, 1) = 4.0;
    EXPECT_DOUBLE_EQ(dimer.surrogateForceTolerance(oracle), 0.5);
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_gpr.force, 0.0);
}

void AtomicDimerTest::verifyPositiveLargeIterationCountAssumesManyIterations()
{
    auto fixture = makeDimerInitFixture();
    for (const int value: {1, 2, 5}) {
        fixture.params.islarge_num_iter.value = value;
        initializeFixture(dimer, fixture);
        EXPECT_TRUE(dimer.assume_many_iterations) << value;
    }
    for (const int value: {0, -4}) {
        fixture.params.islarge_num_iter.value = value;
        initializeFixture(dimer, fixture);
        EXPECT_FALSE(dimer.assume_many_iterations) << value;
    }
}

void AtomicDimerTest::verifyRotationToleranceOutsideOpenPiIntervalIsRejected()
{
    auto fixture = makeDimerInitFixture();
    fixture.params.T_anglerot_init.value = 5.0;
    fixture.params.T_anglerot_gp.value = 0.2;
    EXPECT_THROW(initializeFixture(dimer, fixture), std::invalid_argument);
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_dimer.angle_rotation, 0.0);

    fixture.params.T_anglerot_init.value = 0.0873;
    fixture.params.T_anglerot_gp.value = std::numbers::pi_v<double>;
    EXPECT_THROW(initializeFixture(dimer, fixture), std::invalid_argument);

    fixture.params.T_anglerot_gp.value = 0.0;
    EXPECT_THROW(initializeFixture(dimer, fixture), std::invalid_argument);

    fixture.params.T_anglerot_init.value = -0.01;
    fixture.params.T_anglerot_gp.value = 0.01;
    EXPECT_THROW(initializeFixture(dimer, fixture), std::invalid_argument);

    fixture.params.T_anglerot_init.value = 0.0873;
    fixture.params.T_anglerot_gp.value = 0.01;
    EXPECT_NO_THROW(initializeFixture(dimer, fixture));
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_dimer.angle_rotation, 0.0873);
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_gpr.angle_rotation, 0.01);
}

void AtomicDimerTest::verifyNonPositiveDimerSeparationRefusesInitialization()
{
    auto fixture = makeDimerInitFixture();
    for (const double separation:
         {0.0, -0.01, std::numeric_limits<double>::quiet_NaN()}) {
        fixture.params.dimer_sep.value = separation;
        EXPECT_THROW(initializeFixture(dimer, fixture), std::invalid_argument);
        EXPECT_DOUBLE_EQ(dimer.emd_dedup_threshold_, 0.0);
        EXPECT_NE(dimer.emd_dedup_threshold_,
                  std::sqrt(std::numeric_limits<double>::epsilon()));
    }

    fixture.params.dimer_sep.value = 0.01;
    EXPECT_NO_THROW(initializeFixture(dimer, fixture));
    EXPECT_DOUBLE_EQ(dimer.emd_dedup_threshold_, 0.02);
    EXPECT_DOUBLE_EQ(dimer.dimer_sep, 0.01);
}

void AtomicDimerTest::verifyVacuumOracleCellLogsSplitWithoutRetargetingOracle()
{
    auto fixture = makeDimerInitFixture();
    for (int index = 0; index < 9; ++index) {
        fixture.params.cell_dimensions.value[index] =
            (index % 4 == 0) ? 25.0 : 0.0;
    }

    std::string split_log;
    {
        ClogCapture capture;
        initializeFixture(dimer, fixture);
        split_log = capture.text();
    }
    EXPECT_NE(split_log.find("Oracle cell and GP cell differ"),
              std::string::npos);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[0](0), 25.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[1](1), 25.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[2](2), 25.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[0](1), 0.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[0](2), 0.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[1](0), 0.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[1](2), 0.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[2](0), 0.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[2](1), 0.0);
    for (int index = 0; index < 9; ++index)
        EXPECT_DOUBLE_EQ(dimer.atoms_config.cell[index], 0.0) << index;

    const double lattice[9] = {10.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 14.0};
    for (int index = 0; index < 9; ++index) {
        fixture.params.cell_dimensions.value[index] = lattice[index];
        fixture.config.cell[index] = lattice[index];
    }
    std::string matched_log;
    {
        ClogCapture capture;
        initializeFixture(dimer, fixture);
        matched_log = capture.text();
    }
    EXPECT_EQ(matched_log.find("Oracle cell and GP cell differ"),
              std::string::npos);
    for (int index = 0; index < 9; ++index) {
        EXPECT_DOUBLE_EQ(dimer.cell_dimensions[index / 3](index % 3),
                         lattice[index]);
        EXPECT_DOUBLE_EQ(dimer.atoms_config.cell[index], lattice[index]);
    }

    fixture.params.gp_nonperiodic.value = 1;
    for (int index = 0; index < 9; ++index) {
        fixture.params.cell_dimensions.value[index] =
            (index % 4 == 0) ? 25.0 : 0.0;
        fixture.config.cell[index] = lattice[index];
    }
    std::string nonperiodic_log;
    {
        ClogCapture capture;
        initializeFixture(dimer, fixture);
        nonperiodic_log = capture.text();
    }
    EXPECT_NE(nonperiodic_log.find("Oracle cell and GP cell differ"),
              std::string::npos);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[0](0), 25.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[1](1), 25.0);
    EXPECT_DOUBLE_EQ(dimer.cell_dimensions[2](2), 25.0);
    for (int index = 0; index < 9; ++index)
        EXPECT_DOUBLE_EQ(dimer.atoms_config.cell[index], 0.0) << index;
}

TEST_F(AtomicDimerTest, PositiveDispMaxCapsFixedTrustThreshold)
{
    verifyPositiveDispMaxCapsFixedTrustThreshold();
}

TEST_F(AtomicDimerTest, Max1dLogRatioLimitStopsWhenReached)
{
    verifyMax1dLogRatioLimitStopsWhenReached();
}

TEST_F(AtomicDimerTest, SurrogateForceStopIgnoresUnreadMember)
{
    verifySurrogateForceStopIgnoresUnreadMember();
}

TEST_F(AtomicDimerTest, PositiveLargeIterationCountAssumesManyIterations)
{
    verifyPositiveLargeIterationCountAssumesManyIterations();
}

TEST_F(AtomicDimerTest, RotationToleranceOutsideOpenPiIntervalIsRejected)
{
    verifyRotationToleranceOutsideOpenPiIntervalIsRejected();
}

TEST_F(AtomicDimerTest, NonPositiveDimerSeparationRefusesInitialization)
{
    verifyNonPositiveDimerSeparationRefusesInitialization();
}

TEST_F(AtomicDimerTest, VacuumOracleCellLogsSplitWithoutRetargetingOracle)
{
    verifyVacuumOracleCellLogsSplitWithoutRetargetingOracle();
}

TEST_F(AtomicDimerTest, RotationalConvergenceTreatsAxisFlipAsZeroAngle)
{
    gpr::Coord axis(1, 6);
    axis << 1.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    gpr::Coord flipped = -axis;
    EXPECT_TRUE(checkRotationalConvergenceForTest(axis, flipped, 1.0e-12));
    EXPECT_TRUE(checkRotationalConvergenceForTest(axis, axis, 1.0e-12));
    gpr::Coord orthogonal(1, 6);
    orthogonal << 0.0, 1.0, 0.0, 0.0, 0.0, 0.0;
    EXPECT_FALSE(checkRotationalConvergenceForTest(axis, orthogonal, 1.0e-12));
}

// A refused finite-difference rotation leaves the axis where it was. The
// angle of an unchanged axis is zero, which is inside a positive tolerance,
// but the rotation did not run. The GP stencil test already refuses a
// non-finite gradient, and the accurate initial rotation throws.
TEST_F(AtomicDimerTest, FailedRotationIsNotRotationalConvergence)
{
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.5);

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient.normalize();
    const gpr::Coord orient_before = orient;

    gpr::Observation approx_obs;
    approx_obs.R.resize(2, 6);
    approx_obs.R.row(0) = middle_point.R.row(0);
    approx_obs.R.row(1) = middle_point.R.row(0);
    approx_obs.G.resize(2, 6);
    approx_obs.G.setZero();
    approx_obs.G(0, 0) = std::numeric_limits<double>::quiet_NaN();
    approx_obs.E.resize(1, 2);
    approx_obs.E.setZero();

    gpr::LBFGSInfo rot_info;
    rot_info.clear();
    rot_info.num_cg_iter = middle_point.R.cols();
    rot_info.num_lbfgs_iter = middle_point.R.cols();

    const bool converged =
        dimer.rotateDimer(0.01, orient, rot_info, middle_point, approx_obs);
    EXPECT_FALSE(converged);
    ASSERT_EQ(orient.rows(), orient_before.rows());
    ASSERT_EQ(orient.cols(), orient_before.cols());
    EXPECT_TRUE((orient.array() == orient_before.array()).all());
}

namespace {

std::uint64_t doubleBits(double value)
{
    return std::bit_cast<std::uint64_t>(value);
}

bool observationBitsMatch(const gpr::Observation& left,
                          const gpr::Observation& right)
{
    if (left.R.rows() != right.R.rows() || left.R.cols() != right.R.cols() ||
        left.G.rows() != right.G.rows() || left.G.cols() != right.G.cols() ||
        left.E.rows() != right.E.rows() || left.E.cols() != right.E.cols())
        return false;
    for (Eigen::Index i = 0; i < left.R.size(); ++i)
        if (doubleBits(left.R.data()[i]) != doubleBits(right.R.data()[i]))
            return false;
    for (Eigen::Index i = 0; i < left.G.size(); ++i)
        if (doubleBits(left.G.data()[i]) != doubleBits(right.G.data()[i]))
            return false;
    for (Eigen::Index i = 0; i < left.E.size(); ++i)
        if (doubleBits(left.E.data()[i]) != doubleBits(right.E.data()[i]))
            return false;
    return true;
}

void fitHarmonicBondDimer(atmd::AtomicDimer& dimer,
                          gpr::Observation& middle_point,
                          gpr::Observation& approx_obs, double separation,
                          AtomicDimerTest& test)
{
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);
    dimer.getGPRModel()->setHssvdBackend(false);
    test.setObservedDataAndFitGPR(observed_data);

    appendHarmonicBondObservation(middle_point, 3.5);
    approx_obs.R.resize(2, 6);
    approx_obs.R.row(0) = middle_point.R.row(0);
    approx_obs.R.row(1) = middle_point.R.row(0);
    approx_obs.R(1, 0) += separation;
    approx_obs.G.resize(2, 6);
    approx_obs.G.row(0) = middle_point.G.row(0);
    approx_obs.G.row(1) = middle_point.G.row(0);
    approx_obs.E.resize(1, 2);
    approx_obs.E(0, 0) = middle_point.E(0, 0);
    approx_obs.E(0, 1) = middle_point.E(0, 0);
}

gpr::LBFGSInfo rotationInfo(const gpr::Observation& middle_point)
{
    gpr::LBFGSInfo rot_info;
    rot_info.clear();
    rot_info.num_cg_iter = middle_point.R.cols();
    rot_info.num_lbfgs_iter = middle_point.R.cols();
    return rot_info;
}

}  // namespace

// NaN compares unequal to itself, so a failed step whose axis was not
// rewritten kept the caller's image and then published
// R + separation * axis. That axis is not a completed step.
void AtomicDimerTest::verifyNanOrientationDoesNotPublishAnImage()
{
    gpr::Observation middle_point;
    gpr::Observation approx_obs;
    fitHarmonicBondDimer(dimer, middle_point, approx_obs, dimer.dimer_sep,
                         *this);
    const gpr::Observation image_before = approx_obs;

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 0) = 1.0;
    orient(0, 5) = std::numeric_limits<double>::quiet_NaN();

    dimer::Dimer rotation(dimer.dimer_sep, false);
    gpr::Observation image = middle_point;
    gpr::Coord rotated = orient;
    double curvature = 0.0;
    gpr::LBFGSInfo rot_info = rotationInfo(middle_point);
    rotation.rotate(middle_point.R, orient, approx_obs.G, POTENTIAL_GP, 0.01,
                    false, dimer.all_obs, dimer.gpr_model, rot_info, rotated,
                    curvature, image);
    EXPECT_EQ(image.R.size(), 0);
    EXPECT_EQ(image.E.size(), 0);
    EXPECT_EQ(image.G.size(), 0);
    ASSERT_EQ(rotated.size(), orient.size());
    for (Eigen::Index i = 0; i < rotated.size(); ++i) {
        if (std::isnan(orient.data()[i]))
            EXPECT_TRUE(std::isnan(rotated.data()[i])) << i;
        else
            EXPECT_EQ(doubleBits(rotated.data()[i]),
                      doubleBits(orient.data()[i]))
                << i;
    }

    rot_info = rotationInfo(middle_point);
    const bool converged =
        dimer.rotateDimer(0.01, orient, rot_info, middle_point, approx_obs);
    EXPECT_FALSE(converged);
    EXPECT_TRUE(observationBitsMatch(approx_obs, image_before));

    int oracle_calls = 0;
    pot::PotentialWrapper potential([&](long, const double*, const int*,
                                        double* F, double* E, double*,
                                        const double*) {
        ++oracle_calls;
        E[0] = 0.0;
        std::fill(F, F + 6, 0.0);
    });
    dimer.markGPRModelOptimizedForObservedData();
    dimer.use_gpr_initial_rotations_ = true;
    dimer.max_iter_init_rot.outer = 1;
    dimer.max_iter_init_rot.inner = 1;
    dimer.orient_init = orient;
    gpr::Coord search_orient = orient;
    dimer.performInitialRotations(middle_point, search_orient, potential);
    EXPECT_EQ(oracle_calls, 0);
}

TEST_F(AtomicDimerTest, NanOrientationDoesNotPublishAnImage)
{
    verifyNanOrientationDoesNotPublishAnImage();
}

// An infinite component is not a direction either. Unlike NaN it compares
// equal to itself, so the test for an unchanged axis alone does not tell it
// from a completed step that kept its axis.
void AtomicDimerTest::verifyInfiniteOrientationDoesNotPublishAnImage()
{
    gpr::Observation middle_point;
    gpr::Observation approx_obs;
    fitHarmonicBondDimer(dimer, middle_point, approx_obs, dimer.dimer_sep,
                         *this);
    const gpr::Observation image_before = approx_obs;

    gpr::Coord infinite(1, 6);
    infinite.setConstant(std::numeric_limits<double>::infinity());

    dimer::Dimer rotation(dimer.dimer_sep, false);
    gpr::Observation image = middle_point;
    gpr::Coord rotated = infinite;
    double curvature = 0.0;
    gpr::LBFGSInfo rot_info = rotationInfo(middle_point);
    rotation.rotate(middle_point.R, infinite, approx_obs.G, POTENTIAL_GP, 0.01,
                    false, dimer.all_obs, dimer.gpr_model, rot_info, rotated,
                    curvature, image);
    EXPECT_EQ(image.R.size(), 0);
    EXPECT_EQ(image.E.size(), 0);
    EXPECT_EQ(image.G.size(), 0);
    ASSERT_EQ(rotated.size(), 6);
    for (Eigen::Index i = 0; i < rotated.size(); ++i)
        EXPECT_EQ(doubleBits(rotated.data()[i]), 0x7ff0000000000000ULL) << i;

    rot_info = rotationInfo(middle_point);
    const bool converged =
        dimer.rotateDimer(0.01, infinite, rot_info, middle_point, approx_obs);
    EXPECT_FALSE(converged);
    EXPECT_TRUE(observationBitsMatch(approx_obs, image_before));
    for (int col = 0; col < 6; ++col)
        EXPECT_EQ(doubleBits(infinite(0, col)), 0x7ff0000000000000ULL) << col;

    int oracle_calls = 0;
    pot::PotentialWrapper potential([&](long, const double*, const int*,
                                        double* F, double* E, double*,
                                        const double*) {
        ++oracle_calls;
        E[0] = 0.0;
        std::fill(F, F + 6, 0.0);
    });
    dimer.markGPRModelOptimizedForObservedData();
    dimer.use_gpr_initial_rotations_ = true;
    dimer.max_iter_init_rot.outer = 1;
    dimer.max_iter_init_rot.inner = 1;
    dimer.orient_init = infinite;
    gpr::Coord search_orient = infinite;
    dimer.performInitialRotations(middle_point, search_orient, potential);
    EXPECT_EQ(oracle_calls, 0);
}

TEST_F(AtomicDimerTest, InfiniteOrientationDoesNotPublishAnImage)
{
    verifyInfiniteOrientationDoesNotPublishAnImage();
}

// A finite stencil whose image can be evaluated still stops on the angle.
// The orientation, image, curvature and prediction count are the completed
// step; a later refusal must not move them.
TEST_F(AtomicDimerTest, SuccessfulFiniteDifferenceRotationKeepsTheAngle)
{
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);
    // The analytic Hessian path is a different rotator. This control is the
    // finite-difference step that Dimer::rotate forwards.
    dimer.getGPRModel()->setHssvdBackend(false);
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.5);

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 0) = 1.0;
    const gpr::Coord orient_before = orient;

    gpr::Observation approx_obs;
    approx_obs.R.resize(2, 6);
    approx_obs.R.row(0) = middle_point.R.row(0);
    approx_obs.R.row(1) = middle_point.R.row(0);
    approx_obs.G.resize(2, 6);
    approx_obs.G.row(0) = middle_point.G.row(0);
    approx_obs.G.row(1) = middle_point.G.row(0);
    approx_obs.E.resize(1, 2);
    approx_obs.E(0, 0) = middle_point.E(0, 0);
    approx_obs.E(0, 1) = middle_point.E(0, 0);

    gpr::LBFGSInfo rot_info;
    rot_info.clear();
    rot_info.num_cg_iter = middle_point.R.cols();
    rot_info.num_lbfgs_iter = middle_point.R.cols();

    const int predict_before = gpr::PhaseTimers::predict_count;
    const bool converged =
        dimer.rotateDimer(0.01, orient, rot_info, middle_point, approx_obs);
    const int predictions = gpr::PhaseTimers::predict_count - predict_before;
    const double curvature = calculateCurvatureForTest(orient, approx_obs);

    EXPECT_FALSE(converged);
    EXPECT_EQ(predictions, 3);
    EXPECT_EQ(converged,
              checkRotationalConvergenceForTest(orient, orient_before, 0.01));
    const double orient_expected[] = {
        0.0054790285817573276, -0.0, 0.67786768717980317,
        -0.28453607433998518,  -0.0, -0.67786768717980317};
    const double gradient_expected[] = {
        -0.00038796990515118599, 0.0, 0.46640151121651796,
        0.00038796990515118599,  0.0, -0.46640151121651796};
    ASSERT_EQ(orient.cols(), 6);
    ASSERT_EQ(approx_obs.G.rows(), 2);
    ASSERT_EQ(approx_obs.G.cols(), 6);
    ASSERT_EQ(approx_obs.E.cols(), 2);
    // Central second differences of the fitted inverse-distance mean,
    // evaluated with 110 decimal digits at steps 1e-12, 1e-20 and 1e-30,
    // all round to this curvature for the cached force weights.
    constexpr double reference = -0x1.c9b0a1fc5e42ep+3;
#ifdef GPR_LINALG_SCALAPACK
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(orient(0, i), orient_expected[i], 1e-8);
        EXPECT_NEAR(approx_obs.G(1, i), gradient_expected[i], 1e-8);
    }
    EXPECT_NEAR(approx_obs.E(0, 1), 0.16281284121865841, 1e-8);
    EXPECT_NEAR(curvature, reference, 1e-7);
#else
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(std::bit_cast<std::uint64_t>(orient(0, i)),
                  std::bit_cast<std::uint64_t>(orient_expected[i]));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(approx_obs.G(1, i)),
                  std::bit_cast<std::uint64_t>(gradient_expected[i]));
    }
    EXPECT_EQ(std::bit_cast<std::uint64_t>(approx_obs.E(0, 1)),
              std::bit_cast<std::uint64_t>(0.16281284121865841));
    EXPECT_NEAR(curvature, reference, 0x1p-44);
    EXPECT_EQ(std::bit_cast<std::uint64_t>(curvature),
              std::bit_cast<std::uint64_t>(-0x1.c9b0a1fc5e41cp+3));
#endif
}

TEST_F(AtomicDimerTest, DegenerateProbeHandbackRequiresBurstContext)
{
    EXPECT_FALSE(shouldAbortDegenerateProbeBurst(3, 0.0));
    EXPECT_FALSE(shouldAbortDegenerateProbeBurst(2, 0.8));
    EXPECT_TRUE(shouldAbortDegenerateProbeBurst(3, 0.8));
}

TEST_F(AtomicDimerTest, FinalForceNormUsesConfiguredConvergenceNorm)
{
    gpr::Observation middle_point;
    middle_point.R.resize(1, 6);
    middle_point.R.setZero();
    middle_point.E.resize(1, 1);
    middle_point.E.setZero();
    middle_point.G.resize(1, 6);
    middle_point.G << 3.0, 4.0, 0.0, 0.0, 0.0, 12.0;
    assignFinalResultsForTest(middle_point);

    dimer.setConvergenceForceNorm(
        static_cast<int>(ConvergenceNormType::L2_NORM));
    EXPECT_DOUBLE_EQ(dimer.getFinalForceNormForConvergence(), 13.0);

    dimer.setConvergenceForceNorm(
        static_cast<int>(ConvergenceNormType::LINF_NORM));
    EXPECT_DOUBLE_EQ(dimer.getFinalForceNormForConvergence(), 12.0);

    dimer.setConvergenceForceNorm(
        static_cast<int>(ConvergenceNormType::MAX_FORCE_ON_ATOM));
    EXPECT_DOUBLE_EQ(dimer.getFinalForceNormForConvergence(), 12.0);
}

TEST_F(AtomicDimerTest, FinalGradientAccessorReturnsTheMidpointGradient)
{
    gpr::Observation middle_point;
    middle_point.R.resize(1, 6);
    middle_point.R.setZero();
    middle_point.E.resize(1, 1);
    middle_point.E.setZero();
    middle_point.G.resize(1, 6);
    middle_point.G << 3.0, 4.0, 0.0, 0.0, 0.0, 12.0;
    assignFinalResultsForTest(middle_point);

    const Eigen::VectorXd gradient = dimer.getFinalGradientAtMidPoint();
    ASSERT_EQ(gradient.size(), 6);
    for (int n = 0; n < 6; ++n)
        EXPECT_DOUBLE_EQ(gradient(n), middle_point.G(0, n));

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    const Eigen::VectorXd legacy = dimer.getFinalForceAtMidPoint();
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    EXPECT_EQ(legacy, gradient);
}

TEST_F(AtomicDimerTest, ReportLevelZeroSilencesTheDimerLog)
{
    auto initialize_with = [](int report_level) {
        std::ostringstream captured;
        std::streambuf* previous = std::clog.rdbuf(captured.rdbuf());
        atmd::AtomicDimer quiet_or_loud;
        gpr::InputParameters params;
        params.dimer_sep.value = 0.01;
        params.T_anglerot_init.value = 0.0873;
        params.T_anglerot_gp.value = 0.01;
        params.report_level.value = report_level;
        params.gp_nonperiodic.value = true;
        params.cell_dimensions.value[0] = 10.0;
        params.cell_dimensions.value[4] = 10.0;
        params.cell_dimensions.value[8] = 10.0;
        gpr::Observation init_obs;
        gpr::Observation middle_point;
        middle_point.R.resize(1, 6);
        middle_point.R.setZero();
        middle_point.R(0, 5) = 3.0;
        middle_point.E.resize(1, 1);
        middle_point.E.setZero();
        middle_point.G.resize(1, 6);
        middle_point.G.setZero();
        gpr::Coord orient(1, 6);
        orient << 0.0, 0.0, -1.0, 0.0, 0.0, 1.0;
        orient /= orient.norm();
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
        quiet_or_loud.initialize(params, init_obs, middle_point, orient,
                                 config);
        std::clog.rdbuf(previous);
        return captured.str();
    };
    EXPECT_TRUE(initialize_with(0).empty());
    EXPECT_FALSE(initialize_with(1).empty());
}

TEST_F(AtomicDimerTest, InitializePinsNObsInitToPreBurstRows)
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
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

    gpr::Observation init_obs;
    init_obs.R.resize(3, 6);
    init_obs.R.setZero();
    init_obs.E.resize(3, 1);
    init_obs.E.setZero();
    init_obs.G.resize(3, 6);
    init_obs.G.setZero();
    gpr::Observation init_mid;
    init_mid.R = config.positions;
    init_mid.E.resize(1, 1);
    init_mid.E.setZero();
    init_mid.G.resize(1, 6);
    init_mid.G.setZero();
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 5) = 1.0;

    dimer.initialize(params, init_obs, init_mid, orient, config);
    EXPECT_EQ(dimer.getInitialObservationCount(), 3);
    EXPECT_EQ(dimer.getNumNewObservations(), 0);
}

TEST_F(AtomicDimerTest, MolecularConvergenceIgnoresRigidGaugeForces)
{
    gpr::Observation middle_point;
    middle_point.R.resize(1, 6);
    middle_point.R << -1.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    middle_point.E = gpr::FieldMatrixd::Zero(1, 1);
    middle_point.G.resize(1, 6);
    // Internal bond stretch plus a uniform translation and rotation about z.
    middle_point.G << -1.0, -1.0, 0.0, 1.0, 5.0, 0.0;
    assignFinalResultsForTest(middle_point);
    dimer.setConvergenceForceNorm(
        static_cast<int>(ConvergenceNormType::L2_NORM));
    dimer.setProjectRigidModesForConvergence(true);

    EXPECT_NEAR(dimer.getFinalForceNormForConvergence(), std::sqrt(2.0), 1e-12);
}

TEST_F(AtomicDimerTest, OptimizeGuardSkipsUnchangedObservedData)
{
    initializeDimerForFirstStepTrustTest(dimer);

    gpr::Observation observed_data;
    appendHarmonicBondObservation(observed_data, 3.0);
    appendHarmonicBondObservation(observed_data, 3.2);
    appendHarmonicBondObservation(observed_data, 3.4);
    setObservedDataForOptimizationTest(observed_data);

    ASSERT_FALSE(hasOptimizedCurrentObservedDataForTest());
    optimizeGPRModelForTest();
    ASSERT_TRUE(hasOptimizedCurrentObservedDataForTest());
    ASSERT_EQ(gpOptimizeCallsForTest(), static_cast<gpr::Index_t>(1));

    if (!hasOptimizedCurrentObservedDataForTest()) optimizeGPRModelForTest();

    EXPECT_EQ(gpOptimizeCallsForTest(), static_cast<gpr::Index_t>(1))
        << "Unchanged all_obs must not pay a second GP optimization.";
}

TEST_F(AtomicDimerTest, ObservationBroadcastRetainsFittedRows)
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Observation observed_data;
    for (const double z: {3.0, 3.2, 3.4})
        appendHarmonicBondObservation(observed_data, z);
    setObservedDataForOptimizationTest(observed_data);
    optimizeGPRModelForTest();
    ASSERT_TRUE(hasOptimizedCurrentObservedDataForTest());

    synchronizeObservedDataForTest();
    EXPECT_TRUE(hasOptimizedCurrentObservedDataForTest());
    if (!hasOptimizedCurrentObservedDataForTest()) optimizeGPRModelForTest();
    EXPECT_EQ(gpOptimizeCallsForTest(), static_cast<gpr::Index_t>(1));

    int rank = 0;
#ifdef GPR_HAVE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    if (rank == 0) dimer.getEnergyForAllObservationPointsRef()(0, 0) += 1e-3;
    synchronizeObservedDataForTest();
    EXPECT_FALSE(hasOptimizedCurrentObservedDataForTest());
    optimizeGPRModelForTest();
    EXPECT_TRUE(hasOptimizedCurrentObservedDataForTest());
    synchronizeObservedDataForTest();
    EXPECT_TRUE(hasOptimizedCurrentObservedDataForTest());
}

TEST_F(AtomicDimerTest, FixedChartRefitConditionsCompleteGeometryRows)
{
    initializeDimerForFirstStepTrustTest(dimer);

    gpr::GaussianProcessRegression* model = dimer.getGPRModel();
    ASSERT_NE(model, nullptr);
    model->getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    model->setInternalCoordinateChart(makeHarmonicBondChart(), 0.35);

    gpr::Observation observed_data;
    appendHarmonicBondObservation(observed_data, 3.0);
    appendHarmonicBondObservation(observed_data, 3.2);
    appendHarmonicBondObservation(observed_data, 3.4);
    setObservedDataForOptimizationTest(observed_data);

    ASSERT_EQ(observed_data.R.rows(), observed_data.E.rows());
    ASSERT_EQ(observed_data.R.rows(), observed_data.G.rows());
    ASSERT_EQ(observed_data.R.cols(), observed_data.G.cols());
    ASSERT_TRUE(model->getSexpAtCovarianceFunction().usesManifoldChart());
    ASSERT_EQ(model->getSexpAtCovarianceFunction().getLengthScaleRef().size(),
              1);
    EXPECT_DOUBLE_EQ(
        model->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0), 0.35);

    EXPECT_NO_THROW(optimizeGPRModelForTest());
    EXPECT_TRUE(hasOptimizedCurrentObservedDataForTest());
    EXPECT_EQ(gpOptimizeCallsForTest(), static_cast<gpr::Index_t>(0));
    EXPECT_EQ(dimer.getFixedThetaRefreshCalls(), static_cast<gpr::Index_t>(1));

    gpr::Observation prediction;
    prediction.R = observed_data.R.middleRows(1, 1);
    model->calculatePotentialDispatched(prediction);
    ASSERT_EQ(prediction.E.rows(), 1);
    ASSERT_EQ(prediction.E.cols(), 1);
    ASSERT_EQ(prediction.G.rows(), 1);
    ASSERT_EQ(prediction.G.cols(), observed_data.G.cols());
    EXPECT_TRUE(prediction.E.allFinite());
    EXPECT_TRUE(prediction.G.allFinite());
}

TEST_F(AtomicDimerTest, MutableObservationAccessInvalidatesOptimizeGuard)
{
    initializeDimerForFirstStepTrustTest(dimer);

    gpr::Observation observed_data;
    appendHarmonicBondObservation(observed_data, 3.0);
    appendHarmonicBondObservation(observed_data, 3.2);
    appendHarmonicBondObservation(observed_data, 3.4);
    setObservedDataForOptimizationTest(observed_data);

    optimizeGPRModelForTest();
    ASSERT_TRUE(hasOptimizedCurrentObservedDataForTest());

    dimer.getEnergyForAllObservationPointsRef()(0, 0) += 1.0e-3;

    EXPECT_FALSE(hasOptimizedCurrentObservedDataForTest());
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
    const gpr::Coord expected_probe =
        init_mid.R + orient * params.dimer_sep.value;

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

    const gpr::Coord& observed =
        dimer.getMidPointCoordForAllObservationPointsRef();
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
    params.dimer_sep.value = 0.01;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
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
    params.dimer_sep.value = 0.01;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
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

TEST_F(AtomicDimerTest, VarianceGateRequiresForceVarianceBelowConvergenceScale)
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
    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 0u);
}

TEST_F(AtomicDimerTest, VarianceGateSkipsWhenEnergyAndForceAreCertified)
{
    initializeDimerForFirstStepTrustTest(dimer);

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

    const double force_tolerance =
        forceToleranceAboveVarianceTrace(force_var_trace);
    setDimerForceToleranceForTest(force_tolerance);
    ASSERT_LT(force_var_trace, force_tolerance * force_tolerance);

    dimer.setVarianceAcceptTau(varianceThresholdAbove(energy_var));
    EXPECT_TRUE(maybeSkipAccurateViaVariance(probe));
    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 1u);
    EXPECT_GT(probe.E.size(), 0);
    EXPECT_GT(probe.G.size(), 0);
}

// The relative cap is a fraction of the signal. Posterior variance and the
// signal both scale as energy squared, so a unit-energy problem and the
// same problem with energies and gradients multiplied by a constant must
// accept or reject together. The fraction is chosen in the open interval
// where a training-unit signal (magnSigma2) and the physical signal
// (output_scale^2 * magnSigma2) disagree.
TEST_F(AtomicDimerTest, RelativeVarianceGateAgreesAcrossOutputScale)
{
    struct FittedProbe {
        double energy_var = 0.0;
        double force_var = 0.0;
        double scale = 0.0;
        double magn = 0.0;
    };

    constexpr double kFactor = 50.0;
    constexpr double kProbeZ = 6.0;
    auto fit = [&](const double factor) -> FittedProbe {
        initializeDimerForFirstStepTrustTest(dimer);
        gpr::Observation observed;
        for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
            appendHarmonicBondObservation(observed, z);
        observed.E *= factor;
        observed.G *= factor;
        setObservedDataAndFitGPR(observed);

        FittedProbe out;
        auto* model = dimer.getGPRModel();
        if (model == nullptr || model->failedOptim()) {
            ADD_FAILURE() << "relative-gate fit failed at factor " << factor;
            return out;
        }
        gpr::Observation variance_probe;
        variance_probe.R.resize(1, 6);
        variance_probe.R.setZero();
        variance_probe.R(0, 5) = kProbeZ;
        model->calculateVarianceDispatched(variance_probe);
        if (variance_probe.E.size() == 0 || variance_probe.G.size() == 0) {
            ADD_FAILURE() << "variance probe was empty";
            return out;
        }
        out.energy_var = variance_probe.E.cwiseAbs().maxCoeff();
        out.force_var = variance_probe.G.cwiseAbs().sum();
        out.scale = model->outputScale();
        out.magn = model->getSexpAtCovarianceFunction().getMagnSigma2();
        return out;
    };

    const FittedProbe ref = fit(1.0);
    const FittedProbe scaled = fit(kFactor);
    ASSERT_TRUE(std::isfinite(ref.energy_var) && std::isfinite(ref.force_var));
    ASSERT_TRUE(std::isfinite(scaled.energy_var) &&
                std::isfinite(scaled.force_var));
    ASSERT_GT(ref.magn, 0.0);
    ASSERT_GT(scaled.magn, 0.0);
    ASSERT_GT(ref.scale, 0.0);
    ASSERT_GT(scaled.scale, 2.0 * ref.scale);

    const double f_ref = ref.energy_var / (ref.scale * ref.scale * ref.magn);
    const double f_scaled =
        scaled.energy_var / (scaled.scale * scaled.scale * scaled.magn);
    const double lower =
        std::max(f_ref, std::max(f_scaled, f_ref * ref.scale * ref.scale));
    const double upper = f_scaled * scaled.scale * scaled.scale;
    ASSERT_GT(lower, 0.0);
    ASSERT_GT(upper, lower * 4.0);
    const double tau_rel = std::sqrt(lower * upper);
    // Training-unit cap sits under the scaled posterior and over the
    // reference posterior. The physical cap sits over both.
    ASSERT_LT(ref.energy_var, tau_rel * ref.magn);
    ASSERT_GT(scaled.energy_var, tau_rel * scaled.magn);
    ASSERT_LT(scaled.energy_var,
              tau_rel * scaled.magn * scaled.scale * scaled.scale);

    // The force certificate is not under test. A refit of the same data
    // moves the predictive force variance by a few ulps, so the stop
    // tolerance sits well above both measured traces.
    const double force_tolerance =
        10.0 * std::sqrt(std::max(ref.force_var, scaled.force_var));

    auto decide = [&](const double factor) {
        const FittedProbe fitted = fit(factor);
        if (!(fitted.force_var < force_tolerance * force_tolerance)) {
            ADD_FAILURE() << "force variance " << fitted.force_var
                          << " reached the stop tolerance";
            return false;
        }
        setDimerForceToleranceForTest(force_tolerance);
        dimer.setVarianceAcceptTau(0.0);
        dimer.setVarianceAcceptTauRelative(tau_rel);
        gpr::Observation probe;
        probe.R.resize(1, 6);
        probe.R.setZero();
        probe.R(0, 5) = kProbeZ;
        return maybeSkipAccurateViaVariance(probe);
    };

    const bool skip_scaled = decide(kFactor);
    const bool skip_ref = decide(1.0);
    EXPECT_TRUE(skip_ref);
    EXPECT_EQ(skip_scaled, skip_ref);
}

// An output scale that does not convert training units to physical units
// defines no physical signal. The relative cap must then decline the skip,
// not fall back to the training-unit amplitude.
TEST_F(AtomicDimerTest, RelativeVarianceGateDeclinesWithoutPhysicalSignal)
{
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Observation observed;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed, z);
    setObservedDataAndFitGPR(observed);
    auto* model = dimer.getGPRModel();
    ASSERT_NE(model, nullptr);
    ASSERT_FALSE(model->failedOptim());
    ASSERT_GT(model->physicalSignalVariance(), 0.0);

    setDimerForceToleranceForTest(1.0e6);
    dimer.setVarianceAcceptTau(0.0);
    dimer.setVarianceAcceptTauRelative(1.0e6);
    for (const double scale: {std::numeric_limits<double>::quiet_NaN(), 0.0,
                              -1.0, std::numeric_limits<double>::infinity()}) {
        model->setOutputScaleForTesting(scale);
        EXPECT_EQ(model->physicalSignalVariance(), 0.0) << scale;
        gpr::Observation probe;
        probe.R.resize(1, 6);
        probe.R.setZero();
        probe.R(0, 5) = 3.1;
        bool skipped = true;
        EXPECT_NO_THROW(skipped = maybeSkipAccurateViaVariance(probe)) << scale;
        EXPECT_FALSE(skipped) << scale;
    }
    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 0u);
}

TEST_F(AtomicDimerTest, EmdNearMidpointOracleKeepsNewBestForceCandidate)
{
    initializeDimerForFirstStepTrustTest(dimer);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.pre_oracle_emd_near_skip = true;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.5001;
    probe.E.resize(1, 1);
    probe.E.setZero();
    probe.G.resize(1, 6);
    probe.G.setZero();
    probe.G(0, 2) = 0.01;
    probe.G(0, 5) = -0.01;

    EXPECT_FALSE(maybeSkipAccurateViaVariance(probe));

    gpr::Observation stale_probe = probe;
    stale_probe.G.setZero();
    stale_probe.G(0, 2) = 1.0;
    stale_probe.G(0, 5) = -1.0;

    EXPECT_TRUE(maybeSkipAccurateViaVariance(stale_probe));
}

TEST_F(AtomicDimerTest, EmdNearMidpointOracleSkipsAboveToleranceDuplicate)
{
    initializeDimerForFirstStepTrustTest(dimer);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.pre_oracle_emd_near_skip = true;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.5001;
    probe.E.resize(1, 1);
    probe.E.setZero();
    probe.G.resize(1, 6);
    probe.G.setZero();
    probe.G(0, 2) = 1.0;
    probe.G(0, 5) = -1.0;

    EXPECT_TRUE(maybeSkipAccurateViaVariance(probe));
    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 1u);
    EXPECT_GT(probe.E.size(), 0);
    EXPECT_GT(probe.G.size(), 0);
}

TEST_F(AtomicDimerTest, EmdNearMidpointOracleUsesDimerStencilDiameter)
{
    initializeDimerForFirstStepTrustTest(dimer);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);
    setDimerForceToleranceForTest(1e-12);

    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.pre_oracle_emd_near_skip = true;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.53;
    probe.E.resize(1, 1);
    probe.E.setZero();
    probe.G.resize(1, 6);
    probe.G.setZero();
    probe.G(0, 2) = 1.0;
    probe.G(0, 5) = -1.0;

    EXPECT_TRUE(maybeSkipAccurateViaVariance(probe));
    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 1u);
}

TEST_F(AtomicDimerTest, EmdNearMidpointOracleKeepsConvergenceCandidate)
{
    initializeDimerForFirstStepTrustTest(dimer);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);
    setDimerForceToleranceForTest(1e6);

    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.pre_oracle_emd_near_skip = true;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.5001;
    probe.E.resize(1, 1);
    probe.E.setZero();
    probe.G.resize(1, 6);
    probe.G.setConstant(123.0);

    EXPECT_FALSE(maybeSkipAccurateViaVariance(probe));
    EXPECT_EQ(dimer.getVarianceSkippedAccurateCalls(), 0u);
}

TEST_F(AtomicDimerTest, FailedCertificateCoalescesEmdNearRepresentative)
{
    initializeDimerForFirstStepTrustTest(dimer);
    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.imspe_history_size = 0;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation certificate;
    certificate.R.resize(1, 6);
    certificate.R.setZero();
    certificate.R(0, 5) = 3.5001;
    certificate.E.resize(1, 1);
    certificate.E.setZero();
    certificate.G.resize(1, 6);
    certificate.G.setZero();
    certificate.G(0, 2) = 0.06;
    certificate.G(0, 5) = -0.06;

    const auto rows_before = dimer.getEnergyForAllObservationPointsRef().rows();
    ASSERT_TRUE(appendObservationIfInformativeForTest(certificate));
    // Coalesced into its representative: a re-visit, so it counts.
    ASSERT_EQ(consecutiveDegenerateProbesForTest(),
              static_cast<gpr::Index_t>(1));

    appendConvergenceCertificateObservationForTest(certificate);

    EXPECT_EQ(dimer.getEnergyForAllObservationPointsRef().rows(), rows_before);
    const gpr::Coord& observed =
        dimer.getMidPointCoordForAllObservationPointsRef();
    const gpr::FieldMatrixd& gradients =
        dimer.getGradientForAllObservationPointsRef();
    bool found_coalesced_row = false;
    gpr::Index_t coalesced_row = 0;
    for (gpr::Index_t row = 0; row < observed.rows(); ++row) {
        if (std::abs(observed(row, 5) - certificate.R(0, 5)) < 1e-12) {
            coalesced_row = row;
            found_coalesced_row = true;
            break;
        }
    }
    ASSERT_TRUE(found_coalesced_row);
    EXPECT_DOUBLE_EQ(gradients(coalesced_row, 2), certificate.G(0, 2));
    EXPECT_DOUBLE_EQ(gradients(coalesced_row, 5), certificate.G(0, 5));
    // The first coalescence counted as a re-visit (a burst bounced 200
    // outer iterations on one representative while a reset here kept the
    // handback disarmed); the certificate at the identical position is a
    // fixed-point witness, not a second coalescence.
    EXPECT_EQ(consecutiveDegenerateProbesForTest(),
              static_cast<gpr::Index_t>(1));
}

TEST_F(AtomicDimerTest, SelfOwnedGpTakesStencilLengthscaleFloor)
{
    // initializeDimerForFirstStepTrustTest configures dimer_sep = 0.01;
    // the stencil diameter (2 * dimer_sep) bounds the finest PES
    // structure the dimer's sampling resolves, so the self-owned GP's
    // MAP projection must not admit a shorter kernel length scale.
    initializeDimerForFirstStepTrustTest(dimer);
    ASSERT_NE(dimer.getGPRModel(), nullptr);
    EXPECT_DOUBLE_EQ(dimer.getGPRModel()->getLengthscaleFloor(), 0.02);
}

// The signal coefficient is stored in training units. The floor's noise is
// the physical variance, so the ratio has to use the physical signal.
TEST_F(AtomicDimerTest, DedupInformationFloorUsesPhysicalSignalVariance)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    gpr::GaussianProcessRegression* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);
    gp->setHssvdBackend(false);
    auto& covariance = gp->getSexpAtCovarianceFunction();
    covariance.setMagnSigma2(1e-6);
    covariance.setLengthScale(4.0);
    gp->restoreOutputTransform(0.0, 4.0, true);

    const double physical_noise = gp->getSigma2();
    ASSERT_TRUE(std::isfinite(physical_noise));
    ASSERT_GT(physical_noise, 0.0);
    ASSERT_DOUBLE_EQ(gp->outputScale(), 4.0);
    const double physical_signal = 1e-6 * 16.0;
    const double expected =
        0.5 * 4.0 * std::sqrt(physical_noise / physical_signal);
    const double training_units = 0.5 * 4.0 * std::sqrt(physical_noise / 1e-6);
    ASSERT_GT(expected, 0.02);
    const double threshold_d = effectiveEmdDedupThresholdForTest();
    EXPECT_NEAR(threshold_d, expected, expected * 1e-12);
    EXPECT_GT(std::abs(threshold_d - training_units), expected);
}

// Posterior covariances are physical. The likelihood object stores the same
// variance divided by the squared output scale. A near-duplicate whose
// force-variance reduction does not clear the physical noise must not be
// appended, even when that reduction clears the smaller training-unit value.
TEST_F(AtomicDimerTest, ImspeNearDuplicateAdmissionUsesPhysicalNoise)
{
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.getGPRModel()->setHssvdBackend(false);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.2, 2.6, 3.0, 3.4, 3.8, 4.2, 4.6})
        appendHarmonicBondObservation(observed_data, z);
    constexpr double kEnergyScale = 40.0;
    observed_data.E *= kEnergyScale;
    observed_data.G *= kEnergyScale;
    setObservedDataAndFitGPR(observed_data);

    gpr::GaussianProcessRegression* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);
    ASSERT_EQ(
        gp->setLikelihoodNoiseVariance(1e-3, &observed_data),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
    gp->getSexpAtCovarianceFunction().setLengthScale(5.0);
    gp->updateModelWithFullData(observed_data);

    const double scale = gp->outputScale();
    const double training_noise = gp->getLikGaussian().getSigma2();
    const double physical_noise = gp->getSigma2();
    ASSERT_GT(scale, 2.0);
    ASSERT_NEAR(physical_noise, 1e-3, 1e-15);
    ASSERT_NEAR(training_noise * scale * scale, physical_noise,
                physical_noise * 1e-12);
    ASSERT_GT(physical_noise / training_noise, 4.0);

    constexpr double kDz = 1e-4;
    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.4 + kDz;
    probe.E.resize(1, 1);
    probe.E(0, 0) = 5.0;
    probe.G.resize(1, 6);
    probe.G.setZero();
    probe.G(0, 2) = 20.0;
    probe.G(0, 5) = -20.0;

    const auto rows_before = dimer.getEnergyForAllObservationPointsRef().rows();
    EXPECT_TRUE(appendObservationIfInformativeForTest(probe));
    EXPECT_EQ(dimer.getEnergyForAllObservationPointsRef().rows(), rows_before);

    const gpr::Coord& observed =
        dimer.getMidPointCoordForAllObservationPointsRef();
    const gpr::FieldMatrixd& energies =
        dimer.getEnergyForAllObservationPointsRef();
    bool found = false;
    for (gpr::Index_t row = 0; row < observed.rows(); ++row) {
        if (std::abs(observed(row, 5) - probe.R(0, 5)) < 1e-12) {
            found = true;
            EXPECT_DOUBLE_EQ(energies(row, 0), probe.E(0, 0));
        }
    }
    EXPECT_TRUE(found);
}

// setOutputScaleForTesting is the only writer of a negative scale. The
// geometric stencil is zeroed so the returned threshold is the information
// floor. A negative finite scale has a positive square. The floor must stay
// unset, and it must not take the unit scale that outputVarianceScaleSquared
// substitutes for an invalid scale. The mirrored distance is
// 0.5 * 1.6 * sqrt(4e-6 / (0.25 * 2.5 * 2.5)) = 0.00128. The unit-scale
// distance is 0.5 * 1.6 * sqrt(4e-6 / 0.25) = 0.0032.
TEST_F(AtomicDimerTest, EmdDedupThresholdRejectsNegativeOutputScale)
{
    gpr::Observation middle;
    middle.R = gpr::Coord::Zero(1, 6);
    middle.R(0, 5) = 3.0;
    middle.E = gpr::FieldMatrixd::Zero(1, 1);
    middle.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 5) = 1.0;
    initializeDimerForStartPathTest(dimer, 0, middle, orientation);

    auto* model = dimer.getGPRModel();
    ASSERT_NE(model, nullptr);
    model->setHssvdBackend(false);
    setEmdDedupThresholdForTest(0.0);

    constexpr double length = 1.6;
    constexpr double training_signal = 0.25;
    constexpr double scale = -2.5;
    constexpr double physical_noise = 4.0e-6;
    model->getSexpAtCovarianceFunction().setMagnSigma2(training_signal);
    model->getSexpAtCovarianceFunction().setLengthScale(length);
    model->setOutputScaleForTesting(scale);
    const auto noise_update = model->setLikelihoodNoiseVariance(physical_noise);
    ASSERT_NE(
        noise_update,
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Invalid);
    ASSERT_DOUBLE_EQ(model->outputScale(), scale);
    ASSERT_DOUBLE_EQ(model->getSigma2(), physical_noise);

    const double mirrored =
        0.5 * length *
        std::sqrt(physical_noise / (training_signal * 2.5 * 2.5));
    const double unit_scale =
        0.5 * length * std::sqrt(physical_noise / training_signal);
    EXPECT_NEAR(mirrored, 0.00128, 1e-15);
    EXPECT_NEAR(unit_scale, 0.0032, 1e-15);

    const double threshold = effectiveEmdDedupThresholdForTest();
    EXPECT_LE(threshold, 0.0);
    EXPECT_NE(threshold, mirrored);
    EXPECT_NE(threshold, unit_scale);
}

TEST_F(AtomicDimerTest, HssvdDedupThresholdUsesLivePhaseCurvature)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    setDimerForceToleranceForTest(0.01);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    ASSERT_DOUBLE_EQ(effectiveEmdDedupThresholdForTest(), 0.02);

    gpr::Coord orient(1, reference.cols());
    orient.setZero();
    orient(0, 3) = 1.0;
    orient(0, 6) = -1.0;
    orient /= orient.norm();

    gpr::Observation middle_point;
    middle_point.R = reference;
    gpr::Coord R_latest_conv;
    gpr::Coord R_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;
    const double curvature = performRotationAndTranslationWithGPR(
        0.0, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0);

    ASSERT_TRUE(std::isfinite(curvature));
    ASSERT_GT(std::abs(curvature), 0.0);
    const double expected = std::min(0.02, 0.01 / std::abs(curvature));
    ASSERT_LT(expected, 0.02);
    EXPECT_NEAR(effectiveEmdDedupThresholdForTest(), expected,
                std::max(1e-12, expected * 1e-12));
}

TEST_F(AtomicDimerTest, RejectedEmdNearOracleRowCoalescesResidual)
{
    initializeDimerForFirstStepTrustTest(dimer);
    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.imspe_history_size = 0;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    // A paid oracle row: EMD-near the z=3.5 representative and below the
    // IMSPE information floor, yet its true gradient contradicts the
    // harmonic model the GP was fitted on. Dropping it freezes the GP at
    // exactly the point where it is wrong; the residual must reach the
    // training set through the nearest representative.
    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.5001;
    probe.E.resize(1, 1);
    probe.E(0, 0) = 0.31;
    probe.G.resize(1, 6);
    probe.G.setZero();
    probe.G(0, 2) = 0.06;
    probe.G(0, 5) = -0.06;

    const auto rows_before = dimer.getEnergyForAllObservationPointsRef().rows();
    EXPECT_TRUE(appendObservationIfInformativeForTest(probe));
    EXPECT_EQ(dimer.getEnergyForAllObservationPointsRef().rows(), rows_before);

    const gpr::Coord& observed =
        dimer.getMidPointCoordForAllObservationPointsRef();
    const gpr::FieldMatrixd& energies =
        dimer.getEnergyForAllObservationPointsRef();
    const gpr::FieldMatrixd& gradients =
        dimer.getGradientForAllObservationPointsRef();
    bool found_coalesced_row = false;
    gpr::Index_t coalesced_row = 0;
    for (gpr::Index_t row = 0; row < observed.rows(); ++row) {
        if (std::abs(observed(row, 5) - probe.R(0, 5)) < 1e-12) {
            coalesced_row = row;
            found_coalesced_row = true;
            break;
        }
    }
    ASSERT_TRUE(found_coalesced_row);
    EXPECT_DOUBLE_EQ(energies(coalesced_row, 0), probe.E(0, 0));
    EXPECT_DOUBLE_EQ(gradients(coalesced_row, 2), probe.G(0, 2));
    EXPECT_DOUBLE_EQ(gradients(coalesced_row, 5), probe.G(0, 5));
    // The residual is in the model; the probe still counts as a re-visit.
    EXPECT_EQ(consecutiveDegenerateProbesForTest(),
              static_cast<gpr::Index_t>(1));
}

TEST_F(AtomicDimerTest, HssvdEmdNearOracleKeepsForceResidual)
{
    initializeDimerForFirstStepTrustTest(dimer);
    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.imspe_history_size = 0;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    dimer.getGPRModel()->setHssvdBackend(true);
    setObservedDataAndFitGPR(observed_data);
    setLatestModeCurvatureFromDimerScaleForTest();

    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.5001;
    probe.E.resize(1, 1);
    probe.E(0, 0) = 0.31;
    probe.G.resize(1, 6);
    probe.G.setZero();
    probe.G(0, 2) = 0.06;
    probe.G(0, 5) = -0.06;

    const auto rows_before = dimer.getEnergyForAllObservationPointsRef().rows();
    EXPECT_TRUE(appendObservationIfInformativeForTest(probe));
    ASSERT_EQ(dimer.getEnergyForAllObservationPointsRef().rows(),
              rows_before + 1);
    EXPECT_DOUBLE_EQ(
        dimer.getGradientForAllObservationPointsRef()(rows_before, 2),
        probe.G(0, 2));
    EXPECT_DOUBLE_EQ(
        dimer.getGradientForAllObservationPointsRef()(rows_before, 5),
        probe.G(0, 5));
    EXPECT_EQ(consecutiveDegenerateProbesForTest(),
              static_cast<gpr::Index_t>(0));
}

TEST_F(AtomicDimerTest, ExactDuplicateOracleRowRemainsRejected)
{
    initializeDimerForFirstStepTrustTest(dimer);
    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.imspe_history_size = 0;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    setObservedDataAndFitGPR(observed_data);

    // An exact re-observation of an existing training location carries
    // no residual (the oracle is deterministic): it must stay rejected
    // and advance the degenerate-probe counter.
    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.5;
    probe.E.resize(1, 1);
    probe.E(0, 0) = 0.5 * (3.5 - 2.9) * (3.5 - 2.9);
    probe.G.resize(1, 6);
    probe.G.setZero();
    probe.G(0, 2) = 3.5 - 2.9;
    probe.G(0, 5) = -(3.5 - 2.9);

    const auto rows_before = dimer.getEnergyForAllObservationPointsRef().rows();
    EXPECT_FALSE(appendObservationIfInformativeForTest(probe));
    EXPECT_EQ(dimer.getEnergyForAllObservationPointsRef().rows(), rows_before);
    EXPECT_EQ(consecutiveDegenerateProbesForTest(),
              static_cast<gpr::Index_t>(1));
}

void expectDenseForceResidualCoalesced(AtomicDimerTest& test,
                                       const gpr::Observation& probe,
                                       gpr::Index_t degenerate_probes)
{
    auto& dimer = test.dimer;
    const auto rows_before = dimer.getEnergyForAllObservationPointsRef().rows();
    EXPECT_TRUE(test.appendObservationIfInformativeForTest(probe));
    EXPECT_EQ(dimer.getEnergyForAllObservationPointsRef().rows(), rows_before);

    const gpr::Coord& observed =
        dimer.getMidPointCoordForAllObservationPointsRef();
    const gpr::FieldMatrixd& energies =
        dimer.getEnergyForAllObservationPointsRef();
    const gpr::FieldMatrixd& gradients =
        dimer.getGradientForAllObservationPointsRef();
    bool found_coalesced_row = false;
    gpr::Index_t coalesced_row = 0;
    for (gpr::Index_t row = 0; row < observed.rows(); ++row) {
        if (std::abs(observed(row, 5) - probe.R(0, 5)) < 1e-12) {
            coalesced_row = row;
            found_coalesced_row = true;
            break;
        }
    }
    ASSERT_TRUE(found_coalesced_row);
    EXPECT_DOUBLE_EQ(energies(coalesced_row, 0), probe.E(0, 0));
    EXPECT_DOUBLE_EQ(gradients(coalesced_row, 2), probe.G(0, 2));
    EXPECT_DOUBLE_EQ(gradients(coalesced_row, 5), probe.G(0, 5));
    EXPECT_EQ(test.consecutiveDegenerateProbesForTest(), degenerate_probes);
}

TEST_F(AtomicDimerTest, DenseEmdNearForceResidualConditionsTheLocalRow)
{
    initializeDimerForFirstStepTrustTest(dimer);
    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.imspe_history_size = 0;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    // The fixture fits an HS-SVD factor; this admission is the dense one.
    dimer.getGPRModel()->setHssvdBackend(false);
    setObservedDataAndFitGPR(observed_data);
    setLatestModeCurvatureFromDimerScaleForTest();

    // The z = 3.5 representative carries a bond force of 0.6. This probe
    // is nearer the equilibrium and still outside the force tolerance.
    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.5001;
    probe.E.resize(1, 1);
    probe.E(0, 0) = 0.31;
    probe.G.resize(1, 6);
    probe.G.setZero();
    probe.G(0, 2) = 0.06;
    probe.G(0, 5) = -0.06;
    expectDenseForceResidualCoalesced(*this, probe, 0);
}

TEST_F(AtomicDimerTest, DenseEmdNearHigherForceKeepsTheDegenerateCount)
{
    initializeDimerForFirstStepTrustTest(dimer);
    atmd::AtomicDimer::VarianceGateConfig cfg = dimer.getVarianceGateConfig();
    cfg.imspe_history_size = 0;
    dimer.setVarianceGateConfig(cfg);

    gpr::Observation observed_data;
    observed_data.clear();
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8}) {
        appendHarmonicBondObservation(observed_data, z);
    }
    // The fixture fits an HS-SVD factor; this admission is the dense one.
    dimer.getGPRModel()->setHssvdBackend(false);
    setObservedDataAndFitGPR(observed_data);
    setLatestModeCurvatureFromDimerScaleForTest();

    gpr::Observation probe;
    probe.R.resize(1, 6);
    probe.R.setZero();
    probe.R(0, 5) = 3.5001;
    probe.E.resize(1, 1);
    probe.E(0, 0) = 0.9;
    probe.G.resize(1, 6);
    probe.G.setZero();
    probe.G(0, 2) = 1.2;
    probe.G(0, 5) = -1.2;
    expectDenseForceResidualCoalesced(*this, probe, 1);
}

TEST_F(AtomicDimerTest, AdaptiveEMDTrustUsesConfiguredSchedule)
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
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

TEST_F(AtomicDimerTest, InterAtomicTrustProjectionClipsCrossingStep)
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, false, 0.1);

    gpr::Coord R_reference(1, 6);
    R_reference.setZero();
    R_reference(0, 5) = 3.5;

    gpr::Coord R_current = R_reference;
    R_current(0, 5) = 3.55;

    gpr::Coord R_trial = R_reference;
    R_trial(0, 5) = 3.9;

    gpr::Index_t num_es1 = 0;
    ASSERT_FALSE(isInterAtomicDistanceTooBig(R_current, R_reference, num_es1));
    ASSERT_TRUE(isInterAtomicDistanceTooBig(R_trial, R_reference, num_es1));

    gpr::Coord R_projected;
    ASSERT_TRUE(projectInterAtomicTrustBoundaryForTest(
        R_current, R_trial, R_reference, R_projected));

    gpr::Index_t projected_es1 = 0;
    EXPECT_FALSE(
        isInterAtomicDistanceTooBig(R_projected, R_reference, projected_es1));
    EXPECT_EQ(projected_es1, static_cast<gpr::Index_t>(0));
    EXPECT_GT((R_projected - R_current).norm(), 0.0);
    EXPECT_LT((R_projected - R_trial).norm(), (R_current - R_trial).norm());

    const gpr::Coord step = R_trial - R_current;
    const gpr::Coord projected_step = R_projected - R_current;
    const double alpha =
        projected_step.cwiseProduct(step).sum() / step.squaredNorm();
    EXPECT_GT(alpha, 0.0);
    EXPECT_LT(alpha, 1.0);
    EXPECT_TRUE(projected_step.isApprox(alpha * step, 1e-12));
}

TEST_F(AtomicDimerTest, ConditionDrivenFirstGPRStepHonorsEMDTrustThreshold)
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, false, 0.001,
                                         /*inner_iteration_limit=*/0);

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

    ASSERT_EQ(num_es1, static_cast<gpr::Index_t>(1));
    ASSERT_FALSE(middle_point.R.isApprox(initial_R, 1e-12));
    gpr::Index_t projected_es1 = 0;
    EXPECT_FALSE(isInterAtomicDistanceTooBig(middle_point.R, observed_data.R,
                                             projected_es1));

    const gpr::Coord step = R_new - initial_R;
    const gpr::Coord projected_step = middle_point.R - initial_R;
    const double alpha =
        projected_step.cwiseProduct(step).sum() / step.squaredNorm();
    EXPECT_GT(alpha, 0.0);
    EXPECT_LT(alpha, 1.0);
    EXPECT_TRUE(projected_step.isApprox(alpha * step, 1e-10));
}

TEST_F(AtomicDimerTest, TrustBoundaryStopStoresProjectedResumePoint)
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, true, 0.001);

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
    EXPECT_FALSE(R_previous.isApprox(initial_R, 1e-12));
    EXPECT_TRUE(R_previous.isApprox(middle_point.R, 1e-12));
    EXPECT_TRUE(orient_previous.isApprox(initial_orient, 1e-12));
    gpr::Index_t projected_es1 = 0;
    EXPECT_FALSE(isInterAtomicDistanceTooBig(R_previous, observed_data.R,
                                             projected_es1));
}

TEST_F(AtomicDimerTest, TrustBoundaryStopKeepsProjectedOraclePoint)
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, true, 0.001);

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
    EXPECT_FALSE(R_previous.isApprox(initial_R, 1e-12));
    EXPECT_TRUE(R_previous.isApprox(middle_point.R, 1e-12));
    EXPECT_TRUE(orient_previous.isApprox(initial_orient, 1e-12));
    gpr::Index_t projected_es1 = 0;
    EXPECT_FALSE(isInterAtomicDistanceTooBig(R_previous, observed_data.R,
                                             projected_es1));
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

void AtomicDimerTest::verifyOracleKeepsSurrogateEndpoint()
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, false, 1e-14, 0);
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.max_iter_new_pairs.outer = 1;
    dimer.divisor_stop_criteria_gpr = 1e-6;
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    midpoint.R(0, 5) = 3.9;
    midpoint.E = gpr::FieldMatrixd::Constant(1, 1, -0.08);
    midpoint.G = gpr::Coord::Zero(1, 6);
    midpoint.G(0, 2) = 0.4;
    midpoint.G(0, 5) = -0.4;
    const gpr::Coord accepted = midpoint.R;
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::vector<Eigen::VectorXd> measured;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        measured.emplace_back(Eigen::Map<const Eigen::VectorXd>(r, 3 * n));
        const double displacement = r[5] - r[2] - 3.5;
        *energy = -0.5 * displacement * displacement;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = -displacement;
        force[5] = displacement;
    });
    dimer.performGPRIterations(midpoint, orientation, oracle);
    const auto& endpoint = dimer.getFirstSurrogateActionCertificate();
    ASSERT_TRUE(endpoint.valid);
    ASSERT_EQ(endpoint.termination,
              atmd::DimerSurrogateActionTermination::ForceConverged);
    ASSERT_GT((endpoint.trial_positions - accepted).norm(), 0.2);
    ASSERT_FALSE(measured.empty());
    EXPECT_LT(
        (measured.front() - endpoint.trial_positions.row(0).transpose()).norm(),
        1e-13);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured.size());
}

TEST_F(AtomicDimerTest, OracleMeasuresTheCompletedSurrogateProposal)
{
    verifyOracleKeepsSurrogateEndpoint();
}

void AtomicDimerTest::verifyMeasuredTrustBoundaryRequestsOracle()
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, false, 1.0, 0);
    gpr::Observation training;
    for (const double distance: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(training, distance);
    setObservedDataAndFitGPR(training);
    gpr::Observation midpoint;
    appendHarmonicBondObservation(midpoint, 3.5);
    gpr::ScaleFreeTrustConfig trust;
    trust.tau = 1.0;
    dimer.measured_trial_trust_.emplace(trust);
    dimer.measured_trial_trust_->initFromTrainingSpread(0.005);
    dimer.setMeasuredTrialAnchor(midpoint.R);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    const auto action =
        dimer.previewFirstSurrogateAction(midpoint, orientation);
    ASSERT_TRUE(action.valid);
    const double displacement = (action.trial_positions - midpoint.R).norm();
    EXPECT_GT(displacement, 0.0);
    EXPECT_LE(displacement, dimer.measured_trial_trust_->radius() + 1e-12);
    // The clip lands on a row the fit already resolves. The radius does
    // not by itself request an oracle; an unresolved clip still does.
    EXPECT_NE(action.proposal_action,
              atmd::DimerProposalGlobalizationAction::OracleTrustedTrial);
    EXPECT_NE(action.residual_action,
              atmd::DimerResidualGlobalizationAction::OracleTrustedTrial);
}

TEST_F(AtomicDimerTest, MeasuredTrustBoundaryRequestsOracle)
{
    verifyMeasuredTrustBoundaryRequestsOracle();
}

void AtomicDimerTest::verifyMeasuredForceRescueIsObserved(bool burst,
                                                          double known_region)
{
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.setAbortOnDegenerateProbes(burst);
    if (known_region > 0.0) setEmdDedupThresholdForTest(known_region);
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.max_iter_new_pairs.outer = 1;
    dimer.divisor_stop_criteria_gpr = 1e-6;
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    midpoint.E = gpr::FieldMatrixd::Constant(1, 1, -0.005);
    midpoint.G = gpr::Coord::Zero(1, 6);
    midpoint.G(0, 2) = -0.1;
    midpoint.G(0, 5) = 0.1;
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::vector<Eigen::VectorXd> measured;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        measured.emplace_back(Eigen::Map<const Eigen::VectorXd>(r, 3 * n));
        const double displacement = r[5] - r[2] - 3.6;
        *energy = -0.5 * displacement * displacement;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = -displacement;
        force[5] = displacement;
    });
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    dimer.performGPRIterations(midpoint, orientation, oracle);
    const std::string output = testing::internal::GetCapturedStdout() +
                               testing::internal::GetCapturedStderr();
    ASSERT_NE(output.find("Measured-force step:"), std::string::npos) << output;
    ASSERT_GE(measured.size(), 2u) << output;
    EXPECT_GT((measured.back() - measured.front()).norm(), 1e-6);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured.size());
    const Eigen::VectorXd rescue = measured.back();
    bool retained = false;
    for (Eigen::Index row = 0; row < dimer.all_obs.R.rows(); ++row) {
        if ((dimer.all_obs.R.row(row).transpose() - rescue).norm() < 1e-12) {
            retained = true;
            const double displacement = rescue(5) - rescue(2) - 3.6;
            EXPECT_NEAR(dimer.all_obs.G(row, 2), displacement, 1e-12);
            EXPECT_NEAR(dimer.all_obs.G(row, 5), -displacement, 1e-12);
        }
    }
    EXPECT_TRUE(retained);
    // The midpoint repeats a training row. The count of such probes goes on
    // in a burst whose rescue stays beside the known rows.
    const double displacement = (measured.back() - measured.front()).norm();
    const bool beside_known_row = known_region > displacement;
    if (burst) {
        const double threshold = dimer.effectiveEmdDedupThreshold();
        ASSERT_EQ(threshold > 2.0 * displacement, beside_known_row);
        ASSERT_EQ(threshold > 0.5 * displacement, beside_known_row);
    }
    EXPECT_EQ(dimer.consecutive_degenerate_probes_ > 0,
              burst && beside_known_row);
}

TEST_F(AtomicDimerTest, MeasuredForceRescueAcquiresItsDistinctProposal)
{
    verifyMeasuredForceRescueIsObserved();
}

TEST_F(AtomicDimerTest, RescueBesideAKnownRowKeepsTheCountOfABurst)
{
    verifyMeasuredForceRescueIsObserved(true, 0.5);
}

TEST_F(AtomicDimerTest, RescueAtADistinctPlaceClearsTheCountOfABurst)
{
    verifyMeasuredForceRescueIsObserved(true, 1.0e-9);
}

void AtomicDimerTest::verifyRejectedTrialIsRefittedBeforeRescue(
    bool verify_contraction)
{
    initializeDimerForFirstStepTrustTest(dimer, 0.05, false, 0.1);
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.6;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.max_iter_new_pairs.outer = 1;
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    midpoint.E = gpr::FieldMatrixd::Constant(1, 1, -0.005);
    midpoint.G = gpr::Coord::Zero(1, 6);
    midpoint.G(0, 2) = -0.1;
    midpoint.G(0, 5) = 0.1;
    const gpr::Coord accepted = midpoint.R;
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::vector<Eigen::VectorXd> measured;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        measured.emplace_back(Eigen::Map<const Eigen::VectorXd>(r, 3 * n));
        const double displacement = r[5] - r[2] - 3.5;
        *energy =
            50.0 * displacement * displacement + 0.1 * displacement - 0.005;
        const double derivative = 100.0 * displacement + 0.1;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = derivative;
        force[5] = -derivative;
    });
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    dimer.performGPRIterations(midpoint, orientation, oracle);
    const std::string output = testing::internal::GetCapturedStdout() +
                               testing::internal::GetCapturedStderr();
    ASSERT_NE(output.find("GP trial requires refit:"), std::string::npos)
        << output;
    EXPECT_EQ(output.find("Measured-force step:"), std::string::npos) << output;
    ASSERT_EQ(measured.size(), 1u) << output;
    EXPECT_TRUE(midpoint.R.isApprox(accepted, 1e-12));
    EXPECT_GT((measured.front() - accepted.row(0).transpose()).norm(), 1e-6);
    bool retained = false;
    for (Eigen::Index row = 0; row < dimer.all_obs.R.rows(); ++row)
        retained =
            retained ||
            (dimer.all_obs.R.row(row).transpose() - measured.front()).norm() <
                1e-12;
    EXPECT_TRUE(retained);
    EXPECT_FALSE(dimer.hasOptimizedCurrentObservedData());
    if (verify_contraction) {
        gpr::Coord repeated = accepted;
        repeated.row(0) = measured.front().transpose();
        gpr::LBFGSInfo step_info;
        EXPECT_TRUE(dimer.limitTranslation(accepted, step_info, repeated));
        EXPECT_LE(
            (repeated - accepted).norm(),
            0.5 * (measured.front() - accepted.row(0).transpose()).norm() +
                1e-12)
            << "The measured model rejection must contract the next proposal.";
        dimer.retractTranslation(accepted, repeated);
        EXPECT_LE(
            (repeated - accepted).norm(),
            0.5 * (measured.front() - accepted.row(0).transpose()).norm() +
                1e-12)
            << "Retraction must preserve the measured trust region.";
    }
}

TEST_F(AtomicDimerTest, RejectedTrialIsRefittedBeforeNoMotionRescue)
{
    verifyRejectedTrialIsRefittedBeforeRescue();
}

TEST_F(AtomicDimerTest, RejectedTrialContractsItsMeasuredTrustRegion)
{
    verifyRejectedTrialIsRefittedBeforeRescue(true);
}

void AtomicDimerTest::verifyFinalCurvatureUsesMeasuredForces(
    double oracle_sign, double surrogate_equilibrium, bool verify_full_refit)
{
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - surrogate_equilibrium;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    if (verify_full_refit) {
        dimer.gpr_model->setActivePosteriorRefits(true);
        dimer.gpr_model->optimize(training);
        ASSERT_TRUE(dimer.gpr_model->hasBeenOptimized());
    }
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::size_t measured = 0;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        ++measured;
        const double displacement = r[5] - r[2] - 3.5;
        *energy = oracle_sign * 0.05 * displacement * displacement;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = oracle_sign * 0.1 * displacement;
        force[5] = -force[2];
    });
    dimer.performGPRIterations(midpoint, orientation, oracle);
    // The midpoint's true force is under the tolerance on the first
    // evaluation, for either curvature sign. That geometry is the result.
    EXPECT_EQ(measured, 1u);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
    EXPECT_TRUE(dimer.getConverged());
    // The measured row may be retained. It is not a reason to refit or to
    // evaluate another geometry.
    EXPECT_LE(dimer.refit_oracle_batch_.R.rows(), 1);
    (void)oracle_sign;
    (void)verify_full_refit;
}

void AtomicDimerTest::verifyMeasuredRotationRejectsConvergence(bool at_start)
{
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::size_t measured = 0;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        ++measured;
        const double z = r[5] - r[2] - 3.5;
        const double x = r[3] - r[0];
        *energy = -0.05 * z * z + 0.2 * x * z + 0.5 * x * x;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = -0.1 * z + 0.2 * x;
        force[5] = -force[2];
        force[0] = 0.2 * z + x;
        force[3] = -force[0];
    });
    if (at_start) {
        dimer.execute(oracle);
    } else {
        dimer.performGPRIterations(midpoint, orientation, oracle);
    }
    // The true force at this midpoint is already under the tolerance, so
    // the search returns it without a rotation sample. From execute() the
    // index stencil there certifies the saddle.
    const auto certificate =
        static_cast<std::size_t>(dimer.getForceStopCertificateCalls());
    EXPECT_EQ(measured - certificate, 1u);
    EXPECT_EQ(certificate > 0, at_start);
    EXPECT_EQ(dimer.getForceStopCertified(), at_start);
    EXPECT_TRUE(dimer.getConverged());
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
}

TEST_F(AtomicDimerTest, MeasuredRotationResidualRejectsSurrogateConvergence)
{
    verifyMeasuredRotationRejectsConvergence(false);
}

TEST_F(AtomicDimerTest, ForceQuietStartRequiresMeasuredRotationConvergence)
{
    verifyMeasuredRotationRejectsConvergence(true);
}

void AtomicDimerTest::verifyExternalTerminalCertificateHandback(bool at_start)
{
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setExternalTerminalCertificate(true);
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::size_t measured = 0;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        ++measured;
        const double z = r[5] - r[2] - 3.5;
        const double x = r[3] - r[0];
        *energy = -0.05 * z * z + 0.2 * x * z + 0.5 * x * x;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = -0.1 * z + 0.2 * x;
        force[5] = -force[2];
        force[0] = 0.2 * z + x;
        force[3] = -force[0];
    });
    if (at_start) {
        dimer.execute(oracle);
    } else {
        dimer.performGPRIterations(midpoint, orientation, oracle);
    }
    // Force is already under the tolerance at the first true evaluation.
    EXPECT_EQ(measured, 1u);
    EXPECT_TRUE(dimer.getConverged());
    if (at_start)
        EXPECT_FALSE(dimer.terminalModeIsReady());
    else
        EXPECT_TRUE(dimer.terminalModeIsReady());
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
    dimer.setExternalTerminalCertificate(false);
    EXPECT_FALSE(dimer.terminalModeIsReady());
}

TEST_F(AtomicDimerTest, FullStencilHandbackDoesNotRotateTerminalMode)
{
    verifyExternalTerminalCertificateHandback(false);
}

TEST_F(AtomicDimerTest, FullStencilHandbackDoesNotRotateForceQuietStart)
{
    verifyExternalTerminalCertificateHandback(true);
}

void AtomicDimerTest::verifyMeasuredRotationRefinesAtFixedMidpoint()
{
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.max_iter_new_pairs.outer = 2;
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    const auto rebuilds = dimer.gpr_model->fullDataRebuildsForTesting();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    const gpr::Coord fixed_midpoint = midpoint.R;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::size_t measured = 0;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        ++measured;
        const double z = r[5] - r[2] - 3.5;
        const double x = r[3] - r[0];
        *energy = -0.05 * z * z + 0.2 * x * z + 0.5 * x * x;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = -0.1 * z + 0.2 * x;
        force[5] = -force[2];
        force[0] = 0.2 * z + x;
        force[3] = -force[0];
    });
    dimer.performGPRIterations(midpoint, orientation, oracle);
    EXPECT_TRUE(dimer.getConverged());
    EXPECT_EQ(measured, 1u);
    EXPECT_LE((midpoint.R - fixed_midpoint).norm(), 1e-12);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
    EXPECT_EQ(dimer.gpr_model->fullDataRebuildsForTesting(), rebuilds);
}

void AtomicDimerTest::verifyMeasuredRotationFromPositiveCurvature()
{
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.max_iter_new_pairs.outer = 2;
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    const auto rebuilds = dimer.gpr_model->fullDataRebuildsForTesting();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    const gpr::Coord fixed_midpoint = midpoint.R;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::size_t measured = 0;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        ++measured;
        const double z = r[5] - r[2] - 3.5;
        const double x = r[3] - r[0];
        *energy = 0.05 * z * z + 0.4 * x * z + 0.5 * x * x;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = 0.1 * z + 0.4 * x;
        force[5] = -force[2];
        force[0] = 0.4 * z + x;
        force[3] = -force[0];
    });
    dimer.performGPRIterations(midpoint, orientation, oracle);
    EXPECT_TRUE(dimer.getConverged());
    EXPECT_EQ(measured, 1u);
    EXPECT_LE((midpoint.R - fixed_midpoint).norm(), 1e-12);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
    EXPECT_EQ(dimer.gpr_model->fullDataRebuildsForTesting(), rebuilds);
}

TEST_F(AtomicDimerTest,
       MeasuredRotationFindsNegativeModeFromPositiveRayleighValue)
{
    verifyMeasuredRotationFromPositiveCurvature();
}

TEST_F(AtomicDimerTest, MeasuredRotationRefinesAtTheForceConvergedMidpoint)
{
    verifyMeasuredRotationRefinesAtFixedMidpoint();
}

TEST_F(AtomicDimerTest, PositiveMeasuredCurvatureRejectsSurrogateSaddle)
{
    verifyFinalCurvatureUsesMeasuredForces(1.0);
}

TEST_F(AtomicDimerTest, RejectedCurvatureRequiresFullPosteriorRefit)
{
    verifyFinalCurvatureUsesMeasuredForces(1.0, 3.5, true);
}

TEST_F(AtomicDimerTest, FinalCurvatureReportsTheMeasuredSaddleStencil)
{
    verifyFinalCurvatureUsesMeasuredForces(-1.0);
}

TEST_F(AtomicDimerTest, ForceQuietGpPhaseCertifiesMeasuredSaddleCurvature)
{
    verifyFinalCurvatureUsesMeasuredForces(-1.0, 3.5);
}

TEST_F(AtomicDimerTest, ForceQuietGpPhaseRejectsMeasuredMinimumCurvature)
{
    verifyFinalCurvatureUsesMeasuredForces(1.0, 3.5);
}

void AtomicDimerTest::verifyForceQuietPhaseRefreshesMode()
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    gpr::Observation training;
    appendTriatomicQuadraticObservation(training, reference,
                                        Eigen::VectorXd::Zero(9));
    for (Eigen::Index coordinate = 0; coordinate < 9; ++coordinate) {
        for (double sign: {-1.0, 1.0}) {
            Eigen::VectorXd displacement = Eigen::VectorXd::Zero(9);
            displacement(coordinate) = sign * 0.05;
            appendTriatomicQuadraticObservation(training, reference,
                                                displacement);
        }
    }
    setObservedDataAndFitGPR(training);
    gpr::Observation midpoint;
    midpoint.R = reference;
    dimer.calculateApproximatePotential(midpoint);
    constexpr double force_tolerance = 0.1;
    ASSERT_LT(dimer.forceNormForConvergence(midpoint), force_tolerance);

    gpr::Coord orientation = gpr::Coord::Zero(1, 9);
    orientation(0, 3) = 1.0;
    orientation(0, 6) = -1.0;
    const auto expected =
        estimateLowestModeAndCurvatureFromGP(reference, orientation);
    ASSERT_EQ(expected.first.size(), 9);
    ASSERT_TRUE(std::isfinite(expected.second));
    ASSERT_GT(std::abs(expected.second), 1e-5);
    orientation -=
        gpr::field::flatDot(orientation, expected.first) * expected.first;
    ASSERT_GT(orientation.norm(), 1e-8);
    orientation /= orientation.norm();
    ASSERT_LT(std::abs(gpr::field::flatDot(orientation, expected.first)),
              1e-10);

    gpr::Coord latest, previous, latest_orientation, previous_orientation;
    gpr::Coord proposed;
    gpr::Index_t num_esmax = 0, num_es1 = 0;
    const auto oracle_calls = dimer.getTotalForceCalls();
    const double curvature = performRotationAndTranslationWithGPR(
        force_tolerance, midpoint, orientation, latest, previous,
        latest_orientation, previous_orientation, proposed, num_esmax, num_es1,
        0);
    EXPECT_NEAR(curvature, expected.second, 1e-8);
    EXPECT_GT(std::abs(gpr::field::flatDot(orientation, expected.first)),
              1.0 - 1e-8);
    EXPECT_TRUE(midpoint.R.isApprox(reference, 0.0));
    EXPECT_EQ(dimer.getTotalForceCalls(), oracle_calls);
    const auto& action = dimer.getFirstSurrogateActionCertificate();
    ASSERT_TRUE(action.valid);
    EXPECT_EQ(action.termination,
              atmd::DimerSurrogateActionTermination::ForceConverged);
    EXPECT_NEAR(action.curvature, expected.second, 1e-8);
}

TEST_F(AtomicDimerTest, ForceQuietGpPhaseRefreshesModeWithoutTranslation)
{
    verifyForceQuietPhaseRefreshesMode();
}

TEST_F(AtomicDimerTest, FirstSurrogateActionPreviewMatchesExecutedStep)
{
    expectFirstSurrogateActionPreviewMatchesExecutedStep(false);
}

TEST_F(AtomicDimerTest, NewGpPhaseDropsTranslationHistory)
{
    verifyTranslationHistoryResetsAtPhaseBoundary();
}

TEST_F(AtomicDimerTest,
       KappaSaddleRefinementUsesOrdinaryForceWithoutContourSolve)
{
    verifyKappaSaddleRefinement();
}

TEST_F(AtomicDimerTest, HssvdFirstSurrogateActionPreviewMatchesExecutedStep)
{
    expectFirstSurrogateActionPreviewMatchesExecutedStep(true);
}

TEST_F(AtomicDimerTest, FailedContourPreviewRetainsTheUnchangedModel)
{
    verifyFailedContourPreviewRetainsModel();
}

// The spectral trust-region step on a diagonal model: the Newton step
// inside the radius, the boundary outside it, a transverse negative mode
// left out unless measured, and the request for the mode that carries the
// residual.
TEST(RichardsonCurvatureTest, ExactForQuarticForceAndCertifiesTheSign)
{
    // Force component along a direction: F(s) = F0 + c s + b s^2 + d s^3
    // + e s^4. The central difference at h carries c + d h^2; the h, 2h
    // combination returns c exactly and the estimate returns d h^2.
    const double F0 = 0.3, c = 0.0118, b = -2.0, d = 1.5, e = -0.7;
    const auto force = [&](double s) {
        return F0 + c * s + b * s * s + d * s * s * s + e * s * s * s * s;
    };
    const double h = 0.05;
    Eigen::VectorXd at_h(1), at_2h(1);
    at_h << (force(h) - force(-h)) / (2.0 * h);
    at_2h << (force(2.0 * h) - force(-2.0 * h)) / (4.0 * h);
    EXPECT_NEAR(at_h(0), c + d * h * h, 1e-12);
    const Eigen::VectorXd extrapolated =
        gpr::optim::richardsonExtrapolate(at_h, at_2h);
    const Eigen::VectorXd estimate =
        gpr::optim::richardsonTruncation(at_h, at_2h);
    EXPECT_NEAR(extrapolated(0), c, 1e-12);
    EXPECT_NEAR(estimate(0), d * h * h, 1e-12);
    // The even residual is the cubic force scale, not the central-difference
    // error. φ(t) = t - 100 t³ has even residual 0 and central quotient -3
    // at h = 0.2, while φ'(0) = +1. |φ'''| = 600, so the error bound is
    // 600 * h² / 6 = 4, and |-3| does not clear it.
    const double anharmonic_scale =
        (0.5 * (force(h) + force(-h)) - force(0.0)) / h;
    EXPECT_NEAR(anharmonic_scale, b * h + e * h * h * h, 1e-12);
    // The screen compares against that scale and nothing else.
    EXPECT_FALSE(
        gpr::optim::curvatureResolvedByStencil(at_h(0), anharmonic_scale));
    EXPECT_TRUE(gpr::optim::curvatureResolvedByStencil(0.5, anharmonic_scale));
    EXPECT_TRUE(gpr::optim::curvatureResolvedByStencil(-0.5, anharmonic_scale));
    EXPECT_FALSE(gpr::optim::curvatureResolvedByStencil(
        0.2, std::numeric_limits<double>::quiet_NaN()));
    const auto flipped = [](double s) { return s - 100.0 * s * s * s; };
    const double flipped_step = 0.2;
    const double flipped_central =
        (flipped(flipped_step) - flipped(-flipped_step)) / (2.0 * flipped_step);
    EXPECT_NEAR(flipped_central, -3.0, 1e-12);
    EXPECT_NEAR(
        0.5 * (flipped(flipped_step) + flipped(-flipped_step)) - flipped(0.0),
        0.0, 1e-12);
    // The screen passes this stencil: its even residual is zero. Only the
    // third-derivative bound refuses the wrong sign.
    EXPECT_TRUE(gpr::optim::curvatureResolvedByStencil(flipped_central, 0.0));
    EXPECT_FALSE(gpr::optim::curvatureResolvedByThirdDerivative(
        flipped_central, 600.0, flipped_step));
    EXPECT_TRUE(gpr::optim::curvatureResolvedByThirdDerivative(0.5, 0.0, h));
    EXPECT_TRUE(gpr::optim::curvatureResolvedByThirdDerivative(-0.5, 0.0, h));
    EXPECT_FALSE(gpr::optim::curvatureResolvedByThirdDerivative(
        0.2, std::numeric_limits<double>::quiet_NaN(), h));
    // One measured side: the forward difference carries c + b h + d h^2
    // and the forward combination returns c for a quadratic force.
    const auto quadratic = [&](double s) { return F0 + c * s + b * s * s; };
    const double f_h = (quadratic(h) - quadratic(0.0)) / h;
    const double f_2h = (quadratic(2.0 * h) - quadratic(0.0)) / (2.0 * h);
    EXPECT_NEAR(f_h, c + b * h, 1e-12);
    EXPECT_NEAR(gpr::optim::richardsonForwardExtrapolate(f_h, f_2h), c, 1e-12);
    EXPECT_NEAR(gpr::optim::richardsonForwardTruncation(f_h, f_2h), b * h,
                1e-12);
    EXPECT_FALSE(gpr::optim::curvatureResolvedBySurrogate(0.0118, 0.0706));
    EXPECT_TRUE(gpr::optim::curvatureResolvedBySurrogate(0.0354, 0.0529));
    EXPECT_TRUE(gpr::optim::curvatureResolvedBySurrogate(
        0.2, std::numeric_limits<double>::quiet_NaN()));
    // The certified sign follows the extrapolated value against the
    // truncation estimate; a value inside the estimate is unresolved.
    EXPECT_EQ(gpr::optim::certifiedCurvatureSign(0.02, 0.004), 1);
    EXPECT_EQ(gpr::optim::certifiedCurvatureSign(-0.02, 0.004), -1);
    EXPECT_EQ(gpr::optim::certifiedCurvatureSign(0.002, 0.004), 0);
    EXPECT_EQ(gpr::optim::certifiedCurvatureSign(-0.002, 0.004), 0);
    EXPECT_EQ(gpr::optim::certifiedCurvatureSign(
                  std::numeric_limits<double>::quiet_NaN(), 0.004),
              0);
}

TEST(SpectralTrustRegionTest, NewtonInsideAndBoundaryOutsideTheRadius)
{
    Eigen::VectorXd curvatures(3);
    curvatures << -2.0, 1.0, 4.0;
    const Eigen::MatrixXd modes = Eigen::MatrixXd::Identity(3, 3);
    Eigen::VectorXd force(3);
    force << 0.4, -0.3, 0.8;
    const auto inside = gpr::optim::spectralTrustRegionStep(curvatures, modes,
                                                            0, force, 10.0, {});
    ASSERT_TRUE(inside.valid);
    // Reversed selected curvature: s0 = -F0 / 2; transverse Newton steps.
    EXPECT_NEAR(inside.step(0), -0.2, 1e-12);
    EXPECT_NEAR(inside.step(1), -0.3, 1e-12);
    EXPECT_NEAR(inside.step(2), 0.2, 1e-12);
    EXPECT_EQ(inside.sigma, 0.0);
    const auto outside = gpr::optim::spectralTrustRegionStep(curvatures, modes,
                                                             0, force, 0.1, {});
    ASSERT_TRUE(outside.valid);
    EXPECT_NEAR(outside.length, 0.1, 1e-8);
    EXPECT_GT(outside.sigma, 0.0);

    curvatures << -2.0, -1.0, 4.0;
    const auto flat = gpr::optim::spectralTrustRegionStep(curvatures, modes, 0,
                                                          force, 10.0, {});
    ASSERT_TRUE(flat.valid);
    EXPECT_EQ(flat.flat, 1);
    EXPECT_EQ(flat.step(1), 0.0);
    EXPECT_EQ(flat.request, 1);
    EXPECT_FALSE(flat.descends_measured);
    Eigen::VectorXd measured_direction = Eigen::VectorXd::Zero(3);
    measured_direction(1) = 1.0;
    const auto measured = gpr::optim::spectralTrustRegionStep(
        curvatures, modes, 0, force, 10.0, {{measured_direction, -1.0}});
    ASSERT_TRUE(measured.valid);
    EXPECT_TRUE(measured.descends_measured);
    EXPECT_EQ(measured.flat, 0);
    // Descent along the measured negative mode follows the force to the
    // boundary of the shifted model.
    EXPECT_GT(measured.step(1) * force(1), 0.0);
}

TEST(SpectralTrustRegionTest, RequestsLargestUnresolvedForceComponent)
{
    Eigen::VectorXd curvatures(4);
    curvatures << -2.0, -1.0, -0.5, 4.0;
    const Eigen::MatrixXd modes = Eigen::MatrixXd::Identity(4, 4);
    Eigen::VectorXd force(4);
    force << 0.4, -0.9, 0.1, 0.8;
    const auto result = gpr::optim::spectralTrustRegionStep(curvatures, modes,
                                                            0, force, 1.0, {});
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.request, 1);
    EXPECT_EQ(result.flat, 2);
    EXPECT_NEAR(result.flat_residual_sq, 0.82, 1e-14);
    EXPECT_EQ(result.step(1), 0.0);
    EXPECT_EQ(result.step(2), 0.0);
}

TEST(SpectralTrustRegionTest, MeasuredNegativeHardCaseReachesTheBoundary)
{
    const Eigen::MatrixXd modes = Eigen::MatrixXd::Identity(3, 3);
    for (const double scale: {1e-6, 1.0, 1e6}) {
        Eigen::VectorXd curvatures(3);
        curvatures << -2.0, -1.0, 4.0;
        curvatures *= scale;
        Eigen::VectorXd force(3);
        force << 0.6, 0.0, 1.0;
        force *= scale;
        const auto result = gpr::optim::spectralTrustRegionStep(
            curvatures, modes, 0, force, 1.0, {{modes.col(1), -scale}});
        ASSERT_TRUE(result.valid);
        EXPECT_TRUE(result.descends_measured);
        EXPECT_EQ(result.flat, 0);
        EXPECT_EQ(result.sigma, scale);
        EXPECT_NEAR(result.length, 1.0, 1e-14);
        EXPECT_NEAR(result.step(0), -0.2, 1e-14);
        EXPECT_NEAR(result.step(1), std::sqrt(0.92), 1e-14);
        EXPECT_NEAR(result.step(2), 0.2, 1e-14);
        Eigen::VectorXd modified_curvatures = curvatures;
        modified_curvatures(0) *= -1.0;
        Eigen::VectorXd translated_force = force;
        translated_force(0) *= -1.0;
        const double model =
            -translated_force.dot(result.step) +
            0.5 *
                result.step.dot(modified_curvatures.cwiseProduct(result.step));
        EXPECT_NEAR(model / scale, -0.66, 1e-14);
        EXPECT_NEAR(((modified_curvatures.array() + result.sigma)
                         .matrix()
                         .cwiseProduct(result.step) -
                     translated_force)
                            .norm() /
                        scale,
                    0.0, 1e-14);
    }
}

TEST(SpectralTrustRegionTest, ZeroForceStillEscapesMeasuredNegativeCurvature)
{
    Eigen::VectorXd curvatures(3);
    curvatures << -2.0, -1.0, 4.0;
    const Eigen::MatrixXd modes = Eigen::MatrixXd::Identity(3, 3);
    const auto result = gpr::optim::spectralTrustRegionStep(
        curvatures, modes, 0, Eigen::VectorXd::Zero(3), 0.5,
        {{modes.col(1), -1.0}});
    ASSERT_TRUE(result.valid);
    EXPECT_TRUE(result.descends_measured);
    EXPECT_EQ(result.step(0), 0.0);
    EXPECT_EQ(result.step(1), 0.5);
    EXPECT_EQ(result.step(2), 0.0);
    EXPECT_EQ(result.length, 0.5);
    EXPECT_EQ(result.sigma, 1.0);
}

TEST_F(AtomicDimerTest, ProjectedStepContractsToTheSurrogateSaddle)
{
    verifyProjectedStepContractsToTheSurrogateSaddle();
}

TEST_F(AtomicDimerTest, LowestModeSelectionEscapesStationaryHigherMode)
{
    gpr::FieldMatrixd gradient_jacobian(3, 3);
    gradient_jacobian.setZero();
    gradient_jacobian(0, 0) = -2.0;
    gradient_jacobian(1, 1) = 1.0;
    gradient_jacobian(2, 2) = 4.0;

    gpr::Coord mode = lowestModeFromGradientJacobian(gradient_jacobian, {});

    gpr::Coord expected(1, 3);
    expected << 1.0, 0.0, 0.0;
    ASSERT_EQ(mode.rows(), 1);
    ASSERT_EQ(mode.cols(), 3);
    EXPECT_NEAR(std::abs(gpr::field::flatDot(mode, expected)), 1.0, 1e-12);
}

TEST_F(AtomicDimerTest, ReferenceConnectedSelectionTracksNegativePathMode)
{
    Eigen::VectorXd eigenvalues(3);
    eigenvalues << -8.0, -1.0, 2.0;
    const Eigen::MatrixXd eigenvectors = Eigen::MatrixXd::Identity(3, 3);
    Eigen::VectorXd reference(3);
    reference << 0.01, 0.8, 0.6;
    reference.normalize();

    EXPECT_EQ(atmd::selectHssvdModeIndex(
                  eigenvalues, eigenvectors, reference,
                  atmd::HssvdModeSelectionPolicy::LowestCurvature),
              0);
    EXPECT_EQ(atmd::selectHssvdModeIndex(
                  eigenvalues, eigenvectors, reference,
                  atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative),
              1);
}

TEST_F(AtomicDimerTest, ReferenceConnectedSelectionFallsBackWithoutNegativeMode)
{
    Eigen::VectorXd eigenvalues(3);
    eigenvalues << 0.5, 1.0, 2.0;
    const Eigen::MatrixXd eigenvectors = Eigen::MatrixXd::Identity(3, 3);
    Eigen::VectorXd reference(3);
    reference << 0.0, 1.0, 0.0;

    EXPECT_EQ(atmd::selectHssvdModeIndex(
                  eigenvalues, eigenvectors, reference,
                  atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative),
              0);
}

// Residual dots of an unresolved connection are eigensolver noise. The larger
// of two 1e-13 overlaps must not choose the mode; the lowest-curvature mode
// is chosen instead, independent of +/- 1e-13 symmetry-zero noise in
// eigenvector components across OpenBLAS, Eigen, ScaLAPACK and cuSOLVER.
TEST_F(AtomicDimerTest, ReferenceConnectedSelectionIgnoresResidualOverlap)
{
    Eigen::VectorXd eigenvalues(4);
    eigenvalues << -2.0, -0.4, -0.1, 0.05;
    Eigen::MatrixXd eigenvectors = Eigen::MatrixXd::Zero(4, 4);
    eigenvectors.col(0) << 1.0, 0.0, 0.0, 1.0e-13;
    eigenvectors.col(1) << 0.0, 1.0, 0.0, 4.0e-13;
    eigenvectors.col(2) << 0.0, 0.0, 1.0, 1.0e-14;
    eigenvectors.col(3) << 0.0, 0.0, 0.0, 1.0;
    for (Eigen::Index i = 0; i < eigenvectors.cols(); ++i)
        eigenvectors.col(i).normalize();
    const Eigen::VectorXd reference = eigenvectors.col(3);

    EXPECT_EQ(atmd::selectHssvdModeIndex(
                  eigenvalues, eigenvectors, reference,
                  atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative),
              0);

    Eigen::MatrixXd perturbed = eigenvectors;
    perturbed(0, 1) = +1.0e-13;
    perturbed(0, 2) = -4.0e-14;
    for (Eigen::Index i = 0; i < perturbed.cols(); ++i)
        perturbed.col(i).normalize();
    EXPECT_EQ(atmd::selectHssvdModeIndex(
                  eigenvalues, perturbed, reference,
                  atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative),
              0);
    perturbed(0, 1) = -1.0e-13;
    perturbed(0, 2) = +4.0e-14;
    for (Eigen::Index i = 0; i < perturbed.cols(); ++i)
        perturbed.col(i).normalize();
    EXPECT_EQ(atmd::selectHssvdModeIndex(
                  eigenvalues, perturbed, reference,
                  atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative),
              0);

    Eigen::VectorXd connected = reference;
    connected += 1.0e-4 * eigenvectors.col(1);
    connected.normalize();
    EXPECT_EQ(atmd::selectHssvdModeIndex(
                  eigenvalues, eigenvectors, connected,
                  atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative),
              1);
}

TEST_F(AtomicDimerTest,
       ReferenceConnectedSelectionDoesNotDriftFromInitialPathMode)
{
    Eigen::VectorXd eigenvalues(3);
    eigenvalues << -4.0, -2.0, 1.0;
    const Eigen::MatrixXd eigenvectors = Eigen::MatrixXd::Identity(3, 3);

    gpr::Coord initial_path_mode(1, 3);
    initial_path_mode << 1.0, 0.0, 0.0;
    gpr::Coord current_mode(1, 3);
    current_mode << 0.2, 0.98, 0.0;
    current_mode.normalize();

    const gpr::Coord& reference = atmd::selectHssvdModeReference(
        initial_path_mode, current_mode,
        atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative, true);
    EXPECT_EQ(atmd::selectHssvdModeIndex(
                  eigenvalues, eigenvectors, reference.transpose(),
                  atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative),
              0);
    EXPECT_EQ(atmd::selectHssvdModeIndex(
                  eigenvalues, eigenvectors, current_mode.transpose(),
                  atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative),
              1);
}

TEST_F(AtomicDimerTest, PeriodicLowestModeRetainsRotationRelativeToTheCell)
{
    gpr::Coord R(1, 6);
    R << -0.5, 0., 0., 0.5, 0., 0.;
    dimer.atoms_config.cell[0] = 6.0;
    dimer.atoms_config.cell[4] = 8.0;
    dimer.atoms_config.cell[8] = 10.0;
    Eigen::VectorXd translation(6), rotation(6), stretch(6);
    translation << 1., 0., 0., 1., 0., 0.;
    rotation << 0., -1., 0., 0., 1., 0.;
    stretch << -1., 0., 0., 1., 0., 0.;
    translation.normalize();
    rotation.normalize();
    stretch.normalize();
    gpr::FieldMatrixd h = -10. * translation * translation.transpose() -
                          3. * rotation * rotation.transpose() -
                          stretch * stretch.transpose();
    const auto mode = lowestModeFromGradientJacobian(h, R);
    ASSERT_EQ(mode.size(), 6);
    EXPECT_NEAR(std::abs(mode.row(0).dot(rotation)), 1.0, 1e-12);
}

TEST_F(AtomicDimerTest, AnchoredLowestModeRetainsMotionRelativeToFrozenAtoms)
{
    gpr::Coord R(1, 6);
    R << -0.5, 0., 0., 0.5, 0., 0.;
    dimer.atoms_config.atoms_froz_active.positions = gpr::Coord::Zero(1, 3);
    Eigen::VectorXd translation(6);
    translation << 1., 0., 0., 1., 0., 0.;
    translation.normalize();
    gpr::FieldMatrixd h = Eigen::MatrixXd::Identity(6, 6) -
                          10. * translation * translation.transpose();
    const auto mode = lowestModeFromGradientJacobian(h, R);
    ASSERT_EQ(mode.size(), 6);
    EXPECT_NEAR(std::abs(mode.row(0).dot(translation)), 1.0, 1e-12);
}

TEST_F(AtomicDimerTest, LowestModeSelectionProjectsRigidBodyModes)
{
    gpr::Coord R(1, 6);
    R << 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;

    Eigen::VectorXd translation_x(6);
    translation_x << 1.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    translation_x.normalize();

    Eigen::VectorXd stretch_z(6);
    stretch_z << 0.0, 0.0, -1.0, 0.0, 0.0, 1.0;
    stretch_z.normalize();

    gpr::FieldMatrixd gradient_jacobian =
        -10.0 * (translation_x * translation_x.transpose()) -
        (stretch_z * stretch_z.transpose());

    gpr::Coord mode = lowestModeFromGradientJacobian(gradient_jacobian, R);

    gpr::Coord expected(1, 6);
    expected = stretch_z.transpose();
    ASSERT_EQ(mode.rows(), 1);
    ASSERT_EQ(mode.cols(), 6);
    EXPECT_NEAR(std::abs(gpr::field::flatDot(mode, expected)), 1.0, 1e-12);
}

TEST_F(AtomicDimerTest, LowestModeFromGPUsesHssvdHessianVectorPath)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    dimer.getGPRModel()->resetHssvdHessianVectorCallsForTesting();

    const gpr::Coord mode = estimateLowestModeFromGP(reference);

    ASSERT_EQ(mode.rows(), 1);
    ASSERT_EQ(mode.cols(), reference.cols());
    EXPECT_TRUE(mode.allFinite());
    EXPECT_NEAR(mode.norm(), 1.0, 1e-12);
    EXPECT_GT(dimer.getGPRModel()->getHssvdHessianVectorCallsForTesting(), 0u);
}

TEST_F(AtomicDimerTest, LowestModeFromGPReturnsRitzCurvature)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();
    setGPRRotationToleranceForTest(0.0);

    const auto [mode, ritz_curvature] =
        estimateLowestModeAndCurvatureFromGP(reference, seed);

    ASSERT_EQ(mode.rows(), 1);
    ASSERT_EQ(mode.cols(), reference.cols());
    ASSERT_TRUE(mode.allFinite());
    ASSERT_TRUE(std::isfinite(ritz_curvature));

    Eigen::VectorXd hv;
    ASSERT_TRUE(
        gp->calculateMeanHessianVectorHssvd(reference, mode.transpose(), hv));
    ASSERT_EQ(hv.size(), reference.cols());
    ASSERT_TRUE(hv.allFinite());
    const double direct_curvature = mode.row(0).dot(hv.transpose());

    EXPECT_NEAR(ritz_curvature, direct_curvature,
                std::max(1.0, std::abs(direct_curvature)) * 1.0e-8);
}

TEST_F(AtomicDimerTest, HssvdDualCachesForceJacobianWeightContractions)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    EXPECT_EQ(dimer.getGPRModel()->hssvdDualForceWeightRowsForTesting(),
              observed_data.R.rows());
    EXPECT_GT(dimer.getGPRModel()->hssvdDualForceWeightColsForTesting(), 0);

    gpr::Coord direction(1, 9);
    direction << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    direction.normalize();
    Eigen::VectorXd hv;
    EXPECT_TRUE(dimer.getGPRModel()->calculateMeanHessianVectorHssvd(
        reference, direction.transpose(), hv));
    EXPECT_EQ(hv.size(), reference.cols());
    EXPECT_TRUE(hv.allFinite());

    gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared;
    ASSERT_TRUE(dimer.getGPRModel()->prepareMeanHessianVectorHssvd(reference,
                                                                   prepared));
    Eigen::VectorXd hv_prepared;
    EXPECT_TRUE(dimer.getGPRModel()->applyMeanHessianVectorHssvd(
        prepared, direction.transpose(), hv_prepared));
    EXPECT_EQ(hv_prepared.size(), hv.size());
    EXPECT_NEAR((hv - hv_prepared).norm(), 0.0, 1e-10);

    gpr::Coord direction2(1, 9);
    direction2 << 0.0, 0.0, 0.0, 0.1, -0.3, 0.2, -0.1, 0.3, -0.2;
    direction2.normalize();
    Eigen::VectorXd hv2;
    Eigen::VectorXd hv2_prepared;
    EXPECT_TRUE(dimer.getGPRModel()->calculateMeanHessianVectorHssvd(
        reference, direction2.transpose(), hv2));
    EXPECT_TRUE(dimer.getGPRModel()->applyMeanHessianVectorHssvd(
        prepared, direction2.transpose(), hv2_prepared));
    EXPECT_NEAR((hv2 - hv2_prepared).norm(), 0.0, 1e-10);

    Eigen::MatrixXd directions(reference.cols(), 2);
    directions.col(0) = direction.transpose();
    directions.col(1) = direction2.transpose();
    Eigen::MatrixXd hessian_block;
    dimer.getGPRModel()->resetHssvdHessianVectorCallsForTesting();
    EXPECT_TRUE(dimer.getGPRModel()->applyMeanHessianBlockHssvd(
        prepared, directions, hessian_block));
    ASSERT_EQ(hessian_block.rows(), reference.cols());
    ASSERT_EQ(hessian_block.cols(), directions.cols());
    EXPECT_NEAR((hessian_block.col(0) - hv_prepared).norm(), 0.0, 1e-10);
    EXPECT_NEAR((hessian_block.col(1) - hv2_prepared).norm(), 0.0, 1e-10);
    EXPECT_EQ(dimer.getGPRModel()->getHssvdHessianVectorCallsForTesting(), 1u);
}

TEST_F(AtomicDimerTest,
       HssvdDualHessianVectorMatchesPredictedGradientDerivative)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    Eigen::VectorXd direction(reference.cols());
    direction << 0.0, 0.0, 0.0, -0.5, 0.1, -0.2, 0.5, -0.1, 0.2;
    direction.normalize();

    Eigen::VectorXd analytic_hv;
    ASSERT_TRUE(
        gp->calculateMeanHessianVectorHssvd(reference, direction, analytic_hv));
    ASSERT_TRUE(analytic_hv.allFinite());

    const double step = std::cbrt(std::numeric_limits<double>::epsilon()) *
                        std::max(1.0, reference.norm());
    gpr::Observation plus;
    plus.R = reference + step * direction.transpose();
    gp->calculatePotentialDispatched(plus);
    gpr::Observation minus;
    minus.R = reference - step * direction.transpose();
    gp->calculatePotentialDispatched(minus);
    ASSERT_EQ(plus.G.rows(), 1);
    ASSERT_EQ(minus.G.rows(), 1);
    const Eigen::VectorXd finite_difference_hv =
        (plus.G.row(0) - minus.G.row(0)).transpose() / (2.0 * step);

    const double scale =
        std::max({1.0, analytic_hv.norm(), finite_difference_hv.norm()});
    EXPECT_LT((analytic_hv - finite_difference_hv).norm() / scale,
              64.0 * std::cbrt(std::numeric_limits<double>::epsilon()));
}

TEST_F(AtomicDimerTest, HssvdCurvatureUsesAnalyticHessianVector)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    ASSERT_TRUE(dimer.getGPRModel()->hasReusableHssvdPosterior());

    gpr::Coord orient(1, 9);
    orient << 0.0, 0.0, 0.0, -0.45, 0.05, -0.1, 0.45, -0.05, 0.1;
    orient.normalize();

    Eigen::VectorXd hv;
    ASSERT_TRUE(dimer.getGPRModel()->calculateMeanHessianVectorHssvd(
        reference, orient.transpose(), hv));
    ASSERT_EQ(hv.size(), reference.cols());
    ASSERT_TRUE(hv.allFinite());
    const double analytic_curvature = orient.row(0).dot(hv.transpose());

    constexpr double finite_difference_curvature = 50.0;
    ASSERT_GT(std::abs(analytic_curvature - finite_difference_curvature), 1.0);

    gpr::Observation approx_obs;
    constexpr double dimer_sep = 0.01;
    approx_obs.R.resize(2, reference.cols());
    approx_obs.R.row(0) = reference.row(0);
    approx_obs.R.row(1) = reference.row(0) + dimer_sep * orient.row(0);
    approx_obs.G.resize(2, reference.cols());
    approx_obs.G.row(0).setZero();
    approx_obs.G.row(1) =
        finite_difference_curvature * dimer_sep * orient.row(0);
    approx_obs.E = gpr::FieldMatrixd::Zero(1, 2);

    const double curvature = calculateCurvatureForTest(orient, approx_obs);
    EXPECT_NEAR(curvature, analytic_curvature,
                std::max(1.0, std::abs(analytic_curvature)) * 1e-10);
}

TEST_F(AtomicDimerTest, ExactDualCurvatureContractsTheHssvdProductOnce)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    ASSERT_TRUE(gp->hasReusableHssvdPosterior());
    ASSERT_TRUE(gp->hssvdDualKernelActiveForTesting());

    gpr::Coord orient(1, 9);
    orient << 0.0, 0.0, 0.0, -0.45, 0.05, -0.1, 0.45, -0.05, 0.1;
    orient.normalize();
    const Eigen::VectorXd direction = orient.row(0).transpose();

    Eigen::VectorXd hv;
    ASSERT_TRUE(gp->calculateMeanHessianVectorHssvd(reference, direction, hv));
    ASSERT_TRUE(hv.allFinite());
    const double analytic_curvature = orient.row(0).dot(hv.transpose());

    gp->resetHssvdHessianVectorCallsForTesting();
    double reported = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(
        gp->calculateExactDirectionalCurvature(reference, direction, reported));
    EXPECT_EQ(gp->getHssvdHessianVectorCallsForTesting(), 1u);
    EXPECT_NEAR(reported, analytic_curvature,
                std::max(1.0, std::abs(analytic_curvature)) * 1e-10);
}

TEST_F(AtomicDimerTest, NonHssvdAnalyticCurvatureIsNotAForwardDifference)
{
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Coord reference = dimer.atoms_config.positions;

    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(false);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    ASSERT_FALSE(gp->hasReusableHssvdPosterior());

    gpr::Coord orient(1, reference.cols());
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient.normalize();
    const Eigen::VectorXd direction = orient.row(0).transpose();

    Eigen::MatrixXd hessian;
    ASSERT_TRUE(gp->calculateMeanHessian(reference, hessian));
    ASSERT_EQ(hessian.rows(), reference.cols());
    ASSERT_EQ(hessian.cols(), reference.cols());
    const double exact_curvature = direction.dot(hessian * direction);
    ASSERT_TRUE(std::isfinite(exact_curvature));
    double reported = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(
        gp->calculateExactDirectionalCurvature(reference, direction, reported));
    // The directional value is that kernel's dense matrix, contracted
    // once. calculateMeanHessian may assemble the same inverse-distance
    // mean through its descriptor block. The quadratic forms agree. The
    // directional call does not rebuild the matrix to force a copy.
    EXPECT_NEAR(reported, exact_curvature,
                1e-9 * std::max(1.0, std::abs(exact_curvature)));

    // The two image gradients are a forward difference of 50 along the
    // orientation. That is the value calculateCurvature used to return for
    // a non-spectral model when no installed mode was aligned with the
    // orientation, as here.
    constexpr double forward_difference_curvature = 50.0;
    ASSERT_GT(std::abs(exact_curvature - forward_difference_curvature), 1.0);
    // initializeDimerForFirstStepTrustTest installs this separation. The
    // planted image gradient is the forward difference of 50 across it.
    constexpr double dimer_sep = 0.01;

    gpr::Observation approx_obs;
    approx_obs.R.resize(2, reference.cols());
    approx_obs.R.row(0) = reference.row(0);
    approx_obs.R.row(1) = reference.row(0) + dimer_sep * orient.row(0);
    approx_obs.G.resize(2, reference.cols());
    approx_obs.G.row(0).setZero();
    approx_obs.G.row(1) =
        forward_difference_curvature * dimer_sep * orient.row(0);
    approx_obs.E = gpr::FieldMatrixd::Zero(1, 2);

    const double curvature = calculateCurvatureForTest(orient, approx_obs);
    EXPECT_EQ(curvature, reported);
    EXPECT_GT(std::abs(curvature - forward_difference_curvature), 1.0);

    // The bond chart provides a directional Jacobian, so the pullback's
    // mean curvature is Exact. The dimer curvature is that contraction, not
    // the planted forward difference.
    gp->setInternalCoordinateChart(makeHarmonicBondChart(), 1.0);
    ASSERT_TRUE(gp->getSexpAtCovarianceFunction().usesManifoldChart());
    ASSERT_FALSE(gp->hasReusableHssvdPosterior());
    const auto chart = gp->getSexpAtCovarianceFunction().assembledOperator();
    ASSERT_TRUE(chart);
    ASSERT_EQ(chart->meanCurvature(),
              gpr::KernelOperator::MeanCurvature::Exact);
    double chart_curvature = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(gp->calculateExactDirectionalCurvature(reference, direction,
                                                       chart_curvature));
    EXPECT_TRUE(std::isfinite(chart_curvature));
    const double on_chart = calculateCurvatureForTest(orient, approx_obs);
    EXPECT_EQ(on_chart, chart_curvature);
    EXPECT_GT(std::abs(on_chart - forward_difference_curvature), 1.0);
}

TEST_F(AtomicDimerTest, ExactCurvatureFollowsMeanCurvature)
{
    // The assembled geodesic operator is a sum, and a conditioned geodesic
    // heat kernel reports its child's curvature. Both are Exact. Probing
    // prepareMeanHessian refuses them: geodesic heat does not prepare one,
    // and the sum's preparation is empty unless every summand prepares one.
    initializeDimerForFirstStepTrustTest(dimer);
    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(false);
    gp->setDisableOutputNormalization(true);
    gp->getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(
        observed_data.R, 0.4);
    setObservedDataAndFitGPR(observed_data);
    ASSERT_TRUE(gp->getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
    ASSERT_FALSE(gp->hasReusableHssvdPosterior());

    const auto assembled =
        gp->getSexpAtCovarianceFunction().assembledOperator();
    ASSERT_TRUE(assembled);
    ASSERT_EQ(dynamic_cast<const gpr::GeodesicHeat*>(assembled.get()), nullptr);
    ASSERT_EQ(assembled->meanCurvature(),
              gpr::KernelOperator::MeanCurvature::Exact);

    const gpr::Coord reference = dimer.atoms_config.positions;
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(reference.cols());
    direction(2) = -1.0;
    direction(5) = 1.0;
    direction.normalize();

    double curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(gp->calculateExactDirectionalCurvature(reference, direction,
                                                       curvature));
    ASSERT_TRUE(std::isfinite(curvature));
    const auto prepared = gp->prepareMeanHessian(reference);
    ASSERT_TRUE(prepared);
    Eigen::VectorXd action;
    ASSERT_TRUE(prepared(direction, action));
    EXPECT_EQ(curvature, direction.dot(action));

    const auto* sum = dynamic_cast<const gpr::Sum*>(assembled.get());
    ASSERT_NE(sum, nullptr);
    std::shared_ptr<const gpr::KernelOperator> heat;
    for (const auto& term: sum->summands()) {
        if (dynamic_cast<const gpr::GeodesicHeat*>(term.get()) != nullptr)
            heat = term;
    }
    ASSERT_TRUE(heat);
    ASSERT_EQ(heat->meanCurvature(), gpr::KernelOperator::MeanCurvature::Exact);
    const auto conditioned = std::make_shared<gpr::ConditionedKernel>(
        heat, observed_data.R.topRows(1),
        Eigen::VectorXd::Constant(reference.cols() + 1, 1.0e-4));
    ASSERT_EQ(conditioned->meanCurvature(),
              gpr::KernelOperator::MeanCurvature::Exact);

    gpr::Observation added;
    added.R = reference;
    added.R(0, 5) += 0.04;
    added.E = gpr::FieldMatrixd::Zero(1, 1);
    added.G = gpr::Coord::Zero(1, reference.cols());
    gpr::Observation extended = observed_data;
    extended.append(added);
    ASSERT_TRUE(gp->conditionActivePosterior(extended, conditioned));
    double conditioned_curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(gp->calculateExactDirectionalCurvature(reference, direction,
                                                       conditioned_curvature));
    ASSERT_TRUE(std::isfinite(conditioned_curvature));
}

TEST_F(AtomicDimerTest, SurrogateRelaxationContinuesWithExactChartCurvature)
{
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.setUseHssvdAnalyticCurvature(true);
    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(false);
    gp->setDisableOutputNormalization(true);
    gp->getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    gp->setInternalCoordinateChart(makeHarmonicBondChart(), 1.0);

    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);
    setObservedDataAndFitGPR(observed_data);
    ASSERT_TRUE(gp->getSexpAtCovarianceFunction().usesManifoldChart());
    ASSERT_FALSE(gp->hasReusableHssvdPosterior());

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.3);
    const gpr::Coord midpoint = middle_point.R;
    gpr::Coord orient(1, 6);
    orient << 0.3, 0.0, -1.0, -0.3, 0.1, 1.0;
    orient.normalize();
    double exact = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(gp->calculateExactDirectionalCurvature(
        midpoint, orient.row(0).transpose(), exact));
    ASSERT_TRUE(std::isfinite(exact));

    // The bond chart's pullback is Exact. Its finite contraction is the
    // curvature the translation uses; the phase must not stop on a NaN.
    gpr::Coord R_latest_conv, R_previous, orient_latest_conv, orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0, num_es1 = 0;
    const double curvature = performRotationAndTranslationWithGPR(
        1e-12, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0);
    ASSERT_TRUE(std::isfinite(curvature));
    ASSERT_EQ(R_new.rows(), midpoint.rows());
    ASSERT_EQ(R_new.cols(), midpoint.cols());
    EXPECT_TRUE(R_new.allFinite());
    EXPECT_GT((R_new - midpoint).norm(), 0.0);

    const auto approximate_hessian = gp->prepareMeanHessian(midpoint);
    ASSERT_TRUE(approximate_hessian);
    const Eigen::VectorXd mode = orient.row(0).transpose();
    Eigen::VectorXd action;
    ASSERT_TRUE(approximate_hessian(mode, action));
    EXPECT_NEAR(curvature, mode.dot(action),
                1e-10 * std::max(1.0, std::abs(curvature)));
}

namespace {

class InexactCurvatureSexpat : public gpr::Sexpat {
public:
    using Sexpat::Sexpat;

    [[nodiscard]] gpr::KernelOperator::MeanCurvature meanCurvature()
        const noexcept override
    {
        return gpr::KernelOperator::MeanCurvature::Unknown;
    }
};

class RefusedMeanCurvatureSexpat : public gpr::Sexpat {
public:
    using Sexpat::Sexpat;

    [[nodiscard]] gpr::KernelOperator::MeanCurvature meanCurvature()
        const noexcept override
    {
        return gpr::KernelOperator::MeanCurvature::Refused;
    }
};

const char* inexactCurvatureNote()
{
    return "Dimer curvature is v^T H v of the posterior-mean "
           "Hessian action. The kernel does not report an exact "
           "mean curvature.\n";
}

std::size_t countInexactCurvatureNotes(const std::string& text)
{
    const std::string note = inexactCurvatureNote();
    std::size_t count = 0;
    for (std::size_t pos = 0; (pos = text.find(note, pos)) != std::string::npos;
         pos += note.size())
        ++count;
    return count;
}

}  // namespace

TEST_F(AtomicDimerTest, InexactKernelCurvatureIsLoggedOncePerSearch)
{
    initializeDimerForFirstStepTrustTest(dimer);
    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(false);
    gp->setDisableOutputNormalization(true);
    gp->getSexpAtCovarianceFunction().setMagnSigma2(1.0);

    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);
    setObservedDataAndFitGPR(observed_data);
    gp->setMapMeanKernelForTesting(std::make_shared<InexactCurvatureSexpat>(
        gp->getSexpAtCovarianceFunction()));
    gp->setMapMeanKernelOverridesHssvdForTesting(true);

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient.normalize();
    gpr::Observation approx_obs;
    approx_obs.R = dimer.atoms_config.positions;

    std::ostringstream captured;
    std::streambuf* previous = std::clog.rdbuf(captured.rdbuf());
    for (int query = 0; query < 3; ++query) {
        const double curvature = calculateCurvatureForTest(orient, approx_obs);
        EXPECT_TRUE(std::isfinite(curvature));
    }
    EXPECT_EQ(countInexactCurvatureNotes(captured.str()), 1u);
    // clear() and execute() clear the latch at the next search.
    resetInexactCurvatureLogForTest();
    const double again = calculateCurvatureForTest(orient, approx_obs);
    EXPECT_TRUE(std::isfinite(again));
    EXPECT_EQ(countInexactCurvatureNotes(captured.str()), 2u);
    std::clog.rdbuf(previous);
}

TEST_F(AtomicDimerTest, RefusedKernelCurvatureSkipsTranslation)
{
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.setUseHssvdAnalyticCurvature(true);
    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(false);
    gp->setDescriptorPredictor(false);
    gp->setDisableOutputNormalization(true);
    gp->getSexpAtCovarianceFunction().setMagnSigma2(1.0);

    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);
    setObservedDataAndFitGPR(observed_data);
    gp->setMapMeanKernelForTesting(std::make_shared<RefusedMeanCurvatureSexpat>(
        gp->getSexpAtCovarianceFunction()));
    gp->setMapMeanKernelOverridesHssvdForTesting(true);

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.3);
    const gpr::Coord midpoint = middle_point.R;
    gpr::Coord orient(1, 6);
    orient << 0.3, 0.0, -1.0, -0.3, 0.1, 1.0;
    orient.normalize();

    gpr::Observation approx_obs;
    approx_obs.R = midpoint;
    EXPECT_TRUE(std::isnan(calculateCurvatureForTest(orient, approx_obs)));

    gpr::Coord R_latest_conv, R_previous, orient_latest_conv, orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0, num_es1 = 0;
    const double curvature = performRotationAndTranslationWithGPR(
        1e-12, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0);
    EXPECT_TRUE(std::isnan(curvature));
    EXPECT_TRUE(middle_point.R.isApprox(midpoint));
    if (R_new.rows() == midpoint.rows() && R_new.cols() == midpoint.cols())
        EXPECT_EQ((R_new - midpoint).norm(), 0.0);
}

namespace {

// The inverse-distance Hessian, without the Exact classification. A kernel
// that does not override meanCurvature reports Unknown.
class UnclassifiedCurvatureSexpat final : public gpr::Sexpat {
public:
    using gpr::Sexpat::Sexpat;

    [[nodiscard]] MeanCurvature meanCurvature() const noexcept override
    {
        return MeanCurvature::Unknown;
    }
};

// The identity chart without a directional Jacobian. Its pullback refuses
// the mean curvature.
class ChartWithoutCurvature final : public gpr::geometry::CoordinateChart {
public:
    explicit ChartWithoutCurvature(Eigen::Index dof)
        : anchor_(Eigen::VectorXd::Zero(dof)),
          basis_(Eigen::MatrixXd::Identity(dof, dof)),
          projector_(basis_)
    {
    }
    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return anchor_.size();
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return anchor_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept override
    {
        return basis_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentProjector()
        const noexcept override
    {
        return projector_;
    }
    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& positions) const override
    {
        return positions - anchor_;
    }
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd&) const override
    {
        return basis_;
    }

private:
    Eigen::VectorXd anchor_;
    Eigen::MatrixXd basis_;
    Eigen::MatrixXd projector_;
};

std::size_t countOccurrences(const std::string& text, const std::string& word)
{
    std::size_t count = 0;
    for (auto at = text.find(word); at != std::string::npos;
         at = text.find(word, at + word.size()))
        ++count;
    return count;
}

}  // namespace

void AtomicDimerTest::verifyInexactCurvatureNoteOncePerSearch()
{
    initializeDimerForFirstStepTrustTest(dimer);
    const gpr::Coord reference = dimer.atoms_config.positions;
    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(false);
    gp->setDisableOutputNormalization(true);
    gp->getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);
    setObservedDataAndFitGPR(observed_data);
    gp->setMapMeanKernelForTesting(
        std::make_shared<UnclassifiedCurvatureSexpat>(
            gp->getSexpAtCovarianceFunction()));
    gp->setMapMeanKernelOverridesHssvdForTesting(true);

    gpr::Coord orient = gpr::Coord::Zero(1, reference.cols());
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient.normalize();
    const Eigen::VectorXd direction = orient.row(0).transpose();
    double exact = 0.0;
    ASSERT_FALSE(
        gp->calculateExactDirectionalCurvature(reference, direction, exact));
    EXPECT_TRUE(std::isnan(exact));
    const auto hessian = gp->prepareMeanHessian(reference);
    ASSERT_TRUE(hessian);
    Eigen::VectorXd action;
    ASSERT_TRUE(hessian(direction, action));
    const double expected = direction.dot(action);
    ASSERT_TRUE(std::isfinite(expected));

    gpr::Observation approx_obs;
    approx_obs.R.resize(2, reference.cols());
    approx_obs.R.row(0) = reference.row(0);
    approx_obs.R.row(1) = reference.row(0) + 0.01 * orient.row(0);
    approx_obs.G = gpr::Coord::Zero(2, reference.cols());
    approx_obs.E = gpr::FieldMatrixd::Zero(1, 2);

    // Every inner rotation of a search asks for the curvature again.
    const std::string note =
        "The kernel does not report an exact mean curvature.";
    std::string within_search;
    {
        ClogCapture capture;
        for (int call = 0; call < 3; ++call)
            EXPECT_EQ(calculateCurvatureForTest(orient, approx_obs), expected);
        within_search = capture.text();
    }
    EXPECT_EQ(countOccurrences(within_search, note), 1u);
    EXPECT_TRUE(dimer.inexact_curvature_logged_);

    // execute begins the next search, and clear ends this one.
    gp->setMapMeanKernelForTesting(nullptr);
    gp->setMapMeanKernelOverridesHssvdForTesting(false);
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer, 0.2);
    dimer.setRejectHigherIndexSurrogateConvergence(false);
    dimer.inexact_curvature_logged_ = true;
    pot::PotentialWrapper potential([](long n, const double* R, const int*,
                                       double* force, double* energy, double*,
                                       const double*) {
        const double displacement = R[5] - R[2] - 3.6;
        *energy = -0.5 * displacement * displacement;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = -displacement;
        force[5] = displacement;
    });
    dimer.execute(potential);
    EXPECT_TRUE(dimer.getConverged());
    EXPECT_FALSE(dimer.inexact_curvature_logged_);
    dimer.inexact_curvature_logged_ = true;
    dimer.clear();
    EXPECT_FALSE(dimer.inexact_curvature_logged_);
}

TEST_F(AtomicDimerTest, InexactCurvatureNoteIsLoggedOncePerSearch)
{
    verifyInexactCurvatureNoteOncePerSearch();
}

void AtomicDimerTest::verifyRefusedCurvatureSkipsTranslation()
{
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.setUseHssvdAnalyticCurvature(true);
    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(false);
    gp->setDisableOutputNormalization(true);
    gp->getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    gpr::Observation observed_data;
    for (const double z: {2.6, 2.8, 3.0, 3.2, 3.5, 3.8})
        appendHarmonicBondObservation(observed_data, z);
    setObservedDataAndFitGPR(observed_data);
    const auto refused = std::make_shared<gpr::Pullback>(
        std::make_shared<ChartWithoutCurvature>(6), 1.0, 0.7);
    ASSERT_EQ(refused->meanCurvature(),
              gpr::KernelOperator::MeanCurvature::Refused);
    gpr::Observation extended = observed_data;
    appendHarmonicBondObservation(extended, 3.4);
    ASSERT_TRUE(gp->conditionActivePosterior(extended, refused));
    ASSERT_FALSE(gp->hasReusableHssvdPosterior());

    gpr::Observation middle_point;
    appendHarmonicBondObservation(middle_point, 3.3);
    const gpr::Coord midpoint = middle_point.R;
    gpr::Coord orient(1, 6);
    orient << 0.3, 0.0, -1.0, -0.3, 0.1, 1.0;
    orient.normalize();
    const Eigen::VectorXd direction = orient.row(0).transpose();
    double exact = 0.0;
    EXPECT_FALSE(
        gp->calculateExactDirectionalCurvature(midpoint, direction, exact));
    EXPECT_TRUE(std::isnan(exact));
    const auto hessian = gp->prepareMeanHessian(midpoint);
    ASSERT_TRUE(hessian);
    Eigen::VectorXd action;
    EXPECT_FALSE(hessian(direction, action));

    // The planted image gradients are a forward difference of 50. A refusal
    // is NaN, not that stencil.
    gpr::Observation approx_obs;
    approx_obs.R.resize(2, midpoint.cols());
    approx_obs.R.row(0) = midpoint.row(0);
    approx_obs.R.row(1) = midpoint.row(0) + 0.01 * orient.row(0);
    approx_obs.G = gpr::Coord::Zero(2, midpoint.cols());
    approx_obs.G.row(1) = 50.0 * 0.01 * orient.row(0);
    approx_obs.E = gpr::FieldMatrixd::Zero(1, 2);
    EXPECT_TRUE(std::isnan(calculateCurvatureForTest(orient, approx_obs)));

    gpr::Coord R_latest_conv, R_previous, orient_latest_conv, orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0, num_es1 = 0;
    double curvature = 0.0;
    std::string relaxation_log;
    {
        ClogCapture capture;
        curvature = performRotationAndTranslationWithGPR(
            1e-12, middle_point, orient, R_latest_conv, R_previous,
            orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0);
        relaxation_log = capture.text();
    }
    EXPECT_TRUE(std::isnan(curvature));
    // No translation was taken from the NaN curvature.
    EXPECT_EQ(R_new.size(), 0);
    EXPECT_TRUE((middle_point.R.array() == midpoint.array()).all());
    EXPECT_EQ(num_esmax, 1);
    EXPECT_NE(
        relaxation_log.find("Stopped relaxation phase: non-finite curvature"),
        std::string::npos);
}

TEST_F(AtomicDimerTest, RefusedCurvatureIsNaNAndSkipsTranslation)
{
    verifyRefusedCurvatureSkipsTranslation();
}

TEST_F(AtomicDimerTest, HssvdVarianceReportsGradientUncertainty)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    gpr::Observation variance_probe;
    variance_probe.R = reference;
    variance_probe.R(0, 4) += 0.07;
    variance_probe.R(0, 8) -= 0.05;

    gp->calculateVarianceDispatched(variance_probe);

    ASSERT_EQ(variance_probe.E.rows(), 1);
    ASSERT_EQ(variance_probe.E.cols(), 1);
    ASSERT_EQ(variance_probe.G.rows(), 1);
    ASSERT_EQ(variance_probe.G.cols(), reference.cols());
    EXPECT_TRUE(variance_probe.E.allFinite());
    EXPECT_TRUE(variance_probe.G.allFinite());
    EXPECT_GT(variance_probe.G.cwiseAbs().maxCoeff(), 0.0);
}

TEST_F(AtomicDimerTest, HssvdDualLocalActiveSetUsesStableSparsePosterior)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    gpr::Coord direction(1, 9);
    direction << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    direction.normalize();

    Eigen::VectorXd full_hv;
    ASSERT_TRUE(gp->calculateMeanHessianVectorHssvd(
        reference, direction.transpose(), full_hv));

    gp->setHssvdLocalActiveSetSize(static_cast<int>(observed_data.R.rows()));
    Eigen::VectorXd full_cap_hv;
    ASSERT_TRUE(gp->calculateMeanHessianVectorHssvd(
        reference, direction.transpose(), full_cap_hv));
    ASSERT_EQ(full_hv.size(), full_cap_hv.size());
    EXPECT_NEAR((full_hv - full_cap_hv).norm(), 0.0, 1e-10);

    gp->setHssvdLocalActiveSetSize(4);
    gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared;
    ASSERT_TRUE(gp->prepareMeanHessianVectorHssvd(reference, prepared));
    EXPECT_EQ(gp->hssvdLastLocalActiveSetConfigCountForTesting(), 4);
    EXPECT_EQ(gp->hssvdLastLocalActiveSetObservationCountForTesting(),
              4 * (reference.cols() + 1));
    EXPECT_NEAR(gp->hssvdLastLocalActiveSetConditionNumberForTesting(), 1.0,
                1e-12);

    Eigen::VectorXd local_hv;
    EXPECT_TRUE(gp->applyMeanHessianVectorHssvd(prepared, direction.transpose(),
                                                local_hv));
    EXPECT_EQ(local_hv.size(), reference.cols());
    EXPECT_TRUE(local_hv.allFinite());
}

TEST_F(AtomicDimerTest,
       HssvdLocalActiveSetAcceleratesJointObservationCovariance)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    gpr::Coord chain(3, 9);
    chain.row(0) = reference.row(0);
    chain.row(1) = observed_data.R.row(2);
    chain.row(2) = observed_data.R.row(4);

    gpr::EigenMatrix full_cov;
    gp->setHssvdLocalPosteriorActiveSetSize(0);
    gp->calculateObservationPosteriorCovariance(chain, full_cov);
    const Eigen::Index observation_channels = chain.rows() * (chain.cols() + 1);
    ASSERT_EQ(full_cov.rows(), observation_channels);
    ASSERT_EQ(full_cov.cols(), observation_channels);

    gpr::EigenMatrix full_cap_cov;
    gp->setHssvdLocalPosteriorActiveSetSize(
        static_cast<int>(observed_data.R.rows()));
    gp->calculateObservationPosteriorCovariance(chain, full_cap_cov);
    ASSERT_EQ(full_cap_cov.rows(), full_cov.rows());
    ASSERT_EQ(full_cap_cov.cols(), full_cov.cols());
    EXPECT_NEAR((full_cap_cov - full_cov).norm(), 0.0, 1e-10);

    gpr::EigenMatrix local_cov;
    gp->setHssvdLocalActiveSetSize(0);
    gp->setHssvdLocalPosteriorActiveSetSize(4);
    gp->calculateObservationPosteriorCovariance(chain, local_cov);
    ASSERT_EQ(local_cov.rows(), observation_channels);
    ASSERT_EQ(local_cov.cols(), observation_channels);
    EXPECT_TRUE(local_cov.allFinite());
    EXPECT_EQ(gp->hssvdLastLocalPosteriorConfigCountForTesting(), 4);
    EXPECT_EQ(gp->hssvdLastLocalPosteriorObservationCountForTesting(),
              4 * (reference.cols() + 1));
    EXPECT_NEAR(gp->hssvdLastLocalPosteriorConditionNumberForTesting(), 1.0,
                1e-12);
    for (Eigen::Index i = 0; i < local_cov.rows(); ++i) {
        EXPECT_GE(local_cov(i, i), 0.0);
        for (Eigen::Index j = i + 1; j < local_cov.cols(); ++j)
            EXPECT_NEAR(local_cov(i, j), local_cov(j, i), 1e-12);
    }

    gpr::EigenMatrix exact_cov_with_local_cap;
    gp->calculateObservationPosteriorCovariance(chain, exact_cov_with_local_cap,
                                                /*allow_hssvd_local=*/false);
    ASSERT_EQ(exact_cov_with_local_cap.rows(), full_cov.rows());
    ASSERT_EQ(exact_cov_with_local_cap.cols(), full_cov.cols());
    EXPECT_NEAR((exact_cov_with_local_cap - full_cov).norm(), 0.0, 1e-10);
    EXPECT_EQ(gp->hssvdLastLocalPosteriorConfigCountForTesting(), 0);

    gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared;
    ASSERT_TRUE(gp->prepareMeanHessianVectorHssvd(reference, prepared));
    EXPECT_EQ(gp->hssvdLastLocalActiveSetConfigCountForTesting(),
              observed_data.R.rows());

    gp->setHssvdLocalActiveSetSize(4);
    ASSERT_TRUE(gp->prepareMeanHessianVectorHssvd(reference, prepared));
    EXPECT_EQ(gp->hssvdLastLocalActiveSetConfigCountForTesting(), 4);
}

TEST_F(AtomicDimerTest, LowestModeFromGPUsesCurrentOrientationSeed)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();

    dimer.getGPRModel()->resetHssvdHessianVectorCallsForTesting();
    const gpr::Coord mode = estimateLowestModeFromGP(reference, seed);

    ASSERT_EQ(mode.rows(), 1);
    ASSERT_EQ(mode.cols(), reference.cols());
    EXPECT_TRUE(mode.allFinite());
    EXPECT_NEAR(mode.norm(), 1.0, 1e-12);
    EXPECT_LE(dimer.getGPRModel()->getHssvdHessianVectorCallsForTesting(), 3u);
}

TEST_F(AtomicDimerTest, LowestModeFromGPUsesDimerAngularTolerance)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();

    setGPRRotationToleranceForTest(0.0);
    dimer.getGPRModel()->resetHssvdHessianVectorCallsForTesting();
    const gpr::Coord tight_mode = estimateLowestModeFromGP(reference, seed);
    const auto tight_calls =
        dimer.getGPRModel()->getHssvdHessianVectorCallsForTesting();

    setGPRRotationToleranceForTest(0.2);
    dimer.getGPRModel()->resetHssvdHessianVectorCallsForTesting();
    const gpr::Coord angular_mode = estimateLowestModeFromGP(reference, seed);
    const auto angular_calls =
        dimer.getGPRModel()->getHssvdHessianVectorCallsForTesting();

    ASSERT_EQ(tight_mode.rows(), 1);
    ASSERT_EQ(angular_mode.rows(), 1);
    ASSERT_EQ(angular_mode.cols(), reference.cols());
    EXPECT_TRUE(angular_mode.allFinite());
    EXPECT_GE(std::abs(gpr::field::flatDot(tight_mode, angular_mode)),
              std::cos(0.2));
    EXPECT_GT(angular_calls, 0u);
    EXPECT_LT(angular_calls, tight_calls);
}

TEST_F(AtomicDimerTest, PureStepReusesApproximationForAlignedHssvdMode)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();
    gpr::Coord orient = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orient.rows(), 1);
    ASSERT_EQ(orient.cols(), reference.cols());

    const std::size_t extra_predict_calls =
        performPureWithInitialApproxPredictDeltaForTest(reference, orient);

    EXPECT_EQ(extra_predict_calls, 0u);
}

TEST_F(AtomicDimerTest, PureStepSkipsHssvdModeWhenFiniteDimerIsAligned)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();
    gpr::Coord orient = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orient.rows(), 1);
    ASSERT_EQ(orient.cols(), reference.cols());

    dimer.getGPRModel()->resetHssvdHessianVectorCallsForTesting();
    const std::size_t hvp_calls =
        performPureWithCertifiedApproxHssvdHvpDeltaForTest(reference, orient);

    EXPECT_EQ(hvp_calls, 0u);
}

TEST_F(AtomicDimerTest, AnalyticHssvdPureStepUsesModeDespiteAlignedStencil)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    dimer.setUseHssvdAnalyticCurvature(true);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();
    gpr::Coord orient = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orient.rows(), 1);
    ASSERT_EQ(orient.cols(), reference.cols());

    dimer.getGPRModel()->resetHssvdHessianVectorCallsForTesting();
    const std::size_t hvp_calls =
        performPureWithCertifiedApproxHssvdHvpDeltaForTest(reference, orient);

    EXPECT_GT(hvp_calls, 0u);
}

TEST_F(AtomicDimerTest, AnalyticHssvdAlignmentTracksCertifiedModeAfterSeed)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Coord start = reference;
    start(0, 1) += 0.35;
    start(0, 4) -= 0.15;

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.num_iter.value = 2;
    params.num_bigiter.value = 3;
    params.num_iter_rot_gp.value = 0;
    params.initrot_nogp.value = 1;
    params.num_iter_initrot.value = 0;
    params.T_dimer.value = 1.0e-8;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.01;
    params.gp_sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-8;
    params.sigma2.value = 1e-8;
    params.magnSigma2.value = 1.0;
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
    params.es_threshold.value = 1e-14;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    params.use_prune.value = false;

    gpr::AtomsConfiguration config = makeSingleTypeConfig(start);
    gpr::Observation init_mid;
    init_mid.R = start;

    gpr::Coord provisional_seed(1, reference.cols());
    provisional_seed.setZero();
    provisional_seed(0, 3) = 1.0;
    provisional_seed(0, 6) = -1.0;
    provisional_seed /= provisional_seed.norm();
    dimer.initialize(params, observed_data, init_mid, provisional_seed, config);
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    const gpr::Coord mode = estimateLowestModeFromGP(start);
    ASSERT_EQ(mode.rows(), 1);
    ASSERT_EQ(mode.cols(), reference.cols());
    Eigen::VectorXd seed_vec = Eigen::VectorXd::Unit(reference.cols(), 0);
    const Eigen::VectorXd mode_vec = mode.row(0).transpose();
    seed_vec -= mode_vec.dot(seed_vec) * mode_vec;
    if (seed_vec.norm() < 1e-12) {
        seed_vec = Eigen::VectorXd::Unit(reference.cols(), 1);
        seed_vec -= mode_vec.dot(seed_vec) * mode_vec;
    }
    seed_vec.normalize();
    gpr::Coord seed(1, reference.cols());
    seed.row(0) = seed_vec.transpose();
    ASSERT_LT(std::abs(gpr::field::flatDot(seed, mode)), 0.85);

    dimer.initialize(params, observed_data, init_mid, seed, config);
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setAlignmentAbortTol(0.85);

    const Eigen::VectorXd curvature =
        (Eigen::VectorXd(reference.cols()) << -1.7, 0.8, 1.2, 1.9, -0.6, 0.7,
         0.5, 1.4, -0.9)
            .finished();
    pot::PotentialWrapper quadratic([reference, curvature](
                                        long N, const double* R,
                                        const int* /*atomicNrs*/, double* F,
                                        double* U, double* /*variance*/,
                                        const double* /*box*/) {
        const Eigen::Map<const Eigen::VectorXd> x(R, 3 * N);
        const Eigen::VectorXd displacement = x - reference.row(0).transpose();
        const Eigen::VectorXd gradient = curvature.cwiseProduct(displacement);
        U[0] = 0.5 * displacement.dot(gradient);
        for (long i = 0; i < 3 * N; ++i)
            F[i] = gradient(i);
    });

    dimer.execute(quadratic);

    EXPECT_GT(dimer.getPhaseHistory().size(), static_cast<std::size_t>(1));

    atmd::AtomicDimer path_leashed_dimer;
    path_leashed_dimer.initialize(params, observed_data, init_mid, seed,
                                  config);
    path_leashed_dimer.getGPRModel()->setHssvdBackend(true);
    path_leashed_dimer.getGPRModel()->setDisableOutputNormalization(true);
    path_leashed_dimer.setUseHssvdAnalyticCurvature(true);
    path_leashed_dimer.setAlignmentAbortTol(0.85);
    path_leashed_dimer.setPreserveInitialAlignmentReference(true);
    path_leashed_dimer.execute(quadratic);

    EXPECT_EQ(path_leashed_dimer.getPhaseHistory().size(),
              static_cast<std::size_t>(1));
    EXPECT_EQ(path_leashed_dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::AlignmentLoss);

    atmd::AtomicDimer non_descent_dimer;
    non_descent_dimer.initialize(params, observed_data, init_mid, seed, config);
    non_descent_dimer.getGPRModel()->setHssvdBackend(true);
    non_descent_dimer.getGPRModel()->setDisableOutputNormalization(true);
    non_descent_dimer.setUseHssvdAnalyticCurvature(true);
    non_descent_dimer.setHssvdModeSelectionPolicy(
        atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative);
    non_descent_dimer.setAlignmentAbortTol(0.85);
    non_descent_dimer.setPreserveInitialAlignmentReference(true);
    non_descent_dimer.setLeashRelaxWhenClose(true);
    non_descent_dimer.execute(quadratic);

    const auto& non_descent_history = non_descent_dimer.getPhaseHistory();
    ASSERT_EQ(non_descent_history.size(), static_cast<std::size_t>(1));
    EXPECT_EQ(non_descent_dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::MeasuredNonDescent);
    EXPECT_TRUE(non_descent_history.back().oracle_certified);
    EXPECT_FALSE(non_descent_history.back().measured_descent_certified);
    EXPECT_LT(non_descent_history.back().curvature, 0.0);
}

TEST_F(AtomicDimerTest, PureStepRefreshesApproximationForNearlyAlignedHssvdMode)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    setGPRRotationToleranceForTest(0.01);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();
    const gpr::Coord mode = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(mode.rows(), 1);
    ASSERT_EQ(mode.cols(), reference.cols());

    Eigen::VectorXd tangent = Eigen::VectorXd::Zero(reference.cols());
    tangent(1) = 1.0;
    const Eigen::VectorXd mode_vec = mode.transpose();
    tangent -= mode_vec.dot(tangent) * mode_vec;
    tangent.normalize();
    constexpr double theta = 0.005;
    Eigen::VectorXd perturbed =
        std::cos(theta) * mode_vec + std::sin(theta) * tangent;
    gpr::Coord approx_orient(1, reference.cols());
    approx_orient.row(0) = perturbed.transpose();
    gpr::Coord orient = mode;

    const std::size_t extra_predict_calls =
        performPureWithApproxOrientPredictDeltaForTest(reference, approx_orient,
                                                       orient);

    EXPECT_EQ(extra_predict_calls, 1u);
}

TEST_F(AtomicDimerTest, PureStepRequiresAngleCertificateForHssvdSkip)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    setGPRRotationToleranceForTest(0.0);
    setGPRRotationIterationsForTest(3);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();
    gpr::Coord orient = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orient.rows(), 1);
    ASSERT_EQ(orient.cols(), reference.cols());
    ASSERT_TRUE(orient.allFinite());

    gp->resetHssvdHessianVectorCallsForTesting();
    (void)estimateLowestModeFromGP(reference, orient);
    const std::size_t certificate_hvp =
        gp->getHssvdHessianVectorCallsForTesting();
    ASSERT_GT(certificate_hvp, 0u);

    gp->resetHssvdHessianVectorCallsForTesting();
    const auto [potential_delta, hvp_delta] =
        performPureWithInitialApproxModelPotentialAndHvpDeltasForTest(reference,
                                                                      orient);

    (void)potential_delta;
    EXPECT_GT(hvp_delta, certificate_hvp);
}

void AtomicDimerTest::verifyAnalyticHessianRotation()
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    gpr::Observation training;
    appendTriatomicQuadraticObservation(training, reference,
                                        Eigen::VectorXd::Zero(9));
    for (Eigen::Index axis = 0; axis < 9; ++axis) {
        for (double sign: {-1.0, 1.0}) {
            Eigen::VectorXd displacement = Eigen::VectorXd::Zero(9);
            displacement(axis) = sign * 0.03;
            appendTriatomicQuadraticObservation(training, reference,
                                                displacement);
        }
    }
    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(training);
    ASSERT_TRUE(gp->hasReusableHssvdPosterior());

    Eigen::VectorXd seed(9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.1, 0.0, 0.5, -0.1, 0.0;
    seed.normalize();
    Eigen::VectorXd hseed;
    ASSERT_TRUE(
        gp->calculateMeanHessianVectorDispatched(reference, seed, hseed));
    Eigen::VectorXd tangent = hseed - seed.dot(hseed) * seed;
    ASSERT_GT(tangent.norm(), 1e-6);
    tangent.normalize();
    Eigen::VectorXd htangent;
    ASSERT_TRUE(
        gp->calculateMeanHessianVectorDispatched(reference, tangent, htangent));
    Eigen::Matrix<double, 9, 2> plane, hplane;
    plane << seed, tangent;
    hplane << hseed, htangent;
    const Eigen::Matrix2d projected = plane.transpose() * hplane;
    // The off-diagonal pair is two Hessian-vector products. Each product
    // sums one kernel term per training row and coordinate, and the
    // symmetry residual scales with the entry, one ulp per addend of
    // both products, not with a fixed absolute cutoff.
    const double entry =
        std::max(std::abs(projected(0, 1)), std::abs(projected(1, 0)));
    const double addends = 2.0 * static_cast<double>(training.R.rows()) *
                           static_cast<double>(plane.rows());
    EXPECT_NEAR(
        projected(0, 1), projected(1, 0),
        entry * std::numeric_limits<double>::epsilon() * addends * addends);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(projected);
    ASSERT_EQ(eig.info(), Eigen::Success);
    const Eigen::VectorXd expected = plane * eig.eigenvectors().col(0);

    gpr::Coord orient = seed.transpose();
    gpr::Observation midpoint;
    midpoint.R = reference;
    gpr::Observation observations;
    observations.R.resize(2, 9);
    observations.R.row(0) = reference;
    observations.R.row(1) = reference + dimer.dimer_sep * orient;
    dimer.calculateApproximatePotential(observations);
    gpr::LBFGSInfo history;
    history.clear();
    history.num_cg_iter = history.num_lbfgs_iter = 9;
    (void)dimer.rotateDimer(0.0, orient, history, midpoint, observations);
    EXPECT_NEAR(std::abs(orient.row(0).dot(expected)), 1.0, 1e-10);

    gpr::Observation endpoint;
    endpoint.R = observations.R.bottomRows(1);
    gp->calculatePotentialDispatched(endpoint);
    EXPECT_NEAR((observations.G.row(1) - endpoint.G.row(0)).norm(), 0.0, 1e-12);
    EXPECT_NEAR(observations.E(0, 1), endpoint.E(0, 0), 1e-12);
}

TEST_F(AtomicDimerTest, RotationMinimizesTheAnalyticHessianInItsPlane)
{
    verifyAnalyticHessianRotation();
}

TEST_F(AtomicDimerTest, PureStepUsesTrialRotationForUncertifiedHssvdMode)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    setGPRRotationToleranceForTest(0.01);
    setGPRRotationIterationsForTest(3);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();
    gpr::Coord orient = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orient.rows(), 1);
    ASSERT_EQ(orient.cols(), reference.cols());
    ASSERT_TRUE(orient.allFinite());

    gp->resetHssvdHessianVectorCallsForTesting();
    const auto [potential_delta, hvp_delta] =
        performPureWithInitialApproxModelPotentialAndHvpDeltasForTest(reference,
                                                                      orient);

    EXPECT_GT(potential_delta, 0u);
    EXPECT_GT(hvp_delta, 0u);
}

TEST_F(AtomicDimerTest, PureStepKeepsFiniteRotationForSelfOwnedHssvdMode)
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    setGPRRotationToleranceForTest(0.1);
    setGPRRotationIterationsForTest(3);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();
    gpr::Coord orient = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orient.rows(), 1);
    ASSERT_EQ(orient.cols(), reference.cols());
    ASSERT_TRUE(orient.allFinite());

    gp->resetHssvdHessianVectorCallsForTesting();
    (void)estimateLowestModeFromGP(reference, orient);
    const std::size_t certificate_hvp =
        gp->getHssvdHessianVectorCallsForTesting();
    ASSERT_GT(certificate_hvp, 0u);

    gp->resetHssvdHessianVectorCallsForTesting();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const auto [potential_delta, hvp_delta] =
        performPureWithInitialApproxModelPotentialAndHvpDeltasForTest(reference,
                                                                      orient);
    const std::string output = testing::internal::GetCapturedStdout() +
                               testing::internal::GetCapturedStderr();

    (void)potential_delta;
    (void)hvp_delta;
    EXPECT_NE(output.find("  Inner rotational iteration: 0"),
              std::string::npos);
    EXPECT_EQ(output.find("  Inner rotational iteration: 1"),
              std::string::npos);
    EXPECT_EQ(output.find("Skipped iterative dimer rotation"),
              std::string::npos);
}

// An attached session model is fitted on absolute energies. The dimer's
// zero-level cut (every row shifted by the midpoint energy, a gprd
// convention for its self-owned model) left such a model a constant of
// tens of eV to absorb: on 10_tetrazine the surrogate gradient at the
// escape seed fell from 0.29 to 0.006 eV/A after the cut and the search
// reported convergence where the oracle measured 0.29 eV/A. Attached
// models keep absolute energies; the self-owned model keeps its cut.
TEST_F(AtomicDimerTest, AttachedModelKeepsAbsoluteEnergies)
{
    gpr::GaussianProcessRegression external_gp;
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference, &external_gp);

    const double offset = -50.0;
    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }
    observed_data.E.array() += offset;
    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);

    const Eigen::VectorXd curvature =
        (Eigen::VectorXd(reference.cols()) << -1.7, 0.8, 1.2, 1.9, -0.6, 0.7,
         0.5, 1.4, -0.9)
            .finished();
    pot::PotentialWrapper quadratic([reference, curvature, offset](
                                        long N, const double* R,
                                        const int* /*atomicNrs*/, double* F,
                                        double* U, double* /*variance*/,
                                        const double* /*box*/) {
        const Eigen::Map<const Eigen::VectorXd> x(R, 3 * N);
        const Eigen::VectorXd displacement = x - reference.row(0).transpose();
        const Eigen::VectorXd gradient = curvature.cwiseProduct(displacement);
        U[0] = offset + 0.5 * displacement.dot(gradient);
        for (long i = 0; i < 3 * N; ++i)
            F[i] = gradient(i);
    });
    dimer.execute(quadratic);

    ASSERT_GT(dimer.getEnergyZeroLevel().size(), 0);
    EXPECT_DOUBLE_EQ(dimer.getEnergyZeroLevel()(0, 0), 0.0);
    // Rows the search added carry absolute energies next to the fitted set.
    const auto& energies = dimer.getEnergyForAllObservationPointsRef();
    for (Eigen::Index r = 0; r < energies.rows(); ++r)
        EXPECT_LT(energies(r, 0), offset + 5.0) << "row " << r;
    EXPECT_LT(dimer.getFinalEnergy(), offset + 5.0);
}

// A search seeded on an existing training set with an already evaluated
// midpoint (the index-certificate escape) keeps that set. The
// "initial point already evaluated" branch replaced the set with the one
// row: on 10_tetrazine the attached model was refit on 2 rows.
TEST_F(AtomicDimerTest, EvaluatedSeedAppendsToTheAttachedTrainingSet)
{
    gpr::GaussianProcessRegression external_gp;
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 5> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }
    const Eigen::Index n_init = observed_data.R.rows();
    gpr::Observation seeded_mid;
    seeded_mid.R = reference;
    seeded_mid.R(0, 3) += 0.02;
    const Eigen::VectorXd curvature =
        (Eigen::VectorXd(reference.cols()) << -1.7, 0.8, 1.2, 1.9, -0.6, 0.7,
         0.5, 1.4, -0.9)
            .finished();
    {
        const Eigen::VectorXd d =
            seeded_mid.R.row(0).transpose() - reference.row(0).transpose();
        const Eigen::VectorXd g = curvature.cwiseProduct(d);
        seeded_mid.E.resize(1, 1);
        seeded_mid.E(0, 0) = 0.5 * d.dot(g);
        seeded_mid.G = g.transpose();
    }
    initializeTriatomicDimerForHssvdTest(dimer, reference, &external_gp,
                                         &observed_data, &seeded_mid);
    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    pot::PotentialWrapper quadratic([reference, curvature](
                                        long N, const double* R,
                                        const int* /*atomicNrs*/, double* F,
                                        double* U, double* /*variance*/,
                                        const double* /*box*/) {
        const Eigen::Map<const Eigen::VectorXd> x(R, 3 * N);
        const Eigen::VectorXd displacement = x - reference.row(0).transpose();
        const Eigen::VectorXd gradient = curvature.cwiseProduct(displacement);
        U[0] = 0.5 * displacement.dot(gradient);
        for (long i = 0; i < 3 * N; ++i)
            F[i] = gradient(i);
    });
    dimer.execute(quadratic);
    EXPECT_GE(dimer.getEnergyForAllObservationPointsRef().rows(), n_init + 1);
}

TEST_F(AtomicDimerTest, PureStepKeepsFiniteRotationForExternalHssvdMode)
{
    gpr::GaussianProcessRegression external_gp;

    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference, &external_gp);

    gpr::Observation observed_data;
    observed_data.clear();
    const std::array<std::array<double, 9>, 7> displacements = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.04, 0.01, 0.0, 0.04, -0.01, 0.0, 0.0, 0.0, 0.0},
        {0.03, -0.02, 0.01, -0.02, 0.01, -0.01, -0.01, 0.01, 0.0},
        {0.0, 0.03, -0.02, 0.01, -0.02, 0.0, -0.01, -0.01, 0.02},
        {-0.02, 0.0, 0.03, 0.01, 0.02, -0.02, 0.01, -0.02, -0.01},
        {0.01, -0.03, 0.02, 0.0, 0.01, 0.01, -0.01, 0.02, -0.03},
        {-0.03, 0.02, -0.01, 0.02, -0.01, 0.03, 0.01, -0.01, -0.02},
    }};
    for (const auto& raw: displacements) {
        Eigen::VectorXd displacement(reference.cols());
        for (Eigen::Index i = 0; i < reference.cols(); ++i)
            displacement(i) = raw[static_cast<std::size_t>(i)];
        appendTriatomicQuadraticObservation(observed_data, reference,
                                            displacement);
    }

    auto* gp = dimer.getGPRModel();
    gp->setHssvdBackend(true);
    gp->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(observed_data);
    setGPRRotationToleranceForTest(0.0);
    setGPRRotationIterationsForTest(3);

    gpr::Coord seed(1, 9);
    seed << 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0;
    seed.normalize();
    gpr::Coord orient = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orient.rows(), 1);
    ASSERT_EQ(orient.cols(), reference.cols());
    ASSERT_TRUE(orient.allFinite());

    gp->resetHssvdHessianVectorCallsForTesting();
    (void)estimateLowestModeFromGP(reference, orient);
    const std::size_t certificate_hvp =
        gp->getHssvdHessianVectorCallsForTesting();
    ASSERT_GT(certificate_hvp, 0u);

    gp->resetHssvdHessianVectorCallsForTesting();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const auto [potential_delta, hvp_delta] =
        performPureWithInitialApproxModelPotentialAndHvpDeltasForTest(reference,
                                                                      orient);
    const std::string output = testing::internal::GetCapturedStdout() +
                               testing::internal::GetCapturedStderr();

    (void)potential_delta;
    (void)hvp_delta;
    EXPECT_NE(output.find("  Inner rotational iteration: 0"),
              std::string::npos);
    EXPECT_EQ(output.find("  Inner rotational iteration: 1"),
              std::string::npos);
    EXPECT_EQ(output.find("Skipped iterative dimer rotation"),
              std::string::npos);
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

TEST(DimerRelaxationCycleCertificateTest, PeriodOneAtCoordinateResolution)
{
    gpr::Coord current(1, 3);
    current << 0.0681049, 0.0, 0.0;
    const gpr::Coord proposed = current;

    const auto cert = atmd::certifyDimerRelaxationCycle(
        current, proposed, /*preceding=*/nullptr, /*force_current=*/0.1,
        /*force_preceding=*/0.2);

    EXPECT_TRUE(cert.terminate);
    EXPECT_EQ(cert.kind, atmd::DimerRelaxationCycleKind::PeriodOne);
    EXPECT_TRUE(cert.retain_current);
}

TEST(DimerRelaxationCycleCertificateTest,
     RepeatedTrustStepStopsBeforeTheCycleCloses)
{
    // A limited step the surrogate repeats. The geometries are still
    // distinct, so the coordinate cycle has not closed, and another
    // iteration would rebuild the same posterior.
    gpr::Coord step(1, 3);
    step << 0.05, 0.0, 0.0;
    EXPECT_TRUE(
        atmd::repeatedProjectedTrustStep(step, -13.1458, step, -13.1458));
    gpr::Coord shifted = step;
    shifted(0) += 1.0e-4;
    EXPECT_FALSE(
        atmd::repeatedProjectedTrustStep(shifted, -13.1458, step, -13.1458));
    EXPECT_FALSE(atmd::repeatedProjectedTrustStep(step, -11.0, step, -13.1458));
}

TEST(DimerRelaxationCycleCertificateTest, PeriodTwoSelectsLowerForceMember)
{
    // Baker03-style two-state relaxation: distances 0.0681049 <-> 0.0703296.
    gpr::Coord preceding(1, 3);
    preceding << 0.0681049, 0.0, 0.0;
    gpr::Coord current(1, 3);
    current << 0.0703296, 0.0, 0.0;
    // Map of current returns to preceding.
    const gpr::Coord proposed = preceding;

    {
        const auto prefer_current = atmd::certifyDimerRelaxationCycle(
            current, proposed, &preceding, /*force_current=*/0.05,
            /*force_preceding=*/0.20);
        EXPECT_TRUE(prefer_current.terminate);
        EXPECT_EQ(prefer_current.kind,
                  atmd::DimerRelaxationCycleKind::PeriodTwo);
        EXPECT_TRUE(prefer_current.retain_current);
    }
    {
        const auto prefer_preceding = atmd::certifyDimerRelaxationCycle(
            current, proposed, &preceding, /*force_current=*/0.20,
            /*force_preceding=*/0.05);
        EXPECT_TRUE(prefer_preceding.terminate);
        EXPECT_EQ(prefer_preceding.kind,
                  atmd::DimerRelaxationCycleKind::PeriodTwo);
        EXPECT_FALSE(prefer_preceding.retain_current);
    }
    {
        // Equal force: retain current (stable selection).
        const auto tie = atmd::certifyDimerRelaxationCycle(
            current, proposed, &preceding, /*force_current=*/0.1,
            /*force_preceding=*/0.1);
        EXPECT_TRUE(tie.terminate);
        EXPECT_TRUE(tie.retain_current);
    }
}

TEST(DimerRelaxationCycleCertificateTest, ProgressingStateIsNotACycle)
{
    gpr::Coord preceding(1, 3);
    preceding << 0.0, 0.0, 0.0;
    gpr::Coord current(1, 3);
    current << 0.1, 0.0, 0.0;
    gpr::Coord proposed(1, 3);
    proposed << 0.2, 0.0, 0.0;

    const auto cert = atmd::certifyDimerRelaxationCycle(
        current, proposed, &preceding, /*force_current=*/1.0,
        /*force_preceding=*/1.0);

    EXPECT_FALSE(cert.terminate);
    EXPECT_EQ(cert.kind, atmd::DimerRelaxationCycleKind::None);
}

TEST(DimerRelaxationCycleCertificateTest,
     ResolvedTrustRadiusStepsAreNotGeometryCycles)
{
    gpr::Coord current(1, 6);
    current << -2.0, 0.5, 0.25, 2.0, -0.5, -0.25;
    for (double step: {1e-6, std::ldexp(1.0, -20), std::ldexp(1.0, -30)}) {
        gpr::Coord proposed = current;
        proposed(0, 0) += step;
        const auto certificate = atmd::certifyDimerRelaxationCycle(
            current, proposed, nullptr, 0.075, 0.075);
        EXPECT_FALSE(certificate.terminate) << "step=" << step;
        EXPECT_EQ(certificate.kind, atmd::DimerRelaxationCycleKind::None);
    }
}

TEST(DimerRelaxationCycleCertificateTest,
     OnlyFiniteCoordinatesCanCertifyARepeatedState)
{
    gpr::Coord current = gpr::Coord::Constant(1, 3, 2.0);
    gpr::Coord proposed = current;
    proposed(0, 0) = std::nextafter(current(0, 0), 3.0);
    EXPECT_TRUE(atmd::dimerGeometriesCoincide(current, proposed));
    proposed(0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(atmd::dimerGeometriesCoincide(current, proposed));
    EXPECT_FALSE(atmd::dimerGeometriesCoincide(proposed, proposed));
    proposed(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(atmd::dimerGeometriesCoincide(current, proposed));
}

TEST(DimerRelaxationCycleCertificateTest,
     FirstStepWithoutPrecedingCannotBePeriodTwo)
{
    gpr::Coord current(1, 3);
    current << 0.1, 0.0, 0.0;
    gpr::Coord proposed(1, 3);
    proposed << 0.2, 0.0, 0.0;
    gpr::Coord empty;

    const auto no_prec = atmd::certifyDimerRelaxationCycle(
        current, proposed, /*preceding=*/nullptr, 1.0, 1.0);
    EXPECT_FALSE(no_prec.terminate);

    const auto empty_prec =
        atmd::certifyDimerRelaxationCycle(current, proposed, &empty, 1.0, 1.0);
    EXPECT_FALSE(empty_prec.terminate);
}

// Steps until the walk is found to circulate, at most limit.
template <class Place, class Force>
int stepsUntilItCirculates(atmd::DimerWalkRecurrence& recurrence, int limit,
                           const Place& place, const Force& force)
{
    gpr::Coord point(1, 3), mode(1, 3);
    for (int step = 0; step <= limit; ++step) {
        const auto [x, y] = place(step);
        point << x, y, 0.0;
        mode << static_cast<double>(step), 0.0, 0.0;
        if (recurrence.circulates(point, mode, force(step), -1.0 - step))
            return step;
    }
    return limit + 1;
}

TEST(DimerWalkRecurrenceTest, StepsBackAcrossASurfaceCirculate)
{
    // Twenty steps lead to the surface y = 0. From there every step crosses
    // it and moves on by 0.4 percent of its length.
    const auto place = [](int step) {
        const double x = step < 20 ? 0.05 * step : 1.0 + 1.2e-7 * (step - 20);
        const double y = step < 20 ? 0.0 : (step % 2 == 0 ? 1.5e-5 : -1.5e-5);
        return std::pair{x, y};
    };
    // Every step is a decrease, by 1e-11.
    const auto force = [](int step) { return 0.582134 - 1.0e-11 * step; };
    atmd::DimerWalkRecurrence recurrence;
    EXPECT_EQ(stepsUntilItCirculates(recurrence, 4096, place, force), 128);
    // The last point has the lowest force, and it keeps its own mode.
    EXPECT_NEAR(recurrence.path(), 64 * 3.0e-5, 1.0e-6);
    EXPECT_NEAR(recurrence.distance(), 64 * 1.2e-7, 1.0e-10);
    EXPECT_EQ(recurrence.lowest().positions(0, 0), place(128).first);
    EXPECT_EQ(recurrence.lowest().force, force(128));
    EXPECT_EQ(recurrence.lowest().orientation(0, 0), 128.0);
    EXPECT_EQ(recurrence.lowest().curvature, -129.0);
}

TEST(DimerWalkRecurrenceTest, CycleOfManyStepsCirculates)
{
    // Forty steps go once round a circle, and the force swings with them.
    const auto place = [](int step) {
        const double angle = 2.0 * std::numbers::pi * step / 40.0;
        return std::pair{0.1 * std::cos(angle), 0.1 * std::sin(angle)};
    };
    const auto force = [](int step) {
        return 0.5 + 0.1 * std::sin(2.0 * std::numbers::pi * step / 40.0);
    };
    atmd::DimerWalkRecurrence recurrence;
    EXPECT_EQ(stepsUntilItCirculates(recurrence, 4096, place, force), 256);
    EXPECT_NEAR(recurrence.lowest().force, 0.4, 1.0e-12);
}

TEST(DimerWalkRecurrenceTest, WalkThatGoesSomewhereGoesOn)
{
    // The force rises on the way out of a minimum.
    const auto place = [](int step) {
        return std::pair{0.01 * step, step % 2 == 0 ? 0.0 : 0.01};
    };
    const auto force = [](int step) { return 0.1 + 1.0e-3 * step; };
    atmd::DimerWalkRecurrence recurrence;
    EXPECT_EQ(stepsUntilItCirculates(recurrence, 4096, place, force), 4097);
}

TEST(DimerWalkRecurrenceTest, WalkThatConvergesGoesOn)
{
    // The walk swings across a narrow valley and hardly moves along it. The
    // force falls by a thousandth in every step.
    const auto force = [](int step) { return std::pow(0.999, step); };
    const auto place = [&](int step) {
        const double y = 0.01 * force(step);
        return std::pair{1.0e-6 * step, step % 2 == 0 ? y : -y};
    };
    atmd::DimerWalkRecurrence recurrence;
    EXPECT_EQ(stepsUntilItCirculates(recurrence, 4096, place, force), 4097);
}

TEST(DimerWalkRecurrenceTest, RepeatedPointIsNoStep)
{
    // The walk can judge a point twice, with a fresh translation the second
    // time.
    const auto twice = [](int call) {
        return std::pair{0.0, (call / 2) % 2 == 0 ? 0.0 : 1.0};
    };
    const auto force = [](int) { return 1.0; };
    atmd::DimerWalkRecurrence recurrence;
    EXPECT_EQ(stepsUntilItCirculates(recurrence, 4096, twice, force), 2 * 128);
    // A walk that stays where it is has no path.
    const auto rest = [](int) { return std::pair{0.5, 0.5}; };
    atmd::DimerWalkRecurrence resting;
    EXPECT_EQ(stepsUntilItCirculates(resting, 1024, rest, force), 1025);
}

TEST(DimerRelaxationProgressCertificateTest,
     NegativeCurvatureRequiresStrictResidualDescent)
{
    EXPECT_FALSE(atmd::shouldTerminateDimerRelaxationForLostProgress(
        /*curvature=*/-1.0, /*current_residual=*/2.0,
        /*proposed_residual=*/1.0));
    EXPECT_TRUE(atmd::shouldTerminateDimerRelaxationForLostProgress(
        /*curvature=*/-1.0, /*current_residual=*/2.0,
        /*proposed_residual=*/2.0));
    EXPECT_TRUE(atmd::shouldTerminateDimerRelaxationForLostProgress(
        /*curvature=*/-1.0, /*current_residual=*/2.0,
        /*proposed_residual=*/3.0));

    EXPECT_FALSE(atmd::shouldTerminateDimerRelaxationForLostProgress(
        /*curvature=*/1.0, /*current_residual=*/2.0,
        /*proposed_residual=*/3.0));
    EXPECT_TRUE(atmd::shouldTerminateDimerRelaxationForLostProgress(
        /*curvature=*/1.0, /*current_residual=*/2.0,
        /*proposed_residual=*/std::numeric_limits<double>::infinity()));
}

TEST(DimerRelaxationProgressCertificateTest,
     ResidualBacktrackAppliesAcrossNegativeCurvatureBasin)
{
    EXPECT_TRUE(atmd::shouldBacktrackDimerRelaxationForResidualDecrease(
        /*curvature=*/-1975.1, /*current_residual=*/11.615));
    EXPECT_TRUE(atmd::shouldBacktrackDimerRelaxationForResidualDecrease(
        /*curvature=*/-1.0, /*current_residual=*/0.2));
    EXPECT_FALSE(atmd::shouldBacktrackDimerRelaxationForResidualDecrease(
        /*curvature=*/1.0, /*current_residual=*/0.2));
}

TEST(DimerRelaxationProgressCertificateTest,
     BacktrackFindsFirstStrictResidualDecrease)
{
    gpr::Coord current(1, 1);
    current << 0.0;
    gpr::Coord proposed(1, 1);
    proposed << 1.0;

    const auto result = atmd::backtrackDimerRelaxationForResidualDecrease(
        current, proposed, /*current_residual=*/1.0,
        [](const gpr::Coord& positions) { return 4.0 * positions(0, 0); });

    ASSERT_TRUE(result.accepted);
    EXPECT_DOUBLE_EQ(result.positions(0, 0), 0.125);
    EXPECT_DOUBLE_EQ(result.residual, 0.5);
    EXPECT_EQ(result.evaluations, 4);
}

TEST(DimerRelaxationProgressCertificateTest,
     BacktrackStopsAtCoordinateResolutionWithoutDescent)
{
    gpr::Coord current(1, 1);
    current << 0.0;
    gpr::Coord proposed(1, 1);
    proposed << 1.0;

    const auto result = atmd::backtrackDimerRelaxationForResidualDecrease(
        current, proposed, /*current_residual=*/1.0,
        [](const gpr::Coord&) { return 1.0; });

    EXPECT_FALSE(result.accepted);
    EXPECT_GT(result.evaluations, 0);
}

TEST(DimerRelaxationProgressCertificateTest,
     ResidualGlobalizationHandsStalledTrustedTrialToOracle)
{
    EXPECT_EQ(atmd::selectDimerResidualGlobalizationAction(
                  /*curvature=*/-1.0, /*current_residual=*/2.0,
                  /*backtrack_accepted=*/true),
              atmd::DimerResidualGlobalizationAction::AcceptBacktrackedTrial);
    EXPECT_EQ(atmd::selectDimerResidualGlobalizationAction(
                  /*curvature=*/-1.0, /*current_residual=*/2.0,
                  /*backtrack_accepted=*/false),
              atmd::DimerResidualGlobalizationAction::OracleTrustedTrial);
    EXPECT_EQ(atmd::selectDimerResidualGlobalizationAction(
                  /*curvature=*/1.0, /*current_residual=*/2.0,
                  /*backtrack_accepted=*/false),
              atmd::DimerResidualGlobalizationAction::AcceptTrial);
    EXPECT_EQ(atmd::selectDimerResidualGlobalizationAction(
                  /*curvature=*/-1.0,
                  /*current_residual=*/
                  std::numeric_limits<double>::infinity(),
                  /*backtrack_accepted=*/false),
              atmd::DimerResidualGlobalizationAction::OracleTrustedTrial);
}

TEST(DimerRelaxationProgressCertificateTest,
     PathLeashedBurstHandsBackAtFirstMeasuredNonDescent)
{
    using Action = atmd::DimerOracleProgressAction;

    EXPECT_EQ(atmd::selectDimerOracleProgressAction(
                  /*path_leashed_recovery=*/true,
                  /*oracle_certified=*/true, /*best_oracle_force=*/0.5,
                  /*trial_oracle_force=*/0.4),
              Action::ContinueBurst);
    EXPECT_EQ(atmd::selectDimerOracleProgressAction(
                  /*path_leashed_recovery=*/true,
                  /*oracle_certified=*/true, /*best_oracle_force=*/0.5,
                  /*trial_oracle_force=*/0.5),
              Action::RestoreBestAndHandBack);
    EXPECT_EQ(atmd::selectDimerOracleProgressAction(
                  /*path_leashed_recovery=*/true,
                  /*oracle_certified=*/true, /*best_oracle_force=*/0.5,
                  /*trial_oracle_force=*/0.6),
              Action::RestoreBestAndHandBack);
    EXPECT_EQ(atmd::selectDimerOracleProgressAction(
                  /*path_leashed_recovery=*/false,
                  /*oracle_certified=*/true, /*best_oracle_force=*/0.5,
                  /*trial_oracle_force=*/0.6),
              Action::ContinueBurst);
    EXPECT_EQ(atmd::selectDimerOracleProgressAction(
                  /*path_leashed_recovery=*/true,
                  /*oracle_certified=*/false, /*best_oracle_force=*/0.5,
                  /*trial_oracle_force=*/0.6),
              Action::ContinueBurst);
}

TEST(DimerRelaxationProgressCertificateTest,
     MeasuredModelErrorRequiresRefitWithoutForbiddingAccurateUphillSteps)
{
    for (const double scale: {1e-3, 1.0, 1e3}) {
        EXPECT_TRUE(atmd::dimerOracleTrialNeedsRefit(
            0.265575 * scale, 0.268247 * scale, 0.003 * scale, 0.306133 * scale,
            0.05 * scale));
        EXPECT_FALSE(atmd::dimerOracleTrialNeedsRefit(
            0.1 * scale, 0.2 * scale, 0.1 * scale, 0.005 * scale,
            0.05 * scale));
        EXPECT_FALSE(atmd::dimerOracleTrialNeedsRefit(
            0.2 * scale, 0.1 * scale, 0.1 * scale, 0.3 * scale, 0.05 * scale));
    }
}

TEST(DimerRelaxationProgressCertificateTest,
     TrustMeritUsesTheMeasuredReferenceUnderSurrogateBias)
{
    for (const double scale: {1e-3, 1.0, 1e3}) {
        Eigen::RowVectorXd measured(6), prediction(6), trial(6);
        measured << 0.08, 0.0, 0.0, -0.08, 0.0, 0.0;
        prediction = 2.0 * measured;
        trial = 0.9375 * prediction;
        measured *= scale;
        prediction *= scale;
        trial *= scale;
        const auto corrected = gpr::optim::consistentGradientPrediction(
            measured, prediction, trial);
        const Eigen::RowVectorXd expected = 0.875 * measured;
        EXPECT_LT((corrected - expected).norm(), 1e-14 * scale);
        const double actual_reduction =
            measured.head(3).squaredNorm() - expected.head(3).squaredNorm();
        const double predicted_reduction =
            measured.head(3).squaredNorm() - corrected.head(3).squaredNorm();
        EXPECT_LT(measured.head(3).squaredNorm() - trial.head(3).squaredNorm(),
                  0.0);
        EXPECT_GT(predicted_reduction, 0.0);
        EXPECT_NEAR(actual_reduction / predicted_reduction, 1.0, 1e-13);
        EXPECT_EQ(gpr::optim::consistentGradientPrediction(measured, prediction,
                                                           prediction),
                  measured);
    }
}

TEST(DimerRelaxationProgressCertificateTest,
     AccurateForceIncreasesDoNotCollapseModelTrust)
{
    for (const double scale: {1e-3, 1.0, 1e3}) {
        Eigen::RowVectorXd reference(6), change(6);
        reference << 0.08, 0.0, 0.0, -0.08, 0.0, 0.0;
        change << 0.01, 0.02, 0.0, -0.01, -0.02, 0.0;
        reference *= scale;
        change *= scale;
        EXPECT_GT((reference + change).norm(), reference.norm());
        EXPECT_EQ(gpr::optim::gradientChangeAgreement(change, change), 1.0);
        EXPECT_EQ(gpr::optim::gradientChangeAgreement(change, -change), -1.0);
        EXPECT_NEAR(gpr::optim::gradientChangeAgreement(change, 0.5 * change),
                    0.5, 1e-14);
        const Eigen::RowVectorXd zero = Eigen::RowVectorXd::Zero(6);
        EXPECT_EQ(gpr::optim::gradientChangeAgreement(zero, zero), 0.5);
        EXPECT_EQ(gpr::optim::gradientChangeAgreement(change, zero), 0.0);
        EXPECT_EQ(gpr::optim::gradientChangeAgreement(zero, change), 0.0);
    }
}

TEST(RichardsonCurvature, RefinedSignIsUnresolvedInsideTheStencilScales)
{
    using gpr::optim::RefinedCurvatureSign;
    using gpr::optim::refinedCurvatureSign;
    // 10_ene: -0.0024 and -0.0007 eV/A^2 at a refined resolution of 5e-4
    // against an anharmonic scale of 0.002.
    EXPECT_EQ(refinedCurvatureSign(-0.0024, 5e-4, 0.002),
              RefinedCurvatureSign::Negative);
    EXPECT_EQ(refinedCurvatureSign(-0.0007, 5e-4, 0.002),
              RefinedCurvatureSign::Unresolved);
    // 17_oxycope: -6e-5 against 5e-4.
    EXPECT_EQ(refinedCurvatureSign(-6e-5, 2e-5, 5e-4),
              RefinedCurvatureSign::Unresolved);
    EXPECT_EQ(refinedCurvatureSign(0.02, 2e-5, 5e-4),
              RefinedCurvatureSign::Positive);
    // Without an anharmonic scale the refinement's own resolution decides.
    EXPECT_EQ(refinedCurvatureSign(-6e-5, 2e-5,
                                   std::numeric_limits<double>::quiet_NaN()),
              RefinedCurvatureSign::Negative);
    EXPECT_EQ(gpr::optim::refinedCurvatureResolution(5e-4, -0.002), 0.002);
}

TEST(ConsistentForceModel,
     MeasuredTrialTrustAgreementShrinksOnlyOnContradiction)
{
    using gpr::optim::measuredTrialTrustAgreement;
    // A contradicted model keeps the TREGO agreement.
    EXPECT_EQ(measuredTrialTrustAgreement(0.1, false, 0.01, 0.05, 0.75), 0.1);
    // A calibrated interior trial is not shrunk.
    EXPECT_EQ(measuredTrialTrustAgreement(0.1, true, 0.01, 0.05, 0.75), 0.75);
    EXPECT_EQ(measuredTrialTrustAgreement(0.9, true, 0.01, 0.05, 0.75), 0.9);
    // A calibrated trial that used the radius grows it.
    EXPECT_EQ(measuredTrialTrustAgreement(0.1, true, 0.05, 0.05, 0.75), 1.0);
}

TEST(ConsistentForceModel, GradientDifferenceRetainsCorrelationAndNoise)
{
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(8, 8);
    covariance.topLeftCorner(2, 2).setConstant(1000.0);
    for (Eigen::Index k = 0; k < 3; ++k) {
        covariance.block<2, 2>(2 + 2 * k, 2 + 2 * k) << 1e-6, 0.9e-6, 0.9e-6,
            1e-6;
    }
    const auto latent = gpr::optim::gradientChangeVariance(covariance, 3, 0.0);
    EXPECT_LT((latent.array() - 2e-7).matrix().norm(), 1e-20);
    const auto predictive =
        gpr::optim::gradientChangeVariance(covariance, 3, 1e-6);
    EXPECT_LT((predictive.array() - 2.2e-6).matrix().norm(), 1e-20);

    // A constant gradient bias cancels from a change prediction. Its size
    // cannot decide whether the measured change contradicts that model.
    const Eigen::RowVector3d reference(0.1, 0.0, 0.0);
    const Eigen::RowVector3d trial(0.11, 0.0, 0.0);
    const Eigen::RowVector3d bias(0.5, 0.0, 0.0);
    const Eigen::RowVectorXd prediction =
        gpr::optim::consistentGradientPrediction(reference, reference + bias,
                                                 trial + bias);
    const double change_error2 = (trial - prediction).squaredNorm();
    EXPECT_GT(bias.squaredNorm(), covariance(2, 2));
    EXPECT_LT(change_error2, predictive.sum());
    EXPECT_EQ(gpr::optim::measuredTrialTrustAgreement(
                  0.0, change_error2 <= predictive.sum(), 0.01, 0.01, 0.75),
              1.0);

    const auto noisy = gpr::optim::gradientChangeVariance(
        Eigen::MatrixXd::Zero(8, 8), 3, 1e-6);
    EXPECT_LT(Eigen::RowVector3d(1e-4, 0.0, 0.0).squaredNorm(), noisy.sum());
    covariance(2, 3) = covariance(3, 2) = 2e-6;
    EXPECT_THROW(gpr::optim::gradientChangeVariance(covariance, 3, 1e-6),
                 std::domain_error);
    EXPECT_THROW(gpr::optim::gradientChangeVariance(covariance, 2, 1e-6),
                 std::invalid_argument);
}

TEST(ConsistentForceModel, LikelihoodNoiseCannotExpandAnUnresolvedForceModel)
{
    for (double scale: {1e-3, 1.0, 1e3}) {
        Eigen::RowVector3d measured(0.01 * scale, 0.0, 0.0);
        Eigen::RowVector3d predicted(-0.005 * scale, 0.0, 0.0);
        const double error = (measured - predicted).norm();
        const double variance = 0.0006 * scale * scale;
        const double force_scale =
            atmd::dimerPosteriorActionForceScale(0.005 * scale, 0.0001 * scale);
        ASSERT_LT(error * error, variance);
        const bool calibrated = gpr::optim::measuredForceChangeCalibrated(
            error, variance, force_scale);
        EXPECT_FALSE(calibrated);
        const double rho =
            gpr::optim::gradientChangeAgreement(measured, predicted);
        ASSERT_LT(rho, 0.0);
        EXPECT_DOUBLE_EQ(gpr::optim::measuredTrialTrustAgreement(
                             rho, calibrated, 0.01, 0.01, 0.75),
                         rho);

        predicted = 0.99 * measured;
        EXPECT_TRUE(gpr::optim::measuredForceChangeCalibrated(
            (measured - predicted).norm(), variance, force_scale));
        EXPECT_FALSE(gpr::optim::measuredForceChangeCalibrated(
            (measured - predicted).norm(), 1e-10 * scale * scale, force_scale));
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(gpr::optim::measuredForceChangeCalibrated(nan, 1.0, 1.0));
    EXPECT_FALSE(gpr::optim::measuredForceChangeCalibrated(0.1, nan, 1.0));
    EXPECT_FALSE(gpr::optim::measuredForceChangeCalibrated(0.1, 1.0, nan));
    EXPECT_FALSE(gpr::optim::measuredForceChangeCalibrated(-0.1, 1.0, 1.0));
    EXPECT_FALSE(gpr::optim::measuredForceChangeCalibrated(0.1, -1.0, 1.0));
    EXPECT_FALSE(gpr::optim::measuredForceChangeCalibrated(0.1, 1.0, 0.0));
}

TEST(DimerRelaxationProgressCertificateTest,
     ForceChangeAgreementIsStableAcrossFloatingPointScales)
{
    for (const double scale: {1e-300, 1.0, 1e300}) {
        Eigen::RowVectorXd measured(3), predicted(3);
        measured << scale, 0.5 * scale, -scale;
        predicted = 0.5 * measured;
        EXPECT_NEAR(gpr::optim::gradientChangeAgreement(measured, predicted),
                    0.5, 1e-14);
    }
}

TEST(DimerRelaxationProgressCertificateTest,
     TrustMeritRejectsMismatchedOrNonfiniteGradients)
{
    const Eigen::RowVectorXd valid = Eigen::RowVectorXd::Ones(6);
    const Eigen::RowVectorXd short_row = Eigen::RowVectorXd::Ones(3);
    const Eigen::RowVectorXd empty;
    Eigen::RowVectorXd invalid = valid;
    invalid(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(gpr::optim::consistentGradientPrediction(empty, empty, empty),
                 std::invalid_argument);
    EXPECT_THROW(
        gpr::optim::consistentGradientPrediction(valid, short_row, valid),
        std::invalid_argument);
    EXPECT_THROW(
        gpr::optim::consistentGradientPrediction(valid, valid, short_row),
        std::invalid_argument);
    EXPECT_THROW(
        gpr::optim::consistentGradientPrediction(invalid, valid, valid),
        std::invalid_argument);
    EXPECT_THROW(
        gpr::optim::consistentGradientPrediction(valid, invalid, valid),
        std::invalid_argument);
    EXPECT_THROW(
        gpr::optim::consistentGradientPrediction(valid, valid, invalid),
        std::invalid_argument);
}

TEST(DimerRelaxationProgressCertificateTest,
     ForceReversalCannotHideAnArbitrarilyBadPrediction)
{
    for (const double scale: {1e-3, 1.0, 1e3}) {
        // An opposite trial force makes the measured change larger than
        // the error of a zero-force prediction, regardless of overshoot.
        EXPECT_TRUE(atmd::dimerOracleTrialNeedsRefit(
            0.1 * scale, 2.0 * scale, 2.1 * scale, 2.0 * scale, 0.05 * scale));
        EXPECT_FALSE(atmd::dimerOracleTrialNeedsRefit(
            0.1 * scale, 2.0 * scale, 2.1 * scale, 0.001 * scale,
            0.05 * scale));
    }
}

TEST(DimerRelaxationProgressCertificateTest,
     TrialRejectionIgnoresAConstantGradientBias)
{
    for (double scale: {1e-3, 1.0, 1e3}) {
        const Eigen::RowVector3d reference(0.08 * scale, 0.0, 0.0);
        const Eigen::RowVector3d trial(0.09 * scale, 0.0, 0.0);
        const Eigen::RowVector3d bias(0.5 * scale, 0.0, 0.0);
        const auto prediction = gpr::optim::consistentGradientPrediction(
            reference, reference + bias, trial + bias);
        const double tolerance = 0.01 * scale;
        EXPECT_FALSE(atmd::dimerOracleTrialNeedsRefit(
            reference.norm(), trial.norm(), (trial - reference).norm(),
            (trial - prediction).norm(), tolerance));
        const Eigen::RowVector3d reversed(-0.2 * scale, 0.0, 0.0);
        EXPECT_TRUE(atmd::dimerOracleTrialNeedsRefit(
            reference.norm(), reversed.norm(), (reversed - reference).norm(),
            (reversed - prediction).norm(), tolerance));
    }
}

TEST(DimerRelaxationProgressCertificateTest,
     PosteriorTrustControlsGlobalizationOutsideLocalForceBasin)
{
    using Action = atmd::DimerProposalGlobalizationAction;
    constexpr double force_tolerance = 0.2;

    EXPECT_EQ(atmd::selectDimerProposalGlobalizationAction(
                  /*curvature=*/-3.0, /*current_residual=*/1.0, force_tolerance,
                  /*proposed_force_variance=*/0.01),
              Action::AcceptTrustedTrial);
    EXPECT_EQ(atmd::selectDimerProposalGlobalizationAction(
                  /*curvature=*/-3.0, /*current_residual=*/1.0, force_tolerance,
                  /*proposed_force_variance=*/0.04),
              Action::AcceptTrustedTrial);
    EXPECT_EQ(atmd::selectDimerProposalGlobalizationAction(
                  /*curvature=*/-3.0, /*current_residual=*/1.0, force_tolerance,
                  std::numeric_limits<double>::infinity()),
              Action::OracleTrustedTrial);
}

TEST(DimerSaddleMeritTest, AllowsTransverseEscapeWithIncreasingForce)
{
    const gpr::Coord current = gpr::Coord::Zero(1, 3);
    const gpr::Coord gradient = Eigen::RowVector3d(0.01, 0.04, 0.01);
    const gpr::Coord proposed = Eigen::RowVector3d(0.01, -0.04, -0.03);
    const gpr::Coord axis = Eigen::RowVector3d(1.0, 0.0, 0.0);
    const Eigen::Matrix3d hessian =
        Eigen::Vector3d(-2.0, -1.0, 3.0).asDiagonal();
    const auto energy_change = [&](const gpr::Coord& position) {
        const Eigen::Vector3d step = position.row(0).transpose();
        return gradient.row(0).dot(step) + 0.5 * step.dot(hessian * step);
    };
    const auto result = atmd::backtrackDimerSaddleMerit(
        current, proposed, gradient, axis, -2.0, energy_change);
    ASSERT_TRUE(result.accepted);
    EXPECT_EQ(result.evaluations, 1u);
    EXPECT_TRUE(result.positions.isApprox(proposed, 1e-14));
    EXPECT_NEAR(result.change, -0.00135, 1e-16);
    EXPECT_GT(
        (gradient.transpose() + hessian * result.positions.transpose()).norm(),
        gradient.norm());
}

TEST(DimerSaddleMeritTest, ContractsOvershootDespiteTwoUnstableModes)
{
    const gpr::Coord current = gpr::Coord::Zero(1, 3);
    const gpr::Coord gradient = Eigen::RowVector3d(0.01, 0.04, 0.001);
    const gpr::Coord proposed = Eigen::RowVector3d(0.01, -0.04, -0.03);
    const gpr::Coord axis = Eigen::RowVector3d(1.0, 0.0, 0.0);
    const Eigen::Matrix3d hessian =
        Eigen::Vector3d(-2.0, -1.0, 30.0).asDiagonal();
    const auto energy_change = [&](const gpr::Coord& position) {
        const Eigen::Vector3d step = position.row(0).transpose();
        return gradient.row(0).dot(step) + 0.5 * step.dot(hessian * step);
    };
    ASSERT_GT(gradient.row(0).dot(hessian * proposed.row(0).transpose()), 0.0);
    const auto result = atmd::backtrackDimerSaddleMerit(
        current, proposed, gradient, axis, -2.0, energy_change);
    ASSERT_TRUE(result.accepted);
    EXPECT_EQ(result.evaluations, 5u);
    EXPECT_TRUE(result.positions.isApprox(proposed / 16.0, 1e-14));
    EXPECT_NEAR(result.change, -0.000058125, 1e-17);
}

TEST(DimerSaddleMeritTest, RefusesAnAscendingDirectionWithoutEvaluations)
{
    const gpr::Coord current = gpr::Coord::Zero(1, 3);
    const gpr::Coord gradient = Eigen::RowVector3d(0.01, 0.04, 0.001);
    const gpr::Coord proposed = Eigen::RowVector3d(-0.01, 0.04, 0.03);
    const gpr::Coord axis = Eigen::RowVector3d(1.0, 0.0, 0.0);
    std::size_t evaluations = 0;
    const auto result = atmd::backtrackDimerSaddleMerit(
        current, proposed, gradient, axis, -2.0, [&](const gpr::Coord&) {
            ++evaluations;
            return -1.0;
        });
    EXPECT_FALSE(result.accepted);
    EXPECT_EQ(evaluations, 0u);
    EXPECT_EQ(result.evaluations, 0u);
}

TEST(DimerSaddleMeritTest, StopsAtCoordinateResolutionForNonfiniteEnergy)
{
    const gpr::Coord current = gpr::Coord::Zero(1, 3);
    const gpr::Coord gradient = Eigen::RowVector3d(0.01, 0.04, 0.001);
    const gpr::Coord proposed = Eigen::RowVector3d(0.01, -0.04, -0.03);
    const gpr::Coord axis = Eigen::RowVector3d(1.0, 0.0, 0.0);
    const auto result = atmd::backtrackDimerSaddleMerit(
        current, proposed, gradient, axis, -2.0, [](const gpr::Coord&) {
            return std::numeric_limits<double>::quiet_NaN();
        });
    EXPECT_FALSE(result.accepted);
    EXPECT_GT(result.evaluations, 0u);
    EXPECT_LT(result.evaluations, 100u);
}

TEST(DimerRelaxationProgressCertificateTest,
     PosteriorActionResolutionTracksTheLiveForceScale)
{
    using Action = atmd::DimerProposalGlobalizationAction;
    constexpr double force_tolerance = 0.2;

    const double far_from_convergence_scale =
        atmd::dimerPosteriorActionForceScale(
            /*current_residual=*/1.0, force_tolerance);
    EXPECT_DOUBLE_EQ(far_from_convergence_scale, 1.0);
    EXPECT_EQ(atmd::selectDimerProposalGlobalizationAction(
                  /*curvature=*/-3.0, /*current_residual=*/1.0, force_tolerance,
                  /*proposed_force_variance=*/0.25, far_from_convergence_scale),
              Action::AcceptTrustedTrial);
    EXPECT_EQ(atmd::selectDimerProposalGlobalizationAction(
                  /*curvature=*/-3.0, /*current_residual=*/1.0, force_tolerance,
                  /*proposed_force_variance=*/1.0, far_from_convergence_scale),
              Action::AcceptTrustedTrial);

    EXPECT_DOUBLE_EQ(atmd::dimerPosteriorActionForceScale(
                         /*current_residual=*/0.1, force_tolerance),
                     force_tolerance);
}

TEST(DimerRelaxationProgressCertificateTest,
     PosteriorTrustedGlobalStepDoesNotUseLocalResidualSearch)
{
    using Proposal = atmd::DimerProposalGlobalizationAction;
    using Residual = atmd::DimerResidualGlobalizationAction;

    EXPECT_EQ(atmd::selectDimerPosteriorResidualGlobalizationAction(
                  Proposal::AcceptTrustedTrial, /*curvature=*/-3.0,
                  /*current_residual=*/1.0, /*backtrack_accepted=*/false),
              Residual::AcceptTrial);
    EXPECT_EQ(atmd::selectDimerPosteriorResidualGlobalizationAction(
                  Proposal::AcceptTrustedTrial, /*curvature=*/-3.0,
                  /*current_residual=*/1.0, /*backtrack_accepted=*/true),
              Residual::AcceptTrial);
    EXPECT_EQ(atmd::selectDimerPosteriorResidualGlobalizationAction(
                  Proposal::OracleTrustedTrial, /*curvature=*/-3.0,
                  /*current_residual=*/1.0, /*backtrack_accepted=*/true),
              Residual::OracleTrustedTrial);

    EXPECT_EQ(atmd::selectDimerPosteriorResidualGlobalizationAction(
                  Proposal::SearchLocalResidualDescent, /*curvature=*/-3.0,
                  /*current_residual=*/0.2, /*backtrack_accepted=*/true),
              Residual::AcceptBacktrackedTrial);
    EXPECT_EQ(atmd::selectDimerPosteriorResidualGlobalizationAction(
                  Proposal::SearchLocalResidualDescent, /*curvature=*/-3.0,
                  /*current_residual=*/0.2, /*backtrack_accepted=*/false),
              Residual::OracleTrustedTrial);
}

TEST(DimerRelaxationProgressCertificateTest,
     TrustedLocalForceBasinRequiresResidualDescentSearch)
{
    using Action = atmd::DimerProposalGlobalizationAction;
    constexpr double force_tolerance = 0.2;

    EXPECT_EQ(atmd::selectDimerProposalGlobalizationAction(
                  /*curvature=*/-3.0, /*current_residual=*/0.2, force_tolerance,
                  /*proposed_force_variance=*/0.01),
              Action::SearchLocalResidualDescent);
    EXPECT_EQ(atmd::selectDimerProposalGlobalizationAction(
                  /*curvature=*/1.0, /*current_residual=*/0.2, force_tolerance,
                  /*proposed_force_variance=*/0.01),
              Action::AcceptTrustedTrial);
    EXPECT_EQ(atmd::selectDimerProposalGlobalizationAction(
                  /*curvature=*/-3.0, /*current_residual=*/0.1, force_tolerance,
                  /*proposed_force_variance=*/0.05),
              Action::OracleTrustedTrial);
    EXPECT_EQ(atmd::selectDimerProposalGlobalizationAction(
                  /*curvature=*/-3.0, /*current_residual=*/0.3, force_tolerance,
                  /*proposed_force_variance=*/0.25, /*scale=*/0.3),
              Action::OracleTrustedTrial);
}

TEST_F(AtomicDimerTest, AccurateForceRejectsAThrowingTruePes)
{
    gpr::Coord reference(1, 9);
    reference << 0, 0, 0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    gpr::Observation seed;
    seed.R = reference;
    seed.E = gpr::FieldMatrixd::Constant(1, 1, 4.0);
    seed.G = gpr::Coord::Constant(1, 9, 0.2);
    initializeTriatomicDimerForHssvdTest(dimer, reference, nullptr, &seed,
                                         &seed);
    const auto rows_before =
        dimer.getMidPointCoordForAllObservationPointsRef().rows();
    pot::PotentialWrapper boom([](long, const double*, const int*, double*,
                                  double*, double*, const double*) {
        throw std::runtime_error("THE SCF CALCULATION FAILED");
    });
    gpr::Observation trial;
    trial.R = reference;
    trial.R(0, 3) += 0.2;
    EXPECT_FALSE(measureArchiveCandidate(trial, boom));
    EXPECT_EQ(dimer.getMidPointCoordForAllObservationPointsRef().rows(),
              rows_before);
}

#ifdef USE_READCON_DB

namespace {

void initializeDimerForTraceTest(atmd::AtomicDimer& dimer)
{
    gpr::Observation mid;
    mid.R.resize(1, 6);
    mid.R.setZero();
    mid.R(0, 5) = 3.0;
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 5) = 1.0;
    initializeDimerForStartPathTest(dimer, 1, mid, orient);
}

gpr::Observation makeTraceObservation(const double z, const double energy)
{
    gpr::Observation obs;
    obs.R.resize(1, 6);
    obs.R.setZero();
    obs.R(0, 5) = z;
    obs.E.resize(1, 1);
    obs.E(0, 0) = energy;
    obs.G.resize(1, 6);
    obs.G.setZero();
    return obs;
}

std::string uniqueTraceDir(const std::string& tag)
{
    static int serial = 0;
    return (::testing::TempDir() + "dimer-trace-" + tag + "-" +
            std::to_string(::getpid()) + "-" + std::to_string(++serial));
}

std::set<std::pair<uint64_t, uint32_t>> uniqueResultKeys(
    readcon_db::Corpus& corpus)
{
    std::set<std::pair<uint64_t, uint32_t>> keys;
    const int n = corpus.result_count();
    for (int i = 0; i < n; ++i) {
        uint64_t traj = 0;
        uint32_t frame = 0;
        corpus.result_key(static_cast<size_t>(i), &traj, &frame);
        keys.emplace(traj, frame);
    }
    return keys;
}

void expectPositionsMatch(size_t corpus_id, uint64_t traj_id, uint32_t frame,
                          const gpr::Observation& obs)
{
    const uint32_t natoms_cap = static_cast<uint32_t>(obs.R.cols() / 3);
    std::vector<double> xyz(static_cast<size_t>(obs.R.cols()), 0.0);
    uint32_t natoms = 0;
    ASSERT_EQ(rkrdb_get_positions(corpus_id, traj_id, frame, xyz.data(),
                                  natoms_cap, &natoms),
              RKRDB_OK);
    ASSERT_EQ(natoms, natoms_cap);
    for (Eigen::Index i = 0; i < obs.R.cols(); ++i) {
        EXPECT_NEAR(xyz[static_cast<size_t>(i)], obs.R(0, i), 1.0e-12)
            << "traj " << traj_id << " frame " << frame << " coord " << i;
    }
}

double energyFromCorpusFrame(size_t corpus_id, uint64_t traj_id, uint32_t frame,
                             const std::string& tmp_con)
{
    std::vector<char> buf(65536, '\0');
    // wrap ABI: success returns the byte length (excluding NUL), not RKRDB_OK.
    EXPECT_GT(
        rkrdb_get_frame_text(corpus_id, traj_id, frame, buf.data(), buf.size()),
        0);
    {
        std::ofstream out(tmp_con);
        out << buf.data();
    }
    readcon::RKRConFrame* parsed =
        readcon::rkr_read_first_frame(tmp_con.c_str());
    EXPECT_NE(parsed, nullptr);
    const double energy = parsed ? readcon::rkr_frame_energy(parsed)
                                 : std::numeric_limits<double>::quiet_NaN();
    if (parsed) readcon::free_rkr_frame(parsed);
    return energy;
}

}  // namespace

TEST_F(AtomicDimerTest, OracleArchiveRetainsRejectedDrawsAndAbsoluteEnergies)
{
    initializeDimerForTraceTest(dimer);
    const std::string archive_dir = uniqueTraceDir("raw-oracle");
    std::array<double, 9> box{};
    box[0] = box[4] = box[8] = 25.0;
    gpr::neb::ObservationArchive archive(archive_dir, {1, 1}, box);
    dimer.setObservationArchive(&archive);
    int calls = 0;
    pot::PotentialWrapper potential(pot::PotentialWrapper::ForceFn(
        [&](long n, const double* r, const int*, double* f, double* e, double*,
            const double*) {
            EXPECT_EQ(n, 2);
            const double dr = r[5] - r[2] - 2.9;
            *e = 23.0 + 0.5 * dr * dr;
            std::fill(f, f + 3 * n, 0.0);
            f[2] = dr;
            f[5] = -dr;
            ++calls;
        }));
    gpr::Observation midpoint = makeTraceObservation(3.0, 0.0);
    measureArchiveMidpoint(midpoint, potential);
    ASSERT_EQ(calls, 1);
    const auto first = archive.fetchAll();
    ASSERT_EQ(first.size(), 1u);
    EXPECT_NEAR(first[0].energy, 23.005, 1e-12);
    EXPECT_NEAR(first[0].gradient(2), -0.1, 1e-12);
    EXPECT_NEAR(first[0].gradient(5), 0.1, 1e-12);
    EXPECT_NEAR(midpoint.E(0, 0), 0.0, 1e-12);

    gpr::Observation repeated = makeTraceObservation(3.0, 0.0);
    EXPECT_FALSE(measureArchiveCandidate(repeated, potential));
    EXPECT_EQ(calls, 2);
    const auto rows = archive.fetchAll();
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(dimer.getEnergyForAllObservationPointsRef().rows(), 1);
    EXPECT_NEAR(rows[1].energy, 23.005, 1e-12);
    EXPECT_TRUE(rows[1].positions.isApprox(rows[0].positions, 1e-12));
    EXPECT_TRUE(rows[1].gradient.isApprox(rows[0].gradient, 1e-12));
    dimer.setObservationArchive(nullptr);
}

TEST_F(AtomicDimerTest, WriteTraceFrameLeavesTrainingArchiveEmpty)
{
    initializeDimerForTraceTest(dimer);
    const std::string archive_dir = uniqueTraceDir("archive");
    const std::string corpus_dir = uniqueTraceDir("corpus");
    std::vector<int> z{1, 1};
    std::array<double, 9> box{};
    box[0] = box[4] = box[8] = 25.0;
    gpr::neb::ObservationArchive archive(archive_dir, z, box);
    dimer.setObservationArchive(&archive);
    dimer.setTraceCorpus(corpus_dir);

    const gpr::Observation obs = makeTraceObservation(2.5, -1.25);
    dimer.writeTraceFrame(obs, "outer_loop", 0);

    EXPECT_EQ(archive.size(), 0u);
    dimer.setObservationArchive(nullptr);
}

TEST_F(AtomicDimerTest, WriteTraceFrameStoresOneTrajectoryPerPhase)
{
    initializeDimerForTraceTest(dimer);
    const std::string corpus_dir = uniqueTraceDir("phases");
    dimer.setTraceCorpus(corpus_dir);

    const gpr::Observation outer = makeTraceObservation(2.1, -1.0);
    const gpr::Observation inner = makeTraceObservation(2.2, -2.0);
    const gpr::Observation initr = makeTraceObservation(2.3, -3.0);
    dimer.writeTraceFrame(outer, "outer_loop", 0);
    dimer.writeTraceFrame(inner, "inner_loop", 0);
    dimer.writeTraceFrame(initr, "initial_rotations", 0);

    ASSERT_NE(dimer.traceCorpus(), nullptr);
    readcon_db::Corpus& corpus = *dimer.traceCorpus();
    ASSERT_EQ(corpus.select_basic(1, nullptr, 0, 100, 16), RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 1u);
    ASSERT_EQ(corpus.select_basic(2, nullptr, 0, 100, 16), RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 1u);
    ASSERT_EQ(corpus.select_basic(3, nullptr, 0, 100, 16), RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 1u);
    ASSERT_EQ(corpus.select_basic(-1, nullptr, 0, 100, 16), RKRDB_OK);
    const auto all_keys = uniqueResultKeys(corpus);
    EXPECT_EQ(all_keys.size(), 3u);
    EXPECT_TRUE(all_keys.count({1, 0}));
    EXPECT_TRUE(all_keys.count({2, 0}));
    EXPECT_TRUE(all_keys.count({3, 0}));

    expectPositionsMatch(corpus.id(), 1, 0, outer);
    expectPositionsMatch(corpus.id(), 2, 0, inner);
    expectPositionsMatch(corpus.id(), 3, 0, initr);

    const std::string tmp_con = corpus_dir + "/probe.con";
    EXPECT_NEAR(energyFromCorpusFrame(corpus.id(), 1, 0, tmp_con), -1.0,
                1.0e-12);
    EXPECT_NEAR(energyFromCorpusFrame(corpus.id(), 2, 0, tmp_con), -2.0,
                1.0e-12);
    EXPECT_NEAR(energyFromCorpusFrame(corpus.id(), 3, 0, tmp_con), -3.0,
                1.0e-12);

    ASSERT_EQ(corpus.select_meta(1, nullptr, 0, 100, -1.05, -0.95, 1, 4, 16),
              RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 1u);
    ASSERT_EQ(corpus.select_meta(2, nullptr, 0, 100, -2.05, -1.95, 1, 4, 16),
              RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 1u);
    ASSERT_EQ(corpus.select_meta(3, nullptr, 0, 100, -3.05, -2.95, 1, 4, 16),
              RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 1u);
}

TEST_F(AtomicDimerTest, WriteTraceFrameWithCorpusDoesNotCreateHdf5)
{
    initializeDimerForTraceTest(dimer);
    const std::string corpus_dir = uniqueTraceDir("no-h5");
    const std::string h5_path = ::testing::TempDir() + "dimer-trace-skip.h5";
    std::error_code ec;
    std::filesystem::remove(h5_path, ec);
    dimer.setHdf5TraceEnabled(true);
    dimer.setHdf5TracePath(h5_path);
    dimer.setTraceCorpus(corpus_dir);

    dimer.writeTraceFrame(makeTraceObservation(2.4, -4.0), "outer_loop", 0);

    EXPECT_FALSE(std::filesystem::exists(h5_path));
    ASSERT_NE(dimer.traceCorpus(), nullptr);
    readcon_db::Corpus& corpus = *dimer.traceCorpus();
    ASSERT_EQ(corpus.select_basic(1, nullptr, 0, 100, 16), RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 1u);
}

// The trace frame carries forces: minus the gradient the observation holds,
// as the observation archive and every CON reader expect.
TEST_F(AtomicDimerTest, WriteTraceFrameStoresForcesNotGradients)
{
    initializeDimerForTraceTest(dimer);
    const std::string corpus_dir = uniqueTraceDir("forces");
    dimer.setTraceCorpus(corpus_dir);

    gpr::Observation obs = makeTraceObservation(2.2, -1.25);
    for (Eigen::Index i = 0; i < obs.G.cols(); ++i)
        obs.G(0, i) = 0.1 * static_cast<double>(i + 1) * (i % 2 ? -1.0 : 1.0);
    dimer.writeTraceFrame(obs, "outer_loop", 0);

    ASSERT_NE(dimer.traceCorpus(), nullptr);
    readcon_db::Corpus& corpus = *dimer.traceCorpus();
    const uint32_t natoms_cap = static_cast<uint32_t>(obs.R.cols() / 3);
    std::vector<double> forces(static_cast<size_t>(obs.G.cols()), 0.0);
    uint32_t natoms = 0;
    uint8_t has_forces = 0;
    ASSERT_EQ(rkrdb_get_forces(corpus.id(), 1, 0, forces.data(), natoms_cap,
                               &natoms, &has_forces),
              RKRDB_OK);
    ASSERT_EQ(natoms, natoms_cap);
    ASSERT_EQ(has_forces, 1);
    for (Eigen::Index i = 0; i < obs.G.cols(); ++i) {
        EXPECT_NEAR(forces[static_cast<size_t>(i)], -obs.G(0, i), 1.0e-12)
            << "component " << i;
    }
}

// callGeneralPotentialFromEON gathers one species per moving coordinate.
// A loaded configuration stores frozen atoms first, so the full
// atomicNrs row is not the species of the packed observation. The
// trace of that observation has to name the same atoms.
TEST_F(AtomicDimerTest, WriteTraceFrameNamesTheMovingAtoms)
{
    auto expect_named = [&](const char* tag, std::initializer_list<int> z,
                            std::initializer_list<int> frozen,
                            std::initializer_list<int> ids,
                            std::initializer_list<int> expect_z,
                            std::initializer_list<uint64_t> expect_id) {
        initializeDimerForTraceTest(dimer);
        gpr::AtomsConfiguration& cfg = dimer.atoms_config;
        const Eigen::Index n = static_cast<Eigen::Index>(z.size());
        cfg.atomicNrs.resize(1, n);
        cfg.is_frozen.resize(1, n);
        cfg.id.resize(1, n);
        Eigen::Index col = 0;
        for (int value: z)
            cfg.atomicNrs(0, col++) = value;
        col = 0;
        for (int value: frozen)
            cfg.is_frozen(0, col++) = static_cast<std::uint8_t>(value);
        col = 0;
        for (int value: ids)
            cfg.id(0, col++) = value;

        const std::string corpus_dir = uniqueTraceDir(tag);
        dimer.setTraceCorpus(corpus_dir);
        gpr::Observation obs = makeTraceObservation(2.2, -1.25);
        obs.R << 1.1, 2.2, 3.3, 4.4, 5.5, 6.6;
        for (Eigen::Index c = 0; c < obs.G.cols(); ++c)
            obs.G(0, c) = 0.1 * static_cast<double>(c + 1);
        dimer.writeTraceFrame(obs, "outer_loop", 0);

        const std::string trace_con = corpus_dir + "/trace.con";
        readcon::RKRConFrame* frame =
            readcon::rkr_read_first_frame(trace_con.c_str());
        ASSERT_NE(frame, nullptr) << tag;
        readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
        ASSERT_NE(cf, nullptr) << tag;
        ASSERT_EQ(cf->num_atoms, static_cast<uintptr_t>(2)) << tag;
        int atom = 0;
        for (int ez: expect_z) {
            EXPECT_EQ(cf->atoms[atom].atomic_number, static_cast<uint64_t>(ez))
                << tag << " atom " << atom;
            ++atom;
        }
        atom = 0;
        for (uint64_t eid: expect_id) {
            EXPECT_EQ(cf->atoms[atom].atom_id, eid) << tag << " atom " << atom;
            EXPECT_FALSE(cf->atoms[atom].is_fixed) << tag << " atom " << atom;
            EXPECT_FALSE(cf->atoms[atom].fixed_x) << tag << " atom " << atom;
            EXPECT_FALSE(cf->atoms[atom].fixed_y) << tag << " atom " << atom;
            EXPECT_FALSE(cf->atoms[atom].fixed_z) << tag << " atom " << atom;
            ++atom;
        }
        EXPECT_NEAR(cf->atoms[0].x, 1.1, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[0].y, 2.2, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[0].z, 3.3, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[1].x, 4.4, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[1].y, 5.5, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[1].z, 6.6, 1.0e-12) << tag;
        ASSERT_TRUE(cf->has_forces) << tag;
        ASSERT_TRUE(cf->atoms[0].has_forces) << tag;
        ASSERT_TRUE(cf->atoms[1].has_forces) << tag;
        EXPECT_NEAR(cf->atoms[0].fx, -0.1, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[0].fy, -0.2, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[0].fz, -0.3, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[1].fx, -0.4, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[1].fy, -0.5, 1.0e-12) << tag;
        EXPECT_NEAR(cf->atoms[1].fz, -0.6, 1.0e-12) << tag;
        readcon::free_c_frame(cf);
        readcon::free_rkr_frame(frame);
    };

    // Frozen atoms first, the order a loaded configuration stores.
    expect_named("frozen-first", {29, 1, 1},
                 {FROZEN_ATOM, MOVING_ATOM, MOVING_ATOM}, {4, 11, 12}, {1, 1},
                 {11, 12});
    // A frozen atom between the moving ones.
    expect_named("frozen-middle", {1, 29, 8},
                 {MOVING_ATOM, FROZEN_ATOM, MOVING_ATOM}, {7, 8, 9}, {1, 8},
                 {7, 9});
    // The mask already matches the observation, so the index is the atom.
    expect_named("all-moving", {1, 8}, {MOVING_ATOM, MOVING_ATOM}, {0, 1},
                 {1, 8}, {0, 1});
}

TEST_F(AtomicDimerTest, WriteTraceFrameSequentialIndicesOnSamePhase)
{
    initializeDimerForTraceTest(dimer);
    const std::string corpus_dir = uniqueTraceDir("seq");
    dimer.setTraceCorpus(corpus_dir);

    const gpr::Observation first = makeTraceObservation(1.5, -0.5);
    const gpr::Observation second = makeTraceObservation(1.7, -0.75);
    dimer.writeTraceFrame(first, "inner_loop", 0);
    dimer.writeTraceFrame(second, "inner_loop", 1);

    ASSERT_NE(dimer.traceCorpus(), nullptr);
    readcon_db::Corpus& corpus = *dimer.traceCorpus();
    ASSERT_EQ(corpus.select_basic(2, nullptr, 0, 100, 16), RKRDB_OK);
    const auto keys = uniqueResultKeys(corpus);
    EXPECT_EQ(keys.size(), 2u);
    EXPECT_TRUE(keys.count({2, 0}));
    EXPECT_TRUE(keys.count({2, 1}));
    expectPositionsMatch(corpus.id(), 2, 0, first);
    expectPositionsMatch(corpus.id(), 2, 1, second);

    const std::string tmp_con = corpus_dir + "/seq.con";
    EXPECT_NEAR(energyFromCorpusFrame(corpus.id(), 2, 0, tmp_con), -0.5,
                1.0e-12);
    EXPECT_NEAR(energyFromCorpusFrame(corpus.id(), 2, 1, tmp_con), -0.75,
                1.0e-12);
}

#ifdef WITH_HDF5
TEST_F(AtomicDimerTest, WriteTraceFrameFallsBackToHdf5WithoutCorpus)
{
    initializeDimerForTraceTest(dimer);
    const std::string h5_path =
        ::testing::TempDir() + "dimer-trace-fallback.h5";
    std::error_code ec;
    std::filesystem::remove(h5_path, ec);
    dimer.setHdf5TraceEnabled(true);
    dimer.setHdf5TracePath(h5_path);

    dimer.writeTraceFrame(makeTraceObservation(3.1, -5.0), "outer_loop", 0);

    EXPECT_TRUE(std::filesystem::exists(h5_path));
}
#endif

TEST_F(AtomicDimerTest, WriteTraceFrameEmptyObservationIsNoop)
{
    initializeDimerForTraceTest(dimer);
    const std::string corpus_dir = uniqueTraceDir("empty");
    dimer.setTraceCorpus(corpus_dir);
    gpr::Observation empty;
    dimer.writeTraceFrame(empty, "outer_loop", 0);

    ASSERT_NE(dimer.traceCorpus(), nullptr);
    readcon_db::Corpus& corpus = *dimer.traceCorpus();
    ASSERT_EQ(corpus.select_basic(1, nullptr, 0, 100, 16), RKRDB_OK);
    EXPECT_EQ(corpus.result_count(), 0);
}

TEST_F(AtomicDimerTest, WriteTraceFrameUnknownPhaseDoesNotCreateTrajectory)
{
    initializeDimerForTraceTest(dimer);
    const std::string corpus_dir = uniqueTraceDir("unknown");
    dimer.setTraceCorpus(corpus_dir);
    dimer.writeTraceFrame(makeTraceObservation(1.1, -0.1), "not_a_phase", 0);

    ASSERT_NE(dimer.traceCorpus(), nullptr);
    readcon_db::Corpus& corpus = *dimer.traceCorpus();
    ASSERT_EQ(corpus.select_basic(-1, "H", 0, 100, 16), RKRDB_OK);
    EXPECT_EQ(corpus.result_count(), 0);
}

TEST_F(AtomicDimerTest, WriteTraceFrameSelectMetaSeesEnergyFlag)
{
    initializeDimerForTraceTest(dimer);
    const std::string corpus_dir = uniqueTraceDir("meta-flag");
    dimer.setTraceCorpus(corpus_dir);
    dimer.writeTraceFrame(makeTraceObservation(2.8, -6.5), "outer_loop", 7);

    ASSERT_NE(dimer.traceCorpus(), nullptr);
    readcon_db::Corpus& corpus = *dimer.traceCorpus();
    ASSERT_EQ(corpus.select_meta(1, nullptr, 0, 100, 0.0, 0.0, 0, 4, 16),
              RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 1u);
    ASSERT_EQ(corpus.select_meta(1, nullptr, 0, 100, -6.51, -6.49, 1, 4, 16),
              RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 1u);
    ASSERT_EQ(corpus.select_meta(1, nullptr, 0, 100, 0.0, 1.0, 1, 4, 16),
              RKRDB_OK);
    EXPECT_EQ(uniqueResultKeys(corpus).size(), 0u);

    const std::string tmp_con = corpus_dir + "/meta.con";
    std::vector<char> buf(65536, '\0');
    ASSERT_GT(rkrdb_get_frame_text(corpus.id(), 1, 0, buf.data(), buf.size()),
              0);
    {
        std::ofstream out(tmp_con);
        out << buf.data();
    }
    readcon::RKRConFrame* parsed =
        readcon::rkr_read_first_frame(tmp_con.c_str());
    ASSERT_NE(parsed, nullptr);
    EXPECT_NEAR(readcon::rkr_frame_energy(parsed), -6.5, 1.0e-12);
    EXPECT_EQ(readcon::rkr_frame_frame_index(parsed), 7u);
    readcon::free_rkr_frame(parsed);
}

// The oracle is called with the full 3x3 lattice. The trace CON is that
// cell in .con form: the three edge lengths and the crystallographic
// angles. The diagonal of a triclinic box, with every angle written as
// 90 degrees, is a different lattice.
void AtomicDimerTest::verifyTraceFrameKeepsTheCrystallographicCell()
{
    auto read_cell = [](const std::string& path, readcon::CFrame** out) {
        readcon::RKRConFrame* frame =
            readcon::rkr_read_first_frame(path.c_str());
        EXPECT_NE(frame, nullptr) << path;
        if (!frame) return frame;
        *out = readcon::rkr_frame_to_c_frame(frame);
        EXPECT_NE(*out, nullptr) << path;
        return frame;
    };

    initializeDimerForTraceTest(dimer);
    gpr::InputParameters triclinic;
    const std::array<double, 3> lengths = {4.0, 5.0, 6.0};
    const std::array<double, 3> angles = {90.0, 100.0, 110.0};
    gpr::io::setCellDimensionsFromLengthsAndAngles(lengths, angles, triclinic);
    for (int index = 0; index < 9; ++index) {
        dimer.cell_dimensions[index / 3](index % 3) =
            triclinic.cell_dimensions.value[index];
    }
    const std::string triclinic_dir = uniqueTraceDir("triclinic-cell");
    dimer.setTraceCorpus(triclinic_dir);
    dimer.writeTraceFrame(makeTraceObservation(2.2, -1.25), "outer_loop", 0);

    readcon::CFrame* triclinic_frame = nullptr;
    readcon::RKRConFrame* triclinic_owned =
        read_cell(triclinic_dir + "/trace.con", &triclinic_frame);
    ASSERT_NE(triclinic_frame, nullptr);
    EXPECT_NEAR(triclinic_frame->cell[0], lengths[0], 1.0e-9);
    EXPECT_NEAR(triclinic_frame->cell[1], lengths[1], 1.0e-9);
    EXPECT_NEAR(triclinic_frame->cell[2], lengths[2], 1.0e-9);
    EXPECT_NEAR(triclinic_frame->angles[0], angles[0], 1.0e-8);
    EXPECT_NEAR(triclinic_frame->angles[1], angles[1], 1.0e-8);
    EXPECT_NEAR(triclinic_frame->angles[2], angles[2], 1.0e-8);
    gpr::InputParameters reloaded;
    gpr::io::setCellDimensionsFromLengthsAndAngles(
        {triclinic_frame->cell[0], triclinic_frame->cell[1],
         triclinic_frame->cell[2]},
        {triclinic_frame->angles[0], triclinic_frame->angles[1],
         triclinic_frame->angles[2]},
        reloaded);
    for (int index = 0; index < 9; ++index) {
        EXPECT_NEAR(reloaded.cell_dimensions.value[index],
                    triclinic.cell_dimensions.value[index], 1.0e-8)
            << index;
    }
    readcon::free_c_frame(triclinic_frame);
    readcon::free_rkr_frame(triclinic_owned);

    // An axis-aligned cell is already its own lengths and right angles.
    // A missing edge stays the 25 Å stand-in.
    initializeDimerForTraceTest(dimer);
    const double ortho[9] = {10.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 14.0};
    for (int index = 0; index < 9; ++index)
        dimer.cell_dimensions[index / 3](index % 3) = ortho[index];
    const std::string ortho_dir = uniqueTraceDir("ortho-cell");
    dimer.setTraceCorpus(ortho_dir);
    dimer.writeTraceFrame(makeTraceObservation(2.2, -1.25), "outer_loop", 0);
    readcon::CFrame* ortho_frame = nullptr;
    readcon::RKRConFrame* ortho_owned =
        read_cell(ortho_dir + "/trace.con", &ortho_frame);
    ASSERT_NE(ortho_frame, nullptr);
    EXPECT_DOUBLE_EQ(ortho_frame->cell[0], 10.0);
    EXPECT_DOUBLE_EQ(ortho_frame->cell[1], 12.0);
    EXPECT_DOUBLE_EQ(ortho_frame->cell[2], 14.0);
    EXPECT_DOUBLE_EQ(ortho_frame->angles[0], 90.0);
    EXPECT_DOUBLE_EQ(ortho_frame->angles[1], 90.0);
    EXPECT_DOUBLE_EQ(ortho_frame->angles[2], 90.0);
    readcon::free_c_frame(ortho_frame);
    readcon::free_rkr_frame(ortho_owned);

    for (int index = 0; index < 9; ++index)
        dimer.cell_dimensions[index / 3](index % 3) = 0.0;
    const std::string vacuum_dir = uniqueTraceDir("vacuum-cell");
    dimer.setTraceCorpus(vacuum_dir);
    dimer.writeTraceFrame(makeTraceObservation(2.2, -1.25), "outer_loop", 0);
    readcon::CFrame* vacuum_frame = nullptr;
    readcon::RKRConFrame* vacuum_owned =
        read_cell(vacuum_dir + "/trace.con", &vacuum_frame);
    ASSERT_NE(vacuum_frame, nullptr);
    EXPECT_DOUBLE_EQ(vacuum_frame->cell[0], 25.0);
    EXPECT_DOUBLE_EQ(vacuum_frame->cell[1], 25.0);
    EXPECT_DOUBLE_EQ(vacuum_frame->cell[2], 25.0);
    EXPECT_DOUBLE_EQ(vacuum_frame->angles[0], 90.0);
    EXPECT_DOUBLE_EQ(vacuum_frame->angles[1], 90.0);
    EXPECT_DOUBLE_EQ(vacuum_frame->angles[2], 90.0);
    readcon::free_c_frame(vacuum_frame);
    readcon::free_rkr_frame(vacuum_owned);

    // Near-collinear cells where acos(cos(theta)) would snap to 0 or 180
    // degrees must retain their angle so a reload rebuilds the lattice.
    for (const double near_gamma: {5.0e-7, 180.0 - 5.0e-7}) {
        initializeDimerForTraceTest(dimer);
        gpr::InputParameters skew;
        const std::array<double, 3> skew_lengths = {4.0, 5.0, 6.0};
        const std::array<double, 3> skew_angles = {90.0, 90.0, near_gamma};
        gpr::io::setCellDimensionsFromLengthsAndAngles(skew_lengths,
                                                       skew_angles, skew);
        for (int index = 0; index < 9; ++index) {
            dimer.cell_dimensions[index / 3](index % 3) =
                skew.cell_dimensions.value[index];
        }
        const std::string skew_dir = uniqueTraceDir(
            near_gamma < 90.0 ? "near-zero-angle" : "near-straight-angle");
        dimer.setTraceCorpus(skew_dir);
        dimer.writeTraceFrame(makeTraceObservation(2.2, -1.25), "outer_loop",
                              0);

        readcon::CFrame* skew_frame = nullptr;
        readcon::RKRConFrame* skew_owned =
            read_cell(skew_dir + "/trace.con", &skew_frame);
        ASSERT_NE(skew_frame, nullptr);
        EXPECT_NEAR(skew_frame->cell[0], skew_lengths[0], 1.0e-9);
        EXPECT_NEAR(skew_frame->cell[1], skew_lengths[1], 1.0e-9);
        EXPECT_NEAR(skew_frame->cell[2], skew_lengths[2], 1.0e-9);
        EXPECT_NEAR(skew_frame->angles[0], 90.0, 1.0e-9);
        EXPECT_NEAR(skew_frame->angles[1], 90.0, 1.0e-9);
        EXPECT_NEAR(skew_frame->angles[2], near_gamma, 1.0e-12);
        gpr::InputParameters skew_reloaded;
        EXPECT_NO_THROW(gpr::io::setCellDimensionsFromLengthsAndAngles(
            {skew_frame->cell[0], skew_frame->cell[1], skew_frame->cell[2]},
            {skew_frame->angles[0], skew_frame->angles[1],
             skew_frame->angles[2]},
            skew_reloaded));
        for (int index = 0; index < 9; ++index) {
            EXPECT_NEAR(skew_reloaded.cell_dimensions.value[index],
                        skew.cell_dimensions.value[index], 1.0e-8)
                << index;
        }
        readcon::free_c_frame(skew_frame);
        readcon::free_rkr_frame(skew_owned);
    }

    // A 2D non-orthogonal slab with a zero third axis keeps the in-plane
    // angle while substituting the 25 Å stand-in and right angles for c.
    initializeDimerForTraceTest(dimer);
    const double hex_slab[9] = {4.0, 0.0, 0.0, -2.0, 2.0 * std::sqrt(3.0),
                                0.0, 0.0, 0.0, 0.0};
    for (int index = 0; index < 9; ++index)
        dimer.cell_dimensions[index / 3](index % 3) = hex_slab[index];
    const std::string slab_dir = uniqueTraceDir("hex-open-c");
    dimer.setTraceCorpus(slab_dir);
    dimer.writeTraceFrame(makeTraceObservation(2.2, -1.25), "outer_loop", 0);
    readcon::CFrame* slab_frame = nullptr;
    readcon::RKRConFrame* slab_owned =
        read_cell(slab_dir + "/trace.con", &slab_frame);
    ASSERT_NE(slab_frame, nullptr);
    EXPECT_NEAR(slab_frame->cell[0], 4.0, 1.0e-9);
    EXPECT_NEAR(slab_frame->cell[1], 4.0, 1.0e-9);
    EXPECT_DOUBLE_EQ(slab_frame->cell[2], 25.0);
    EXPECT_DOUBLE_EQ(slab_frame->angles[0], 90.0);
    EXPECT_DOUBLE_EQ(slab_frame->angles[1], 90.0);
    EXPECT_NEAR(slab_frame->angles[2], 120.0, 1.0e-8);
    readcon::free_c_frame(slab_frame);
    readcon::free_rkr_frame(slab_owned);

    // Non-finite lattice components fall back to the finite 25 Å stand-in
    // and right angles rather than emitting inf or nan into the CON header.
    initializeDimerForTraceTest(dimer);
    const double inf = std::numeric_limits<double>::infinity();
    const double nonfinite_cell[9] = {4.0, 0.0, 0.0, 1.0, inf,
                                      0.0, 0.0, 0.0, 6.0};
    for (int index = 0; index < 9; ++index)
        dimer.cell_dimensions[index / 3](index % 3) = nonfinite_cell[index];
    const std::string nonfinite_dir = uniqueTraceDir("nonfinite-cell");
    dimer.setTraceCorpus(nonfinite_dir);
    dimer.writeTraceFrame(makeTraceObservation(2.2, -1.25), "outer_loop", 0);
    readcon::CFrame* nonfinite_frame = nullptr;
    readcon::RKRConFrame* nonfinite_owned =
        read_cell(nonfinite_dir + "/trace.con", &nonfinite_frame);
    ASSERT_NE(nonfinite_frame, nullptr);
    EXPECT_NEAR(nonfinite_frame->cell[0], 4.0, 1.0e-9);
    EXPECT_DOUBLE_EQ(nonfinite_frame->cell[1], 25.0);
    EXPECT_NEAR(nonfinite_frame->cell[2], 6.0, 1.0e-9);
    EXPECT_DOUBLE_EQ(nonfinite_frame->angles[0], 90.0);
    EXPECT_DOUBLE_EQ(nonfinite_frame->angles[1], 90.0);
    EXPECT_DOUBLE_EQ(nonfinite_frame->angles[2], 90.0);
    readcon::free_c_frame(nonfinite_frame);
    readcon::free_rkr_frame(nonfinite_owned);
}

TEST_F(AtomicDimerTest, WriteTraceFrameKeepsTheCrystallographicCell)
{
    verifyTraceFrameKeepsTheCrystallographicCell();
}

#endif /* USE_READCON_DB */

void AtomicDimerTest::verifyHigherIndexCannotConvergeAfterRecovery(
    bool force_quiet_start)
{
    initializeRecoveryCommunicator();
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const std::array<std::pair<int, int>, 3> pairs = {{{0, 1}, {0, 2}, {1, 2}}};
    std::array<double, 3> lengths;
    for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
        const auto [left, right] = pairs[pair];
        lengths[pair] = (reference.row(0).segment<3>(3 * left) -
                         reference.row(0).segment<3>(3 * right))
                            .norm();
    }
    auto surface = [pairs, lengths](const Eigen::VectorXd& positions) {
        double energy = 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
            const auto [left, right] = pairs[pair];
            const Eigen::Vector3d bond = positions.segment<3>(3 * left) -
                                         positions.segment<3>(3 * right);
            const double distance = bond.norm();
            const double extension = distance - lengths[pair];
            energy -= 0.05 * extension * extension;
            const Eigen::Vector3d contribution =
                -0.1 * extension * bond / distance;
            gradient.segment<3>(3 * left) += contribution;
            gradient.segment<3>(3 * right) -= contribution;
        }
        return std::make_pair(energy, gradient);
    };
    gpr::Observation training;
    for (Eigen::Index coordinate = 0; coordinate < reference.cols();
         ++coordinate) {
        for (double step: {-0.06, 0.0, 0.06}) {
            if (step == 0.0 && coordinate != 0) continue;
            gpr::Observation row;
            row.R = reference;
            row.R(0, coordinate) += step;
            const auto [energy, gradient] = surface(row.R.row(0).transpose());
            row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
            row.G = gradient.transpose();
            training.append(row);
        }
    }
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.max_iter_new_pairs.outer = 3;
    dimer.stop_citeria_dimer.force = 0.0514221;
    dimer.transition_param.max_step_length = 0.05;
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orientation.size(), reference.size());
    ASSERT_GE(dimer.lastNegativeModeCount(), 2);
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        const auto [value, gradient] =
            surface(Eigen::Map<const Eigen::VectorXd>(positions, 3 * n));
        *energy = value;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -gradient;
    });
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    if (force_quiet_start) {
        dimer.orient_init = orientation;
        dimer.execute(oracle);
    } else {
        dimer.performGPRIterations(midpoint, orientation, oracle);
    }
    const std::string output =
        recoveryRootLog(testing::internal::GetCapturedStdout() +
                        testing::internal::GetCapturedStderr());
    // A stationary higher-order point is already under the force tolerance.
    // The search returns that geometry instead of buying another mode. From
    // execute() the index stencil there refuses it as a saddle.
    EXPECT_EQ(output.find("Second negative mode:"), std::string::npos)
        << output;
    EXPECT_EQ(dimer.final_converged_, !force_quiet_start) << output;
    if (force_quiet_start) {
        EXPECT_FALSE(dimer.getForceStopCertified()) << output;
        EXPECT_EQ(dimer.getRelaxationTerminationReason(),
                  atmd::DimerRelaxationTerminationReason::UncertifiedForceStop)
            << output;
    }
}

TEST_F(AtomicDimerTest, HigherIndexCannotConvergeAfterOneRecoveryStep)
{
    verifyHigherIndexCannotConvergeAfterRecovery();
}

TEST_F(AtomicDimerTest, ForceQuietStartCannotBypassHigherIndexRecovery)
{
    verifyHigherIndexCannotConvergeAfterRecovery(true);
}

void AtomicDimerTest::verifyPositiveGpSecondModeIsMeasured()
{
    initializeRecoveryCommunicator();
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const std::array<std::pair<int, int>, 3> pairs = {{{0, 1}, {0, 2}, {1, 2}}};
    std::array<double, 3> lengths;
    for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
        const auto [left, right] = pairs[pair];
        lengths[pair] = (reference.row(0).segment<3>(3 * left) -
                         reference.row(0).segment<3>(3 * right))
                            .norm();
    }
    const auto surface = [&](const Eigen::VectorXd& positions, bool training) {
        double energy = 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
            const auto [left, right] = pairs[pair];
            const Eigen::Vector3d bond = positions.segment<3>(3 * left) -
                                         positions.segment<3>(3 * right);
            const double distance = bond.norm();
            const double extension = distance - lengths[pair];
            const double stiffness = training && pair > 0 ? 0.1 : -0.1;
            energy += 0.5 * stiffness * extension * extension;
            const Eigen::Vector3d contribution =
                stiffness * extension * bond / distance;
            gradient.segment<3>(3 * left) += contribution;
            gradient.segment<3>(3 * right) -= contribution;
        }
        return std::make_pair(energy, gradient);
    };
    gpr::Observation training;
    for (Eigen::Index coordinate = 0; coordinate < reference.cols();
         ++coordinate) {
        for (double step: {-0.06, 0.0, 0.06}) {
            if (step == 0.0 && coordinate != 0) continue;
            gpr::Observation row;
            row.R = reference;
            row.R(0, coordinate) += step;
            const auto [energy, gradient] =
                surface(row.R.row(0).transpose(), true);
            row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
            row.G = gradient.transpose();
            training.append(row);
        }
    }
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.transition_param.max_step_length = 0.05;
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orientation.size(), reference.size());
    ASSERT_EQ(dimer.lastNegativeModeCount(), 1);
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    std::size_t measured = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++measured;
        const auto [value, gradient] =
            surface(Eigen::Map<const Eigen::VectorXd>(positions, 3 * n), false);
        *energy = value;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -gradient;
    });
    dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
    gpr::Observation recovery;
    EXPECT_FALSE(dimer.resolveAdditionalNegativeMode(midpoint, orientation,
                                                     oracle, recovery));
    EXPECT_GT((recovery.R - reference).norm(), 0.0);
    EXPECT_TRUE(dimer.curvature_requires_full_refit_);
    const auto total_measured = totalRecoveryCalls(measured);
    EXPECT_EQ(total_measured, 5u + dimer.last_escape_descent_calls_);
    EXPECT_EQ(dimer.getTotalForceCalls(), total_measured);
    EXPECT_EQ(dimer.getMidPointCoordForAllObservationPointsRef().rows(),
              training.R.rows() + total_measured -
                  dimer.last_certificate_probe_calls_);
}

TEST_F(AtomicDimerTest, PositiveGpSecondModeDoesNotSkipMeasuredCurvature)
{
    verifyPositiveGpSecondModeIsMeasured();
}

namespace {

/// Pair-spring surface on the triatomic reference; a negative stiffness on
/// a pair makes its stretch an unstable direction.
struct PairSpringSurface {
    std::array<std::pair<int, int>, 3> pairs{{{0, 1}, {0, 2}, {1, 2}}};
    std::array<double, 3> lengths{};
    std::array<double, 3> stiffness{};

    PairSpringSurface(const gpr::Coord& reference,
                      const std::array<double, 3>& stiffness_values)
        : stiffness(stiffness_values)
    {
        for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
            const auto [left, right] = pairs[pair];
            lengths[pair] = (reference.row(0).segment<3>(3 * left) -
                             reference.row(0).segment<3>(3 * right))
                                .norm();
        }
    }

    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& positions) const
    {
        double energy = 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(positions.size());
        for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
            const auto [left, right] = pairs[pair];
            const Eigen::Vector3d bond = positions.segment<3>(3 * left) -
                                         positions.segment<3>(3 * right);
            const double distance = bond.norm();
            const double extension = distance - lengths[pair];
            energy += stiffness[pair] * extension * extension;
            const Eigen::Vector3d contribution =
                2.0 * stiffness[pair] * extension * bond / distance;
            gradient.segment<3>(3 * left) += contribution;
            gradient.segment<3>(3 * right) -= contribution;
        }
        return {energy, gradient};
    }

    gpr::Observation stencilTraining(const gpr::Coord& reference) const
    {
        gpr::Observation training;
        for (Eigen::Index coordinate = 0; coordinate < reference.cols();
             ++coordinate) {
            for (double step: {-0.06, 0.0, 0.06}) {
                if (step == 0.0 && coordinate != 0) continue;
                gpr::Observation row;
                row.R = reference;
                row.R(0, coordinate) += step;
                const auto [energy, gradient] =
                    (*this)(row.R.row(0).transpose());
                row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
                row.G = gradient.transpose();
                training.append(row);
            }
        }
        return training;
    }

    pot::PotentialWrapper oracle(std::size_t& measured) const
    {
        return pot::PotentialWrapper(
            [this, &measured](long n, const double* positions, const int*,
                              double* forces, double* energy, double*,
                              const double*) {
                ++measured;
                const auto [value, gradient] = (*this)(
                    Eigen::Map<const Eigen::VectorXd>(positions, 3 * n));
                *energy = value;
                Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -gradient;
            });
    }
};

gpr::Coord triatomicReference()
{
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 1.15, 0.08, 0.05, 0.12, 1.06, 0.22;
    return reference;
}

}  // namespace

void AtomicDimerTest::verifyCompleteMeasuredTransverseSpace(
    double hidden_curvature, bool verify_trust_anchor, double quartic,
    double cross_stencil_error, bool verify_measured_escape_length,
    double min_escape_length)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.transition_param.max_step_length = 0.05;
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    ASSERT_EQ(dimer.lastNegativeModeCount(), 1);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 3);
    const Eigen::Vector3d eigenvalues(-2.0, 1.0, hidden_curvature);
    const Eigen::MatrixXd H =
        modes * eigenvalues.asDiagonal() * modes.transpose();
    const double cross_quartic =
        cross_stencil_error / (dimer.dimer_sep * dimer.dimer_sep);
    std::size_t measured = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++measured;
        const Eigen::VectorXd delta =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
            reference.row(0).transpose();
        const double squared_distance = delta.squaredNorm();
        const Eigen::Vector3d q = modes.transpose() * delta;
        Eigen::Vector3d cross_gradient = Eigen::Vector3d::Zero();
        cross_gradient(1) = 3.0 * cross_quartic * q(1) * q(1) * q(2);
        cross_gradient(2) = cross_quartic * q(1) * q(1) * q(1);
        *energy = 0.5 * delta.dot(H * delta) +
                  0.25 * quartic * squared_distance * squared_distance +
                  cross_quartic * q(1) * q(1) * q(1) * q(2);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -H * delta - quartic * squared_distance * delta -
            modes * cross_gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    if (verify_trust_anchor) {
        gpr::ScaleFreeTrustConfig trust;
        trust.tau = 1.0;
        dimer.measured_trial_trust_.emplace(trust);
        dimer.measured_trial_trust_->initFromTrainingSpread(0.002);
        dimer.measured_trial_anchor_ = reference;
        dimer.measured_trial_region_.setTrainingData(reference);
    }
    // The quadratic part is the curvature model at this geometry. It
    // proposes the unmeasured direction; only a measured column decides it.
    dimer.last_certificate_hessian_ = H;
    dimer.last_certificate_positions_ = reference;
    dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
    gpr::Observation recovery;
    const bool quadratic = cross_stencil_error == 0.0;
    const bool posterior_negative = quadratic && hidden_curvature < 0.0;
    const bool posterior_flat = quadratic && hidden_curvature == 0.0;
    const bool posterior_positive = quadratic && hidden_curvature > 0.0;
    const bool index_one = dimer.resolveAdditionalNegativeMode(
        midpoint, orientation, oracle, recovery);
    // A curvature of zero is not a second negative mode at any resolution.
    if (posterior_positive || posterior_flat)
        EXPECT_TRUE(index_one);
    else if (posterior_negative)
        EXPECT_FALSE(index_one);
    const auto total_measured = totalRecoveryCalls(measured);
    EXPECT_EQ(dimer.getTotalForceCalls(), total_measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), training.R.rows() + total_measured -
                                          dimer.last_certificate_probe_calls_);
    if (quadratic && quartic == 0.0) {
        // Image 1 plus the three-row initial stencil. A negative model
        // complement is measured (two rows) and the measured negative pair
        // refined (eight rows) before the one escape row. The pair's rows
        // become training rows, so they leave the certificate count.
        EXPECT_EQ(dimer.last_certificate_probe_calls_,
                  posterior_negative ? 5u : 3u);
        EXPECT_EQ(total_measured, (posterior_negative ? 15u : 4u) +
                                      dimer.last_escape_descent_calls_);
    } else {
        // Refinement of the measured columns is allowed. A new complement
        // column is not: the initial batch is 3 rows and each retained
        // column gains at most one 2-row refinement, after at most two
        // 4-row stencil tightenings.
        EXPECT_LE(dimer.last_certificate_probe_calls_, 3u + 8u + 4u);
    }
    if (posterior_negative) {
        EXPECT_GT((recovery.R - reference).norm(), 0.0);
        const Eigen::VectorXd displacement =
            (recovery.R - reference).row(0).transpose();
        EXPECT_LT(displacement.dot(H * displacement), 0.0);
        EXPECT_LT(recovery.E(0), midpoint.E(0));
        if (verify_measured_escape_length) {
            EXPECT_GT(displacement.norm(),
                      0.9 * dimer.transition_param.max_step_length)
                << "Measured negative curvature and measured energy descent "
                   "must permit an escape beyond the surrogate trust radius.";
        }
        if (min_escape_length > 0.0) {
            EXPECT_GE(displacement.norm(), min_escape_length)
                << "A measured descent along the mode must be followed while "
                   "the energy keeps falling.";
        }
        if (verify_trust_anchor) {
            gpr::Coord next = recovery.R + (recovery.R - reference);
            gpr::LBFGSInfo step_info;
            dimer.limitTranslation(recovery.R, step_info, next);
            dimer.retractTranslation(recovery.R, next);
            EXPECT_GT((next - recovery.R).norm(), 0.5 * displacement.norm())
                << "A measured escape must permit progress beyond the refused "
                   "center's boundary.";
            EXPECT_LE((next - recovery.R).norm(),
                      dimer.measured_trial_trust_->radius() + 1e-12);
        }
    } else if (posterior_positive || posterior_flat) {
        EXPECT_EQ(recovery.R, reference);
    } else if ((recovery.R - reference).norm() > 0.0) {
        EXPECT_LT(recovery.E(0), midpoint.E(0));
    }
    EXPECT_TRUE(dimer.curvature_requires_full_refit_);
}

TEST_F(AtomicDimerTest, NegativeModelComplementIsMeasuredBeforeTheEscape)
{
    verifyCompleteMeasuredTransverseSpace(-0.1);
}

TEST_F(AtomicDimerTest, PositiveModelComplementStaysAtTheMidpoint)
{
    verifyCompleteMeasuredTransverseSpace(0.1);
}

TEST_F(AtomicDimerTest, FlatComplementIsIndexOneAtItsResolution)
{
    verifyCompleteMeasuredTransverseSpace(0.0);
}

TEST_F(AtomicDimerTest, CrossStencilLeavesTheComplementUnmeasured)
{
    verifyCompleteMeasuredTransverseSpace(-0.01, false, 0.0, 0.05);
}

TEST_F(AtomicDimerTest, MeasuredIndexEscapeReanchorsItsTrustRegion)
{
    verifyCompleteMeasuredTransverseSpace(-0.1, true);
}

TEST_F(AtomicDimerTest, MeasuredNegativeModeEscapeUsesOracleAcceptance)
{
    verifyCompleteMeasuredTransverseSpace(-0.1, true, 0.0, 0.0, true);
}

void AtomicDimerTest::verifyWeakNegativeModelComplement(double hidden_curvature)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surrogate(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation training = surrogate.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.transition_param.max_step_length = 0.05;
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    const gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    ASSERT_EQ(dimer.lastNegativeModeCount(), 1);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 3);
    dimer.index_search_directions_ = modes.leftCols(2);
    const Eigen::Vector3d model_curvatures(-4.0, 1.0, -0.001);
    dimer.last_certificate_hessian_ =
        modes * model_curvatures.asDiagonal() * modes.transpose();
    dimer.last_certificate_positions_ = reference;

    const double separation = std::max(dimer.dimer_sep, 1.0e-3);
    const double cross_quartic = 0.01 / (separation * separation);
    const Eigen::Vector3d true_curvatures(-4.0, 1.0, hidden_curvature);
    std::size_t calls = 0;
    std::size_t complement_coarse_probes = 0;
    std::size_t complement_fine_probes = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::Vector3d q =
            modes.transpose() *
            (Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
             reference.row(0).transpose());
        // These counters observe oracle requests along the hidden physical
        // direction, including both sides of its refinement stencil.
        const double coordinate_roundoff = 1.0e-8 * separation;
        if (q.head<2>().norm() < coordinate_roundoff) {
            if (std::abs(std::abs(q(2)) - separation) < coordinate_roundoff)
                ++complement_coarse_probes;
            if (std::abs(std::abs(q(2)) - 0.5 * separation) <
                coordinate_roundoff)
                ++complement_fine_probes;
        }
        // A conservative cross term makes the first two finite-difference
        // columns disagree by 0.02 inside their span. Their symmetric Ritz
        // block stays diag(-4, 1), while the unmeasured model mode is -0.001.
        Eigen::Vector3d gradient = true_curvatures.cwiseProduct(q);
        gradient(0) +=
            cross_quartic * (std::pow(q(1), 3) - 3.0 * q(0) * q(0) * q(1));
        gradient(1) +=
            cross_quartic * (3.0 * q(0) * q(1) * q(1) - std::pow(q(0), 3));
        gradient(2) += std::pow(q(2), 3);
        *energy = 0.5 * q.dot(true_curvatures.cwiseProduct(q)) +
                  cross_quartic *
                      (q(0) * std::pow(q(1), 3) - std::pow(q(0), 3) * q(1)) +
                  0.25 * std::pow(q(2), 4);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -modes * gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
    gpr::Observation recovery;
    const bool index_one = dimer.resolveAdditionalNegativeMode(
        midpoint, orientation, oracle, recovery);
    EXPECT_GE(totalRecoveryCalls(complement_coarse_probes), 2u);
    if (hidden_curvature < 0.0) {
        EXPECT_GE(totalRecoveryCalls(complement_fine_probes), 2u);
        EXPECT_FALSE(index_one);
        EXPECT_GT((recovery.R - midpoint.R).norm(), 0.0);
        EXPECT_LT(recovery.E(0), midpoint.E(0));
    } else {
        EXPECT_TRUE(index_one);
        EXPECT_EQ(recovery.R, midpoint.R);
        EXPECT_EQ(recovery.E, midpoint.E);
        EXPECT_EQ(recovery.G, midpoint.G);
    }
    const auto measured = totalRecoveryCalls(calls);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), training.R.rows() + measured -
                                          dimer.last_certificate_probe_calls_);
}

TEST_F(AtomicDimerTest, WeakNegativeModelComplementFindsMeasuredSecondMode)
{
    verifyWeakNegativeModelComplement(-0.001);
}

TEST_F(AtomicDimerTest, WeakNegativeModelComplementAcceptsMeasuredPositiveMode)
{
    verifyWeakNegativeModelComplement(0.001);
}

TEST_F(AtomicDimerTest,
       NegativeModelComplementBeyondResolutionIsFoundAndEscaped)
{
    verifyWeakNegativeModelComplement(-0.05);
}

void AtomicDimerTest::verifyWeakModeRestart(bool measured_negative)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surrogate(
        reference, {-0.05, measured_negative ? -0.03 : 0.05, 0.05});
    dimer.atoms_config.atomic_masses =
        (Eigen::Vector3d() << 1.0, 12.0, 16.0).finished();
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.setExternalTerminalCertificate(true);
    ASSERT_FALSE(dimer.measuredIndexRecoveryEnabled());
    Eigen::MatrixXd hessian;
    if (measured_negative) {
        hessian = Eigen::MatrixXd::Zero(reference.cols(), reference.cols());
        for (std::size_t pair = 0; pair < surrogate.pairs.size(); ++pair) {
            const auto [left, right] = surrogate.pairs[pair];
            Eigen::VectorXd bond = Eigen::VectorXd::Zero(reference.cols());
            bond.segment<3>(3 * left) = (reference.row(0).segment<3>(3 * left) -
                                         reference.row(0).segment<3>(3 * right))
                                            .transpose() /
                                        surrogate.lengths[pair];
            bond.segment<3>(3 * right) = -bond.segment<3>(3 * left);
            hessian.noalias() +=
                2.0 * surrogate.stiffness[pair] * bond * bond.transpose();
        }
    }
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation training = surrogate.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.transition_param.max_step_length = 0.05;
    EXPECT_EQ(dimer.getMaxStepLength(), 0.05);
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const auto [pair_energy, pair_gradient] = surrogate(x);
        *energy = pair_energy;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -pair_gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    dimer.middle_point_final = midpoint;
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(reference.cols());
    direction(3) = 1.0;
    direction(6) = -1.0;
    direction.normalize();
    // The rows the stencil refinement measured become training rows; the
    // moved point is measured once and is the next start.
    gpr::Observation rows;
    rows.R.resize(2, reference.cols());
    rows.R.row(0) = reference.row(0) + 0.01 * direction.transpose();
    rows.R.row(1) = reference.row(0) - 0.01 * direction.transpose();
    rows.E.resize(2, 1);
    rows.G.resize(2, reference.cols());
    for (Eigen::Index i = 0; i < 2; ++i) {
        const auto [energy, gradient] =
            surrogate(Eigen::VectorXd(rows.R.row(i).transpose()));
        rows.E(i, 0) = energy;
        rows.G.row(i) = gradient.transpose();
    }
    const Eigen::Index before = dimer.all_obs.R.rows();
    ASSERT_TRUE(
        dimer.restartAlongWeakMode(direction, 0.02, rows, oracle, hessian));
    const auto measured = totalRecoveryCalls(calls);
    EXPECT_EQ(measured, 1u);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), before + 2 + 1);
    ASSERT_EQ(dimer.middle_point_init.R.rows(), 1);
    EXPECT_LT((dimer.middle_point_init.R.row(0) - reference.row(0) -
               0.02 * direction.transpose())
                  .norm(),
              1e-12);
    EXPECT_TRUE(dimer.middle_point_init.G.allFinite());
    EXPECT_TRUE(dimer.curvature_requires_full_refit_);
    EXPECT_EQ(dimer.measuredIndexRecoveryEnabled(), measured_negative);
    if (measured_negative) {
        ASSERT_EQ(dimer.index_search_directions_.cols(), 2);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> measured_pair(
            dimer.index_search_directions_.transpose() * hessian *
            dimer.index_search_directions_);
        ASSERT_EQ(measured_pair.info(), Eigen::Success);
        EXPECT_LT(measured_pair.eigenvalues()(1), 0.0);
        const Eigen::MatrixXd physical = gpr::optim::physicalCurvatureBasis(
            dimer.middle_point_init.R, dimer.atoms_config);
        EXPECT_LT(
            (dimer.index_search_directions_ -
             physical * physical.transpose() * dimer.index_search_directions_)
                .norm(),
            1e-12);
    }
    // An empty direction, a zero length or a mismatched size is refused
    // without a call.
    EXPECT_FALSE(dimer.restartAlongWeakMode(Eigen::VectorXd(), 0.02,
                                            gpr::Observation(), oracle));
    EXPECT_FALSE(
        dimer.restartAlongWeakMode(direction, 0.0, gpr::Observation(), oracle));
    EXPECT_FALSE(dimer.restartAlongWeakMode(direction.head(3), 0.02,
                                            gpr::Observation(), oracle));
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
}

TEST_F(AtomicDimerTest, WeakModeRestartMovesTheStartAlongTheMode)
{
    verifyWeakModeRestart();
}

TEST_F(AtomicDimerTest, WeakNegativeRestartRequiresMeasuredIndexRecovery)
{
    verifyWeakModeRestart(true);
    clearDimerForTest();
    EXPECT_FALSE(dimer.measuredIndexRecoveryEnabled());
}

void AtomicDimerTest::verifyRefinedTransportedNegativePair()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surrogate(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation training = surrogate.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.transition_param.max_step_length = 0.05;
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    const gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 3);
    dimer.index_search_directions_.resize(reference.cols(), 2);
    dimer.index_search_directions_.col(0) = modes.col(1);
    dimer.index_search_directions_.col(1) = 0.5 * modes.col(0);
    const Eigen::Vector3d eigenvalues(-14.0, -0.001, 1.0);
    const double cubic = 1.0 / dimer.dimer_sep;
    const double quartic = 0.012 / (dimer.dimer_sep * dimer.dimer_sep);
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::Vector3d q =
            modes.transpose() *
            (Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
             reference.row(0).transpose());
        Eigen::Vector3d gradient = eigenvalues.cwiseProduct(q);
        gradient(0) += cubic * q(0) * q(0) + quartic * std::pow(q(0), 3);
        *energy = 0.5 * q.dot(eigenvalues.cwiseProduct(q)) +
                  cubic * std::pow(q(0), 3) / 3.0 +
                  quartic * std::pow(q(0), 4) / 4.0;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -modes * gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
    gpr::Observation recovery;
    EXPECT_FALSE(dimer.resolveAdditionalNegativeMode(midpoint, orientation,
                                                     oracle, recovery));
    EXPECT_GT((recovery.R - midpoint.R).norm(), 0.0);
    EXPECT_LT(recovery.E(0), midpoint.E(0));
    EXPECT_TRUE(dimer.curvature_requires_full_refit_);
    const auto measured = totalRecoveryCalls(calls);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), training.R.rows() + measured -
                                          dimer.last_certificate_probe_calls_);
}

TEST_F(AtomicDimerTest, TransportedRitzPairKeepsItsComponentwiseError)
{
    verifyRefinedTransportedNegativePair();
}

void AtomicDimerTest::verifyMeasuredEscapeWithUnresolvedStationaryCubic()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surrogate(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const auto training = surrogate.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.stop_citeria_dimer.force = 0.05;
    dimer.transition_param.max_step_length = 0.05;
    std::fill_n(dimer.atoms_config.cell, 9, 0.0);
    for (int axis = 0; axis < 3; ++axis)
        dimer.atoms_config.cell[4 * axis] = 30.0;
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    const auto orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 6);
    const Eigen::VectorXd eigenvalues =
        (Eigen::VectorXd(6) << -2.0, 1.0, -0.01, 2.0, 3.0, 4.0).finished();
    constexpr double force = 0.007, cubic = 0.2, quartic = 10.0;
    // The local cubic has no stationary root along the second negative
    // mode. Its bounded quartic potential still has a downhill direction,
    // so its measured index and energy determine the escape.
    ASSERT_LT(eigenvalues(2) * eigenvalues(2) - 2.0 * cubic * force, 0.0);
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd q =
            modes.transpose() *
            (Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
             reference.row(0).transpose());
        Eigen::VectorXd gradient = eigenvalues.cwiseProduct(q);
        gradient(2) +=
            force + 0.5 * cubic * q(2) * q(2) + quartic * std::pow(q(2), 3);
        *energy = 0.5 * q.dot(eigenvalues.cwiseProduct(q)) + force * q(2) +
                  cubic * std::pow(q(2), 3) / 6.0 +
                  quartic * std::pow(q(2), 4) / 4.0;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -modes * gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = force * modes.col(2).transpose();
    dimer.last_certificate_hessian_ =
        modes * eigenvalues.asDiagonal() * modes.transpose();
    dimer.last_certificate_positions_ = reference;
    dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
    gpr::Observation recovery;
    EXPECT_FALSE(dimer.resolveAdditionalNegativeMode(midpoint, orientation,
                                                     oracle, recovery));
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_dimer.force, 0.05);
    EXPECT_GT((recovery.R - reference).norm(), 0.0);
    EXPECT_LT(recovery.E(0), midpoint.E(0));
    EXPECT_TRUE(dimer.curvature_requires_full_refit_);
    const auto measured = totalRecoveryCalls(calls);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), training.R.rows() + measured -
                                          dimer.last_certificate_probe_calls_);
}

TEST_F(AtomicDimerTest, MeasuredEscapeDoesNotRequireAStationaryCubicRoot)
{
    verifyMeasuredEscapeWithUnresolvedStationaryCubic();
}

void AtomicDimerTest::verifyRefinedPositiveComplement()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    const gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 3);
    const Eigen::Vector3d eigenvalues(-2.0, 1.0, 0.01);
    const Eigen::MatrixXd hessian =
        modes * eigenvalues.asDiagonal() * modes.transpose();
    const double cross = 0.05 / (dimer.dimer_sep * dimer.dimer_sep);
    std::size_t measured = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++measured;
        const Eigen::Vector3d q =
            modes.transpose() *
            (Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
             reference.row(0).transpose());
        Eigen::Vector3d gradient = eigenvalues.cwiseProduct(q);
        gradient(1) += 3.0 * cross * q(1) * q(1) * q(2);
        gradient(2) += cross * q(1) * q(1) * q(1);
        *energy = 0.5 * q.dot(eigenvalues.cwiseProduct(q)) +
                  cross * q(1) * q(1) * q(1) * q(2);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -modes * gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    dimer.last_certificate_hessian_ = hessian;
    dimer.last_certificate_positions_ = reference;
    dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
    gpr::Observation recovery;
    EXPECT_TRUE(dimer.resolveAdditionalNegativeMode(midpoint, orientation,
                                                    oracle, recovery));
    EXPECT_EQ(recovery.R, reference);
    const auto total_measured = totalRecoveryCalls(measured);
    // The cross term leaves a Ritz residual outside the two measured
    // columns, so the third direction is measured once (two rows). The
    // second Ritz value, 0.01, lies inside the coarse stencil's error, so
    // the pair is refined (eight rows) before the index-one verdict; the
    // refined value is positive. Image 1 and the three-row initial
    // stencil complete the certificate.
    EXPECT_EQ(total_measured, 14u);
    EXPECT_EQ(dimer.last_certificate_probe_calls_, 13u);
    EXPECT_EQ(dimer.getTotalForceCalls(), total_measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), training.R.rows() + total_measured -
                                          dimer.last_certificate_probe_calls_);

    // A second certificate cannot start a three-row stencil with one
    // call left. Its count excludes both the refused batch and the first
    // certificate. Neither the midpoint nor the training set changes.
    const auto rows = dimer.all_obs.R.rows();
    dimer.setMaxOracleCalls(dimer.getNumEvaluations() + 1);
    EXPECT_FALSE(dimer.resolveAdditionalNegativeMode(midpoint, orientation,
                                                     oracle, recovery));
    EXPECT_EQ(recovery.R, reference);
    EXPECT_EQ(dimer.last_certificate_probe_calls_, 0u);
    EXPECT_EQ(totalRecoveryCalls(measured), total_measured);
    EXPECT_EQ(dimer.getTotalForceCalls(), total_measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), rows);
}

TEST_F(AtomicDimerTest, CrossTermResidualMeasuresThePositiveComplement)
{
    verifyRefinedPositiveComplement();
}

void AtomicDimerTest::verifyFiniteForceMassMetric()
{
    initializeRecoveryCommunicator();
    gpr::Coord reference(1, 9);
    reference << 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 3.0, 0.0;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.atoms_config.atomic_masses.resize(3);
    dimer.atoms_config.atomic_masses << 1.0, 12.0, 16.0;
    PairSpringSurface surface(reference, {-0.5, 0.0005, 0.5});
    surface.lengths = {3.995, 3.02, 5.005};
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const auto training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    gpr::Coord seed = gpr::Coord::Zero(1, 9);
    seed(0, 3) = 1.0;
    seed(0, 0) = -1.0;
    seed.normalize();
    const auto orientation = estimateLowestModeFromGP(reference, seed);
    std::size_t measured = 0;
    auto oracle = surface.oracle(measured);
    gpr::Observation midpoint;
    midpoint.R = reference;
    const auto [energy, gradient] = surface(reference.row(0).transpose());
    ASSERT_LT(gradient.norm(), 0.05);
    midpoint.E = gpr::FieldMatrixd::Constant(1, 1, energy);
    midpoint.G = gradient.transpose();
    dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
    gpr::Observation recovery;
    // The compressed soft spring reads a curvature of -1e-4 at this point
    // (the mass metric decides which mode that is). The refined pair bounds
    // it below zero, so the measurement refuses index one and the escape
    // descends along it.
    EXPECT_FALSE(dimer.resolveAdditionalNegativeMode(midpoint, orientation,
                                                     oracle, recovery));
    EXPECT_GT((recovery.R - reference).norm(), 0.0);
    EXPECT_LT(recovery.E(0), midpoint.E(0));
    EXPECT_EQ(dimer.getTotalForceCalls(), totalRecoveryCalls(measured));
}

TEST_F(AtomicDimerTest, FiniteForceIndexUsesTheInputMassMetric)
{
    verifyFiniteForceMassMetric();
}

void AtomicDimerTest::verifyIndexProbeRemovesRigidComponents(
    bool supply_unit_masses, bool complete_stencil_follows)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    if (supply_unit_masses)
        dimer.atoms_config.atomic_masses = Eigen::VectorXd::Ones(3);
    else
        dimer.atoms_config.atomic_masses.resize(0);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    gpr::Coord seed = gpr::Coord::Zero(1, 9);
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 3);
    const Eigen::MatrixXd hessian =
        modes * Eigen::Vector3d(-2.0, 1.0, 4.0).asDiagonal() *
        modes.transpose();
    dimer.last_certificate_hessian_ = hessian;
    dimer.last_certificate_positions_ = reference;
    const Eigen::MatrixXd rigid = dimer::rigid_motion_basis(reference);
    ASSERT_EQ(rigid.cols(), 6);
    orientation.row(0) += 0.4 * rigid.col(5).transpose();
    orientation.normalize();
    double rigid_probe_component = 0.0;
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd delta =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
            reference.row(0).transpose();
        if (delta.norm() > 0.0)
            rigid_probe_component =
                std::max(rigid_probe_component,
                         (rigid.transpose() * delta).norm() / delta.norm());
        const Eigen::VectorXd gradient = hessian * delta;
        *energy = 0.5 * delta.dot(gradient);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 9);
    dimer.image1.clear();
    gpr::Observation recovery;
    EXPECT_TRUE(dimer.resolveAdditionalNegativeMode(midpoint, orientation,
                                                    oracle, recovery, nullptr,
                                                    complete_stencil_follows));
    EXPECT_EQ(recovery.R, reference);
    EXPECT_GT(totalRecoveryCalls(calls), 0u);
    EXPECT_LT(rigid_probe_component, 1e-12);
    if (complete_stencil_follows) EXPECT_EQ(totalRecoveryCalls(calls), 4u);
}

TEST_F(AtomicDimerTest, FullStencilPrecheckUsesOnlyTheMeasuredPair)
{
    verifyIndexProbeRemovesRigidComponents(true, true);
}

TEST_F(AtomicDimerTest, FullStencilPrecheckRemovesRigidComponentsWithoutMasses)
{
    verifyIndexProbeRemovesRigidComponents(false, true);
}

void AtomicDimerTest::verifyPreliminaryIndexProbeTracksCoupledMode()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.atoms_config.atomic_masses = Eigen::VectorXd::Ones(3);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.transition_param.max_step_length = 0.01;
    dimer.kappa_dimer_client_ = std::make_unique<gpr::neb::RgsaddleClient>();
    gpr::Coord seed = gpr::Coord::Zero(1, 9);
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    const gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 3);
    dimer.index_search_directions_ = modes.leftCols(2);
    Eigen::Matrix3d restricted;
    restricted << -2.0, 0.0, 0.0, 0.0, 0.05, 0.4, 0.0, 0.4, 1.0;
    const Eigen::MatrixXd hessian = modes * restricted * modes.transpose();
    ASSERT_GT(restricted(1, 1), 0.0);
    ASSERT_LT((restricted.bottomRightCorner<2, 2>().determinant()), 0.0);
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd delta =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
            reference.row(0).transpose();
        const double square = delta.squaredNorm();
        *energy = 0.5 * delta.dot(hessian * delta) + 25.0 * square * square;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -hessian * delta - 100.0 * square * delta;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 9);
    dimer.image1.clear();
    gpr::Observation recovery;
    EXPECT_FALSE(dimer.resolveAdditionalNegativeMode(
        midpoint, orientation, oracle, recovery, nullptr, true));
    const Eigen::VectorXd displacement =
        (recovery.R - reference).row(0).transpose();
    EXPECT_GT(displacement.norm(), 0.0);
    EXPECT_LT(displacement.dot(hessian * displacement), 0.0);
    ASSERT_EQ(recovery.E.size(), 1);
    EXPECT_LT(recovery.E(0), midpoint.E(0));
    // Three measured columns and eight refinement rows resolve the pair.
    // The refinement rows train the escape and leave the certificate count.
    EXPECT_EQ(dimer.last_certificate_probe_calls_, 6u);
    EXPECT_EQ(totalRecoveryCalls(calls),
              15u + dimer.last_escape_descent_calls_);
}

void AtomicDimerTest::verifyForceStopCertificateMeasuresOnlyVibrations()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.atoms_config.atomic_masses = Eigen::Vector3d(1.008, 15.999, 12.011);
    const PairSpringSurface surface(reference, {-0.5, 1.0, 1.5});
    const auto [energy, gradient] = surface(reference.row(0).transpose());
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Constant(1, 1, energy);
    midpoint.G = gradient.transpose();
    dimer.middle_point_final = midpoint;
    dimer.stop_citeria_dimer.force = 0.01;
    dimer.setVibrationalStencil(gpr::optim::VibrationalStencil::Vibrational);
    std::size_t measured = 0;
    pot::PotentialWrapper oracle = surface.oracle(measured);
    int calls = 0;
    EXPECT_TRUE(dimer.certifyStoppedForce(oracle, 1.0e-4, calls));
    // The midpoint holds its gradient. The three vibrations of the free
    // triatomic, each displaced both ways. The default full stencil costs 18.
    EXPECT_EQ(calls, 2 * (3 * 3 - 6));
    EXPECT_EQ(totalRecoveryCalls(measured), 2u * (3 * 3 - 6));
}

void AtomicDimerTest::verifyForceStopCertificateDefaultMeasuresEveryCoordinate()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.atoms_config.atomic_masses = Eigen::Vector3d(1.008, 15.999, 12.011);
    const PairSpringSurface surface(reference, {-0.5, 1.0, 1.5});
    const auto [energy, gradient] = surface(reference.row(0).transpose());
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Constant(1, 1, energy);
    midpoint.G = gradient.transpose();
    dimer.middle_point_final = midpoint;
    dimer.stop_citeria_dimer.force = 0.01;
    std::size_t measured = 0;
    pot::PotentialWrapper oracle = surface.oracle(measured);
    int calls = 0;
    EXPECT_TRUE(dimer.certifyStoppedForce(oracle, 1.0e-4, calls));
    EXPECT_EQ(calls, 2 * 3 * 3);
    EXPECT_EQ(totalRecoveryCalls(measured), 2u * 3 * 3);
}

TEST_F(AtomicDimerTest, ForceStopCertificateMeasuresOnlyVibrations)
{
    verifyForceStopCertificateMeasuresOnlyVibrations();
}

TEST_F(AtomicDimerTest, ForceStopCertificateDefaultMeasuresEveryCoordinate)
{
    verifyForceStopCertificateDefaultMeasuresEveryCoordinate();
}

TEST_F(AtomicDimerTest, FullStencilPrecheckTracksCoupledNegativeMode)
{
    verifyPreliminaryIndexProbeTracksCoupledMode();
}

void AtomicDimerTest::verifyPreliminaryIndexProbeReturnsMeasuredMode(
    bool coupled)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.atoms_config.atomic_masses = Eigen::VectorXd::Ones(3);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    gpr::Coord seed = gpr::Coord::Zero(1, 9);
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 3);
    dimer.index_search_directions_ = modes.leftCols(2);
    Eigen::Matrix3d restricted = Eigen::Vector3d(-2.0, 1.0, 4.0).asDiagonal();
    if (coupled) restricted(1, 2) = restricted(2, 1) = 0.5;
    const Eigen::MatrixXd hessian = modes * restricted * modes.transpose();
    const gpr::Coord orientation = modes.col(2).transpose();
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 9);
    dimer.image1.R = reference + dimer.dimer_sep * orientation;
    dimer.image1.G =
        (hessian * (dimer.image1.R - reference).transpose()).transpose();
    EXPECT_FALSE(dimer.recordMeasuredModeCertificate(midpoint, orientation,
                                                     dimer.image1));
    EXPECT_GT(dimer.latest_mode_curvature_, 0.0);
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd delta =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
            reference.row(0).transpose();
        const Eigen::VectorXd gradient = hessian * delta;
        *energy = 0.5 * delta.dot(gradient);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -gradient;
    });
    gpr::Observation recovery;
    gpr::Coord proposal;
    ASSERT_TRUE(dimer.resolveAdditionalNegativeMode(
        midpoint, orientation, oracle, recovery, &proposal, true));
    EXPECT_EQ(recovery.R, reference);
    ASSERT_EQ(proposal.rows(), 1);
    ASSERT_EQ(proposal.cols(), reference.cols());
    EXPECT_NEAR(proposal.norm(), 1.0, 1e-12);
    EXPECT_NEAR(std::abs(proposal.row(0).dot(modes.col(0))), 1.0, 1e-12);
    EXPECT_NEAR((proposal * hessian * proposal.transpose())(0, 0), -2.0, 1e-10);
    EXPECT_EQ(totalRecoveryCalls(calls), coupled ? 6u : 4u);
    // A proposed orientation does not certify its own oracle endpoint.
    EXPECT_FALSE(dimer.measuredModeIsCertified());
    EXPECT_GT(dimer.latest_mode_curvature_, 0.0);
    EXPECT_EQ(dimer.index_search_directions_.cols(), 2);
}

TEST_F(AtomicDimerTest, FullStencilPrecheckReturnsMeasuredModeFromPair)
{
    verifyPreliminaryIndexProbeReturnsMeasuredMode(false);
}

TEST_F(AtomicDimerTest, FullStencilPrecheckReturnsMeasuredModeAtColumnLimit)
{
    verifyPreliminaryIndexProbeReturnsMeasuredMode(true);
}

TEST_F(AtomicDimerTest, IndexProbesRemoveRigidComponentsWithoutAtomicMasses)
{
    verifyIndexProbeRemovesRigidComponents(false);
}

TEST_F(AtomicDimerTest, IndexProbesRemoveRigidComponentsWithUnitAtomicMasses)
{
    verifyIndexProbeRemovesRigidComponents(true);
}

TEST_F(AtomicDimerTest, HigherIndexEscapeBacktracksUntilMeasuredEnergyDecreases)
{
    verifyCompleteMeasuredTransverseSpace(-0.1, false, 200.0);
}

TEST_F(AtomicDimerTest, HigherIndexEscapeFollowsTheMeasuredDescent)
{
    // -0.05 q^2 + 0.5 q^4 along the hidden mode bottoms out at q = 0.22,
    // four max steps from the refused center: the escape keeps doubling
    // while the measured energy falls.
    verifyCompleteMeasuredTransverseSpace(-0.1, false, 2.0, 0.0, true, 0.1);
}

void AtomicDimerTest::verifyCenteredMeasuredSpectrum()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    const gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 3);
    const Eigen::Vector3d eigenvalues(-2.0, 0.2, 1.0);
    const Eigen::MatrixXd quadratic =
        modes * eigenvalues.asDiagonal() * modes.transpose();
    const double cubic = 2.0 / dimer.dimer_sep;
    std::size_t measured = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++measured;
        const Eigen::VectorXd delta =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
            reference.row(0).transpose();
        const Eigen::Vector3d q = modes.transpose() * delta;
        *energy = 0.5 * q.dot(eigenvalues.cwiseProduct(q)) +
                  cubic * q(0) * q(0) * q(1);
        Eigen::Vector3d gradient = eigenvalues.cwiseProduct(q);
        gradient(0) += 2.0 * cubic * q(0) * q(1);
        gradient(1) += cubic * q(0) * q(0);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -modes * gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    dimer.last_certificate_hessian_ = quadratic;
    dimer.last_certificate_positions_ = reference;
    dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
    gpr::Observation recovery;
    EXPECT_TRUE(dimer.resolveAdditionalNegativeMode(midpoint, orientation,
                                                    oracle, recovery));
    EXPECT_EQ(recovery.R, reference);
    const auto total_measured = totalRecoveryCalls(measured);
    EXPECT_EQ(dimer.getTotalForceCalls(), total_measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), training.R.rows() + total_measured -
                                          dimer.last_certificate_probe_calls_);
}

void AtomicDimerTest::verifyProgressiveMeasuredSpectrum(
    bool negative_complement, bool coupled_complement,
    double cross_stencil_error, int repeat_index_check, bool stiff_column_error)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.transition_param.max_step_length = 0.05;
    // A periodic cell removes translations and retains orientational modes.
    std::fill_n(dimer.atoms_config.cell, 9, 0.0);
    for (int axis = 0; axis < 3; ++axis)
        dimer.atoms_config.cell[4 * axis] = 30.0;
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    const gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    const Eigen::MatrixXd modes = dimer.surrogate_spectrum_.modes;
    ASSERT_EQ(modes.cols(), 6);
    Eigen::VectorXd eigenvalues(6);
    eigenvalues << -2.0, 1.0, negative_complement ? -0.2 : 0.2, 2.0, 3.0, 4.0;
    if (cross_stencil_error != 0.0) eigenvalues(2) = -0.01;
    Eigen::MatrixXd reduced = eigenvalues.asDiagonal();
    if (coupled_complement) {
        reduced(2, 2) = 2.0;
        reduced(5, 5) = 1.0;
        reduced(1, 5) = reduced(5, 1) = 2.0;
    }
    Eigen::MatrixXd hessian = modes * reduced * modes.transpose();
    // The quadratic Hessian is the curvature model at this geometry. It
    // proposes where a negative complement is; a measured column decides.
    dimer.last_certificate_hessian_ = hessian;
    dimer.last_certificate_positions_ = reference;
    const double cubic = stiff_column_error ? 1.0 / dimer.dimer_sep : 0.0;
    const double cross_quartic =
        cross_stencil_error / (dimer.dimer_sep * dimer.dimer_sep);
    std::size_t measured = 0;
    Eigen::VectorXd index_probe_center;
    Eigen::MatrixXd index_probe_gram =
        Eigen::MatrixXd::Zero(reference.cols(), reference.cols());
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++measured;
        const Eigen::VectorXd delta =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
            reference.row(0).transpose();
        if (index_probe_center.size() == delta.size()) {
            const Eigen::VectorXd direction =
                Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
                index_probe_center;
            const double squared_norm = direction.squaredNorm();
            if (squared_norm > 0.0)
                index_probe_gram.noalias() +=
                    direction * direction.transpose() / squared_norm;
        }
        const Eigen::VectorXd gradient = hessian * delta;
        const Eigen::VectorXd q = modes.transpose() * delta;
        if (std::getenv("GPR_DIMER_TRACE"))
            std::fprintf(stderr,
                         "[oracle-call] %zu |delta|=%.6g q=%.4g %.4g %.4g %.4g "
                         "%.4g %.4g\n",
                         measured, delta.norm(), q(0), q(1), q(2), q(3), q(4),
                         q(5));
        Eigen::VectorXd cross_gradient = Eigen::VectorXd::Zero(6);
        cross_gradient(1) = 3.0 * cross_quartic * q(1) * q(1) * q(2);
        cross_gradient(2) = cross_quartic * q(1) * q(1) * q(1);
        // The even residual of the stiff column has no component on the
        // weak mode. Its Frobenius norm cannot decide the weak mode's sign.
        cross_gradient(0) += 2.0 * cubic * q(0) * q(5);
        cross_gradient(5) += cubic * q(0) * q(0);
        *energy = 0.5 * delta.dot(gradient) +
                  cross_quartic * q(1) * q(1) * q(1) * q(2) +
                  cubic * q(0) * q(0) * q(5);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -gradient - modes * cross_gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
    dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
    gpr::Observation recovery;
    const bool clean = cross_stencil_error == 0.0 && !stiff_column_error;
    // The analytic fixture has two negative modes even when its stencil
    // carries a cross term.
    const bool expect_escape = negative_complement;
    const bool expect_index_one = clean && !negative_complement;
    const bool index_one = dimer.resolveAdditionalNegativeMode(
        midpoint, orientation, oracle, recovery);
    if (expect_index_one)
        EXPECT_TRUE(index_one);
    else if (expect_escape)
        EXPECT_FALSE(index_one);
    const auto total_measured = totalRecoveryCalls(measured);
    EXPECT_EQ(dimer.getTotalForceCalls(), total_measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), training.R.rows() + total_measured -
                                          dimer.last_certificate_probe_calls_);
    if (clean && expect_escape) {
        // Image 1 plus the three-row initial stencil, the model's negative
        // direction (two rows), the refined negative pair (eight rows,
        // retained as training rows) and one escape row.
        EXPECT_EQ(dimer.last_certificate_probe_calls_, 5u);
        EXPECT_EQ(total_measured, 15u + dimer.last_escape_descent_calls_);
    } else if (clean) {
        // A positive complement ends when both Ritz pairs converge, short
        // of the complete span.
        EXPECT_LT(dimer.last_certificate_probe_calls_,
                  3u + 2u * static_cast<unsigned>(modes.cols() - 2));
        EXPECT_EQ(total_measured, 1u + dimer.last_certificate_probe_calls_);
        EXPECT_EQ(dimer.last_escape_descent_calls_, 0u);
    } else {
        // Refinement of a measured column is allowed. A new complement
        // column is not: the initial batch is 3 rows, each retained
        // column gains at most one 2-row refinement, after at most two
        // 4-row stencil tightenings.
        EXPECT_LE(dimer.last_certificate_probe_calls_, 3u + 8u + 4u);
    }
    if (expect_escape) {
        EXPECT_GT((recovery.R - reference).norm(), 0.0);
        EXPECT_LT(recovery.E(0), midpoint.E(0));
    } else if (expect_index_one || stiff_column_error) {
        EXPECT_EQ(recovery.R, reference);
    } else if ((recovery.R - reference).norm() > 0.0) {
        EXPECT_LT(recovery.E(0), midpoint.E(0));
    }
    if (repeat_index_check != 0) {
        ASSERT_TRUE(expect_escape);
        midpoint = recovery;
        if (repeat_index_check > 1) {
            reduced(2, 2) = 0.2;
            hessian = modes * reduced * modes.transpose();
            const auto delta =
                (midpoint.R - reference).row(0).transpose().eval();
            midpoint.G = (hessian * delta).transpose();
            midpoint.E(0) = 0.5 * delta.dot(hessian * delta);
            index_probe_center = midpoint.R.row(0).transpose();
        }
        dimer.image1.clear();
        const gpr::Coord held = midpoint.R;
        (void)dimer.resolveAdditionalNegativeMode(midpoint, orientation, oracle,
                                                  recovery);
        // The saved Hessian belongs to the first geometry. Probe rows are
        // the certificate; a moved midpoint does not fill the complement.
        EXPECT_GT(dimer.last_certificate_probe_calls_, 0u);
        EXPECT_LT(dimer.last_certificate_probe_calls_,
                  2u * static_cast<unsigned>(modes.cols()));
        if (repeat_index_check == 1) {
            // A remeasured negative pair may take a step. That step is
            // not a certificate from the saved Hessian.
            if ((recovery.R - held).norm() > 0.0)
                EXPECT_LT(recovery.E(0), midpoint.E(0));
        } else {
            EXPECT_EQ(recovery.R, held);
#ifdef GPR_HAVE_MPI
            MPI_Allreduce(MPI_IN_PLACE, index_probe_gram.data(),
                          static_cast<int>(index_probe_gram.size()), MPI_DOUBLE,
                          MPI_SUM, MPI_COMM_WORLD);
#endif
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> coverage(
                index_probe_gram);
            ASSERT_EQ(coverage.info(), Eigen::Success);
            EXPECT_LT((coverage.eigenvalues().array() > 1e-8).count(),
                      modes.cols());
        }
    }
}

TEST_F(AtomicDimerTest, MeasuredNegativeSubspaceStopsComplementAcquisition)
{
    verifyProgressiveMeasuredSpectrum(true);
}

TEST_F(AtomicDimerTest, PositiveComplementStopsShortOfTheCompleteSpan)
{
    verifyProgressiveMeasuredSpectrum(false);
}

TEST_F(AtomicDimerTest, PositiveComplementLogsItsMeasuredColumns)
{
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    verifyProgressiveMeasuredSpectrum(false);
    const std::string output =
        recoveryRootLog(testing::internal::GetCapturedStdout() +
                        testing::internal::GetCapturedStderr());
    const std::string measured =
        "Measured dimer spectrum: 2 measured columns of 6";
    EXPECT_NE(output.find(measured), std::string::npos) << output;
    EXPECT_EQ(output.find("Measured dimer spectrum: 6 measured columns of 6"),
              std::string::npos)
        << output;
}

TEST_F(AtomicDimerTest, StiffColumnErrorDoesNotBuyTheComplement)
{
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    verifyProgressiveMeasuredSpectrum(false, false, 0.0, 0, true);
    const std::string output =
        recoveryRootLog(testing::internal::GetCapturedStdout() +
                        testing::internal::GetCapturedStderr());
    const std::string measured =
        "Measured dimer spectrum: 2 measured columns of 6";
    EXPECT_NE(output.find(measured), std::string::npos) << output;
    for (const char* extra: {"3", "4", "5", "6"}) {
        const std::string line = std::string("Measured dimer spectrum: ") +
                                 extra + " measured columns of ";
        EXPECT_EQ(output.find(line), std::string::npos) << output;
    }
}

TEST_F(AtomicDimerTest, CoupledModelComplementIsMeasuredBeforeTheEscape)
{
    verifyProgressiveMeasuredSpectrum(true, true);
}

TEST_F(AtomicDimerTest, CrossStencilDoesNotAcquireTheCompleteSpan)
{
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    verifyProgressiveMeasuredSpectrum(true, false, 0.05);
    const std::string output =
        recoveryRootLog(testing::internal::GetCapturedStdout() +
                        testing::internal::GetCapturedStderr());
    // The model's weak negative direction is measured; a cross term in the
    // stencil does not make the search measure every direction.
    EXPECT_EQ(output.find("Measured dimer spectrum: 6 measured columns of 6"),
              std::string::npos)
        << output;
}

TEST_F(AtomicDimerTest, MovedMidpointIsNotCertifiedByThePreviousHessian)
{
    verifyProgressiveMeasuredSpectrum(true, false, 0.0, 1);
}

TEST_F(AtomicDimerTest, StaleHessianDoesNotFillTheComplement)
{
    verifyProgressiveMeasuredSpectrum(true, false, 0.0, 2);
}

void AtomicDimerTest::verifyCurvatureUncertaintyUsesJointCovariance(
    const bool stable)
{
    const StablePosteriorVarianceScope variance_route(stable);
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.1, 0.2});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(true);
    model->setDisableOutputNormalization(true);
    const gpr::Observation training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(reference.cols());
    direction(3) = std::sqrt(0.5);
    direction(6) = -std::sqrt(0.5);
    gpr::Coord stencil(2, reference.cols());
    stencil.row(0) = reference.row(0) + dimer.dimer_sep * direction.transpose();
    stencil.row(1) = reference.row(0) - dimer.dimer_sep * direction.transpose();
    Eigen::VectorXd weights = Eigen::VectorXd::Zero(2 * (reference.cols() + 1));
    for (Eigen::Index d = 0; d < reference.cols(); ++d) {
        weights(2 * (d + 1)) = direction(d) / (2 * dimer.dimer_sep);
        weights(2 * (d + 1) + 1) = -weights(2 * (d + 1));
    }
    gpr::EigenMatrix covariance;
    model->calculateObservationPosteriorCovariance(stencil, covariance, false);
    const double expected = std::sqrt(
        std::max(0.0, weights.dot(covariance * weights) *
                          model->reportedVarianceCalibrationFactor()));
    ASSERT_GT(expected, 0.0);
    // Error model for the stable route. The exact accumulator removes the
    // rounding of the reduction prior - sum c^2 itself, but each coordinate c
    // is still a length-n product against the training basis, rounded once
    // per entry (the second projection makes the residual second order, not
    // zero). The sensitivity of the variance to those roundings is 2 c dc,
    // which sums to at most 2 gamma_n times the represented energy, and that
    // energy is bounded by the prior scale of the functional: n =
    // rows * (1 + dof) training channels. A bound built from the local
    // posterior (gamma_q times the posterior variance) would be violated by
    // orders of magnitude here, because the posterior is a small difference
    // of large represented terms whose inputs carry the rounding. The
    // uncertainty is the square root of the variance, so the difference of
    // two roots is at most min(sqrt(d), d / root_of_reference) for a
    // variance difference d.
    gpr::EigenMatrix stencil_rows, prior;
    Eigen::VectorXd stencil_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        stencil, stencil_rows, stencil_indices);
    model->evaluateCovarianceMatrix(stencil_rows, stencil_rows, stencil_indices,
                                    stencil_indices, prior);
    const double prior_scale =
        weights.cwiseAbs().dot(prior.cwiseAbs() * weights.cwiseAbs());
    const double reduced_channels =
        static_cast<double>(training.R.rows() * (1 + training.R.cols()));
    const double unit_roundoff = std::numeric_limits<double>::epsilon();
    const double gamma = reduced_channels * unit_roundoff /
                         (1.0 - reduced_channels * unit_roundoff);
    const double variance_bound =
        2.0 * gamma * prior_scale * model->reportedVarianceCalibrationFactor();
    const double stable_tolerance =
        std::min(std::sqrt(variance_bound), variance_bound / expected);
    // A curvature decision is lambda < -sigma. A shift of sigma by 0.1
    // micro-eV/A^2 is far below the meV/A^2 scale that changes a mode
    // classification, and the tolerance must still reject it.
    constexpr double curvature_resolution = 1.0e-7;
    // The measured value lies within stable_tolerance of the expected one, so
    // a shift of curvature_resolution is rejected only when twice the
    // tolerance is below it. State that premise instead of assuming it: a
    // looser bound then fails here rather than silently passing a shift it
    // cannot reject.
    if (stable)
        ASSERT_LT(2.0 * stable_tolerance, curvature_resolution)
            << "the stable tolerance " << stable_tolerance
            << " cannot reject a curvature shift of " << curvature_resolution;
    // Dropping the correlation between the two stencil points is the error
    // this test guards against. Even channels are point 0, odd are point 1.
    gpr::EigenMatrix independent = covariance;
    for (Eigen::Index i = 0; i < independent.rows(); ++i)
        for (Eigen::Index j = 0; j < independent.cols(); ++j)
            if ((i % 2) != (j % 2)) independent(i, j) = 0.0;
    const double expected_independent = std::sqrt(
        std::max(0.0, weights.dot(independent * weights) *
                          model->reportedVarianceCalibrationFactor()));
    for (const auto convention:
         {gpr::GaussianProcessRegression::VarianceConvention::Latent,
          gpr::GaussianProcessRegression::VarianceConvention::Predictive}) {
        model->setVarianceConvention(convention);
        const double measured =
            dimer.directionalCurvatureUncertainty(reference, direction);
        if (stable) {
            EXPECT_NEAR(measured, expected, stable_tolerance);
            EXPECT_GT(std::abs(measured - (expected + curvature_resolution)),
                      stable_tolerance);
            EXPECT_GT(std::abs(measured - (expected - curvature_resolution)),
                      stable_tolerance);
            EXPECT_GT(std::abs(measured - expected_independent),
                      stable_tolerance);
        } else {
            EXPECT_NEAR(measured, expected, 2e-11 * std::max(1.0, expected));
        }
    }
}

TEST_F(AtomicDimerTest, CurvatureUncertaintyUsesJointCovariance)
{
    verifyCurvatureUncertaintyUsesJointCovariance(false);
}

TEST_F(AtomicDimerTest, StableCurvatureUncertaintyUsesJointCovariance)
{
    verifyCurvatureUncertaintyUsesJointCovariance(true);
}

TEST_F(AtomicDimerTest, CenteredIndexSpectrumResolvesCubicAxisCoupling)
{
    verifyCenteredMeasuredSpectrum();
}

// A surrogate fitted to a surface where every pair stretch is unstable
// claims three negative modes at the seed. The oracle surface has one. Each
// surrogate negative direction beyond the lowest is measured before the
// phase translates, and the measured pairs condition the spurious
// curvature out of the posterior.
void AtomicDimerTest::verifySurrogateNegativeModesMeasuredBeforeTranslation()
{
    // A surrogate fitted to a surface where every pair stretch is unstable
    // claims three negative modes at the seed. The nearest index-one
    // matrix keeps the selected mode and clamps the other two; the
    // corrected Hessian action along those directions is nonnegative, at
    // no oracle cost.
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surrogate_surface(reference, {-0.05, -0.05, -0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surrogate_surface.stencilTraining(reference));
    dimer.getGPRModel()->markHyperparametersFitted();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    gpr::Coord seed = gpr::Coord::Zero(1, reference.cols());
    seed(0, 3) = 1.0;
    seed(0, 6) = -1.0;
    seed.normalize();
    gpr::Coord orientation = estimateLowestModeFromGP(reference, seed);
    ASSERT_EQ(orientation.size(), reference.size());
    ASSERT_GE(dimer.lastNegativeModeCount(), 2);
    // Every transverse negative eigenvalue is either clamped or asserted by
    // the posterior beyond its curvature uncertainty; the sum is the count.
    ASSERT_EQ(static_cast<Eigen::Index>(dimer.index_one_clamped_modes_.size()) +
                  dimer.last_asserted_negative_modes_,
              dimer.lastNegativeModeCount() - 1);
    for (const auto& [value, mode]: dimer.index_one_clamped_modes_) {
        EXPECT_LT(value, 0.0);
        Eigen::VectorXd action;
        ASSERT_TRUE(dimer.getGPRModel()->calculateMeanHessianVectorDispatched(
            reference, mode, action));
        EXPECT_LT(mode.dot(action), 0.0);
        dimer.applyIndexOneProjection(mode, action);
        EXPECT_NEAR(mode.dot(action), 0.0, 1.0e-9);
    }
    // The selected mode is left as the surrogate found it.
    Eigen::VectorXd axis = orientation.row(0).transpose().normalized();
    Eigen::VectorXd action;
    ASSERT_TRUE(dimer.getGPRModel()->calculateMeanHessianVectorDispatched(
        reference, axis, action));
    const double raw = axis.dot(action);
    dimer.applyIndexOneProjection(axis, action);
    EXPECT_NEAR(axis.dot(action), raw, 1.0e-9);
    EXPECT_LT(raw, 0.0);
}

void AtomicDimerTest::verifyFailedContourPreviewRetainsModel()
{
    // The contour force acts at nonnegative dimer curvature, so the
    // fixture is a minimum of a pair-spring surface with every stiffness
    // positive; the midpoint is displaced so the gradient is nonzero.
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation observed = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(observed);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    gpr::Coord orientation = gpr::Coord::Zero(1, reference.cols());
    orientation(0, 3) = 1.0;
    orientation(0, 6) = -1.0;
    orientation.normalize();
    gpr::Observation midpoint;
    midpoint.R = reference + 0.02 * orientation;
    dimer.kappa_dimer_beta_ = 5.0;
    dimer.kappa_dimer_client_ = std::make_unique<gpr::neb::RgsaddleClient>();
    atmd::DimerSurrogateActionCertificate preview;
    ASSERT_NO_THROW(
        preview = dimer.previewFirstSurrogateAction(midpoint, orientation));
    EXPECT_FALSE(preview.valid);
    EXPECT_FALSE(dimer.getFirstSurrogateActionCertificate().valid);
    EXPECT_EQ(dimer.getTotalForceCalls(), 0u);
    EXPECT_EQ(dimer.all_obs.R, observed.R);
    EXPECT_EQ(dimer.all_obs.G, observed.G);
    EXPECT_EQ(dimer.all_obs.E, observed.E);
}

// The translation step on the projected spectrum is the trust-region
// minimizer of the surrogate's modified quadratic model: from a midpoint
// displaced along and across the mode it lands near the surrogate saddle
// in one step, where a constant-scaled steepest-descent step moves a
// fraction of a percent of the way.
void AtomicDimerTest::verifyAnalyticSpectrumWithAlignedStencil(
    bool active_residual, bool curved_chart)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(active_residual);
    model->setDisableOutputNormalization(true);
    if (curved_chart) {
        using gpr::geometry::InternalCoordinateChart;
        using gpr::geometry::InternalCoordinateSet;
        using gpr::geometry::PrimitiveInternal;
        auto bonds = std::make_shared<InternalCoordinateSet>(
            3, std::vector<char>{},
            std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                           PrimitiveInternal::bond(1, 2),
                                           PrimitiveInternal::bond(0, 2)});
        model->setInternalCoordinateChart(
            std::make_shared<InternalCoordinateChart>(
                bonds, reference.row(0).transpose()),
            1.0);
        ASSERT_TRUE(model->getSexpAtCovarianceFunction().usesManifoldChart());
    }
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    if (active_residual) {
        gpr::Observation row;
        row.R = reference;
        row.R(0, 5) += 0.03;
        const auto [energy, gradient] = surface(row.R.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        dimer.all_obs.append(row);
        ASSERT_TRUE(model->conditionActivePosterior(
            dimer.all_obs, std::make_shared<gpr::Sexpat>(
                               model->getSexpAtCovarianceFunction())));
        ASSERT_TRUE(model->hasActivePosterior());
    }
    ASSERT_FALSE(model->hasReusableHssvdPosterior());
    dimer.setUseHssvdAnalyticCurvature(true);
    ASSERT_EQ(dimer.max_iter_relax_rot.inner, 0);

    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.R(0, 3) += 0.02;
    gpr::Coord orient = gpr::Coord::Zero(1, reference.cols());
    orient(0, 3) = 1.0;
    orient(0, 6) = -1.0;
    orient.normalize();
    gpr::Observation approximate;
    approximate.R = midpoint.R;
    gpr::Coord image;
    dimer.updateLocation(orient, midpoint.R, image);
    gpr::field::appendRows(approximate.R, image);
    dimer.calculateApproximatePotential(approximate);
    // An aligned finite stencil certifies its axis, not the complete
    // analytic spectrum required by the requested translation model.
    approximate.G.row(1) = approximate.G.row(0) + orient.row(0);
    ASSERT_TRUE(dimer.isApproximateRotationalConvergenceReached(
        orient, approximate, dimer.stop_citeria_gpr.angle_rotation));
    dimer.surrogate_spectrum_.valid = false;
    gpr::LBFGSInfo rotation;
    const double curvature =
        dimer.performSurrogateRotation(midpoint, approximate, orient, rotation);

    const auto& spectrum = dimer.surrogate_spectrum_;
    ASSERT_TRUE(spectrum.valid);
    ASSERT_EQ(spectrum.curvatures.size(), 3);
    ASSERT_GE(spectrum.mode_index, 0);
    EXPECT_TRUE(spectrum.R.isApprox(midpoint.R));
    EXPECT_LT(curvature, 0.0);
    // The curvature of the mode just installed is its Ritz value. A bond
    // chart provides a directional Jacobian, so its pullback is Exact, the
    // same classification as the inverse-distance mean.
    EXPECT_EQ(curvature, spectrum.curvatures(spectrum.mode_index));
    EXPECT_NEAR(
        std::abs(orient.row(0).dot(spectrum.modes.col(spectrum.mode_index))),
        1.0, 1.0e-10);
    double exact = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(model->calculateExactDirectionalCurvature(
        midpoint.R, orient.row(0).transpose(), exact));
    EXPECT_TRUE(std::isfinite(exact));
}

TEST_F(AtomicDimerTest, AnalyticCholeskySpectrumSurvivesAlignedStencil)
{
    verifyAnalyticSpectrumWithAlignedStencil(false);
}

TEST_F(AtomicDimerTest, AnalyticChartSpectrumKeepsInstalledModeCurvature)
{
    verifyAnalyticSpectrumWithAlignedStencil(false, true);
}

TEST_F(AtomicDimerTest, AnalyticActiveSpectrumSurvivesAlignedStencil)
{
    verifyAnalyticSpectrumWithAlignedStencil(true);
}

void AtomicDimerTest::verifyAnalyticRefinementOmitsContourVariance(
    bool active_residual)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, -0.05, -0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(active_residual);
    model->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    if (active_residual) {
        gpr::Observation row;
        row.R = reference;
        row.R(0, 5) += 0.03;
        const auto [energy, gradient] = surface(row.R.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        dimer.all_obs.append(row);
        ASSERT_TRUE(model->conditionActivePosterior(
            dimer.all_obs, std::make_shared<gpr::Sexpat>(
                               model->getSexpAtCovarianceFunction())));
        ASSERT_TRUE(model->hasActivePosterior());
    }
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.kappa_dimer_beta_ = 5.0;
    dimer.transition_param.max_step_length = 0.2;
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.R(0, 3) += 0.02;
    dimer.calculateApproximatePotential(midpoint);
    gpr::Coord orient = gpr::Coord::Zero(1, reference.cols());
    orient(0, 3) = 1.0;
    orient(0, 6) = -1.0;
    orient.normalize();
    const auto [expected_mode, expected_curvature] =
        dimer.estimateLowestModeAndCurvatureFromGP(midpoint.R, &orient);
    ASSERT_LT(expected_curvature, 0.0);
    ASSERT_GE(dimer.lastNegativeModeCount(), 2);
    ASSERT_GT(dimer.gp_predict_variance_calls_, 0u);
    const auto expected_spectrum = dimer.surrogate_spectrum_;
    gpr::Coord expected_step;
    ASSERT_TRUE(dimer.projectedTrustRegionStep(
        midpoint.R, -midpoint.G, dimer.transition_param.max_step_length,
        expected_step));

    gpr::Observation approximate;
    approximate.R = midpoint.R;
    gpr::Coord image;
    dimer.updateLocation(orient, midpoint.R, image);
    gpr::field::appendRows(approximate.R, image);
    dimer.calculateApproximatePotential(approximate);
    const auto variance_calls = dimer.gp_predict_variance_calls_;
    const auto oracle_calls = dimer.getTotalForceCalls();
    gpr::LBFGSInfo rotation, translation;
    const double curvature =
        dimer.performSurrogateRotation(midpoint, approximate, orient, rotation);
    gpr::Coord actual_step;
    dimer.translateDimer(midpoint, orient, approximate, curvature, translation,
                         actual_step);

    EXPECT_EQ(dimer.gp_predict_variance_calls_, variance_calls);
    EXPECT_EQ(dimer.getTotalForceCalls(), oracle_calls);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    EXPECT_TRUE(dimer.surrogate_spectrum_.curvatures.isApprox(
        expected_spectrum.curvatures, 1.0e-12));
    EXPECT_NEAR(curvature, expected_curvature, 1.0e-12);
    EXPECT_NEAR(std::abs(gpr::field::flatDot(orient, expected_mode)), 1.0,
                1.0e-12);
    EXPECT_TRUE(actual_step.isApprox(expected_step, 1.0e-12));
}

TEST_F(AtomicDimerTest, AnalyticCholeskyRefinementOmitsContourVariance)
{
    verifyAnalyticRefinementOmitsContourVariance(false);
}

TEST_F(AtomicDimerTest, AnalyticActiveRefinementOmitsContourVariance)
{
    verifyAnalyticRefinementOmitsContourVariance(true);
}

void AtomicDimerTest::verifyProjectedStepContractsToTheSurrogateSaddle()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.want_second_negative_mode_ = true;
    dimer.transition_param.max_step_length = 0.2;
    gpr::Coord axis = gpr::Coord::Zero(1, reference.cols());
    axis(0, 3) = 1.0;
    axis(0, 6) = -1.0;
    axis.normalize();
    gpr::Coord across = gpr::Coord::Zero(1, reference.cols());
    across(0, 4) = 1.0;
    across(0, 7) = -1.0;
    across(0, 1) = 0.5;
    across.normalize();

    gpr::Observation midpoint;
    midpoint.R = reference + 0.02 * axis + 0.02 * across;
    dimer.calculateApproximatePotential(midpoint);
    ASSERT_EQ(midpoint.G.cols(), reference.cols());
    // Plain names, not a structured binding: residual() captures mode,
    // and Clang 18 rejects that capture when the translation unit is
    // compiled with -fopenmp.
    const auto estimated =
        dimer.estimateLowestModeAndCurvatureFromGP(midpoint.R, &axis);
    const gpr::Coord mode = estimated.first;
    const double curvature = estimated.second;
    ASSERT_EQ(mode.cols(), reference.cols());
    ASSERT_LT(curvature, 0.0);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);

    const auto residual = [&](const gpr::Coord& positions) {
        gpr::Observation probe;
        probe.R = positions;
        dimer.calculateApproximatePotential(probe);
        gpr::Coord force = -probe.G;
        return (force - 2.0 * gpr::field::flatDot(force, mode) * mode).norm();
    };
    gpr::LBFGSInfo history;
    dimer.resetTranslationHistory(history);
    gpr::Coord step;
    dimer.translateDimer(midpoint, mode, midpoint, curvature, history, step);
    const double before = residual(midpoint.R);
    const double after = residual(step);
    EXPECT_LT(after, 0.3 * before)
        << "modified-surface residual before=" << before << " after=" << after;
    EXPECT_LE((step - midpoint.R).norm(),
              dimer.transition_param.max_step_length * (1.0 + 1.0e-9));

    // Outside the trust radius the step lies on it.
    dimer.transition_param.max_step_length = 0.005;
    dimer.estimateLowestModeAndCurvatureFromGP(midpoint.R, &axis);
    dimer.translateDimer(midpoint, mode, midpoint, curvature, history, step);
    EXPECT_NEAR((step - midpoint.R).norm(), 0.005, 1.0e-8);

    // A surrogate with every pair stretch unstable has two transverse
    // negative modes; the step has no component along either.
    const PairSpringSurface unstable(reference, {-0.05, -0.05, -0.05});
    setObservedDataAndFitGPR(unstable.stencilTraining(reference));
    dimer.transition_param.max_step_length = 0.2;
    midpoint.R = reference + 0.02 * axis + 0.02 * across;
    dimer.calculateApproximatePotential(midpoint);
    const auto unstable_mode_curvature =
        dimer.estimateLowestModeAndCurvatureFromGP(midpoint.R, &axis);
    const gpr::Coord unstable_mode = unstable_mode_curvature.first;
    const double unstable_curvature = unstable_mode_curvature.second;
    ASSERT_LT(unstable_curvature, 0.0);
    ASSERT_GE(dimer.lastNegativeModeCount(), 2);
    const atmd::AtomicDimer::SurrogateSpectrum spectrum =
        dimer.surrogate_spectrum_;
    dimer.translateDimer(midpoint, unstable_mode, midpoint, unstable_curvature,
                         history, step);
    const Eigen::VectorXd displacement = (step - midpoint.R).row(0).transpose();
    ASSERT_GT(displacement.norm(), 0.0);
    for (Eigen::Index k = 0; k < spectrum.curvatures.size(); ++k) {
        if (k == spectrum.mode_index || spectrum.curvatures(k) > 0.0) continue;
        EXPECT_LT(std::abs(spectrum.modes.col(k).dot(displacement)),
                  1.0e-9 * displacement.norm())
            << "transverse negative mode " << k;
    }

    // A midpoint displaced along a transverse negative mode carries its
    // residual there: the step requests that direction for measurement.
    // Once the oracle has measured it negative the step descends along it.
    Eigen::Index transverse = -1;
    for (Eigen::Index k = 0; k < spectrum.curvatures.size(); ++k) {
        if (k != spectrum.mode_index && spectrum.curvatures(k) < 0.0) {
            transverse = k;
            break;
        }
    }
    ASSERT_GE(transverse, 0);
    const Eigen::VectorXd transverse_mode = spectrum.modes.col(transverse);
    midpoint.R = reference;
    midpoint.R.row(0) += 0.02 * transverse_mode.transpose();
    dimer.calculateApproximatePotential(midpoint);
    const auto [across_mode, across_curvature] =
        dimer.estimateLowestModeAndCurvatureFromGP(midpoint.R, &axis);
    ASSERT_LT(across_curvature, 0.0);
    dimer.translateDimer(midpoint, across_mode, midpoint, across_curvature,
                         history, step);
    ASSERT_EQ(dimer.pending_flat_direction_.size(), reference.cols());
    const Eigen::VectorXd requested = dimer.pending_flat_direction_;
    dimer.measured_negative_directions_.emplace_back(requested, -0.1);
    dimer.measured_negative_reference_ = midpoint.R;
    dimer.estimateLowestModeAndCurvatureFromGP(midpoint.R, &axis);
    dimer.translateDimer(midpoint, across_mode, midpoint, across_curvature,
                         history, step);
    const Eigen::VectorXd descent = (step - midpoint.R).row(0).transpose();
    EXPECT_TRUE(dimer.last_step_descends_measured_negative_);
    EXPECT_GT(std::abs(requested.dot(descent)), 0.5 * descent.norm());
    EXPECT_EQ(dimer.pending_flat_direction_.size(), 0);
}

void AtomicDimerTest::verifyLocalRestartUsesCurrentCurvature()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.setUseHssvdAnalyticCurvature(false);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.transition_param.max_step_length = 0.2;
    gpr::Coord orientation = gpr::Coord::Zero(1, reference.cols());
    orientation(0, 3) = 1.0;
    orientation(0, 6) = -1.0;
    orientation.normalize();
    dimer.estimateLowestModeAndCurvatureFromGP(
        reference, &orientation,
        atmd::AtomicDimer::SurrogateSpectrumRequest::Spectrum);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);

    gpr::Observation midpoint;
    midpoint.R = reference + 0.02 * orientation;
    midpoint.R(0, 4) += 0.02;
    midpoint.R(0, 7) -= 0.02;
    dimer.calculateApproximatePotential(midpoint);
    ASSERT_GT(midpoint.G.norm(), 0.0);
    gpr::Coord proposed;
    double curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(dimer.restartLocalTranslation(
        midpoint.R, midpoint.G, orientation, proposed, curvature));
    EXPECT_FALSE(dimer.use_hssvd_analytic_curvature_);
    EXPECT_LT(curvature, 0.0);
    EXPECT_EQ((dimer.surrogate_spectrum_.R - midpoint.R).norm(), 0.0);
    EXPECT_LE((proposed - midpoint.R).norm(),
              dimer.transition_param.max_step_length * (1.0 + 1.0e-9));
    const auto hessian = dimer.getGPRModel()->prepareMeanHessian(midpoint.R);
    Eigen::VectorXd action;
    ASSERT_TRUE(hessian &&
                hessian((proposed - midpoint.R).row(0).transpose(), action));
    EXPECT_LT(midpoint.G.row(0).dot(action), 0.0);
    gpr::Observation after;
    after.R = proposed;
    dimer.calculateApproximatePotential(after);
    EXPECT_LT(after.G.norm(), 0.3 * midpoint.G.norm());
    EXPECT_EQ(dimer.getTotalForceCalls(), 0u);
}

TEST_F(AtomicDimerTest, LocalRestartUsesCurrentCurvatureWithoutOracleCalls)
{
    verifyLocalRestartUsesCurrentCurvature();
}

// The fitted kernel of a handoff is retained while measured rows lie within
// the posterior force uncertainty; a row the posterior cannot explain
// requests the hyperparameter fit.
void AtomicDimerTest::verifyFittedKernelRetainedUntilContradiction()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    // The rows and their fitted kernel arrive together, as from a band
    // archive.
    dimer.getGPRModel()->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.stop_citeria_dimer.force = 0.0514221;
    const double magnitude =
        dimer.getGPRModel()->getSexpAtCovarianceFunction().getMagnSigma2();
    const Eigen::MatrixXd lengths =
        dimer.getGPRModel()->getSexpAtCovarianceFunction().getLengthScaleRef();
    gpr::Coord axis = gpr::Coord::Zero(1, reference.cols());
    axis(0, 3) = 1.0;
    axis(0, 6) = -1.0;
    axis.normalize();

    // A training geometry re-measured on the same surface.
    gpr::Observation consistent;
    consistent.R = training.R.row(1);
    consistent.E = training.E.row(1);
    consistent.G = training.G.row(1);
    dimer.all_obs.append(consistent);
    dimer.refit_oracle_batch_.clear();
    dimer.refit_oracle_batch_.append(consistent);
    dimer.markObservedDataChanged();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    dimer.refitGPRModel(false, consistent, axis);
    std::string output =
        recoveryRootLog(testing::internal::GetCapturedStdout() +
                        testing::internal::GetCapturedStderr());
    EXPECT_NE(output.find("retaining the fitted kernel"), std::string::npos)
        << output;
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData()) << output;
    EXPECT_DOUBLE_EQ(
        dimer.getGPRModel()->getSexpAtCovarianceFunction().getMagnSigma2(),
        magnitude)
        << output;
    EXPECT_TRUE(lengths.isApprox(
        dimer.getGPRModel()->getSexpAtCovarianceFunction().getLengthScaleRef()))
        << output;

    // The same geometry with a force the posterior does not predict.
    gpr::Observation contradicting = consistent;
    contradicting.G(0, 3) += 1.0;
    dimer.all_obs.append(contradicting);
    dimer.refit_oracle_batch_.clear();
    dimer.refit_oracle_batch_.append(contradicting);
    dimer.markObservedDataChanged();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    dimer.refitGPRModel(false, contradicting, axis);
    output = recoveryRootLog(testing::internal::GetCapturedStdout() +
                             testing::internal::GetCapturedStderr());
    EXPECT_NE(output.find("refitting hyperparameters"), std::string::npos)
        << output;
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData()) << output;
}

// A soft lowest mode whose curvature times the dimer separation lies below
// the oracle's force resolution gives a rotation angle estimate that never
// reaches the angle tolerance: the residual it divides is measurement
// noise. The measured rotation must stop when a round no longer lowers the
// residual and certify the best measured mode, instead of re-measuring the
// same midpoint until the phase budget.
void AtomicDimerTest::verifyMeasuredRotationStopsAtResolution()
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.max_iter_new_pairs.outer = 12;
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(
            1, 1, -0.002 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = 0.004 * displacement;
        row.G(0, 5) = -0.004 * displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 6);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::size_t measured = 0;
    // Soft, degenerate curvature (-0.008 along any axis in the (x, z)
    // plane) plus a tangential oracle force error. The skew linear error
    // has zero axial component and a constant eigen-residual on the dimer
    // circle: 0.006 times the separation, below the 0.008 curvature signal.
    // The curvature sign is resolved, but no orientation can satisfy the
    // angular tolerance. The stopping rule must use the measured floor.
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        ++measured;
        const double z = r[5] - r[2] - 3.5;
        const double x = r[3] - r[0];
        constexpr double tangential_error = 0.003;
        *energy = -0.002 * z * z - 0.002 * x * x;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = -0.004 * z + tangential_error * x;
        force[5] = -force[2];
        force[0] = -0.004 * x - tangential_error * z;
        force[3] = -force[0];
    });
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const auto result =
        dimer.performGPRIterations(midpoint, orientation, oracle);
    const std::string output =
        recoveryRootLog(testing::internal::GetCapturedStdout() +
                        testing::internal::GetCapturedStderr());
    EXPECT_TRUE(dimer.getConverged()) << output;
    (void)result;
    // The midpoint force is already under the tolerance, so the index is
    // not measured and the rotation is not continued.
    EXPECT_EQ(output.find("resolving the index with the measured mode"),
              std::string::npos)
        << output;
    EXPECT_FALSE(dimer.isMinModeAngleCertified()) << output;
    std::size_t rounds = 0;
    for (std::size_t at = output.find("Measured terminal rotation: curvature");
         at != std::string::npos;
         at = output.find("Measured terminal rotation: curvature", at + 1))
        ++rounds;
    EXPECT_EQ(rounds, 0u) << output;
    EXPECT_EQ(totalRecoveryCalls(measured), 1u) << output;
    EXPECT_EQ(dimer.getTotalForceCalls(), totalRecoveryCalls(measured));
}

void AtomicDimerTest::verifyMeasuredRotationIgnoresEnergyResolution()
{
    initializeRecoveryCommunicator();
    struct Result {
        std::vector<gpr::Coord> orientations;
        std::uint64_t calls = 0;
        bool certified = false;
        double curvature = 0.0;
    };
    const auto solve = [&](bool noisy_energy) {
        atmd::AtomicDimer measured;
        initializeDimerForFirstStepTrustTest(measured);
        measured.transition_param.rotrem_thresh = 0.0;
        measured.project_measured_rotations_ = false;
        measured.stop_citeria_dimer.angle_rotation = 1e-6;
        measured.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
        gpr::Observation midpoint;
        midpoint.R = measured.middle_point_init.R;
        midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
        midpoint.G = gpr::Coord::Zero(1, 6);
        gpr::Coord orientation(1, 6);
        orientation << -0.2, -0.7, -0.5, 0.2, 0.7, 0.5;
        orientation.normalize();
        // The relative coordinates have physical Hessian eigenvalues -4, 1,
        // and 6. Energy errors exceed the rotational work at small steps;
        // every measured force still belongs to the same quadratic surface.
        const auto surface = [&](long n, const double* r, double* force,
                                 double* energy) {
            const double x = r[3] - r[0];
            const double y = r[4] - r[1];
            const double z = r[5] - r[2] - 3.5;
            *energy = -x * x + 0.25 * y * y + 1.5 * z * z;
            if (noisy_energy)
                *energy += 1e5 + 1e-5 * std::sin(1e6 * (x + y + z));
            std::fill(force, force + 3 * n, 0.0);
            force[0] = -2.0 * x;
            force[1] = 0.5 * y;
            force[2] = 3.0 * z;
            force[3] = -force[0];
            force[4] = -force[1];
            force[5] = -force[2];
            // A common translational force error lies outside the allowed
            // rotation space and must not affect the mode certificate.
            force[1] += 100.0 * x;
            force[4] += 100.0 * x;
        };
        std::size_t calls = 0;
        pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                         double* force, double* energy, double*,
                                         const double*) {
            ++calls;
            surface(n, r, force, energy);
        });
        measured.image1.R = midpoint.R + measured.dimer_sep * orientation;
        measured.image1.G.resize(1, 6);
        measured.image1.E.resize(1, 1);
        surface(2, measured.image1.R.data(), measured.image1.G.data(),
                measured.image1.E.data());
        measured.image1.G *= -1.0;
        Result result;
        for (int round = 0; round < 24 && !result.certified; ++round) {
            const auto before = totalRecoveryCalls(calls);
            result.certified =
                measured.refineMeasuredMode(midpoint, orientation, oracle);
            EXPECT_LE(totalRecoveryCalls(calls) - before, 2u);
            result.orientations.push_back(orientation);
            EXPECT_NEAR(orientation.norm(), 1.0, 1e-12);
            EXPECT_NEAR(
                (orientation.leftCols(3) + orientation.rightCols(3)).norm(),
                0.0, 1e-12);
        }
        result.curvature = measured.latest_mode_curvature_;
        result.calls = totalRecoveryCalls(calls);
        EXPECT_EQ(measured.getTotalForceCalls(), result.calls);
        return result;
    };
    const Result exact = solve(false), noisy = solve(true);
    EXPECT_TRUE(exact.certified);
    EXPECT_TRUE(noisy.certified);
    EXPECT_NEAR(exact.curvature, -4.0, 1e-8);
    EXPECT_DOUBLE_EQ(noisy.curvature, exact.curvature);
    EXPECT_EQ(noisy.calls, exact.calls);
    ASSERT_EQ(noisy.orientations.size(), exact.orientations.size());
    for (std::size_t i = 0; i < exact.orientations.size(); ++i)
        EXPECT_TRUE(
            (noisy.orientations[i].array() == exact.orientations[i].array())
                .all());
}

void AtomicDimerTest::verifyMeasuredRotationRetainsActions()
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.transition_param.rotrem_thresh = 0.0;
    dimer.project_measured_rotations_ = false;
    dimer.stop_citeria_dimer.angle_rotation = 1e-6;
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    Eigen::Matrix3d modes;
    modes << 1.0, 2.0, 2.0, 2.0, 1.0, -2.0, -2.0, 2.0, -1.0;
    modes /= 3.0;
    std::size_t calls = 0;
    for (int geometry = 0; geometry < 2; ++geometry) {
        gpr::Observation midpoint;
        midpoint.R = dimer.middle_point_init.R;
        midpoint.R(0, 3) += 0.1 * geometry;
        midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
        midpoint.G = gpr::Coord::Zero(1, 6);
        const Eigen::Vector3d eigenvalues =
            geometry == 0 ? Eigen::Vector3d(-2.0, 0.5, 3000.0)
                          : Eigen::Vector3d(3000.0, -3.0, 0.5);
        const Eigen::Matrix3d hessian =
            modes * eigenvalues.asDiagonal() * modes.transpose();
        const auto surface = [&](long n, const double* positions, double* force,
                                 double* energy) {
            Eigen::Vector3d relative;
            for (int axis = 0; axis < 3; ++axis)
                relative(axis) =
                    positions[axis + 3] - positions[axis] -
                    (midpoint.R(0, axis + 3) - midpoint.R(0, axis));
            const Eigen::Vector3d gradient = hessian * relative;
            *energy = 0.5 * relative.dot(gradient);
            std::fill(force, force + 3 * n, 0.0);
            for (int axis = 0; axis < 3; ++axis) {
                force[axis] = gradient(axis);
                force[axis + 3] = -gradient(axis);
            }
        };
        pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                         double* force, double* energy, double*,
                                         const double*) {
            ++calls;
            surface(n, r, force, energy);
        });
        gpr::Coord orientation(1, 6);
        orientation << -0.2, -0.7, -0.5, 0.2, 0.7, 0.5;
        orientation.normalize();
        dimer.image1.R = midpoint.R + dimer.dimer_sep * orientation;
        dimer.image1.G.resize(1, 6);
        dimer.image1.E.resize(1, 1);
        surface(2, dimer.image1.R.data(), dimer.image1.G.data(),
                dimer.image1.E.data());
        dimer.image1.G *= -1.0;
        const auto initial_calls = totalRecoveryCalls(calls);
        const auto initial_training = dimer.all_obs.R.rows();
        bool certified = false;
        // Three coupled quadratic modes span the physical space. Two
        // residual expansions and their measured proposals suffice even
        // when their stiffnesses differ by four orders of magnitude.
        for (int round = 0; round < 2 && !certified; ++round)
            certified = dimer.refineMeasuredMode(midpoint, orientation, oracle);
        EXPECT_TRUE(certified) << "geometry " << geometry;
        EXPECT_LE(totalRecoveryCalls(calls) - initial_calls, 4u);
        EXPECT_EQ(dimer.all_obs.R.rows(), initial_training);
        EXPECT_NEAR(dimer.latest_mode_curvature_, 2.0 * eigenvalues.minCoeff(),
                    1e-7);
        const Eigen::Vector3d relative_mode =
            (orientation.rightCols(3) - orientation.leftCols(3)).transpose();
        EXPECT_NEAR(relative_mode.normalized().dot(modes.col(geometry)),
                    std::copysign(1.0, relative_mode.dot(modes.col(geometry))),
                    1e-10);
        EXPECT_NEAR((orientation.leftCols(3) + orientation.rightCols(3)).norm(),
                    0.0, 1e-12);
        EXPECT_EQ(dimer.getTotalForceCalls(), totalRecoveryCalls(calls));
    }
}

TEST_F(AtomicDimerTest, MeasuredRotationRetainsActionsOnlyAtItsMidpoint)
{
    verifyMeasuredRotationRetainsActions();
}

void AtomicDimerTest::verifyMeasuredRotationSurvivesResidualGrowth()
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer);
    dimer.transition_param.rotrem_thresh = 0.0;
    dimer.project_measured_rotations_ = false;
    dimer.max_iter_new_pairs.outer = 4;
    dimer.stop_citeria_dimer.angle_rotation = 1e-6;
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double z = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1, -z * z);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = 2.0 * z;
        row.G(0, 5) = -2.0 * z;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 6);
    const gpr::Coord fixed = midpoint.R;
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 0) = -1.0 / std::sqrt(2.0);
    orientation(0, 3) = 1.0 / std::sqrt(2.0);
    // The first Ritz expansion lowers the curvature from -0.2 to about
    // -2.02 while increasing the residual from 0.2 to about 3.98. The
    // independent third direction resolves the true lowest mode.
    Eigen::Matrix3d hessian;
    hessian << -0.1, 0.1, 0.0, 0.1, -1.0, 2.0, 0.0, 2.0, -2.0;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> exact(hessian);
    ASSERT_EQ(exact.info(), Eigen::Success);
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        ++calls;
        const Eigen::Vector3d relative(r[3] - r[0], r[4] - r[1],
                                       r[5] - r[2] - 3.5);
        const Eigen::Vector3d gradient = hessian * relative;
        *energy = 0.5 * relative.dot(gradient);
        std::fill(force, force + 3 * n, 0.0);
        for (int axis = 0; axis < 3; ++axis) {
            force[axis] = gradient(axis);
            force[axis + 3] = -gradient(axis);
        }
    });
    dimer.performGPRIterations(midpoint, orientation, oracle);
    EXPECT_TRUE(dimer.getConverged());
    EXPECT_EQ((midpoint.R - fixed).norm(), 0.0);
    EXPECT_EQ(totalRecoveryCalls(calls), 1u);
    EXPECT_EQ(dimer.getTotalForceCalls(), totalRecoveryCalls(calls));
}

TEST_F(AtomicDimerTest, MeasuredRotationContinuesThroughRisingRitzResidual)
{
    verifyMeasuredRotationSurvivesResidualGrowth();
}

void AtomicDimerTest::verifyTerminalIndexSuppliesMeasuredMode(
    bool retain_certified)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.transition_param.rotrem_thresh = 0.0;
    dimer.stop_citeria_dimer.angle_rotation = 1e-6;
    dimer.stop_citeria_dimer.force = 0.0514221;
    dimer.max_iter_new_pairs.outer = 1;
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    ASSERT_EQ(physical.cols(), 3);
    Eigen::Matrix3d rotation;
    rotation << 1.0, 2.0, 2.0, 2.0, 1.0, -2.0, -2.0, 2.0, -1.0;
    rotation /= 3.0;
    const Eigen::MatrixXd modes = physical * rotation;
    const Eigen::Vector3d eigenvalues(-4.0, 1.0, 60.0);
    Eigen::MatrixXd hessian =
        modes * eigenvalues.asDiagonal() * modes.transpose();
    Eigen::VectorXd expected_mode = modes.col(0);
    if (retain_certified) {
        // Match the oracle's unstable direction to the surrogate proposal.
        // The measured pair then certifies rotation before the index stencil.
        dimer.max_iter_relax_rot.inner = 0;
        expected_mode =
            dimer.estimateLowestModeFromGP(reference).row(0).transpose();
        hessian = 60.0 * physical * physical.transpose() -
                  64.0 * expected_mode * expected_mode.transpose();
    }
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd delta =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
            reference.row(0).transpose();
        const Eigen::VectorXd gradient = hessian * delta;
        *energy = 0.5 * delta.dot(gradient);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -gradient;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    gpr::Coord orientation = physical.col(0).transpose();
    dimer.performGPRIterations(midpoint, orientation, oracle);
    EXPECT_TRUE(dimer.getConverged());
    EXPECT_FALSE(dimer.isMinModeAngleCertified());
    EXPECT_EQ(midpoint.R, reference);
    EXPECT_EQ(totalRecoveryCalls(calls), 1u);
    EXPECT_EQ(dimer.getTotalForceCalls(), totalRecoveryCalls(calls));
    EXPECT_EQ(dimer.measured_rotation_rounds_, 0u);
    (void)retain_certified;
    (void)expected_mode;
    (void)eigenvalues;
}

TEST_F(AtomicDimerTest, TerminalIndexSuppliesIndependentlyMeasuredLowestMode)
{
    verifyTerminalIndexSuppliesMeasuredMode();
}

TEST_F(AtomicDimerTest, TerminalIndexRetainsTheMeasuredCertifiedDirection)
{
    verifyTerminalIndexSuppliesMeasuredMode(true);
}

TEST(PhysicalCurvatureActionTest, TransportsNonstationaryMassConstraints)
{
    for (const bool linear: {false, true}) {
        SCOPED_TRACE(linear);
        gpr::Coord positions(1, 9);
        positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0, linear ? 0.0 : 2.0, 0.0;
        auto config = makeSingleTypeConfig(positions);
        config.atomic_masses.resize(3);
        config.atomic_masses << 12.0, 1.0, 16.0;
        Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(9, 9);
        for (Eigen::Index i = 0; i < 3; ++i) {
            for (Eigen::Index j = i + 1; j < 3; ++j) {
                const Eigen::Matrix3d block =
                    (1.0 + i + 2.0 * j) * Eigen::Matrix3d::Identity();
                hessian.block<3, 3>(3 * i, 3 * i) += block;
                hessian.block<3, 3>(3 * j, 3 * j) += block;
                hessian.block<3, 3>(3 * i, 3 * j) -= block;
                hessian.block<3, 3>(3 * j, 3 * i) -= block;
            }
        }
        const gpr::Coord gradient =
            (hessian * positions.transpose()).transpose();
        const Eigen::MatrixXd measured =
            gpr::optim::physicalCurvatureBasis(positions, config);
        const Eigen::MatrixXd cartesian = gpr::optim::physicalCurvatureBasis(
            positions, config, true, gpr::optim::RigidMotionMetric::Cartesian);
        const Eigen::MatrixXd expected =
            cartesian * cartesian.transpose() * hessian * cartesian;
        const Eigen::MatrixXd actual =
            gpr::optim::transportMeasuredHessianActions(
                positions, gradient, measured, hessian * measured, cartesian);
        ASSERT_EQ(actual.rows(), 9);
        ASSERT_EQ(actual.cols(), cartesian.cols());
        EXPECT_LT((actual - expected).norm(), 1e-10);
        const Eigen::MatrixXd projected_without_rigid_action =
            cartesian * cartesian.transpose() * hessian * measured *
            measured.transpose() * cartesian;
        EXPECT_GT((projected_without_rigid_action - expected).norm(), 0.1);
        EXPECT_EQ(gpr::optim::transportMeasuredHessianActions(
                      positions, gradient, measured.leftCols(1),
                      hessian * measured.leftCols(1), cartesian)
                      .size(),
                  0);
    }
}

TEST(DimerResidualRestartTest, SolvesIndefiniteLinearForceModelAcrossScales)
{
    const Eigen::Matrix3d modes = Eigen::Matrix3d::Identity();
    for (const double scale: {1e-150, 1.0, 1e150}) {
        const Eigen::Vector3d values =
            scale * Eigen::Vector3d(-2.0, -1.0, 100.0);
        const Eigen::Vector3d gradient =
            scale * Eigen::Vector3d(0.01, 0.03, -0.1);
        const Eigen::VectorXd step =
            gpr::optim::spectralResidualStep(values, modes, gradient, 1.0);
        ASSERT_EQ(step.size(), 3);
        EXPECT_LT(((gradient + values.cwiseProduct(step)) / scale).norm(),
                  1e-14);
        const Eigen::VectorXd bounded =
            gpr::optim::spectralResidualStep(values, modes, gradient, 0.001);
        ASSERT_EQ(bounded.size(), 3);
        EXPECT_NEAR(bounded.norm(), 0.001, 1e-14);
        EXPECT_LT(
            (gradient / scale).dot((values / scale).cwiseProduct(bounded)),
            0.0);
        EXPECT_LT(((gradient + values.cwiseProduct(bounded)) / scale).norm(),
                  (gradient / scale).norm());
    }
}

TEST(DimerResidualRestartTest, KeepsTheUnresolvedNullspaceOutOfTheStep)
{
    const Eigen::Vector3d values(-2.0, 0.0, 100.0);
    const Eigen::Matrix3d modes = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d gradient(0.01, 0.03, -0.1);
    const Eigen::VectorXd step =
        gpr::optim::spectralResidualStep(values, modes, gradient, 1.0);
    ASSERT_EQ(step.size(), 3);
    EXPECT_EQ(step(1), 0.0);
    EXPECT_NEAR((gradient + values.cwiseProduct(step)).norm(), 0.03, 1e-14);
    EXPECT_EQ(gpr::optim::spectralResidualStep(
                  values, modes, Eigen::Vector3d(0.0, 1.0, 0.0), 1.0)
                  .size(),
              0);
}

void AtomicDimerTest::verifyIndexStencilSeedsTerminalRotation()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.transition_param.rotrem_thresh = 0.0;
    dimer.stop_citeria_dimer.angle_rotation = 1e-8;
    dimer.stop_citeria_dimer.force = 0.0514221;
    dimer.max_iter_new_pairs.outer = 8;
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    Eigen::Matrix3d local = Eigen::Vector3d(-1.0, 2.0, 30.0).asDiagonal();
    const Eigen::MatrixXd hessian = physical * local * physical.transpose();
    local(0, 1) = 0.001;
    local(1, 0) = -0.001;
    const Eigen::MatrixXd measured = physical * local * physical.transpose();
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd delta =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
            reference.row(0).transpose();
        *energy = 0.5 * delta.dot(hessian * delta);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -measured * delta;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    gpr::Coord orientation = physical.col(0).transpose();
    dimer.performGPRIterations(midpoint, orientation, oracle);
    EXPECT_TRUE(dimer.getConverged());
    EXPECT_FALSE(dimer.isMinModeAngleCertified());
    EXPECT_EQ(dimer.measured_rotation_rounds_, 0u);
    EXPECT_EQ(totalRecoveryCalls(calls), 1u);
    EXPECT_EQ(dimer.getTotalForceCalls(), totalRecoveryCalls(calls));
    EXPECT_EQ(midpoint.R, reference);
}

TEST_F(AtomicDimerTest, CompleteIndexStencilSeedsTerminalRotation)
{
    verifyIndexStencilSeedsTerminalRotation();
}

void AtomicDimerTest::verifyStationaryEnergyBoundHandback()
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer, 0.0514221);
    dimer.max_iter_new_pairs.outer = 8;
    dimer.setMeasuredEnergyCeiling(0.0);
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double z = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1, 1.0 - z * z);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = 2.0 * z;
        row.G(0, 5) = -2.0 * z;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    gpr::Observation midpoint;
    midpoint.R = dimer.middle_point_init.R;
    midpoint.E = gpr::FieldMatrixd::Constant(1, 1, 1.0);
    midpoint.G = gpr::Coord::Zero(1, 6);
    const gpr::Coord reference = midpoint.R;
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const double z = positions[5] - positions[2] - 3.5;
        *energy = 1.0 - z * z;
        std::fill(forces, forces + 3 * n, 0.0);
        forces[2] = -2.0 * z;
        forces[5] = 2.0 * z;
    });
    dimer.performGPRIterations(midpoint, orientation, oracle);
    EXPECT_FALSE(dimer.getConverged());
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::MeasuredNonDescent);
    EXPECT_EQ(dimer.phase_history_.size(), 1u);
    EXPECT_EQ(midpoint.R, reference);
    EXPECT_DOUBLE_EQ(midpoint.E(0, 0), 1.0);
    EXPECT_LE(totalRecoveryCalls(calls), 1u);
    EXPECT_EQ(dimer.getTotalForceCalls(), totalRecoveryCalls(calls));
}

TEST_F(AtomicDimerTest, StationaryEnergyBoundFailureReturnsWithoutRepeatedFits)
{
    verifyStationaryEnergyBoundHandback();
}

// A handed-over archive spans a whole path; the hyperparameter subset of a
// seeded search is drawn from the rows within the search's own footprint,
// not from the path's ends.
void AtomicDimerTest::verifyHyperparameterPoolFollowsTheFootprint()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    // Seed rows: the stencil around a geometry stretched by half, far from
    // the search in pair distances, plus three rows at the search itself.
    gpr::Observation seed = surface.stencilTraining(1.5 * reference);
    const Eigen::Index far_rows = seed.R.rows();
    for (double step: {-0.01, 0.0, 0.01}) {
        gpr::Observation row;
        row.R = reference;
        row.R(0, 3) += step;
        const auto [energy, gradient] = surface(row.R.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        seed.append(row);
    }
    setObservedDataAndFitGPR(seed);
    dimer.getGPRModel()->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.N_obs_init = seed.R.rows();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.stop_citeria_dimer.force = 0.0514221;
    gpr::Coord axis = gpr::Coord::Zero(1, reference.cols());
    axis(0, 3) = 1.0;
    axis(0, 6) = -1.0;
    axis.normalize();
    // Two rows measured by the search, one of which contradicts the
    // posterior so that the hyperparameters are refit.
    gpr::Observation measured;
    for (double step: {0.02, -0.02}) {
        gpr::Observation row;
        row.R = reference;
        row.R(0, 4) += step;
        const auto [energy, gradient] = surface(row.R.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        row.G(0, 3) += 1.0;
        measured.append(row);
    }
    dimer.all_obs.append(measured);
    dimer.refit_oracle_batch_ = measured;
    dimer.markObservedDataChanged();
    gpr::Observation witness;
    witness.R = measured.R.row(0);
    witness.G = measured.G.row(0);
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    dimer.refitGPRModel(false, witness, axis);
    const std::string output =
        recoveryRootLog(testing::internal::GetCapturedStdout() +
                        testing::internal::GetCapturedStderr());
    EXPECT_NE(output.find("refitting hyperparameters"), std::string::npos)
        << output;
    const std::string expected =
        "Hyperparameter subset pool: 5 of " +
        std::to_string(far_rows + 3 + measured.R.rows()) + " rows";
    EXPECT_NE(output.find(expected), std::string::npos) << output;
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData()) << output;
}

// Rows appended to a fitted, factorized posterior condition it without a
// dense rebuild; the conditioned posterior reproduces the appended forces.
void AtomicDimerTest::verifyFixedThetaRefreshConditionsWithoutRebuild()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.getGPRModel()->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    const auto rebuilds = dimer.getGPRModel()->fullDataRebuildsForTesting();
    gpr::Observation appended;
    for (double step: {0.03, -0.03}) {
        gpr::Observation row;
        row.R = reference;
        row.R(0, 5) += step;
        const auto [energy, gradient] = surface(row.R.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        appended.append(row);
    }
    dimer.all_obs.append(appended);
    dimer.markObservedDataChanged();
    dimer.refreshGPRModelFixedTheta();
    EXPECT_EQ(dimer.getGPRModel()->fullDataRebuildsForTesting(), rebuilds);
    EXPECT_TRUE(dimer.getGPRModel()->hasActivePosterior());
    gpr::Observation predicted;
    predicted.R = appended.R.row(0);
    dimer.calculateApproximatePotential(predicted);
    ASSERT_EQ(predicted.G.cols(), appended.G.cols());
    EXPECT_LT((predicted.G.row(0) - appended.G.row(0)).norm(), 1.0e-3)
        << predicted.G.row(0) << "\n"
        << appended.G.row(0);
}

void AtomicDimerTest::verifyFixedThetaRefreshUpdatesVarianceFootprint()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(false);
    model->setDisableOutputNormalization(true);
    gpr::Observation seed = surface.stencilTraining(1.5 * reference);
    const auto measured = [&](const gpr::Coord& position) {
        gpr::Observation row;
        row.R = position;
        const auto [energy, gradient] = surface(position.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        return row;
    };
    const int near_seed = static_cast<int>(seed.R.rows());
    seed.append(measured(reference));
    setObservedDataAndFitGPR(seed);
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.N_obs_init = seed.R.rows();
    dimer.hyperparameter_pool_reference_ = reference;
    model->setVarianceSubsetFootprint(true);
    model->setVarianceSubsetConfigurationIds({near_seed});

    // This measured geometry expands the search radius to contain every
    // seed. Its uncertainty must therefore match conditioning on all rows.
    dimer.all_obs.append(measured(2.0 * reference));
    dimer.markObservedDataChanged();
    dimer.refreshGPRModelFixedTheta();
    const gpr::Coord query = seed.R.topRows(1);
    Eigen::MatrixXd actual, expected;
    model->calculateObservationPosteriorCovariance(query, actual, false);
    model->setVarianceSubsetConfigurationIds({});
    model->setVarianceSubsetConfigurations(0);
    model->updateModelWithFullData(dimer.all_obs);
    model->calculateObservationPosteriorCovariance(query, expected, false);
    EXPECT_LT((actual - expected).norm(),
              1e-10 * std::max(1.0, expected.norm()));
}

void AtomicDimerTest::verifyFixedThetaRefreshPreservesVarianceSupport()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    const auto measured = [&](const gpr::Coord& position) {
        gpr::Observation row;
        row.R = position;
        const auto [energy, gradient] = surface(position.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        return row;
    };
    for (const bool subset: {false, true}) {
        SCOPED_TRACE(subset);
        initializeTriatomicDimerForHssvdTest(dimer, reference);
        auto* model = dimer.getGPRModel();
        model->setHssvdBackend(false);
        model->setDisableOutputNormalization(true);
        model->setVarianceSubsetConfigurationIds({});
        gpr::Observation seed = surface.stencilTraining(1.5 * reference);
        const int near_seed = static_cast<int>(seed.R.rows());
        seed.append(measured(reference));
        setObservedDataAndFitGPR(seed);
        model->markHyperparametersFitted();
        dimer.preserveSeedKernel();
        dimer.N_obs_init = seed.R.rows();
        dimer.hyperparameter_pool_reference_ = reference;
        model->setVarianceSubsetFootprint(true);
        if (subset) model->setVarianceSubsetConfigurationIds({0, near_seed});
        const gpr::Coord query = seed.R.topRows(1);
        Eigen::MatrixXd before, after;
        model->calculateObservationPosteriorCovariance(query, before, false);
        gpr::Coord nearby = reference;
        nearby(0, 5) += 0.001;
        dimer.all_obs.append(measured(nearby));
        dimer.markObservedDataChanged();
        dimer.refreshGPRModelFixedTheta();
        model->calculateObservationPosteriorCovariance(query, after, false);
        const Eigen::MatrixXd reduction = before - after;
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
            reduction);
        ASSERT_EQ(spectrum.info(), Eigen::Success);
        EXPECT_GE(spectrum.eigenvalues().minCoeff(),
                  -1e-10 * std::max(1.0, before.norm()));
    }
}

void AtomicDimerTest::verifyRefitChecksCurrentPosterior(
    bool curvature_contradiction)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(true);
    model->setDisableOutputNormalization(true);
    model->setActivePosteriorRefits(false);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.profile_phase_timing_ = true;
    dimer.stop_citeria_dimer.force = 0.0514221;

    gpr::Observation consistent;
    consistent.R = reference;
    consistent.R(0, 5) += 0.1;
    if (!curvature_contradiction) {
        gpr::Observation base = consistent;
        model->calculatePotentialDispatched(base);
        gpr::Observation variance = consistent;
        model->calculateVarianceDispatched(variance);
        const auto [energy, gradient] =
            surface(consistent.R.row(0).transpose());
        gpr::Observation acquired = consistent;
        acquired.E = gpr::FieldMatrixd::Constant(1, 1, 1000.0 * energy);
        acquired.G = 1000.0 * gradient.transpose();
        dimer.all_obs.append(acquired);
        dimer.refreshGPRModelFixedTheta();
        ASSERT_TRUE(model->hasActivePosterior());
        model->calculatePotentialDispatched(consistent);
        ASSERT_GT((consistent.G - base.G).norm(),
                  std::sqrt(variance.G.cwiseMax(0.0).sum()));
    } else {
        model->calculatePotentialDispatched(consistent);
    }
    using Verdict = gpr::GaussianProcessRegression::MeasuredRowVerdict;
    ASSERT_EQ(model->measuredRowsAgreeWithPosterior(
                  consistent, dimer.convergence_force_norm),
              Verdict::Consistent);
    {
        // A row contradicts the posterior only when the evidence it can
        // add exceeds one nat, (e/sd)^2/2 - 1/2: 1.5 spreads is 0.625 nats
        // and stays consistent, 2 spreads is 1.5 nats and contradicts.
        double sd = 0.0, err = 0.0;
        ASSERT_EQ(model->measuredRowsAgreeWithPosterior(
                      consistent, dimer.convergence_force_norm, &err, &sd),
                  Verdict::Consistent);
        ASSERT_GT(sd, 0.0);
        gpr::Observation predicted = consistent;
        model->calculatePotentialDispatched(predicted);
        const auto perturbed = [&](double spreads) {
            gpr::Observation row = predicted;
            row.G(0, 0) += spreads * sd;
            return row;
        };
        EXPECT_EQ(model->measuredRowsAgreeWithPosterior(
                      perturbed(1.5), dimer.convergence_force_norm),
                  Verdict::Consistent);
        EXPECT_EQ(model->measuredRowsAgreeWithPosterior(
                      perturbed(2.0), dimer.convergence_force_norm),
                  Verdict::Contradicted);
    }
    dimer.all_obs.append(consistent);
    dimer.refit_oracle_batch_ = consistent;
    dimer.markObservedDataChanged();
    dimer.curvature_requires_full_refit_ = curvature_contradiction;
    const auto fits = dimer.gp_optimize_calls_;
    const gpr::Coord axis = gpr::Coord::Zero(1, reference.cols());
    dimer.refitGPRModel(false, consistent, axis);
    EXPECT_EQ(dimer.gp_optimize_calls_,
              fits + (curvature_contradiction ? 1 : 0));
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
    EXPECT_FALSE(dimer.curvature_requires_full_refit_);
}

gpr::Observation AtomicDimerTest::prepareFittedPosteriorWithMeasuredRow(
    double& spread)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(true);
    model->setDisableOutputNormalization(true);
    model->setActivePosteriorRefits(false);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.profile_phase_timing_ = true;
    dimer.stop_citeria_dimer.force = 0.0514221;
    gpr::Observation consistent;
    consistent.R = reference;
    consistent.R(0, 5) += 0.1;
    const auto [energy, gradient] = surface(consistent.R.row(0).transpose());
    gpr::Observation acquired = consistent;
    acquired.E = gpr::FieldMatrixd::Constant(1, 1, 1000.0 * energy);
    acquired.G = 1000.0 * gradient.transpose();
    dimer.all_obs.append(acquired);
    dimer.refreshGPRModelFixedTheta();
    model->calculatePotentialDispatched(consistent);
    double error = 0.0;
    spread = 0.0;
    using Verdict = gpr::GaussianProcessRegression::MeasuredRowVerdict;
    EXPECT_EQ(model->measuredRowsAgreeWithPosterior(
                  consistent, dimer.convergence_force_norm, &error, &spread),
              Verdict::Consistent);
    EXPECT_GT(spread, 0.0);
    return consistent;
}

namespace {
// Every rank must reach the same evidence to the bit; the verdict is a
// decision the search path follows.
void expectEvidenceAgreesOnEveryRank(double evidence)
{
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (!mpi_up) return;
    double lowest = evidence, highest = evidence;
    MPI_Allreduce(MPI_IN_PLACE, &lowest, 1, MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &highest, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    EXPECT_EQ(lowest, highest);
    EXPECT_EQ(lowest, evidence);
#else
    (void)evidence;
#endif
}
}  // namespace

void AtomicDimerTest::verifyRefitVerdictUsesTrialCalibration()
{
    double spread = 0.0;
    const gpr::Observation consistent =
        prepareFittedPosteriorWithMeasuredRow(spread);
    auto* model = dimer.getGPRModel();
    using Verdict = gpr::GaussianProcessRegression::MeasuredRowVerdict;
    gpr::Observation predicted = consistent;
    model->calculatePotentialDispatched(predicted);
    const auto perturbed = [&](double spreads) {
        gpr::Observation row = predicted;
        row.G(0, 0) += spreads * spread;
        return row;
    };
    // Two spreads is 1.5 nats against the raw posterior; under a variance
    // calibration of four the same row sits at one spread and adds no
    // evidence, while four spreads is still 1.5 nats.
    double evidence = 0.0;
    EXPECT_EQ(model->measuredRowsAgreeWithPosterior(
                  perturbed(2.0), dimer.convergence_force_norm, nullptr,
                  nullptr, &evidence),
              Verdict::Contradicted);
    expectEvidenceAgreesOnEveryRank(evidence);
    EXPECT_EQ(model->measuredRowsAgreeWithPosterior(
                  perturbed(2.0), dimer.convergence_force_norm, nullptr,
                  nullptr, &evidence, 4.0),
              Verdict::Consistent);
    // One spread up to the rounding of the scaled spread: (r^2 - 1)/2
    // with r = 1 + O(eps) is O(1e-14) nats, no evidence at the one-nat scale.
    EXPECT_LT(evidence, 1e-9);
    EXPECT_EQ(model->measuredRowsAgreeWithPosterior(
                  perturbed(4.0), dimer.convergence_force_norm, nullptr,
                  nullptr, &evidence, 4.0),
              Verdict::Contradicted);
    expectEvidenceAgreesOnEveryRank(evidence);
    // The dimer passes the calibration its last trial measured: the same
    // row refits without it and conditions the fitted kernel with it.
    const gpr::Coord axis = gpr::Coord::Zero(1, consistent.R.cols());
    dimer.trial_variance_calibration_ = 4.0;
    dimer.all_obs.append(perturbed(2.0));
    dimer.refit_oracle_batch_ = perturbed(2.0);
    dimer.markObservedDataChanged();
    const auto fits = dimer.gp_optimize_calls_;
    dimer.refitGPRModel(false, consistent, axis);
    EXPECT_EQ(dimer.gp_optimize_calls_, fits);
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
}

void AtomicDimerTest::verifyRefitGuardConditionsAfterFutileFit()
{
    double spread = 0.0;
    const gpr::Observation consistent =
        prepareFittedPosteriorWithMeasuredRow(spread);
    auto* model = dimer.getGPRModel();
    // A row at the measured geometry displaced from the current prediction
    // by a number of current spreads, so its evidence is (k^2 - 1)/2 nats
    // whatever the posterior has been conditioned on since.
    const auto perturbed = [&](double spreads) {
        gpr::Observation row = consistent;
        model->calculatePotentialDispatched(row);
        double error = 0.0, current_spread = 0.0;
        model->measuredRowsAgreeWithPosterior(row, dimer.convergence_force_norm,
                                              &error, &current_spread);
        row.G(0, 0) += spreads * current_spread;
        return row;
    };
    const gpr::Coord axis = gpr::Coord::Zero(1, consistent.R.cols());
    // Every contradiction fits (no stationarity skip), and the fit's
    // tolerances are so wide that it stops where it starts: the shift it
    // reports is within its own step tolerance, which is what the guard
    // detects.
    model->setObjectiveStationaritySkipAuto(false);
    model->setObjectiveStationaritySkipThreshold(0.0);
    model->setFitTolerancesForTesting(1e6, 1e6);
    const auto refit_with = [&](double spreads) {
        const auto fits = dimer.gp_optimize_calls_;
        const gpr::Observation row = perturbed(spreads);
        dimer.all_obs.append(row);
        dimer.refit_oracle_batch_ = row;
        dimer.markObservedDataChanged();
        dimer.refitGPRModel(false, consistent, axis);
        EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
        return dimer.gp_optimize_calls_ - fits;
    };
    // A contradiction of 1.5 nats fits once and arms the guard.
    EXPECT_EQ(refit_with(2.0), 1);
    EXPECT_TRUE(std::isfinite(dimer.futile_refit_evidence_nats_));
    expectEvidenceAgreesOnEveryRank(dimer.futile_refit_evidence_nats_);
    // The same contradiction again conditions the kernel without a fit.
    EXPECT_EQ(refit_with(2.0), 0);
    EXPECT_TRUE(std::isfinite(dimer.futile_refit_evidence_nats_));
    // Four spreads is 7.5 nats, beyond twice the guarded evidence: a fit
    // that arms the guard at 7.5 nats.
    EXPECT_EQ(refit_with(4.0), 1);
    EXPECT_TRUE(std::isfinite(dimer.futile_refit_evidence_nats_));
    // A fit that moves the hyperparameters beyond its step tolerance
    // clears the guard.
    model->setFitTolerancesForTesting(1e-9, 1e-9);
    const Eigen::VectorXd theta_before = model->fittedKernelParameters();
    EXPECT_EQ(refit_with(8.0), 1);
    const Eigen::VectorXd theta_after = model->fittedKernelParameters();
    ASSERT_EQ(theta_after.size(), theta_before.size());
    EXPECT_GT((theta_after - theta_before).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_FALSE(std::isfinite(dimer.futile_refit_evidence_nats_));
}

TEST_F(AtomicDimerTest, RefitVerdictUsesTrialCalibrationOnEveryRank)
{
    verifyRefitVerdictUsesTrialCalibration();
}

TEST_F(AtomicDimerTest, RefitGuardConditionsAfterFutileFitOnEveryRank)
{
    verifyRefitGuardConditionsAfterFutileFit();
}

void AtomicDimerTest::verifyRefitGuardTracksLikelihoodNoise()
{
    double spread = 0.0;
    prepareFittedPosteriorWithMeasuredRow(spread);
    auto* model = dimer.getGPRModel();
    const Eigen::VectorXd theta_before = model->fittedKernelParameters();
    const double noise_before = model->likelihoodNoiseVariance();
    ASSERT_TRUE(std::isfinite(noise_before));
    ASSERT_GE(noise_before, 0.0);
    dimer.pending_contradiction_evidence_nats_ = 1.5;
    dimer.recordContradictionRefitOutcome(theta_before, noise_before);
    ASSERT_TRUE(dimer.contradictionRefitWouldBeFutile(1.5));

    const double noise_after = noise_before + std::max(noise_before, 1e-4);
    model->setLikelihoodNoiseVariance(noise_after, dimer.all_obs);
    ASSERT_EQ(model->likelihoodNoiseVariance(), noise_after);
    ASSERT_TRUE(
        (model->fittedKernelParameters().array() == theta_before.array())
            .all());
    // A noise change outside the fit also invalidates the retained verdict.
    EXPECT_FALSE(dimer.contradictionRefitWouldBeFutile(1.5));
    dimer.pending_contradiction_evidence_nats_ = 1.5;
    dimer.recordContradictionRefitOutcome(theta_before, noise_before);
    EXPECT_FALSE(std::isfinite(dimer.futile_refit_evidence_nats_));
    EXPECT_FALSE(dimer.contradictionRefitWouldBeFutile(1.5));

    // Unchanged noise still allows a futile fit to be recognized.
    dimer.pending_contradiction_evidence_nats_ = 1.5;
    dimer.recordContradictionRefitOutcome(theta_before, noise_after);
    EXPECT_TRUE(dimer.contradictionRefitWouldBeFutile(1.5));
    EXPECT_FALSE(dimer.contradictionRefitWouldBeFutile(3.1));
}

TEST_F(AtomicDimerTest, RefitGuardTracksLikelihoodNoiseOnEveryRank)
{
    verifyRefitGuardTracksLikelihoodNoise();
}

TEST_F(AtomicDimerTest, RefitConsistencyUsesTheActivePosterior)
{
    verifyRefitChecksCurrentPosterior(false);
}

TEST_F(AtomicDimerTest, CurvatureContradictionOverridesConsistentForces)
{
    verifyRefitChecksCurrentPosterior(true);
}

void AtomicDimerTest::verifySoftSecondModeRefinement(bool missing_measurement,
                                                     double max_step,
                                                     double quartic)
{
    // A saddle ridge with a flat second negative mode. Along the unit
    // directions v and w of the vibrational space the energy is
    // -a t^2 / 2 + b s - eps s^2 / 2 + q s^4 / 4 (t = v . d, s = w . d), and
    // the rest is a stiff well. At d = 0 the force along w is b = 1e-4, far
    // inside the dimer's force tolerance, and the curvature -eps lies inside
    // a stencil resolution; the index-one saddle is at t = 0 and the root of
    // b - eps s + q s^3 near s = -sqrt(eps / q), where the curvature
    // along w is positive. The measured refinement from the stencil Hessian
    // at d = 0 must reach it.
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.max_iter_new_pairs.setZero();
    dimer.transition_param.max_step_length = max_step;
    dimer.stop_citeria_dimer.force = 1e-5;
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Ones();
    const Eigen::Index dof = reference.cols();
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    ASSERT_EQ(physical.cols(), 3);
    const Eigen::VectorXd v = physical.col(0).normalized();
    const Eigen::VectorXd w = physical.col(1).normalized();
    const Eigen::VectorXd u = physical.col(2).normalized();
    constexpr double a = 1.0, eps = 0.02, b = 1e-4, stiff = 2.0;
    const double q = quartic;
    std::size_t calls = 0;
    std::size_t origin_calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const Eigen::VectorXd d = x - reference.row(0).transpose();
        if (d.isZero(0.0)) ++origin_calls;
        const double t = v.dot(d);
        const double s = w.dot(d);
        const double r = u.dot(d);
        *energy = -0.5 * a * t * t + b * s - 0.5 * eps * s * s +
                  0.25 * q * s * s * s * s + 0.5 * stiff * r * r;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -(-a * t * v + (b - eps * s + q * s * s * s) * w + stiff * r * u);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, dof);
    midpoint.G.row(0) = b * w.transpose();
    dimer.middle_point_final = midpoint;
    if (missing_measurement) dimer.middle_point_final.E.resize(0, 0);
    const Eigen::MatrixXd hessian = -a * v * v.transpose() -
                                    eps * w * w.transpose() +
                                    stiff * u * u.transpose();
    const auto rows = dimer.all_obs.R.rows();

    ASSERT_TRUE(dimer.refineSaddleFromMeasuredHessian(hessian, oracle));

    const gpr::Observation point = dimer.middle_point_init;
    ASSERT_EQ(point.R.rows(), 1);
    const Eigen::VectorXd d = (point.R.row(0) - reference.row(0)).transpose();
    double minimum = -std::sqrt(eps / q);
    for (int k = 0; k < 20; ++k)
        minimum -= (b - eps * minimum + q * minimum * minimum * minimum) /
                   (-eps + 3.0 * q * minimum * minimum);
    EXPECT_NEAR(w.dot(d), minimum, 1e-3);
    EXPECT_NEAR(v.dot(d), 0.0, 1e-3);
    EXPECT_GT(-eps + 3.0 * q * w.dot(d) * w.dot(d), 0.0)
        << "the end point is an index-one saddle";
    EXPECT_LT(point.E(0, 0), 0.0);
    // Only the end point becomes a training row.
    EXPECT_EQ(dimer.all_obs.R.rows(), rows + 1);
    // The next execute starts along the climbing mode.
    ASSERT_EQ(dimer.orient_init.cols(), dof);
    const Eigen::MatrixXd final_basis =
        gpr::optim::physicalCurvatureBasis(point.R, dimer.atoms_config);
    const Eigen::MatrixXd final_hessian =
        -a * v * v.transpose() +
        (-eps + 3.0 * q * w.dot(d) * w.dot(d)) * w * w.transpose() +
        stiff * u * u.transpose();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> final_spectrum(
        final_basis.transpose() * final_hessian * final_basis);
    ASSERT_EQ(final_spectrum.info(), Eigen::Success);
    EXPECT_LT(final_spectrum.eigenvalues()(0), 0.0);
    EXPECT_GT(final_spectrum.eigenvalues()(1), 0.0);
    const Eigen::VectorXd final_mode =
        final_basis * final_spectrum.eigenvectors().col(0);
    EXPECT_GT(std::abs(dimer.orient_init.row(0).dot(final_mode.transpose())),
              0.99);
    EXPECT_LE(dimer.forceNormForConvergence(point.R.row(0), point.G.row(0)),
              dimer.stop_citeria_dimer.force);
    EXPECT_EQ(totalRecoveryCalls(origin_calls), missing_measurement ? 1u : 0u);
    // At most 4 * 3N steps and one measurement for a missing starting row.
    EXPECT_LE(calls, static_cast<std::size_t>(4 * dof + 1));
}

TEST_F(AtomicDimerTest, SoftSecondModeRefinementReachesTheIndexOneSaddle)
{
    verifySoftSecondModeRefinement();
}

void AtomicDimerTest::verifyIndexZeroRefinementClimbs(double gradient,
                                                      double tolerance,
                                                      double mass)
{
    // A minimum-like midpoint: along the unit vibrational direction v the
    // energy is g t + k t^2 / 2 - q t^4 / 4 (t = v . d), the rest a stiff
    // well. At d = 0 every curvature is positive and the force along v is g,
    // far inside the tolerance. The index-one saddle is the root of
    // g + k t - q t^3 near t = sqrt(k / q), uphill along v. The measured
    // refinement from the index-zero Hessian at d = 0 must climb to it,
    // including when g^2 is below k^2 times the rounding unit. Leaving a
    // minimum raises the force, which the refinement admits up to three
    // times the tolerance, so the tolerance keeps its production ratio to
    // the curvature (0.05 eV/A against curvatures of order one).
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.max_iter_new_pairs.setZero();
    dimer.transition_param.max_step_length = 0.1;
    dimer.stop_citeria_dimer.force = tolerance;
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Constant(mass);
    const Eigen::Index dof = reference.cols();
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    ASSERT_EQ(physical.cols(), 3);
    const Eigen::VectorXd v = physical.col(0).normalized();
    const Eigen::VectorXd w = physical.col(1).normalized();
    const Eigen::VectorXd u = physical.col(2).normalized();
    constexpr double k = 0.5, q = 2.0, stiff = 2.0;
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const Eigen::VectorXd d = x - reference.row(0).transpose();
        const double t = v.dot(d);
        const double s = w.dot(d);
        const double r = u.dot(d);
        *energy = gradient * t + 0.5 * k * t * t - 0.25 * q * t * t * t * t +
                  0.5 * stiff * (s * s + r * r);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -((gradient + k * t - q * t * t * t) * v + stiff * s * w +
              stiff * r * u);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, dof);
    midpoint.G.row(0) = gradient * v.transpose();
    dimer.middle_point_final = midpoint;
    const Eigen::MatrixXd hessian = k * v * v.transpose() +
                                    stiff * w * w.transpose() +
                                    stiff * u * u.transpose();

    ASSERT_TRUE(dimer.refineSaddleFromMeasuredHessian(hessian, oracle));

    const gpr::Observation point = dimer.middle_point_init;
    ASSERT_EQ(point.R.rows(), 1);
    const Eigen::VectorXd d = (point.R.row(0) - reference.row(0)).transpose();
    double saddle = std::sqrt(k / q);
    for (int i = 0; i < 20; ++i)
        saddle -= (gradient + k * saddle - q * saddle * saddle * saddle) /
                  (k - 3.0 * q * saddle * saddle);
    // The curvature at the saddle is k - 3 q t^2 = -1, so a force inside the
    // tolerance places the end point within the tolerance of the saddle.
    // A zero slope makes the two maxima the same saddle. The search may
    // approach either one.
    if (gradient == 0.0)
        EXPECT_NEAR(std::abs(v.dot(d)), std::abs(saddle), tolerance + 1e-3);
    else
        EXPECT_NEAR(v.dot(d), saddle, tolerance + 1e-3);
    EXPECT_NEAR(w.dot(d), 0.0, tolerance + 1e-3);
    EXPECT_NEAR(u.dot(d), 0.0, tolerance + 1e-3);
    EXPECT_LT(k - 3.0 * q * v.dot(d) * v.dot(d), 0.0)
        << "the end point is past the inflection, on the saddle side";
    EXPECT_LE(dimer.forceNormForConvergence(point.R.row(0), point.G.row(0)),
              dimer.stop_citeria_dimer.force);
    EXPECT_LE(calls, static_cast<std::size_t>(4 * dof));
}

void AtomicDimerTest::verifyRefinementAbandonsALinearDescent(
    double slope, double floor, std::size_t expected_calls, double max_step,
    bool complete_stencil)
{
    // A ridge along v with a soft negative second mode w that slopes
    // downhill: E = -a t^2 / 2 + slope s - eps s^2 / 2 + stiff r^2 / 2. The
    // model is exact, so every step is accepted, no index-one model ever
    // appears, and the walk must stop on the saddle energy floor and leave
    // nothing behind. The surface is written in directions fixed at the
    // reference, so the walk must stay short against the molecule for the
    // rigid-motion projection at each geometry to match it.
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.max_iter_new_pairs.setZero();
    dimer.transition_param.max_step_length = max_step;
    dimer.stop_citeria_dimer.force = 0.025;
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Ones();
    dimer.setSaddleEnergyFloor(floor);
    const Eigen::Index dof = reference.cols();
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    ASSERT_EQ(physical.cols(), 3);
    const Eigen::VectorXd v = physical.col(0).normalized();
    const Eigen::VectorXd w = physical.col(1).normalized();
    const Eigen::VectorXd u = physical.col(2).normalized();
    constexpr double a = 1.0, eps = 0.01, stiff = 2.0;
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const Eigen::VectorXd d = x - reference.row(0).transpose();
        const double t = v.dot(d), s = w.dot(d), r = u.dot(d);
        *energy = -0.5 * a * t * t + slope * s - 0.5 * eps * s * s +
                  0.5 * stiff * r * r;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -(-a * t * v + (slope - eps * s) * w + stiff * r * u);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, dof);
    midpoint.G.row(0) = slope * w.transpose();
    dimer.middle_point_final = midpoint;
    const gpr::Observation start_init = dimer.middle_point_init;
    const Eigen::MatrixXd hessian = -a * v * v.transpose() -
                                    eps * w * w.transpose() +
                                    stiff * u * u.transpose();
    const auto rows = dimer.all_obs.R.rows();

    const bool refined =
        complete_stencil
            ? dimer.refineSaddleFromMeasuredHessian(hessian, oracle, nullptr,
                                                    0.0, true)
            : dimer.refineSaddleFromMeasuredHessian(hessian, oracle);
    EXPECT_FALSE(refined);
    EXPECT_FALSE(dimer.lastRefinementReachedIndexOne());
    EXPECT_EQ(calls, expected_calls);
    // An abandoned walk retains no row and moves no start point.
    EXPECT_EQ(dimer.all_obs.R.rows(), rows);
    EXPECT_EQ(dimer.middle_point_init.R.size(), start_init.R.size());
    if (start_init.R.size() > 0)
        EXPECT_TRUE(
            (dimer.middle_point_init.R.array() == start_init.R.array()).all());
}

// Along the descent the energy is -0.02 x - 0.005 x^2, so the floor at
// -0.02 lies at x = 0.83; the 0.1 steps of the translation limit cross it
// on the ninth.
TEST_F(AtomicDimerTest, RefinementStopsBelowTheSaddleEnergyFloor)
{
    verifyRefinementAbandonsALinearDescent(0.02, -0.02, 9, 0.1);
}

// On the same descent a walk told that its Hessian is a complete stencil
// bounds the largest atomic displacement of a step by the translation
// limit. The soft mode moves more than one atom, so the radius grows past
// 0.1. The surface is the quadratic the model holds, so every step on the
// bound reproduces the measured gradient and the bound itself doubles.
// Treating a radius within 1e-12 of radius_cap as already on the bound
// eliminates the 1-ULP platform split between four and five calls, so the
// floor is crossed deterministically on the fourth call.
// The walk still abandons before index one.
TEST_F(AtomicDimerTest, CompleteStencilRefinementBoundsTheAtomicDisplacement)
{
    verifyRefinementAbandonsALinearDescent(0.02, -0.02, 4, 0.1, true);
}

// The stencil reports a soft negative second mode where the surface rises
// steeply: E = -a t^2 / 2 + b s + K s^2 / 2 + stiff r^2 / 2 with the model
// told -eps along w. Full steps along w disagree with the model and are
// rejected until the radius is small enough for the secant update to learn
// K; the walk then converges to the index-one saddle at s = -b / K.
void AtomicDimerTest::verifyRefinementCorrectsAWrongSoftCurvature()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.max_iter_new_pairs.setZero();
    dimer.transition_param.max_step_length = 0.1;
    dimer.stop_citeria_dimer.force = 0.025;
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Ones();
    const Eigen::Index dof = reference.cols();
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    ASSERT_EQ(physical.cols(), 3);
    const Eigen::VectorXd v = physical.col(0).normalized();
    const Eigen::VectorXd w = physical.col(1).normalized();
    const Eigen::VectorXd u = physical.col(2).normalized();
    constexpr double a = 1.0, b = 1e-3, K = 2.0, eps = 0.02, stiff = 2.0;
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const Eigen::VectorXd d = x - reference.row(0).transpose();
        const double t = v.dot(d), s = w.dot(d), r = u.dot(d);
        *energy =
            -0.5 * a * t * t + b * s + 0.5 * K * s * s + 0.5 * stiff * r * r;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -(-a * t * v + (b + K * s) * w + stiff * r * u);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, dof);
    midpoint.G.row(0) = b * w.transpose();
    dimer.middle_point_final = midpoint;
    const Eigen::MatrixXd hessian = -a * v * v.transpose() -
                                    eps * w * w.transpose() +
                                    stiff * u * u.transpose();

    ASSERT_TRUE(dimer.refineSaddleFromMeasuredHessian(hessian, oracle));
    EXPECT_TRUE(dimer.lastRefinementReachedIndexOne());
    const gpr::Observation point = dimer.middle_point_init;
    ASSERT_EQ(point.R.rows(), 1);
    const Eigen::VectorXd d = (point.R.row(0) - reference.row(0)).transpose();
    EXPECT_NEAR(w.dot(d), -b / K, 0.025 / K + 1e-6);
    EXPECT_NEAR(v.dot(d), 0.0, 1e-3);
    EXPECT_LE(dimer.forceNormForConvergence(point.R.row(0), point.G.row(0)),
              dimer.stop_citeria_dimer.force);
    // Rejections halve a 0.4 radius a handful of times before a step is
    // small enough to accept and the secant update learns the curvature;
    // nothing like the 4 * 3N cap is spent.
    EXPECT_LE(calls, 12u);
}

TEST_F(AtomicDimerTest, RefinementCorrectsAWrongSoftCurvature)
{
    verifyRefinementCorrectsAWrongSoftCurvature();
}

TEST_F(AtomicDimerTest, IndexZeroRefinementClimbsToTheSaddle)
{
    verifyIndexZeroRefinementClimbs(1e-3, 1e-5);
}

// g^2 = 1e-24 against k^2 = 0.25: the shifted difference rounds to zero.
TEST_F(AtomicDimerTest, IndexZeroRefinementClimbsFromAFlatGradient)
{
    verifyIndexZeroRefinementClimbs(1e-12, 0.025);
}

// No gradient along the mode and heavy atoms: the mass-weighted step must
// still reach the Cartesian radius.
TEST_F(AtomicDimerTest, IndexZeroRefinementClimbsWithoutGradientOnHeavyAtoms)
{
    verifyIndexZeroRefinementClimbs(0.0, 0.025, 16.0);
}

TEST(AtomicDimerIndexZero, RefusalRepeatsOnlyANearbyUnresolvedExpansion)
{
    gpr::Coord expansion = gpr::Coord::Zero(1, 6);
    gpr::Coord near = expansion;
    near(0, 2) = 0.004;
    gpr::Coord far = expansion;
    far(0, 2) = 0.02;
    constexpr double sep = 0.01, resolution = 1e-3;
    EXPECT_TRUE(atmd::refusalRepeatsIndexZeroExpansion(near, expansion, 0.008,
                                                       resolution, sep));
    // Within the curvature resolution counts as not negative.
    EXPECT_TRUE(atmd::refusalRepeatsIndexZeroExpansion(near, expansion, -5e-4,
                                                       resolution, sep));
    EXPECT_FALSE(atmd::refusalRepeatsIndexZeroExpansion(near, expansion, -5e-3,
                                                        resolution, sep));
    EXPECT_FALSE(atmd::refusalRepeatsIndexZeroExpansion(far, expansion, 0.008,
                                                        resolution, sep));
    EXPECT_FALSE(atmd::refusalRepeatsIndexZeroExpansion(
        near, gpr::Coord(), 0.008, resolution, sep));
    EXPECT_FALSE(atmd::refusalRepeatsIndexZeroExpansion(
        near, expansion, std::numeric_limits<double>::quiet_NaN(), resolution,
        sep));
    EXPECT_FALSE(atmd::refusalRepeatsIndexZeroExpansion(near, expansion, 0.008,
                                                        resolution, 0.0));
}

void AtomicDimerTest::verifyDisabledIndexRecoveryMakesNoOracleProbes()
{
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.setRejectHigherIndexSurrogateConvergence(false);
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Constant(1, 1, -2.0);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    gpr::Coord orientation = gpr::Coord::Zero(1, reference.cols());
    orientation(0, 0) = 1.0;
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long, const double*, const int*, double*,
                                     double*, double*, const double*) {
        ++calls;
        throw std::runtime_error("optional index probe was requested");
    });
    gpr::Observation recovery;
    gpr::Coord measured_mode = orientation;
    ASSERT_TRUE(dimer.resolveAdditionalNegativeMode(
        midpoint, orientation, oracle, recovery, &measured_mode));
    EXPECT_EQ(calls, 0u);
    EXPECT_EQ(measured_mode.size(), 0);
    EXPECT_TRUE((recovery.R.array() == midpoint.R.array()).all());
    EXPECT_TRUE((recovery.G.array() == midpoint.G.array()).all());
    EXPECT_TRUE((recovery.E.array() == midpoint.E.array()).all());
}

TEST_F(AtomicDimerTest, DisabledIndexRecoveryMakesNoOracleProbes)
{
    verifyDisabledIndexRecoveryMakesNoOracleProbes();
}

TEST_F(AtomicDimerTest, SoftSecondModeRefinementMeasuresAnIncompleteMidpoint)
{
    verifySoftSecondModeRefinement(true);
}

TEST_F(AtomicDimerTest, SoftSecondModeRefinementRecoversAfterForceRejection)
{
    // The initial trial crosses the quartic valley and exceeds the force
    // guard. Smaller measured steps must recover its minimum within the
    // same iteration bound and force tolerance.
    verifySoftSecondModeRefinement(false, 0.1);
}

namespace {

/// A chain of atoms with springs on its bonds and angles, the first bond at
/// the top of a barrier, and torsions. The first torsion starts just past its
/// own top. The second, in a chain of five atoms, starts at the bottom of a
/// well whose depth follows the cosine of the first: half a turn of the first
/// makes a barrier of that well, and by symmetry no force on the way there
/// shows it.
struct TorsionChain {
    static constexpr double half_barrier = 0.05;
    static constexpr double past_top = 0.05;

    gpr::geometry::InternalCoordinateSet set;
    Eigen::VectorXd rest;
    /// Springs of the bonds, then of the angles.
    Eigen::VectorXd stiffness;
    /// Half the height of the second torsion's well.
    double coupled = 0.0;

    TorsionChain(const Eigen::VectorXd& start, const Eigen::VectorXd& springs,
                 double coupled_half_barrier)
        : set(primitives(static_cast<int>(start.size() / 3))),
          rest(set.values(start)),
          stiffness(springs),
          coupled(coupled_half_barrier)
    {
    }

    static gpr::geometry::InternalCoordinateSet primitives(int atoms)
    {
        using gpr::geometry::PrimitiveInternal;
        std::vector<PrimitiveInternal> chain;
        for (int a = 0; a + 1 < atoms; ++a)
            chain.push_back(PrimitiveInternal::bond(a, a + 1));
        for (int a = 0; a + 2 < atoms; ++a)
            chain.push_back(PrimitiveInternal::angle(a, a + 1, a + 2));
        for (int a = 0; a + 3 < atoms; ++a)
            chain.push_back(
                PrimitiveInternal::dihedral(a, a + 1, a + 2, a + 3));
        return gpr::geometry::InternalCoordinateSet(atoms, std::vector<char>{},
                                                    std::move(chain));
    }

    Eigen::VectorXd change(const Eigen::VectorXd& x) const
    {
        return set.values(x) - rest;
    }

    /// Angle of the first torsion from its top.
    double first(const Eigen::VectorXd& q) const
    {
        return q(stiffness.size()) + past_top;
    }

    /// Angle of the second torsion from its start, zero without one.
    double second(const Eigen::VectorXd& q) const
    {
        const Eigen::Index k = stiffness.size() + 1;
        return k < q.size() ? q(k) : 0.0;
    }

    double energy(const Eigen::VectorXd& x) const
    {
        const Eigen::VectorXd q = change(x);
        const Eigen::VectorXd spring = q.head(stiffness.size());
        return 0.5 * spring.dot(stiffness.cwiseProduct(spring)) +
               half_barrier * (std::cos(first(q)) - std::cos(past_top)) +
               coupled * std::cos(first(q)) * (1.0 - std::cos(second(q)));
    }

    Eigen::VectorXd slope(const Eigen::VectorXd& q) const
    {
        const Eigen::Index k = stiffness.size();
        Eigen::VectorXd out = Eigen::VectorXd::Zero(q.size());
        out.head(k) = stiffness.cwiseProduct(q.head(k));
        out(k) = -std::sin(first(q)) *
                 (half_barrier + coupled * (1.0 - std::cos(second(q))));
        if (k + 1 < q.size())
            out(k + 1) = coupled * std::cos(first(q)) * std::sin(second(q));
        return out;
    }

    Eigen::VectorXd gradient(const Eigen::VectorXd& x) const
    {
        return set.jacobian(x).transpose() * slope(change(x));
    }

    Eigen::MatrixXd hessian(const Eigen::VectorXd& x) const
    {
        const Eigen::VectorXd q = change(x);
        const Eigen::Index k = stiffness.size();
        Eigen::MatrixXd bend = Eigen::MatrixXd::Zero(q.size(), q.size());
        bend.diagonal().head(k) = stiffness;
        bend(k, k) = -std::cos(first(q)) *
                     (half_barrier + coupled * (1.0 - std::cos(second(q))));
        if (k + 1 < q.size()) {
            bend(k + 1, k + 1) =
                coupled * std::cos(first(q)) * std::cos(second(q));
            bend(k, k + 1) = bend(k + 1, k) =
                -coupled * std::sin(first(q)) * std::sin(second(q));
        }
        const Eigen::MatrixXd wilson = set.jacobian(x);
        return wilson.transpose() * bend * wilson +
               set.weightedHessian(x, slope(q));
    }
};

}  // namespace

void AtomicDimerTest::verifySoftSecondModeRefinementTurnsTorsions(
    bool coupled, std::uint64_t most_calls)
{
    // Hydrogen peroxide, or hydrogen trioxide with a second torsion. The start
    // is index two with a force far inside the tolerance. The index-one saddle
    // lies half a turn of each torsion away: a hydrogen moves along an arc
    // whose chord stretches its bond.
    initializeRecoveryCommunicator();
    const Eigen::Index atoms = coupled ? 5 : 4;
    gpr::Coord reference(1, 3 * atoms);
    Eigen::VectorXd springs(2 * atoms - 3);
    if (coupled) {
        reference << -0.185, 0.165, 0.938, 0.0, 0.0, 0.0, 1.43, 0.0, 0.0, 1.848,
            1.368, 0.0, 1.744, 1.593, -0.938;
        springs << -4.0, 25.0, 25.0, 31.0, 5.0, 6.0, 5.0;
    } else {
        reference << -0.25, 0.92, 0.10, 0.0, 0.0, 0.0, 1.45, 0.0, 0.0, 1.70,
            0.30, 0.88;
        springs << -4.0, 25.0, 31.0, 5.0, 6.0;
    }
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.max_iter_new_pairs.setZero();
    dimer.transition_param.max_step_length = 0.1;
    dimer.stop_citeria_dimer.force = 0.01;
    std::fill_n(dimer.atoms_config.cell, 9, 0.0);
    dimer.atoms_config.atomicNrs.setConstant(8);
    dimer.atoms_config.atomicNrs(0) = dimer.atoms_config.atomicNrs(atoms - 1) =
        1;
    dimer.atoms_config.atomic_masses = Eigen::VectorXd::Constant(atoms, 15.999);
    dimer.atoms_config.atomic_masses(0) =
        dimer.atoms_config.atomic_masses(atoms - 1) = 1.008;
    const Eigen::VectorXd start = reference.row(0).transpose();
    const TorsionChain chain(start, springs, coupled ? 0.12 : 0.0);
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        *energy = chain.energy(x);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) = -chain.gradient(x);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = chain.gradient(start).transpose();
    dimer.middle_point_final = midpoint;
    ASSERT_LT(dimer.forceNormForConvergence(midpoint),
              dimer.stop_citeria_dimer.force);
    const auto spectrum_at = [&](const Eigen::VectorXd& x) {
        gpr::Coord geometry(1, x.size());
        geometry.row(0) = x.transpose();
        const Eigen::MatrixXd vibrations =
            gpr::optim::massWeightedPhysicalCurvatureBasis(geometry,
                                                           dimer.atoms_config);
        Eigen::VectorXd root(x.size());
        for (Eigen::Index k = 0; k < x.size(); ++k)
            root(k) = std::sqrt(dimer.atoms_config.atomic_masses(k / 3));
        const Eigen::MatrixXd weighted = root.cwiseInverse().asDiagonal() *
                                         chain.hessian(x) *
                                         root.cwiseInverse().asDiagonal();
        return Eigen::VectorXd(
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(
                vibrations.transpose() * weighted * vibrations)
                .eigenvalues());
    };
    const Eigen::VectorXd before = spectrum_at(start);
    ASSERT_EQ(before.size(), 3 * atoms - 6);
    ASSERT_LT(before(1), 0.0);
    ASSERT_GT(before(2), 0.0);

    ASSERT_TRUE(dimer.refineSaddleFromMeasuredHessian(
        chain.hessian(start), oracle, nullptr, 1e-3, true));

    EXPECT_TRUE(dimer.lastRefinementReachedIndexOne());
    const gpr::Observation point = dimer.middle_point_init;
    ASSERT_EQ(point.R.rows(), 1);
    EXPECT_LE(dimer.forceNormForConvergence(point),
              dimer.stop_citeria_dimer.force);
    const Eigen::VectorXd end = point.R.row(0).transpose();
    const Eigen::VectorXd change = chain.change(end);
    // Each torsion stands at its minimum within the angle that the force
    // tolerance leaves open, and the bonds and angles have not moved.
    EXPECT_LT(std::cos(chain.first(change)), -0.95);
    if (coupled) EXPECT_LT(std::cos(chain.second(change)), -0.95);
    EXPECT_LE(change.head(springs.size()).cwiseAbs().maxCoeff(), 1e-2);
    const double depth =
        TorsionChain::half_barrier * (1.0 + std::cos(TorsionChain::past_top)) +
        2.0 * chain.coupled;
    EXPECT_NEAR(point.E(0, 0), -depth, 0.025 * depth);
    const Eigen::VectorXd after = spectrum_at(end);
    EXPECT_LT(after(0), 0.0);
    EXPECT_GT(after(1), 0.0);
    EXPECT_LE(totalRecoveryCalls(calls), most_calls);
}

TEST_F(AtomicDimerTest, SoftSecondModeRefinementTurnsATorsion)
{
    // A walk along straight Cartesian lines stretches the O-H bonds with every
    // step and needs 47 calls.
    verifySoftSecondModeRefinementTurnsTorsions(false, 25);
}

TEST_F(AtomicDimerTest, SoftSecondModeRefinementFindsAModeItsModelHides)
{
    // The walk that turns the first torsion makes a negative mode of the
    // second. Its model still holds the positive curvature of the start, and
    // the steering pair, the bond and the first torsion, measures as index one.
    verifySoftSecondModeRefinementTurnsTorsions(true, 40);
}

TEST_F(AtomicDimerTest, SoftSecondModeRefinementCrossesAWideQuarticValley)
{
    // A smaller quartic coefficient puts the index-one point near -sqrt(0.1).
    // Force rejection near the starting ridge must not fix every subsequent
    // step to that ridge's small admissible displacement.
    verifySoftSecondModeRefinement(false, 0.1, 0.2);
}

void AtomicDimerTest::verifyIdenticalMidpointRetainsFittedModel(bool supplied)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(false);
    model->setDisableOutputNormalization(true);
    model->setActivePosteriorRefits(true);
    const auto training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.profile_phase_timing_ = true;
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.middle_point_init.R = reference;
    if (supplied) {
        const auto [energy, gradient] = surface(reference.row(0).transpose());
        dimer.middle_point_init.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        dimer.middle_point_init.G = gradient.transpose();
    } else {
        dimer.middle_point_init.E.resize(0, 0);
    }
    const auto fits = dimer.gp_optimize_calls_;
    const auto rebuilds = model->fullDataRebuildsForTesting();
    const Eigen::VectorXd theta =
        model->getSexpAtCovarianceFunction().combineParameters();
    std::size_t calls = 0;
    auto oracle = surface.oracle(calls);
    gpr::Observation midpoint;
    midpoint.R = reference;
    dimer.evaluateAccurateEnergyAndForceAtMidPoint(midpoint, oracle);
    EXPECT_EQ(totalRecoveryCalls(calls), supplied ? 0u : 1u);
    EXPECT_EQ(dimer.getTotalForceCalls(), supplied ? 0u : 1u);
    EXPECT_EQ(dimer.all_obs.R.rows(), training.R.rows());
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
    dimer.refitGPRModel(false, midpoint, gpr::Coord::Zero(1, reference.cols()));
    EXPECT_EQ(dimer.gp_optimize_calls_, fits);
    EXPECT_EQ(model->fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ(model->getSexpAtCovarianceFunction().combineParameters(), theta);
}

TEST_F(AtomicDimerTest, IdenticalSuppliedMidpointRetainsFittedModel)
{
    verifyIdenticalMidpointRetainsFittedModel(true);
}

TEST_F(AtomicDimerTest, IdenticalOracleMidpointRetainsFittedModel)
{
    verifyIdenticalMidpointRetainsFittedModel(false);
}

void AtomicDimerTest::verifyConsistentForcesAvoidCorrectionFit()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(true);
    model->setDisableOutputNormalization(true);
    model->setActivePosteriorRefits(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.profile_phase_timing_ = true;
    dimer.stop_citeria_dimer.force = 1.0;

    gpr::Observation measured;
    measured.R = reference;
    measured.R(0, 5) += 0.1;
    model->calculatePotentialDispatched(measured);
    double sd = 0.0;
    using Verdict = gpr::GaussianProcessRegression::MeasuredRowVerdict;
    ASSERT_EQ(model->measuredRowsAgreeWithPosterior(
                  measured, dimer.convergence_force_norm, nullptr, &sd),
              Verdict::Consistent);
    ASSERT_GT(sd, 0.0);
    const gpr::Coord predicted = measured.G;
    measured.G(0, 0) += 0.5 * sd;
    ASSERT_EQ(model->measuredRowsAgreeWithPosterior(
                  measured, dimer.convergence_force_norm),
              Verdict::Consistent);
    ASSERT_TRUE(model->configureMinimumModeRefit(measured,
                                                 dimer.stop_citeria_dimer.force,
                                                 dimer.convergence_force_norm));
    ASSERT_TRUE(model->hasPendingActivePosteriorRefit());
    const Eigen::VectorXd theta =
        model->getSexpAtCovarianceFunction().combineParameters();
    const auto fits = dimer.gp_optimize_calls_;
    const auto refreshes = dimer.fixed_theta_refresh_calls_;
    dimer.all_obs.append(measured);
    dimer.refit_oracle_batch_ = measured;
    dimer.markObservedDataChanged();
    dimer.refitGPRModel(false, measured, gpr::Coord::Zero(1, reference.cols()));
    EXPECT_EQ(dimer.gp_optimize_calls_, fits);
    EXPECT_EQ(dimer.fixed_theta_refresh_calls_, refreshes + 1);
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
    EXPECT_FALSE(model->hasPendingActivePosteriorRefit());
    EXPECT_EQ(model->getSexpAtCovarianceFunction().combineParameters(), theta);
    gpr::Observation conditioned;
    conditioned.R = measured.R;
    model->calculatePotentialDispatched(conditioned);
    EXPECT_LT((conditioned.G - measured.G).norm(),
              (predicted - measured.G).norm());
}

TEST_F(AtomicDimerTest, ConsistentForcesAvoidAnActiveCorrectionFit)
{
    verifyConsistentForcesAvoidCorrectionFit();
}

void AtomicDimerTest::verifyRejectedConsistentForceTrialRefits()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(true);
    model->setDisableOutputNormalization(true);
    model->setActivePosteriorRefits(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.profile_phase_timing_ = true;

    gpr::Observation measured;
    measured.R = reference;
    measured.R(0, 5) += 0.1;
    model->calculatePotentialDispatched(measured);
    double sd = 0.0;
    using Verdict = gpr::GaussianProcessRegression::MeasuredRowVerdict;
    ASSERT_EQ(model->measuredRowsAgreeWithPosterior(
                  measured, dimer.convergence_force_norm, nullptr, &sd),
              Verdict::Consistent);
    ASSERT_GT(sd, 0.0);
    measured.G(0, 0) += std::copysign(0.5 * sd, measured.G(0, 0));
    double error = 0.0;
    ASSERT_EQ(model->measuredRowsAgreeWithPosterior(
                  measured, dimer.convergence_force_norm, &error),
              Verdict::Consistent);
    ASSERT_GT(error, 0.0);
    dimer.stop_citeria_dimer.force = 0.125 * error;
    const double trial_force = dimer.forceNormForConvergence(measured);
    const bool rejected = atmd::dimerOracleTrialNeedsRefit(
        0.25 * error, trial_force, trial_force + 0.25 * error, error,
        dimer.stop_citeria_dimer.force);
    ASSERT_TRUE(rejected);

    const auto fits = dimer.gp_optimize_calls_;
    dimer.all_obs.append(measured);
    dimer.refit_oracle_batch_ = measured;
    dimer.markObservedDataChanged();
    dimer.refitGPRModel(false, measured, gpr::Coord::Zero(1, reference.cols()),
                        rejected);
    EXPECT_EQ(dimer.gp_optimize_calls_, fits + 1);
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
    EXPECT_TRUE(model->isDecomposedSuccessfully());
}

TEST_F(AtomicDimerTest, RejectedForceTrialOverridesBroadPosteriorAgreement)
{
    verifyRejectedConsistentForceTrialRefits();
}

void AtomicDimerTest::verifyFixedThetaRefreshRetainsActiveCorrection()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(false);
    model->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    const auto measured = [&](double displacement) {
        gpr::Observation row;
        row.R = reference;
        row.R(0, 5) += displacement;
        const auto [energy, gradient] = surface(row.R.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, 1000.0 * energy);
        row.G = 1000.0 * gradient.transpose();
        return row;
    };
    dimer.all_obs.append(measured(0.1));
    ASSERT_TRUE(model->conditionActivePosterior(
        dimer.all_obs,
        std::make_shared<gpr::Sexpat>(model->getSexpAtCovarianceFunction())));
    ASSERT_TRUE(model->hasActivePosterior());
    ASSERT_TRUE(model->trainingFactorAppendable(dimer.all_obs.R.rows() + 1));
    const auto retained = model->retainActivePosterior();
    const gpr::Observation retained_rows = dimer.all_obs;
    dimer.all_obs.append(measured(0.14));

    ASSERT_TRUE(model->refreshActivePosterior(dimer.all_obs));
    gpr::Observation expected = measured(0.12);
    model->calculatePotentialDispatched(expected);
    gpr::Observation expected_variance = expected;
    model->calculateVarianceDispatched(expected_variance);
    ASSERT_TRUE(model->restoreActivePosterior(retained, retained_rows));

    dimer.refreshGPRModelFixedTheta();
    EXPECT_TRUE(model->hasActivePosterior());
    EXPECT_EQ(model->activePosteriorObservationCount(), 2);
    gpr::Observation actual = expected;
    model->calculatePotentialDispatched(actual);
    gpr::Observation actual_variance = actual;
    model->calculateVarianceDispatched(actual_variance);
    EXPECT_TRUE(actual.E.isApprox(expected.E, 1e-10));
    EXPECT_TRUE(actual.G.isApprox(expected.G, 1e-10));
    EXPECT_TRUE(actual_variance.E.isApprox(expected_variance.E, 1e-10));
    EXPECT_TRUE(actual_variance.G.isApprox(expected_variance.G, 1e-10));
}

TEST_F(AtomicDimerTest, FixedThetaRefreshRetainsActiveCorrection)
{
    verifyFixedThetaRefreshRetainsActiveCorrection();
}

void AtomicDimerTest::verifyCertificateTargetPreservesLocalGlobalization()
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer, 0.2, false, 0.1);
    dimer.setUseHssvdAnalyticCurvature(true);
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    gpr::Observation midpoint;
    midpoint.R = gpr::Coord::Zero(1, 6);
    midpoint.R(0, 5) = 3.6;
    dimer.calculateApproximatePotential(midpoint);
    const double force = dimer.forceNormForConvergence(midpoint);
    ASSERT_GT(force, 0.0);
    dimer.stop_citeria_dimer.force = 2.0 * force;
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0 / std::sqrt(2.0);
    orientation(0, 5) = 1.0 / std::sqrt(2.0);
    const auto original =
        dimer.previewFirstSurrogateAction(midpoint, orientation);
    ASSERT_TRUE(original.valid);
    ASSERT_LT(original.curvature, 0.0);
    ASSERT_EQ(
        original.proposal_action,
        atmd::DimerProposalGlobalizationAction::SearchLocalResidualDescent);

    dimer.configured_force_criterion_ = dimer.stop_citeria_dimer.force;
    const double target = 1e-4 * dimer.stop_citeria_dimer.force;
    dimer.stop_citeria_dimer.force = target;
    dimer.last_certificate_force_target_ = target;
    const auto calls = dimer.getTotalForceCalls();
    const auto tightened =
        dimer.previewFirstSurrogateAction(midpoint, orientation);
    ASSERT_TRUE(tightened.valid);
    EXPECT_EQ(tightened.proposal_action, original.proposal_action);
    EXPECT_EQ(tightened.residual_action, original.residual_action);
    EXPECT_TRUE(
        tightened.trial_positions.isApprox(original.trial_positions, 1e-12));
    EXPECT_EQ(dimer.getTotalForceCalls(), calls);
    EXPECT_DOUBLE_EQ(dimer.stop_citeria_dimer.force, target);
    EXPECT_FALSE(dimer.isFinalConvergenceReached(midpoint, target));
}

TEST_F(AtomicDimerTest, CertificateForceTargetPreservesLocalResidualChecks)
{
    verifyCertificateTargetPreservesLocalGlobalization();
}

void AtomicDimerTest::verifyMeasuredLocalPotential(bool check_derivatives)
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer, 0.02, false, 0.1);
    dimer.setUseHssvdAnalyticCurvature(true);
    gpr::Observation training;
    for (double distance: {3.0, 3.25, 3.5, 3.75, 4.0}) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.5;
        row.E = gpr::FieldMatrixd::Constant(1, 1,
                                            -0.5 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = displacement;
        row.G(0, 5) = -displacement;
        training.append(row);
    }
    setObservedDataAndFitGPR(training);
    auto* model = dimer.getGPRModel();
    gpr::Observation measured;
    measured.R = gpr::Coord::Zero(1, 6);
    measured.R(0, 5) = 3.5;
    measured.E = gpr::FieldMatrixd::Constant(1, 1, -0.005);
    measured.G = gpr::Coord::Zero(1, 6);
    measured.G(0, 2) = -0.1;
    measured.G(0, 5) = 0.1;
    gpr::Observation raw = measured;
    model->calculatePotentialDispatched(raw);
    const auto calls = dimer.getTotalForceCalls();

    if (!check_derivatives) {
        ASSERT_LT(dimer.forceNormForConvergence(raw),
                  dimer.surrogateForceTolerance(measured));
        ASSERT_GT(dimer.forceNormForConvergence(measured),
                  dimer.stop_citeria_dimer.force);
        gpr::Coord orientation = gpr::Coord::Zero(1, 6);
        orientation(0, 2) = -1.0 / std::sqrt(2.0);
        orientation(0, 5) = 1.0 / std::sqrt(2.0);
        const auto action =
            dimer.previewFirstSurrogateAction(measured, orientation);
        ASSERT_TRUE(action.valid);
        EXPECT_NE(action.termination,
                  atmd::DimerSurrogateActionTermination::ForceConverged);
        ASSERT_LT(action.curvature, 0.0);
        const double trial_distance =
            (action.trial_positions.row(0).segment<3>(3) -
             action.trial_positions.row(0).head<3>())
                .norm();
        EXPECT_GT(trial_distance, 3.5);
        EXPECT_LT(std::abs(trial_distance - 3.6), 0.1);
        gpr::Observation uncorrected = measured;
        dimer.calculateApproximatePotential(uncorrected);
        EXPECT_LT((uncorrected.G - raw.G).norm(), 1e-12);
        EXPECT_LT((uncorrected.E - raw.E).norm(), 1e-12);
    } else {
        atmd::AtomicDimer::LocalPotentialReference reference{&measured};
        dimer.local_potential_reference_ = &reference;
        struct ResetReference {
            decltype(dimer.local_potential_reference_)& slot;
            ~ResetReference()
            {
                slot = nullptr;
            }
        } reset{dimer.local_potential_reference_};
        constexpr double h = 1e-4;
        for (bool refit: {false, true}) {
            SCOPED_TRACE(refit);
            if (refit) {
                auto& kernel = model->getSexpAtCovarianceFunction();
                kernel.setMagnSigma2(1.5 * kernel.getMagnSigma2());
                model->updateModelWithFullData(training);
            }
            gpr::Observation queries;
            queries.R = measured.R.replicate(13, 1);
            for (Eigen::Index dim = 0; dim < 6; ++dim) {
                queries.R(1 + 2 * dim, dim) += h;
                queries.R(2 + 2 * dim, dim) -= h;
            }
            gpr::Observation uncorrected = queries;
            model->calculatePotentialDispatched(uncorrected);
            dimer.calculateApproximatePotential(queries);
            EXPECT_LT((queries.G.row(0) - measured.G.row(0)).norm(), 1e-10);
            EXPECT_NEAR(queries.E(0, 0), measured.E(0, 0), 1e-12);
            for (Eigen::Index dim = 0; dim < 6; ++dim) {
                const Eigen::Index plus = 1 + 2 * dim, minus = plus + 1;
                EXPECT_NEAR(
                    (queries.E(0, plus) - queries.E(0, minus)) / (2 * h),
                    queries.G(0, dim), 1e-7);
                EXPECT_LT(((queries.G.row(plus) - queries.G.row(minus)) -
                           (uncorrected.G.row(plus) - uncorrected.G.row(minus)))
                              .norm(),
                          1e-12);
            }
            EXPECT_EQ(reference.factor_epoch, model->factorEpoch());
        }
    }
    EXPECT_EQ(dimer.getTotalForceCalls(), calls);
}

TEST_F(AtomicDimerTest, MeasuredForceMovesPastTheSurrogateStationaryPoint)
{
    verifyMeasuredLocalPotential(false);
}

TEST_F(AtomicDimerTest, MeasuredLocalPotentialRetainsEnergyForceConsistency)
{
    verifyMeasuredLocalPotential(true);
}

void AtomicDimerTest::verifyTransverseCurvatureContradictionRefits(
    bool before_phase)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surrogate(reference, {-1e-4, -1e-4, -1e-4});
    const PairSpringSurface measured_surface(reference, {1e-4, 1e-4, 1e-4});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(true);
    model->setDisableOutputNormalization(true);
    model->setActivePosteriorRefits(true);
    setObservedDataAndFitGPR(surrogate.stencilTraining(reference));
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.profile_phase_timing_ = true;
    dimer.stop_citeria_dimer.force = 0.0514221;
    dimer.dimer_sep = 1e-3;
    dimer.max_iter_new_pairs.setZero();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);

    gpr::Coord axis = gpr::Coord::Zero(1, reference.cols());
    axis(0, 3) = 1.0;
    axis(0, 6) = -1.0;
    axis.normalize();
    const auto [mode, curvature] =
        estimateLowestModeAndCurvatureFromGP(reference, axis);
    ASSERT_LT(curvature, 0.0);
    ASSERT_GE(dimer.lastNegativeModeCount(), 2);
    ASSERT_EQ(dimer.additional_mode_.size(), reference.cols());
    ASSERT_LT(dimer.additional_gp_curvature_, 0.0);
    const Eigen::VectorXd direction = dimer.additional_mode_.normalized();

    // Each force lies within its marginal posterior uncertainty, while
    // their directional difference has the opposite curvature sign.
    gpr::Observation stencil;
    for (double sign: {-1.0, 1.0}) {
        gpr::Observation row;
        row.R = reference + sign * dimer.dimer_sep * direction.transpose();
        const auto [energy, gradient] =
            measured_surface(row.R.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        stencil.append(row);
    }
    using Verdict = gpr::GaussianProcessRegression::MeasuredRowVerdict;
    ASSERT_EQ(model->measuredRowsAgreeWithPosterior(
                  stencil, dimer.convergence_force_norm),
              Verdict::Consistent);
    ASSERT_GT((stencil.G.row(1) - stencil.G.row(0)).dot(direction) /
                  (2.0 * dimer.dimer_sep),
              0.0);

    gpr::Observation midpoint;
    midpoint.R = reference;
    std::size_t calls = 0;
    auto oracle = measured_surface.oracle(calls);
    const auto rebuilds = model->fullDataRebuildsForTesting();
    if (before_phase) {
        dimer.resolveSurrogateNegativeModesBeforePhase(midpoint, mode, oracle);
    } else {
        dimer.pending_flat_direction_ = direction;
        dimer.pending_flat_curvature_ = dimer.additional_gp_curvature_;
        dimer.resolveFlatResidualDirection(midpoint, mode, oracle);
    }
    EXPECT_GE(totalRecoveryCalls(calls), 2u);
    EXPECT_GT(model->fullDataRebuildsForTesting(), rebuilds);
    EXPECT_FALSE(model->hasActivePosterior());
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
    EXPECT_FALSE(dimer.curvature_requires_full_refit_);
}

TEST_F(AtomicDimerTest, FlatResidualCurvatureContradictionRefitsTheFullModel)
{
    verifyTransverseCurvatureContradictionRefits(false);
}

TEST_F(AtomicDimerTest, PhaseCurvatureContradictionRefitsTheFullModel)
{
    verifyTransverseCurvatureContradictionRefits(true);
}

void AtomicDimerTest::verifyMeasuredCurvatureIsLocal(bool verify_step)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surrogate(reference, {-0.05, -0.05, -0.05});
    setObservedDataAndFitGPR(surrogate.stencilTraining(reference));
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.max_iter_new_pairs.setZero();
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(reference.cols());
    const Eigen::Vector3d bond =
        (reference.row(0).segment<3>(3) - reference.row(0).head<3>())
            .transpose();
    const double length = bond.norm();
    direction.head<3>() = -bond.normalized() / std::sqrt(2.0);
    direction.segment<3>(3) = -direction.head<3>();
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::Map<const Eigen::VectorXd> point(positions, 3 * n);
        const Eigen::Vector3d separation =
            point.segment<3>(3) - point.head<3>();
        const double distance = separation.norm();
        const double q = distance - length;
        *energy = -0.5 * q * q + q * q * q * q;
        Eigen::Map<Eigen::VectorXd> force(forces, 3 * n);
        force.setZero();
        force.head<3>() = (-q + 4.0 * q * q * q) * separation / distance;
        force.segment<3>(3) = -force.head<3>();
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    const gpr::Coord mode = direction.transpose();
    const auto probe = [&]() {
        dimer.pending_flat_direction_ = direction;
        dimer.pending_flat_curvature_ = -1.0;
        return dimer.resolveFlatResidualDirection(midpoint, mode, oracle);
    };
    // The pair beside the midpoint is no new place of the midpoint.
    dimer.consecutive_degenerate_probes_ = 2;
    EXPECT_TRUE(probe());
    ASSERT_EQ(totalRecoveryCalls(calls), 2u);
    EXPECT_EQ(dimer.consecutive_degenerate_probes_, 2);
    ASSERT_EQ(dimer.measured_negative_directions_.size(), 1u);
    ASSERT_LT(dimer.measured_negative_directions_.front().second, 0.0);
    EXPECT_TRUE(probe());
    EXPECT_EQ(totalRecoveryCalls(calls), 2u);

    // The same bond direction has positive curvature at q = 1/2.
    midpoint.R.row(0) += (0.5 / std::sqrt(2.0)) * direction.transpose();
    if (verify_step) {
        auto& spectrum = dimer.surrogate_spectrum_;
        spectrum.valid = true;
        spectrum.R = midpoint.R;
        spectrum.curvatures = Eigen::Vector2d(-2.0, -1.0);
        spectrum.modes = Eigen::MatrixXd::Zero(reference.cols(), 2);
        spectrum.modes(8, 0) = 1.0;
        spectrum.modes.col(1) = direction;
        spectrum.mode_index = 0;
        gpr::Coord force = direction.transpose();
        force(0, 8) = 0.1;
        gpr::Coord proposed;
        ASSERT_TRUE(
            dimer.projectedTrustRegionStep(midpoint.R, force, 0.1, proposed));
        EXPECT_FALSE(dimer.last_step_descends_measured_negative_);
        EXPECT_NEAR((proposed - midpoint.R).row(0).dot(direction), 0.0, 1e-12);
    } else {
        EXPECT_FALSE(probe());
        EXPECT_EQ(totalRecoveryCalls(calls), 4u);
        EXPECT_TRUE(dimer.measured_negative_directions_.empty());
    }
}

TEST_F(AtomicDimerTest, TransverseCurvatureIsRemeasuredAtMovedMidpoint)
{
    verifyMeasuredCurvatureIsLocal(false);
}

TEST_F(AtomicDimerTest, MeasuredDescentDoesNotAuthorizeAnotherGeometry)
{
    verifyMeasuredCurvatureIsLocal(true);
}

// Two pair stretches of negative stiffness give two negative modes. A burst
// that keeps the axis of a path hands its image back once the oracle has
// measured the second one; a search of its own goes on with its phase.
void AtomicDimerTest::verifySecondNegativeDirectionEndsABurst(bool burst)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, -0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.max_iter_new_pairs.outer = 1;
    if (burst) {
        dimer.setHssvdModeSelectionPolicy(
            atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative);
        dimer.setPreserveInitialAlignmentReference(true);
    }

    (void)estimateLowestModeFromGP(reference, dimer.orient_init);
    const auto spectrum = dimer.surrogate_spectrum_;
    ASSERT_TRUE(spectrum.valid);
    ASSERT_EQ((spectrum.curvatures.array() < 0.0).count(), 2);
    const gpr::Coord followed = spectrum.modes.col(0).transpose();
    dimer.pending_flat_direction_ = spectrum.modes.col(1);
    dimer.pending_flat_curvature_ = spectrum.curvatures(1);

    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    gpr::Coord orientation = followed;
    std::size_t calls = 0;
    auto oracle = surface.oracle(calls);
    dimer.performGPRIterations(midpoint, orientation, oracle);
    using Reason = atmd::DimerRelaxationTerminationReason;
    if (burst) {
        EXPECT_EQ(dimer.getRelaxationTerminationReason(),
                  Reason::MeasuredHigherOrder);
        EXPECT_EQ(totalRecoveryCalls(calls), 2u);
        EXPECT_TRUE(dimer.getPhaseHistory().empty());
        EXPECT_TRUE((midpoint.R.array() == reference.array()).all());
        EXPECT_TRUE((orientation.array() == followed.array()).all());
    } else {
        EXPECT_NE(dimer.getRelaxationTerminationReason(),
                  Reason::MeasuredHigherOrder);
        EXPECT_EQ(dimer.getPhaseHistory().size(), 1u);
    }
}

TEST_F(AtomicDimerTest, SecondNegativeDirectionHandsABurstBack)
{
    verifySecondNegativeDirectionEndsABurst(true);
}

TEST_F(AtomicDimerTest, SecondNegativeDirectionKeepsAFreeSearch)
{
    verifySecondNegativeDirectionEndsABurst(false);
}

// The potential fails at the first trial. The accepted midpoint stands in for
// it in the history, and the phase has estimated no curvature there.
void AtomicDimerTest::verifyFailedTrialLeavesNoCurvature()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.max_iter_new_pairs.outer = 1;
    dimer.setHssvdModeSelectionPolicy(
        atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative);
    dimer.setPreserveInitialAlignmentReference(true);

    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.R(0, 3) += 0.05;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Constant(1, reference.cols(), 0.1);
    dimer.middle_point_init = midpoint;
    (void)estimateLowestModeFromGP(midpoint.R, dimer.orient_init);
    ASSERT_TRUE(dimer.surrogate_spectrum_.valid);
    ASSERT_LT(dimer.surrogate_spectrum_.curvatures(0), 0.0);
    gpr::Coord orientation = dimer.surrogate_spectrum_.modes.col(0).transpose();
    const gpr::Coord accepted = midpoint.R;
    int failures = 0;
    pot::PotentialWrapper failing([&failures](long, const double*, const int*,
                                              double*, double*, double*,
                                              const double*) {
        ++failures;
        throw std::runtime_error("the calculation did not converge");
    });
    dimer.performGPRIterations(midpoint, orientation, failing);
    ASSERT_GE(failures, 1);
    const auto& history = dimer.getPhaseHistory();
    ASSERT_EQ(history.size(), 1u);
    EXPECT_FALSE(history.front().oracle_certified);
    EXPECT_TRUE((history.front().position.array() == accepted.array()).all());
    EXPECT_TRUE(std::isnan(history.front().curvature))
        << history.front().curvature;
}

TEST_F(AtomicDimerTest, FailedTrialLeavesNoCurvatureInTheHistory)
{
    verifyFailedTrialLeavesNoCurvature();
}

void AtomicDimerTest::verifyTerminalCertificateKeepsConfiguredTranslation()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, -0.03, 0.05});
    setObservedDataAndFitGPR(surface.stencilTraining(reference));
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.setUseHssvdAnalyticCurvature(false);
    dimer.transition_param.step_length = 0.1;
    dimer.transition_param.max_step_length = 0.05;
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.R(0, 3) += 0.02;
    midpoint.R(0, 7) += 0.03;
    gpr::Coord orient = gpr::Coord::Zero(1, reference.cols());
    orient(0, 3) = 1.0;
    orient(0, 0) = -1.0;
    orient.normalize();
    gpr::Observation approximate;
    approximate.R = midpoint.R;
    gpr::Coord image;
    dimer.updateLocation(orient, midpoint.R, image);
    gpr::field::appendRows(approximate.R, image);
    dimer.calculateApproximatePotential(approximate);
    gpr::LBFGSInfo rotation;
    const double curvature =
        dimer.performSurrogateRotation(midpoint, approximate, orient, rotation);
    ASSERT_LT(curvature, 0.0);

    gpr::LBFGSInfo actual_history;
    dimer.resetTranslationHistory(actual_history);
    gpr::Coord actual;
    dimer.translateDimer(midpoint, orient, approximate, curvature,
                         actual_history, actual);
    // The configured translator defines the proposal; a terminal index
    // certificate only controls acceptance of a converged candidate.
    ::dimer::Dimer configured(dimer.dimer_sep, false);
    configured.setProjectRotations(true);
    if (dimer.rgmin_trans_) dimer.rgmin_trans_->forget();
    configured.bindRgminTranslation(dimer.rgmin_trans_.get());
    gpr::LBFGSInfo expected_history;
    gpr::Coord expected;
    configured.translate(midpoint.R, orient, -approximate.G.topRows(1),
                         curvature, dimer.transition_param, expected_history,
                         expected);
    ASSERT_GT((expected - midpoint.R).norm(), 0.0);
    EXPECT_LT((actual - expected).norm(), 1e-12);
}

TEST_F(AtomicDimerTest, TerminalCertificateKeepsConfiguredTranslation)
{
    verifyTerminalCertificateKeepsConfiguredTranslation();
}

void AtomicDimerTest::verifyTrustedDimerOvershootBacktracks()
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer, 0.05, false, 1.0, 0);
    dimer.setUseHssvdAnalyticCurvature(false);
    const auto observation = [](double z) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = z;
        const double dr = z - 3.0;
        row.E = gpr::FieldMatrixd::Constant(1, 1, -250.0 * dr * dr);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = 500.0 * dr;
        row.G(0, 5) = -500.0 * dr;
        return row;
    };
    gpr::Observation training;
    for (const double z: {2.8, 2.9, 2.95, 3.0, 3.01, 3.05, 3.1, 3.2, 3.5})
        training.append(observation(z));
    setObservedDataAndFitGPR(training);
    const gpr::Observation midpoint = observation(3.01);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0;
    orientation(0, 5) = 1.0;
    orientation.normalize();
    gpr::Observation initial;
    initial.R = midpoint.R;
    dimer.calculateApproximatePotential(initial);
    ASSERT_GT(initial.G.norm(), 2.0 * dimer.stop_citeria_dimer.force);
    const auto action =
        dimer.previewFirstSurrogateAction(midpoint, orientation);
    ASSERT_TRUE(action.valid);
    ASSERT_LT(action.curvature, 0.0);
    ASSERT_EQ(action.proposal_action,
              atmd::DimerProposalGlobalizationAction::AcceptTrustedTrial);
    gpr::Observation accepted;
    accepted.R = action.trial_positions;
    dimer.calculateApproximatePotential(accepted);
    EXPECT_EQ(action.residual_action,
              atmd::DimerResidualGlobalizationAction::AcceptBacktrackedTrial);
    EXPECT_LT(accepted.G.norm(), initial.G.norm());
    EXPECT_GT((accepted.R - midpoint.R).norm(), 0.0);
    EXPECT_EQ(dimer.getTotalForceCalls(), 0u);
}

TEST_F(AtomicDimerTest, TrustedDimerOvershootBacktracksBeforeOracleAcquisition)
{
    verifyTrustedDimerOvershootBacktracks();
}

void AtomicDimerTest::verifyLocalForceBasinUsesConfiguredNorm()
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer, 0.05, false, 1.0, 0);
    dimer.setUseHssvdAnalyticCurvature(false);
    dimer.setConvergenceForceNorm(
        static_cast<int>(ConvergenceNormType::MAX_FORCE_ON_ATOM));
    const auto observation = [](double distance) {
        gpr::Observation row;
        row.R = gpr::Coord::Zero(1, 6);
        row.R(0, 5) = distance;
        const double displacement = distance - 3.0;
        row.E = gpr::FieldMatrixd::Constant(
            1, 1, -250.0 * displacement * displacement);
        row.G = gpr::Coord::Zero(1, 6);
        row.G(0, 2) = 500.0 * displacement;
        row.G(0, 5) = -500.0 * displacement;
        return row;
    };
    gpr::Observation training;
    for (const double distance:
         {2.8, 2.9, 2.95, 3.0, 3.01, 3.05, 3.1, 3.2, 3.5})
        training.append(observation(distance));
    setObservedDataAndFitGPR(training);
    const gpr::Observation midpoint = observation(3.01);
    gpr::Observation initial;
    initial.R = midpoint.R;
    dimer.calculateApproximatePotential(initial);
    const double atom_force =
        dimer.forceNormForConvergence(initial.R.row(0), initial.G.row(0));
    ASSERT_GT(atom_force, 0.0);
    // Opposite bond forces have Euclidean norm sqrt(2) times the atom norm.
    // Place the physical tolerance between those two distinct quantities.
    dimer.stop_citeria_dimer.force = 1.2 * atom_force;
    ASSERT_LT(atom_force, dimer.stop_citeria_dimer.force);
    ASSERT_GT(initial.G.norm(), dimer.stop_citeria_dimer.force);
    gpr::Coord orientation = gpr::Coord::Zero(1, 6);
    orientation(0, 2) = -1.0;
    orientation(0, 5) = 1.0;
    orientation.normalize();
    const auto action =
        dimer.previewFirstSurrogateAction(midpoint, orientation);
    ASSERT_TRUE(action.valid);
    ASSERT_LT(action.curvature, 0.0);
    EXPECT_EQ(
        action.proposal_action,
        atmd::DimerProposalGlobalizationAction::SearchLocalResidualDescent);
    EXPECT_EQ(action.residual_action,
              atmd::DimerResidualGlobalizationAction::AcceptBacktrackedTrial);
    gpr::Observation accepted;
    accepted.R = action.trial_positions;
    dimer.calculateApproximatePotential(accepted);
    EXPECT_LT(accepted.G.norm(), initial.G.norm());
    EXPECT_GT((accepted.R - midpoint.R).norm(), 0.0);
    EXPECT_EQ(dimer.getTotalForceCalls(), 0u);
}

TEST_F(AtomicDimerTest, LocalForceBasinUsesConfiguredNorm)
{
    verifyLocalForceBasinUsesConfiguredNorm();
}

void AtomicDimerTest::verifyTrustedGlobalDimerStepCanIncreaseResidual(
    bool below_tolerance)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-2.0, -1.0, 4.0});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    gpr::Observation training = surface.stencilTraining(reference);
    if (below_tolerance) {
        // Nearby exact observations resolve the force uncertainty below the
        // local force scale, so the test exercises residual globalization.
        for (Eigen::Index coordinate = 0; coordinate < reference.cols();
             ++coordinate) {
            for (double step: {-0.006, 0.006}) {
                gpr::Observation observation;
                observation.R = reference;
                observation.R(0, coordinate) += step;
                const auto [energy, gradient] =
                    surface(observation.R.row(0).transpose());
                observation.E = gpr::FieldMatrixd::Constant(1, 1, energy);
                observation.G = gradient.transpose();
                training.append(observation);
            }
        }
    }
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.setUseHssvdAnalyticCurvature(false);
    dimer.early_params._threshold = 1.0;
    dimer.stop_citeria_dimer.force = 1e-6;
    dimer.transition_param.max_step_length = 0.01;

    // Resolve the stationary point of the fitted mean, so interpolation
    // error at the training surface's stationary point does not determine
    // which force component dominates this counterexample.
    gpr::Observation stationary;
    stationary.R = reference;
    Eigen::MatrixXd matrix(reference.cols(), reference.cols());
    for (int iteration = 0; iteration < 12; ++iteration) {
        dimer.calculateApproximatePotential(stationary);
        const auto hessian =
            dimer.getGPRModel()->prepareMeanHessian(stationary.R);
        ASSERT_TRUE(hessian);
        for (Eigen::Index k = 0; k < reference.cols(); ++k) {
            Eigen::VectorXd action;
            ASSERT_TRUE(
                hessian(Eigen::VectorXd::Unit(reference.cols(), k), action));
            matrix.col(k) = action;
        }
        if (stationary.G.norm() < 1e-10) break;
        stationary.R.row(0) -= matrix.completeOrthogonalDecomposition()
                                   .solve(stationary.G.row(0).transpose())
                                   .transpose();
    }
    ASSERT_LT(stationary.G.norm(), 1e-10);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
        0.5 * (matrix + matrix.transpose()));
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    ASSERT_LT(spectrum.eigenvalues()(1), 0.0);
    // A displacement along the second unstable mode gives the transverse
    // dimer force a positive force-norm slope while it descends in energy.
    gpr::Observation midpoint;
    midpoint.R =
        stationary.R + 0.002 * spectrum.eigenvectors().col(1).transpose();
    dimer.calculateApproximatePotential(midpoint);
    ASSERT_GT(midpoint.G.norm(), 2.0 * dimer.stop_citeria_dimer.force);
    if (below_tolerance) {
        dimer.stop_citeria_dimer.force = 1.2 * midpoint.G.norm();
        ASSERT_LT(midpoint.G.norm(), dimer.stop_citeria_dimer.force);
        ASSERT_GT(midpoint.G.norm(), dimer.surrogateForceTolerance(midpoint));
    }
    const auto action = dimer.previewFirstSurrogateAction(
        midpoint, spectrum.eigenvectors().col(0).transpose());
    ASSERT_TRUE(action.valid);
    ASSERT_LT(action.curvature, 0.0);
    ASSERT_EQ(action.proposal_action,
              atmd::DimerProposalGlobalizationAction::AcceptTrustedTrial);
    Eigen::VectorXd hstep;
    ASSERT_TRUE(dimer.getGPRModel()->calculateMeanHessianVectorDispatched(
        midpoint.R, (action.trial_positions - midpoint.R).row(0).transpose(),
        hstep));
    ASSERT_GT(midpoint.G.row(0).dot(hstep), 0.0);
    gpr::Observation accepted;
    accepted.R = action.trial_positions;
    dimer.calculateApproximatePotential(accepted);
    EXPECT_GT(accepted.G.norm(), midpoint.G.norm());
    EXPECT_EQ(action.residual_action,
              atmd::DimerResidualGlobalizationAction::AcceptTrial);
    EXPECT_EQ(dimer.getTotalForceCalls(), 0u);
}

TEST_F(AtomicDimerTest, TrustedGlobalDimerStepCanIncreaseResidual)
{
    verifyTrustedGlobalDimerStepCanIncreaseResidual();
}

TEST_F(AtomicDimerTest, SmallForceWithTwoUnstableModesKeepsTheGlobalStep)
{
    verifyTrustedGlobalDimerStepCanIncreaseResidual(true);
}

TEST_F(AtomicDimerTest, SurrogateNegativeModesAreClampedToIndexOne)
{
    verifySurrogateNegativeModesMeasuredBeforeTranslation();
}

TEST_F(AtomicDimerTest, FittedKernelRetainedUntilMeasuredRowsContradict)
{
    verifyFittedKernelRetainedUntilContradiction();
}

TEST_F(AtomicDimerTest, MeasuredRotationStopsAtTheOracleResolution)
{
    verifyMeasuredRotationStopsAtResolution();
}

TEST_F(AtomicDimerTest, MeasuredRotationIgnoresEnergyResolution)
{
    verifyMeasuredRotationIgnoresEnergyResolution();
}

// The rows a search measures can lie a few thousandths of an angstrom
// apart. They do not identify a length scale, so a refit drawn from them
// alone moves it on the priors. The fit holds the length scales its rows
// do not resolve, and the curvature the seed rows give at the center
// stays.
void AtomicDimerTest::verifyFootprintRefitKeepsTheMeasuredCurvature()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setDisableOutputNormalization(true);
    // Enough iterations that the subset fit converges on its own rows.
    model->setScgMaxIterationsForTesting(200);
    // Seed rows: the stencil around the reference geometry.
    const gpr::Observation seed = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(seed);
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.N_obs_init = seed.R.rows();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.stop_citeria_dimer.force = 0.0514221;
    // The search sits off the stationary point, where the forces it
    // measures are not small.
    gpr::Coord center = reference;
    center(0, 3) += 0.03;
    // The surrogate spectrum the dimer rotates on.
    const auto lowest_curvature = [&]() {
        return dimer
            .estimateLowestModeAndCurvatureFromGP(
                center, nullptr,
                atmd::AtomicDimer::SurrogateSpectrumRequest::Spectrum)
            .second;
    };
    const double before = lowest_curvature();
    ASSERT_LT(before, 0.0);
    gpr::Coord axis = gpr::Coord::Zero(1, reference.cols());
    axis(0, 3) = 1.0;
    axis(0, 6) = -1.0;
    axis.normalize();
    // Two rows the search measured 0.002 angstrom from the center, after a
    // rejected trial: the refit runs whatever the rows say.
    gpr::Observation measured;
    for (double step: {0.002, -0.002}) {
        gpr::Observation row;
        row.R = center;
        row.R(0, 4) += step;
        const auto [energy, gradient] = surface(row.R.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        measured.append(row);
    }
    dimer.all_obs.append(measured);
    dimer.refit_oracle_batch_ = measured;
    dimer.markObservedDataChanged();
    gpr::Observation witness;
    witness.R = measured.R.row(0);
    witness.G = measured.G.row(0);
    const Eigen::VectorXd theta_before = model->fittedKernelParameters();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    dimer.refitGPRModel(false, witness, axis, true);
    const std::string output =
        recoveryRootLog(testing::internal::GetCapturedStdout() +
                        testing::internal::GetCapturedStderr());
    EXPECT_NE(output.find("rejected force trial 1"), std::string::npos)
        << output;
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData()) << output;
    const double after = lowest_curvature();
    const Eigen::VectorXd theta_after = model->fittedKernelParameters();
    // The rows span less than one length scale, and with one pair type
    // that means none is resolved. The fit conditions at the fitted theta,
    // so the length scales and the signal variance keep their values, and
    // the curvature at the center stays the one the seed rows measured.
    EXPECT_NE(output.find("span less than one length scale"), std::string::npos)
        << output;
    ASSERT_EQ(theta_after.size(), theta_before.size());
    const Eigen::Index lengths = theta_before.size() - 1;
    EXPECT_TRUE((theta_after.tail(lengths).array() ==
                 theta_before.tail(lengths).array())
                    .all())
        << "before " << theta_before.transpose() << " after "
        << theta_after.transpose() << "\n"
        << output;
    EXPECT_NEAR(after, before, 0.5 * std::abs(before))
        << "before " << theta_before.transpose() << " after "
        << theta_after.transpose() << "\n"
        << output;
}

// Same footprint as verifyFootprintRefitKeepsTheMeasuredCurvature, but the
// search center is the reference. The pair spring is stationary there, so
// the two measured rows are a critical-point jet. Fitting magnSigma2 on
// that jet collapses it and the surrogate curvature goes flat. The refit
// must condition at the fitted theta instead.
void AtomicDimerTest::verifyStationaryFootprintRefitKeepsSignalVariance()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setDisableOutputNormalization(true);
    model->setScgMaxIterationsForTesting(200);
    const gpr::Observation seed = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(seed);
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.N_obs_init = seed.R.rows();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.stop_citeria_dimer.force = 0.0514221;
    const gpr::Coord center = reference;
    const auto lowest_curvature = [&]() {
        return dimer
            .estimateLowestModeAndCurvatureFromGP(
                center, nullptr,
                atmd::AtomicDimer::SurrogateSpectrumRequest::Spectrum)
            .second;
    };
    const double before = lowest_curvature();
    ASSERT_LT(before, 0.0);
    gpr::Coord axis = gpr::Coord::Zero(1, reference.cols());
    axis(0, 3) = 1.0;
    axis(0, 6) = -1.0;
    axis.normalize();
    gpr::Observation measured;
    for (double step: {0.002, -0.002}) {
        gpr::Observation row;
        row.R = center;
        row.R(0, 4) += step;
        const auto [energy, gradient] = surface(row.R.row(0).transpose());
        row.E = gpr::FieldMatrixd::Constant(1, 1, energy);
        row.G = gradient.transpose();
        measured.append(row);
    }
    dimer.all_obs.append(measured);
    dimer.refit_oracle_batch_ = measured;
    dimer.markObservedDataChanged();
    gpr::Observation witness;
    witness.R = measured.R.row(0);
    witness.G = measured.G.row(0);
    const Eigen::VectorXd theta_before = model->fittedKernelParameters();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    dimer.refitGPRModel(false, witness, axis, true);
    const std::string output =
        recoveryRootLog(testing::internal::GetCapturedStdout() +
                        testing::internal::GetCapturedStderr());
    EXPECT_NE(output.find("rejected force trial 1"), std::string::npos)
        << output;
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData()) << output;
    const double after = lowest_curvature();
    const Eigen::VectorXd theta_after = model->fittedKernelParameters();
    EXPECT_NE(output.find("span less than one length scale"), std::string::npos)
        << output;
    EXPECT_NE(output.find("conditioning at the fitted theta"),
              std::string::npos)
        << output;
    ASSERT_EQ(theta_after.size(), theta_before.size());
    EXPECT_TRUE((theta_after.array() == theta_before.array()).all())
        << "before " << theta_before.transpose() << " after "
        << theta_after.transpose() << "\n"
        << output;
    EXPECT_LT(after, 0.0) << output;
    EXPECT_NEAR(after, before, 0.5 * std::abs(before))
        << "before " << theta_before.transpose() << " after "
        << theta_after.transpose() << "\n"
        << output;
}

TEST_F(AtomicDimerTest, HyperparameterPoolFollowsTheSearchFootprint)
{
    verifyHyperparameterPoolFollowsTheFootprint();
}

TEST_F(AtomicDimerTest, FootprintRefitKeepsTheMeasuredCurvature)
{
    verifyFootprintRefitKeepsTheMeasuredCurvature();
}

TEST_F(AtomicDimerTest, StationaryFootprintRefitKeepsSignalVariance)
{
    verifyStationaryFootprintRefitKeepsSignalVariance();
}

TEST_F(AtomicDimerTest, FixedThetaRefreshConditionsWithoutRebuild)
{
    verifyFixedThetaRefreshConditionsWithoutRebuild();
}

TEST_F(AtomicDimerTest, StableFixedThetaRefreshConditionsWithoutRebuild)
{
    // The stable variance route used to retain a pre-conditioning factor for
    // the gradient while the mean used the appended-row factor.  Running the
    // same appended-force check through the route makes that stale-state
    // mismatch observable: the old result missed by 5.6e-2, versus the
    // physically derived 1e-3 force agreement used by the non-stable path.
    const StablePosteriorVarianceScope stable_variance(true);
    verifyFixedThetaRefreshConditionsWithoutRebuild();
}

TEST_F(AtomicDimerTest, FixedThetaRefreshUpdatesVarianceFootprint)
{
    verifyFixedThetaRefreshUpdatesVarianceFootprint();
}

TEST_F(AtomicDimerTest, FixedThetaRefreshPreservesVarianceSupport)
{
    verifyFixedThetaRefreshPreservesVarianceSupport();
}

void AtomicDimerTest::verifyMeasuredEscapeFloor()
{
    dimer.atoms_config.positions = gpr::Coord::Zero(1, 3);
    dimer.atoms_config.is_frozen.resize(1, 1);
    dimer.atoms_config.is_frozen.setConstant(MOVING_ATOM);
    dimer.atoms_config.atomicNrs.resize(1, 1);
    dimer.atoms_config.atomicNrs.setConstant(1);
    dimer.atoms_config.id.resize(1, 1);
    dimer.atoms_config.id.setZero();
    dimer.atoms_config.type.resize(1, 1);
    dimer.atoms_config.type.setZero();
    std::fill_n(dimer.atoms_config.cell, 9, 0.0);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1.0e-2;
    dimer.max_iter_new_pairs.setZero();
    dimer.ratio_at_limit = 0.0;
    const double separation = std::max(dimer.dimer_sep, 1.0e-3);
    const double floor = separation * 1.0e-3;
    const double step = 0.05;
    gpr::Observation midpoint;
    midpoint.R = gpr::Coord::Zero(1, 3);
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 3);
    const Eigen::VectorXd escape =
        (Eigen::VectorXd(3) << 1.0, 0.0, 0.0).finished();
    // Downhill only inside the floor, then a wide mode that falls at once.
    const double cases[][3] = {
        {1.0, 0.5 / ((0.1 * floor) * (0.1 * floor)), 0.0},
        {0.2, 1.0, 1.0},
    };
    for (const auto& spec: cases) {
        const double curvature = spec[0];
        const double quartic = spec[1];
        const bool expect_escape = spec[2] != 0.0;
        std::size_t calls = 0;
        double smallest = std::numeric_limits<double>::infinity();
        pot::PotentialWrapper oracle(
            [&](long, const double* positions, const int*, double* forces,
                double* energy, double*, const double*) {
                ++calls;
                const double q = positions[0];
                smallest = std::min(smallest, std::abs(q));
                const double q2 = q * q;
                *energy = -0.5 * curvature * q2 + quartic * q2 * q2;
                forces[0] = curvature * q - 4.0 * quartic * q2 * q;
                forces[1] = 0.0;
                forces[2] = 0.0;
            });
        gpr::Observation recovery = midpoint;
        testing::internal::CaptureStdout();
        testing::internal::CaptureStderr();
        const bool escaped = dimer.descendMeasuredNegativeMode(
            midpoint, escape, separation, step, oracle, recovery);
        const std::string output = testing::internal::GetCapturedStdout() +
                                   testing::internal::GetCapturedStderr();
        EXPECT_GT(calls, 0u);
        EXPECT_LE(calls, 40u);
        EXPECT_GT(smallest, floor);
        if (expect_escape) {
            EXPECT_TRUE(escaped);
            EXPECT_LT(recovery.E(0, 0), midpoint.E(0, 0));
            EXPECT_GT((recovery.R - midpoint.R).norm(), floor);
            EXPECT_NE(output.find("retaining the measured escape"),
                      std::string::npos)
                << output;
        } else {
            EXPECT_FALSE(escaped);
            EXPECT_TRUE(atmd::dimerGeometriesCoincide(recovery.R, midpoint.R));
            EXPECT_EQ(output.find("retaining the measured escape"),
                      std::string::npos)
                << output;
            EXPECT_NE(output.find("no escape retained"), std::string::npos)
                << output;
        }
    }
}

TEST_F(AtomicDimerTest, MeasuredEscapeHonorsTheSeparationFloor)
{
    verifyMeasuredEscapeFloor();
}

void AtomicDimerTest::verifyMeasuredEscapeCollectiveOwnership(
    bool root_moves, bool different_energy)
{
    initializeRecoveryCommunicator();
    int rank = 0;
#ifdef GPR_HAVE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    dimer.atoms_config.positions = gpr::Coord::Zero(1, 3);
    dimer.atoms_config.is_frozen.resize(1, 1);
    dimer.atoms_config.is_frozen.setConstant(MOVING_ATOM);
    dimer.atoms_config.atomicNrs.resize(1, 1);
    dimer.atoms_config.atomicNrs.setConstant(1);
    dimer.atoms_config.id.resize(1, 1);
    dimer.atoms_config.id.setZero();
    dimer.atoms_config.type.resize(1, 1);
    dimer.atoms_config.type.setZero();
    std::fill_n(dimer.atoms_config.cell, 9, 0.0);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.ratio_at_limit = 0.0;
    gpr::Observation midpoint;
    midpoint.R = gpr::Coord::Zero(1, 3);
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 3);
    Eigen::VectorXd escape = Eigen::VectorXd::Zero(3);
    // Different local proposals exercise both sides of the oracle branch.
    // A different reference energy independently exercises acceptance.
    escape(0) =
        different_energy ? 1.0 : ((rank == 0) == root_moves ? 1.0 : 0.0);
    if (different_energy && rank != 0) midpoint.E(0, 0) = -1.0;
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long, const double* positions, const int*,
                                     double* forces, double* energy, double*,
                                     const double*) {
        ++calls;
        const double q = positions[0];
        const double q2 = q * q;
        *energy = -0.1 * q2 + q2 * q2;
        forces[0] = 0.2 * q - 4.0 * q2 * q;
        forces[1] = 0.0;
        forces[2] = 0.0;
    });
    gpr::Observation recovery = midpoint;
    const bool escaped = dimer.descendMeasuredNegativeMode(
        midpoint, escape, 0.01, 0.05, oracle, recovery);
    EXPECT_EQ(escaped, root_moves);
    EXPECT_EQ(totalRecoveryCalls(calls), root_moves ? 4u : 0u);
    EXPECT_EQ(dimer.getNumEvaluations(), root_moves ? 4u : 0u);
    EXPECT_EQ(dimer.all_obs.R.rows(), root_moves ? 4 : 0);
    if (root_moves) {
        // The quartic decreases at -0.05, -0.1, -0.2 and rises at -0.4.
        EXPECT_DOUBLE_EQ(recovery.R(0, 0), -0.2);
        EXPECT_NEAR(recovery.E(0, 0), -0.0024, 1.0e-16);
        EXPECT_NEAR(recovery.G(0, 0), 0.008, 1.0e-16);
        for (Eigen::Index row = 0; row < 4; ++row)
            EXPECT_DOUBLE_EQ(dimer.all_obs.R(row, 0), -0.05 * (1u << row));
    } else {
        EXPECT_TRUE(atmd::dimerGeometriesCoincide(recovery.R, midpoint.R));
    }
}

TEST_F(AtomicDimerTest, MeasuredEscapeUsesRootGeometryOnEveryRank)
{
    verifyMeasuredEscapeCollectiveOwnership(true);
}

TEST_F(AtomicDimerTest, MeasuredEscapeSkipsRootCoincidenceOnEveryRank)
{
    verifyMeasuredEscapeCollectiveOwnership(false);
}

TEST_F(AtomicDimerTest, MeasuredEscapeUsesRootAcceptanceOnEveryRank)
{
    verifyMeasuredEscapeCollectiveOwnership(true, true);
}

void AtomicDimerTest::verifyExecuteRejectsIncorrectAtoms()
{
    dimer.final_converged_ = true;
    dimer.relaxation_termination_reason_ =
        atmd::DimerRelaxationTerminationReason::ForceConverged;
    dimer.atoms_config.positions = gpr::Coord::Zero(1, 3);
    dimer.atoms_config.atoms_mov.positions.resize(0, 0);
    dimer.atoms_config.atoms_froz_active.type.resize(0, 0);
    int calls = 0;
    pot::PotentialWrapper oracle([&](long, const double*, const int*, double*,
                                     double*, double*,
                                     const double*) { ++calls; });
    dimer.execute(oracle);
    EXPECT_EQ(calls, 0);
    EXPECT_FALSE(dimer.getConverged());
    EXPECT_EQ(
        dimer.getRelaxationTerminationReason(),
        atmd::DimerRelaxationTerminationReason::InvalidAtomsConfiguration);
}

TEST_F(AtomicDimerTest, ExecuteRejectsIncorrectAtomsConfiguration)
{
    verifyExecuteRejectsIncorrectAtoms();
}

void AtomicDimerTest::verifyTransverseRefinementHardCase(double gradient)
{
    initializeRecoveryCommunicator();
    gpr::Coord reference(1, 9);
    reference << 1.0, 0.0, 0.0, -0.5, std::sqrt(0.75), 0.0, -0.5,
        -std::sqrt(0.75), 0.0;
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.max_iter_new_pairs.setZero();
    dimer.transition_param.max_step_length = 0.1;
    dimer.stop_citeria_dimer.force = 1e-6;
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Ones();
    const Eigen::Index dof = reference.cols();
    Eigen::VectorXd v = reference.row(0).transpose();
    Eigen::VectorXd w = v;
    Eigen::VectorXd u = Eigen::VectorXd::Zero(dof);
    for (Eigen::Index atom = 0; atom < 3; ++atom) {
        w(3 * atom + 1) *= -1.0;
        u(3 * atom) = reference(0, 3 * atom + 1);
        u(3 * atom + 1) = reference(0, 3 * atom);
    }
    v.normalize();
    w.normalize();
    u.normalize();
    // Breathing and anisotropic stretching stay perpendicular to rigid
    // motion throughout the transverse walk on this equilateral geometry.
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    ASSERT_EQ(physical.cols(), 3);
    ASSERT_LT((v - physical * (physical.transpose() * v)).norm(), 1e-12);
    ASSERT_LT((w - physical * (physical.transpose() * w)).norm(), 1e-12);
    ASSERT_LT((u - physical * (physical.transpose() * u)).norm(), 1e-12);
    constexpr double a = 1.0, b = 0.02, quartic = 0.1, stiff = 2.0;
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const Eigen::VectorXd d = x - reference.row(0).transpose();
        const double t = v.dot(d), s = w.dot(d), r = u.dot(d);
        *energy = -0.5 * a * t * t + gradient * s - 0.5 * b * s * s +
                  0.25 * quartic * s * s * s * s + 0.5 * stiff * r * r;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -(-a * t * v + (gradient - b * s + quartic * s * s * s) * w +
              stiff * r * u);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, dof);
    midpoint.G.row(0) = gradient * w.transpose();
    dimer.middle_point_final = midpoint;
    const Eigen::MatrixXd hessian = -a * v * v.transpose() -
                                    b * w * w.transpose() +
                                    stiff * u * u.transpose();

    ASSERT_TRUE(dimer.refineSaddleFromMeasuredHessian(hessian, oracle));
    EXPECT_TRUE(dimer.lastRefinementReachedIndexOne());
    const gpr::Observation point = dimer.middle_point_init;
    ASSERT_EQ(point.R.rows(), 1);
    const Eigen::VectorXd d = (point.R.row(0) - reference.row(0)).transpose();
    const double s = w.dot(d);
    EXPECT_NEAR(std::abs(s), std::sqrt(b / quartic), 2e-4);
    EXPECT_NEAR(v.dot(d), 0.0, 1e-6);
    EXPECT_NEAR(u.dot(d), 0.0, 1e-6);
    EXPECT_LE(dimer.forceNormForConvergence(point.R.row(0), point.G.row(0)),
              dimer.stop_citeria_dimer.force);
    const double transverse_curvature = -b + 3.0 * quartic * s * s;
    EXPECT_GT(transverse_curvature, 0.0);
    const Eigen::MatrixXd endpoint_hessian =
        -a * v * v.transpose() + transverse_curvature * w * w.transpose() +
        stiff * u * u.transpose();
    const Eigen::MatrixXd endpoint_basis =
        gpr::optim::physicalCurvatureBasis(point.R, dimer.atoms_config);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
        endpoint_basis.transpose() * endpoint_hessian * endpoint_basis);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    ASSERT_EQ(spectrum.eigenvalues().size(), 3);
    EXPECT_LT(spectrum.eigenvalues()(0), -0.5);
    EXPECT_GT(spectrum.eigenvalues()(1), 0.01);
    ASSERT_EQ(dimer.orient_init.size(), dof);
    EXPECT_NEAR(dimer.orient_init.norm(), 1.0, 1e-12);
    EXPECT_GT(std::abs(dimer.orient_init.row(0).dot(v)), 0.999);
    EXPECT_LT(std::abs(dimer.orient_init.row(0).dot(w)), 1e-3);
    const auto measured = totalRecoveryCalls(calls);
    EXPECT_GT(measured, 0u);
    EXPECT_LE(measured, 16u);
}

TEST_F(AtomicDimerTest, TransverseRefinementResolvesTinyGradient)
{
    verifyTransverseRefinementHardCase(1e-12);
}

TEST_F(AtomicDimerTest, TransverseRefinementLeavesZeroGradientIndexTwoPoint)
{
    verifyTransverseRefinementHardCase(0.0);
}

void AtomicDimerTest::verifyRefinementRejectsInaccurateTrialBelowFloor()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.max_iter_new_pairs.setZero();
    dimer.transition_param.max_step_length = 0.4;
    dimer.stop_citeria_dimer.force = 1e-6;
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Ones();
    constexpr double floor = -0.1;
    dimer.setSaddleEnergyFloor(floor);
    const Eigen::Index dof = reference.cols();

    // Uniform dilation preserves the rigid-motion complement along the
    // path. The quartic has a minimum-like origin and an index-one saddle
    // near t = 0.101, with all orthogonal coordinates in a stiff well.
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (Eigen::Index atom = 0; atom < dof / 3; ++atom)
        centre += reference.row(0).segment<3>(3 * atom).transpose();
    centre /= static_cast<double>(dof / 3);
    Eigen::VectorXd breathing = reference.row(0).transpose();
    for (Eigen::Index atom = 0; atom < dof / 3; ++atom)
        breathing.segment<3>(3 * atom) -= centre;
    const Eigen::VectorXd v = breathing.normalized();
    constexpr double gradient = 1e-3, k = 0.5, q = 50.0, stiff = 2.0;
    const Eigen::MatrixXd transverse =
        Eigen::MatrixXd::Identity(dof, dof) - v * v.transpose();
    const Eigen::MatrixXd hessian = k * v * v.transpose() + stiff * transverse;
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G.resize(1, dof);
    midpoint.G.row(0) = gradient * v.transpose();
    dimer.middle_point_final = midpoint;
    dimer.middle_point_init = midpoint;
    const auto rows = dimer.all_obs.R.rows();
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd d =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n) -
            reference.row(0).transpose();
        const double t = v.dot(d);
        const Eigen::VectorXd orthogonal = d - t * v;
        *energy = gradient * t + 0.5 * k * t * t - 0.25 * q * t * t * t * t +
                  0.5 * stiff * orthogonal.squaredNorm();
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -((gradient + k * t - q * t * t * t) * v + stiff * orthogonal);
        if (calls == 1) {
            // The radius is 0.4: the true change is -0.2796 while the
            // local quadratic predicts +0.0404, so the trial contracts.
            EXPECT_NEAR(d.norm(), 0.4, 1e-12);
            EXPECT_LT(*energy, floor);
        }
        EXPECT_EQ(dimer.all_obs.R.rows(), rows);
        EXPECT_TRUE(
            (dimer.middle_point_init.R.array() == reference.array()).all());
    });

    ASSERT_TRUE(dimer.refineSaddleFromMeasuredHessian(hessian, oracle));
    EXPECT_TRUE(dimer.lastRefinementReachedIndexOne());
    const gpr::Observation point = dimer.middle_point_init;
    ASSERT_EQ(point.R.rows(), 1);
    const Eigen::VectorXd displacement =
        (point.R.row(0) - reference.row(0)).transpose();
    const double t = v.dot(displacement);
    double saddle = std::sqrt(k / q);
    for (int iteration = 0; iteration < 10; ++iteration)
        saddle -= (gradient + k * saddle - q * saddle * saddle * saddle) /
                  (k - 3.0 * q * saddle * saddle);
    EXPECT_NEAR(t, saddle, 1e-5);
    EXPECT_LT((displacement - t * v).norm(), 1e-10);
    EXPECT_GE(point.E(0, 0), floor);
    EXPECT_LE(dimer.forceNormForConvergence(point.R.row(0), point.G.row(0)),
              dimer.stop_citeria_dimer.force);
    const Eigen::MatrixXd final_hessian =
        (k - 3.0 * q * t * t) * v * v.transpose() + stiff * transverse;
    const Eigen::MatrixXd final_basis =
        gpr::optim::physicalCurvatureBasis(point.R, dimer.atoms_config);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> final_spectrum(
        final_basis.transpose() * final_hessian * final_basis);
    ASSERT_EQ(final_spectrum.info(), Eigen::Success);
    ASSERT_EQ(final_spectrum.eigenvalues().size(), 3);
    EXPECT_LT(final_spectrum.eigenvalues()(0), 0.0);
    EXPECT_GT(final_spectrum.eigenvalues()(1), 0.0);
    EXPECT_EQ(dimer.all_obs.R.rows(), rows + 1);
    EXPECT_GT(totalRecoveryCalls(calls), 1u);
    EXPECT_LE(totalRecoveryCalls(calls), static_cast<std::size_t>(4 * dof));
}

TEST_F(AtomicDimerTest, RefinementRejectsInaccurateTrialBelowSaddleEnergyFloor)
{
    verifyRefinementRejectsInaccurateTrialBelowFloor();
}

void AtomicDimerTest::verifyRefinementHonoursEveryOracleProbeBudget()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.transition_param.max_step_length = 0.1;
    dimer.stop_citeria_dimer.force = 0.025;
    dimer.max_iter_new_pairs.outer = 300;
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Ones();
    ASSERT_EQ(dimer.getNumEvaluations(), 0);
    dimer.setMaxOracleCalls(2);
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    ASSERT_EQ(physical.cols(), 3);
    const Eigen::VectorXd v = physical.col(0).normalized();
    const Eigen::VectorXd w = physical.col(1).normalized();
    const Eigen::VectorXd u = physical.col(2).normalized();
    constexpr double a = 1.0, b = 1e-3, K = 2.0, eps = 0.02, stiff = 2.0;
    const Eigen::MatrixXd true_hessian = -a * v * v.transpose() +
                                         K * w * w.transpose() +
                                         stiff * u * u.transpose();
    const Eigen::MatrixXd model = -a * v * v.transpose() -
                                  eps * w * w.transpose() +
                                  stiff * u * u.transpose();
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const Eigen::VectorXd displacement = x - reference.row(0).transpose();
        *energy = b * w.dot(displacement) +
                  0.5 * displacement.dot(true_hessian * displacement);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -(b * w + true_hessian * displacement);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = b * w.transpose();
    dimer.middle_point_final = midpoint;
    const gpr::Observation start = dimer.middle_point_init;
    const gpr::Coord orientation = dimer.orient_init;
    const gpr::Observation training = dimer.all_obs;
    const auto model_epoch = dimer.gpr_model->factorEpoch();
    const bool full_refit = dimer.curvature_requires_full_refit_;

    // The wrong soft curvature rejects the first trial. Two steering-mode
    // measurements are requested at that same origin, but only one fits
    // within the caller's remaining oracle budget.
    EXPECT_FALSE(dimer.refineSaddleFromMeasuredHessian(model, oracle));
    EXPECT_EQ(totalRecoveryCalls(calls), 2u);
    EXPECT_EQ(dimer.getNumEvaluations(), 2);
    EXPECT_FALSE(dimer.lastRefinementReachedIndexOne());
    EXPECT_EQ(dimer.all_obs.R, training.R);
    EXPECT_EQ(dimer.all_obs.E, training.E);
    EXPECT_EQ(dimer.all_obs.G, training.G);
    EXPECT_EQ(dimer.middle_point_init.R, start.R);
    EXPECT_EQ(dimer.middle_point_init.E, start.E);
    EXPECT_EQ(dimer.middle_point_init.G, start.G);
    EXPECT_EQ(dimer.orient_init, orientation);
    EXPECT_EQ(dimer.gpr_model->factorEpoch(), model_epoch);
    EXPECT_EQ(dimer.curvature_requires_full_refit_, full_refit);

    // Keep the geometry while removing its energy witness, so origin
    // acquisition must consult the exhausted budget as well.
    dimer.middle_point_final.E.resize(0, 0);
    dimer.last_refinement_reached_index_one_ = true;
    const auto measured = totalRecoveryCalls(calls);
    EXPECT_FALSE(dimer.refineSaddleFromMeasuredHessian(model, oracle));
    EXPECT_EQ(totalRecoveryCalls(calls), measured);
    EXPECT_FALSE(dimer.lastRefinementReachedIndexOne());
    EXPECT_EQ(dimer.getNumEvaluations(), 2);
    EXPECT_EQ(dimer.all_obs.R, training.R);
    EXPECT_EQ(dimer.all_obs.E, training.E);
    EXPECT_EQ(dimer.all_obs.G, training.G);
    EXPECT_EQ(dimer.middle_point_init.R, start.R);
    EXPECT_EQ(dimer.orient_init, orientation);
    EXPECT_EQ(dimer.gpr_model->factorEpoch(), model_epoch);
    EXPECT_EQ(dimer.curvature_requires_full_refit_, full_refit);
}

TEST_F(AtomicDimerTest, RefinementStopsBeforeAnyOracleProbeExceedsItsBudget)
{
    verifyRefinementHonoursEveryOracleProbeBudget();
}

void AtomicDimerTest::verifyIndexOneRefinementRefreshHonoursOracleBudget()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.transition_param.max_step_length = 0.1;
    dimer.stop_citeria_dimer.force = 0.025;
    dimer.max_iter_new_pairs.outer = 300;
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Ones();
    ASSERT_EQ(dimer.getNumEvaluations(), 0);
    dimer.setMaxOracleCalls(2);
    const Eigen::Index dof = reference.cols();
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    ASSERT_EQ(physical.cols(), 3);
    const Eigen::VectorXd v = physical.col(0).normalized();
    const Eigen::VectorXd w = physical.col(1).normalized();
    const Eigen::VectorXd u = physical.col(2).normalized();
    constexpr double a = 1.0, b = 1e-3, eps = 0.02, stiff = 2.0;
    const Eigen::MatrixXd hessian = -a * v * v.transpose() +
                                    eps * w * w.transpose() +
                                    stiff * u * u.transpose();
    const double distance =
        2.0 * b / (eps + std::sqrt(eps * eps + 4.0 * b * b));
    ASSERT_LT(distance, dimer.transition_param.max_step_length);
    std::size_t calls = 0;
    Eigen::MatrixXd queries = Eigen::MatrixXd::Zero(2, dof);
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const auto query = dimer.getNumEvaluations();
        if (query < 2) queries.row(query) = x.transpose();
        ++calls;
        const Eigen::VectorXd displacement = x - reference.row(0).transpose();
        *energy = b * w.dot(displacement) +
                  0.5 * displacement.dot(hessian * displacement);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -(b * w + hessian * displacement);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = b * w.transpose();
    dimer.middle_point_final = midpoint;
    const Eigen::Index training_rows = dimer.all_obs.R.rows();
    const auto model_epoch = dimer.gpr_model->factorEpoch();

    // The exact index-one quadratic accepts its unclamped RFO step. Its
    // force is inside tolerance, so the model's index requires a measured
    // steering-mode refresh; the budget permits only the first probe.
    ASSERT_TRUE(dimer.refineSaddleFromMeasuredHessian(hessian, oracle));
    ASSERT_EQ(totalRecoveryCalls(calls), 2u);
    EXPECT_EQ(dimer.getNumEvaluations(), 2);
#ifdef GPR_HAVE_MPI
    MPI_Allreduce(MPI_IN_PLACE, queries.data(),
                  static_cast<int>(queries.size()), MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
#endif
    const Eigen::VectorXd first_displacement =
        (queries.row(0) - reference.row(0)).transpose();
    EXPECT_NEAR(first_displacement.norm(), distance, 1e-12);
    EXPECT_LT((first_displacement + distance * w).norm(), 1e-12);
    EXPECT_NEAR((queries.row(1) - queries.row(0)).norm(), dimer.dimer_sep,
                1e-12);
    const gpr::Observation retained = dimer.middle_point_init;
    ASSERT_EQ(retained.R.rows(), 1);
    EXPECT_EQ(retained.R.row(0), queries.row(0));
    EXPECT_NEAR((retained.R - reference).norm(), distance, 1e-12);
    EXPECT_NEAR(retained.E(0, 0),
                -b * distance + 0.5 * eps * distance * distance, 1e-14);
    EXPECT_LT((retained.G.row(0) - (b - eps * distance) * w.transpose()).norm(),
              1e-12);
    EXPECT_LE(
        dimer.forceNormForConvergence(retained.R.row(0), retained.G.row(0)),
        dimer.stop_citeria_dimer.force);
    EXPECT_FALSE(dimer.lastRefinementReachedIndexOne());
    ASSERT_EQ(dimer.all_obs.R.rows(), training_rows + 1);
    EXPECT_EQ(dimer.all_obs.R.row(training_rows), retained.R.row(0));
    EXPECT_EQ(dimer.all_obs.E.row(training_rows), retained.E.row(0));
    EXPECT_EQ(dimer.all_obs.G.row(training_rows), retained.G.row(0));
    EXPECT_EQ(dimer.gpr_model->factorEpoch(), model_epoch);
    EXPECT_TRUE(dimer.curvature_requires_full_refit_);
}

TEST_F(AtomicDimerTest,
       ForceConvergedRefinementStopsPartwayThroughItsRefreshBudget)
{
    verifyIndexOneRefinementRefreshHonoursOracleBudget();
}

void AtomicDimerTest::verifyMeasuredRefreshKeepsUnmeasuredCurvature()
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.transition_param.max_step_length = 0.05;
    dimer.stop_citeria_dimer.force = 0.02;
    dimer.max_iter_new_pairs.outer = 10;
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Ones();
    std::fill_n(dimer.atoms_config.cell, 9, 0.0);
    dimer.atoms_config.cell[0] = dimer.atoms_config.cell[4] =
        dimer.atoms_config.cell[8] = 40.0;
    const Eigen::Index dof = reference.cols();
    const Eigen::MatrixXd physical =
        gpr::optim::massWeightedPhysicalCurvatureBasis(reference,
                                                       dimer.atoms_config);
    ASSERT_EQ(physical.cols(), 6);
    Eigen::MatrixXd prior = Eigen::MatrixXd::Identity(6, 6);
    prior(0, 0) = -10.0;
    prior(1, 1) = 0.05;
    prior(2, 2) = 0.1;
    Eigen::MatrixXd exact = prior;
    exact(0, 0) = -11.0;
    exact(0, 2) = exact(2, 0) = 1.0;
    const Eigen::MatrixXd hessian = physical * exact * physical.transpose();
    const Eigen::VectorXd gradient = 0.01 * physical.col(1);
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const Eigen::VectorXd displacement = x - reference.row(0).transpose();
        *energy = gradient.dot(displacement) +
                  0.5 * displacement.dot(hessian * displacement);
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -(gradient + hessian * displacement);
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gradient.transpose();
    dimer.middle_point_final = midpoint;

    // The first step lies in a direction the prior already measures.
    // Its two fresh steering actions identify the exact index-one model;
    // their completion preserves the positive unmeasured complement.
    ASSERT_TRUE(dimer.refineSaddleFromMeasuredHessian(
        physical * prior * physical.transpose(), oracle));
    EXPECT_TRUE(dimer.lastRefinementReachedIndexOne());
    EXPECT_EQ(totalRecoveryCalls(calls), 3u);
    EXPECT_EQ(dimer.getNumEvaluations(), 3);
    const gpr::Observation retained = dimer.middle_point_init;
    EXPECT_LE(dimer.forceNormForConvergence(retained),
              dimer.stop_citeria_dimer.force);
    EXPECT_NEAR((retained.R - reference).norm(), 0.05, 1e-12);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(exact);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    EXPECT_LT(spectrum.eigenvalues()(0), 0.0);
    EXPECT_GT(spectrum.eigenvalues()(1), 0.0);
    const Eigen::VectorXd mode = physical * spectrum.eigenvectors().col(0);
    EXPECT_GT(std::abs(dimer.orient_init.row(0).dot(mode)), 0.99);
    EXPECT_NEAR(std::abs(dimer.orient_init.row(0).dot(mode)), 1.0, 1e-12);
}

TEST_F(AtomicDimerTest, MeasuredRefreshKeepsUnmeasuredCurvature)
{
    verifyMeasuredRefreshKeepsUnmeasuredCurvature();
}

void AtomicDimerTest::verifyOwnedCurvatureProbes(bool check_budget,
                                                 bool owner_failure)
{
    initializeRecoveryCommunicator();
    int rank = 0;
    int ranks = 1;
#ifdef GPR_HAVE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
#endif
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    for (auto& lattice_vector: dimer.cell_dimensions)
        lattice_vector.setZero();
    for (Eigen::Index axis = 0; axis < 3; ++axis)
        dimer.cell_dimensions[axis](axis) = 30.0;
    std::fill_n(dimer.atoms_config.cell, 9, 0.0);
    dimer.atoms_config.atomic_masses = Eigen::Vector3d::Ones();
    dimer.E_zero_level = gpr::FieldMatrixd::Constant(1, 1, 0x1p40);
    dimer.middle_point_init.R = reference;
    dimer.middle_point_init.E = gpr::FieldMatrixd::Constant(1, 1, -31.25);
    dimer.middle_point_init.G =
        gpr::Coord::Constant(1, reference.cols(), 0.0625);
    dimer.middle_point_final = dimer.middle_point_init;
    dimer.orient_final = dimer.orient_init;
    dimer.curvature_final = -0.5;
    dimer.final_converged_ = true;
    dimer.last_refinement_reached_index_one_ = true;
    dimer.all_obs = dimer.middle_point_init;
    dimer.markObservedDataChanged();
    dimer.setOracleBatchChunk(0);

    const gpr::Observation training = dimer.all_obs;
    const gpr::Observation initial = dimer.middle_point_init;
    const gpr::Observation final = dimer.middle_point_final;
    const gpr::Coord initial_orientation = dimer.orient_init;
    const gpr::Coord final_orientation = dimer.orient_final;
    const auto energy_zero = dimer.E_zero_level;
    const auto factor_epoch = dimer.gpr_model->factorEpoch();
    const bool full_refit = dimer.curvature_requires_full_refit_;
    const auto expect_unchanged = [&]() {
        EXPECT_EQ(dimer.all_obs.R, training.R);
        EXPECT_EQ(dimer.all_obs.E, training.E);
        EXPECT_EQ(dimer.all_obs.G, training.G);
        EXPECT_EQ(dimer.middle_point_init.R, initial.R);
        EXPECT_EQ(dimer.middle_point_init.E, initial.E);
        EXPECT_EQ(dimer.middle_point_init.G, initial.G);
        EXPECT_EQ(dimer.middle_point_final.R, final.R);
        EXPECT_EQ(dimer.middle_point_final.E, final.E);
        EXPECT_EQ(dimer.middle_point_final.G, final.G);
        EXPECT_EQ(dimer.orient_init, initial_orientation);
        EXPECT_EQ(dimer.orient_final, final_orientation);
        EXPECT_EQ(dimer.E_zero_level, energy_zero);
        EXPECT_EQ(dimer.gpr_model->factorEpoch(), factor_epoch);
        EXPECT_EQ(dimer.curvature_requires_full_refit_, full_refit);
        EXPECT_DOUBLE_EQ(dimer.curvature_final, -0.5);
        EXPECT_TRUE(dimer.final_converged_);
        EXPECT_TRUE(dimer.last_refinement_reached_index_one_);
        EXPECT_EQ(dimer.getOracleBatchChunk(), 0);
    };
    const auto expect_collective_result = [&](bool actual, bool expected) {
        int minimum = actual ? 1 : 0;
        int maximum = minimum;
#ifdef GPR_HAVE_MPI
        MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
#endif
        EXPECT_EQ(minimum, expected ? 1 : 0);
        EXPECT_EQ(maximum, expected ? 1 : 0);
        return minimum == (expected ? 1 : 0) && maximum == (expected ? 1 : 0);
    };

    gpr::Coord positions(4, reference.cols());
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        positions.row(row) = reference;
        positions(row, 0) = static_cast<double>(row + 1);
    }
    gpr::Coord proposed = positions;
    if (rank != 0) {
        if (rank % 2 == 1)
            proposed.resize(0, 0);
        else
            proposed = gpr::Coord::Constant(
                1, 1, std::numeric_limits<double>::quiet_NaN());
    }
    gpr::Observation expected;
    expected.R = positions;
    expected.E.resize(4, 1);
    expected.G.resize(4, reference.cols());
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        expected.E(row, 0) = 0x1p20 + 0.125 * positions(row, 0);
        for (Eigen::Index col = 0; col < positions.cols(); ++col)
            expected.G(row, col) =
                col == 2 ? -0.0
                         : static_cast<double>(col + 1) * positions(row, col);
    }

    std::size_t scalar_calls = 0;
    std::size_t batch_calls = 0;
    std::array<std::size_t, 4> hits{};
    pot::PotentialWrapper oracle(
        [&](long n, const double* point, const int* numbers, double* forces,
            double* energy, double*, const double* box) {
            ++scalar_calls;
            EXPECT_EQ(n, 3);
            if (n != 3) throw std::runtime_error("incorrect probe composition");
            const int row = static_cast<int>(point[0]) - 1;
            EXPECT_GE(row, 0);
            EXPECT_LT(row, 4);
            if (row < 0 || row >= 4)
                throw std::runtime_error("incorrect probe geometry");
            ++hits[static_cast<std::size_t>(row)];
            for (Eigen::Index col = 0; col < positions.cols(); ++col) {
                EXPECT_EQ(std::bit_cast<std::uint64_t>(point[col]),
                          std::bit_cast<std::uint64_t>(positions(row, col)));
                EXPECT_DOUBLE_EQ(box[col], col % 4 == 0 ? 30.0 : 0.0);
            }
            for (long atom = 0; atom < n; ++atom)
                EXPECT_EQ(numbers[atom], 1);
            if (owner_failure && row == 1)
                throw std::runtime_error("refused second probe geometry");
            *energy = expected.E(row, 0);
            for (Eigen::Index col = 0; col < positions.cols(); ++col)
                forces[col] = -expected.G(row, col);
        });
    oracle.setForceBatch(pot::PotentialWrapper::ForceBatchFn(
        [&](long, std::size_t, const double*, const int*, double*, double*,
            const double*) {
            ++batch_calls;
            throw std::runtime_error("curvature probes require scalar calls");
        }));

    const auto expect_empty = [](const gpr::Observation& raw) {
        EXPECT_EQ(raw.R.size(), 0);
        EXPECT_EQ(raw.E.size(), 0);
        EXPECT_EQ(raw.G.size(), 0);
    };
    const auto expect_raw = [&](const gpr::Observation& raw) {
        ASSERT_EQ(raw.R.rows(), expected.R.rows());
        ASSERT_EQ(raw.R.cols(), expected.R.cols());
        ASSERT_EQ(raw.E.rows(), expected.E.rows());
        ASSERT_EQ(raw.E.cols(), expected.E.cols());
        ASSERT_EQ(raw.G.rows(), expected.G.rows());
        ASSERT_EQ(raw.G.cols(), expected.G.cols());
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(raw.E(row, 0)),
                      std::bit_cast<std::uint64_t>(expected.E(row, 0)));
            for (Eigen::Index col = 0; col < positions.cols(); ++col) {
                EXPECT_EQ(std::bit_cast<std::uint64_t>(raw.R(row, col)),
                          std::bit_cast<std::uint64_t>(expected.R(row, col)));
                EXPECT_EQ(std::bit_cast<std::uint64_t>(raw.G(row, col)),
                          std::bit_cast<std::uint64_t>(expected.G(row, col)));
            }
        }
    };

    ASSERT_EQ(dimer.getNumEvaluations(), 0);
    gpr::Observation raw = expected;
    if (check_budget) {
        dimer.setMaxOracleCalls(3);
        const bool measured =
            dimer.measureCurvatureProbes(proposed, oracle, raw);
        ASSERT_TRUE(expect_collective_result(measured, false));
        expect_empty(raw);
        EXPECT_EQ(totalRecoveryCalls(scalar_calls), 0u);
        EXPECT_EQ(dimer.getNumEvaluations(), 0);
        expect_unchanged();
        dimer.setMaxOracleCalls(4);
        raw = expected;
    }

    const bool measured = dimer.measureCurvatureProbes(proposed, oracle, raw);
    ASSERT_TRUE(expect_collective_result(measured, !owner_failure));
    const std::uint64_t attempts = owner_failure ? (ranks == 1   ? 2u
                                                    : ranks == 2 ? 3u
                                                                 : 4u)
                                                 : 4u;
    EXPECT_EQ(totalRecoveryCalls(scalar_calls), attempts);
    EXPECT_EQ(dimer.getNumEvaluations(), attempts);
    EXPECT_EQ(totalRecoveryCalls(batch_calls), 0u);
    for (std::size_t row = 0; row < hits.size(); ++row) {
        const std::uint64_t expected_hits = !owner_failure || row < 2 ||
                                                    (row == 2 && ranks > 1) ||
                                                    (row == 3 && ranks > 2)
                                                ? 1u
                                                : 0u;
        EXPECT_EQ(totalRecoveryCalls(hits[row]), expected_hits);
    }
    if (owner_failure)
        expect_empty(raw);
    else
        expect_raw(raw);
    expect_unchanged();

    if (check_budget) {
        // Both exhausted and insufficient remaining budgets refuse the batch.
        for (const gpr::Index_t limit: {4u, 7u}) {
            dimer.setMaxOracleCalls(limit);
            raw = expected;
            const bool more =
                dimer.measureCurvatureProbes(proposed, oracle, raw);
            ASSERT_TRUE(expect_collective_result(more, false));
            expect_empty(raw);
            EXPECT_EQ(totalRecoveryCalls(scalar_calls), 4u);
            EXPECT_EQ(dimer.getNumEvaluations(), 4);
            expect_unchanged();
        }
        dimer.setMaxOracleCalls(0);
        // A single participant's frozen context refuses every participant.
        if (rank == (ranks > 1 ? 1 : 0))
            dimer.atoms_config.is_frozen(0, 0) = FROZEN_ATOM;
        raw = expected;
        const bool frozen = dimer.measureCurvatureProbes(proposed, oracle, raw);
        ASSERT_TRUE(expect_collective_result(frozen, false));
        expect_empty(raw);
        EXPECT_EQ(totalRecoveryCalls(scalar_calls), 4u);
        EXPECT_EQ(dimer.getNumEvaluations(), 4);
        expect_unchanged();
        dimer.atoms_config.is_frozen(0, 0) = MOVING_ATOM;
    }
}

TEST_F(AtomicDimerTest, CurvatureProbesUseOneOwnedScalarAcquisition)
{
    verifyOwnedCurvatureProbes(false, false);
}

TEST_F(AtomicDimerTest, CurvatureProbesReserveWholeBatchBudget)
{
    verifyOwnedCurvatureProbes(true, false);
}

TEST_F(AtomicDimerTest, CurvatureProbeOwnerFailureIsCollective)
{
    verifyOwnedCurvatureProbes(false, true);
}

TEST(RestrictedPartitionedRfoTest, RestrictsBothPartitionsWithOneScaling)
{
    const Eigen::Vector2d curvature(-0.07, -0.001);
    const Eigen::Vector2d gradient(0.004, 0.004);
    constexpr double radius = 0.05;
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix2d::Identity(), radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 2);
    ASSERT_EQ(result.cartesian_step.size(), 2);
    EXPECT_TRUE(result.boundary);
    EXPECT_FALSE(result.hard_case);
    EXPECT_LE(result.cartesian_step.norm(), radius);
    EXPECT_NEAR(result.cartesian_step.norm(), radius, 1e-12);
    EXPECT_LT((result.cartesian_step - result.eigen_step).norm(), 1e-14);
    EXPECT_NEAR(result.eigen_step(0), 0.02871954, 1e-8);
    EXPECT_NEAR(result.eigen_step(1), -0.04092906, 1e-8);

    // Each partition obeys (b - alpha * g.s) s = -g. The two
    // independently recovered scalings must describe the same step.
    const double up_shift = curvature(0) + gradient(0) / result.eigen_step(0);
    const double down_shift = curvature(1) + gradient(1) / result.eigen_step(1);
    const double up_alpha = up_shift / (gradient(0) * result.eigen_step(0));
    const double down_alpha = down_shift / (gradient(1) * result.eigen_step(1));
    EXPECT_GT(up_shift, 0.0);
    EXPECT_LT(down_shift, curvature(1));
    EXPECT_NEAR(up_alpha, down_alpha, 1e-8 * up_alpha);
    EXPECT_NEAR(up_alpha, result.scaling * result.scaling, 1e-8 * up_alpha);
    EXPECT_NEAR(up_alpha, 603.0561, 1e-3);

    const double raw_up =
        2.0 * gradient(0) /
        (std::hypot(curvature(0), 2.0 * gradient(0)) - curvature(0));
    const double raw_down =
        -2.0 * gradient(1) /
        (std::hypot(curvature(1), 2.0 * gradient(1)) + curvature(1));
    const double clipped_up = radius * raw_up / std::hypot(raw_up, raw_down);
    EXPECT_GT(result.eigen_step(0), clipped_up);
}

TEST(RestrictedPartitionedRfoTest, KeepsAnInteriorUnscaledRfoStep)
{
    const Eigen::Vector2d curvature(-2.0, 3.0);
    const Eigen::Vector2d gradient(0.1, -0.2);
    constexpr double radius = 0.25;
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix2d::Identity(), radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 2);
    EXPECT_FALSE(result.boundary);
    EXPECT_FALSE(result.hard_case);
    EXPECT_DOUBLE_EQ(result.scaling, 1.0);
    const Eigen::Vector2d expected(
        2.0 * gradient(0) /
            (std::hypot(curvature(0), 2.0 * gradient(0)) - curvature(0)),
        -2.0 * gradient(1) /
            (std::hypot(curvature(1), 2.0 * gradient(1)) + curvature(1)));
    ASSERT_LT(expected.norm(), radius);
    EXPECT_LT((result.eigen_step - expected).norm(), 1e-14);
    EXPECT_LT((result.cartesian_step - expected).norm(), 1e-14);
}

TEST(RestrictedPartitionedRfoTest, RestrictsTheCartesianNormForUnequalMasses)
{
    const Eigen::Vector2d curvature(-0.07, -0.001);
    const Eigen::Vector2d gradient(0.004, 0.004);
    constexpr double radius = 0.05;
    Eigen::MatrixXd modes = Eigen::MatrixXd::Zero(6, 2);
    const double component = 1.0 / std::sqrt(2.0);
    modes(0, 0) = modes(3, 0) = component;
    modes(0, 1) = component;
    modes(3, 1) = -component;
    Eigen::MatrixXd cartesian_modes = modes;
    // The atoms have masses 1 and 9; conversion from mass-weighted
    // coordinates gives a Cartesian metric with a nonzero cross term.
    cartesian_modes.bottomRows(3) /= 3.0;
    ASSERT_NEAR(cartesian_modes.col(0).dot(cartesian_modes.col(1)), 4.0 / 9.0,
                1e-14);
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, cartesian_modes, radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 2);
    ASSERT_EQ(result.cartesian_step.size(), 6);
    EXPECT_TRUE(result.boundary);
    EXPECT_FALSE(result.hard_case);
    EXPECT_LE(result.cartesian_step.norm(), radius);
    EXPECT_NEAR(result.cartesian_step.norm(), radius, 1e-12);
    Eigen::VectorXd weighted = result.cartesian_step;
    weighted.tail(3) *= 3.0;
    EXPECT_LT((weighted - modes * result.eigen_step).norm(), 1e-13);
    const double alpha = result.scaling * result.scaling;
    for (Eigen::Index k = 0; k < 2; ++k) {
        const double step = result.eigen_step(k);
        const double shift = curvature(k) + gradient(k) / step;
        EXPECT_NEAR(shift / (gradient(k) * step), alpha, 1e-8 * alpha);
    }
}

TEST(RestrictedPartitionedRfoTest, RetainsTheZeroGradientTransverseHardCase)
{
    const Eigen::Vector2d curvature(-1.0, -0.02);
    const Eigen::Vector2d gradient(0.004, 0.0);
    constexpr double radius = 0.1;
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix2d::Identity(), radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 2);
    EXPECT_TRUE(result.boundary);
    EXPECT_TRUE(result.hard_case);
    EXPECT_LE(result.cartesian_step.norm(), radius);
    EXPECT_NEAR(std::abs(result.eigen_step(1)), radius, 1e-12);
    EXPECT_NEAR(result.eigen_step(0), 0.0, 1e-14);
    EXPECT_LT((result.cartesian_step - result.eigen_step).norm(), 1e-14);
    EXPECT_LT(
        0.5 * result.eigen_step.dot(curvature.asDiagonal() * result.eigen_step),
        0.0);
}

TEST(RestrictedPartitionedRfoTest, ResolvesATinyNegativeModeGradient)
{
    const Eigen::Vector2d curvature(-1.0, -0.02);
    const Eigen::Vector2d gradient(0.004, 1e-12);
    constexpr double radius = 0.1;
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix2d::Identity(), radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 2);
    EXPECT_TRUE(result.boundary);
    EXPECT_FALSE(result.hard_case);
    EXPECT_TRUE(result.eigen_step.allFinite());
    EXPECT_TRUE(std::isfinite(result.scaling));
    EXPECT_LE(result.cartesian_step.norm(), radius);
    EXPECT_NEAR(result.cartesian_step.norm(), radius, 1e-12);
    EXPECT_GT(result.eigen_step(0), 0.0);
    EXPECT_LT(result.eigen_step(0), gradient(0) / -curvature(0));
    EXPECT_NEAR(result.eigen_step(1), -radius, 1e-8);
    const double alpha = result.scaling * result.scaling;
    for (Eigen::Index k = 0; k < 2; ++k) {
        const double step = result.eigen_step(k);
        const double shift = curvature(k) + gradient(k) / step;
        EXPECT_NEAR(shift / (gradient(k) * step), alpha, 1e-7 * alpha);
    }
}

TEST(RestrictedPartitionedRfoTest, RetainsThePositiveUphillHardCase)
{
    const Eigen::Vector2d curvature(0.02, 0.1);
    const Eigen::Vector2d gradient = Eigen::Vector2d::Zero();
    constexpr double radius = 0.1;
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix2d::Identity(), radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 2);
    EXPECT_TRUE(result.boundary);
    EXPECT_TRUE(result.hard_case);
    EXPECT_LE(result.cartesian_step.norm(), radius);
    EXPECT_NEAR(result.eigen_step(0), radius, 1e-12);
    EXPECT_NEAR(result.eigen_step(1), 0.0, 1e-14);
    EXPECT_LT((result.cartesian_step - result.eigen_step).norm(), 1e-14);
    EXPECT_GT(
        0.5 * result.eigen_step.dot(curvature.asDiagonal() * result.eigen_step),
        0.0);
}

TEST(RestrictedPartitionedRfoTest, RejectsInvalidDimensionsAndNonfiniteInputs)
{
    const Eigen::Vector2d curvature(-1.0, 1.0);
    const Eigen::Vector2d gradient(0.01, 0.02);
    const Eigen::Matrix2d map = Eigen::Matrix2d::Identity();
    const double infinity = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(
        gpr::optim::restrictedPartitionedRfoStep(
            Eigen::VectorXd(), Eigen::VectorXd(), Eigen::MatrixXd(), 0.1)
            .valid);
    EXPECT_FALSE(gpr::optim::restrictedPartitionedRfoStep(
                     curvature, Eigen::VectorXd::Zero(1), map, 0.1)
                     .valid);
    EXPECT_FALSE(gpr::optim::restrictedPartitionedRfoStep(
                     curvature, gradient, Eigen::MatrixXd::Zero(2, 1), 0.1)
                     .valid);
    for (double radius: {0.0, -0.1, infinity})
        EXPECT_FALSE(gpr::optim::restrictedPartitionedRfoStep(
                         curvature, gradient, map, radius)
                         .valid);
    Eigen::Vector2d bad_curvature = curvature;
    bad_curvature(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(gpr::optim::restrictedPartitionedRfoStep(bad_curvature,
                                                          gradient, map, 0.1)
                     .valid);
    Eigen::Vector2d bad_gradient = gradient;
    bad_gradient(1) = infinity;
    EXPECT_FALSE(gpr::optim::restrictedPartitionedRfoStep(
                     curvature, bad_gradient, map, 0.1)
                     .valid);
    Eigen::Matrix2d bad_map = map;
    bad_map(0, 1) = infinity;
    EXPECT_FALSE(gpr::optim::restrictedPartitionedRfoStep(curvature, gradient,
                                                          bad_map, 0.1)
                     .valid);
}

TEST(RestrictedPartitionedRfoTest, FollowsAModeAboveTheLowest)
{
    // The followed mode (curvature -0.1) is maximized although a lower
    // mode (-0.5) exists; the complement, in ascending order, is minimized.
    const Eigen::Vector3d curvature(-0.1, -0.5, 1.0);
    const Eigen::Vector3d gradient(0.01, 0.02, -0.03);
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix3d::Identity(), 1e6);
    ASSERT_TRUE(result.valid);
    EXPECT_DOUBLE_EQ(result.scaling, 1.0);
    ASSERT_EQ(result.eigen_step.size(), 3);
    // Uphill along the followed mode, downhill along the others.
    EXPECT_GT(result.eigen_step(0) * gradient(0), 0.0);
    EXPECT_LT(result.eigen_step(1) * gradient(1), 0.0);
    EXPECT_LT(result.eigen_step(2) * gradient(2), 0.0);
    // The maximized partition is the 2 x 2 RFO of mode zero alone.
    const double b = curvature(0);
    const double g = gradient(0);
    const double mu = -0.5 * b + std::hypot(0.5 * b, g);
    EXPECT_NEAR(result.eigen_step(0), g / mu, 1e-12);

    const Eigen::Vector3d unsorted(-0.1, 1.0, -0.5);
    EXPECT_FALSE(gpr::optim::restrictedPartitionedRfoStep(
                     unsorted, gradient, Eigen::Matrix3d::Identity(), 10.0)
                     .valid);
}

TEST(RestrictedPartitionedRfoTest,
     SelectFollowedModeGuardsAgainstPositiveAndSoftModes)
{
    const Eigen::Matrix3d modes = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d follow_mode_1(0.0, 1.0, 0.0);
    const Eigen::Vector3d follow_mode_2(0.0, 0.0, 1.0);

    // Comparable negative modes crossing: mode 1 has curvature -0.35 <= 0.5 *
    // (-0.50).
    const auto crossing = gpr::optim::selectFollowedMode(
        Eigen::Vector3d(-0.50, -0.35, 0.80), modes, follow_mode_1);
    EXPECT_EQ(crossing.index, 1);
    EXPECT_DOUBLE_EQ(crossing.overlap, 1.0);

    // Soft negative mode: curvature -0.16 > 0.5 * (-0.50); fall back to mode 0
    // rather than minimizing a steep negative reaction coordinate.
    const auto soft = gpr::optim::selectFollowedMode(
        Eigen::Vector3d(-0.50, -0.16, 0.80), modes, follow_mode_1);
    EXPECT_EQ(soft.index, 0);
    EXPECT_DOUBLE_EQ(soft.overlap, 0.0);

    // Positive mode when curvature(0) < 0: never follow a positive mode.
    const auto positive = gpr::optim::selectFollowedMode(
        Eigen::Vector3d(-0.36, -0.01, 0.25), modes, follow_mode_2);
    EXPECT_EQ(positive.index, 0);
    EXPECT_DOUBLE_EQ(positive.overlap, 0.0);

    // All-nonnegative spectrum (index-zero basin): following any mode is
    // allowed.
    const auto basin = gpr::optim::selectFollowedMode(
        Eigen::Vector3d(0.10, 0.40, 1.20), modes, follow_mode_2);
    EXPECT_EQ(basin.index, 2);
    EXPECT_DOUBLE_EQ(basin.overlap, 1.0);

    // Empty followed vector defaults to mode 0 with unit overlap.
    const auto initial = gpr::optim::selectFollowedMode(
        Eigen::Vector3d(-0.50, -0.35, 0.80), modes, Eigen::VectorXd());
    EXPECT_EQ(initial.index, 0);
    EXPECT_DOUBLE_EQ(initial.overlap, 1.0);
}

TEST(RestrictedPartitionedRfoTest, FlatZeroGradientComplementKeepsTheUphillRoot)
{
    const Eigen::Vector2d curvature(-1.0, 0.0);
    const Eigen::Vector2d gradient(0.004, 0.0);
    constexpr double radius = 0.1;
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix2d::Identity(), radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 2);
    ASSERT_EQ(result.cartesian_step.size(), 2);
    EXPECT_FALSE(result.boundary);
    EXPECT_FALSE(result.hard_case);
    EXPECT_DOUBLE_EQ(result.scaling, 1.0);
    const double uphill =
        2.0 * gradient(0) /
        (1.0 + std::sqrt(1.0 + 4.0 * gradient(0) * gradient(0)));
    EXPECT_NEAR(result.eigen_step(0), uphill, 1e-14);
    EXPECT_DOUBLE_EQ(result.eigen_step(1), 0.0);
    EXPECT_LT(result.cartesian_step.norm(), radius);
    EXPECT_LT((result.cartesian_step - result.eigen_step).norm(), 1e-14);
    EXPECT_NEAR((curvature(0) - gradient(0) * result.eigen_step(0)) *
                        result.eigen_step(0) +
                    gradient(0),
                0.0, 1e-15);
}

TEST(RestrictedPartitionedRfoTest,
     KeepsAnExtremelySmallTransverseGradientOnTheRegularBranch)
{
    const Eigen::Vector2d curvature(-1.0, -0.02);
    const Eigen::Vector2d gradient(0.004, 1e-200);
    constexpr double radius = 0.1;
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix2d::Identity(), radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 2);
    ASSERT_EQ(result.cartesian_step.size(), 2);
    EXPECT_TRUE(result.boundary);
    EXPECT_FALSE(result.hard_case);
    EXPECT_TRUE(result.eigen_step.allFinite());
    EXPECT_TRUE(result.cartesian_step.allFinite());
    EXPECT_TRUE(std::isfinite(result.scaling));
    EXPECT_GT(result.scaling, std::sqrt(-curvature(1) / gradient(1)));
    EXPECT_GT(result.eigen_step(0), 0.0);
    EXPECT_LT(result.eigen_step(0), gradient(0) / -curvature(0));
    EXPECT_LT(result.eigen_step(1), 0.0);
    EXPECT_NEAR(result.eigen_step(1), -radius, 1e-12);
    EXPECT_LE(result.cartesian_step.norm(), radius);
    EXPECT_NEAR(result.cartesian_step.norm(), radius, 1e-12);
    EXPECT_LT((result.cartesian_step - result.eigen_step).norm(), 1e-14);
}

TEST(RestrictedPartitionedRfoTest, SharesTheDownhillShiftAcrossMultipleModes)
{
    const Eigen::Vector3d curvature(-0.7, -0.1, 2.0);
    const Eigen::Vector3d gradient(0.04, 0.2, -0.3);
    constexpr double radius = 0.05;
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix3d::Identity(), radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 3);
    ASSERT_EQ(result.cartesian_step.size(), 3);
    EXPECT_TRUE(result.boundary);
    EXPECT_FALSE(result.hard_case);
    EXPECT_TRUE(result.eigen_step.allFinite());
    EXPECT_LE(result.cartesian_step.stableNorm(), radius);
    EXPECT_NEAR(result.cartesian_step.norm(), radius, 1e-12);
    EXPECT_LT((result.cartesian_step - result.eigen_step).norm(), 1e-14);
    ASSERT_GT(result.eigen_step(0), 0.0);
    ASSERT_LT(result.eigen_step(1), 0.0);
    ASSERT_GT(result.eigen_step(2), 0.0);

    const double up_shift = curvature(0) + gradient(0) / result.eigen_step(0);
    const double down_shift = curvature(1) + gradient(1) / result.eigen_step(1);
    const double other_down_shift =
        curvature(2) + gradient(2) / result.eigen_step(2);
    EXPECT_GT(up_shift, 0.0);
    EXPECT_LT(down_shift, curvature(1));
    EXPECT_NEAR(down_shift, other_down_shift, 1e-11);
    const double up_work = gradient(0) * result.eigen_step(0);
    const double down_work = gradient.tail<2>().dot(result.eigen_step.tail(2));
    ASSERT_GT(up_work, 0.0);
    ASSERT_LT(down_work, 0.0);
    const double up_alpha = up_shift / up_work;
    const double down_alpha = down_shift / down_work;
    const double alpha = result.scaling * result.scaling;
    EXPECT_NEAR(up_alpha, down_alpha, 1e-9 * up_alpha);
    EXPECT_NEAR(alpha, up_alpha, 1e-9 * up_alpha);
    EXPECT_NEAR(
        (curvature(0) - alpha * up_work) * result.eigen_step(0) + gradient(0),
        0.0, 1e-12);
    const Eigen::Vector2d down_residual =
        (curvature.tail<2>().array() - alpha * down_work) *
            result.eigen_step.tail(2).array() +
        gradient.tail<2>().array();
    EXPECT_LT(down_residual.norm(), 1e-12);
}

TEST(RestrictedPartitionedRfoTest,
     UncoupledNegativeModeDoesNotHideARegularDownhillRoot)
{
    const Eigen::Vector3d curvature(-1.0, -0.02, 2.0);
    const Eigen::Vector3d gradient(0.004, 0.0, 0.5);
    constexpr double radius = 0.1;
    // The secular equation is negative at the uncoupled minimum, so its
    // lowest root lies below that curvature and has an affine coordinate.
    ASSERT_LT(-curvature(1) -
                  gradient(2) * gradient(2) / (curvature(2) - curvature(1)),
              0.0);
    const auto result = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, Eigen::Matrix3d::Identity(), radius);
    ASSERT_TRUE(result.valid);
    ASSERT_EQ(result.eigen_step.size(), 3);
    ASSERT_EQ(result.cartesian_step.size(), 3);
    EXPECT_TRUE(result.boundary);
    EXPECT_FALSE(result.hard_case);
    EXPECT_TRUE(result.eigen_step.allFinite());
    EXPECT_LE(result.cartesian_step.stableNorm(), radius);
    EXPECT_NEAR(result.cartesian_step.norm(), radius, 1e-12);
    EXPECT_LT((result.cartesian_step - result.eigen_step).norm(), 1e-14);
    ASSERT_GT(result.eigen_step(0), 0.0);
    EXPECT_DOUBLE_EQ(result.eigen_step(1), 0.0);
    ASSERT_LT(result.eigen_step(2), 0.0);
    const double up_shift = curvature(0) + gradient(0) / result.eigen_step(0);
    const double down_shift = curvature(2) + gradient(2) / result.eigen_step(2);
    EXPECT_GT(up_shift, 0.0);
    EXPECT_LT(down_shift, curvature(1));
    const double up_work = gradient(0) * result.eigen_step(0);
    const double down_work = gradient.tail<2>().dot(result.eigen_step.tail(2));
    const double up_alpha = up_shift / up_work;
    const double down_alpha = down_shift / down_work;
    const double alpha = result.scaling * result.scaling;
    EXPECT_NEAR(up_alpha, down_alpha, 1e-9 * up_alpha);
    EXPECT_NEAR(alpha, up_alpha, 1e-9 * up_alpha);
    EXPECT_NEAR(
        (curvature(0) - alpha * up_work) * result.eigen_step(0) + gradient(0),
        0.0, 1e-12);
    const Eigen::Vector2d down_residual =
        (curvature.tail<2>().array() - alpha * down_work) *
            result.eigen_step.tail(2).array() +
        gradient.tail<2>().array();
    EXPECT_LT(down_residual.norm(), 1e-12);
}

TEST(RestrictedPartitionedRfoTest, CompleteStencilCapKeepsTheAtomicDisplacement)
{
    // Three atoms. The first mode moves every atom equally. The second
    // moves only the first atom, and much farther per eigen-coefficient.
    // At a Cartesian radius of 0.3 the spread step's atomic cap is about
    // 0.071. Re-solving once at that cap concentrates the step, and the
    // first atom moves about 0.068, past the 0.05 translation limit. The
    // capped step keeps that atom on the limit.
    Eigen::MatrixXd modes = Eigen::MatrixXd::Zero(9, 2);
    modes(0, 0) = 1.0;
    modes(3, 0) = 1.0;
    modes(6, 0) = 1.0;
    modes(0, 1) = 8.0;
    const Eigen::Vector2d curvature(-1.0, 2.0);
    const Eigen::Vector2d gradient(1.0, 0.05);
    constexpr double radius = 0.3;
    constexpr double limit = 0.05;
    const auto spread = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, modes, radius);
    ASSERT_TRUE(spread.valid);
    double largest = 0.0;
    for (Eigen::Index atom = 0; atom < 3; ++atom)
        largest = std::max(largest,
                           spread.cartesian_step.segment(3 * atom, 3).norm());
    const double one_pass_radius =
        limit * spread.cartesian_step.norm() / largest;
    const auto once = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, modes, one_pass_radius);
    ASSERT_TRUE(once.valid);
    double once_largest = 0.0;
    for (Eigen::Index atom = 0; atom < 3; ++atom)
        once_largest = std::max(
            once_largest, once.cartesian_step.segment(3 * atom, 3).norm());
    EXPECT_GT(once_largest, 0.06);

    const auto capped = gpr::optim::capCompleteStencilPartitionedRfo(
        curvature, gradient, modes, radius, limit);
    ASSERT_TRUE(capped.proposal.valid);
    double capped_largest = 0.0;
    for (Eigen::Index atom = 0; atom < 3; ++atom)
        capped_largest = std::max(
            capped_largest,
            capped.proposal.cartesian_step.segment(3 * atom, 3).norm());
    EXPECT_LE(capped_largest, limit * (1.0 + 1.0e-8));
    EXPECT_LE(capped.proposal.cartesian_step.norm(), radius * (1.0 + 1.0e-12));
    const Eigen::VectorXd reconstructed = modes * capped.proposal.eigen_step;
    EXPECT_LT((reconstructed - capped.proposal.cartesian_step).norm(), 1.0e-12);

    // A radius already inside the atomic limit is the solve at that radius.
    const auto inside = gpr::optim::restrictedPartitionedRfoStep(
        curvature, gradient, modes, limit);
    const auto kept = gpr::optim::capCompleteStencilPartitionedRfo(
        curvature, gradient, modes, limit, limit);
    ASSERT_TRUE(inside.valid);
    ASSERT_TRUE(kept.proposal.valid);
    EXPECT_LT((inside.cartesian_step - kept.proposal.cartesian_step).norm(),
              1.0e-15);
    EXPECT_EQ(kept.proposal.boundary, inside.boundary);
    EXPECT_DOUBLE_EQ(kept.radius, limit);
}

class MeasuredRefinementTerminalTest : public AtomicDimerTest {
protected:
    void prepare(double mass = 1.0, double energy_zero = 0.0,
                 bool fit_model = false)
    {
        initializeRecoveryCommunicator();
        reference.resize(1, 9);
        reference << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.2, 1.1, 0.0;
        initializeTriatomicDimerForHssvdTest(dimer, reference);
        for (auto& lattice_vector: dimer.cell_dimensions)
            lattice_vector.setZero();
        for (Eigen::Index axis = 0; axis < 3; ++axis)
            dimer.cell_dimensions[axis](axis) = 30.0;
        certified_frame.resize(0, 0);
        dimer.atoms_config.atomic_masses = Eigen::VectorXd::Constant(3, mass);
        const Eigen::MatrixXd basis =
            gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
        ASSERT_EQ(basis.cols(), 3);
        uphill = basis.col(0);
        transverse = basis.col(1);
        other = basis.col(2);
        hessian = -uphill * uphill.transpose() +
                  0.02 * transverse * transverse.transpose() +
                  2.0 * other * other.transpose();
        dimer.E_zero_level = gpr::FieldMatrixd::Constant(1, 1, energy_zero);
        dimer.all_obs = gpr::Observation();
        for (Eigen::Index sample = 0; sample < 4; ++sample) {
            gpr::Coord point = reference;
            if (sample > 0)
                point.row(0) += 0.02 * basis.col(sample - 1).transpose();
            gpr::Observation measured = rawAt(point);
            measured.E(0, 0) -= energy_zero;
            dimer.all_obs.append(measured);
        }
        dimer.markObservedDataChanged();
        if (fit_model) optimizeGPRModelForTest();
        gpr::Observation origin = rawAt(reference);
        origin.E(0, 0) -= energy_zero;
        dimer.middle_point_final = origin;
        dimer.final_converged_ = false;
        dimer.curvature_final = 77.0;
        dimer.orient_final = uphill.transpose();
        dimer.max_iter_new_pairs.outer = 300;
        dimer.transition_param.max_step_length = 0.1;
        dimer.stop_citeria_dimer.force = 0.025;
        dimer.dimer_sep = 0.001;
        dimer.setExternalTerminalCertificate(true);
        dimer.setProjectRigidModesForConvergence(false);
        dimer.setConvergenceForceNorm(
            static_cast<int>(ConvergenceNormType::L2_NORM));
        provider_calls = 0;
    }

    gpr::Observation rawAt(const gpr::Coord& point) const
    {
        const Eigen::VectorXd displacement =
            (point.row(0) - reference.row(0)).transpose();
        gpr::Observation raw;
        raw.R = point;
        raw.E = gpr::FieldMatrixd::Constant(
            1, 1,
            1.25 + 0.5 * displacement.dot(hessian * displacement) +
                0.001 * transverse.dot(displacement));
        raw.G.resize(1, reference.cols());
        raw.G.row(0) =
            (hessian * displacement + 0.001 * transverse).transpose();
        return raw;
    }

    pot::PotentialWrapper oracle()
    {
        return pot::PotentialWrapper(pot::PotentialWrapper::ForceFn(
            [this](long n, const double* positions, const int*, double* forces,
                   double* energy, double*, const double*) {
                ++provider_calls;
                gpr::Coord point(1, 3 * n);
                point.row(0) =
                    Eigen::Map<const Eigen::VectorXd>(positions, 3 * n)
                        .transpose();
                const gpr::Observation raw = rawAt(point);
                *energy = raw.E(0, 0);
                Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
                    -raw.G.row(0).transpose();
            }));
    }

    bool refineRaw(pot::PotentialWrapper& potential, gpr::Observation& raw)
    {
        const bool moved =
            dimer.refineSaddleFromMeasuredHessian(hessian, potential, &raw);
        certified_frame.resize(0, 0);
        if (raw.R.rows() == 1 && raw.R.cols() == reference.cols()) {
            const auto index = gpr::optim::analyzeStencilIndex(
                hessian, raw.R.row(0).transpose(),
                gpr::optim::movingAtomicMasses(dimer.atoms_config,
                                               raw.R.cols() / 3));
            if (index.valid) certified_frame = index.modes;
        }
        return moved;
    }

    bool commit(const gpr::Observation& raw, const Eigen::MatrixXd& matrix,
                bool certified)
    {
        return dimer.commitExternallyCertifiedRefinement(
            raw, matrix, certified_frame, certified);
    }

    void verifyRawCapture()
    {
        const double zero = std::ldexp(1.0, 60);
        prepare(1.0, zero);
        auto potential = oracle();
        const gpr::Observation previous_final = dimer.finalMidpoint();
        const auto rows = dimer.all_obs.R.rows();
        gpr::Observation raw;
        ASSERT_TRUE(refineRaw(potential, raw));
        ASSERT_TRUE(dimer.lastRefinementReachedIndexOne());
        ASSERT_EQ(raw.R.rows(), 1);
        ASSERT_EQ(raw.R.cols(), 9);
        const gpr::Observation expected = rawAt(raw.R);
        EXPECT_EQ(raw.R, dimer.middle_point_init.R);
        EXPECT_EQ(raw.E, expected.E);
        EXPECT_EQ(raw.G, expected.G);
        EXPECT_NE(raw.E(0, 0), dimer.middle_point_init.E(0, 0) + zero);
        EXPECT_EQ(dimer.middle_point_init.E(0, 0), raw.E(0, 0) - zero);
        EXPECT_EQ(dimer.finalMidpoint().R, previous_final.R);
        EXPECT_EQ(dimer.finalMidpoint().E, previous_final.E);
        EXPECT_FALSE(commit(raw, hessian, true));
        EXPECT_EQ(raw.E, expected.E);
        EXPECT_EQ(dimer.finalMidpoint().R, previous_final.R);
        EXPECT_FALSE(dimer.getConverged());
        EXPECT_EQ(dimer.all_obs.R.rows(), rows + 1);
        EXPECT_EQ(dimer.getNumEvaluations(),
                  totalRecoveryCalls(provider_calls));
        EXPECT_GE(totalRecoveryCalls(provider_calls), 3u);
    }

    void verifyCommit()
    {
        prepare(9.0, 1.0, true);
        ASSERT_FALSE(dimer.hasUnconditionedObservations());
        auto potential = oracle();
        gpr::Observation raw;
        ASSERT_TRUE(refineRaw(potential, raw));
        ASSERT_EQ(raw.R.rows(), 1);
        gpr::Observation before_prediction;
        before_prediction.R = reference;
        dimer.getGPRModel()->calculatePotentialDispatched(before_prediction);
        const auto epoch = dimer.getGPRModel()->factorEpoch();
        const auto calls = dimer.getTotalForceCalls();
        const auto evaluations = dimer.getNumEvaluations();
        const auto rows = dimer.all_obs.R.rows();
        const auto revision = dimer.all_obs_revision_;
        const auto fits = dimer.gp_optimize_calls_;
        const auto iterations = dimer.getIterations();
        const auto measured_calls = totalRecoveryCalls(provider_calls);
        dimer.final_rotation_omega_ = 0.0;
        dimer.final_rotation_residual_ = 0.0;
        dimer.measured_rotation_stationary_ = true;
        dimer.measured_rotation_rounds_ = 5;
        dimer.measured_rotation_reference_ = raw;
        dimer.measured_rotation_separation_ = 0.001;
        dimer.measured_rotation_physical_ = Eigen::MatrixXd::Identity(9, 9);
        dimer.measured_rotation_basis_ = Eigen::MatrixXd::Identity(9, 9);
        dimer.measured_rotation_actions_ = hessian;
        dimer.best_measured_rotation_angle_ = 0.0;
        dimer.best_measured_rotation_curvature_ = -77.0;
        dimer.best_measured_image1_ = raw;
        ASSERT_TRUE(commit(raw, hessian, true));
        EXPECT_TRUE(dimer.getConverged());
        EXPECT_EQ(dimer.lastNegativeModeCount(), 1);
        EXPECT_EQ(dimer.getRelaxationTerminationReason(),
                  atmd::DimerRelaxationTerminationReason::ForceConverged);
        EXPECT_EQ(dimer.getFinalCoordOfMidPoint(), raw.R.row(0).transpose());
        EXPECT_EQ(dimer.finalMidpoint().G, raw.G);
        EXPECT_EQ(dimer.getFinalEnergy(), raw.E(0, 0) - 1.0);
        EXPECT_EQ(dimer.getEnergyZeroLevel()(0, 0), 1.0);
        const Eigen::VectorXd direction =
            dimer.getFinalOrientation().row(0).transpose();
        EXPECT_NEAR(direction.norm(), 1.0, 1e-12);
        EXPECT_NEAR(dimer.getFinalCurvature(),
                    direction.dot(hessian * direction), 1e-12);
        EXPECT_LT(dimer.getFinalCurvature(), -0.5);
        EXPECT_TRUE(std::isnan(dimer.getFinalRotationAngle()));
        EXPECT_TRUE(std::isinf(dimer.getFinalRotationResidual()));
        EXPECT_FALSE(dimer.isMinModeAngleCertified());
        EXPECT_EQ(dimer.measured_rotation_reference_.R.size(), 0);
        EXPECT_EQ(dimer.measured_rotation_separation_, 0.0);
        EXPECT_EQ(dimer.measured_rotation_physical_.size(), 0);
        EXPECT_EQ(dimer.measured_rotation_basis_.size(), 0);
        EXPECT_EQ(dimer.measured_rotation_actions_.size(), 0);
        EXPECT_EQ(dimer.measured_rotation_rounds_, 0);
        EXPECT_FALSE(dimer.measured_rotation_stationary_);
        EXPECT_TRUE(std::isnan(dimer.best_measured_rotation_angle_));
        EXPECT_TRUE(std::isnan(dimer.best_measured_rotation_curvature_));
        EXPECT_EQ(dimer.best_measured_image1_.R.size(), 0);
        EXPECT_EQ(dimer.getTotalForceCalls(), calls);
        EXPECT_EQ(dimer.getNumEvaluations(), evaluations);
        EXPECT_EQ(totalRecoveryCalls(provider_calls), measured_calls);
        EXPECT_EQ(dimer.getIterations(), iterations);
        EXPECT_EQ(dimer.all_obs.R.rows(), rows);
        EXPECT_EQ(dimer.all_obs_revision_, revision);
        EXPECT_EQ(dimer.gp_optimize_calls_, fits);
        EXPECT_TRUE(dimer.hasUnconditionedObservations());
        EXPECT_TRUE(dimer.curvature_requires_full_refit_);
        EXPECT_FALSE(dimer.hasOptimizedCurrentObservedData());
        EXPECT_EQ(dimer.getGPRModel()->factorEpoch(), epoch);
        gpr::Observation after_prediction;
        after_prediction.R = reference;
        dimer.getGPRModel()->calculatePotentialDispatched(after_prediction);
        EXPECT_EQ(after_prediction.E, before_prediction.E);
        EXPECT_EQ(after_prediction.G, before_prediction.G);
        EXPECT_EQ(dimer.getGPRModel()->factorEpoch(), epoch);
    }

    void verifyRefusals()
    {
        prepare();
        auto potential = oracle();
        gpr::Observation raw;
        ASSERT_TRUE(refineRaw(potential, raw));
        ASSERT_EQ(raw.R.rows(), 1);
        const gpr::Observation final = dimer.finalMidpoint();
        const auto calls = dimer.getTotalForceCalls();
        const auto rows = dimer.all_obs.R.rows();
        const auto epoch = dimer.getGPRModel()->factorEpoch();
        const auto refuse = [&](const gpr::Observation& point,
                                const Eigen::MatrixXd& matrix,
                                bool certified = true) {
            EXPECT_FALSE(commit(point, matrix, certified));
            EXPECT_EQ(dimer.finalMidpoint().R, final.R);
            EXPECT_EQ(dimer.finalMidpoint().E, final.E);
            EXPECT_EQ(dimer.finalMidpoint().G, final.G);
            EXPECT_FALSE(dimer.getConverged());
            EXPECT_EQ(dimer.getTotalForceCalls(), calls);
            EXPECT_EQ(dimer.all_obs.R.rows(), rows);
            EXPECT_EQ(dimer.getGPRModel()->factorEpoch(), epoch);
            EXPECT_TRUE(dimer.hasUnconditionedObservations());
        };
        refuse(raw, hessian, false);
        dimer.setExternalTerminalCertificate(false);
        refuse(raw, hessian);
        dimer.setExternalTerminalCertificate(true);
        dimer.last_refinement_reached_index_one_ = false;
        refuse(raw, hessian);
        dimer.last_refinement_reached_index_one_ = true;
        refuse(raw, hessian - transverse * transverse.transpose());
        refuse(raw, Eigen::MatrixXd::Identity(9, 9));
        refuse(raw, Eigen::MatrixXd::Zero(8, 8));
        Eigen::MatrixXd invalid_hessian = hessian;
        invalid_hessian(0, 0) = std::numeric_limits<double>::quiet_NaN();
        refuse(raw, invalid_hessian);
        gpr::Observation invalid = raw;
        invalid.R(0, 0) = std::nextafter(invalid.R(0, 0), 1.0);
        refuse(invalid, hessian);
        invalid = raw;
        invalid.E(0, 0) = std::nextafter(invalid.E(0, 0), 2.0);
        refuse(invalid, hessian);
        invalid = raw;
        invalid.G(0, 0) = std::numeric_limits<double>::infinity();
        refuse(invalid, hessian);
        const double configured = dimer.stop_citeria_dimer.force;
        dimer.stop_citeria_dimer.force =
            dimer.forceNormForConvergence(dimer.middle_point_init);
        refuse(raw, hessian);
        dimer.stop_citeria_dimer.force = configured;
        EXPECT_TRUE(commit(raw, hessian, true));
    }

    void verifyEnergyBounds()
    {
        prepare(1.0, 1.0);
        auto potential = oracle();
        gpr::Observation raw;
        ASSERT_TRUE(refineRaw(potential, raw));
        ASSERT_EQ(raw.R.rows(), 1);
        const auto calls = dimer.getTotalForceCalls();
        dimer.setSaddleEnergyFloor(std::nextafter(
            raw.E(0, 0), std::numeric_limits<double>::infinity()));
        EXPECT_FALSE(commit(raw, hessian, true));
        dimer.setSaddleEnergyFloor(std::numeric_limits<double>::quiet_NaN());
        dimer.setMeasuredEnergyCeiling(std::nextafter(
            raw.E(0, 0), -std::numeric_limits<double>::infinity()));
        EXPECT_FALSE(commit(raw, hessian, true));
        dimer.setSaddleEnergyFloor(raw.E(0, 0));
        dimer.setMeasuredEnergyCeiling(raw.E(0, 0));
        EXPECT_TRUE(commit(raw, hessian, true));
        EXPECT_EQ(dimer.getTotalForceCalls(), calls);
    }

    void verifyExplicitFrames()
    {
        prepare();
        auto potential = oracle();
        gpr::Observation raw;
        ASSERT_TRUE(refineRaw(potential, raw));
        ASSERT_EQ(raw.R.rows(), 1);
        const auto calls = dimer.getTotalForceCalls();
        for (double value: dimer.atoms_config.cell)
            EXPECT_EQ(value, 0.0);
        for (Eigen::Index axis = 0; axis < 3; ++axis)
            EXPECT_EQ(dimer.cell_dimensions[axis](axis), 30.0);
        const auto refuse_frame = [&](const Eigen::MatrixXd& frame) {
            EXPECT_FALSE(dimer.commitExternallyCertifiedRefinement(
                raw, hessian, frame, true));
            EXPECT_FALSE(dimer.getConverged());
            EXPECT_EQ(dimer.getTotalForceCalls(), calls);
        };
        refuse_frame(Eigen::MatrixXd());
        refuse_frame(Eigen::MatrixXd::Zero(8, 3));
        refuse_frame(Eigen::MatrixXd::Zero(9, 1));
        Eigen::MatrixXd invalid = certified_frame;
        invalid.col(1) = invalid.col(0);
        refuse_frame(invalid);
        invalid = certified_frame;
        invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
        refuse_frame(invalid);
        dimer.atoms_config.atomic_masses.resize(2);
        dimer.atoms_config.atomic_masses.setOnes();
        EXPECT_FALSE(commit(raw, hessian, true));
        dimer.atoms_config.atomic_masses = Eigen::VectorXd::Ones(3);
        for (double mass:
             {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
            dimer.atoms_config.atomic_masses(0) = mass;
            EXPECT_FALSE(commit(raw, hessian, true));
        }
        dimer.atoms_config.atomic_masses.setOnes();
        EXPECT_TRUE(commit(raw, hessian, true));
        EXPECT_TRUE(dimer.getConverged());
        for (double value: dimer.atoms_config.cell)
            EXPECT_EQ(value, 0.0);
        for (Eigen::Index axis = 0; axis < 3; ++axis)
            EXPECT_EQ(dimer.cell_dimensions[axis](axis), 30.0);
        EXPECT_EQ(dimer.getTotalForceCalls(), calls);
    }

    void verifyUnequalMasses()
    {
        prepare(1.0, 1.0);
        dimer.atoms_config.atomic_masses << 1.0, 2.0, 16.0;
        auto potential = oracle();
        gpr::Observation raw;
        ASSERT_TRUE(refineRaw(potential, raw));
        ASSERT_EQ(raw.R.rows(), 1);
        ASSERT_EQ(certified_frame.cols(), 3);
        // The independent full stencil supplies the mass-weighted lowest
        // mode. Its Cartesian image fixes the terminal mode's contract.
        Eigen::VectorXd expected = certified_frame.col(0);
        for (Eigen::Index atom = 0; atom < 3; ++atom)
            expected.segment<3>(3 * atom) /=
                std::sqrt(dimer.atoms_config.atomic_masses(atom));
        expected.normalize();
        const auto calls = dimer.getTotalForceCalls();
        ASSERT_TRUE(commit(raw, hessian, true));
        const Eigen::VectorXd direction =
            dimer.getFinalOrientation().row(0).transpose();
        EXPECT_NEAR(direction.norm(), 1.0, 1e-12);
        EXPECT_GT(std::abs(direction.dot(expected)), 1.0 - 1e-10);
        EXPECT_NEAR(dimer.getFinalCurvature(), expected.dot(hessian * expected),
                    1e-12);
        Eigen::Matrix3d chart;
        chart << 1.0, 0.5, 0.0, 0.0, 2.0, -0.4, 0.0, 0.0, 0.5;
        const Eigen::MatrixXd mixed = certified_frame * chart;
        Eigen::MatrixXd cartesian = mixed;
        for (Eigen::Index atom = 0; atom < 3; ++atom)
            cartesian.middleRows(3 * atom, 3) /=
                std::sqrt(dimer.atoms_config.atomic_masses(atom));
        const Eigen::MatrixXd coupled =
            cartesian.transpose() * hessian * cartesian;
        EXPECT_NE(coupled(0, 1), 0.0);
        ASSERT_TRUE(dimer.commitExternallyCertifiedRefinement(raw, hessian,
                                                              mixed, true));
        const Eigen::VectorXd mixed_direction =
            dimer.getFinalOrientation().row(0).transpose();
        EXPECT_GT(std::abs(mixed_direction.dot(expected)), 1.0 - 1e-10);
        EXPECT_NEAR(dimer.getFinalCurvature(), expected.dot(hessian * expected),
                    1e-12);
        Eigen::MatrixXd weighted_rigid = ::dimer::rigid_motion_basis(raw.R);
        for (Eigen::Index atom = 0; atom < 3; ++atom)
            weighted_rigid.middleRows(3 * atom, 3) *=
                dimer.atoms_config.atomic_masses(atom);
        EXPECT_LT((weighted_rigid.transpose() * mixed_direction).norm(), 1e-10);
        EXPECT_EQ(dimer.getTotalForceCalls(), calls);
        EXPECT_EQ(dimer.getFinalEnergy(), raw.E(0, 0) - 1.0);
        EXPECT_EQ(dimer.getFinalEnergy() + dimer.getEnergyZeroLevel()(0, 0),
                  raw.E(0, 0));
    }

    void verifyPartialBudget()
    {
        prepare();
        dimer.setMaxOracleCalls(2);
        auto potential = oracle();
        gpr::Observation raw = rawAt(reference);
        ASSERT_TRUE(refineRaw(potential, raw));
        EXPECT_EQ(raw.R.size(), 0);
        EXPECT_FALSE(dimer.lastRefinementReachedIndexOne());
        EXPECT_FALSE(commit(raw, hessian, true));
        EXPECT_EQ(dimer.getNumEvaluations(), 2);
        EXPECT_EQ(totalRecoveryCalls(provider_calls), 2u);
        EXPECT_FALSE(dimer.getConverged());
    }

    void verifyCollectiveRefusal()
    {
        prepare();
        auto potential = oracle();
        gpr::Observation raw;
        ASSERT_TRUE(refineRaw(potential, raw));
        ASSERT_EQ(raw.R.rows(), 1);
        const gpr::Observation previous = dimer.finalMidpoint();
        const auto calls = dimer.getTotalForceCalls();
        const auto epoch = dimer.getGPRModel()->factorEpoch();
        int rank = 0, ranks = 1;
#ifdef GPR_HAVE_MPI
        int mpi_active = 0;
        MPI_Initialized(&mpi_active);
        if (mpi_active) {
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        }
#endif
        Eigen::MatrixXd local_frame = certified_frame;
        if (rank == (ranks > 1 ? 1 : 0)) local_frame.resize(0, 0);
        EXPECT_FALSE(dimer.commitExternallyCertifiedRefinement(
            raw, hessian, local_frame, true));
        EXPECT_FALSE(dimer.getConverged());
        EXPECT_EQ(dimer.finalMidpoint().R, previous.R);
        EXPECT_EQ(dimer.finalMidpoint().E, previous.E);
        EXPECT_EQ(dimer.finalMidpoint().G, previous.G);
        EXPECT_EQ(dimer.getFinalCurvature(), 77.0);
        EXPECT_EQ(dimer.getTotalForceCalls(), calls);
        EXPECT_EQ(dimer.getGPRModel()->factorEpoch(), epoch);
        ASSERT_TRUE(commit(raw, hessian, true));
        EXPECT_TRUE(dimer.getConverged());
        EXPECT_EQ(dimer.getFinalCoordOfMidPoint(), raw.R.row(0).transpose());
        EXPECT_EQ(dimer.getTotalForceCalls(), calls);
        EXPECT_EQ(dimer.getGPRModel()->factorEpoch(), epoch);
    }

    gpr::Coord reference;
    Eigen::VectorXd uphill, transverse, other;
    Eigen::MatrixXd hessian, certified_frame;
    std::size_t provider_calls = 0;
};

TEST_F(MeasuredRefinementTerminalTest, RawCandidatePrecedesEnergyGaugeShift)
{
    verifyRawCapture();
}

TEST_F(MeasuredRefinementTerminalTest, FullCertificateCommitsWithoutModelWork)
{
    verifyCommit();
}

TEST_F(MeasuredRefinementTerminalTest, InvalidCertificatesPreserveFinalState)
{
    verifyRefusals();
}

TEST_F(MeasuredRefinementTerminalTest, AbsoluteEnergyBoundsRemainInclusive)
{
    verifyEnergyBounds();
}

TEST_F(MeasuredRefinementTerminalTest,
       ExplicitFrameCertifiesBoxedOracleEndpoint)
{
    verifyExplicitFrames();
}

TEST_F(MeasuredRefinementTerminalTest, UnequalMassModeUsesCartesianUnits)
{
    verifyUnequalMasses();
}

TEST_F(MeasuredRefinementTerminalTest, PartialRefreshCannotPublishRawCandidate)
{
    verifyPartialBudget();
}

TEST_F(MeasuredRefinementTerminalTest, OneRankRefusalPreventsEveryCommit)
{
    verifyCollectiveRefusal();
}

// The start geometry is already under the force tolerance. The search must
// return it on that evaluation. A later image-1 sample or refit is a call
// after the in-tolerance force is in hand.
TEST_F(AtomicDimerTest, StopsAtTheFirstInToleranceTrueForce)
{
    initializeDimerForFirstStepTrustTest(dimer);
    std::vector<Eigen::VectorXd> calls;
    pot::PotentialWrapper oracle([&](long n, const double* r, const int*,
                                     double* force, double* energy, double*,
                                     const double*) {
        calls.emplace_back(Eigen::Map<const Eigen::VectorXd>(r, 3 * n));
        const double z = r[5] - r[2] - 3.5;
        *energy = 0.05 * z * z;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = 0.1 * z;
        force[5] = -force[2];
    });
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    dimer.execute(oracle);
    const std::string output = testing::internal::GetCapturedStdout() +
                               testing::internal::GetCapturedStderr();
    ASSERT_FALSE(calls.empty()) << output;
    int under = -1;
    for (int i = 0; i < static_cast<int>(calls.size()); ++i) {
        const double z = calls[i](5) - calls[i](2) - 3.5;
        const double atom = std::abs(0.1 * z);
        if (atom < dimer.getConvergenceForce()) {
            under = i;
            break;
        }
    }
    ASSERT_GE(under, 0) << output;
    // The force loop stops at that call. The surface is a minimum along the
    // bond, so the index stencil measured there refuses the saddle claim.
    EXPECT_EQ(static_cast<int>(calls.size()),
              under + 1 + dimer.getForceStopCertificateCalls())
        << output;
    EXPECT_GT(dimer.getForceStopCertificateCalls(), 0) << output;
    EXPECT_FALSE(dimer.getConverged()) << output;
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::UncertifiedForceStop)
        << output;
    EXPECT_TRUE(dimer.getFinalCoordOfMidPoint().isApprox(calls[under], 1e-12))
        << output;
}

TEST(ModelAgreementTrustDistanceTest, LengthScaleOpensOnlyInsideBothScales)
{
    EXPECT_DOUBLE_EQ(
        atmd::modelAgreementTrustDistance(0.4, 1.2, 0.0, 0.05, 0.0, 0.05), 1.2);
    EXPECT_DOUBLE_EQ(
        atmd::modelAgreementTrustDistance(0.4, 1.2, 0.05, 0.05, 0.0, 0.05),
        1.2);
    EXPECT_DOUBLE_EQ(atmd::modelAgreementTrustDistance(0.4, 1.2, 0.05 + 1e-9,
                                                       0.05, 0.0, 0.05),
                     0.4);
    EXPECT_DOUBLE_EQ(
        atmd::modelAgreementTrustDistance(0.4, 1.2, 0.0, 0.05, 0.06, 0.05),
        0.4);
    EXPECT_DOUBLE_EQ(atmd::modelAgreementTrustDistance(
                         0.4, 1.2, std::numeric_limits<double>::quiet_NaN(),
                         0.05, 0.0, 0.05),
                     0.4);
}

TEST(MeasuredRadiusClipTest, ResolvedClipDoesNotRequestAnOracle)
{
    EXPECT_FALSE(atmd::measuredRadiusClipRequestsOracle(true, 0.00021, 1.345));
    EXPECT_TRUE(atmd::measuredRadiusClipRequestsOracle(true, 12.3, 0.88));
    EXPECT_FALSE(atmd::measuredRadiusClipRequestsOracle(false, 12.3, 0.88));
    EXPECT_TRUE(atmd::measuredRadiusClipRequestsOracle(
        true, std::numeric_limits<double>::quiet_NaN(), 1.0));
}

TEST(ResolvedLostProgressTest, ResolvedForceDoesNotRequestAnotherOracle)
{
    EXPECT_EQ(atmd::resolvedPointKeepsTheSurrogateWalk(
                  atmd::DimerResidualGlobalizationAction::OracleTrustedTrial,
                  9.4e-5, 1.79),
              atmd::DimerResidualGlobalizationAction::AcceptTrial);
    EXPECT_EQ(atmd::resolvedPointKeepsTheSurrogateWalk(
                  atmd::DimerResidualGlobalizationAction::OracleTrustedTrial,
                  12.3, 0.88),
              atmd::DimerResidualGlobalizationAction::OracleTrustedTrial);
    EXPECT_EQ(
        atmd::resolvedPointKeepsTheSurrogateWalk(
            atmd::DimerResidualGlobalizationAction::AcceptBacktrackedTrial,
            9.4e-5, 1.79),
        atmd::DimerResidualGlobalizationAction::AcceptBacktrackedTrial);
}

void AtomicDimerTest::verifyFailedRetractionRejectsCartesianTrial()
{
    initializeRecoveryCommunicator();
    gpr::Coord anchor(1, 12);
    anchor << 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.45, 0.0, 2.0, 1.0, 0.0;

    auto initFourAtomDimer = [&](double es_threshold) {
        gpr::InputParameters params;
        params.dimer_sep.value = 0.01;
        params.method_rot.value = "LBFGS_alg";
        params.method_trans.value = "LBFGS_alg";
        params.param_trans.value[0] = 0.10;
        params.param_trans.value[1] = 0.10;
        params.T_dimer.value = 0.01;
        params.T_anglerot_init.value = 0.0873;
        params.T_anglerot_gp.value = 3.14;
        params.initrot_nogp.value = 1;
        params.num_iter_initrot.value = 0;
        params.num_iter_rot_gp.value = 0;
        params.divisor_T_dimer_gp.value = 10;
        params.disp_max.value = 0.5;
        params.ratio_at_limit.value = 0.666666666666667;
        params.num_bigiter.value = 1;
        params.num_iter.value = 2;
        params.islarge_num_iter.value = 0;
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
        params.es_threshold.value = es_threshold;
        params.fps_metric.value = DistanceMetricType::EMD;
        params.fps_history.value = 5;
        params.rot_opt.value = "lbfgs";
        params.use_prune.value = false;
        params.rotation_removal_projection_threshold.value =
            std::numeric_limits<double>::infinity();

        gpr::AtomsConfiguration config;
        config.positions = anchor;
        config.is_frozen.resize(1, 4);
        config.is_frozen.setConstant(MOVING_ATOM);
        config.id.resize(1, 4);
        config.id << 0, 1, 2, 3;
        config.type.resize(1, 4);
        config.type.setZero();
        config.atomicNrs.resize(1, 4);
        config.atomicNrs.setConstant(1);
        config.pairtype.resize(1, 6);
        config.pairtype.setZero();
        config.n_pt = 1;
        config.atoms_mov.resize(4);
        config.atoms_mov.type.resize(1, 4);
        config.atoms_mov.type.setZero();
        for (Eigen::Index atom = 0; atom < 4; ++atom) {
            gpr::coord::set(config.atoms_mov.positions, 0, atom,
                            {anchor(0, 3 * atom + 0), anchor(0, 3 * atom + 1),
                             anchor(0, 3 * atom + 2)});
        }

        gpr::Observation init_obs;
        gpr::Observation init_mid;
        init_mid.R = anchor;
        gpr::Coord orient = gpr::Coord::Zero(1, 12);
        orient(0, 10) = 1.0;
        dimer.initialize(params, init_obs, init_mid, orient, config);
        dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
        dimer.setUseHssvdAnalyticCurvature(false);
    };

    initFourAtomDimer(1.0);
    gpr::Coord delta = gpr::Coord::Zero(1, 12);
    delta(0, 10) = -0.10;

    gpr::Coord proposed = anchor + delta;
    EXPECT_FALSE(retractTranslationForTest(anchor, proposed));
    EXPECT_TRUE(proposed.isApprox(anchor, 1.0e-14));

    gpr::Coord sym_anchor(1, 12);
    sym_anchor << -1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.05, 0.0;
    gpr::Coord sym_delta = gpr::Coord::Zero(1, 12);
    sym_delta(0, 1) = 0.05;
    sym_delta(0, 10) = -0.05;
    gpr::Observation midpoint;
    midpoint.R = sym_anchor;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, 12);
    const Eigen::VectorXd escape = sym_delta.row(0).transpose().normalized();
    std::size_t escape_calls = 0;
    pot::PotentialWrapper escape_oracle([&](long n, const double*, const int*,
                                            double* forces, double* energy,
                                            double*, const double*) {
        ++escape_calls;
        *energy = -1.0;
        std::fill(forces, forces + 3 * n, 0.0);
    });
    gpr::Observation recovery = midpoint;
    const bool escaped = dimer.descendMeasuredNegativeMode(
        midpoint, escape, 60.0, sym_delta.norm(), escape_oracle, recovery);
    EXPECT_FALSE(escaped);
    EXPECT_EQ(totalRecoveryCalls(escape_calls), 0u);
    EXPECT_TRUE(recovery.R.isApprox(sym_anchor, 1.0e-14));

    auto fitFourAtomSurface = [&](double minimum_y) {
        gpr::Observation training;
        for (double y: {0.80, 0.90, 1.00, 1.10, 1.20}) {
            gpr::Observation row;
            row.R = anchor;
            row.R(0, 10) = y;
            const double disp = y - minimum_y;
            row.E = gpr::FieldMatrixd::Constant(1, 1, 0.5 * disp * disp);
            row.G = gpr::Coord::Zero(1, 12);
            row.G(0, 10) = disp;
            training.append(row);
        }
        setObservedDataAndFitGPR(training);
        dimer.markGPRModelOptimizedForObservedData();
    };

    initFourAtomDimer(1.0);
    fitFourAtomSurface(1.10);
    dimer.max_iter_new_pairs.outer = 1;
    dimer.divisor_stop_criteria_gpr = 1.0e-6;
    gpr::Observation inner_mid;
    inner_mid.R = anchor;
    inner_mid.E = gpr::FieldMatrixd::Constant(1, 1, 0.5 * 0.10 * 0.10);
    inner_mid.G = gpr::Coord::Zero(1, 12);
    inner_mid.G(0, 10) = -0.10;
    gpr::Coord orient = gpr::Coord::Zero(1, 12);
    orient(0, 10) = 1.0;
    gpr::Coord R_latest_conv;
    gpr::Coord R_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;
    (void)performRotationAndTranslationWithGPR(
        1.0e-6, inner_mid, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0);
    EXPECT_TRUE(inner_mid.R.isApprox(anchor, 1.0e-14));
    EXPECT_TRUE(R_new.isApprox(anchor, 1.0e-14));

    initFourAtomDimer(1.0e-14);
    fitFourAtomSurface(1.00);
    dimer.max_iter_new_pairs.outer = 1;
    dimer.divisor_stop_criteria_gpr = 1.0e-6;
    gpr::Observation rescue_mid;
    rescue_mid.R = anchor;
    rescue_mid.E = gpr::FieldMatrixd::Constant(1, 1, 0.5 * 0.10 * 0.10);
    rescue_mid.G = gpr::Coord::Zero(1, 12);
    rescue_mid.G(0, 10) = -0.10;
    std::vector<Eigen::VectorXd> rescue_measured;
    pot::PotentialWrapper rescue_oracle([&](long n, const double* r, const int*,
                                            double* force, double* energy,
                                            double*, const double*) {
        rescue_measured.emplace_back(
            Eigen::Map<const Eigen::VectorXd>(r, 3 * n));
        const double disp = r[10] - 1.10;
        *energy = 0.5 * disp * disp;
        std::fill(force, force + 3 * n, 0.0);
        force[10] = -disp;
    });
    dimer.performGPRIterations(rescue_mid, orient, rescue_oracle);
    EXPECT_EQ(rescue_measured.size(), 1u);
    EXPECT_TRUE(
        rescue_measured.front().isApprox(anchor.row(0).transpose(), 1.0e-12));
}

TEST_F(AtomicDimerTest, FailedRetractionRejectsCartesianTrial)
{
    verifyFailedRetractionRejectsCartesianTrial();
}

namespace {

Eigen::MatrixXd pairSpringCartesianHessian(const PairSpringSurface& surface,
                                           const gpr::Coord& reference)
{
    Eigen::MatrixXd hessian =
        Eigen::MatrixXd::Zero(reference.cols(), reference.cols());
    for (std::size_t pair = 0; pair < surface.pairs.size(); ++pair) {
        const auto [left, right] = surface.pairs[pair];
        Eigen::VectorXd bond = Eigen::VectorXd::Zero(reference.cols());
        bond.segment<3>(3 * left) = (reference.row(0).segment<3>(3 * left) -
                                     reference.row(0).segment<3>(3 * right))
                                        .transpose() /
                                    surface.lengths[pair];
        bond.segment<3>(3 * right) = -bond.segment<3>(3 * left);
        hessian.noalias() +=
            2.0 * surface.stiffness[pair] * bond * bond.transpose();
    }
    return hessian;
}

}  // namespace

void AtomicDimerTest::verifySuccessfulSurrogateEscapeConditionsEndpoint(
    bool use_index1)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(false);
    model->setDisableOutputNormalization(true);
    model->setActivePosteriorRefits(true);
    const gpr::Observation training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.profile_phase_timing_ = true;
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    // The start sits off the pair-spring critical point, so the linked
    // session takes a step. The trust admits that step.
    dimer.early_params._threshold = 1.0;
    dimer.early_params._use_adaptive_threshold = false;
    dimer.stop_citeria_dimer.force = 1e-8;
    dimer.transition_param.max_step_length = 0.05;
    gpr::Coord start = reference;
    start(0, 0) += 0.02;
    if (use_index1)
        dimer.escape_hessian_ = pairSpringCartesianHessian(surface, reference);

    std::size_t oracle_calls = 0;
    pot::PotentialWrapper oracle = surface.oracle(oracle_calls);
    gpr::Observation midpoint;
    midpoint.R = start;
    const auto fits = dimer.gp_optimize_calls_;
    const auto measured_calls = dimer.getTotalForceCalls();
    const auto rows = dimer.all_obs.R.rows();
    gpr::Observation recovery;
    ASSERT_TRUE(
        dimer.escapeByOrderOneSaddleSession(midpoint, oracle, recovery));
    ASSERT_NE(dimer.kappa_dimer_client_, nullptr);
    EXPECT_EQ(dimer.kappa_dimer_client_->orderOneSessionKind(),
              use_index1 ? 2 : 1);
    EXPECT_GT((recovery.R - start).norm(), 1e-8);
    EXPECT_EQ(totalRecoveryCalls(oracle_calls), 1u);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured_calls + 1);
    EXPECT_EQ(dimer.all_obs.R.rows(), rows + 1);
    EXPECT_EQ(dimer.gp_optimize_calls_, fits + 1);
    EXPECT_FALSE(dimer.hasOptimizedCurrentObservedData());
    using Verdict = gpr::GaussianProcessRegression::MeasuredRowVerdict;
    ASSERT_EQ(model->measuredRowsAgreeWithPosterior(
                  recovery, dimer.convergence_force_norm),
              Verdict::Consistent);

    const Eigen::VectorXd fitted_theta =
        model->getSexpAtCovarianceFunction().combineParameters();
    const auto refreshes = dimer.fixed_theta_refresh_calls_;
    dimer.refitGPRModel(false, recovery, gpr::Coord::Zero(1, reference.cols()));
    EXPECT_EQ(dimer.gp_optimize_calls_, fits + 1)
        << "A successful escape consumes its curvature prefit; the "
           "consistent measured endpoint must condition that model "
           "without another fit";
    EXPECT_EQ(dimer.fixed_theta_refresh_calls_, refreshes + 1);
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
    EXPECT_EQ(model->getSexpAtCovarianceFunction().combineParameters(),
              fitted_theta);
}

void AtomicDimerTest::verifyEscapeGeometryChecks()
{
    initializeRecoveryCommunicator();
    const auto reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    std::size_t calls = 0;
    auto oracle = surface.oracle(calls);
    const auto fits = dimer.gp_optimize_calls_;
    gpr::Observation midpoint, recovery;
    midpoint.R = reference.leftCols(8);
    EXPECT_FALSE(
        dimer.escapeByOrderOneSaddleSession(midpoint, oracle, recovery));
    midpoint.R = reference;
    midpoint.R(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(
        dimer.escapeByOrderOneSaddleSession(midpoint, oracle, recovery));
    EXPECT_EQ(fits, dimer.gp_optimize_calls_);
    EXPECT_EQ(calls, 0u);
    EXPECT_EQ(recovery.R.size(), 0);
}

TEST_F(AtomicDimerTest, MalformedEscapeLeavesModelAndOracleUntouched)
{
    verifyEscapeGeometryChecks();
}

void AtomicDimerTest::verifyDuplicateThreshold()
{
    const double floor = std::sqrt(std::numeric_limits<double>::epsilon());
    gpr::Coord query(1, 3);
    query << 3e200, 4e200, 0.0;
    EXPECT_DOUBLE_EQ(dimer.exactEmdDuplicateThreshold(query), floor * 5e200);
    const double largest = std::numeric_limits<double>::max();
    query << largest, largest, 0;
    EXPECT_DOUBLE_EQ(dimer.exactEmdDuplicateThreshold(query),
                     std::sqrt(2.0) * (floor * largest));
    query(0, 2) = std::numeric_limits<double>::infinity();
    EXPECT_DOUBLE_EQ(dimer.exactEmdDuplicateThreshold(query), floor);
    query.setZero();
    EXPECT_DOUBLE_EQ(dimer.exactEmdDuplicateThreshold(query), floor);
}

TEST_F(AtomicDimerTest, DuplicateThresholdScalesLargeCoordinatesBeforeOverflow)
{
    verifyDuplicateThreshold();
}

TEST_F(AtomicDimerTest, SuccessfulSurrogateEscapeConditionsEndpoint)
{
    verifySuccessfulSurrogateEscapeConditionsEndpoint(false);
}

TEST_F(AtomicDimerTest, SuccessfulIndexOneEscapeConditionsEndpoint)
{
    verifySuccessfulSurrogateEscapeConditionsEndpoint(true);
}

void AtomicDimerTest::verifyMeasuredFallbackConsumesFittedCurvature(
    bool restart, bool external, bool unequal_masses)
{
    initializeRecoveryCommunicator();
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    if (unequal_masses)
        dimer.atoms_config.atomic_masses =
            (Eigen::Vector3d() << 1.0, 12.0, 16.0).finished();
    const PairSpringSurface surface(reference, {-0.05, -0.03, 0.05});
    auto* model = dimer.getGPRModel();
    model->setHssvdBackend(false);
    model->setDisableOutputNormalization(true);
    model->setActivePosteriorRefits(true);
    const gpr::Observation training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    ASSERT_EQ(
        model->setLikelihoodNoiseVariance(1e-4, training),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
    model->markHyperparametersFitted();
    dimer.preserveSeedKernel();
    dimer.markGPRModelOptimizedForObservedData();
    dimer.profile_phase_timing_ = true;
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.dimer_sep = 1e-3;
    dimer.transition_param.max_step_length = 1e-3;
    // The linked session's first step leaves this trust, so the accepted
    // geometry stays put and the measured descent is what moves.
    dimer.early_params._threshold = 1e-8;
    dimer.early_params._use_adaptive_threshold = false;
    dimer.setUseHssvdAnalyticCurvature(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    dimer.setExternalTerminalCertificate(external);
    ASSERT_EQ(dimer.measuredIndexRecoveryEnabled(), !external);

    const Eigen::MatrixXd hessian =
        pairSpringCartesianHessian(surface, reference);
    const Eigen::MatrixXd physical =
        gpr::optim::physicalCurvatureBasis(reference, dimer.atoms_config);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
        physical.transpose() * hessian * physical);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    ASSERT_LT(spectrum.eigenvalues()(1), 0.0);
    const Eigen::VectorXd kick = physical * spectrum.eigenvectors().col(1);
    const gpr::Coord orientation =
        (physical * spectrum.eigenvectors().col(0)).transpose();

    constexpr double quartic = 1e4;
    std::size_t calls = 0;
    pot::PotentialWrapper oracle([&](long n, const double* positions,
                                     const int*, double* forces, double* energy,
                                     double*, const double*) {
        ++calls;
        const Eigen::VectorXd x =
            Eigen::Map<const Eigen::VectorXd>(positions, 3 * n);
        const Eigen::VectorXd delta = x - reference.row(0).transpose();
        const double squared_distance = delta.squaredNorm();
        const auto [pair_energy, pair_gradient] = surface(x);
        *energy =
            pair_energy + 0.25 * quartic * squared_distance * squared_distance;
        Eigen::Map<Eigen::VectorXd>(forces, 3 * n) =
            -pair_gradient - quartic * squared_distance * delta;
    });
    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, reference.cols());
    const auto fits = dimer.gp_optimize_calls_;
    gpr::Observation recovery;
    if (restart) {
        dimer.middle_point_final = midpoint;
        ASSERT_TRUE(dimer.restartFromHigherOrderPoint(
            hessian, kick, gpr::Observation(), oracle));
        EXPECT_TRUE(dimer.measuredIndexRecoveryEnabled());
        ASSERT_EQ(dimer.index_search_directions_.cols(), 2);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> measured_pair(
            dimer.index_search_directions_.transpose() * hessian *
            dimer.index_search_directions_);
        ASSERT_EQ(measured_pair.info(), Eigen::Success);
        EXPECT_LT(measured_pair.eigenvalues()(1), 0.0);
        recovery = dimer.middle_point_init;
        const Eigen::MatrixXd recovered_physical =
            gpr::optim::physicalCurvatureBasis(recovery.R, dimer.atoms_config);
        EXPECT_LT((dimer.index_search_directions_ -
                   recovered_physical * recovered_physical.transpose() *
                       dimer.index_search_directions_)
                      .norm(),
                  1e-12);
        if (unequal_masses) {
            gpr::AtomsConfiguration unit_masses = dimer.atoms_config;
            unit_masses.atomic_masses = Eigen::Vector3d::Ones();
            const Eigen::MatrixXd unit_basis =
                gpr::optim::physicalCurvatureBasis(recovery.R, unit_masses);
            EXPECT_GT((dimer.index_search_directions_ -
                       unit_basis * unit_basis.transpose() *
                           dimer.index_search_directions_)
                          .norm(),
                      1e-4)
                << "the retained mode must use the mass metric, not the "
                   "unit-mass vibrational space";
        }
    } else {
        dimer.updateLocation(orientation, midpoint.R, dimer.image1.R);
        dimer.evaluateAccurateEnergyAndForce(dimer.image1, oracle, false);
        ASSERT_FALSE(dimer.resolveAdditionalNegativeMode(midpoint, orientation,
                                                         oracle, recovery));
    }
    ASSERT_NE(dimer.kappa_dimer_client_, nullptr);
    EXPECT_EQ(dimer.kappa_dimer_client_->orderOneSessionKind(),
              restart ? 2 : 1);
    ASSERT_GT((recovery.R - reference).norm(), 0.0);
    ASSERT_LT(recovery.E(0), midpoint.E(0));
    const auto prefit_count = restart ? 2 : 1;
    EXPECT_EQ(dimer.gp_optimize_calls_, fits + prefit_count);
    if (restart) {
        EXPECT_GE(totalRecoveryCalls(calls), 2u);
    }
    const auto measured = totalRecoveryCalls(calls);
    EXPECT_EQ(dimer.getTotalForceCalls(), measured);
    EXPECT_EQ(dimer.all_obs.R.rows(), training.R.rows() + measured -
                                          dimer.last_certificate_probe_calls_);
    ASSERT_GT(dimer.refit_oracle_batch_.R.rows(), 0);
    using Verdict = gpr::GaussianProcessRegression::MeasuredRowVerdict;
    ASSERT_EQ(model->measuredRowsAgreeWithPosterior(
                  dimer.refit_oracle_batch_, dimer.convergence_force_norm),
              Verdict::Consistent);
    ASSERT_FALSE(dimer.hasOptimizedCurrentObservedData());
    const Eigen::VectorXd fitted_theta =
        model->getSexpAtCovarianceFunction().combineParameters();
    const auto refreshes = dimer.fixed_theta_refresh_calls_;
    dimer.refitGPRModel(false, recovery, orientation);
    EXPECT_EQ(dimer.gp_optimize_calls_, fits + prefit_count)
        << "A completed prefit consumes curvature even when the surrogate "
           "stays at its midpoint";
    EXPECT_EQ(dimer.fixed_theta_refresh_calls_, refreshes + 1);
    EXPECT_EQ(model->getSexpAtCovarianceFunction().combineParameters(),
              fitted_theta);
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
    EXPECT_EQ(dimer.refit_oracle_batch_.R.rows(), 0);
    EXPECT_TRUE(model->isDecomposedSuccessfully());
}

TEST_F(AtomicDimerTest, MeasuredFallbackConditionsCompletedSurrogatePrefit)
{
    verifyMeasuredFallbackConsumesFittedCurvature(false);
}

TEST_F(AtomicDimerTest, HigherOrderFallbackConditionsCompletedSurrogatePrefit)
{
    verifyMeasuredFallbackConsumesFittedCurvature(true);
}

TEST_F(AtomicDimerTest, FullStencilRejectionEnablesMeasuredIndexRecovery)
{
    verifyMeasuredFallbackConsumesFittedCurvature(true, true);
}

TEST_F(AtomicDimerTest, HigherOrderRestartUsesThePhysicalMassMetric)
{
    verifyMeasuredFallbackConsumesFittedCurvature(true, true, true);
}

namespace {

// Inverted parabola in the bond length with its top at 3.6.
void otgpdBondRow(double length, gpr::Observation& rows)
{
    gpr::Observation row;
    row.R = gpr::Coord::Zero(1, 6);
    row.R(0, 5) = length;
    const double displacement = length - 3.6;
    row.E =
        gpr::FieldMatrixd::Constant(1, 1, -0.5 * displacement * displacement);
    row.G = gpr::Coord::Zero(1, 6);
    row.G(0, 2) = displacement;
    row.G(0, 5) = -displacement;
    rows.append(row);
}

gpr::Observation otgpdBondRows()
{
    gpr::Observation rows;
    for (double length: {3.2, 3.4, 3.5, 3.7, 3.9})
        otgpdBondRow(length, rows);
    return rows;
}

gpr::Observation otgpdPairRows(
    std::initializer_list<std::pair<double, double>> rows)
{
    gpr::Observation out;
    for (const auto& row: rows) {
        gpr::Observation sample;
        sample.R = gpr::Coord::Zero(1, 6);
        sample.R(0, 5) = row.first;
        sample.E = gpr::FieldMatrixd::Constant(1, 1, row.second);
        sample.G = gpr::Coord::Zero(1, 6);
        out.append(sample);
    }
    return out;
}

double otgpdDescriptorRange(const gpr::Observation& rows,
                            const gpr::AtomsConfiguration& atoms)
{
    aux::Distance distance;
    gpr::FieldMatrixd dist;
    gpr::FieldMatrixd unit(1, 1);
    unit.setConstant(1.0);
    distance.dist_at(rows.R, rows.R, atoms, unit, dist);
    return dist.size() > 0 ? dist.maxCoeff() : 0.0;
}

void expectOtgpdSeeds(gpr::GaussianProcessRegression& gp,
                      const gpr::Observation& rows,
                      const gpr::AtomsConfiguration& atoms)
{
    constexpr double kQuantile = 0.6744897501960817;
    const double mean = rows.E.mean();
    const double range_y = rows.E.maxCoeff() - rows.E.minCoeff();
    const double range_x = otgpdDescriptorRange(rows, atoms);
    auto& kernel = gp.getSexpAtCovarianceFunction();
    EXPECT_DOUBLE_EQ(gp.outputMean(), 0.0);
    EXPECT_DOUBLE_EQ(gp.outputScale(), 1.0);
    EXPECT_NEAR(gp.getConstantCovarianceFunction().getConstSigma2(),
                std::max(1.0, mean * mean), 1e-12);
    EXPECT_NEAR(kernel.getMagnSigma2(), std::pow(kQuantile * range_y / 3.0, 2),
                1e-9);
    ASSERT_EQ(kernel.getLengthScaleRef().size(), atoms.n_pt);
    EXPECT_NEAR(kernel.getLengthScaleRef()(0, 0), kQuantile * range_x / 3.0,
                1e-6);
    EXPECT_NEAR(kernel.getPriorParametersSqrtt().getS2(),
                std::max(1.0, (range_y / 3.0) * (range_y / 3.0)), 1e-12);
    EXPECT_NEAR(kernel.getPriorParametersGaussian().getS2(),
                std::max(1.0, (range_x / 3.0) * (range_x / 3.0)), 1e-9);
}

gpr::Coord otgpdBondAxis()
{
    gpr::Coord axis = gpr::Coord::Zero(1, 6);
    axis(0, 2) = -std::sqrt(0.5);
    axis(0, 5) = std::sqrt(0.5);
    return axis;
}

gpr::AtomsConfiguration otgpdTwoElementConfig()
{
    // Two of each element: pair types H-H, H-O and O-O.
    constexpr int n_atoms = 4;
    gpr::AtomsConfiguration config;
    config.positions.resize(1, 3 * n_atoms);
    config.positions.setZero();
    // H H O O. The second row of the descriptor check moves the second H
    // from x = 2 to x = 4. See kOtgpdHandDescriptorRange.
    const double xyz[n_atoms][3] = {
        {0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 2.0, 2.0}};
    for (int atom = 0; atom < n_atoms; ++atom) {
        config.positions(0, 3 * atom + 0) = xyz[atom][0];
        config.positions(0, 3 * atom + 1) = xyz[atom][1];
        config.positions(0, 3 * atom + 2) = xyz[atom][2];
    }
    config.is_frozen.resize(1, n_atoms);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.id.resize(1, n_atoms);
    config.type.resize(1, n_atoms);
    config.atomicNrs.resize(1, n_atoms);
    for (int atom = 0; atom < n_atoms; ++atom) {
        config.id(0, atom) = atom;
        const int element = atom < 2 ? 0 : 1;
        config.type(0, atom) = element;
        config.atomicNrs(0, atom) = element == 0 ? 1 : 8;
    }
    config.pairtype.resize(2, 2);
    config.pairtype(0, 0) = 0;
    config.pairtype(0, 1) = 1;
    config.pairtype(1, 0) = 1;
    config.pairtype(1, 1) = 2;
    config.n_pt = 3;
    config.atoms_mov.resize(n_atoms);
    config.atoms_mov.type.resize(1, n_atoms);
    for (int atom = 0; atom < n_atoms; ++atom) {
        config.atoms_mov.type(0, atom) = config.type(0, atom);
        gpr::coord::set(config.atoms_mov.positions, 0, atom,
                        {xyz[atom][0], xyz[atom][1], xyz[atom][2]});
    }
    return config;
}

// Row A is the geometry in otgpdTwoElementConfig. Row B moves the second
// H from x = 2 to x = 4. At unit length each pair adds 2*(1/r_a - 1/r_b)^2,
// then the range is the square root.
// HH 2 -> 4 contributes 2*(1/2 - 1/4)^2 = 1/8.
// H0-O2, H0-O3 and O-O are unchanged.
// H1-O2 is 2*sqrt(2) -> 2*sqrt(5):
//   2*(1/(2*sqrt(2)) - 1/(2*sqrt(5)))^2 = (7 - 2*sqrt(10))/20.
// H1-O3 is 2*sqrt(3) -> 2*sqrt(6):
//   2*(1/(2*sqrt(3)) - 1/(2*sqrt(6)))^2 = (3 - 2*sqrt(2))/12.
const double kOtgpdHandDescriptorRange =
    std::sqrt(1.0 / 8.0 + (7.0 - 2.0 * std::sqrt(10.0)) / 20.0 +
              (3.0 - 2.0 * std::sqrt(2.0)) / 12.0);

gpr::Observation otgpdTwoElementRows(const gpr::Coord& reference)
{
    gpr::Observation rows;
    gpr::Observation row;
    row.R = reference;
    row.E = gpr::FieldMatrixd::Zero(1, 1);
    row.G = gpr::Coord::Zero(1, reference.cols());
    rows.append(row);
    row.R(0, 3) = 4.0;
    rows.append(row);
    return rows;
}

pot::PotentialWrapper::ForceFn otgpdTwoElementOracle(int& calls)
{
    // HH is an inverted well (negative curvature) with its maximum at 1.5.
    // The start sits at 2, off that saddle. OO and the four HO bonds are
    // harmonic and at rest in the start geometry, with a stiffer OO spring.
    return [&calls](long n, const double* r, const int*, double* force,
                    double* energy, double*, const double*) {
        ++calls;
        auto place = [r](int atom) {
            return Eigen::Vector3d(r[3 * atom], r[3 * atom + 1],
                                   r[3 * atom + 2]);
        };
        struct Bond {
            int a;
            int b;
            double k;
            double rest;
        };
        const double ho = 2.0 * std::sqrt(2.0);
        const Bond bonds[] = {
            {0, 1, -2.0, 1.5}, {2, 3, 6.0, 2.0},
            {0, 2, 0.4, 2.0},  {0, 3, 0.4, ho},
            {1, 2, 0.4, ho},   {1, 3, 0.4, 2.0 * std::sqrt(3.0)},
        };
        *energy = 0.0;
        std::fill(force, force + 3 * n, 0.0);
        for (const Bond& bond: bonds) {
            const Eigen::Vector3d delta = place(bond.a) - place(bond.b);
            const double length = delta.norm();
            const double stretch = length - bond.rest;
            *energy += 0.5 * bond.k * stretch * stretch;
            if (length <= 0.0) continue;
            const Eigen::Vector3d push = bond.k * stretch / length * delta;
            for (int axis = 0; axis < 3; ++axis) {
                force[3 * bond.a + axis] -= push(axis);
                force[3 * bond.b + axis] += push(axis);
            }
        }
    };
}

pot::PotentialWrapper::ForceFn otgpdBondOracle(int& calls)
{
    return [&calls](long n, const double* r, const int*, double* force,
                    double* energy, double*, const double*) {
        ++calls;
        const double displacement = r[5] - r[2] - 3.6;
        *energy = -10.0 - 0.5 * displacement * displacement;
        std::fill(force, force + 3 * n, 0.0);
        force[2] = -displacement;
        force[5] = displacement;
    };
}

}  // namespace

void AtomicDimerTest::prepareOtgpdSearch(bool enabled, double force_tolerance,
                                         gpr::Index_t outer_limit,
                                         int report_level)
{
    initializeRecoveryCommunicator();
    initializeDimerForFirstStepTrustTest(dimer, force_tolerance, true, 0.4, 200,
                                         report_level);
    dimer.max_iter_new_pairs.outer = outer_limit;
    dimer.max_iter_relax_rot.inner = 5;
    dimer.transition_param.max_step_length = 0.05;
    dimer.transition_param.rotrem_thresh = 50000.0;
    dimer.convergence_force_norm = ConvergenceNormType::L2_NORM;
    dimer.evaluate_image1_each_phase_ = false;
    dimer.setRejectHigherIndexSurrogateConvergence(false);
    if (enabled) dimer.setOtgpdSearch(true);
}

void AtomicDimerTest::verifyOtgpdFitSeeds()
{
    prepareOtgpdSearch(true, 0.05, 1);
    auto* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);
    gpr::Observation rows = otgpdBondRows();
    rows.E.array() += 2.0;
    const double mean = rows.E.mean();
    const double range_y = rows.E.maxCoeff() - rows.E.minCoeff();
    const double range_x = otgpdDescriptorRange(rows, dimer.atoms_config);
    EXPECT_GT(std::abs(mean), 1.0);
    EXPECT_LT(range_y / 3.0, 1.0);
    EXPECT_NEAR(range_x, std::sqrt(2.0) * (1.0 / 3.2 - 1.0 / 3.9), 1e-9);
    gp->setHyperparameters(rows, dimer.atoms_config, true, true, true);
    expectOtgpdSeeds(*gp, rows, dimer.atoms_config);

    auto& kernel = gp->getSexpAtCovarianceFunction();
    kernel.setMagnSigma2(0.3);
    kernel.getLengthScaleRef().setConstant(0.7);
    gp->getConstantCovarianceFunction().setConstSigma2(9.0);
    auto sqrt_prior = kernel.getPriorParametersSqrtt();
    sqrt_prior.setS2(4.0);
    kernel.setPriorParametersSqrtt(sqrt_prior);
    gp->setHyperparameters(rows, dimer.atoms_config, false, true, true);
    EXPECT_DOUBLE_EQ(kernel.getMagnSigma2(), 0.3);
    EXPECT_DOUBLE_EQ(kernel.getLengthScaleRef()(0, 0), 0.7);
    EXPECT_NEAR(gp->getConstantCovarianceFunction().getConstSigma2(),
                mean * mean, 1e-12);
    EXPECT_NEAR(kernel.getPriorParametersSqrtt().getS2(), 1.0, 1e-12);

    gp->getConstantCovarianceFunction().setConstSigma2(9.0);
    sqrt_prior.setS2(4.0);
    kernel.setPriorParametersSqrtt(sqrt_prior);
    auto gaussian = kernel.getPriorParametersGaussian();
    gaussian.setS2(7.0);
    kernel.setPriorParametersGaussian(gaussian);
    gp->setHyperparameters(rows, dimer.atoms_config, false, false, false);
    EXPECT_DOUBLE_EQ(kernel.getMagnSigma2(), 0.3);
    EXPECT_DOUBLE_EQ(kernel.getLengthScaleRef()(0, 0), 0.7);
    EXPECT_DOUBLE_EQ(gp->getConstantCovarianceFunction().getConstSigma2(), 9.0);
    EXPECT_DOUBLE_EQ(kernel.getPriorParametersSqrtt().getS2(), 4.0);
    EXPECT_NEAR(kernel.getPriorParametersGaussian().getS2(), 1.0, 1e-12);

    gpr::Observation wide = otgpdPairRows({{0.25, 0.0}, {4.0, 6.0}});
    const double wide_y = wide.E.maxCoeff() - wide.E.minCoeff();
    const double wide_x = otgpdDescriptorRange(wide, dimer.atoms_config);
    EXPECT_GT(std::abs(wide.E.mean()), 1.0);
    EXPECT_GT(wide_y / 3.0, 1.0);
    EXPECT_GT(wide_x / 3.0, 1.0);
    gp->setHyperparameters(wide, dimer.atoms_config, true, true, true);
    expectOtgpdSeeds(*gp, wide, dimer.atoms_config);

    gpr::Observation quiet = otgpdPairRows({{3.2, 0.2}, {3.2, 0.2}});
    EXPECT_LT(std::abs(quiet.E.mean()), 1.0);
    gp->setHyperparameters(quiet, dimer.atoms_config, true, true, true);
    expectOtgpdSeeds(*gp, quiet, dimer.atoms_config);
    EXPECT_DOUBLE_EQ(gp->getConstantCovarianceFunction().getConstSigma2(), 1.0);
}

void AtomicDimerTest::verifyOtgpdFitKeepsRawTargets()
{
    prepareOtgpdSearch(true, 0.05, 1, 1);
    dimer.all_obs = otgpdBondRows();
    dimer.markObservedDataChanged();
    auto* gp = dimer.getGPRModel();
    std::ostringstream fit_log;
    const auto previous_log = std::clog.rdbuf(fit_log.rdbuf());
    struct RestoreLog {
        std::streambuf* previous;
        ~RestoreLog()
        {
            std::clog.rdbuf(previous);
        }
    } restore{previous_log};
    dimer.fitOtgpdModel(true);
    std::clog.rdbuf(previous_log);
    const std::string logged = fit_log.str();
    const std::string strength_mark = "Effective barrier strength ";
    const auto strength_at = logged.find(strength_mark);
    ASSERT_NE(strength_at, std::string::npos);
    const double strength =
        std::stod(logged.substr(strength_at + strength_mark.size()));
    const double samples =
        static_cast<double>(gpr::coord::numPoints(dimer.all_obs.R));
    EXPECT_NEAR(strength, std::min(0.5, 1e-4 + 1e-3 * samples), 1e-12);
    const std::string ceiling_mark = "Barrier at ";
    const auto ceiling_at = logged.find(ceiling_mark);
    ASSERT_NE(ceiling_at, std::string::npos);
    EXPECT_NEAR(std::stod(logged.substr(ceiling_at + ceiling_mark.size())),
                std::log(2.0), 1e-6);
    EXPECT_DOUBLE_EQ(gp->lastObjectiveFrameScaleForTesting(), 1.0);
    EXPECT_FALSE(gp->lastScgFallbackUsedForTesting());
    EXPECT_LT(gp->getSexpAtCovarianceFunction().getMagnSigma2(), 2.0);
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
    gpr::Observation probe;
    otgpdBondRow(3.5, probe);
    const gpr::Observation truth = probe;
    gp->calculatePotential(probe);
    EXPECT_NEAR(probe.E(0, 0), truth.E(0, 0), 5e-3);
    EXPECT_NEAR(probe.G(0, 5), truth.G(0, 5), 5e-2);
}

void AtomicDimerTest::verifyOtgpdFitRefreshesPriorsWhenSexpatSeedStays()
{
    prepareOtgpdSearch(true, 0.05, 1);
    dimer.all_obs = otgpdBondRows();
    dimer.all_obs.E.array() += 2.0;
    dimer.markObservedDataChanged();
    auto* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);
    const double mean = dimer.all_obs.E.mean();
    const double range_y =
        dimer.all_obs.E.maxCoeff() - dimer.all_obs.E.minCoeff();
    const double range_x =
        otgpdDescriptorRange(dimer.all_obs, dimer.atoms_config);
    const double expected_sqrt =
        std::max(1.0, (range_y / 3.0) * (range_y / 3.0));
    const double expected_length_prior =
        std::max(1.0, (range_x / 3.0) * (range_x / 3.0));
    EXPECT_GT(std::abs(mean), 1.0);
    EXPECT_DOUBLE_EQ(expected_sqrt, 1.0);

    gp->setHyperparameters(dimer.all_obs, dimer.atoms_config, true, true, true);
    auto& kernel = gp->getSexpAtCovarianceFunction();
    auto sqrt_prior = kernel.getPriorParametersSqrtt();
    sqrt_prior.setS2(4.0);
    kernel.setPriorParametersSqrtt(sqrt_prior);
    auto gaussian = kernel.getPriorParametersGaussian();
    gaussian.setS2(7.0);
    kernel.setPriorParametersGaussian(gaussian);

    dimer.fitOtgpdModel(false);

    EXPECT_NEAR(kernel.getPriorParametersSqrtt().getS2(), expected_sqrt, 1e-12);
    EXPECT_NEAR(kernel.getPriorParametersGaussian().getS2(),
                expected_length_prior, 1e-9);
}

void AtomicDimerTest::verifyOtgpdStopCriteria()
{
    prepareOtgpdSearch(false, 0.05, 1);
    gpr::Observation row;
    row.R = dimer.middle_point_init.R;
    row.E = gpr::FieldMatrixd::Zero(1, 1);
    row.G = gpr::Coord::Zero(1, 6);
    row.G(0, 2) = 3.0;
    row.G(0, 5) = -4.0;
    EXPECT_FALSE(dimer.otgpdSearch());
    EXPECT_FALSE(dimer.rgmin_trans_->otgpdPolicy());
    EXPECT_DOUBLE_EQ(dimer.surrogateForceTolerance(row), 0.5);
    EXPECT_DOUBLE_EQ(dimer.initialRotationStopCriterion(), 0.0873);

    dimer.setOtgpdSearch(true);
    EXPECT_TRUE(dimer.rgmin_trans_->otgpdPolicy());
    EXPECT_DOUBLE_EQ(dimer.surrogateForceTolerance(row), 0.4);
    EXPECT_DOUBLE_EQ(dimer.initialRotationStopCriterion(), 0.00873);
    dimer.stop_citeria_dimer.angle_rotation = 0.5;
    EXPECT_DOUBLE_EQ(dimer.initialRotationStopCriterion(), 0.01);

    dimer.early_params._use_adaptive_threshold = false;
    dimer.early_params._dist_metric = DistanceMetricType::EMD;
    dimer.early_params._threshold = 0.4;
    dimer.getGPRModel()
        ->getSexpAtCovarianceFunction()
        .getLengthScaleRef()
        .setConstant(2.5);
    dimer.model_force_error_ = 0.0;
    dimer.model_force_scale_ = 1.0;
    dimer.model_energy_error_ = 0.0;
    dimer.model_energy_scale_ = 1.0;
    gpr::Coord reference = dimer.middle_point_init.R;
    gpr::Coord moved = reference;
    moved(0, 5) += 0.05;
    const auto held = dimer.evaluateInterAtomicTrustDistance(moved, reference);
    EXPECT_DOUBLE_EQ(held.threshold, 0.4);
    dimer.setOtgpdSearch(false);
    const auto widened =
        dimer.evaluateInterAtomicTrustDistance(moved, reference);
    EXPECT_DOUBLE_EQ(widened.threshold, 2.5);

    EXPECT_FALSE(dimer.rgmin_trans_->otgpdPolicy());
    EXPECT_FALSE(dimer.getGPRModel()->otgpdFit());
}

void AtomicDimerTest::verifyOtgpdRelaxation()
{
    prepareOtgpdSearch(true, 0.05, 1);
    setObservedDataAndFitGPR(otgpdBondRows());
    gpr::Observation middle;
    otgpdBondRow(3.5, middle);
    gpr::Coord orient = otgpdBondAxis();
    gpr::Coord latest, previous, latest_orient, previous_orient, trial;
    gpr::Index_t exhausted = 0, rejected = 0;
    const auto relax = [&](double tolerance) {
        return dimer.performOtgpdRelaxation(
            tolerance, middle, orient, latest, previous, latest_orient,
            previous_orient, trial, exhausted, rejected, 0);
    };

    dimer.early_params._use_adaptive_threshold = false;
    dimer.early_params._threshold = 0.0;
    const gpr::Coord start = middle.R;
    EXPECT_LT(relax(1e-8), 0.0);
    EXPECT_EQ(rejected, 1);
    EXPECT_EQ(exhausted, 0);
    EXPECT_EQ(latest.size(), 0);
    EXPECT_EQ(previous.size(), 0);
    EXPECT_GT((middle.R - start).norm(), 0.0);
    EXPECT_GT((trial - middle.R).norm(), 0.0);

    dimer.early_params._threshold = 10.0;
    dimer.max_iter_new_pairs.inner = 3;
    relax(1e-8);
    EXPECT_EQ(exhausted, 1);
    EXPECT_EQ(previous.size(), 0);

    dimer.assume_many_iterations = false;
    relax(1e-8);
    EXPECT_EQ(exhausted, 2);
    ASSERT_EQ(previous.size(), middle.R.size());
    EXPECT_EQ((previous - middle.R).norm(), 0.0);

    relax(10.0);
    ASSERT_EQ(latest.size(), middle.R.size());
    EXPECT_EQ((latest - middle.R).norm(), 0.0);
    EXPECT_EQ((latest_orient - orient).norm(), 0.0);
}

void AtomicDimerTest::verifyOtgpdSearchMeasuresEveryPhase()
{
    prepareOtgpdSearch(true, 0.08, 100);
    int calls = 0;
    pot::PotentialWrapper oracle(otgpdBondOracle(calls));
    dimer.execute(oracle);
    ASSERT_TRUE(dimer.getConverged());
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::ForceConverged);
    const auto& phases = dimer.getPhaseHistory();
    ASSERT_FALSE(phases.empty());
    EXPECT_EQ(calls, static_cast<int>(phases.size()) + 2);
    EXPECT_EQ(dimer.all_obs.R.rows(), calls);
    EXPECT_EQ(static_cast<std::size_t>(dimer.getIterations()), phases.size());
    for (const auto& phase: phases)
        EXPECT_TRUE(phase.oracle_certified);
    EXPECT_LT(phases.back().gradient.norm(), 0.08);
    const Eigen::VectorXd end = dimer.getFinalCoordOfMidPoint();
    EXPECT_NEAR(end(5) - end(2), 3.6, 0.06);
}

void AtomicDimerTest::verifyOtgpdSearchStopsAtPhaseBudget()
{
    prepareOtgpdSearch(true, 1e-6, 2);
    int calls = 0;
    pot::PotentialWrapper oracle(otgpdBondOracle(calls));
    dimer.execute(oracle);
    EXPECT_FALSE(dimer.getConverged());
    EXPECT_EQ(dimer.getRelaxationTerminationReason(),
              atmd::DimerRelaxationTerminationReason::PhaseBudget);
    EXPECT_EQ(dimer.getPhaseHistory().size(), 2u);
    EXPECT_EQ(calls, 4);
    EXPECT_EQ(dimer.all_obs.R.rows(), 4);
}

TEST_F(AtomicDimerTest, OtgpdFitUsesThePublishedSeeds)
{
    verifyOtgpdFitSeeds();
}

TEST_F(AtomicDimerTest, OtgpdFitKeepsRawTargetsWithoutFallback)
{
    verifyOtgpdFitKeepsRawTargets();
}

TEST_F(AtomicDimerTest, OtgpdFitRefreshesPriorsWhenSexpatSeedStays)
{
    verifyOtgpdFitRefreshesPriorsWhenSexpatSeedStays();
}

TEST_F(AtomicDimerTest, OtgpdSearchSelectsThePublishedStopCriteria)
{
    verifyOtgpdStopCriteria();
}

TEST_F(AtomicDimerTest, OtgpdRelaxationRejectsStepsOutsideTheTrustRegion)
{
    verifyOtgpdRelaxation();
}

TEST_F(AtomicDimerTest, OtgpdSearchMeasuresAndKeepsEveryPhase)
{
    verifyOtgpdSearchMeasuresEveryPhase();
}

TEST_F(AtomicDimerTest, OtgpdSearchStopsAtThePhaseBudget)
{
    verifyOtgpdSearchStopsAtPhaseBudget();
}

void AtomicDimerTest::verifyOtgpdSeveralPairTypes()
{
    gpr::InputParameters params;
    params.dimer_sep.value = 0.01;
    params.method_rot.value = "LBFGS_alg";
    params.method_trans.value = "LBFGS_alg";
    params.param_trans.value[0] = 0.1;
    params.param_trans.value[1] = 0.05;
    params.T_dimer.value = 1e-3;
    params.T_anglerot_init.value = 0.0873;
    params.T_anglerot_gp.value = 0.1;
    params.initrot_nogp.value = 0;
    params.num_iter_rot_gp.value = 4;
    params.divisor_T_dimer_gp.value = 10;
    params.disp_max.value = 0.5;
    params.ratio_at_limit.value = 2.0 / 3.0;
    params.num_bigiter.value = 3;
    params.num_iter.value = 12;
    params.islarge_num_iter.value = 1;
    params.gp_sigma2.value = 1e-7;
    params.jitter_sigma2.value = 0.0;
    params.sigma2.value = 1e-5;
    params.prior_mu.value = 0.0;
    params.prior_nu.value = 28;
    params.prior_s2.value = 1.0;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 400;
    params.tolerance_func.value = 1e-2;
    params.tolerance_sol.value = 1e-2;
    params.lambda_limit.value = 1e16;
    params.lambda.value = 100.0;
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.es_threshold.value = 0.4;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 10;
    params.rot_opt.value = "lbfgs";
    params.rotation_removal_projection_threshold.value = 50000.0;
    params.report_level.value = 0;

    const gpr::AtomsConfiguration config = otgpdTwoElementConfig();
    gpr::Observation init_mid;
    init_mid.R = config.positions;
    gpr::Coord orient = gpr::Coord::Zero(1, config.positions.cols());
    orient(0, 3) = 1.0;
    gpr::Observation init_obs;
    initializeRecoveryCommunicator();
    dimer.initialize(params, init_obs, init_mid, orient, config);
    dimer.setOtgpdSearch(true);
    auto* gp = dimer.getGPRModel();
    ASSERT_NE(gp, nullptr);

    const gpr::Observation rows = otgpdTwoElementRows(config.positions);
    const double library = otgpdDescriptorRange(rows, dimer.atoms_config);
    EXPECT_NEAR(library, kOtgpdHandDescriptorRange, 1e-12);
    gp->setHyperparameters(rows, dimer.atoms_config, true, true, true);
    expectOtgpdSeeds(*gp, rows, dimer.atoms_config);
    const auto& seeds = gp->getSexpAtCovarianceFunction().getLengthScaleRef();
    ASSERT_EQ(seeds.size(), 3);
    const double seed = 0.6744897501960817 * kOtgpdHandDescriptorRange / 3.0;
    for (Eigen::Index pair = 0; pair < seeds.size(); ++pair)
        EXPECT_NEAR(seeds(0, pair), seed, 1e-6) << "pair " << pair;

    int calls = 0;
    pot::PotentialWrapper oracle(otgpdTwoElementOracle(calls));
    dimer.execute(oracle);
    EXPECT_FALSE(gp->failedOptim());
    EXPECT_GT(calls, 2);
    EXPECT_GT(dimer.all_obs.R.rows(), 2);
    const auto& phases = dimer.getPhaseHistory();
    EXPECT_GE(phases.size(), 1u);
    EXPECT_LE(phases.size(), 3u);
    const Eigen::VectorXd end = dimer.getFinalCoordOfMidPoint();
    const double moved = (end - init_mid.R.row(0).transpose()).norm();
    EXPECT_GT(moved, 1e-3);

    const auto& fitted = gp->getSexpAtCovarianceFunction().getLengthScaleRef();
    ASSERT_EQ(fitted.size(), 3);
    EXPECT_TRUE(fitted.allFinite());
    EXPECT_GT(fitted.maxCoeff() - fitted.minCoeff(), 0.5);
}

TEST_F(AtomicDimerTest, OtgpdSeveralPairTypesFitDistinctLengthScales)
{
    verifyOtgpdSeveralPairTypes();
}

void AtomicDimerTest::verifySellaInternalRelaxationWithAnalyticHvp()
{
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    const PairSpringSurface surface(reference, {-0.05, 0.05, 0.05});
    dimer.getGPRModel()->setHssvdBackend(true);
    dimer.getGPRModel()->setDisableOutputNormalization(true);
    const gpr::Observation training = surface.stencilTraining(reference);
    setObservedDataAndFitGPR(training);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.E_zero_level = gpr::FieldMatrixd::Zero(1, 1);
    dimer.early_params._threshold = 1.0;
    dimer.early_params._use_adaptive_threshold = false;
    dimer.max_iter_new_pairs.inner = 10;
    dimer.setUseSellaInternal(true);
    EXPECT_TRUE(dimer.useSellaInternal());

    gpr::Coord start = reference;
    start(0, 3) += 0.04;
    start(0, 6) -= 0.04;
    {
        gpr::neb::RgSellaSaddle probe_session;
        auto& client = dimer.saddleClient();
        const Eigen::VectorXd start_vec = start.row(0).transpose();
        const Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);
        ASSERT_TRUE(dimer.bindOrderOneSellaSession(probe_session, client, 3,
                                                   start_vec, masses, 1e-5));
        EXPECT_TRUE(probe_session.isInternal());
    }
    gpr::Observation middle_point;
    middle_point.R = start;
    gpr::Coord orient = gpr::Coord::Zero(1, reference.cols());
    orient(0, 3) = 1.0;
    orient(0, 6) = -1.0;
    orient.normalize();

    gpr::Coord R_latest_conv;
    gpr::Coord R_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;
    bool require_midpoint_oracle = false;
    atmd::DimerSurrogateActionCertificate first_action;
    const auto hvp_calls_before = dimer.gp_predict_mean_calls_;

    const double curvature = dimer.performRotationAndTranslationWithGPR(
        1e-5, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1, 0,
        require_midpoint_oracle, &first_action);

    ASSERT_NE(dimer.kappa_dimer_client_, nullptr);
    EXPECT_EQ(dimer.kappa_dimer_client_->orderOneSessionKind(), 1);
    EXPECT_TRUE(std::isfinite(curvature));
    EXPECT_GT((middle_point.R - start).norm(), 0.0);
    EXPECT_GT(dimer.gp_predict_mean_calls_, hvp_calls_before);
    EXPECT_TRUE(first_action.valid);
}

void AtomicDimerTest::verifySellaInternalSubsystemFallsBackToCartesian()
{
    const gpr::Coord reference = triatomicReference();
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    auto& atoms = dimer.atoms_config;
    atoms.is_frozen(0, 2) = FROZEN_ATOM;
    atoms.atoms_mov.resize(2);
    atoms.atoms_mov.positions = reference.leftCols(6);
    atoms.atoms_mov.type = atoms.type.leftCols(2);
    atoms.atoms_froz_active.resize(1);
    atoms.atoms_froz_active.positions = reference.rightCols(3);
    atoms.atoms_froz_active.type = atoms.type.rightCols(1);

    gpr::neb::RgSellaSaddle session;
    auto& client = dimer.saddleClient();
    const Eigen::VectorXd start = reference.leftCols(6).transpose();
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(2);
    ASSERT_TRUE(dimer.bindOrderOneSellaSession(session, client, 2, start,
                                               masses, 1e-3));
    EXPECT_FALSE(session.isInternal());
    EXPECT_EQ(client.orderOneSessionKind(), 1);
}

void AtomicDimerTest::verifyForceStopCertificateLanczosCertifiesLargeSaddle()
{
    initializeRecoveryCommunicator();
    constexpr int kAtoms = 10;
    constexpr int kDof = 3 * kAtoms;
    gpr::Coord reference = gpr::Coord::Zero(1, kDof);
    for (int i = 0; i < kAtoms; ++i) {
        reference(0, 3 * i) = 1.4 * i;
        reference(0, 3 * i + 1) = 0.25 * (i % 3);
        reference(0, 3 * i + 2) = 0.1 * (i % 2);
    }
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.atoms_config.atomic_masses = Eigen::VectorXd::Ones(kAtoms);

    const Eigen::MatrixXd basis = gpr::optim::vibrationalComplement(
        reference.row(0).transpose(), dimer.atoms_config.atomic_masses);
    ASSERT_EQ(basis.rows(), kDof);
    ASSERT_EQ(basis.cols(), kDof - 6);
    Eigen::VectorXd diag_vib(basis.cols());
    diag_vib(0) = -1.5;
    for (Eigen::Index i = 1; i < basis.cols(); ++i)
        diag_vib(i) = 2.0 + 0.15 * static_cast<double>(i);
    const Eigen::MatrixXd H = basis * diag_vib.asDiagonal() * basis.transpose();
    const Eigen::VectorXd u0 = basis.col(0).normalized();

    std::size_t measured = 0;
    pot::PotentialWrapper oracle(
        [reference, H, &measured](long N, const double* R, const int*,
                                  double* F, double* U, double*,
                                  const double*) {
            ++measured;
            const Eigen::Map<const Eigen::VectorXd> x(R, 3 * N);
            const Eigen::VectorXd dx = x - reference.row(0).transpose();
            const Eigen::VectorXd grad = H * dx;
            *U = 0.5 * dx.dot(grad);
            Eigen::Map<Eigen::VectorXd>(F, 3 * N) = -grad;
        });

    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, kDof);
    dimer.middle_point_final = midpoint;
    dimer.orient_final = u0.transpose();
    dimer.stop_citeria_dimer.force = 0.01;
    dimer.setVibrationalStencil(gpr::optim::VibrationalStencil::Lanczos);

    int calls = 0;
    EXPECT_TRUE(dimer.certifyStoppedForce(oracle, 1.0e-4, calls));
    EXPECT_LT(calls, 2 * (kDof - 6));
    EXPECT_EQ(static_cast<std::size_t>(calls), totalRecoveryCalls(measured));
    EXPECT_NEAR(dimer.getFinalCurvature(), -1.5, 1.0e-2);
    ASSERT_EQ(dimer.orient_final.cols(), kDof);
    EXPECT_GT(std::abs(dimer.orient_final.row(0).dot(u0)), 0.99);
}

void AtomicDimerTest::verifyAnalyticHvpCertifiesLanczosAndModeCurvature()
{
    initializeRecoveryCommunicator();
    constexpr int kAtoms = 10;
    constexpr int kDof = 3 * kAtoms;
    gpr::Coord reference = gpr::Coord::Zero(1, kDof);
    for (int i = 0; i < kAtoms; ++i) {
        reference(0, 3 * i) = 1.5 * i;
        reference(0, 3 * i + 1) = 0.2 * (i % 3);
        reference(0, 3 * i + 2) = 0.1 * (i % 2);
    }
    initializeTriatomicDimerForHssvdTest(dimer, reference);
    dimer.atoms_config.atomic_masses = Eigen::VectorXd::Ones(kAtoms);

    const Eigen::MatrixXd basis = gpr::optim::vibrationalComplement(
        reference.row(0).transpose(), dimer.atoms_config.atomic_masses);
    ASSERT_EQ(basis.rows(), kDof);
    ASSERT_EQ(basis.cols(), kDof - 6);
    Eigen::VectorXd diag_vib(basis.cols());
    diag_vib(0) = -1.5;
    for (Eigen::Index i = 1; i < basis.cols(); ++i)
        diag_vib(i) = 2.0 + 0.15 * static_cast<double>(i);
    const Eigen::MatrixXd H = basis * diag_vib.asDiagonal() * basis.transpose();
    const Eigen::VectorXd u0 = basis.col(0).normalized();

    std::size_t force_calls = 0;
    std::size_t hvp_calls = 0;
    pot::PotentialWrapper oracle(
        [reference, H, &force_calls](long N, const double* R, const int*,
                                     double* F, double* U, double*,
                                     const double*) {
            ++force_calls;
            const Eigen::Map<const Eigen::VectorXd> x(R, 3 * N);
            const Eigen::VectorXd dx = x - reference.row(0).transpose();
            const Eigen::VectorXd grad = H * dx;
            *U = 0.5 * dx.dot(grad);
            Eigen::Map<Eigen::VectorXd>(F, 3 * N) = -grad;
        });
    oracle.setHvp([H, &hvp_calls](long N, const double*, const int*,
                                  const double* dir, double* hv_out,
                                  const double*) {
        ++hvp_calls;
        const Eigen::Map<const Eigen::VectorXd> v(dir, 3 * N);
        Eigen::Map<Eigen::VectorXd>(hv_out, 3 * N) = H * v;
    });

    gpr::Observation midpoint;
    midpoint.R = reference;
    midpoint.E = gpr::FieldMatrixd::Zero(1, 1);
    midpoint.G = gpr::Coord::Zero(1, kDof);
    dimer.middle_point_final = midpoint;
    dimer.orient_final = u0.transpose();
    dimer.stop_citeria_dimer.force = 0.01;
    dimer.setVibrationalStencil(gpr::optim::VibrationalStencil::Lanczos);

    int calls = 0;
    EXPECT_TRUE(dimer.certifyStoppedForce(oracle, 1.0e-4, calls));
    EXPECT_EQ(totalRecoveryCalls(force_calls), 0u);
    EXPECT_GT(totalRecoveryCalls(hvp_calls), 0u);
    EXPECT_EQ(static_cast<std::size_t>(calls), totalRecoveryCalls(hvp_calls));
    EXPECT_LT(calls, 2 * (kDof - 6));
    EXPECT_NEAR(dimer.getFinalCurvature(), -1.5, 1.0e-8);
    ASSERT_EQ(dimer.orient_final.cols(), kDof);
    EXPECT_GT(std::abs(dimer.orient_final.row(0).dot(u0)), 0.999);

    // Analytic mode refinement and curvature refinement also avoid displaced
    // force probes when analytic HVP is available.
    const std::size_t before_refine_hvp = hvp_calls;
    gpr::Coord orientation =
        (0.8 * u0 + 0.6 * basis.col(1).normalized()).normalized().transpose();
    dimer.transition_param.rotrem_thresh = 0.0;
    dimer.project_measured_rotations_ = true;
    dimer.stop_citeria_dimer.angle_rotation = 1.0e-6;
    bool certified = false;
    for (int round = 0; round < 3 && !certified; ++round)
        certified = dimer.refineMeasuredMode(midpoint, orientation, oracle);
    EXPECT_TRUE(certified);
    EXPECT_EQ(totalRecoveryCalls(force_calls), 0u);
    EXPECT_GT(totalRecoveryCalls(hvp_calls - before_refine_hvp), 0u);
    EXPECT_NEAR(dimer.latest_mode_curvature_, -1.5, 1.0e-8);
    EXPECT_GT(std::abs(orientation.row(0).dot(u0)), 0.999);

    const std::size_t before_curv_hvp = hvp_calls;
    dimer.latest_mode_curvature_ = -1.2;
    dimer.refineMeasuredModeCurvature(midpoint, orientation, -1.5, oracle);
    EXPECT_EQ(totalRecoveryCalls(force_calls), 0u);
    EXPECT_EQ(totalRecoveryCalls(hvp_calls - before_curv_hvp), 1u);
    EXPECT_NEAR(dimer.latest_mode_curvature_, -1.5, 1.0e-8);
}

TEST_F(AtomicDimerTest, SellaInternalRelaxationUsesAutoInternalAndAnalyticHvp)
{
    verifySellaInternalRelaxationWithAnalyticHvp();
}

TEST_F(AtomicDimerTest, SellaInternalSubsystemFallsBackToCartesian)
{
    verifySellaInternalSubsystemFallsBackToCartesian();
}

TEST_F(AtomicDimerTest, ForceStopCertificateLanczosCertifiesLargeSaddle)
{
    verifyForceStopCertificateLanczosCertifiesLargeSaddle();
}

TEST_F(AtomicDimerTest, AnalyticHvpCertifiesLanczosAndModeCurvature)
{
    verifyAnalyticHvpCertifiesLanczosAndModeCurvature();
}

} /* namespace tests */
} /* namespace gpr */
