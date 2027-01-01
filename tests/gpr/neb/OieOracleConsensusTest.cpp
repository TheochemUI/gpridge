// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>
#include <unistd.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/LazyPotentialOracle.h"
#include "../../../gpr/neb/OCINEBController.h"
#include "../../../gpr/neb/ObservationArchive.h"
#include "../../../gpr/neb/OieOracleConsensus.h"
#include "../../../gpr/neb/VibrationalIndexGate.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>

#include "../../../gpr/linalg/DistributedState.h"
#endif

namespace {

void initializeMpiIfAvailable()
{
#ifdef GPR_HAVE_MPI
    gpr::linalg::DistributedState::instance().initialize();
#endif
}

int mpiSize()
{
    int nprocs = 1;
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
#endif
    return nprocs;
}

int mpiRank()
{
    int rank = 0;
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    return rank;
}

}  // namespace

TEST(OieOracleConsensusTest, AdaptiveCertificateEvaluatesEachGeometryOnce)
{
    initializeMpiIfAvailable();
    // Two moving atoms and a frozen anchor. An antisymmetric gradient
    // component makes the second negative mode require extra probes.
    gpr::AtomsConfiguration atoms;
    atoms.atomic_masses = Eigen::VectorXd::Ones(3);
    atoms.is_frozen.resize(1, 3);
    atoms.is_frozen << MOVING_ATOM, MOVING_ATOM, FROZEN_ATOM;
    Eigen::VectorXd center(6), step(6), stiffness(6);
    center << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    step << 0.3, 0.0, 0.0, 0.0, 0.0, 0.0;
    stiffness << -1.0, -0.004, 1.0, 2.0, 3.0, 4.0;
    int calls = 0;
    gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        const Eigen::VectorXd d = x - center;
        Eigen::VectorXd g = stiffness.cwiseProduct(d);
        const double energy = 0.5 * d.dot(g);
        g(4) += 0.01 * d(5);
        g(5) -= 0.01 * d(4);
        return std::pair<double, Eigen::VectorXd>{energy, g};
    };

    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.max_energy_image = 1;
    result.path =
        std::make_unique<gpr::neb::NEBPath>(center - step, center + step, 1);
    auto& image = result.path->image(1);
    image.positions = center;
    image.energy = 0.0;
    image.gradient = Eigen::VectorXd::Zero(center.size());
    image.evaluated = true;
    gpr::neb::GPNEBConfig config;
    config.force_stop_certificate = true;
    config.conv_tol = 0.05;
    config.ci_stencil_step = 1.0e-4;
    config.lbfgs_max_move = 0.2;
    gpr::neb::certifyForceStoppedNeb(result, oracle, config, &atoms);
    const int total = gpr::neb::reduceOracleProviderCalls(calls);
    EXPECT_EQ(result.index_negative, 1);
    EXPECT_EQ(result.index_unresolved, 1);
    EXPECT_TRUE(result.force_stop_refinement_higher_order);
    EXPECT_TRUE(result.index_continue);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.force_stop_refinement_positions.rows(), 4);
    EXPECT_EQ(total, 2 * center.size() + 4 + 1);
    EXPECT_EQ(result.force_stop_certificate_calls, total);
    EXPECT_EQ(result.oracle_calls_validation, total);
    EXPECT_EQ(result.oracle_calls, total);
}

TEST(OieOracleConsensusTest, LanczosUsesRootTangentWithCollapsedNeighbourBands)
{
    initializeMpiIfAvailable();
    gpr::AtomsConfiguration atoms;
    atoms.atomic_masses = Eigen::VectorXd::Ones(3);
    atoms.is_frozen.resize(1, 3);
    atoms.is_frozen << MOVING_ATOM, MOVING_ATOM, FROZEN_ATOM;
    Eigen::VectorXd center(6), stiffness(6);
    center << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    stiffness << -4.0, 1.0, 2.0, 3.0, 4.0, 5.0;
    int calls = 0;
    gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        ++calls;
        const Eigen::VectorXd delta = x - center;
        const Eigen::VectorXd gradient = stiffness.cwiseProduct(delta);
        return std::pair<double, Eigen::VectorXd>{0.5 * delta.dot(gradient),
                                                  gradient};
    };

    // The climbing image agrees on every rank. Only rank zero has a
    // usable neighbouring image from which to infer the first probe.
    Eigen::VectorXd step = Eigen::VectorXd::Zero(6);
    if (mpiRank() == 0) step(0) = 0.25;
    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.max_energy_image = 1;
    result.path =
        std::make_unique<gpr::neb::NEBPath>(center - step, center + step, 1);
    for (int i = 0; i < 3; ++i) {
        auto& image = result.path->image(i);
        image.positions = center + (i - 1) * step;
        image.energy = i == 1 ? 0.0 : -0.125;
        image.gradient = Eigen::VectorXd::Zero(6);
        image.evaluated = true;
    }
    EXPECT_EQ(result.path->tangentAt(1).norm(), mpiRank() == 0 ? 1.0 : 0.0);
    gpr::neb::GPNEBConfig config;
    config.conv_tol = 0.05;
    config.ci_stencil_step = 1.0e-4;
    config.force_stop_certificate = true;
    config.saddle_stage_follows = false;
    config.vibrational_stencil = gpr::optim::VibrationalStencil::Lanczos;
    gpr::neb::certifyForceStoppedNeb(result, oracle, config, &atoms);
    const int total = gpr::neb::reduceOracleProviderCalls(calls);
    EXPECT_EQ(result.force_stop_certificate_calls, total);
    EXPECT_TRUE(result.force_stop_certified);
    EXPECT_EQ(result.index_negative, 1);
    ASSERT_GE(result.force_stop_positions.cols(), 2);
    const Eigen::VectorXd probe = result.force_stop_positions.col(1) - center;
    EXPECT_GT(std::abs(probe.normalized()(0)), 0.999);
}

TEST(OieOracleConsensusTest, MeasuresRootSelectedPositionOnce)
{
    initializeMpiIfAvailable();
    Eigen::VectorXd positions = Eigen::VectorXd::Constant(6, 1.0 + mpiRank());
    int local_calls = 0;
    gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        ++local_calls;
        return std::pair<double, Eigen::VectorXd>{x.squaredNorm(), 2.0 * x};
    };
    const auto [energy, gradient] =
        gpr::neb::detail::evaluateOieOraclePosition(positions, oracle);
    EXPECT_EQ(local_calls, mpiRank() == 0 ? 1 : 0);
    EXPECT_DOUBLE_EQ(energy, 6.0);
    ASSERT_EQ(gradient.size(), 6);
    EXPECT_EQ((gradient.array() == 2.0).count(), 6);
}

TEST(OieOracleConsensusTest, SharesSinglePositionOracleRefusal)
{
    initializeMpiIfAvailable();
    int local_calls = 0;
    gpr::neb::NEBOracle oracle =
        [&](const Eigen::VectorXd&) -> std::pair<double, Eigen::VectorXd> {
        ++local_calls;
        throw std::runtime_error("measurement refused");
    };
    EXPECT_THROW((void)gpr::neb::detail::evaluateOieOraclePosition(
                     Eigen::VectorXd::Zero(6), oracle),
                 std::runtime_error);
    EXPECT_EQ(local_calls, mpiRank() == 0 ? 1 : 0);
}

TEST(OieOracleConsensusTest, SharesSinglePositionOracleSessionRestart)
{
    initializeMpiIfAvailable();
    int local_calls = 0;
    gpr::neb::NEBOracle oracle =
        [&](const Eigen::VectorXd&) -> std::pair<double, Eigen::VectorXd> {
        ++local_calls;
        throw gpr::neb::OracleSessionRestartRequested{};
    };
    EXPECT_THROW((void)gpr::neb::detail::evaluateOieOraclePosition(
                     Eigen::VectorXd::Zero(6), oracle),
                 gpr::neb::OracleSessionRestartRequested);
    EXPECT_EQ(local_calls, mpiRank() == 0 ? 1 : 0);
}

TEST(OieOracleConsensusTest, SharesSinglePositionGradientDimensionRefusal)
{
    initializeMpiIfAvailable();
    for (const int dimension: {5, 7}) {
        int local_calls = 0;
        const gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd&) {
            ++local_calls;
            return std::pair<double, Eigen::VectorXd>{
                0.0, Eigen::VectorXd::Ones(dimension)};
        };
        EXPECT_THROW((void)gpr::neb::detail::evaluateOieOraclePosition(
                         Eigen::VectorXd::Zero(6), oracle),
                     std::runtime_error);
        EXPECT_EQ(local_calls, mpiRank() == 0 ? 1 : 0);
    }
}

TEST(OieOracleConsensusTest, EvaluatesEachCartesianStencilPositionOnce)
{
    initializeMpiIfAvailable();
    constexpr int dimension = 6;
    constexpr int probes = 2 * dimension + 1;
    Eigen::MatrixXd positions = Eigen::MatrixXd::Zero(dimension, probes);
    for (int j = 0; j < dimension; ++j) {
        positions(j, 2 * j + 1) = 0.01;
        positions(j, 2 * j + 2) = -0.01;
    }
    const Eigen::VectorXd stiffness =
        Eigen::VectorXd::LinSpaced(dimension, 1.0, dimension);
    int local_calls = 0;
    const auto oracle = [&](const Eigen::VectorXd& x) {
        ++local_calls;
        Eigen::VectorXd gradient = stiffness.asDiagonal() * x;
        return std::pair<double, Eigen::VectorXd>{0.5 * x.dot(gradient),
                                                  std::move(gradient)};
    };
    const auto measured =
        gpr::neb::detail::evaluateOwnedOraclePositions(positions, oracle);
    int calls = local_calls;
#ifdef GPR_HAVE_MPI
    MPI_Allreduce(&local_calls, &calls, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
    EXPECT_EQ(calls, probes);
    EXPECT_LE(local_calls, (probes + mpiSize() - 1) / mpiSize());
    ASSERT_EQ(measured.gradient.rows(), probes);
    ASSERT_EQ(measured.gradient.cols(), dimension);
    ASSERT_EQ(measured.valid.size(), probes);
    ASSERT_EQ(measured.energy.size(), probes);
    for (int i = 0; i < probes; ++i) {
        EXPECT_TRUE(measured.valid[i]);
        const Eigen::VectorXd expected =
            stiffness.asDiagonal() * positions.col(i);
        EXPECT_EQ((measured.gradient.row(i).transpose() - expected).norm(),
                  0.0);
        EXPECT_DOUBLE_EQ(measured.energy[i],
                         0.5 * positions.col(i).dot(expected));
    }
}

TEST(OieOracleConsensusTest, NonstandardOracleExceptionsInvalidateOwnedColumns)
{
    initializeMpiIfAvailable();
    const int count = 2 * mpiSize();
    const Eigen::MatrixXd positions = Eigen::MatrixXd::Ones(3, count);
    const auto single =
        [&](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        if (mpiRank() == mpiSize() - 1) throw 42;
        return {3.0, x};
    };
    const gpr::neb::NEBBatchOracle batch =
        [&](const std::vector<Eigen::VectorXd>& points) {
            std::vector<std::pair<double, Eigen::VectorXd>> result;
            for (const auto& point: points)
                result.push_back(single(point));
            return result;
        };
    for (const auto* provider:
         {static_cast<const gpr::neb::NEBBatchOracle*>(nullptr), &batch}) {
        const auto measured = gpr::neb::detail::evaluateOwnedOraclePositions(
            positions, single, provider, 0);
        ASSERT_EQ(measured.valid.size(), static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const bool valid = i % mpiSize() != mpiSize() - 1;
            EXPECT_EQ(measured.valid[i] != 0, valid) << i;
            EXPECT_EQ(measured.energy[i], valid ? 3.0 : 0.0);
            EXPECT_EQ(measured.gradient.row(i).sum(), valid ? 3.0 : 0.0);
        }
    }
}

TEST(OieOracleConsensusTest, BroadcastsRootSelectedImageAndCoordinates)
{
    initializeMpiIfAvailable();
    if (mpiSize() < 2) GTEST_SKIP() << "requires more than one MPI rank";

    const int rank = mpiRank();
    Eigen::VectorXd local_positions(4);
    if (rank == 0) {
        local_positions << 0.125, 0.25, 0.5, 1.0;
    } else {
        local_positions << 8.0 + rank, 9.0 + rank, 10.0 + rank, 11.0 + rank;
    }

    const int local_image_index = rank == 0 ? 3 : 7 + rank;
    const bool local_from_rejected = rank != 0;

    const auto consensus = gpr::neb::detail::broadcastOieOracleConsensus(
        local_image_index, local_from_rejected, local_positions);

    EXPECT_TRUE(consensus.has_oracle());
    EXPECT_EQ(consensus.image_index, 3);
    EXPECT_FALSE(consensus.from_rejected);
    ASSERT_EQ(consensus.positions.size(), 4);
    EXPECT_DOUBLE_EQ(consensus.positions(0), 0.125);
    EXPECT_DOUBLE_EQ(consensus.positions(1), 0.25);
    EXPECT_DOUBLE_EQ(consensus.positions(2), 0.5);
    EXPECT_DOUBLE_EQ(consensus.positions(3), 1.0);
}

TEST(OieOracleConsensusTest, ReducesRankLocalNoiseFloorToOneValue)
{
    initializeMpiIfAvailable();
    const int rank = mpiRank();
    const double local_floor =
        rank == 0
            ? 0.0004
            : (rank == 1 ? 0.0025 : std::numeric_limits<double>::quiet_NaN());

    const double consensus =
        gpr::neb::detail::allreduceFinitePositiveMaximum(local_floor);

    EXPECT_DOUBLE_EQ(consensus, mpiSize() > 1 ? 0.0025 : 0.0004);
}

TEST(OieOracleConsensusTest, NoiseFloorConsensusPreservesDisabledState)
{
    initializeMpiIfAvailable();
    const double consensus = gpr::neb::detail::allreduceFinitePositiveMaximum(
        std::numeric_limits<double>::quiet_NaN());
    EXPECT_TRUE(std::isnan(consensus));
}

TEST(OieOracleConsensusTest, BroadcastsRootNoOracleDecision)
{
    initializeMpiIfAvailable();
    if (mpiSize() < 2) GTEST_SKIP() << "requires more than one MPI rank";

    const int rank = mpiRank();
    Eigen::VectorXd local_positions(rank == 0 ? 0 : 3);
    if (rank != 0) local_positions << rank, rank + 1.0, rank + 2.0;

    const int local_image_index = rank == 0 ? -1 : rank;
    const auto consensus = gpr::neb::detail::broadcastOieOracleConsensus(
        local_image_index, rank != 0, local_positions);

    EXPECT_FALSE(consensus.has_oracle());
    EXPECT_EQ(consensus.image_index, -1);
    EXPECT_FALSE(consensus.from_rejected);
    EXPECT_EQ(consensus.positions.size(), 0);
}

TEST(OieOracleConsensusTest, BroadcastsRootBandVector)
{
    initializeMpiIfAvailable();
    if (mpiSize() < 2) GTEST_SKIP() << "requires more than one MPI rank";

    const int rank = mpiRank();
    Eigen::VectorXd local_positions(5);
    if (rank == 0) {
        local_positions << -0.5, -0.25, 0.0, 0.25, 0.5;
    } else {
        local_positions.setConstant(static_cast<double>(rank));
    }

    const auto consensus =
        gpr::neb::detail::broadcastRootVector(local_positions);

    ASSERT_EQ(consensus.size(), 5);
    EXPECT_DOUBLE_EQ(consensus(0), -0.5);
    EXPECT_DOUBLE_EQ(consensus(1), -0.25);
    EXPECT_DOUBLE_EQ(consensus(2), 0.0);
    EXPECT_DOUBLE_EQ(consensus(3), 0.25);
    EXPECT_DOUBLE_EQ(consensus(4), 0.5);
}

TEST(OieOracleConsensusTest, HoldsRejectedImagesAtAcceptedCoordinatesOnAllRanks)
{
    initializeMpiIfAvailable();
    gpr::EigenMatrix initial(6, 3);
    initial << -1.0, 0.0, 0.0, -0.5, 0.25, 0.0, 0.0, 0.5, 0.0, 0.5, 0.25, 0.0,
        0.75, 0.125, 0.0, 1.0, 0.0, 0.0;
    gpr::neb::NEBPath path(initial, 0.1);
    path.image(2).is_climbing = true;
    std::vector<char> active(path.numImages(), 1);
    active[4] = 0;
    gpr::neb::detail::NEBBandObjective objective(
        path, []() { return true; }, {}, 2, active);
    const Eigen::Index dof = objective.imageDof();
    const Eigen::VectorXd accepted = objective.positions();
    const Eigen::VectorXd root_trial =
        accepted + Eigen::VectorXd::Constant(accepted.size(), 0.125);
    const Eigen::VectorXd local_trial =
        accepted +
        Eigen::VectorXd::Constant(accepted.size(),
                                  mpiRank() == 0 ? 0.125 : 2.0 + mpiRank());
    objective.setPositions(local_trial);
    EXPECT_TRUE(path.image(1).positions.isApprox(root_trial.head(dof), 0.0));
    std::vector<char> blocked(path.numImages(), 0);
    blocked[1] = 1;

    const auto boundary = gpr::neb::detail::holdOieUnsupportedImages(
        objective, accepted, blocked);
    ASSERT_TRUE(boundary);
    EXPECT_EQ(boundary.image_index, 1);
    EXPECT_TRUE(boundary.positions.isApprox(root_trial.head(dof), 0.0));

    EXPECT_TRUE(path.image(1).positions.isApprox(accepted.head(dof), 0.0));
    EXPECT_TRUE(
        path.image(2).positions.isApprox(accepted.segment(dof, dof), 0.0));
    EXPECT_TRUE(path.image(3).positions.isApprox(
        root_trial.segment(2 * dof, dof), 0.0));
    EXPECT_TRUE(path.image(4).positions.isApprox(accepted.tail(dof), 0.0));
    EXPECT_TRUE(path.image(2).is_climbing);
    EXPECT_EQ(objective.activeImages()[1], 0);
    EXPECT_EQ(objective.activeImages()[3], 1);
    EXPECT_EQ(objective.activeImages()[4], 0);

    objective.setPositions(accepted);
    EXPECT_TRUE(objective.positions().isApprox(accepted, 0.0));
    EXPECT_TRUE(
        path.image(0).positions.isApprox(initial.row(0).transpose(), 0.0));
    EXPECT_TRUE(
        path.image(5).positions.isApprox(initial.row(5).transpose(), 0.0));
}

TEST(OieOracleConsensusTest, BroadcastsRootEndpointAssignmentState)
{
    initializeMpiIfAvailable();
    if (mpiSize() < 2) GTEST_SKIP() << "requires more than one MPI rank";

    const int rank = mpiRank();
    Eigen::VectorXd positions(6);
    std::vector<int> atomic_numbers;
    std::vector<uint64_t> atom_ids;
    std::vector<char> moving_atoms;
    bool forces_follow_positions = true;
    if (rank == 0) {
        positions << 0.0, 0.5, 1.0, 1.5, 2.0, 2.5;
        atomic_numbers = {6, 1};
        atom_ids = {42, 99};
        moving_atoms = {1, 0};
        forces_follow_positions = false;
    } else {
        positions.setConstant(100.0 + rank);
        atomic_numbers = {8, 8};
        atom_ids = {7, 8};
        moving_atoms = {0, 1};
        forces_follow_positions = true;
    }

    gpr::neb::detail::broadcastEndpointAssignmentState(
        positions, atomic_numbers, atom_ids, moving_atoms,
        &forces_follow_positions);

    ASSERT_EQ(positions.size(), 6);
    EXPECT_DOUBLE_EQ(positions(0), 0.0);
    EXPECT_DOUBLE_EQ(positions(1), 0.5);
    EXPECT_DOUBLE_EQ(positions(2), 1.0);
    EXPECT_DOUBLE_EQ(positions(3), 1.5);
    EXPECT_DOUBLE_EQ(positions(4), 2.0);
    EXPECT_DOUBLE_EQ(positions(5), 2.5);
    EXPECT_EQ(atomic_numbers, (std::vector<int>{6, 1}));
    EXPECT_EQ(atom_ids, (std::vector<uint64_t>{42, 99}));
    EXPECT_EQ(moving_atoms, (std::vector<char>{1, 0}));
    EXPECT_FALSE(forces_follow_positions);
}

TEST(OieOracleConsensusTest,
     BroadcastEndpointAssignmentStatePreservesFlagOnSingleRank)
{
    initializeMpiIfAvailable();
    if (mpiSize() != 1) GTEST_SKIP() << "single-rank smoke check";

    Eigen::VectorXd positions(3);
    positions << 1.0, 2.0, 3.0;
    std::vector<int> atomic_numbers = {1};
    std::vector<uint64_t> atom_ids = {7};
    std::vector<char> moving_atoms = {1};
    bool forces_follow_positions = false;
    gpr::neb::detail::broadcastEndpointAssignmentState(
        positions, atomic_numbers, atom_ids, moving_atoms,
        &forces_follow_positions);
    EXPECT_FALSE(forces_follow_positions);
    forces_follow_positions = true;
    gpr::neb::detail::broadcastEndpointAssignmentState(
        positions, atomic_numbers, atom_ids, moving_atoms,
        &forces_follow_positions);
    EXPECT_TRUE(forces_follow_positions);
}

TEST(OieOracleConsensusTest, ReducesOneOwnerImageStateWithoutReplication)
{
    initializeMpiIfAvailable();
    if (mpiSize() < 2) GTEST_SKIP() << "requires more than one MPI rank";

    const int rank = mpiRank();
    const int nprocs = mpiSize();
    const int n_images = 7;
    const int dof = 3;

    gpr::neb::detail::OwnedImageState local;
    local.valid.assign(static_cast<std::size_t>(n_images), 0);
    local.energy.assign(static_cast<std::size_t>(n_images), 0.0);
    local.gradient = Eigen::MatrixXd::Zero(n_images, dof);

    int local_owned = 0;
    for (int image = 0; image < n_images; ++image) {
        const int owner = gpr::neb::detail::ownerRankForImage(image, nprocs);
        if (owner != rank) continue;
        ++local_owned;
        local.valid[static_cast<std::size_t>(image)] = 1;
        local.energy[static_cast<std::size_t>(image)] = 10.0 * image + owner;
        for (int c = 0; c < dof; ++c) {
            local.gradient(image, c) = 100.0 * image + 10.0 * owner + c;
        }
    }

    int global_owned = 0;
#ifdef GPR_HAVE_MPI
    MPI_Allreduce(&local_owned, &global_owned, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
#else
    global_owned = local_owned;
#endif
    ASSERT_EQ(global_owned, n_images);
    EXPECT_LT(local_owned, n_images);

    const auto consensus = gpr::neb::detail::allreduceOwnedImageState(local);

    ASSERT_EQ(consensus.valid.size(), static_cast<std::size_t>(n_images));
    ASSERT_EQ(consensus.energy.size(), static_cast<std::size_t>(n_images));
    ASSERT_EQ(consensus.gradient.rows(), n_images);
    ASSERT_EQ(consensus.gradient.cols(), dof);

    for (int image = 0; image < n_images; ++image) {
        const int owner = gpr::neb::detail::ownerRankForImage(image, nprocs);
        EXPECT_EQ(consensus.valid[static_cast<std::size_t>(image)], 1);
        EXPECT_DOUBLE_EQ(consensus.energy[static_cast<std::size_t>(image)],
                         10.0 * image + owner);
        for (int c = 0; c < dof; ++c) {
            EXPECT_DOUBLE_EQ(consensus.gradient(image, c),
                             100.0 * image + 10.0 * owner + c);
        }
    }
}

TEST(OieOracleConsensusTest, LazyPotentialOracleConstructsOnlyOnCallerRank)
{
    initializeMpiIfAvailable();
    if (mpiSize() < 2) GTEST_SKIP() << "requires more than one MPI rank";

    const int rank = mpiRank();
    int local_constructs = 0;
    int oracle_calls = 0;
    double oracle_seconds = 0.0;
    const std::vector<int> atomic_numbers = {1, 1};
    const std::array<double, 9> box = {10.0, 0.0, 0.0, 0.0, 10.0,
                                       0.0,  0.0, 0.0, 10.0};

    auto oracle = gpr::neb::makeLazyPotentialOracle(
        [&local_constructs]() {
            ++local_constructs;
            return pot::PotentialWrapper([](long N, const double* R, const int*,
                                            double* F, double* U, double*,
                                            const double*) {
                double energy = 0.0;
                for (long i = 0; i < 3 * N; ++i) {
                    energy += R[i] * R[i];
                    F[i] = -2.0 * R[i];
                }
                if (U) *U = energy;
            });
        },
        atomic_numbers, box, oracle_calls, &oracle_seconds);

    EXPECT_EQ(local_constructs, 0);

    if (rank == 0) {
        Eigen::VectorXd x(6);
        x << 1.0, 0.0, 0.0, 0.0, 2.0, 0.0;
        const auto first = oracle(x);
        const auto second = oracle(x);
        EXPECT_DOUBLE_EQ(first.first, 5.0);
        EXPECT_DOUBLE_EQ(second.first, 5.0);
        EXPECT_EQ(oracle_calls, 2);
        EXPECT_EQ(local_constructs, 1);
    } else {
        EXPECT_EQ(oracle_calls, 0);
        EXPECT_EQ(local_constructs, 0);
    }

    int total_constructs = 0;
#ifdef GPR_HAVE_MPI
    MPI_Allreduce(&local_constructs, &total_constructs, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
#else
    total_constructs = local_constructs;
#endif
    EXPECT_EQ(total_constructs, 1);
    EXPECT_GE(oracle_seconds, 0.0);
}

TEST(OieOracleConsensusTest, LazyPotentialOracleNoiseGateSkipsVarianceMean)
{
    int oracle_calls = 0;
    double oracle_noise_mean = 0.0;
    bool record_noise = true;
    auto variance_value = std::make_shared<double>(10.0);
    const std::vector<int> atomic_numbers = {1};
    const std::array<double, 9> box = {10.0, 0.0, 0.0, 0.0, 10.0,
                                       0.0,  0.0, 0.0, 10.0};

    auto oracle = gpr::neb::makeLazyPotentialOracle(
        [variance_value]() {
            return pot::PotentialWrapper(
                [variance_value](long N, const double* R, const int*, double* F,
                                 double* U, double* variance, const double*) {
                    for (long i = 0; i < 3 * N; ++i)
                        F[i] = -R[i];
                    if (U) *U = 0.0;
                    if (variance) *variance = *variance_value;
                });
        },
        atomic_numbers, box, oracle_calls, nullptr, &oracle_noise_mean,
        &record_noise);

    Eigen::VectorXd x(3);
    x << 1.0, 0.0, 0.0;
    (void)oracle(x);
    EXPECT_DOUBLE_EQ(oracle_noise_mean, 10.0);

    *variance_value = 100.0;
    record_noise = false;
    (void)oracle(x);
    EXPECT_DOUBLE_EQ(oracle_noise_mean, 10.0);

    *variance_value = 4.0;
    record_noise = true;
    (void)oracle(x);
    EXPECT_DOUBLE_EQ(oracle_noise_mean, 7.0);
    EXPECT_EQ(oracle_calls, 3);
}

TEST(OieOracleConsensusTest, LazyPotentialOracleTracksEnergyAndForceNoise)
{
    int oracle_calls = 0;
    double energy_noise_rms = 0.0;
    double force_noise_rms = 0.0;
    bool record_noise = true;
    auto energy_value = std::make_shared<double>(0.02);
    auto force_value = std::make_shared<double>(0.06);
    const std::vector<int> atomic_numbers = {1};
    const std::array<double, 9> box = {10.0, 0.0, 0.0, 0.0, 10.0,
                                       0.0,  0.0, 0.0, 10.0};

    auto oracle = gpr::neb::makeLazyPotentialOracle(
        [energy_value, force_value]() {
            return pot::PotentialWrapper::from_force_with_uncertainty(
                [energy_value, force_value](
                    long N, const double* R, const int*, double* F, double* U,
                    double* energy_noise, double* force_noise, const double*) {
                    for (long i = 0; i < 3 * N; ++i)
                        F[i] = -R[i];
                    if (U) *U = 0.0;
                    if (energy_noise) *energy_noise = *energy_value;
                    if (force_noise) *force_noise = *force_value;
                });
        },
        atomic_numbers, box, oracle_calls, nullptr, &energy_noise_rms,
        &record_noise, &force_noise_rms);

    Eigen::VectorXd x(3);
    x << 1.0, 0.0, 0.0;
    (void)oracle(x);
    EXPECT_DOUBLE_EQ(energy_noise_rms, 0.02);
    EXPECT_DOUBLE_EQ(force_noise_rms, 0.06);

    *energy_value = 0.10;
    *force_value = 0.20;
    record_noise = false;
    (void)oracle(x);
    EXPECT_DOUBLE_EQ(energy_noise_rms, 0.02);
    EXPECT_DOUBLE_EQ(force_noise_rms, 0.06);

    *energy_value = 0.04;
    *force_value = 0.08;
    record_noise = true;
    (void)oracle(x);
    EXPECT_DOUBLE_EQ(energy_noise_rms, 0.03);
    EXPECT_DOUBLE_EQ(force_noise_rms, 0.07);
    EXPECT_EQ(oracle_calls, 3);
}

TEST(OieOracleConsensusTest, LazyBatchKeepsBothNoiseMediansAndCountsFailures)
{
    int calls = 0, singles = 0, batches = 0;
    double seconds = 0.0, energy_noise = 0.0, force_noise = 0.0;
    bool fail = false;
    std::shared_ptr<gpr::neb::detail::LazyPotentialOracleState> state;
    const std::array<double, 9> box = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    auto single = gpr::neb::makeLazyPotentialOracle(
        [&] {
            const auto evaluate = [&](long N, const double* R, const int*,
                                      double* F, double* U, double* en,
                                      double* fn, const double*) {
                if (fail && R[0] == 2.0) throw 42;
                std::copy_n(R, 3 * N, F);
                *U = R[0];
                if (en) *en = 0.02 * R[0];
                if (fn) *fn = 0.06 * R[0];
            };
            auto wrapper = pot::PotentialWrapper::from_force_with_uncertainty(
                [&, evaluate](long N, const double* R, const int* Z, double* F,
                              double* U, double* en, double* fn,
                              const double* cell) {
                    ++singles;
                    evaluate(N, R, Z, F, U, en, fn, cell);
                });
            wrapper.setForceBatchWithUncertainty(
                [&, evaluate](long N, std::size_t B, const double* R,
                              const int* Z, double* F, double* U, double* en,
                              double* fn, const double* cell) {
                    ++batches;
                    for (std::size_t b = 0; b < B; ++b)
                        evaluate(N, R + 3 * N * b, Z, F + 3 * N * b, U + b,
                                 en ? en + b : nullptr, fn ? fn + b : nullptr,
                                 cell);
                });
            return wrapper;
        },
        {1}, box, calls, &seconds, &energy_noise, nullptr, &force_noise,
        &state);
    const std::vector<Eigen::VectorXd> points = {Eigen::Vector3d(1, 0, 0),
                                                 Eigen::Vector3d(2, 0, 0),
                                                 Eigen::Vector3d(3, 0, 0)};
    const auto batch = gpr::neb::makeLazyPotentialBatchOracle(state);
    const auto result = batch(points);
    ASSERT_EQ(result.size(), 3U);
    EXPECT_EQ(calls, 3);
    EXPECT_EQ(batches, 1);
    EXPECT_EQ(singles, 0);
    EXPECT_DOUBLE_EQ(energy_noise, 0.04);
    EXPECT_DOUBLE_EQ(force_noise, 0.12);
    for (std::size_t b = 0; b < points.size(); ++b) {
        EXPECT_EQ(result[b].first, points[b][0]);
        EXPECT_TRUE(result[b].second.isApprox(-points[b], 0.0));
    }
    fail = true;
    const double before = seconds;
    EXPECT_THROW(batch(points), int);
    EXPECT_EQ(calls, 6);
    EXPECT_GT(seconds, before);
    EXPECT_DOUBLE_EQ(energy_noise, 0.04);
    EXPECT_DOUBLE_EQ(force_noise, 0.12);
    EXPECT_THROW(single(points[1]), int);
    EXPECT_EQ(calls, 7);
}

TEST(OieOracleConsensusTest, LazyFallbackCountsOnlyAttemptedPointsOnFailure)
{
    int calls = 0;
    double seconds = 0.0;
    std::shared_ptr<gpr::neb::detail::LazyPotentialOracleState> state;
    const std::array<double, 9> box = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    gpr::neb::makeLazyPotentialOracle(
        [] {
            return pot::PotentialWrapper([](long N, const double* R, const int*,
                                            double* F, double* U, double*,
                                            const double*) {
                if (R[0] == 2.0) throw std::runtime_error("point refused");
                std::copy_n(R, 3 * N, F);
                *U = R[0];
            });
        },
        {1}, box, calls, &seconds, nullptr, nullptr, nullptr, &state);
    const std::vector<Eigen::VectorXd> points = {Eigen::Vector3d(1, 0, 0),
                                                 Eigen::Vector3d(2, 0, 0),
                                                 Eigen::Vector3d(3, 0, 0)};
    const auto batch = gpr::neb::makeLazyPotentialBatchOracle(state);
    EXPECT_THROW(batch(points), std::runtime_error);
    EXPECT_EQ(calls, 2);
    EXPECT_GT(seconds, 0.0);
}

TEST(OieOracleConsensusTest,
     BroadcastsSelectionArmAndForceQualityForCertificateRow)
{
    initializeMpiIfAvailable();
    const int rank = mpiRank();
    Eigen::VectorXd local_positions(3);
    local_positions << (rank == 0 ? 1.0 : 9.0), 2.0, 3.0;
    const int local_arm =
        rank == 0
            ? static_cast<int>(
                  gpr::neb::detail::OieOracleSelectionArm::CurrentChainPriority)
            : static_cast<int>(
                  gpr::neb::detail::OieOracleSelectionArm::Variance);
    const bool local_force_quality = (rank == 0);

    const auto consensus = gpr::neb::detail::broadcastOieOracleConsensus(
        rank == 0 ? 2 : 5, /*local_from_rejected=*/false, local_positions,
        /*root_rank=*/0, local_arm, local_force_quality);

    EXPECT_TRUE(consensus.has_oracle());
    EXPECT_EQ(consensus.image_index, 2);
    EXPECT_EQ(
        consensus.selection_arm,
        static_cast<int>(
            gpr::neb::detail::OieOracleSelectionArm::CurrentChainPriority));
    EXPECT_TRUE(consensus.requires_force_quality);
}

TEST(OieOracleConsensusTest,
     LazyPotentialOracleSynchronizesGlobalNoiseMedianAcrossRanks)
{
    initializeMpiIfAvailable();
    const int rank = mpiRank();
    const int size = mpiSize();

    int calls = 0;
    double energy_noise = 0.0;
    double force_noise = 0.0;
    std::shared_ptr<gpr::neb::detail::LazyPotentialOracleState> state;
    const std::array<double, 9> box = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    auto oracle = gpr::neb::makeLazyPotentialOracle(
        [] {
            return pot::PotentialWrapper([](long N, const double* R, const int*,
                                            double* F, double* U,
                                            double* variance, const double*) {
                for (long i = 0; i < 3 * N; ++i)
                    F[i] = -R[i];
                if (U) *U = 0.0;
                if (variance) *variance = R[0];
            });
        },
        {1}, box, calls, nullptr, &energy_noise, nullptr, &force_noise, &state);

    ASSERT_NE(state, nullptr);
    auto sync = gpr::neb::makeLazyPotentialNoiseSync(state);
    ASSERT_TRUE(static_cast<bool>(sync));

    // Round 1: rank 0 observes {0.01, 0.02}; rank 1 observes {0.10, 0.20,
    // 0.50}. Rank-local medians diverge (0.015 vs 0.20); global median across
    // the 5 samples is 0.10 (for np == 2).
    if (rank == 0) {
        (void)oracle(Eigen::Vector3d(0.01, 0.0, 0.0));
        (void)oracle(Eigen::Vector3d(0.02, 0.0, 0.0));
    } else if (rank == 1) {
        (void)oracle(Eigen::Vector3d(0.10, 0.0, 0.0));
        (void)oracle(Eigen::Vector3d(0.20, 0.0, 0.0));
        (void)oracle(Eigen::Vector3d(0.50, 0.0, 0.0));
    }
    sync();

    if (size == 1) {
        EXPECT_DOUBLE_EQ(energy_noise, 0.015);
    } else {
        EXPECT_DOUBLE_EQ(energy_noise, 0.10);
        EXPECT_EQ(state->energy_noise_samples.size(), 5U);
    }

    // Round 2: incremental sync adds only new samples (no duplicate counting).
    if (rank == 0) {
        (void)oracle(Eigen::Vector3d(1.00, 0.0, 0.0));
    }
    sync();
    if (size == 1) {
        EXPECT_DOUBLE_EQ(energy_noise, 0.02);
        EXPECT_EQ(state->energy_noise_samples.size(), 3U);
    } else {
        // Global multiset: {0.01, 0.02, 0.10, 0.20, 0.50, 1.00} -> median 0.15
        EXPECT_DOUBLE_EQ(energy_noise, 0.15);
        EXPECT_EQ(state->energy_noise_samples.size(), 6U);
    }
}

#if defined(USE_READCON_DB) && defined(GPR_HAVE_MPI)
TEST(OieOracleConsensusTest, ObservationArchiveUsesTheCallerSubcommunicator)
{
    initializeMpiIfAvailable();
    MPI_Comm comm;
    const int color = mpiRank() % 2;
    ASSERT_EQ(MPI_Comm_split(MPI_COMM_WORLD, color, mpiRank(), &comm),
              MPI_SUCCESS);
    const auto group = gpr::linalg::MpiContext::fromCommunicator(comm);
    int writer_pid = static_cast<int>(::getpid());
    MPI_Bcast(&writer_pid, 1, MPI_INT, 0, comm);
    const std::string directory = ::testing::TempDir() + "/gp-archive-mpi-" +
                                  std::to_string(writer_pid) + "-" +
                                  std::to_string(color);
    {
        std::array<double, 9> box{};
        box[0] = box[4] = box[8] = 25.0;
        gpr::neb::ObservationArchive archive(directory, {8, 1}, box, group);
        const auto start = archive.size();
        Eigen::VectorXd position(6), gradient(6);
        position << 0.1, 0.2, 0.3, 1.1, 1.2, 1.3;
        gradient << 0.5, -0.3, 0.1, -0.2, 0.7, -0.4;
        const double energy = -10.0 - color;
        EXPECT_TRUE(archive.append(position, energy - group.rank, gradient));
        EXPECT_EQ(archive.size(), start + 1);
        const auto rows = archive.fetchAll();
        ASSERT_EQ(rows.size(), start + 1);
        EXPECT_DOUBLE_EQ(rows.back().energy, energy);
        EXPECT_TRUE(rows.back().positions.isApprox(position, 1e-12));
        EXPECT_TRUE(rows.back().gradient.isApprox(gradient, 1e-12));
    }
    EXPECT_EQ(MPI_Comm_free(&comm), MPI_SUCCESS);
}
#endif
