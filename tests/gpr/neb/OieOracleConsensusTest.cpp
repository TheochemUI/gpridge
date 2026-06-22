// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

#include "../../../gpr/linalg/DistributedState.h"
#include "../../../gpr/neb/LazyPotentialOracle.h"
#include "../../../gpr/neb/NEBOraclePotential.h"
#include "../../../gpr/neb/OieOracleConsensus.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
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

TEST(OieOracleConsensusTest, BroadcastsRootSelectedImageAndCoordinates)
{
    initializeMpiIfAvailable();
    if (mpiSize() < 2) GTEST_SKIP() << "requires more than one MPI rank";

    const int rank = mpiRank();
    Eigen::VectorXd local_positions(4);
    if (rank == 0) {
        local_positions << 0.125, 0.25, 0.5, 1.0;
    } else {
        local_positions << 8.0 + rank, 9.0 + rank, 10.0 + rank,
            11.0 + rank;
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

TEST(OieOracleConsensusTest, BroadcastsRootEndpointAssignmentState)
{
    initializeMpiIfAvailable();
    if (mpiSize() < 2) GTEST_SKIP() << "requires more than one MPI rank";

    const int rank = mpiRank();
    Eigen::VectorXd positions(6);
    std::vector<int> atomic_numbers;
    std::vector<uint64_t> atom_ids;
    std::vector<char> moving_atoms;
    if (rank == 0) {
        positions << 0.0, 0.5, 1.0, 1.5, 2.0, 2.5;
        atomic_numbers = {6, 1};
        atom_ids = {42, 99};
        moving_atoms = {1, 0};
    } else {
        positions.setConstant(100.0 + rank);
        atomic_numbers = {8, 8};
        atom_ids = {7, 8};
        moving_atoms = {0, 1};
    }

    gpr::neb::detail::broadcastEndpointAssignmentState(
        positions, atomic_numbers, atom_ids, moving_atoms);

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
    local.variance.assign(static_cast<std::size_t>(n_images), 0.0);
    local.gradient = Eigen::MatrixXd::Zero(n_images, dof);

    int local_owned = 0;
    for (int image = 0; image < n_images; ++image) {
        const int owner =
            gpr::neb::detail::ownerRankForImage(image, nprocs);
        if (owner != rank) continue;
        ++local_owned;
        local.valid[static_cast<std::size_t>(image)] = 1;
        local.energy[static_cast<std::size_t>(image)] =
            10.0 * image + owner;
        local.variance[static_cast<std::size_t>(image)] =
            0.25 * image + 0.5 * owner;
        for (int c = 0; c < dof; ++c) {
            local.gradient(image, c) =
                100.0 * image + 10.0 * owner + c;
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

    const auto consensus =
        gpr::neb::detail::allreduceOwnedImageState(local);

    ASSERT_EQ(consensus.valid.size(), static_cast<std::size_t>(n_images));
    ASSERT_EQ(consensus.energy.size(), static_cast<std::size_t>(n_images));
    ASSERT_EQ(consensus.variance.size(), static_cast<std::size_t>(n_images));
    ASSERT_EQ(consensus.gradient.rows(), n_images);
    ASSERT_EQ(consensus.gradient.cols(), dof);

    for (int image = 0; image < n_images; ++image) {
        const int owner =
            gpr::neb::detail::ownerRankForImage(image, nprocs);
        EXPECT_EQ(consensus.valid[static_cast<std::size_t>(image)], 1);
        EXPECT_DOUBLE_EQ(consensus.energy[static_cast<std::size_t>(image)],
                         10.0 * image + owner);
        EXPECT_DOUBLE_EQ(consensus.variance[static_cast<std::size_t>(image)],
                         0.25 * image + 0.5 * owner);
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
            return pot::PotentialWrapper(
                [](long N, const double* R, const int*, double* F, double* U,
                   double*, const double*) {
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

TEST(OieOracleConsensusTest,
     PotentialWrapperFromOracleEvaluatesOnceAcrossRanks)
{
    initializeMpiIfAvailable();
    if (mpiSize() < 2) GTEST_SKIP() << "requires more than one MPI rank";

    int local_calls = 0;
    auto oracle = [&local_calls](const Eigen::VectorXd& x)
        -> std::pair<double, Eigen::VectorXd> {
        ++local_calls;
        return {x.squaredNorm(), 2.0 * x};
    };
    auto potential = gpr::neb::makePotentialWrapperFromOracle(oracle);

    const int atomic_numbers[2] = {1, 1};
    const double box[9] = {10.0, 0.0, 0.0, 0.0, 10.0,
                           0.0,  0.0, 0.0, 10.0};
    const double positions[6] = {1.0, 0.0, 0.0, 0.0, 2.0, 0.0};
    double forces[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double energy = 0.0;
    double variance = 1.0;

    potential.force(2, positions, atomic_numbers, forces, &energy, &variance,
                    box);

    EXPECT_DOUBLE_EQ(energy, 5.0);
    EXPECT_DOUBLE_EQ(forces[0], -2.0);
    EXPECT_DOUBLE_EQ(forces[1], 0.0);
    EXPECT_DOUBLE_EQ(forces[2], 0.0);
    EXPECT_DOUBLE_EQ(forces[3], 0.0);
    EXPECT_DOUBLE_EQ(forces[4], -4.0);
    EXPECT_DOUBLE_EQ(forces[5], 0.0);
    EXPECT_DOUBLE_EQ(variance, 0.0);

    int total_calls = 0;
#ifdef GPR_HAVE_MPI
    MPI_Allreduce(&local_calls, &total_calls, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
#else
    total_calls = local_calls;
#endif
    EXPECT_EQ(total_calls, 1);
}
