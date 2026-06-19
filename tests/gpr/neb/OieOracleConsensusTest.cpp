// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

#include "../../../gpr/linalg/DistributedState.h"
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
