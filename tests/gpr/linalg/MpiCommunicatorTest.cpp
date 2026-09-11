// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#include <gtest/gtest.h>

#include <memory>

#include "../../../gpr/linalg/MpiCommunicator.h"
#include "../../../gpr/linalg/ProbeExecutor.h"
#include "../../../managers/MpiLifetime.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../../../gpr/linalg/ScalapackLib.h"
#endif

namespace {
void initializeMpi()
{
    static int argc = 0;
    static char** argv = nullptr;
    static gpr::MpiLifetime lifetime(argc, argv);
}
}  // namespace

TEST(MpiCommunicatorTest, LocalViewHasNoCollectives)
{
    const auto view = gpr::linalg::MpiContext::local();
    EXPECT_EQ(view.rank, 0);
    EXPECT_EQ(view.nprocs, 1);
    EXPECT_FALSE(view.is_distributed());
}

#ifdef GPR_HAVE_MPI
TEST(MpiCommunicatorTest, RejectsNullOwnership)
{
    initializeMpi();
    EXPECT_THROW(gpr::linalg::MpiCommunicator{MPI_COMM_NULL},
                 std::invalid_argument);
}

TEST(MpiCommunicatorTest, DuplicateUsesIndependentCommunicationSpace)
{
    initializeMpi();
    gpr::linalg::MpiCommunicator communication(MPI_COMM_WORLD);
    int comparison = MPI_UNEQUAL;
    ASSERT_EQ(MPI_Comm_compare(MPI_COMM_WORLD, communication.view().comm,
                                &comparison), MPI_SUCCESS);
    EXPECT_EQ(comparison, MPI_CONGRUENT);
}

TEST(MpiCommunicatorTest, SharedOwnershipKeepsSplitProbeGroupsIndependent)
{
    initializeMpi();
    const auto world = gpr::linalg::MpiContext::world();
    const int color = world.rank % 2;
    MPI_Comm split = MPI_COMM_NULL;
    ASSERT_EQ(MPI_Comm_split(world.comm, color, -world.rank, &split),
               MPI_SUCCESS);
    auto communication =
        std::make_shared<gpr::linalg::MpiCommunicator>(split);
    std::shared_ptr<const gpr::linalg::MpiCommunicator> participant =
        communication;
    ASSERT_EQ(MPI_Comm_free(&split), MPI_SUCCESS);
    communication.reset();

    const auto view = participant->view();
    EXPECT_EQ(view.nprocs, (world.nprocs + 1 - color) / 2);
    const int count = 11 + color;
    int calls = 0;
    const auto values = gpr::linalg::ProbeExecutor{}.run(
        count,
        [&](int index) {
            ++calls;
            return 100.0 * color + index;
        },
        gpr::linalg::KernelInverse::Kind::RankLocal, view);
    ASSERT_EQ(values.size(), count);
    for (int index = 0; index < count; ++index)
        EXPECT_DOUBLE_EQ(values(index), 100.0 * color + index);
    EXPECT_EQ(calls, (count + view.nprocs - 1 - view.rank) / view.nprocs);
}
#endif

#ifdef GPR_LINALG_SCALAPACK
TEST(MpiCommunicatorTest, BlacsHandlePreservesNativeCommunicatorType)
{
    initializeMpi();
    ASSERT_TRUE(gpr::linalg::ScalapackLib::instance().available());
    gpr::linalg::MpiCommunicator communication(MPI_COMM_WORLD);
    const int handle = Csys2blacs_handle(communication.view().comm);
    const MPI_Comm restored = Cblacs2sys_handle(handle);
    EXPECT_EQ(restored, communication.view().comm);
    Cfree_blacs_system_handle(handle);
}
#endif
