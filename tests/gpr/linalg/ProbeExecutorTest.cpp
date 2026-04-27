// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <limits>
#include <vector>

#include "../../../gpr/linalg/MpiContext.h"
#include "../../../gpr/linalg/ProbeExecutor.h"

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../../gpr/linalg/ScalapackState.h"
#endif

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Probe lambda fixture: f(idx) = idx * idx. Used by the local-context test
// and the np=4 round-robin / Distributed tests so the expected vector is
// {0, 1, 4, 9, ..., (n-1)^2} on every rank regardless of dispatch policy.
double square_probe(int idx) { return static_cast<double>(idx) * idx; }

}  // namespace

TEST(ProbeExecutorTest, LocalContextSequential)
{
    gpr::linalg::ProbeExecutor exec;
    auto ctx = gpr::linalg::MpiContext::local();

    // Local context (nprocs == 1) runs every probe sequentially. Both
    // RankLocal and Distributed degenerate to the same loop here.
    auto out_rl = exec.run(21, square_probe,
                           gpr::linalg::KernelInverse::Kind::RankLocal, ctx);
    ASSERT_EQ(out_rl.size(), 21u);
    for (int i = 0; i < 21; ++i) {
        EXPECT_DOUBLE_EQ(out_rl[static_cast<size_t>(i)],
                         static_cast<double>(i) * i);
    }

    auto out_dist = exec.run(21, square_probe,
                             gpr::linalg::KernelInverse::Kind::Distributed,
                             ctx);
    ASSERT_EQ(out_dist.size(), 21u);
    for (int i = 0; i < 21; ++i) {
        EXPECT_DOUBLE_EQ(out_dist[static_cast<size_t>(i)],
                         static_cast<double>(i) * i);
    }
}

TEST(ProbeExecutorTest, LargeNProbesLocal)
{
    // n=1000 stress: confirm sequential dispatch handles the mid-size loop
    // without aliasing or off-by-one in run_sequential. Local context only
    // (the np=4 large-n test below covers the round-robin path).
    gpr::linalg::ProbeExecutor exec;
    auto ctx = gpr::linalg::MpiContext::local();

    constexpr int N = 1000;
    auto out = exec.run(N, square_probe,
                        gpr::linalg::KernelInverse::Kind::RankLocal, ctx);
    ASSERT_EQ(out.size(), static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        EXPECT_DOUBLE_EQ(out[static_cast<size_t>(i)],
                         static_cast<double>(i) * i);
    }
}

#ifdef GPR_LINALG_SCALAPACK

TEST(ProbeExecutorTest, RoundRobinDistinctNp4)
{
    // RankLocal kind at np=4: rank r runs probe idx iff idx % 4 == r.
    // After Allreduce-SUM every rank holds the full {0, 1, 4, ..., 400}.
    // Track per-rank execution count via a local atomic to verify that
    // partitioning actually happened (no rank ran all probes).
    // Route MPI_Init through ScalapackState so its destructor will call
    // MPI_Finalize at exit. Calling MPI_Init directly here would leave
    // owns_mpi_ unset and trigger an "abnormal termination" warning from
    // prte at process exit (the program reaches main()'s return without
    // ever calling MPI_Finalize), which surfaces as a non-zero exit
    // status under mpiexec and fails the meson test.
    gpr::linalg::ScalapackState::instance().initialize();

    int nprocs = 0;
    int rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (nprocs != 4) GTEST_SKIP() << "Requires np=4";

    std::atomic<int> local_calls{0};
    auto counting_probe = [&local_calls](int idx) {
        local_calls.fetch_add(1);
        return static_cast<double>(idx) * idx;
    };

    gpr::linalg::ProbeExecutor exec;
    auto ctx = gpr::linalg::MpiContext::world();

    constexpr int N = 21;
    auto out = exec.run(N, counting_probe,
                        gpr::linalg::KernelInverse::Kind::RankLocal, ctx);
    ASSERT_EQ(out.size(), static_cast<size_t>(N));

    // Result identical on every rank.
    for (int i = 0; i < N; ++i) {
        EXPECT_DOUBLE_EQ(out[static_cast<size_t>(i)],
                         static_cast<double>(i) * i);
    }

    // Partitioning check: rank r owns ceil((N - r) / 4) probes.
    // For N=21, ranks 0..3 own (6, 5, 5, 5) probes.
    int expected_local = 0;
    for (int idx = 0; idx < N; ++idx) {
        if (idx % 4 == rank) ++expected_local;
    }
    EXPECT_EQ(local_calls.load(), expected_local);
    EXPECT_LT(local_calls.load(), N) << "rank ran ALL probes; not partitioned";
}

TEST(ProbeExecutorTest, DistributedKindRunsEveryProbeOnEveryRank)
{
    // Distributed kind: every rank runs every probe (the operator's
    // solve is itself collective; partitioning would deadlock). No
    // Allreduce on the result vector. Track the per-rank call count
    // and confirm it equals N on every rank.
    // Route MPI_Init through ScalapackState so its destructor will call
    // MPI_Finalize at exit. Calling MPI_Init directly here would leave
    // owns_mpi_ unset and trigger an "abnormal termination" warning from
    // prte at process exit (the program reaches main()'s return without
    // ever calling MPI_Finalize), which surfaces as a non-zero exit
    // status under mpiexec and fails the meson test.
    gpr::linalg::ScalapackState::instance().initialize();

    int nprocs = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (nprocs != 4) GTEST_SKIP() << "Requires np=4";

    std::atomic<int> local_calls{0};
    auto counting_probe = [&local_calls](int idx) {
        local_calls.fetch_add(1);
        return static_cast<double>(idx) * idx;
    };

    gpr::linalg::ProbeExecutor exec;
    auto ctx = gpr::linalg::MpiContext::world();

    constexpr int N = 21;
    auto out = exec.run(N, counting_probe,
                        gpr::linalg::KernelInverse::Kind::Distributed, ctx);
    ASSERT_EQ(out.size(), static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        EXPECT_DOUBLE_EQ(out[static_cast<size_t>(i)],
                         static_cast<double>(i) * i);
    }
    EXPECT_EQ(local_calls.load(), N)
        << "Distributed kind must run every probe on every rank";
}

TEST(ProbeExecutorTest, NaNFailurePropagatesAcrossRanks)
{
    // Inject NaN on probe idx = 7 (owned by rank 7 % 4 == 3 under
    // round-robin). The OR-Allreduce should flip the global outcome
    // to NaN-vector on every rank, including ranks 0..2 which never
    // saw a NaN locally.
    // Route MPI_Init through ScalapackState so its destructor will call
    // MPI_Finalize at exit. Calling MPI_Init directly here would leave
    // owns_mpi_ unset and trigger an "abnormal termination" warning from
    // prte at process exit (the program reaches main()'s return without
    // ever calling MPI_Finalize), which surfaces as a non-zero exit
    // status under mpiexec and fails the meson test.
    gpr::linalg::ScalapackState::instance().initialize();

    int nprocs = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (nprocs != 4) GTEST_SKIP() << "Requires np=4";

    auto failing_probe = [](int idx) {
        if (idx == 7) return kNaN;
        return static_cast<double>(idx) * idx;
    };

    gpr::linalg::ProbeExecutor exec;
    auto ctx = gpr::linalg::MpiContext::world();

    constexpr int N = 21;
    auto out = exec.run(N, failing_probe,
                        gpr::linalg::KernelInverse::Kind::RankLocal, ctx);
    ASSERT_EQ(out.size(), static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        EXPECT_TRUE(std::isnan(out[static_cast<size_t>(i)]))
            << "expected NaN at idx " << i;
    }
}

#endif  // GPR_LINALG_SCALAPACK
