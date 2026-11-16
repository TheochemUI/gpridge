// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../../../gpr/linalg/LinalgThreads.h"
#include "../../../gpr/linalg/LocalExecutor.h"
#include "../../../gpr/linalg/TileParallel.h"

using gpr::linalg::LocalExecutor;

TEST(TilePoolTest, DecreasingBudgetsBoundSynchronousAndOverlappedCallbacks)
{
    struct RestoreBudget {
        int value = gpr::linalg::tileThreadCount().load();
        ~RestoreBudget()
        {
            gpr::linalg::tileThreadCount().store(value);
        }
    } restore;
    auto& pool = gpr::linalg::TilePool::instance();
    for (const bool overlap: {false, true}) {
        SCOPED_TRACE(overlap);
        for (const int threads: {4, 2, 1, 3, 2}) {
            SCOPED_TRACE(threads);
            gpr::linalg::tileThreadCount().store(threads);
            std::atomic<int> active{0}, peak{0};
            std::array<std::atomic<int>, 32> visits{};
            const auto work = [&](long index) {
                ++visits[index];
                const int count = active.fetch_add(1) + 1;
                int observed = peak.load();
                while (observed < count &&
                       !peak.compare_exchange_weak(observed, count)) { }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                active.fetch_sub(1);
            };
            if (overlap) {
                pool.start(visits.size(), work);
                pool.finish();
            } else {
                pool.runWith(threads, visits.size(), work);
            }
            EXPECT_EQ(active.load(), 0);
            EXPECT_GE(peak.load(), 1);
            EXPECT_LE(peak.load(), threads);
            for (const auto& count: visits)
                EXPECT_EQ(count.load(), 1);
        }
    }
}

TEST(LocalExecutorTest, ReproducibleModeLeavesTheLibraryBlasSingleThreaded)
{
    // Products inside a tile run at one BLAS thread whatever the configured
    // thread count, so a tile's rounding does not depend on it; the
    // configured threads run independent tiles.
    using gpr::linalg::DistributedFactorization;
    const auto mode = gpr::linalg::distributedFactorization();
    const int original = gpr::linalg::configuredLinalgThreads();
    gpr::linalg::configureDistributedFactorization(
        DistributedFactorization::Reproducible);
    for (const int threads: {1, 3, 1}) {
        gpr::linalg::configureLinalgThreads(threads);
        EXPECT_EQ(gpr::linalg::configuredLinalgThreads(), threads);
#ifdef GPR_HAVE_OPENBLAS
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 1);
#else
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 0);
#endif
    }
    gpr::linalg::configureLinalgThreads(original);
    gpr::linalg::configureDistributedFactorization(mode);
}

TEST(LocalExecutorTest, LibraryModeHandsTheThreadCountToTheLibraryBlas)
{
    // The configured count is recorded, but a product stays on one BLAS
    // thread. A threaded reduction would make the same search report a
    // different oracle-call count at two thread settings.
    using gpr::linalg::DistributedFactorization;
    const auto mode = gpr::linalg::distributedFactorization();
    const int original = gpr::linalg::configuredLinalgThreads();
    gpr::linalg::configureDistributedFactorization(
        DistributedFactorization::Library);
    for (const int threads: {1, 3, 1}) {
        gpr::linalg::configureLinalgThreads(threads);
        EXPECT_EQ(gpr::linalg::configuredLinalgThreads(), threads);
        EXPECT_EQ(Eigen::nbThreads(), 1);
#ifdef GPR_HAVE_OPENBLAS
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 1);
#else
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 0);
#endif
    }
    // Returning to the reproducible mode drops the BLAS back to one thread
    // at the configured count.
    gpr::linalg::configureLinalgThreads(3);
    gpr::linalg::configureDistributedFactorization(
        DistributedFactorization::Reproducible);
    EXPECT_EQ(gpr::linalg::configuredLinalgThreads(), 3);
#ifdef GPR_HAVE_OPENBLAS
    EXPECT_EQ(gpr::linalg::blasThreadCount(), 1);
#endif
    gpr::linalg::configureLinalgThreads(original);
    gpr::linalg::configureDistributedFactorization(mode);
}

TEST(LocalExecutorTest, ParsesTheLinalgModeNames)
{
    using gpr::linalg::DistributedFactorization;
    EXPECT_EQ(gpr::linalg::parseDistributedFactorization("reproducible"),
              DistributedFactorization::Reproducible);
    EXPECT_EQ(gpr::linalg::parseDistributedFactorization("library"),
              DistributedFactorization::Library);
    EXPECT_FALSE(gpr::linalg::parseDistributedFactorization("scalapack"));
    EXPECT_STREQ(gpr::linalg::distributedFactorizationName(
                     DistributedFactorization::Reproducible),
                 "reproducible");
    EXPECT_STREQ(gpr::linalg::distributedFactorizationName(
                     DistributedFactorization::Library),
                 "library");
    const auto generation = gpr::linalg::distributedFactorizationGeneration();
    const auto mode = gpr::linalg::distributedFactorization();
    gpr::linalg::configureDistributedFactorization(mode);
    EXPECT_EQ(gpr::linalg::distributedFactorizationGeneration(), generation);
}

TEST(LocalExecutorTest, RejectsInvalidConcurrency)
{
    EXPECT_THROW(LocalExecutor(0), std::invalid_argument);
    EXPECT_THROW(LocalExecutor(-1), std::invalid_argument);
    if (!LocalExecutor::parallelAvailable())
        EXPECT_THROW(LocalExecutor(2), std::invalid_argument);
}

TEST(LocalExecutorTest, VisitsEveryIndependentOutputExactlyOnce)
{
    const int maximum = LocalExecutor::parallelAvailable() ? 4 : 1;
    for (int threads = 1; threads <= maximum; ++threads) {
        const LocalExecutor executor(threads);
        std::vector<int> visits(103, 0);
        executor.forEach(visits.size(),
                         [&](std::size_t index) { ++visits[index]; });
        for (const int count: visits)
            EXPECT_EQ(count, 1);
        executor.forEach(0, [](std::size_t) { FAIL(); });
    }
}

TEST(LocalExecutorTest, BoundsConcurrentCallbacks)
{
    const int maximum = LocalExecutor::parallelAvailable() ? 3 : 1;
    for (int threads = 1; threads <= maximum; ++threads) {
        const LocalExecutor executor(threads);
        std::atomic<int> active{0}, peak{0};
        executor.forEach(24, [&](std::size_t) {
            const int count = active.fetch_add(1) + 1;
            int observed = peak.load();
            while (observed < count &&
                   !peak.compare_exchange_weak(observed, count)) { }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            active.fetch_sub(1);
        });
        EXPECT_EQ(active.load(), 0);
        EXPECT_GE(peak.load(), 1);
        EXPECT_LE(peak.load(), threads);
    }
}

TEST(LocalExecutorTest, PreservesMoveOnlyCallableTypes)
{
    const LocalExecutor executor(LocalExecutor::parallelAvailable() ? 3 : 1);
    std::vector<int> outputs(29);
    executor.forEach(outputs.size(), [value = std::make_unique<int>(7),
                                      &outputs](std::size_t index) {
        outputs[index] = *value + static_cast<int>(index);
    });
    for (std::size_t index = 0; index < outputs.size(); ++index)
        EXPECT_EQ(outputs[index], 7 + static_cast<int>(index));
}

TEST(LocalExecutorTest, ReturnsWorkerExceptionsToTheCallingThread)
{
    const int maximum = LocalExecutor::parallelAvailable() ? 4 : 1;
    for (int threads = 1; threads <= maximum; ++threads) {
        const LocalExecutor executor(threads);
        try {
            executor.forEach(40, [](std::size_t index) {
                if (index == 7) throw std::domain_error("first failure");
                if (index == 19) throw std::runtime_error("second failure");
            });
            FAIL() << "worker exception must reach the caller";
        } catch (const std::domain_error& error) {
            EXPECT_STREQ(error.what(), "first failure");
        }
    }
}

TEST(LocalExecutorTest, ExistingExecutorsKeepTheirConfiguredLimit)
{
    const int original = LocalExecutor{}.concurrency();
    const int threads = LocalExecutor::parallelAvailable() ? 3 : 1;
    gpr::linalg::configureKernelThreads(threads);
    const LocalExecutor executor;
    gpr::linalg::configureKernelThreads(1);
    EXPECT_EQ(executor.concurrency(), threads);
    EXPECT_EQ(LocalExecutor{}.concurrency(), 1);
    gpr::linalg::configureKernelThreads(original);
}

TEST(LocalExecutorTest, DriverDefaultKernelThreadsKeepTheLinalgTeam)
{
    // gprn and gprd configure --linalg-threads and then --kernel-threads,
    // whose default is one. The default must not shrink the assembly team
    // the linalg count asked for, in either factorization mode.
    using gpr::linalg::DistributedFactorization;
    const auto mode = gpr::linalg::distributedFactorization();
    const int original_linalg = gpr::linalg::configuredLinalgThreads();
    const int original_kernel = LocalExecutor{}.concurrency();
    const int team = LocalExecutor::parallelAvailable() ? 2 : 1;
    for (const auto selection: {DistributedFactorization::Library,
                                DistributedFactorization::Reproducible}) {
        gpr::linalg::configureDistributedFactorization(selection);
        gpr::linalg::configureLinalgThreads(2);
        gpr::linalg::configureTileThreads(2);
        gpr::linalg::configureKernelThreads(1);
        EXPECT_EQ(gpr::linalg::configuredLinalgThreads(), 2);
        EXPECT_EQ(LocalExecutor{}.concurrency(), team);
        EXPECT_EQ(Eigen::nbThreads(), 1);
    }
    gpr::linalg::configureLinalgThreads(1);
    gpr::linalg::configureKernelThreads(1);
    EXPECT_EQ(LocalExecutor{}.concurrency(), 1);
    gpr::linalg::configureLinalgThreads(original_linalg);
    gpr::linalg::configureKernelThreads(original_kernel);
    gpr::linalg::configureDistributedFactorization(mode);
}

TEST(LocalExecutorTest, CoarseGrainRunsOneTaskPerThread)
{
    if (!LocalExecutor::parallelAvailable()) return;
    const LocalExecutor executor(4);
    std::atomic<int> active{0}, peak{0};
    executor.forEach(
        4,
        [&](std::size_t) {
            const int count = active.fetch_add(1) + 1;
            int observed = peak.load();
            while (observed < count &&
                   !peak.compare_exchange_weak(observed, count)) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            active.fetch_sub(1);
        },
        LocalExecutor::Grain::Coarse);
    EXPECT_EQ(active.load(), 0);
    EXPECT_GT(peak.load(), 1);
    executor.forEach(
        4, [&](std::size_t) { peak.store(-1); }, LocalExecutor::Grain::Fine);
    EXPECT_EQ(peak.load(), -1);
}
