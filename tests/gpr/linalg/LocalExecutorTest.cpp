// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <Eigen/Core>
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
#include "RestoreLinalgThreads.h"

using gpr::linalg::LocalExecutor;

TEST(TilePoolTest, PendingWorkBelongsToItsCallerAndJoinsOnce)
{
    gpr::test_helpers::RestoreLinalgThreads restore;
    for (const int threads: {1, 4}) {
        SCOPED_TRACE(threads);
        gpr::linalg::setTileThreads(threads);
        std::atomic<int> visits{0};
        gpr::linalg::TileBackground first(6, [&](long) { ++visits; });
        int other = 0;
        std::exception_ptr failure;
        std::thread peer([&] {
            try {
                gpr::linalg::TileBackground second(7, [&](long) { ++other; });
                second.finish();
            } catch (...) {
                failure = std::current_exception();
            }
        });
        peer.join();
        first.finish();
        EXPECT_FALSE(failure);
        EXPECT_EQ(visits, 6);
        EXPECT_EQ(other, 7);

        gpr::linalg::setTileThreads(1);
        int last = 0;
        gpr::linalg::TileBackground third(5, [&](long) { ++last; });
        first.finish();
        EXPECT_EQ(last, 0);
        third.finish();
        EXPECT_EQ(last, 5);
    }
}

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

TEST(LocalExecutorTest, ProductThreadConfigurationHonoursTheRequestedCount)
{
    for (const int threads: {1, 3, 1}) {
        gpr::linalg::configureProductThreads(threads);
#if defined(EIGEN_HAS_OPENMP)
        EXPECT_EQ(Eigen::nbThreads(), threads);
#else
        // Eigen::nbThreads() is 1 in a translation unit built without
        // OpenMP. setNbThreads does not change that report. OpenBLAS
        // below still has to honour the requested count.
        EXPECT_EQ(Eigen::nbThreads(), 1);
#endif
#ifdef GPR_HAVE_OPENBLAS
        EXPECT_EQ(gpr::linalg::blasThreadCount(), threads);
#else
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 0);
#endif
    }
    gpr::linalg::configureProductThreads(1);
}

TEST(LocalExecutorTest, LinalgBudgetKeepsCanonicalProductsSingleThreaded)
{
    gpr::test_helpers::RestoreLinalgThreads restore;
    for (const int threads: {1, 3, 1}) {
        gpr::linalg::configureLinalgThreads(threads);
        EXPECT_EQ(gpr::linalg::configuredLinalgThreads(), threads);
        EXPECT_EQ(gpr::linalg::tileThreadCount().load(), threads);
        EXPECT_EQ(Eigen::nbThreads(), 1);
#ifdef GPR_HAVE_OPENBLAS
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 1);
#else
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 0);
#endif
    }
    gpr::linalg::configureLinalgThreads(3);
    EXPECT_EQ(gpr::linalg::configuredLinalgThreads(), 3);
    EXPECT_EQ(gpr::linalg::tileThreadCount().load(), 3);
#ifdef GPR_HAVE_OPENBLAS
    EXPECT_EQ(gpr::linalg::blasThreadCount(), 1);
#endif
}

TEST(LocalExecutorTest, NormalizesAndReappliesTheWorkerBudget)
{
    gpr::test_helpers::RestoreLinalgThreads restore;
    for (const int requested: {-2, 0, 1, 4, 4, 1}) {
        gpr::linalg::configureLinalgThreads(requested);
        const int workers = requested > 0 ? requested : 1;
        EXPECT_EQ(gpr::linalg::configuredLinalgThreads(), workers);
        EXPECT_EQ(gpr::linalg::tileThreadCount().load(), workers);
        EXPECT_EQ(Eigen::nbThreads(), 1);
    }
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
        EXPECT_GE(peak.load(), threads > 1 ? 2 : 1)
            << "configured worker team silently ran serially";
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

TEST(LocalExecutorTest, ConcurrentProductScopesRestoreAfterTheLastExit)
{
    gpr::test_helpers::RestoreLinalgThreads restore;
    gpr::linalg::configureProductThreads(3);
    const int eigen = Eigen::nbThreads();
    const int blas = gpr::linalg::blasThreadCount();
    auto first = std::make_unique<gpr::linalg::ScopedSerialProducts>();
    std::atomic<bool> entered{false}, release{false};
    std::thread worker([&] {
        const gpr::linalg::ScopedSerialProducts second;
        entered.store(true);
        entered.notify_one();
        release.wait(false);
    });
    entered.wait(false);
    first.reset();
    EXPECT_EQ(Eigen::nbThreads(), 1);
    EXPECT_EQ(gpr::linalg::blasThreadCount(), std::min(1, blas));
    release.store(true);
    release.notify_one();
    worker.join();
    EXPECT_EQ(Eigen::nbThreads(), eigen);
    EXPECT_EQ(gpr::linalg::blasThreadCount(), blas);
}

TEST(LocalExecutorTest, NestedProductsDeferNewLimitsAndRestoreOnThrow)
{
    gpr::test_helpers::RestoreLinalgThreads restore;
    gpr::linalg::configureProductThreads(3);
    const int eigen = Eigen::nbThreads();
    const int blas = gpr::linalg::blasThreadCount();
    gpr::linalg::configureProductThreads(1);
    const LocalExecutor executor(LocalExecutor::parallelAvailable() ? 3 : 1);
    EXPECT_THROW(
        {
            const gpr::linalg::ScopedSerialProducts outer;
            gpr::linalg::configureProductThreads(3);
            executor.forEach(32, [&](std::size_t index) {
                if (index == 0) {
                    EXPECT_EQ(Eigen::nbThreads(), 1);
                    EXPECT_EQ(gpr::linalg::blasThreadCount(),
                              std::min(1, blas));
                    throw std::domain_error("worker failure");
                }
            });
        },
        std::domain_error);
    EXPECT_EQ(Eigen::nbThreads(), eigen);
    EXPECT_EQ(gpr::linalg::blasThreadCount(), blas);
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
    // the linalg count asked for.
    const int original_linalg = gpr::linalg::configuredLinalgThreads();
    const int original_kernel = LocalExecutor{}.concurrency();
    for (const int workers: {2, 3}) {
        gpr::linalg::configureLinalgThreads(workers);
        gpr::linalg::configureTileThreads(workers);
        gpr::linalg::configureKernelThreads(1);
        EXPECT_EQ(gpr::linalg::configuredLinalgThreads(), workers);
        EXPECT_EQ(LocalExecutor{}.concurrency(),
                  LocalExecutor::parallelAvailable() ? workers : 1);
        EXPECT_EQ(Eigen::nbThreads(), 1);
    }
    gpr::linalg::configureLinalgThreads(1);
    gpr::linalg::configureKernelThreads(1);
    EXPECT_EQ(LocalExecutor{}.concurrency(), 1);
    gpr::linalg::configureLinalgThreads(original_linalg);
    gpr::linalg::configureKernelThreads(original_kernel);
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
                   !peak.compare_exchange_weak(observed, count)) { }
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
