// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../../../gpr/linalg/LinalgThreads.h"
#include "../../../gpr/linalg/LocalExecutor.h"

using gpr::linalg::LocalExecutor;

TEST(LocalExecutorTest, ThreadSelectionLeavesTheLibraryBlasSingleThreaded)
{
    // Products inside a tile run at one BLAS thread whatever the configured
    // thread count, so a tile's rounding does not depend on it; the
    // configured threads run independent tiles.
    const int original = std::max(1, gpr::linalg::blasThreadCount());
    for (const int threads: {1, 3, 1}) {
        gpr::linalg::configureLinalgThreads(threads);
#ifdef EIGEN_USE_BLAS
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 1);
#else
        EXPECT_EQ(gpr::linalg::blasThreadCount(), 0);
#endif
    }
    gpr::linalg::configureLinalgThreads(original);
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
