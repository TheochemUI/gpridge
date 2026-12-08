// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Fails every allocation of a train in turn and checks that each failed
// train leaves the previous posterior bit-identical. Eigen allocates with
// malloc rather than operator new, so this executable interposes the glibc
// malloc; it is built on Linux only and holds no other test.

#include <gtest/gtest.h>

#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <string>

#include "FreeEnergyTestData.h"
#include "gpr/bo/FreeEnergySurrogate.h"

extern "C" void* __libc_malloc(std::size_t size);
extern "C" void* __libc_calloc(std::size_t nmemb, std::size_t size);
extern "C" void* __libc_memalign(std::size_t alignment, std::size_t size);

namespace {

bool g_armed = false;
long g_remaining = 0;
long g_counted = 0;
thread_local bool g_in_interpose = false;

bool isClosedSourceGpuRuntimeCaller(void* ret_addr) noexcept
{
    if (ret_addr == nullptr) return false;
    Dl_info info{};
    if (dladdr(ret_addr, &info) == 0 || info.dli_fname == nullptr) return false;
    const char* name = info.dli_fname;
    return std::strstr(name, "libcuda") != nullptr ||
           std::strstr(name, "libcusolver") != nullptr ||
           std::strstr(name, "libcublas") != nullptr ||
           std::strstr(name, "libcudart") != nullptr ||
           std::strstr(name, "libnvJitLink") != nullptr;
}

bool consumeAllocationSlot(void* ret_addr) noexcept
{
    if (!g_armed || g_in_interpose) return true;
    g_in_interpose = true;
    const bool passthrough = isClosedSourceGpuRuntimeCaller(ret_addr);
    g_in_interpose = false;
    if (passthrough) return true;
    if (g_remaining == 0) return false;
    --g_remaining;
    ++g_counted;
    return true;
}

}  // namespace

#if defined(__GNUC__)
#define GPR_INTERPOSE_VISIBILITY __attribute__((visibility("default")))
#else
#define GPR_INTERPOSE_VISIBILITY
#endif

extern "C" GPR_INTERPOSE_VISIBILITY void* malloc(std::size_t size)
{
    if (!consumeAllocationSlot(__builtin_return_address(0))) return nullptr;
    return __libc_malloc(size);
}

extern "C" GPR_INTERPOSE_VISIBILITY void* calloc(std::size_t nmemb,
                                                 std::size_t size)
{
    if (!consumeAllocationSlot(__builtin_return_address(0))) return nullptr;
    return __libc_calloc(nmemb, size);
}

extern "C" GPR_INTERPOSE_VISIBILITY int posix_memalign(void** memptr,
                                                       std::size_t alignment,
                                                       std::size_t size)
{
    if (alignment < sizeof(void*) || (alignment & (alignment - 1)) != 0)
        return EINVAL;
    if (!consumeAllocationSlot(__builtin_return_address(0))) return ENOMEM;
    void* ptr = __libc_memalign(alignment, size);
    if (ptr == nullptr) return ENOMEM;
    *memptr = ptr;
    return 0;
}

extern "C" GPR_INTERPOSE_VISIBILITY void* aligned_alloc(std::size_t alignment,
                                                        std::size_t size)
{
    if (!consumeAllocationSlot(__builtin_return_address(0))) return nullptr;
    return __libc_memalign(alignment, size);
}

namespace {

using gpr::bo::FreeEnergyObservations;
using gpr::bo::FreeEnergySurrogate;
using gpr::bo::FreeEnergySurrogateConfig;

/// Fail the allocation after the first `allowed` ones of the next call;
/// a negative count fails none and counts them.
void arm(long allowed)
{
    g_counted = 0;
    g_remaining = allowed < 0 ? -1 : allowed;
    g_armed = true;
}

void disarm()
{
    g_armed = false;
}

struct Snapshot {
    int observations = 0;
    bool trained = false;
    Eigen::VectorXd lengthscales;
    double signal_variance = 0.0;
    double prior_mean = 0.0;
    double objective = 0.0;
    int iterations = 0;
    std::string stop_reason;
    Eigen::VectorXd mean;
    Eigen::MatrixXd gradient;
    Eigen::VectorXd variance;
};

Snapshot snapshot(const FreeEnergySurrogate& surrogate)
{
    Snapshot out;
    out.observations = surrogate.observationCount();
    out.trained = surrogate.trained();
    out.lengthscales = surrogate.lengthscales();
    out.signal_variance = surrogate.signalVariance();
    out.prior_mean = surrogate.priorMean();
    out.objective = surrogate.fitReport().objective;
    out.iterations = surrogate.fitReport().iterations;
    out.stop_reason = surrogate.fitReport().stop_reason;
    surrogate.predict(fes_test::linspace(-1.5, 1.5, 13), out.mean,
                      &out.gradient, &out.variance);
    return out;
}

void expectIdentical(const Snapshot& actual, const Snapshot& expected,
                     long failed_allocation)
{
    SCOPED_TRACE("failed allocation " + std::to_string(failed_allocation));
    ASSERT_EQ(actual.observations, expected.observations);
    ASSERT_EQ(actual.trained, expected.trained);
    ASSERT_EQ(actual.lengthscales.size(), expected.lengthscales.size());
    EXPECT_TRUE(actual.lengthscales == expected.lengthscales);
    EXPECT_EQ(actual.signal_variance, expected.signal_variance);
    EXPECT_EQ(actual.prior_mean, expected.prior_mean);
    EXPECT_EQ(actual.objective, expected.objective);
    EXPECT_EQ(actual.iterations, expected.iterations);
    EXPECT_EQ(actual.stop_reason, expected.stop_reason);
    EXPECT_TRUE(actual.mean == expected.mean);
    EXPECT_TRUE(actual.gradient == expected.gradient);
    EXPECT_TRUE(actual.variance == expected.variance);
}

}  // namespace

TEST(FreeEnergyTrainGuarantee, FailedTrainKeepsThePosteriorBitIdentical)
{
    FreeEnergySurrogateConfig config;
    config.max_iter = 0;
    const Eigen::MatrixXd points = fes_test::linspace(-1.6, 1.6, 7);
    const FreeEnergyObservations first =
        fes_test::observeQuartic(points, 4e-3, 4e-3);
    // Same shape as the first data, so the members are overwritten in place.
    FreeEnergyObservations second =
        fes_test::observeQuartic(points.array() + 0.1, 2e-3, 2e-3);
    second.values *= 2.0;
    second.gradients *= 2.0;

    FreeEnergySurrogate surrogate(1, config);
    surrogate.train(first);
    const Snapshot before = snapshot(surrogate);

    FreeEnergySurrogate retrained = surrogate;
    retrained.train(second);
    const Snapshot after = snapshot(retrained);
    ASSERT_FALSE(after.mean == before.mean);

    FreeEnergySurrogate probe = surrogate;
    arm(-1);
    probe.train(second);
    disarm();
    const long allocations = g_counted;
    ASSERT_GT(allocations, 0);

    long failures = 0;
    for (long allowed = 0; allowed < allocations; ++allowed) {
        FreeEnergySurrogate candidate = surrogate;
        bool failed = false;
        arm(allowed);
        try {
            candidate.train(second);
        } catch (const std::exception&) {
            failed = true;
        }
        disarm();
        if (failed) {
            ++failures;
            expectIdentical(snapshot(candidate), before, allowed);
        } else {
            expectIdentical(snapshot(candidate), after, allowed);
        }
        if (::testing::Test::HasFailure()) return;
    }
    EXPECT_GT(failures, 0);
}
