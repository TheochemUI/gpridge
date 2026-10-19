// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// The per-rank memory decision taken before a large distributed workspace,
// on the sizes of the n = 93000 solve that exhausted a 188 GB node.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "../../../gpr/linalg/Lp64Limits.h"
#include "../../../gpr/linalg/MemoryBudget.h"

namespace {

using gpr::linalg::fitsRankShare;
using gpr::linalg::requireRankShare;

constexpr std::int64_t GiB = std::int64_t{1} << 30;

TEST(MemoryBudgetTest, TransposeOfTheNinetyThreeThousandFactorFitsInBatches)
{
    // n = 93000, nb = 64, 2 x 2 grid: each rank holds 46528 x 46528.
    const std::int64_t local =
        gpr::linalg::largestLocalEntries(93000, 93000, 64, 64, 0, 0, 2, 2);
    EXPECT_EQ(local, std::int64_t{46528} * 46528);
    const std::int64_t factor = local * 8;
    // After the four factors, a 188 GB node keeps about 188 - 4 x 16.1 GiB.
    const std::int64_t available = 175 * GiB - 4 * factor;
    // The transpose and two 128 MiB batches fit each rank's share; the
    // whole-exchange buffers the transpose used before (a second copy of
    // the factor's share in flight) do not.
    const std::int64_t batched = factor + 2 * (std::int64_t{1} << 24) * 8;
    const std::int64_t whole_exchange = 2 * factor;
    EXPECT_TRUE(fitsRankShare(batched, available, 4));
    EXPECT_FALSE(fitsRankShare(whole_exchange, available, 4));
}

TEST(MemoryBudgetTest, ShortfallNamesNeededAndAvailablePerRank)
{
    try {
        requireRankShare("the transposed Cholesky factor", 40 * GiB, 64 * GiB,
                         4);
        FAIL() << "40 GiB per rank must not fit 16 GiB per rank";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("the transposed Cholesky factor needs 40.0 GiB "
                               "per rank; 16.0 GiB is available per rank "
                               "(64.0 GiB on the node over 4 ranks)"),
                  std::string::npos)
            << message;
    }
    EXPECT_NO_THROW(requireRankShare("small", 1 * GiB, 64 * GiB, 4));
    // Unknown availability does not refuse.
    EXPECT_NO_THROW(requireRankShare("unknown", 1000 * GiB, 0, 4));
}

TEST(MemoryBudgetTest, HostReportsAvailableMemory)
{
#ifdef __linux__
    EXPECT_GT(gpr::linalg::availableHostBytes(), 0);
#endif
}

}  // namespace

namespace {

class MemoryBudgetFiles : public ::testing::Test {
protected:
    std::filesystem::path root;

    void SetUp() override
    {
        char name[] = "/tmp/gpr-memory-budget-XXXXXX";
        const char* directory = mkdtemp(name);
        ASSERT_NE(directory, nullptr);
        root = directory;
        write("meminfo", "MemAvailable: 16384 kB\n");
        write("membership", "0::/job/task\n");
    }

    void TearDown() override
    {
        if (!root.empty()) std::filesystem::remove_all(root);
    }

    void write(const std::string& name, const std::string& value)
    {
        const auto path = root / name;
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path) << value;
    }

    gpr::linalg::AvailableMemory read() const
    {
        return gpr::linalg::memory_budget_detail::readAvailableMemory(
            root / "meminfo", root / "membership", root / "cgroups");
    }
};

TEST_F(MemoryBudgetFiles, RestrictsMemoryAtEveryVisibleAncestor)
{
    write("cgroups/job/task/memory.max", "max\n");
    write("cgroups/job/task/memory.current", "0\n");
    write("cgroups/job/memory.max", "2048\n");
    write("cgroups/job/memory.current", "1024\n");
    ASSERT_EQ(read(), gpr::linalg::AvailableMemory{1024});
    write("cgroups/job/task/memory.max", "768\n");
    write("cgroups/job/task/memory.current", "256\n");
    ASSERT_EQ(read(), gpr::linalg::AvailableMemory{512});
    write("cgroups/memory.max", "4096\n");
    write("cgroups/memory.current", "4000\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{96});
}

TEST_F(MemoryBudgetFiles, LegacyMemoryControllerHonorsItsAncestorLimit)
{
    write("membership", "8:cpu,cpuacct:/job/task\n12:memory:/job/task\n");
    write("cgroups/memory/job/task/memory.limit_in_bytes",
          "9223372036854771712\n");
    write("cgroups/memory/job/task/memory.usage_in_bytes", "64\n");
    write("cgroups/memory/job/memory.limit_in_bytes", "8192\n");
    write("cgroups/memory/job/memory.usage_in_bytes", "4096\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{4096});
    write("cgroups/memory/job/task/memory.limit_in_bytes", "512\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{448});
    write("cgroups/memory/job/task/memory.usage_in_bytes", "1024\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{0});
    EXPECT_FALSE(fitsRankShare(1, read(), 4));
}

TEST_F(MemoryBudgetFiles, CombinedLegacyControllersKeepTheMemoryLimit)
{
    write("membership", "6:cpu,memory:/job/task\n0::/job/task\n");
    write("cgroups/cpu,memory/job/memory.limit_in_bytes", "2048\n");
    write("cgroups/cpu,memory/job/memory.usage_in_bytes", "512\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{1536});
    write("cgroups/job/memory.max", "1024\n");
    write("cgroups/job/memory.current", "768\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{256});
}

TEST_F(MemoryBudgetFiles, OtherLegacyControllersDoNotSupplyMemoryLimits)
{
    write("membership", "8:cpu,cpuacct:/job/task\n2:name=memory:/job/task\n");
    write("cgroups/memory/job/memory.limit_in_bytes", "64\n");
    write("cgroups/memory/job/memory.usage_in_bytes", "64\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{16384 * 1024});
}

TEST_F(MemoryBudgetFiles, ExhaustedLimitRefusesPositiveAllocations)
{
    write("cgroups/job/memory.max", "4096\n");
    write("cgroups/job/memory.current", "8192\n");
    ASSERT_EQ(read(), gpr::linalg::AvailableMemory{0});
    EXPECT_FALSE(fitsRankShare(1, read(), 4));
    EXPECT_TRUE(fitsRankShare(0, read(), 4));
    EXPECT_THROW(requireRankShare("workspace", 1, read(), 4),
                 std::runtime_error);
}

TEST_F(MemoryBudgetFiles, MissingLimitsRemainUnknown)
{
    write("meminfo", "MemTotal: 16384 kB\n");
    EXPECT_EQ(read(), std::nullopt);
    EXPECT_TRUE(fitsRankShare(1024 * GiB, read(), 4));
    EXPECT_NO_THROW(requireRankShare("workspace", 1024 * GiB, read(), 4));
}

TEST_F(MemoryBudgetFiles, MeasuredNodeExhaustionIsNotUnknown)
{
    write("meminfo", "MemAvailable: 0 kB\n");
    write("cgroups/job/memory.max", "4096\n");
    write("cgroups/job/memory.current", "0\n");
    ASSERT_EQ(read(), gpr::linalg::AvailableMemory{0});
    EXPECT_FALSE(fitsRankShare(1, read(), 1));
}

TEST_F(MemoryBudgetFiles, IgnoresUnreadableOrInvalidLimits)
{
    write("cgroups/job/task/memory.max", "-1\n");
    write("cgroups/job/task/memory.current", "0\n");
    write("cgroups/job/memory.max", "max\n");
    write("cgroups/job/memory.current", "0\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{16384 * 1024});
    write("cgroups/job/memory.max", "4096\n");
    write("cgroups/job/memory.current", "-1\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{16384 * 1024});
}

TEST_F(MemoryBudgetFiles, RootMembershipKeepsTheRootLimit)
{
    write("membership", "0::/\n");
    write("cgroups/memory.max", "1024\n");
    write("cgroups/memory.current", "256\n");
    EXPECT_EQ(read(), gpr::linalg::AvailableMemory{768});
}

}  // namespace
