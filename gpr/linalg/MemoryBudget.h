// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file MemoryBudget.h
 * @brief Memory a rank may claim before a large distributed workspace.
 *
 * Linux grants an allocation that exceeds free memory and kills the process
 * (or pages it to swap) only when the pages are touched, so a distributed
 * kernel that allocates past the node's memory does not fail at the
 * allocation: it thrashes or is killed by the OOM handler mid-run. A kernel
 * that is about to claim a large workspace compares it with this rank's
 * share of the memory available on its node and stops with a message naming
 * both before any of it is allocated.
 */

#ifndef GPR_LINALG_MEMORY_BUDGET_H_
#define GPR_LINALG_MEMORY_BUDGET_H_

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace gpr {
namespace linalg {

using AvailableMemory = std::optional<std::int64_t>;

namespace memory_budget_detail {

// The most restrictive known limit controls allocation. A measured zero is
// exhausted memory; only a missing value means that no limit was readable.
inline void restrictAvailableMemory(AvailableMemory& available,
                                    std::int64_t bytes)
{
    bytes = std::max<std::int64_t>(0, bytes);
    available = available ? std::min(*available, bytes) : bytes;
}

inline AvailableMemory readAvailableMemory(
    const std::filesystem::path& meminfo_path,
    const std::filesystem::path& membership_path,
    const std::filesystem::path& cgroup_root)
{
    AvailableMemory available;
    std::ifstream meminfo(meminfo_path);
    std::string line;
    while (std::getline(meminfo, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        std::int64_t kib = 0;
        if (fields >> key >> kib >> unit && key == "MemAvailable:" &&
            unit == "kB" && kib >= 0 &&
            kib <= std::numeric_limits<std::int64_t>::max() / 1024) {
            available = kib * 1024;
            break;
        }
    }
    std::ifstream membership(membership_path);
    while (std::getline(membership, line)) {
        if (line.rfind("0::/", 0) != 0) continue;
        const auto relative = std::filesystem::path(line.substr(3))
                                  .lexically_normal()
                                  .relative_path();
        const auto root = cgroup_root.lexically_normal();
        auto group = root / relative;
        // Each ancestor can set an allocation limit even when the task's
        // own cgroup reports "max".
        for (;;) {
            std::ifstream maximum(group / "memory.max");
            std::ifstream current(group / "memory.current");
            std::int64_t limit = 0, used = 0;
            if (maximum >> limit && current >> used && limit >= 0 && used >= 0)
                restrictAvailableMemory(available,
                                        used >= limit ? 0 : limit - used);
            if (group == root) break;
            const auto parent = group.parent_path();
            if (parent == group) break;
            group = parent;
        }
        break;
    }
    return available;
}

}  // namespace memory_budget_detail

/// Node headroom restricted by every visible cgroup v2 ancestor. Null means
/// unknown; zero means the allocation has exhausted a measured limit.
inline AvailableMemory availableHostBudget()
{
    return memory_budget_detail::readAvailableMemory("/proc/meminfo", "/proc/self/cgroup",
                                       "/sys/fs/cgroup");
}

/// Compatibility query: zero represents unknown or exhausted availability.
/// Allocation decisions use availableHostBudget to distinguish the two.
inline std::int64_t availableHostBytes()
{
    return availableHostBudget().value_or(0);
}

constexpr bool fitsRankShare(std::int64_t needed, AvailableMemory available,
                             int node_ranks) noexcept
{
    return !available || needed <= *available / std::max(1, node_ranks);
}

/// True when needed bytes fit this rank's share of available bytes split
/// evenly over the ranks of the node. Unknown availability (zero) fits.
constexpr bool fitsRankShare(std::int64_t needed, std::int64_t available,
                             int node_ranks) noexcept
{
    return available <= 0 || needed <= available / std::max(1, node_ranks);
}

/// Throws std::runtime_error naming what, the bytes it needs per rank and
/// this rank's share when needed does not fit fitsRankShare.
inline void requireRankShare(const char* what, std::int64_t needed,
                             AvailableMemory available, int node_ranks)
{
    if (fitsRankShare(needed, available, node_ranks)) return;
    const auto gib = [](std::int64_t bytes) {
        char text[32];
        std::snprintf(text, sizeof text, "%.1f GiB",
                      static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
        return std::string(text);
    };
    throw std::runtime_error(
        std::string(what) + " needs " + gib(needed) + " per rank; " +
        gib(*available / std::max(1, node_ranks)) + " is available per rank (" +
        gib(*available) + " on the node over " + std::to_string(node_ranks) +
        " ranks). Run on more nodes or with fewer ranks per node.");
}

inline void requireRankShare(const char* what, std::int64_t needed,
                             std::int64_t available, int node_ranks)
{
    requireRankShare(what, needed,
                     available > 0 ? AvailableMemory{available} : std::nullopt,
                     node_ranks);
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_MEMORY_BUDGET_H_
