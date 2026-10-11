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
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace gpr {
namespace linalg {

/// Bytes the calling process can still claim: MemAvailable of the node,
/// lowered to the headroom of its cgroup (v2 memory.max - memory.current)
/// when a limit is set. Zero when neither can be read.
inline std::int64_t availableHostBytes() noexcept
{
    std::int64_t available = 0;
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string key;
        std::int64_t kib = 0;
        std::string unit;
        while (meminfo >> key >> kib >> unit)
            if (key == "MemAvailable:") {
                available = kib * 1024;
                break;
            }
    }
    std::ifstream cgroup_line("/proc/self/cgroup");
    std::string line;
    while (std::getline(cgroup_line, line)) {
        if (line.rfind("0::", 0) != 0) continue;
        const std::string base = "/sys/fs/cgroup" + line.substr(3);
        std::ifstream max_file(base + "/memory.max");
        std::ifstream current_file(base + "/memory.current");
        std::string max_text;
        std::int64_t current = 0;
        if (max_file >> max_text && max_text != "max" &&
            current_file >> current) {
            std::int64_t limit = 0;
            std::istringstream(max_text) >> limit;
            const std::int64_t headroom =
                std::max<std::int64_t>(0, limit - current);
            available =
                available > 0 ? std::min(available, headroom) : headroom;
        }
        break;
    }
    return available;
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
                             std::int64_t available, int node_ranks)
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
        gib(available / std::max(1, node_ranks)) + " is available per rank (" +
        gib(available) + " on the node over " + std::to_string(node_ranks) +
        " ranks). Run on more nodes or with fewer ranks per node.");
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_MEMORY_BUDGET_H_
