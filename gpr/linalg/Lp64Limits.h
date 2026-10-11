// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file Lp64Limits.h
 * @brief Index range of LP64 ScaLAPACK, PBLAS and BLACS on a descriptor.
 *
 * LP64 ScaLAPACK passes every dimension, leading dimension and offset as a
 * 32-bit INTEGER and forms local element offsets such as II + (JJ-1)*LLD in
 * that type. A local array of LLD x LOCc entries is addressable only while
 * LLD * LOCc <= 2^31 - 1; past that the offset wraps and the routine reads
 * or writes outside the array (pdpotf2 faults at n = 100000 on a 2 x 2
 * grid, where each rank holds 50000 x 50000 = 2.5e9 entries).
 *
 * The functions here compute the local extents in 64-bit arithmetic from
 * the descriptor alone. The result is the same on every process of the
 * grid, so a decision taken on it is collective without communication.
 * They do not call ScaLAPACK and need no MPI, so the decision is testable
 * on synthetic descriptors without allocating the arrays.
 */

#ifndef GPR_LINALG_LP64_LIMITS_H_
#define GPR_LINALG_LP64_LIMITS_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>

namespace gpr {
namespace linalg {

/// Largest element offset an LP64 ScaLAPACK routine forms without overflow.
inline constexpr std::int64_t kLp64IndexLimit =
    std::numeric_limits<std::int32_t>::max();

/// Offsets of the ScaLAPACK array descriptor fields (DTYPE_ .. LLD_ - 1).
enum Lp64DescriptorField : int {
    kDescM = 2,
    kDescN = 3,
    kDescMb = 4,
    kDescNb = 5,
    kDescRsrc = 6,
    kDescCsrc = 7,
    kDescLld = 8
};

/**
 * NUMROC in 64-bit arithmetic: the number of the n entries of one
 * dimension, distributed in blocks of nb over nprocs processes starting at
 * process isrc, that process iproc owns. Returns 0 for a non-positive
 * order, block or process count.
 */
constexpr std::int64_t blockCyclicLocalExtent(std::int64_t n, std::int64_t nb,
                                              std::int64_t iproc,
                                              std::int64_t isrc,
                                              std::int64_t nprocs) noexcept
{
    if (n <= 0 || nb <= 0 || nprocs <= 0) return 0;
    const std::int64_t distance = ((iproc - isrc) % nprocs + nprocs) % nprocs;
    const std::int64_t blocks = n / nb;
    std::int64_t extent = (blocks / nprocs) * nb;
    const std::int64_t extra = blocks % nprocs;
    if (distance < extra)
        extent += nb;
    else if (distance == extra)
        extent += n % nb;
    return extent;
}

/**
 * Entries of the largest local array (leading dimension times local
 * columns) any process of an nprow x npcol grid holds for an m x n matrix
 * in mb x nb blocks whose first block sits on process (rsrc, csrc).
 *
 * The source process owns the most rows and the most columns: it receives
 * every complete round of blocks plus the first leftover block. The
 * leading dimension is taken as max(1, local rows) of that process, the
 * convention of every descriptor DistributedState builds; a descriptor
 * whose leading dimension exceeds the largest local row count on some
 * process is outside this bound (see exceedsLp64).
 */
constexpr std::int64_t largestLocalEntries(std::int64_t m, std::int64_t n,
                                           std::int64_t mb, std::int64_t nb,
                                           std::int64_t rsrc, std::int64_t csrc,
                                           std::int64_t nprow,
                                           std::int64_t npcol) noexcept
{
    const std::int64_t rows =
        blockCyclicLocalExtent(m, mb, rsrc, rsrc, nprow);
    const std::int64_t cols =
        blockCyclicLocalExtent(n, nb, csrc, csrc, npcol);
    return std::max<std::int64_t>(1, rows) * cols;
}

/// largestLocalEntries for a ScaLAPACK descriptor on an nprow x npcol grid.
/// The leading dimension field is also taken into account, so a descriptor
/// with a padded leading dimension is measured by the array it describes.
constexpr std::int64_t largestLocalEntries(const int* desc, int nprow,
                                           int npcol) noexcept
{
    const std::int64_t by_layout = largestLocalEntries(
        desc[kDescM], desc[kDescN], desc[kDescMb], desc[kDescNb],
        desc[kDescRsrc], desc[kDescCsrc], nprow, npcol);
    const std::int64_t cols = blockCyclicLocalExtent(
        desc[kDescN], desc[kDescNb], desc[kDescCsrc], desc[kDescCsrc], npcol);
    return std::max(by_layout,
                    static_cast<std::int64_t>(desc[kDescLld]) * cols);
}

/// Limit the routing decision compares against: kLp64IndexLimit, unless a
/// ScopedLp64IndexLimit lowers it so tests reach the routed paths at small
/// orders. The value is the inline copy of the translation unit that
/// decides.
inline std::atomic<std::int64_t>& lp64IndexLimitStore() noexcept
{
    static std::atomic<std::int64_t> limit{kLp64IndexLimit};
    return limit;
}

inline std::int64_t lp64IndexLimit() noexcept
{
    return lp64IndexLimitStore().load(std::memory_order_relaxed);
}

/// Lowers the routing limit for the lifetime of the object (tests only).
class ScopedLp64IndexLimit {
public:
    explicit ScopedLp64IndexLimit(std::int64_t limit) noexcept
        : previous_(lp64IndexLimitStore().exchange(limit))
    {
    }
    ~ScopedLp64IndexLimit()
    {
        lp64IndexLimitStore().store(previous_);
    }
    ScopedLp64IndexLimit(const ScopedLp64IndexLimit&) = delete;
    ScopedLp64IndexLimit& operator=(const ScopedLp64IndexLimit&) = delete;

private:
    std::int64_t previous_;
};

/**
 * True when an LP64 ScaLAPACK routine on this descriptor would form an
 * element offset past 2^31 - 1 on some process of the grid. Every process
 * that passes the same descriptor fields gets the same answer, except
 * where processes pass different leading dimensions; the descriptors
 * DistributedState builds use max(1, local rows), whose largest value is
 * the source process's row count, and give the same answer everywhere.
 */
inline bool exceedsLp64(const int* desc, int nprow, int npcol) noexcept
{
    return largestLocalEntries(desc, nprow, npcol) > lp64IndexLimit();
}

/// True when an element count or workspace size does not fit LP64 INTEGER.
inline bool exceedsLp64(std::int64_t count) noexcept
{
    return count > lp64IndexLimit();
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_LP64_LIMITS_H_
