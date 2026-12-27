// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_MPI_COLLECTIVES_H_
#define GPR_LINALG_MPI_COLLECTIVES_H_

#include <algorithm>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "CompensatedSum.h"
#include "ExactSum.h"
#include "MpiContext.h"

namespace gpr::linalg {

/// @brief Combine independent status bits in the fitting communicator.
inline unsigned rank_flags(unsigned flags, const MpiContext& context)
{
    if (context.nprocs == 1) return flags;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (MPI_Allreduce(MPI_IN_PLACE, &flags, 1, MPI_UNSIGNED, MPI_BOR,
                      context.comm) != MPI_SUCCESS)
        throw std::runtime_error("rank flag reduction failed");
    return flags;
#else
    throw std::logic_error("distributed status agreement requires MPI");
#endif
}

/// @brief Report whether any participating rank set the flag.
inline bool any_rank(bool flag, const MpiContext& context)
{
    return rank_flags(static_cast<unsigned>(flag), context) != 0;
}

/// Replicate entries with exactly one owner and positive zero elsewhere.
/// Integer OR preserves the owner's bits, including signed zero, without
/// rounding or a rank-dependent floating-point reduction.
inline void replicate_owned_values(double* data, std::size_t count,
                                   const MpiContext& context)
{
    if (count == 0 || context.nprocs == 1) return;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    constexpr std::size_t panel_size = 131072;
    std::vector<std::uint64_t> bits(std::min(count, panel_size));
    for (std::size_t offset = 0; offset < count; offset += bits.size()) {
        const auto length = std::min(bits.size(), count - offset);
        for (std::size_t i = 0; i < length; ++i)
            bits[i] = std::bit_cast<std::uint64_t>(data[offset + i]);
        MPI_Allreduce(MPI_IN_PLACE, bits.data(), static_cast<int>(length),
                      MPI_UINT64_T, MPI_BOR, context.comm);
        for (std::size_t i = 0; i < length; ++i)
            data[offset + i] = std::bit_cast<double>(bits[i]);
    }
#else
    (void)data;
    throw std::logic_error("distributed replication requires MPI");
#endif
}

/// Replicate a sum with at most one nonzero contributor per entry. Adding
/// positive zeros preserves that contributor's value regardless of the
/// reduction tree. Overlapping contributions require ordered_sum_bcast.
inline void disjoint_sum_bcast(double* data, int count,
                               const MpiContext& context)
{
    if (count <= 0 || context.nprocs == 1) return;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE, MPI_SUM, context.comm);
#else
    (void)data;
    throw std::logic_error("distributed reduction requires MPI");
#endif
}

/// Sum overlapping contributions in rank order and replicate the result.
/// Only the supplied process group participates. Local views enter no MPI.
inline void ordered_sum_bcast(double* data, int count,
                              const MpiContext& context)
{
    if (count <= 0 || context.nprocs == 1) return;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)

    if (count <= 0) return;

    if (context.nprocs == 1) return;

#ifdef GPR_NATIVE_REDUCTIONS
    MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE, MPI_SUM, context.comm);
#else
    std::vector<double> gathered;
    int failed = 0;
    if (context.rank == 0) {
        try {
            const auto ranks = static_cast<std::size_t>(context.nprocs);
            const auto entries = static_cast<std::size_t>(count);
            if (ranks != 0 &&
                entries <= std::numeric_limits<std::size_t>::max() / ranks)
                gathered.resize(entries * ranks);
            else
                failed = 1;
        } catch (...) {
            failed = 1;
        }
    }
    if (MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                      context.comm) != MPI_SUCCESS ||
        failed)
        throw std::runtime_error("ordered reduction exceeds memory");

    MPI_Gather(data, count, MPI_DOUBLE,
               (context.rank == 0) ? gathered.data() : nullptr, count,
               MPI_DOUBLE, 0, context.comm);

    if ((context.rank == 0)) {
        for (int i = 0; i < count; ++i) {
            long double accum = 0.0L;
            for (int rank = 0; rank < context.nprocs; ++rank) {
                accum += static_cast<long double>(
                    gathered[static_cast<size_t>(rank) * count + i]);
            }
            data[i] = static_cast<double>(accum);
        }
    }

    MPI_Bcast(data, count, MPI_DOUBLE, 0, context.comm);
#endif

#else
    (void)data;
    throw std::logic_error("distributed reduction requires MPI");
#endif
}

/// Merge compensated contributions in rank order, retaining the rounding
/// error from adding their main sums in the resulting correction.
inline void compensated_sum_bcast(CompensatedSum* data, int count,
                                  const MpiContext& context)
{
    if (count <= 0 || context.nprocs == 1) return;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int failed = 0;
    std::vector<double> parts;
    std::vector<double> gathered;
    try {
        if (count > std::numeric_limits<int>::max() / 2)
            throw std::length_error("compensated reduction exceeds MPI count");
        parts.resize(2 * static_cast<std::size_t>(count));
        if (context.rank == 0) {
            const auto ranks = static_cast<std::size_t>(context.nprocs);
            if (ranks != 0 &&
                parts.size() <= std::numeric_limits<std::size_t>::max() / ranks)
                gathered.resize(parts.size() * ranks);
            else
                failed = 1;
        }
    } catch (...) {
        failed = 1;
    }
    if (MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                      context.comm) != MPI_SUCCESS ||
        failed)
        throw std::length_error("compensated reduction exceeds memory");
    for (int i = 0; i < count; ++i) {
        parts[i] = data[i].sum;
        parts[count + i] = data[i].corr;
    }
    MPI_Gather(parts.data(), static_cast<int>(parts.size()), MPI_DOUBLE,
               context.rank == 0 ? gathered.data() : nullptr,
               static_cast<int>(parts.size()), MPI_DOUBLE, 0, context.comm);
    if (context.rank == 0) {
        for (int i = 0; i < count; ++i) {
            CompensatedSum combined;
            for (int rank = 0; rank < context.nprocs; ++rank) {
                const std::size_t offset =
                    static_cast<std::size_t>(rank) * parts.size();
                combined.add(gathered[offset + i]);
                combined.add(gathered[offset + count + i]);
            }
            parts[i] = combined.sum;
            parts[count + i] = combined.corr;
        }
    }
    MPI_Bcast(parts.data(), static_cast<int>(parts.size()), MPI_DOUBLE, 0,
              context.comm);
    for (int i = 0; i < count; ++i) {
        data[i].sum = parts[i];
        data[i].corr = parts[count + i];
    }
#else
    (void)data;
    throw std::logic_error("distributed reduction requires MPI");
#endif
}

/// Replace each accumulator by the exact sum over the process group and
/// replicate the result. Digits are integers, so the reduction is
/// associative: the outcome does not depend on the rank count, the reduction
/// tree or the way the addends were split over ranks.
template <int Factors, std::integral Count>
inline void exact_sum_bcast(ExactAccumulator<Factors>* sums, Count count,
                            const MpiContext& context)
{
    if (count <= 0 || context.nprocs == 1) return;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    constexpr int width = ExactAccumulator<Factors>::kReductionWords;
    // A panel of packed words shares cache with the source and destination.
    // Keep the payload bounded in bytes even for triple products. Powers of
    // two divide full Gram tiles without a short final reduction.
    constexpr std::size_t panel_bytes = 256 * 1024;
    constexpr std::size_t limit =
        std::bit_floor(panel_bytes / (sizeof(std::int64_t) * width));
    static_assert(limit > 0 &&
                  limit <= std::numeric_limits<int>::max() / width);
    std::size_t remaining = static_cast<std::size_t>(count);
    const std::size_t capacity = std::min(remaining, limit);
    std::int64_t single[width];
    std::unique_ptr<std::int64_t[]> batch;
    if (capacity > 1)
        batch =
            std::make_unique_for_overwrite<std::int64_t[]>(capacity * width);
    auto* words = capacity == 1 ? single : batch.get();
    while (remaining > 0) {
        const std::size_t length = std::min(remaining, capacity);
        for (std::size_t i = 0; i < length; ++i)
            sums[i].packReduction(words + i * width);
        if (MPI_Allreduce(MPI_IN_PLACE, words, static_cast<int>(length * width),
                          MPI_INT64_T, MPI_SUM, context.comm) != MPI_SUCCESS)
            throw std::runtime_error("exact sum reduction failed");
        for (std::size_t i = 0; i < length; ++i)
            sums[i].assignReduction(words + i * width);
        remaining -= length;
        sums += length;
    }
#else
    (void)sums;
    throw std::logic_error("distributed reduction requires MPI");
#endif
}

}  // namespace gpr::linalg

#endif
