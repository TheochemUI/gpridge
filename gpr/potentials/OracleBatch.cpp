// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "OracleBatch.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace pot {

namespace {

bool mpiRunning() noexcept
{
#ifdef GPR_HAVE_MPI
    int up = 0;
    MPI_Initialized(&up);
    if (!up) return false;
    int down = 0;
    MPI_Finalized(&down);
    return !down;
#else
    return false;
#endif
}

}  // namespace

OracleBatchComm oracleBatchWorld() noexcept
{
#ifdef GPR_HAVE_MPI
    return MPI_COMM_WORLD;
#else
    return 0;
#endif
}

OracleBatchLayout OracleBatchLayout::world(Eigen::Index chunk, int owner_offset)
{
    OracleBatchLayout layout;
    layout.chunk = chunk < 0 ? 0 : chunk;
    layout.owner_offset = owner_offset;
#ifdef GPR_HAVE_MPI
    if (mpiRunning()) {
        MPI_Comm_rank(layout.comm, &layout.rank);
        MPI_Comm_size(layout.comm, &layout.nprocs);
    }
#endif
    return layout;
}

int oracleBatchOwner(Eigen::Index point, Eigen::Index count,
                     const OracleBatchLayout& layout) noexcept
{
    if (layout.nprocs <= 1 || count <= 1 || point < 0) return 0;
    const Eigen::Index unit = layout.chunk > 0 ? point / layout.chunk : point;
    const long long offset =
        ((layout.owner_offset % layout.nprocs) + layout.nprocs) % layout.nprocs;
    return static_cast<int>((unit + offset) % layout.nprocs);
}

std::vector<std::vector<Eigen::Index>> ownedOracleGroups(
    Eigen::Index count, const OracleBatchLayout& layout)
{
    std::vector<std::vector<Eigen::Index>> groups;
    if (count <= 0) return groups;
    if (layout.chunk <= 0) {
        std::vector<Eigen::Index> owned;
        for (Eigen::Index i = 0; i < count; ++i) {
            if (oracleBatchOwner(i, count, layout) == layout.rank)
                owned.push_back(i);
        }
        if (!owned.empty()) groups.push_back(std::move(owned));
        return groups;
    }
    for (Eigen::Index first = 0; first < count; first += layout.chunk) {
        if (oracleBatchOwner(first, count, layout) != layout.rank) continue;
        const Eigen::Index last = std::min(count, first + layout.chunk);
        std::vector<Eigen::Index> chunk;
        chunk.reserve(static_cast<std::size_t>(last - first));
        for (Eigen::Index i = first; i < last; ++i)
            chunk.push_back(i);
        groups.push_back(std::move(chunk));
    }
    return groups;
}

OracleBatchOutcome agreeOracleBatchStatus(OracleBatchStatus local_status,
                                          const std::string& local_message,
                                          const OracleBatchLayout& layout)
{
    OracleBatchOutcome outcome;
    outcome.status = local_status;
    outcome.message = local_message;
    outcome.owner = local_status == OracleBatchStatus::Ok ? -1 : layout.rank;
#ifdef GPR_HAVE_MPI
    if (layout.nprocs > 1 && mpiRunning()) {
        // One reduction carries both decisions: the highest status and
        // the lowest failing rank (encoded so that MPI_MAX picks the
        // lowest rank among the highest status).
        const int local_code =
            static_cast<int>(local_status) * (layout.nprocs + 1) +
            (local_status == OracleBatchStatus::Ok
                 ? 0
                 : layout.nprocs - layout.rank);
        int code = 0;
        MPI_Allreduce(&local_code, &code, 1, MPI_INT, MPI_MAX, layout.comm);
        outcome.status =
            static_cast<OracleBatchStatus>(code / (layout.nprocs + 1));
        const int tag = code % (layout.nprocs + 1);
        outcome.owner = tag == 0 ? -1 : layout.nprocs - tag;
        if (outcome.status == OracleBatchStatus::Ok) {
            outcome.message.clear();
            return outcome;
        }
        std::string message =
            layout.rank == outcome.owner ? local_message : std::string();
        if (message.size() > 4096) message.resize(4096);
        int length = static_cast<int>(message.size());
        MPI_Bcast(&length, 1, MPI_INT, outcome.owner, layout.comm);
        message.resize(static_cast<std::size_t>(length));
        if (length > 0)
            MPI_Bcast(message.data(), length, MPI_CHAR, outcome.owner,
                      layout.comm);
        outcome.message = std::move(message);
        return outcome;
    }
#endif
    if (outcome.status == OracleBatchStatus::Ok) outcome.message.clear();
    return outcome;
}

void allreduceOwnedOracleValues(std::vector<double>& energies,
                                Eigen::MatrixXd& gradients,
                                const OracleBatchLayout& layout,
                                double* communication_seconds)
{
    if (static_cast<Eigen::Index>(energies.size()) != gradients.rows())
        throw std::invalid_argument(
            "oracle batch: energies and gradient rows differ");
#ifdef GPR_HAVE_MPI
    if (layout.nprocs <= 1 || !mpiRunning()) return;
    const auto start = std::chrono::steady_clock::now();
    static_assert(sizeof(double) == sizeof(std::uint64_t) &&
                  std::numeric_limits<double>::is_iec559);
    const auto gradient_count = static_cast<std::size_t>(gradients.size());
    std::vector<std::uint64_t> bits(energies.size() + gradient_count);
    if (!energies.empty())
        std::memcpy(bits.data(), energies.data(),
                    energies.size() * sizeof(double));
    if (gradient_count > 0)
        std::memcpy(bits.data() + energies.size(), gradients.data(),
                    gradient_count * sizeof(double));
    // Each entry has one owner. Positive zero contributes no set bits, so
    // integer OR preserves the owner's signed zero and subnormal values.
    // Energies and gradients share a collective; no floating sum is needed.
    for (std::size_t offset = 0; offset < bits.size();) {
        const int count = static_cast<int>(std::min(
            bits.size() - offset,
            static_cast<std::size_t>(std::numeric_limits<int>::max())));
        MPI_Allreduce(MPI_IN_PLACE, bits.data() + offset, count, MPI_UINT64_T,
                      MPI_BOR, layout.comm);
        offset += static_cast<std::size_t>(count);
    }
    if (!energies.empty())
        std::memcpy(energies.data(), bits.data(),
                    energies.size() * sizeof(double));
    if (gradient_count > 0)
        std::memcpy(gradients.data(), bits.data() + energies.size(),
                    gradient_count * sizeof(double));
    if (communication_seconds) {
        *communication_seconds += std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - start)
                                      .count();
    }
#else
    (void)layout;
    (void)communication_seconds;
#endif
}

void allreduceOwnedOracleMask(std::vector<char>& accepted,
                              const OracleBatchLayout& layout)
{
#ifdef GPR_HAVE_MPI
    if (layout.nprocs <= 1 || !mpiRunning() || accepted.empty()) return;
    std::vector<unsigned char> bits(accepted.begin(), accepted.end());
    for (std::size_t offset = 0; offset < bits.size();) {
        const int count = static_cast<int>(std::min(
            bits.size() - offset,
            static_cast<std::size_t>(std::numeric_limits<int>::max())));
        MPI_Allreduce(MPI_IN_PLACE, bits.data() + offset, count,
                      MPI_UNSIGNED_CHAR, MPI_BOR, layout.comm);
        offset += static_cast<std::size_t>(count);
    }
    for (std::size_t i = 0; i < bits.size(); ++i)
        accepted[i] = static_cast<char>(bits[i] ? 1 : 0);
#else
    (void)accepted;
    (void)layout;
#endif
}

}  // namespace pot
