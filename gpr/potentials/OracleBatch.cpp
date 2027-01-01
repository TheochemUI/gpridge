// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "OracleBatch.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>

#include "../linalg/MpiCollectives.h"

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
    const std::int64_t ranks = layout.nprocs;
    // Reduce before rotating so both the point index and the offset may
    // span their whole ranges.
    return static_cast<int>(
        (unit % ranks + layout.owner_offset % ranks + ranks) % ranks);
}

std::vector<std::vector<Eigen::Index>> ownedOracleGroups(
    Eigen::Index count, const OracleBatchLayout& layout)
{
    std::vector<std::vector<Eigen::Index>> groups;
    if (count <= 0) return groups;
    const std::int64_t ranks = std::max(1, layout.nprocs);
    if (layout.rank < 0 || layout.rank >= ranks) return groups;
    const Eigen::Index width = std::max<Eigen::Index>(layout.chunk, 1);
    const Eigen::Index units = 1 + (count - 1) / width;
    const auto owner = oracleBatchOwner(0, count, layout);
    const Eigen::Index first = (layout.rank - owner + ranks) % ranks;
    if (first >= units) return groups;
    const Eigen::Index owned = 1 + (units - 1 - first) / ranks;

    // Visit just this rank's units. Form offsets only for valid indices,
    // including a short final chunk.
    if (layout.chunk <= 0) {
        auto& points = groups.emplace_back();
        points.reserve(static_cast<std::size_t>(owned));
        for (Eigen::Index i = 0; i < owned; ++i)
            points.push_back(first + i * ranks);
    } else {
        groups.reserve(static_cast<std::size_t>(owned));
        for (Eigen::Index i = 0; i < owned; ++i) {
            const Eigen::Index start = (first + i * ranks) * width;
            const Eigen::Index length = std::min(width, count - start);
            auto& points =
                groups.emplace_back(static_cast<std::size_t>(length));
            std::iota(points.begin(), points.end(), start);
        }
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
    const gpr::linalg::MpiContext context{layout.rank, layout.nprocs,
                                          layout.comm};
    const auto n = energies.size();
    const auto m = static_cast<std::size_t>(gradients.size());
    // Small image batches share a single collective. For large stencils
    // send each array in place so no rank allocates a second gradient.
    std::array<double, 2048> joined;
    if (n == 0 || m == 0 || n > joined.size() || m > joined.size() - n) {
        gpr::linalg::replicate_owned_values(energies.data(), n, context);
        gpr::linalg::replicate_owned_values(gradients.data(), m, context);
    } else {
        std::copy_n(energies.data(), n, joined.data());
        std::copy_n(gradients.data(), m, joined.data() + n);
        gpr::linalg::replicate_owned_values(joined.data(), n + m, context);
        std::copy_n(joined.data(), n, energies.data());
        std::copy_n(joined.data() + n, m, gradients.data());
    }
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
    gpr::linalg::replicate_owned_bytes(
        std::as_writable_bytes(std::span(accepted)),
        {layout.rank, layout.nprocs, layout.comm});
    for (char& flag: accepted)
        flag = static_cast<char>(flag != 0);
#else
    (void)accepted;
    (void)layout;
#endif
}

}  // namespace pot
