// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_OIEORACLECONSENSUS_H_
#define GPR_NEB_OIEORACLECONSENSUS_H_

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/potentials/OracleBatch.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

namespace gpr {
namespace neb {
namespace detail {

struct OieOracleConsensus {
    int image_index = -1;
    bool from_rejected = false;
    Eigen::VectorXd positions;
    int selection_arm = 0;
    bool requires_force_quality = false;

    [[nodiscard]] bool has_oracle() const noexcept
    {
        return image_index >= 0;
    }
};

inline const std::function<void()>*& activeOracleNoiseSyncSlot() noexcept
{
    thread_local const std::function<void()>* slot = nullptr;
    return slot;
}

class ScopedOracleNoiseSync {
public:
    explicit ScopedOracleNoiseSync(const std::function<void()>& hook) noexcept
        : previous_(activeOracleNoiseSyncSlot())
    {
        if (hook) activeOracleNoiseSyncSlot() = &hook;
    }

    ~ScopedOracleNoiseSync() noexcept
    {
        activeOracleNoiseSyncSlot() = previous_;
    }

    ScopedOracleNoiseSync(const ScopedOracleNoiseSync&) = delete;
    ScopedOracleNoiseSync& operator=(const ScopedOracleNoiseSync&) = delete;

private:
    const std::function<void()>* previous_ = nullptr;
};

inline void invokeActiveOracleNoiseSync()
{
    const std::function<void()>* hook = activeOracleNoiseSyncSlot();
    if (hook && *hook) (*hook)();
}

struct OwnedImageState {
    std::vector<char> valid;
    std::vector<double> energy;
    Eigen::MatrixXd gradient;

    [[nodiscard]] bool complete(Eigen::Index count) const
    {
        return count > 0 && valid.size() == static_cast<std::size_t>(count) &&
               std::all_of(valid.begin(), valid.end(),
                           [](char flag) { return flag != 0; });
    }
};

inline int ownerRankForImage(int image_index, int nprocs)
{
    if (nprocs <= 1 || image_index < 0) return 0;
    return image_index % nprocs;
}

inline double allreduceFinitePositiveMaximum(double local_value) noexcept
{
    double consensus =
        std::isfinite(local_value) && local_value > 0.0 ? local_value : 0.0;
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        int mpi_down = 0;
        MPI_Finalized(&mpi_down);
        if (!mpi_down) {
            double global = 0.0;
            MPI_Allreduce(&consensus, &global, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD);
            consensus = global;
        }
    }
#endif
    return consensus > 0.0 ? consensus
                           : std::numeric_limits<double>::quiet_NaN();
}

inline OwnedImageState allreduceOwnedImageState(
    const OwnedImageState& local_state)
{
    const Eigen::Index n_images =
        static_cast<Eigen::Index>(local_state.valid.size());
    if (static_cast<Eigen::Index>(local_state.energy.size()) != n_images ||
        local_state.gradient.rows() != n_images) {
        throw std::invalid_argument(
            "owned image state has inconsistent image dimensions");
    }

    OwnedImageState consensus = local_state;

#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (!mpi_up) return consensus;

    int nprocs = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (nprocs <= 1) return consensus;

    const int n = static_cast<int>(n_images);
    std::vector<int> valid_local(static_cast<std::size_t>(n), 0);
    std::vector<int> valid_global(static_cast<std::size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        valid_local[static_cast<std::size_t>(i)] =
            local_state.valid[static_cast<std::size_t>(i)] != 0 ? 1 : 0;
    }
    MPI_Allreduce(valid_local.data(), valid_global.data(), n, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
    consensus.valid.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        consensus.valid[static_cast<std::size_t>(i)] =
            valid_global[static_cast<std::size_t>(i)] != 0 ? 1 : 0;
    }

    pot::allreduceOwnedOracleValues(consensus.energy, consensus.gradient,
                                    pot::OracleBatchLayout::world());
#endif

    return consensus;
}

/// Measure each position column on its owner rank and share all valid
/// results. The owner map is pot::OracleBatchLayout's; a rank's columns go
/// through @p batch_oracle in one call when one is given, column by column
/// through @p oracle otherwise. Invalid results and provider exceptions
/// participate in the same collective: a column whose value is not finite
/// is invalid, and an exception leaves every column of its call invalid.
template <typename Oracle, typename BatchOracle>
OwnedImageState evaluateOwnedOraclePositions(
    const Eigen::MatrixXd& positions, const Oracle& oracle,
    const BatchOracle* batch_oracle, Eigen::Index batch_chunk,
    const std::pair<double, Eigen::VectorXd>* measured_center = nullptr)
{
    const Eigen::Index count = positions.cols();
    const Eigen::Index dimension = positions.rows();
    OwnedImageState local;
    local.valid.assign(count, 0);
    local.energy.assign(count, 0.0);
    local.gradient = Eigen::MatrixXd::Zero(count, dimension);
    const auto keep = [&](Eigen::Index i, double energy,
                          const Eigen::VectorXd& gradient) {
        if (std::isfinite(energy) && gradient.size() == dimension &&
            gradient.allFinite()) {
            local.valid[static_cast<std::size_t>(i)] = 1;
            local.energy[static_cast<std::size_t>(i)] = energy;
            local.gradient.row(i) = gradient.transpose();
        }
    };
    const pot::OracleBatchLayout layout =
        pot::OracleBatchLayout::world(batch_chunk);
    // Column zero keeps its original owner and participates in the same
    // bitwise union as the measured displacement rows.
    if (measured_center != nullptr && count > 0 && layout.rank == 0)
        keep(0, measured_center->first, measured_center->second);
    const bool batched = batch_oracle != nullptr && *batch_oracle;
    for (const auto& group: pot::ownedOracleGroups(count, layout)) {
        std::vector<Eigen::Index> pending;
        pending.reserve(group.size());
        for (const Eigen::Index i: group)
            if (!local.valid[static_cast<std::size_t>(i)]) pending.push_back(i);
        if (pending.empty()) continue;
        if (batched) {
            try {
                std::vector<Eigen::VectorXd> owned;
                owned.reserve(pending.size());
                for (const Eigen::Index i: pending)
                    owned.push_back(positions.col(i));
                const auto rows = (*batch_oracle)(owned);
                if (rows.size() == pending.size()) {
                    for (std::size_t k = 0; k < pending.size(); ++k)
                        keep(pending[k], rows[k].first, rows[k].second);
                }
            } catch (...) {
            }
            continue;
        }
        for (const Eigen::Index i: pending) {
            try {
                const auto [energy, gradient] = oracle(positions.col(i));
                keep(i, energy, gradient);
            } catch (...) {
            }
        }
    }
    OwnedImageState consensus = allreduceOwnedImageState(local);
    invokeActiveOracleNoiseSync();
    return consensus;
}

template <typename Oracle>
OwnedImageState evaluateOwnedOraclePositions(const Eigen::MatrixXd& positions,
                                             const Oracle& oracle)
{
    using BatchOracle =
        std::function<std::vector<std::pair<double, Eigen::VectorXd>>(
            const std::vector<Eigen::VectorXd>&)>;
    return evaluateOwnedOraclePositions<Oracle, BatchOracle>(positions, oracle,
                                                             nullptr, 0);
}

// Directions and trial positions must describe the same geometry on every
// rank. Only their owners call the provider.
template <typename Dense>
Dense broadcastRootArray(Dense consensus, int root_rank = 0)
{
    (void)root_rank;
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (!mpi_up) return consensus;

    int nprocs = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (nprocs <= 1) return consensus;
    if (root_rank < 0 || root_rank >= nprocs) root_rank = 0;

    std::int64_t shape[2] = {consensus.rows(), consensus.cols()};
    MPI_Bcast(shape, 2, MPI_INT64_T, root_rank, MPI_COMM_WORLD);
    consensus.resize(shape[0], shape[1]);
    for (Eigen::Index offset = 0; offset < consensus.size();) {
        const int count = static_cast<int>(std::min<Eigen::Index>(
            consensus.size() - offset, std::numeric_limits<int>::max()));
        MPI_Bcast(consensus.data() + offset, count, MPI_DOUBLE, root_rank,
                  MPI_COMM_WORLD);
        offset += count;
    }
#endif
    return consensus;
}

inline Eigen::VectorXd broadcastRootVector(const Eigen::VectorXd& local_vector,
                                           int root_rank = 0)
{
    return broadcastRootArray(local_vector, root_rank);
}

inline OieOracleConsensus broadcastOieOracleConsensus(
    int local_image_index, bool local_from_rejected,
    const Eigen::VectorXd& local_positions, int root_rank = 0,
    int local_selection_arm = 0, bool local_requires_force_quality = false)
{
    (void)root_rank;
    OieOracleConsensus consensus{
        local_image_index,
        local_image_index >= 0 && local_from_rejected,
        local_image_index >= 0 ? local_positions : Eigen::VectorXd{},
        local_image_index >= 0 ? local_selection_arm : 0,
        local_image_index >= 0 && local_requires_force_quality,
    };

#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (!mpi_up) return consensus;

    int nprocs = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (nprocs <= 1) return consensus;
    if (root_rank < 0 || root_rank >= nprocs) root_rank = 0;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int meta[5] = {-1, 0, 0, 0, 0};
    if (rank == root_rank) {
        meta[0] = local_image_index;
        meta[1] = local_image_index >= 0 && local_from_rejected ? 1 : 0;
        meta[2] = local_image_index >= 0
                      ? static_cast<int>(local_positions.size())
                      : 0;
        meta[3] = local_image_index >= 0 ? local_selection_arm : 0;
        meta[4] =
            local_image_index >= 0 && local_requires_force_quality ? 1 : 0;
    }
    MPI_Bcast(meta, 5, MPI_INT, root_rank, MPI_COMM_WORLD);

    consensus.image_index = meta[0];
    consensus.from_rejected = meta[0] >= 0 && meta[1] != 0;
    const int dim = meta[0] >= 0 ? meta[2] : 0;
    consensus.selection_arm = meta[0] >= 0 ? meta[3] : 0;
    consensus.requires_force_quality = meta[0] >= 0 && meta[4] != 0;
    consensus.positions.resize(dim);
    if (rank == root_rank && dim > 0) {
        consensus.positions = local_positions;
    }
    if (dim > 0) {
        MPI_Bcast(consensus.positions.data(), dim, MPI_DOUBLE, root_rank,
                  MPI_COMM_WORLD);
    }
#endif

    return consensus;
}

inline void broadcastEndpointAssignmentState(
    Eigen::VectorXd& positions, std::vector<int>& atomic_numbers,
    std::vector<uint64_t>& atom_ids, std::vector<char>& moving_atoms,
    bool* forces_follow_positions = nullptr, int root_rank = 0)
{
    (void)positions;
    (void)atomic_numbers;
    (void)atom_ids;
    (void)moving_atoms;
    (void)forces_follow_positions;
    (void)root_rank;

#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (!mpi_up) return;

    int nprocs = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (nprocs <= 1) return;
    if (root_rank < 0 || root_rank >= nprocs) root_rank = 0;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    std::array<int, 5> sizes = {0, 0, 0, 0, 1};
    if (rank == root_rank) {
        sizes = {
            static_cast<int>(positions.size()),
            static_cast<int>(atomic_numbers.size()),
            static_cast<int>(atom_ids.size()),
            static_cast<int>(moving_atoms.size()),
            (forces_follow_positions != nullptr && *forces_follow_positions)
                ? 1
                : 0,
        };
    }
    MPI_Bcast(sizes.data(), static_cast<int>(sizes.size()), MPI_INT, root_rank,
              MPI_COMM_WORLD);

    positions.resize(sizes[0]);
    atomic_numbers.resize(static_cast<std::size_t>(sizes[1]));
    atom_ids.resize(static_cast<std::size_t>(sizes[2]));
    moving_atoms.resize(static_cast<std::size_t>(sizes[3]));
    if (forces_follow_positions != nullptr)
        *forces_follow_positions = (sizes[4] != 0);

    if (sizes[0] > 0)
        MPI_Bcast(positions.data(), sizes[0], MPI_DOUBLE, root_rank,
                  MPI_COMM_WORLD);
    if (sizes[1] > 0)
        MPI_Bcast(atomic_numbers.data(), sizes[1], MPI_INT, root_rank,
                  MPI_COMM_WORLD);
    if (sizes[2] > 0)
        MPI_Bcast(atom_ids.data(), sizes[2], MPI_UINT64_T, root_rank,
                  MPI_COMM_WORLD);
    if (sizes[3] > 0)
        MPI_Bcast(moving_atoms.data(), sizes[3], MPI_CHAR, root_rank,
                  MPI_COMM_WORLD);
#endif
}

}  // namespace detail
}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_OIEORACLECONSENSUS_H_
