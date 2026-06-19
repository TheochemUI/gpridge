// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_OIEORACLECONSENSUS_H_
#define GPR_NEB_OIEORACLECONSENSUS_H_

#include <Eigen/Dense>
#include <array>
#include <cstdint>
#include <vector>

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

    [[nodiscard]] bool has_oracle() const noexcept { return image_index >= 0; }
};

inline Eigen::VectorXd broadcastRootVector(const Eigen::VectorXd& local_vector,
                                           int root_rank = 0)
{
    (void)root_rank;
    Eigen::VectorXd consensus = local_vector;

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
    int dim = rank == root_rank ? static_cast<int>(local_vector.size()) : 0;
    MPI_Bcast(&dim, 1, MPI_INT, root_rank, MPI_COMM_WORLD);

    consensus.resize(dim);
    if (rank == root_rank && dim > 0) consensus = local_vector;
    if (dim > 0) {
        MPI_Bcast(consensus.data(), dim, MPI_DOUBLE, root_rank,
                  MPI_COMM_WORLD);
    }
#endif

    return consensus;
}

inline OieOracleConsensus broadcastOieOracleConsensus(
    int local_image_index, bool local_from_rejected,
    const Eigen::VectorXd& local_positions, int root_rank = 0)
{
    (void)root_rank;
    OieOracleConsensus consensus{
        local_image_index,
        local_image_index >= 0 && local_from_rejected,
        local_image_index >= 0 ? local_positions : Eigen::VectorXd{},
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

    int meta[3] = {-1, 0, 0};
    if (rank == root_rank) {
        meta[0] = local_image_index;
        meta[1] = local_image_index >= 0 && local_from_rejected ? 1 : 0;
        meta[2] = local_image_index >= 0
                      ? static_cast<int>(local_positions.size())
                      : 0;
    }
    MPI_Bcast(meta, 3, MPI_INT, root_rank, MPI_COMM_WORLD);

    consensus.image_index = meta[0];
    consensus.from_rejected = meta[0] >= 0 && meta[1] != 0;
    const int dim = meta[0] >= 0 ? meta[2] : 0;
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
    int root_rank = 0)
{
    (void)positions;
    (void)atomic_numbers;
    (void)atom_ids;
    (void)moving_atoms;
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

    std::array<int, 4> sizes = {0, 0, 0, 0};
    if (rank == root_rank) {
        sizes = {static_cast<int>(positions.size()),
                 static_cast<int>(atomic_numbers.size()),
                 static_cast<int>(atom_ids.size()),
                 static_cast<int>(moving_atoms.size())};
    }
    MPI_Bcast(sizes.data(), static_cast<int>(sizes.size()), MPI_INT,
              root_rank, MPI_COMM_WORLD);

    positions.resize(sizes[0]);
    atomic_numbers.resize(static_cast<std::size_t>(sizes[1]));
    atom_ids.resize(static_cast<std::size_t>(sizes[2]));
    moving_atoms.resize(static_cast<std::size_t>(sizes[3]));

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
