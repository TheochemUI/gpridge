// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
#include "MpiThreading.h"
#endif

namespace gpr::linalg {

/// @brief Whether Open MPI finds no launcher that it can join, which makes
/// this process the only rank of its MPI world. Open MPI's launcher sets
/// OMPI_COMM_WORLD_SIZE, and a launcher that speaks PMIx sets PMIX_RANK.
///
/// PMI_RANK is no such sign. Open MPI 5 cannot join a PMI-1 or PMI-2 launch
/// (`srun --mpi=pmi2`), and each of its processes is a world of its own.
inline bool startsAlone() noexcept
{
    return std::getenv("OMPI_COMM_WORLD_SIZE") == nullptr &&
           std::getenv("PMIX_RANK") == nullptr;
}

/// @brief Whether every rank of this run is on one node: the Open MPI
/// launcher's world and node-local sizes agree, a Slurm step spans one node,
/// or the process starts alone. Unknown launches count as several nodes.
inline bool launchedOnOneNode() noexcept
{
    const char* world = std::getenv("OMPI_COMM_WORLD_SIZE");
    const char* local = std::getenv("OMPI_COMM_WORLD_LOCAL_SIZE");
    if (world != nullptr && local != nullptr)
        return std::strcmp(world, local) == 0;
    if (const char* nodes = std::getenv("SLURM_STEP_NUM_NODES"))
        return std::strcmp(nodes, "1") == 0;
    return startsAlone();
}

/// @brief The Open MPI transports (BTL components) that this launch does not
/// need, as a value of OMPI_MCA_btl; nullptr when it may need them all.
///
/// - `ofi` sleeps for one second when MPI_Finalize closes it
///   (mca_btl_ofi_component_close). Ranks on one node exchange messages
///   through the UCX or shared-memory transports.
/// - `sm` creates a segment in /dev/shm when MPI starts. Its module removes
///   the segment only after it has met a peer; otherwise the launcher's
///   daemon does. A process that starts alone has neither, so its segment
///   would stay on the node.
/// - `uct` opens the node's network devices when MPI starts, which takes a
///   few tenths of a second.
///
/// `self` and `tcp` always stay: a process that starts alone sends to
/// itself, and it can still spawn or meet other processes.
inline const char* unneededTransports() noexcept
{
    if (startsAlone()) return "^ofi,sm,uct";
    return launchedOnOneNode() ? "^ofi" : nullptr;
}

/// @brief Hides the unneeded transports from Open MPI for the life of this
/// object. A choice of the caller (OMPI_MCA_btl) stays in force. Afterwards
/// the environment is the caller's again, so a program that this process
/// starts keeps every transport. Other MPI implementations ignore the
/// variable.
class UnneededTransportsHidden {
public:
    UnneededTransportsHidden() noexcept
    {
        const char* transports = unneededTransports();
        hidden_ = transports != nullptr &&
                  std::getenv("OMPI_MCA_btl") == nullptr &&
                  setenv("OMPI_MCA_btl", transports, /*overwrite=*/0) == 0;
    }

    ~UnneededTransportsHidden()
    {
        if (hidden_) unsetenv("OMPI_MCA_btl");
    }

    UnneededTransportsHidden(const UnneededTransportsHidden&) = delete;
    UnneededTransportsHidden& operator=(const UnneededTransportsHidden&) =
        delete;

private:
    bool hidden_ = false;
};

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
/// @brief Starts MPI with the thread support that the backend requires and
/// without the transports that the launch does not need.
/// @return The thread support that MPI provides, which can be lower.
inline int startMpi(int* argc = nullptr, char*** argv = nullptr)
{
    const UnneededTransportsHidden hidden;
    int provided = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(argc, argv, requiredMpiThreadSupport(), &provided) !=
        MPI_SUCCESS)
        throw std::runtime_error("could not initialize MPI");
    return provided;
}
#endif

}  // namespace gpr::linalg
