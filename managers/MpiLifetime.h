// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
#include <mpi.h>

#include "../gpr/linalg/MpiThreading.h"
#endif

namespace gpr {

/// One process owns shared status output, including a serial executable
/// launched through an MPI or Slurm launcher. A live MPI world supplies the
/// rank; launcher metadata supplies it when the executable does not link MPI.
inline bool isReportingProcess() noexcept
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized && !finalized) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank == 0;
    }
#endif
    const char* rank_variables[] = {"OMPI_COMM_WORLD_RANK", "PMIX_RANK",
                                     "PMI_RANK", "SLURM_PROCID"};
    for (const char* variable: rank_variables) {
        const char* value = std::getenv(variable);
        if (value == nullptr || *value == '\0') continue;
        const char* end = value + std::strlen(value);
        unsigned long rank = 0;
        const auto parsed = std::from_chars(value, end, rank);
        if (parsed.ec == std::errc{} && parsed.ptr == end) return rank == 0;
    }
    return true;
}

/// Whether the launcher placed every rank of this run on one node: the
/// Open MPI launcher's world and node-local sizes agree, a Slurm step spans
/// one node, or no launcher started the process (a singleton). Unknown
/// launches count as several nodes.
inline bool launchedOnOneNode() noexcept
{
    const char* world = std::getenv("OMPI_COMM_WORLD_SIZE");
    const char* local = std::getenv("OMPI_COMM_WORLD_LOCAL_SIZE");
    if (world != nullptr && local != nullptr)
        return std::strcmp(world, local) == 0;
    if (const char* nodes = std::getenv("SLURM_STEP_NUM_NODES"))
        return std::strcmp(nodes, "1") == 0;
    return world == nullptr && std::getenv("PMIX_RANK") == nullptr &&
           std::getenv("PMI_RANK") == nullptr;
}

/// Open MPI's libfabric BTL sleeps for one second when MPI_Finalize
/// closes it (mca_btl_ofi_component_close), on every rank of every run
/// that opened it. Ranks on one node exchange messages through the UCX or
/// shared-memory transports and never use it, so a single-node launch
/// leaves it out unless the caller chose the BTLs (OMPI_MCA_btl). Other
/// MPI implementations ignore the variable.
inline void excludeLibfabricBtlOnOneNode() noexcept
{
    if (std::getenv("OMPI_MCA_btl") != nullptr || !launchedOnOneNode()) return;
    setenv("OMPI_MCA_btl", "^ofi", /*overwrite=*/0);
}

/// A native entry point finalizes only the MPI world it initializes.
class MpiLifetime {
public:
    MpiLifetime(int& argc, char**& argv)
    {
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (finalized)
            throw std::runtime_error("cannot enter a finalized MPI world");
        int initialized = 0;
        MPI_Initialized(&initialized);
        borrowed_ = initialized != 0;
        int provided = MPI_THREAD_SINGLE;
        if (!borrowed_) {
            excludeLibfabricBtlOnOneNode();
            if (MPI_Init_thread(&argc, &argv,
                                linalg::requiredMpiThreadSupport(),
                                &provided) != MPI_SUCCESS)
                throw std::runtime_error("could not initialize MPI");
            owns_ = true;
        } else if (MPI_Query_thread(&provided) != MPI_SUCCESS) {
            throw std::runtime_error("could not inspect MPI thread support");
        }
        if (provided < linalg::requiredMpiThreadSupport()) {
            finalize();
            throw std::runtime_error(linalg::mpiThreadSupportError());
        }
#else
        (void)argc;
        (void)argv;
#endif
    }

    MpiLifetime(const MpiLifetime&) = delete;
    MpiLifetime& operator=(const MpiLifetime&) = delete;

    ~MpiLifetime()
    {
        // While an exception unwinds the driver, MPI_Finalize would wait for
        // ranks that may sit in another collective. The world stays open and
        // reportFatal ends it once the error is printed.
        if (std::uncaught_exceptions() > unwinding_) {
            if (owns_) ownedWorldPending() = true;
            return;
        }
        finalize();
    }

    /// Set when an owned world was left open by an escaping exception.
    static bool& ownedWorldPending() noexcept
    {
        static bool pending = false;
        return pending;
    }

    void finalize() noexcept
    {
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        if (!owns_) return;
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) MPI_Finalize();
        owns_ = false;
#endif
    }

    [[nodiscard]] bool borrowed() const noexcept
    {
        return borrowed_;
    }

private:
    bool owns_ = false;
    bool borrowed_ = false;
    int unwinding_ = std::uncaught_exceptions();
};

/**
 * Ends a driver after an exception escaped it: prints the message and
 * returns the exit status 1. On more than one rank the job is aborted
 * through MPI_Abort, since the other ranks may wait in a collective the
 * failing rank never reaches; on one rank an MPI world the driver
 * initialized is finalized. This replaces std::terminate, whose abort
 * leaves a core dump and no message on most launchers.
 */
inline int reportFatal(const char* program, const char* what) noexcept
{
    std::fprintf(stderr, "%s: error: %s\n", program, what);
    std::fflush(stderr);
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized && !finalized) {
        int size = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        if (size > 1) MPI_Abort(MPI_COMM_WORLD, 1);
        if (MpiLifetime::ownedWorldPending()) MPI_Finalize();
    }
#endif
    return 1;
}

}  // namespace gpr
