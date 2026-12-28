// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>

#include "../gpr/linalg/MpiStart.h"

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
#include <mpi.h>

#include "../gpr/linalg/MpiThreading.h"
#endif

namespace gpr {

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
            provided = linalg::startMpi(&argc, &argv);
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

    /// @brief Return the current world rank or zero outside an active world.
    [[nodiscard]] static int worldRank() noexcept
    {
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        if (initialized && !finalized) {
            int rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            return rank;
        }
#endif
        return 0;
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
        if (!finalized) {
            // Every rank publishes buffered output before a peer can
            // finalize and return a nonzero status to the launcher.
            std::cout.flush();
            std::cerr.flush();
            std::clog.flush();
            std::fflush(stdout);
            std::fflush(stderr);
            MPI_Finalize();
        }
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
