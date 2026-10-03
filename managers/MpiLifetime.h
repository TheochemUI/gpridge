// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <stdexcept>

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
        finalize();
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
};

}  // namespace gpr
