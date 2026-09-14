// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <stdexcept>

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
#include <mpi.h>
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
        if (!borrowed_) {
            int provided = MPI_THREAD_SINGLE;
            if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED,
                                &provided) != MPI_SUCCESS)
                throw std::runtime_error("could not initialize MPI");
            owns_ = true;
            if (provided < MPI_THREAD_FUNNELED) {
                finalize();
                throw std::runtime_error(
                    "native execution requires funneled MPI thread support");
            }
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
