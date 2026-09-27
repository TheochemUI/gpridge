// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#include <iostream>
#include <stdexcept>
#include <string>

#include "gpr/linalg/DistributedState.h"
#include "managers/MpiLifetime.h"

int main(int argc, char** argv)
{
    if (argc != 2) return 1;
    const std::string mode = argv[1];
    const bool borrowed = mode.find("borrowed-") == 0;
    const bool native = mode == "native" || mode == "borrowed-native";
    if (!native && mode != "distributed" && mode != "borrowed-distributed")
        return 2;
#ifdef GPR_LINALG_SLATE
    constexpr int required = MPI_THREAD_MULTIPLE;
#else
    constexpr int required = MPI_THREAD_FUNNELED;
#endif
    int provided = MPI_THREAD_SINGLE;
    if (borrowed) {
        if (MPI_Init_thread(&argc, &argv, MPI_THREAD_SINGLE, &provided) !=
            MPI_SUCCESS)
            return 3;
        if (provided >= required) {
            MPI_Finalize();
            return 4;
        }
    }
    bool rejected = false;
    bool adequate = false;
    try {
        if (native) {
            gpr::MpiLifetime lifetime(argc, argv);
            adequate = MPI_Query_thread(&provided) == MPI_SUCCESS &&
                       provided >= required;
        } else {
            gpr::linalg::DistributedState::instance().initialize();
            adequate = MPI_Query_thread(&provided) == MPI_SUCCESS &&
                       provided >= required;
        }
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()) ==
                   gpr::linalg::mpiThreadSupportError();
        if (!rejected) std::cerr << error.what() << '\n';
    }
    if (borrowed) {
        int finalized = 0;
        if (MPI_Finalized(&finalized) != MPI_SUCCESS || finalized) return 5;
        MPI_Finalize();
        return rejected ? 0 : 6;
    }
    return !rejected && adequate ? 0 : 7;
}
