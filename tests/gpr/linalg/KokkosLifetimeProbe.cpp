// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <iostream>
#include <stdexcept>

#include <Kokkos_Core.hpp>

#include "gpr/linalg/Backend.h"

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    const gpr::EigenMatrix covariance = gpr::EigenMatrix::Identity(2, 2);
    gpr::EigenMatrix factor;
    if (!gpr::linalg::cholesky(covariance, factor) ||
        !Kokkos::is_initialized() || Kokkos::is_finalized())
        return 1;
    std::cout << "execution_space=" << Kokkos::DefaultExecutionSpace::name()
              << '\n';
    Kokkos::finalize();
    try {
        (void)gpr::linalg::cholesky(covariance, factor);
    } catch (const std::logic_error&) {
        return 0;
    }
    return 1;
}
