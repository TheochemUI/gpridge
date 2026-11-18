// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <Kokkos_Core.hpp>
#include <iostream>
#include <stdexcept>

#include "gpr/linalg/KokkosBackend.h"

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    const gpr::EigenMatrix factor = gpr::EigenMatrix::Identity(3, 3);
    const gpr::EigenMatrix rhs = gpr::EigenMatrix::Ones(3, 2);
    gpr::linalg::KokkosWorkspace workspace;
    gpr::linalg::KokkosFactor immutable(factor);
    const gpr::EigenMatrix solution = workspace.solve(factor, rhs);
    if ((solution - rhs).norm() != 0.0 ||
        workspace.transferStats().factor_uploads != 1 ||
        !Kokkos::is_initialized() || Kokkos::is_finalized())
        return 1;
    std::cout << "execution_space=" << Kokkos::DefaultExecutionSpace::name()
              << '\n';

    // The caller finalizes while the workspace still owns retained buffers.
    Kokkos::finalize();
    int rejected = 0;
    const auto rejects = [&](auto operation) {
        try {
            operation();
        } catch (const std::logic_error&) {
            ++rejected;
        }
    };
    rejects([&] { (void)workspace.forward(factor, rhs); });
    rejects([&] { (void)workspace.backward(factor, rhs); });
    rejects([&] { (void)workspace.solve(factor, rhs); });
    rejects([&] { (void)workspace.squaredNorms(factor, rhs); });
    rejects([&] { (void)workspace.inverse(factor); });
    if (rejected != 5) return 1;
    rejects([&] { (void)immutable.forward(rhs); });
    rejects([&] { (void)immutable.backward(rhs); });
    rejects([&] { (void)immutable.solve(rhs); });
    rejects([&] { (void)immutable.squaredNorms(rhs); });
    rejects([&] { (void)immutable.inverse(); });
    workspace.clear();
    workspace.resetTransferStats();
    if (rejected != 10 || workspace.transferStats().factor_uploads != 0)
        return 1;
    std::cout << "finalized_operations_rejected=" << rejected << '\n';
    return 0;
}
