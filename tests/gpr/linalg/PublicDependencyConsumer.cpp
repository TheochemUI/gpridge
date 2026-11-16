// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <iostream>
#include <vector>

#include "gpr/linalg/BackendContext.h"
#include "gpr/linalg/LinalgThreads.h"

int main()
{
    using gpr::linalg::LocalExecutor;
    gpr::linalg::configureLinalgThreads(1);
    const LocalExecutor executor(LocalExecutor::parallelAvailable() ? 4 : 1);
    std::vector<int> visits(103);
    executor.forEach(visits.size(),
                     [&](std::size_t index) { ++visits[index]; });
    for (const int count: visits) {
        if (count != 1) {
            std::cerr << "public executor omitted or repeated work\n";
            return 1;
        }
    }

    gpr::linalg::BackendContext backend;
    const gpr::EigenMatrix covariance =
        2.0 * gpr::EigenMatrix::Identity(17, 17);
    gpr::EigenMatrix lower;
    if (!backend.cholesky(covariance, lower)) return 2;
    const gpr::EigenMatrix inverse = backend.cholesky_inverse(lower);
    if ((inverse - 0.5 * gpr::EigenMatrix::Identity(17, 17)).norm() > 1e-12)
        return 3;
    std::cout << "public executor and matrix ownership verified\n";
}
