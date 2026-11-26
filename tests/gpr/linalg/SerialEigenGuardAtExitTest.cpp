// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The serial Eigen guard keeps process-lifetime state. A static object whose
// destructor runs late must still be able to take the guard: the object is
// constructed before the first use of the guard, so it is destroyed after any
// guard state that a function-local static would have created later. The
// destructor factors a matrix through the guarded path and fails the process
// with a distinct status when the result is wrong. Nothing here touches the
// guard's storage directly, so the test itself relies on no undefined
// behaviour.

#include <Eigen/Core>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "../../../gpr/linalg/DenseLLTInverse.h"

namespace {
gpr::EigenMatrix fixture()
{
    gpr::EigenMatrix k(3, 3);
    k << 4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0;
    return k;
}

bool solvesCorrectly()
{
    const gpr::EigenMatrix k = fixture();
    gpr::linalg::DenseLLTInverse inverse;
    if (!inverse.factorise(k)) return false;
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(3, 1.0, 3.0);
    const Eigen::VectorXd x = inverse.solve(b);
    return (k * x - b).norm() <= 1e-12 * b.norm();
}

struct LateUser {
    ~LateUser()
    {
        if (!solvesCorrectly()) {
            std::fputs("guarded factorisation failed in a static destructor\n",
                       stderr);
            std::_Exit(3);
        }
        std::fputs("guard usable in a static destructor\n", stdout);
    }
};

// Constructed before main, so before the first use of the guard below.
LateUser late_user;
}  // namespace

int main()
{
    if (!solvesCorrectly()) {
        std::fputs("guarded factorisation failed in main\n", stderr);
        return 2;
    }
    return 0;
}
