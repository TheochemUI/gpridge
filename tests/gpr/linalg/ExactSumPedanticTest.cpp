// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// ExactSum.h is reachable from public headers, so it must compile without a
// diagnostic for a consumer that builds with -Wpedantic -Werror. The target is
// built with those flags; the test body checks the sum.

#include <cstdio>

#include "../../../gpr/linalg/ExactSum.h"

int main()
{
    gpr::linalg::ExactSum sum;
    sum.add(1.0e16);
    sum.add(1.0);
    sum.add(-1.0e16);
    if (sum.value() != 1.0) {
        std::fprintf(stderr, "ExactSum lost the unit term\n");
        return 1;
    }
    return 0;
}
