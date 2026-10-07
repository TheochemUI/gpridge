// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#include "gpr/linalg/CompensatedSum.h"
extern "C" double product(const double* a, const double* b, int n, int mode)
{
    return gpr::linalg::evaluateStoredProduct(
        a, b, n, static_cast<gpr::linalg::ProductMode>(mode));
}
