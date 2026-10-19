// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#include "PortableMath.h"

extern "C" {
double gpr_core_exp(double);
double gpr_core_log(double);
double gpr_core_lgamma(double);
}

namespace gpr::numerics {
double exp(double x) noexcept
{
    return gpr_core_exp(x);
}
double log(double x) noexcept
{
    return gpr_core_log(x);
}
double lgamma(double x) noexcept
{
    return gpr_core_lgamma(x);
}
}  // namespace gpr::numerics
