// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "PortableMath.h"

#include <rgsafemath.h>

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

double erf(double x) noexcept
{
    return rgsafemath_erf_certified(x);
}

double erfc(double x) noexcept
{
    return rgsafemath_erfc_certified(x);
}
}  // namespace gpr::numerics
