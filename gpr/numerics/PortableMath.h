// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_NUMERICS_PORTABLE_MATH_H_
#define GPR_NUMERICS_PORTABLE_MATH_H_

namespace gpr::numerics {
// GP elementary functions have one binary64 rounding across host libraries.
// Explicit names keep the potential calculators on their own math libraries.
double exp(double x) noexcept;
double log(double x) noexcept;
double lgamma(double x) noexcept;
double erf(double x) noexcept;
double erfc(double x) noexcept;
}  // namespace gpr::numerics

#endif
