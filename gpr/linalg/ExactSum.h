// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/** @file ExactSum.h
 * @brief Exact binary64 sums, products and additive MPI digits.
 */
#ifndef GPR_LINALG_EXACT_SUM_H_
#define GPR_LINALG_EXACT_SUM_H_

#include <rgsafemath_exact.hpp>

namespace gpr::linalg {

using rgsafemath::ExactAccumulator;
using rgsafemath::ExactSum;
using rgsafemath::ExactTripleSum;

// Both spellings accept triple products across the full exponent range.
template <bool>
using ExactSumStorage = ExactSum;

}  // namespace gpr::linalg

#endif  // GPR_LINALG_EXACT_SUM_H_
