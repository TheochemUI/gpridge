// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
#pragma once

namespace gpr::detail {

/// Compare matrix shape and entries without a norm or rounding tolerance.
template <typename Lhs, typename Rhs>
inline bool matrixExactlyEqual(const Lhs& lhs, const Rhs& rhs)
{
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols()) return false;
    if (lhs.size() == 0) return true;
    return (lhs.array() == rhs.array()).all();
}

}  // namespace gpr::detail
