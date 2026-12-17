// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// Column-major byte span shared by schemeii::Context::gemm,
// schemeii::Context::run, schemeii::Context::reconstruct and
// gpr_training_product_gemm_v1.
// Not an installed header.

#include <cstddef>
#include <cstdint>
#include <limits>

namespace gpr::linalg::schemeii {

// True when `a * b` fits in int64. A non-positive factor is not a product
// this guard is asked to reject; the caller has already rejected a negative
// dimension.
[[maybe_unused]] static inline bool productFits(std::int64_t a, std::int64_t b)
{
    if (a <= 0 || b <= 0) return true;
    return b <= std::numeric_limits<std::int64_t>::max() / a;
}

// Column-major `rows` by `cols` with leading dimension `ld`. Column j is
// addressed at byte offset j * ld * sizeof(double), and the last column
// holds `rows` doubles, so the span is
// ((cols - 1) * ld + rows) * sizeof(double). The column step is
// ld * sizeof(double). Either product has to fit in ptrdiff_t and in
// size_t. An element index that fits in int64 is not enough: ld = 2^61
// makes the step 2^64 bytes, the step wraps to zero, and a later column
// lands on column 0. The same wrap happens for a single row. Divide the
// pointer limits by sizeof(double) before forming a product.
[[maybe_unused]] static inline bool columnMajorSpanFits(std::int64_t rows,
                                                        std::int64_t cols,
                                                        std::int64_t ld)
{
    if (rows < 0 || cols < 0) return false;
    constexpr std::uint64_t elem = sizeof(double);
    const std::uint64_t ptr_elems =
        static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
        elem;
    const std::uint64_t size_elems =
        std::numeric_limits<std::size_t>::max() / elem;
    const std::uint64_t limit = ptr_elems < size_elems ? ptr_elems : size_elems;
    // No column is stored. A loop over more than one column still forms
    // p + j * ld, so the step itself has to be a pointer offset.
    if (rows == 0 || cols == 0) {
        if (cols <= 1 || ld <= 0) return true;
        return static_cast<std::uint64_t>(ld) <= limit;
    }
    if (static_cast<std::uint64_t>(rows) > limit) return false;
    if (cols == 1) return true;
    if (ld <= 0) return false;
    const std::uint64_t stride = static_cast<std::uint64_t>(ld);
    if (stride > limit) return false;
    const std::uint64_t room = limit - static_cast<std::uint64_t>(rows);
    const std::uint64_t steps = static_cast<std::uint64_t>(cols - 1);
    return stride <= room / steps;
}

}  // namespace gpr::linalg::schemeii
