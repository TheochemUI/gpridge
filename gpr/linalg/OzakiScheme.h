// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <vector>

namespace gpr::linalg {

// Measured against a binary128 sum of the same products. At 64 terms and at
// 96 terms, for both a spread operand and a cancelling operand, the Scheme I
// absolute error equals the compensated predict contraction. Both errors are
// zero. The default contraction therefore stays CompensatedSum::addProduct.
// A switch would put the slice products on every Cholesky predict and could
// move pipeline_wall_s. No publication board is required.

/// Bit width of one Ozaki Scheme I slice for a product of `length` terms.
/// Two slices of this width have an exact binary64 product, and the sum of
/// `length` such products is exact as well.
int schemeISliceBits(Eigen::Index length);

struct SchemeISlices {
    int bits = 0;
    std::vector<Eigen::VectorXd> slices;
};

/// Split one operand into Scheme I slices. The sum of the slices is the
/// operand. This split does not form the product.
SchemeISlices splitSchemeI(const Eigen::Ref<const Eigen::VectorXd>& values);

/// Sum the exact slice products. The split and this accumulation are separate.
double accumulateSchemeI(const SchemeISlices& left, const SchemeISlices& right);

/// Scheme I product of two equally shaped operands, in the same term order
/// as the compensated predict contraction (column, then row).
template <typename Left, typename Right>
double schemeIProduct(const Eigen::MatrixBase<Left>& left,
                      const Eigen::MatrixBase<Right>& right)
{
    if (left.rows() != right.rows() || left.cols() != right.cols()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    Eigen::VectorXd left_terms(left.size());
    Eigen::VectorXd right_terms(right.size());
    Eigen::Index term = 0;
    for (Eigen::Index column = 0; column < left.cols(); ++column) {
        for (Eigen::Index row = 0; row < left.rows(); ++row, ++term) {
            left_terms(term) = left(row, column);
            right_terms(term) = right(row, column);
        }
    }
    return accumulateSchemeI(splitSchemeI(left_terms), splitSchemeI(right_terms));
}

}  // namespace gpr::linalg
