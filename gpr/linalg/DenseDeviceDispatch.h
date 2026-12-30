// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_DENSE_DEVICE_DISPATCH_H_
#define GPR_LINALG_DENSE_DEVICE_DISPATCH_H_

#include <Eigen/Core>

namespace gpr::linalg {

/// @brief Sizes at which a host-resident operation transfers its operands.
/// Decisions depend only on shape, including for a repeated run on another
/// node.
struct DenseDeviceDispatch {
    static constexpr int minProductOrder = 128;
    static constexpr int minFactorOrder = 96;
    static constexpr int minBlockOrder = 64;
    static constexpr int minNarrowOrder = 512;
    static constexpr int minSolveElements = 6144;

    static constexpr bool factor(Eigen::Index order) noexcept
    {
        return order >= minFactorOrder;
    }

    static constexpr bool solve(Eigen::Index order,
                                Eigen::Index columns) noexcept
    {
        if (order < minBlockOrder || columns <= 0) return false;
        // Test the area without overflowing Eigen::Index. At the two
        // established edges the order or width alone covers the transfer.
        return order >= minNarrowOrder || columns >= minBlockOrder ||
               columns > (minSolveElements - 1) / order;
    }
};

}  // namespace gpr::linalg

#endif  // GPR_LINALG_DENSE_DEVICE_DISPATCH_H_
