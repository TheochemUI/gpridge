// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_DERIVATIVES_NESTEDAUTODIFF_H_
#define GPR_DERIVATIVES_NESTEDAUTODIFF_H_

#include <cmath>
#include <unsupported/Eigen/AutoDiff>

namespace gpr::derivatives {

template <typename T>
struct Lift {
    template <typename Value>
    static T from(const Value& value)
    {
        return T(value);
    }
};

/// Nested AutoDiffScalar arithmetic is defined against its own scalar only,
/// so a constant is promoted one level at a time.
template <typename Derivatives>
struct Lift<Eigen::AutoDiffScalar<Derivatives>> {
    using Type = Eigen::AutoDiffScalar<Derivatives>;
    template <typename Value>
    static Type from(const Value& value)
    {
        return Type(Lift<typename Type::Scalar>::from(value));
    }
};

template <typename T, typename Value>
T lift(const Value& value)
{
    return Lift<T>::from(value);
}

inline double nestedAtan2(double y, double x)
{
    return std::atan2(y, x);
}

/// atan2 that keeps the derivative type of its arguments; Eigen's overload
/// returns a dynamically sized derivative that does not nest.
template <typename Derivatives>
Eigen::AutoDiffScalar<Derivatives> nestedAtan2(
    const Eigen::AutoDiffScalar<Derivatives>& y,
    const Eigen::AutoDiffScalar<Derivatives>& x)
{
    using Type = Eigen::AutoDiffScalar<Derivatives>;
    const auto squared = x.value() * x.value() + y.value() * y.value();
    return Type(
        nestedAtan2(y.value(), x.value()),
        (y.derivatives() * x.value() - x.derivatives() * y.value()) / squared);
}

}  // namespace gpr::derivatives

#endif  // GPR_DERIVATIVES_NESTEDAUTODIFF_H_
