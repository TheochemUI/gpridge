// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <Eigen/Core>
#include <cmath>
#include <cstdint>

namespace gpr::derivatives {

/// Floating-point operation tallies of CountedReal arithmetic on this thread.
/// Every value-producing operation counts once; comparisons and copies do not.
struct OperationCounts {
    std::uint64_t add = 0;  ///< additions, subtractions and negations
    std::uint64_t mul = 0;
    std::uint64_t div = 0;
    std::uint64_t exp = 0;
    std::uint64_t sqrt = 0;
    std::uint64_t pow = 0;

    [[nodiscard]] std::uint64_t arithmetic() const noexcept
    {
        return add + mul + div;
    }
    [[nodiscard]] std::uint64_t total() const noexcept
    {
        return arithmetic() + exp + sqrt + pow;
    }
};

inline OperationCounts& operationCounts() noexcept
{
    thread_local OperationCounts counts;
    return counts;
}

/// A double whose arithmetic increments operationCounts(). It carries no
/// derivative and rounds each operation as double does; Eigen does not
/// vectorise it, so reductions can associate differently from a double
/// evaluation of the same expression.
class CountedReal {
public:
    CountedReal() = default;
    CountedReal(double value) : value_(value) { }  // NOLINT: implicit by design

    [[nodiscard]] double value() const noexcept
    {
        return value_;
    }

    CountedReal& operator+=(const CountedReal& other)
    {
        ++operationCounts().add;
        value_ += other.value_;
        return *this;
    }
    CountedReal& operator-=(const CountedReal& other)
    {
        ++operationCounts().add;
        value_ -= other.value_;
        return *this;
    }
    CountedReal& operator*=(const CountedReal& other)
    {
        ++operationCounts().mul;
        value_ *= other.value_;
        return *this;
    }
    CountedReal& operator/=(const CountedReal& other)
    {
        ++operationCounts().div;
        value_ /= other.value_;
        return *this;
    }
    friend CountedReal operator+(CountedReal a, const CountedReal& b)
    {
        return a += b;
    }
    friend CountedReal operator-(CountedReal a, const CountedReal& b)
    {
        return a -= b;
    }
    friend CountedReal operator*(CountedReal a, const CountedReal& b)
    {
        return a *= b;
    }
    friend CountedReal operator/(CountedReal a, const CountedReal& b)
    {
        return a /= b;
    }
    friend CountedReal operator-(const CountedReal& a)
    {
        ++operationCounts().add;
        return CountedReal(-a.value_);
    }
    friend CountedReal operator+(const CountedReal& a)
    {
        return a;
    }
    friend bool operator<(const CountedReal& a, const CountedReal& b)
    {
        return a.value_ < b.value_;
    }
    friend bool operator>(const CountedReal& a, const CountedReal& b)
    {
        return a.value_ > b.value_;
    }
    friend bool operator<=(const CountedReal& a, const CountedReal& b)
    {
        return a.value_ <= b.value_;
    }
    friend bool operator>=(const CountedReal& a, const CountedReal& b)
    {
        return a.value_ >= b.value_;
    }
    friend bool operator==(const CountedReal& a, const CountedReal& b)
    {
        return a.value_ == b.value_;
    }
    friend bool operator!=(const CountedReal& a, const CountedReal& b)
    {
        return a.value_ != b.value_;
    }
    friend CountedReal exp(const CountedReal& a)
    {
        ++operationCounts().exp;
        return CountedReal(std::exp(a.value_));
    }
    friend CountedReal sqrt(const CountedReal& a)
    {
        ++operationCounts().sqrt;
        return CountedReal(std::sqrt(a.value_));
    }
    friend CountedReal pow(const CountedReal& a, const CountedReal& b)
    {
        ++operationCounts().pow;
        return CountedReal(std::pow(a.value_, b.value_));
    }
    friend CountedReal abs(const CountedReal& a)
    {
        return CountedReal(std::abs(a.value_));
    }
    friend bool isfinite(const CountedReal& a)
    {
        return std::isfinite(a.value_);
    }

private:
    double value_ = 0.0;
};

inline double plainValue(double x) noexcept
{
    return x;
}

inline double plainValue(const CountedReal& x) noexcept
{
    return x.value();
}

}  // namespace gpr::derivatives

namespace Eigen {

template <>
struct NumTraits<gpr::derivatives::CountedReal> : NumTraits<double> {
    using Real = gpr::derivatives::CountedReal;
    using NonInteger = gpr::derivatives::CountedReal;
    using Nested = gpr::derivatives::CountedReal;
    using Literal = gpr::derivatives::CountedReal;
    enum {
        IsComplex = 0,
        IsInteger = 0,
        IsSigned = 1,
        RequireInitialization = 1,
        ReadCost = 1,
        AddCost = 1,
        MulCost = 1
    };
};

}  // namespace Eigen
