// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <cmath>

namespace gpr::linalg {

/// Neumaier summation with explicit product residuals. The two components
/// remain separate across distributed reductions until the final rounding.
struct CompensatedSum {
    double sum = 0.0;
    double corr = 0.0;

    void add(double value)
    {
        const double next = sum + value;
        corr += std::fabs(sum) >= std::fabs(value) ? (sum - next) + value
                                                   : (value - next) + sum;
        sum = next;
    }

    /// TwoProductFMA (Ogita, Rump, Oishi, 2005, Algorithm 3.5).
    /// The residual is exact when no intermediate operation overflows or
    /// underflows.
    void addProduct(double left, double right)
    {
        const double product = left * right;
        add(product);
        add(std::fma(left, right, -product));
    }

    double value() const
    {
        return sum + corr;
    }
};

}  // namespace gpr::linalg
