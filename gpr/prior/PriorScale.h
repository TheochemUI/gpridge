// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_PRIOR_PRIOR_SCALE_H_
#define GPR_PRIOR_PRIOR_SCALE_H_

#include <cmath>
#include <stdexcept>
#include <string>

namespace gpr {

// The Student-t, sqrt-t, Gaussian and log-normal densities divide by their
// scale. A non-positive or non-finite scale is an illegal configuration,
// not a density value: returning NaN lets a refit keep the previous length.
inline void requirePositiveFinitePriorParameter(const char* density,
                                                const char* name, double value)
{
    if (std::isfinite(value) && value > 0.0) return;
    throw std::invalid_argument(std::string(density) + " " + name +
                                " must be positive and finite (got " +
                                std::to_string(value) + ")");
}

inline void requireFinitePriorParameter(const char* density, const char* name,
                                        double value)
{
    if (std::isfinite(value)) return;
    throw std::invalid_argument(std::string(density) + " " + name +
                                " must be finite (got " +
                                std::to_string(value) + ")");
}

}  // namespace gpr

#endif  // GPR_PRIOR_PRIOR_SCALE_H_
