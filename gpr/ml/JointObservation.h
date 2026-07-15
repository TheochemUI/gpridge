// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_JOINTOBSERVATION_H_
#define GPR_ML_JOINTOBSERVATION_H_

#include <stdexcept>
#include <string>

#include "../../structures/Structures.h"

namespace gpr {
namespace detail {

inline void requireJointTrainingObservation(const Observation& observation,
                                            const char* context,
                                            bool allow_empty = false)
{
    const bool empty = observation.R.size() == 0 && observation.E.size() == 0 &&
                       observation.G.size() == 0;
    if (empty && allow_empty) return;

    const bool complete_shape =
        observation.R.rows() > 0 && observation.R.cols() > 0 &&
        observation.E.size() == observation.R.rows() &&
        (observation.E.rows() == 1 || observation.E.cols() == 1) &&
        observation.G.rows() == observation.R.rows() &&
        observation.G.cols() == observation.R.cols();
    if (!complete_shape) {
        throw std::invalid_argument(
            std::string(context) +
            " requires joint R(n,D), E(n), G(n,D) training observations");
    }
    if (!observation.R.allFinite() || !observation.E.allFinite() ||
        !observation.G.allFinite()) {
        throw std::invalid_argument(std::string(context) +
                                    " requires finite joint observations");
    }
}

}  // namespace detail
}  // namespace gpr

#endif  // GPR_ML_JOINTOBSERVATION_H_
