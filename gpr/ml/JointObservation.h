// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

/// Leading energies of a joint observation, in the storage order copied by
/// assembleVectorFromEnergyAndGradient. A joint energy is one row or one
/// column, and the geometry prefix is those leading coefficients.
inline bool energyVectorPrefixEquals(const FieldMatrixd& full,
                                     const FieldMatrixd& prefix)
{
    const Eigen::Index n = prefix.size();
    if (n <= 0 || full.size() < n) return false;
    const bool full_vector = full.rows() == 1 || full.cols() == 1;
    const bool prefix_vector = prefix.rows() == 1 || prefix.cols() == 1;
    if (!full_vector || !prefix_vector) return false;
    for (Eigen::Index i = 0; i < n; ++i)
        if (full.data()[i] != prefix.data()[i]) return false;
    return true;
}

}  // namespace detail
}  // namespace gpr

#endif  // GPR_ML_JOINTOBSERVATION_H_
