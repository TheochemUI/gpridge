// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_DISTANCE_DISTANCEBASE_H_
#define GPR_AUXILIARY_DISTANCE_DISTANCEBASE_H_

#include "../../../data_types/Coord.h"
#include "../../../structures/Structures.h"

namespace aux::distance {

/// Opt-in configuration distance. The campaign path keeps calling
/// aux::Distance directly; nothing here is the minimizer cutoff.
class DistanceBase {
public:
    virtual ~DistanceBase() = default;

    /// Pairwise distances between the rows of @p x1 and the rows of @p x2.
    virtual void distance(const gpr::Coord& x1, const gpr::Coord& x2,
                          const gpr::AtomsConfiguration& conf_info,
                          gpr::FieldMatrixd& dist) const = 0;
};

}  // namespace aux::distance

#endif
