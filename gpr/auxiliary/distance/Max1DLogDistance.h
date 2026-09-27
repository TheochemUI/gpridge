// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_DISTANCE_MAX1DLOGDISTANCE_H_
#define GPR_AUXILIARY_DISTANCE_MAX1DLOGDISTANCE_H_

#include "../Distance.h"
#include "DistanceBase.h"

namespace aux::distance {

/// DistanceMetricType::MAX_1D_LOG. Delegates to aux::Distance::dist_max1Dlog.
class Max1DLogDistance : public DistanceBase {
public:
    void distance(const gpr::Coord& x1, const gpr::Coord& x2,
                  const gpr::AtomsConfiguration& conf_info,
                  gpr::FieldMatrixd& dist) const override
    {
        aux::Distance engine;
        engine.dist_max1Dlog(x1, x2, conf_info, dist);
    }
};

}  // namespace aux::distance

#endif
