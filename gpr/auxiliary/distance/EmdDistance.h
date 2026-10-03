// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_DISTANCE_EMDDISTANCE_H_
#define GPR_AUXILIARY_DISTANCE_EMDDISTANCE_H_

#include "../Distance.h"
#include "DistanceBase.h"

namespace aux::distance {

/// DistanceMetricType::EMD. Delegates to aux::Distance::dist_emd.
/// Not a replacement for the EMD calls on the campaign path.
class EmdDistance : public DistanceBase {
public:
    void distance(const gpr::Coord& x1, const gpr::Coord& x2,
                  const gpr::AtomsConfiguration& conf_info,
                  gpr::FieldMatrixd& dist) const override
    {
        aux::Distance engine;
        engine.dist_emd(x1, x2, conf_info, dist);
    }
};

}  // namespace aux::distance

#endif
