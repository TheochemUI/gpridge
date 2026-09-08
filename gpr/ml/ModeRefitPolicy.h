// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
// See LICENSE for details.

#ifndef GPR_ML_MODE_REFIT_POLICY_H_
#define GPR_ML_MODE_REFIT_POLICY_H_

#include <Eigen/Core>
#include <vector>

#include "../../structures/Structures.h"

namespace gpr {

/// Selects length scales for a trusted minimum-mode refit. An empty mask
/// requests a full fit; every pair remains present in the covariance.
class ModeRefitPolicy {
public:
    std::vector<bool> select(const Coord&, const AtomsConfiguration&,
                             const FieldMatrixd&, const Eigen::VectorXd&,
                             double, double, double)
    {
        return {};
    }
};

}  // namespace gpr

#endif
