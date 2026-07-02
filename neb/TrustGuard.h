// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_TRUST_GUARD_H_
#define GPR_NEB_TRUST_GUARD_H_

#include <Eigen/Dense>
#include <vector>

#include "NEBPath.h"
#include "gpr/ml/TrustRadius.h"

namespace gpr {
namespace neb {

/**
 * @brief Reject a simultaneous inner-loop NEB step outside the GP trust set.
 *
 * @return First offending image index, or -1 when all intermediate images
 *         remain within the trust threshold.
 */
int rejectUntrustedStep(NEBPath& path,
                        const std::vector<Eigen::VectorXd>& accepted_positions,
                        const gpr::TrustRadius& trust,
                        double trust_threshold);

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_TRUST_GUARD_H_
