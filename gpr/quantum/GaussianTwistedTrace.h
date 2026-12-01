// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once

#include <optional>

#include "GaussianSegments.h"

namespace gpr::quantum::gaussian {
struct TwistedTraceResult {
    std::optional<double> logAbsNormalizedDet;
    // Zero counts arithmetic-unresolved Schur eigenvalues, not physical modes.
    Inertia inertia;
    Eigen::Index dimension{};
    double duration{};
    std::size_t unresolvedSchurEigenvalues{};
    double logPositiveTrace() const;
};

// The mass-weighted fluctuation boundary condition is eta(T) = twist eta(0).
// Positivity certifies a real Gaussian integral, not a stationary mean orbit.
TwistedTraceResult traceDeterminant(const std::vector<Segment> &segments,
                                    const Matrix &twist);
}  // namespace gpr::quantum::gaussian
