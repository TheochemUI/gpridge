// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CostModel.h"

#include <cmath>
#include <limits>

#include "Krylov.h"
#include "Preconditioner.h"

namespace gpr::linalg::linop {

double denseObjectiveFlops(Eigen::Index order, Eigen::Index hyperparameters)
{
    const double n = static_cast<double>(order);
    const double factor = n * n * n / 3.0;
    const double inverse = n * n * n + 2.0 * n * n * n;
    const double solves = 4.0 * n * n;
    const double contractions =
        2.0 * n * n * static_cast<double>(hyperparameters);
    return factor + inverse + solves + contractions;
}

double krylovObjectiveFlops(const KrylovObjectiveInputs& in, Eigen::Index rank)
{
    const auto r = static_cast<std::size_t>(rank);
    if (r >= in.residual_trace.size() || !(in.noise_floor > 0.0) ||
        !std::isfinite(in.noise_floor))
        return std::numeric_limits<double>::infinity();
    const double n = static_cast<double>(in.order);
    const double m = static_cast<double>(in.probes);
    const double rr = static_cast<double>(rank);
    // Sum of pivotFlops over the first `rank` pivots.
    const double pivots = rr * in.column_flops + n * rr * (rr + 1.0);
    const double kappa =
        1.0 + std::max(0.0, in.residual_trace[r]) / in.noise_floor;
    const double iterations =
        conjugateGradientIterations(kappa, in.relative_tolerance);
    const double rhs = 1.0 + m;
    const double per_iteration =
        rhs * (in.matvec_flops + 4.0 * n * rr + 2.0 * rr * rr + 12.0 * n);
    const double contractions = static_cast<double>(in.hyperparameters) *
                                (2.0 * n * n * m + 2.0 * n * m);
    const double quadrature = m * iterations * iterations * iterations;
    return pivots + iterations * per_iteration + contractions + quadrature;
}

KrylovPlan planKrylovObjective(const KrylovObjectiveInputs& in)
{
    KrylovPlan best;
    best.flops = std::numeric_limits<double>::infinity();
    const double n = static_cast<double>(in.order);
    for (std::size_t r = 0; r < in.residual_trace.size(); ++r) {
        const auto rank = static_cast<Eigen::Index>(r);
        const double rr = static_cast<double>(rank);
        // Past the operations of a full Cholesky the pivots buy nothing a
        // dense factor would not give exactly.
        if (rr * in.column_flops + n * rr * (rr + 1.0) > n * n * n / 3.0) break;
        const double flops = krylovObjectiveFlops(in, rank);
        if (flops < best.flops) {
            best.flops = flops;
            best.rank = rank;
            best.iterations = conjugateGradientIterations(
                1.0 + std::max(0.0, in.residual_trace[r]) / in.noise_floor,
                in.relative_tolerance);
        }
    }
    return best;
}

}  // namespace gpr::linalg::linop
