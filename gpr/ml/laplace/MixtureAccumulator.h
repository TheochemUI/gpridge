// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_LAPLACE_MIXTURE_ACCUMULATOR_H_
#define GPR_ML_LAPLACE_MIXTURE_ACCUMULATOR_H_

#include <Eigen/Dense>
#include <vector>

#include "../../../data_types/EigenHelpers.h"
#include "../../../structures/Structures.h"

namespace gpr {
namespace laplace {

/// Assembles the CCD-mixture predictive mean into an Observation from
/// per-grid-point mu_k values and phi_k log marginals.
///
///   w_final_k = w_grid_k * exp(-(phi_k - phi_min)) / Z
///   E_mix = sum_k w_final_k * mu_E_k
///   G_mix = sum_k w_final_k * mu_G_k
///
/// The phi_min subtraction is for numerical stability (mirrors
/// LaplaceINLA::fit and BayesianModelAveraging). Infinite phi_k signal
/// an invalid grid point (non-PD Hessian, kernel degenerate, etc.) and
/// are dropped from the normalisation.
///
/// Returns false if all grid points are invalid -- caller should fall
/// back to the MAP predictor.
class MixtureAccumulator {
public:
    struct Result {
        bool valid{false};
        Eigen::VectorXd w_final;  // normalised posterior weights (size K)
    };

    /// Accumulate mixture mean into `out` given per-grid predictions.
    /// Preconditions:
    ///   phi.size() == w_grid.size() == mu_E.size() == mu_G.size() == K
    ///   All mu_E[k].size() == N_im and mu_G[k].rows() == N_im.
    [[nodiscard]] static Result accumulate(
        const Eigen::VectorXd& w_grid,
        const std::vector<double>& phi,
        const std::vector<FieldMatrixd>& mu_E,
        const std::vector<FieldMatrixd>& mu_G,
        Observation& out);
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_MIXTURE_ACCUMULATOR_H_
