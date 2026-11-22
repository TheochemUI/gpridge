// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Robust training rows: a Student-t observation model per configuration,
// fitted as a Gaussian scale mixture by EM (Kuss 2006; Tipping & Lawrence
// 2005). Each configuration i contributes d_i channels (energy and
// gradient). With y_i | f, lambda_i ~ N(f_i, Sigma / lambda_i) and
// lambda_i ~ Gamma(nu/2, nu/2), the E-step gives
//
//     w_i = E[lambda_i | y] = (nu + d_i) / (nu + z_i^2),
//
// where z_i^2 is the squared Mahalanobis norm of the configuration's
// leave-one-geometry-out residual under its predictive covariance, and the
// M-step is the Gaussian model with the configuration's noise scaled by
// 1 / w_i, i.e. extra noise sigma2 (z_i^2 - d_i) / (nu + d_i) on every
// channel, floored at zero. Derivation: scripts/derive_robust_row_weights.py;
// proofs/lean/GprOptim/RobustRowWeight.lean. A row the model cannot
// explain (an oracle wall or hole, a clashing interpolation seed) is
// downweighted by its own misfit; no threshold is involved.
//
// For a Gaussian model with training covariance K and weights alpha =
// K^-1 y, the leave-one-geometry-out residual of the rows B of geometry i
// is r_B = (K^-1)_BB^-1 alpha_B with covariance (K^-1)_BB^-1, so
// z_i^2 = alpha_B^T (K^-1)_BB^-1 alpha_B (Sundararajan & Keerthi 2001,
// block form).
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "../GaussianProcessRegression.h"
#include "../PhaseTimers.h"

namespace gpr {

bool GaussianProcessRegression::updateRobustRowWeights(
    const Observation& full_observation)
{
    if (!(robust_nu_ > 0.0) || !lik_gaussian) return false;
    const Eigen::Index n_geom = full_observation.R.rows();
    const Eigen::Index dim = full_observation.R.cols();
    if (n_geom == 0 || R_matrix.rows() == 0 || R_matrix.cols() != dim + 1 ||
        energy_and_gradient.size() != R_matrix.rows())
        return false;
    const Eigen::Index n = R_matrix.rows();
    // The training covariance in the assembled row order, with the
    // likelihood noise (the current extra noise included), the constant
    // block, and the jitter the conditioning uses.
    EigenMatrix K;
    evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K,
                                     /*serial_per_rank=*/true,
                                     /*include_constant=*/true);
    if (K.rows() != n || K.cols() != n || !K.allFinite()) return false;
    if (jitter_sigma2 > 0.0) K.diagonal().array() += jitter_sigma2;
    applyKernelNugget(K, n);
    Eigen::LLT<EigenMatrix> llt(K);
    if (llt.info() != Eigen::Success) return false;
    const EigenMatrix& L_dense = llt.matrixLLT();
    const Eigen::VectorXd alpha = llt.solve(energy_and_gradient);
    if (!alpha.allFinite()) return false;

    const double sigma2 = lik_gaussian->getSigma2();
    Eigen::VectorXd z2 = Eigen::VectorXd::Zero(n_geom);
    Eigen::VectorXd extra = Eigen::VectorXd::Zero(n_geom);
    Eigen::VectorXd channels = Eigen::VectorXd::Zero(n_geom);
    std::vector<Eigen::Index> rows;
    for (Eigen::Index g = 0; g < n_geom; ++g) {
        rows.clear();
        for (Eigen::Index i = 0; i < n; ++i) {
            if ((R_matrix.row(i).head(dim).array() ==
                 full_observation.R.row(g).array())
                    .all())
                rows.push_back(i);
        }
        const Eigen::Index d = static_cast<Eigen::Index>(rows.size());
        if (d == 0) continue;
        channels(g) = static_cast<double>(d);
        // Z = L^-1 E_B, so (K^-1)_BB = Z^T Z.
        EigenMatrix E = EigenMatrix::Zero(n, d);
        Eigen::VectorXd alpha_B(d);
        for (Eigen::Index k = 0; k < d; ++k) {
            E(rows[static_cast<std::size_t>(k)], k) = 1.0;
            alpha_B(k) = alpha(rows[static_cast<std::size_t>(k)]);
        }
        const EigenMatrix Z =
            L_dense.template triangularView<Eigen::Lower>().solve(E);
        const EigenMatrix Kinv_BB = Z.transpose() * Z;
        Eigen::LLT<EigenMatrix> block(Kinv_BB);
        if (block.info() != Eigen::Success) continue;
        const double norm = alpha_B.dot(block.solve(alpha_B));
        if (!std::isfinite(norm) || norm < 0.0) continue;
        z2(g) = norm;
        extra(g) = std::max(0.0, sigma2 * (norm - static_cast<double>(d)) /
                                     (robust_nu_ + static_cast<double>(d)));
    }
    const Eigen::VectorXd& previous = lik_gaussian->geometryExtraNoise();
    const bool changed = previous.size() != n_geom ||
                         (previous - extra).cwiseAbs().maxCoeff() >
                             std::numeric_limits<double>::epsilon() *
                                 (1.0 + extra.cwiseAbs().maxCoeff());
    robust_z2_ = z2;
    robust_extra_ = extra;
    lik_gaussian->setGeometryExtraNoise(full_observation.R, extra);
    if (changed) invalidateEvidencePosteriorVersion();
    if (report_level >= 1) {
        Eigen::Index downweighted = 0;
        for (Eigen::Index g = 0; g < n_geom; ++g)
            if (extra(g) > 0.0) ++downweighted;
        Eigen::Index worst = 0;
        z2.maxCoeff(&worst);
        log_man << "Robust rows: nu=" << robust_nu_ << ", " << downweighted
                << "/" << n_geom
                << " configurations above their expected "
                   "leave-one-geometry-out misfit; worst z2="
                << z2(worst) << " over " << channels(worst)
                << " channels (weight "
                << (robust_nu_ + channels(worst)) / (robust_nu_ + z2(worst))
                << ", extra noise " << extra(worst) << ")\n";
    }
    return changed;
}

}  // namespace gpr
