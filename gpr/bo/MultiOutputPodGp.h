// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file MultiOutputPodGp.h
 * @brief Single-factorization vector-valued GP with composable continuum-PDE
 * kernels and online marginal-likelihood Bayesian Model Averaging (BMA).
 *
 * When r POD modes (or full continuum displacement snapshots) share the same
 * design matrix P (K x d), kernel K(P, P) + noise*I, and Universal Kriging
 * mean basis H, every mode shares the exact same K x K Cholesky factor and
 * Kriging weight vector w(q) in R^K:
 *   u_hat(q) = sum_k w_k(q) U_k   (with optional POD spectral projection).
 *
 * This cuts multi-mode GP inference from r independent factorizations down to
 * ONE O(K^3) factorization while enabling automatic log-marginal-likelihood
 * model selection / BMA across continuum-PDE kernel families:
 *   - SquaredExponential (analytic),
 *   - Matern52 (finite H^{5/2} Sobolev smoothness, better conditioned),
 *   - RationalQuadratic (multi-scale scale-mixture for rational A(theta)^{-1}
 * f),
 *   - LinearPlusMatern52 (exact 1st-order Taylor drift + Sobolev residual),
 *   - Poly2PlusSE (exact 2nd-order quadratic Taylor + analytic residual),
 *   - SpectralMixture2 (2-component Bochner spectral mixture for oscillatory /
 *     cyclic / Lissajous trajectories),
 *   - AutoBMA (marginal-likelihood Bayes-factor ensemble across the families).
 */

#ifndef GPR_BO_MULTIOUTPUT_POD_GP_H_
#define GPR_BO_MULTIOUTPUT_POD_GP_H_

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/bo/ComposableKernel.h"

namespace gpr {
namespace bo {

enum class ContinuumKernelFamily {
    SquaredExponential = 0,
    Matern52 = 1,
    RationalQuadratic = 2,
    LinearPlusMatern52 = 3,
    Poly2PlusSE = 4,
    Poly2PlusRQ = 5,
    SpectralMixture2 = 6,
    AutoBMA = 7,
};

inline const char* continuumKernelName(ContinuumKernelFamily family) noexcept
{
    switch (family) {
        case ContinuumKernelFamily::SquaredExponential:
            return "se";
        case ContinuumKernelFamily::Matern52:
            return "matern52";
        case ContinuumKernelFamily::RationalQuadratic:
            return "rq";
        case ContinuumKernelFamily::LinearPlusMatern52:
            return "linear+matern52";
        case ContinuumKernelFamily::Poly2PlusSE:
            return "poly2+se";
        case ContinuumKernelFamily::Poly2PlusRQ:
            return "poly2+rq";
        case ContinuumKernelFamily::SpectralMixture2:
            return "spectral_mixture";
        case ContinuumKernelFamily::AutoBMA:
            return "auto_bma";
    }
    return "unknown";
}

/// @brief Diagnostics from one shared-factor multi-output Kriging fit/predict.
struct SharedFactorPrediction {
    Eigen::VectorXd weights;     ///< Kriging combination weights w(q) in R^K
    Eigen::VectorXd mode_means;  ///< Predicted mode means (length r)
    double predictive_variance =
        0.0;  ///< Total predictive variance across modes
    double log_marginal_likelihood = -std::numeric_limits<double>::infinity();
    ContinuumKernelFamily selected_family =
        ContinuumKernelFamily::LinearPlusMatern52;
    double fitted_lengthscale = 1.0;
    double fitted_secondary = 1.0;  ///< alpha (RQ) / poly weight / SM freq
    bool used_affine_basis = false;
};

/// @brief Universal Kriging single-factorization solver for one kernel matrix.
class SharedFactorKriging {
public:
    /// @brief Fit shared covariance K_raw (K x K) across multi-output targets Y
    /// (K x r).
    ///
    /// Returns the summed REML / profile log marginal likelihood across the r
    /// standardized columns of Y (Rasmussen & Williams eq. 2.45 with signal
    /// variance profiled out analytically per column, or shared).
    static bool evaluateAndPredict(const Eigen::MatrixXd& K_raw,
                                   const Eigen::VectorXd& k_star, double k_ss,
                                   const Eigen::MatrixXd& Y_std,
                                   const Eigen::MatrixXd& H_train,
                                   const Eigen::VectorXd& h_star,
                                   double noise_var,
                                   Eigen::VectorXd& weights_out,
                                   double& latent_var_unit_out, double& lml_out)
    {
        const Eigen::Index n = K_raw.rows();
        const Eigen::Index p = H_train.cols();
        const Eigen::Index r = Y_std.cols();
        if (n == 0 || Y_std.rows() != n || k_star.size() != n) return false;

        // Add noise + minimal spectral conditioning nugget.
        Eigen::MatrixXd K = K_raw;
        const double diag_scale = std::max(1e-12, K.diagonal().mean());
        double nugget = std::max(noise_var, 1e-11 * diag_scale);
        Eigen::LLT<Eigen::MatrixXd> llt;
        for (int attempt = 0; attempt < 6; ++attempt) {
            Eigen::MatrixXd K_try = K;
            K_try.diagonal().array() += nugget;
            llt.compute(K_try);
            if (llt.info() == Eigen::Success) break;
            nugget *= 10.0;
        }
        if (llt.info() != Eigen::Success) return false;

        const double log_det_K =
            2.0 * llt.matrixLLT().diagonal().array().log().sum();
        const Eigen::VectorXd Linv_k = llt.matrixL().solve(k_star);
        const Eigen::VectorXd Kinv_k = llt.matrixU().solve(Linv_k);
        const Eigen::MatrixXd Kinv_Y = llt.solve(Y_std);

        double log_det_info = 0.0;
        Eigen::MatrixXd R_Y = Kinv_Y;  // P * Y where P = K^{-1} - K^{-1} H (H^T
                                       // K^{-1} H)^{-1} H^T K^{-1}
        Eigen::VectorXd w = Kinv_k;
        double var_unit = k_ss - Linv_k.squaredNorm();

        if (p > 0) {
            const Eigen::MatrixXd Kinv_H = llt.solve(H_train);
            Eigen::MatrixXd info = H_train.transpose() * Kinv_H;
            info = 0.5 * (info + info.transpose());
            // Small ridge on basis info matrix prevents failure on collinear
            // drags.
            info.diagonal().array() +=
                1e-12 * std::max(1.0, info.diagonal().mean());
            Eigen::LLT<Eigen::MatrixXd> info_llt(info);
            if (info_llt.info() != Eigen::Success) return false;
            log_det_info =
                2.0 * info_llt.matrixLLT().diagonal().array().log().sum();

            const Eigen::MatrixXd Ht_Kinv_Y = H_train.transpose() * Kinv_Y;
            const Eigen::MatrixXd beta = info_llt.solve(Ht_Kinv_Y);
            R_Y.noalias() -= Kinv_H * beta;

            const Eigen::VectorXd delta_h =
                h_star - H_train.transpose() * Kinv_k;
            const Eigen::VectorXd Linv_dh = info_llt.matrixL().solve(delta_h);
            const Eigen::VectorXd gamma = info_llt.matrixU().solve(Linv_dh);
            w.noalias() += Kinv_H * gamma;
            var_unit += Linv_dh.squaredNorm();
        }

        // Profile out per-mode signal variance analytically:
        //   sigma_j^2 = (y_j^T P y_j) / dof,   dof = n - p.
        // Sum of profiled REML log marginal likelihoods across leading modes
        // gives a scale-invariant model comparison score across kernel
        // families.
        const double dof =
            static_cast<double>(std::max<Eigen::Index>(1, n - p));
        const double two_pi_e = 2.0 * std::acos(-1.0) * std::exp(1.0);
        double total_lml = 0.0;
        const Eigen::Index score_modes = std::min<Eigen::Index>(r, 4);
        for (Eigen::Index m = 0; m < score_modes; ++m) {
            const double quad = std::max(1e-15, Y_std.col(m).dot(R_Y.col(m)));
            const double s2_hat = quad / dof;
            total_lml += -0.5 * (dof * std::log(two_pi_e * s2_hat) + log_det_K +
                                 log_det_info);
        }
        if (!std::isfinite(total_lml) || !std::isfinite(var_unit) ||
            !w.allFinite())
            return false;

        weights_out = std::move(w);
        latent_var_unit_out = std::max(0.0, var_unit);
        lml_out = total_lml;
        return true;
    }

    /// @brief Assemble raw Gram matrix K(P, P), cross-covariance k(P, q), and
    /// k(q, q).
    template <CovarianceKernel Kernel>
    static void assemble(const Kernel& kernel, const Eigen::MatrixXd& P,
                         const Eigen::RowVectorXd& q, Eigen::MatrixXd& K,
                         Eigen::VectorXd& k_star, double& k_ss)
    {
        const Eigen::Index n = P.rows();
        K.resize(n, n);
        k_star.resize(n);
        for (Eigen::Index j = 0; j < n; ++j) {
            for (Eigen::Index i = j; i < n; ++i) {
                const double v = kernel.covariance(P.row(i), P.row(j));
                K(i, j) = v;
                K(j, i) = v;
            }
            k_star[j] = kernel.covariance(P.row(j), q);
        }
        k_ss = kernel.covariance(q, q);
    }

    /// @brief Fit hyperparameters on a fast deterministic log-grid + local
    /// golden refinement for one ContinuumKernelFamily, using a single shared
    /// Cholesky per trial.
    static bool fitFamily(ContinuumKernelFamily family,
                          const Eigen::MatrixXd& P, const Eigen::RowVectorXd& q,
                          const Eigen::MatrixXd& Y_std, double noise_var,
                          SharedFactorPrediction& out)
    {
        const Eigen::Index n = P.rows();
        const Eigen::Index d = P.cols();
        if (n < 3 || d == 0 || Y_std.rows() != n || Y_std.cols() == 0) {
            return false;
        }

        // Mean basis: Affine when not rank-deficient and K >= d + 3, else
        // Constant. Note: LinearPlusMatern52 and Poly2PlusSE already encode
        // polynomial trends in the kernel covariance itself, so they use
        // Constant basis (avoiding rank collision between affine basis and
        // linear kernel!).
        const bool kernel_has_poly =
            family == ContinuumKernelFamily::LinearPlusMatern52 ||
            family == ContinuumKernelFamily::Poly2PlusSE ||
            family == ContinuumKernelFamily::Poly2PlusRQ;
        Eigen::MatrixXd H_train;
        Eigen::VectorXd h_star;
        bool use_affine = false;
        if (!kernel_has_poly && n >= d + 3) {
            Eigen::MatrixXd Ha(n, 1 + d);
            Ha.col(0).setOnes();
            Ha.rightCols(d) = P;
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(Ha);
            const auto& sv = svd.singularValues();
            if (sv.size() == 1 + d && sv[d] > 1e-6 * sv[0]) {
                H_train = std::move(Ha);
                h_star.resize(1 + d);
                h_star[0] = 1.0;
                h_star.tail(d) = q.transpose();
                use_affine = true;
            }
        }
        if (!use_affine) {
            H_train = Eigen::MatrixXd::Ones(n, 1);
            h_star = Eigen::VectorXd::Ones(1);
        }

        auto evalCandidate = [&](double ls, double secondary,
                                 Eigen::VectorXd& w, double& var_u,
                                 double& lml) -> bool {
            Eigen::MatrixXd K;
            Eigen::VectorXd ks;
            double kss = 1.0;
            const ScaledEuclideanDistance dist(
                Eigen::VectorXd::Constant(1, ls));
            switch (family) {
                case ContinuumKernelFamily::SquaredExponential: {
                    const auto k =
                        stationaryKernel(dist, SquaredExponential(1.0));
                    assemble(k, P, q, K, ks, kss);
                    break;
                }
                case ContinuumKernelFamily::Matern52: {
                    const auto k = stationaryKernel(dist, Matern52(1.0));
                    assemble(k, P, q, K, ks, kss);
                    break;
                }
                case ContinuumKernelFamily::RationalQuadratic: {
                    const auto k = stationaryKernel(
                        dist, RationalQuadratic(1.0, secondary));
                    assemble(k, P, q, K, ks, kss);
                    break;
                }
                case ContinuumKernelFamily::LinearPlusMatern52: {
                    const auto k =
                        sumKernel(PolynomialKernel(1, secondary, 0.25, 1.0),
                                  stationaryKernel(dist, Matern52(1.0)));
                    assemble(k, P, q, K, ks, kss);
                    break;
                }
                case ContinuumKernelFamily::Poly2PlusSE: {
                    const auto k = sumKernel(
                        PolynomialKernel(2, secondary, 1.0, 1.0),
                        stationaryKernel(dist, SquaredExponential(1.0)));
                    assemble(k, P, q, K, ks, kss);
                    break;
                }
                case ContinuumKernelFamily::Poly2PlusRQ: {
                    const auto k = sumKernel(
                        PolynomialKernel(2, secondary, 1.0, 1.0),
                        stationaryKernel(dist, RationalQuadratic(1.0, 2.0)));
                    assemble(k, P, q, K, ks, kss);
                    break;
                }
                case ContinuumKernelFamily::SpectralMixture2: {
                    // Two Bochner components: low-frequency smooth +
                    // oscillatory at frequency mu = secondary, variance v =
                    // 1/(4 pi^2 ls^2).
                    const double pi = std::acos(-1.0);
                    const double v = 1.0 / (4.0 * pi * pi * ls * ls);
                    std::vector<SpectralMixtureComponent> comps(2);
                    comps[0].weight = 0.6;
                    comps[0].mean = Eigen::VectorXd::Zero(1);
                    comps[0].variance = Eigen::VectorXd::Constant(1, 0.5 * v);
                    comps[1].weight = 0.4;
                    comps[1].mean = Eigen::VectorXd::Constant(1, secondary);
                    comps[1].variance = Eigen::VectorXd::Constant(1, v);
                    const SpectralMixtureKernel k(std::move(comps));
                    assemble(k, P, q, K, ks, kss);
                    break;
                }
                case ContinuumKernelFamily::AutoBMA:
                    return false;
            }
            return evaluateAndPredict(K, ks, kss, Y_std, H_train, h_star,
                                      noise_var, w, var_u, lml);
        };

        // Compact coarse log-grid over lengthscale & secondary hyperparameter.
        static constexpr double kLsGrid[] = {0.25, 0.5, 1.0, 2.0,
                                             4.0,  8.0, 16.0};
        std::vector<double> sec_grid;
        switch (family) {
            case ContinuumKernelFamily::SquaredExponential:
            case ContinuumKernelFamily::Matern52:
                sec_grid = {1.0};
                break;
            case ContinuumKernelFamily::RationalQuadratic:
                sec_grid = {0.25, 1.0, 4.0, 16.0};
                break;
            case ContinuumKernelFamily::LinearPlusMatern52:
                sec_grid = {0.1, 1.0, 10.0, 100.0};
                break;
            case ContinuumKernelFamily::Poly2PlusSE:
            case ContinuumKernelFamily::Poly2PlusRQ:
                sec_grid = {0.05, 0.5, 5.0, 50.0};
                break;
            case ContinuumKernelFamily::SpectralMixture2:
                sec_grid = {0.15, 0.35, 0.75, 1.5};
                break;
            case ContinuumKernelFamily::AutoBMA:
                return false;
        }

        bool found = false;
        double best_lml = -std::numeric_limits<double>::infinity();
        double best_ls = 1.0;
        double best_sec = sec_grid[0];
        Eigen::VectorXd best_w;
        double best_var = 0.0;

        for (double ls: kLsGrid) {
            for (double sec: sec_grid) {
                Eigen::VectorXd w;
                double var_u = 0.0;
                double lml = -std::numeric_limits<double>::infinity();
                if (evalCandidate(ls, sec, w, var_u, lml) && lml > best_lml) {
                    found = true;
                    best_lml = lml;
                    best_ls = ls;
                    best_sec = sec;
                    best_w = std::move(w);
                    best_var = var_u;
                }
            }
        }
        if (!found) return false;

        // Local 1D golden-section refinement on log(ls) around best_ls.
        double lo = std::log(best_ls) - std::log(2.0);
        double hi = std::log(best_ls) + std::log(2.0);
        const double inv_phi = 0.6180339887498949;
        for (int iter = 0; iter < 6; ++iter) {
            const double m1 = hi - inv_phi * (hi - lo);
            const double m2 = lo + inv_phi * (hi - lo);
            Eigen::VectorXd w1, w2;
            double v1 = 0.0, v2 = 0.0;
            double l1 = -std::numeric_limits<double>::infinity();
            double l2 = -std::numeric_limits<double>::infinity();
            const bool ok1 = evalCandidate(std::exp(m1), best_sec, w1, v1, l1);
            const bool ok2 = evalCandidate(std::exp(m2), best_sec, w2, v2, l2);
            if (ok1 && l1 > best_lml) {
                best_lml = l1;
                best_ls = std::exp(m1);
                best_w = std::move(w1);
                best_var = v1;
            }
            if (ok2 && l2 > best_lml) {
                best_lml = l2;
                best_ls = std::exp(m2);
                best_w = std::move(w2);
                best_var = v2;
            }
            if (l1 >= l2) {
                hi = m2;
            } else {
                lo = m1;
            }
        }

        out.weights = std::move(best_w);
        out.predictive_variance = best_var;
        out.log_marginal_likelihood = best_lml;
        out.selected_family = family;
        out.fitted_lengthscale = best_ls;
        out.fitted_secondary = best_sec;
        out.used_affine_basis = use_affine;
        return true;
    }

    /// @brief Predict using cached hyperparameters (single O(K^3) Cholesky,
    /// sub-100 us).
    static bool predictFixed(ContinuumKernelFamily family, double ls,
                             double secondary, const Eigen::MatrixXd& P,
                             const Eigen::RowVectorXd& q,
                             const Eigen::MatrixXd& Y_std, double noise_var,
                             SharedFactorPrediction& out)
    {
        const Eigen::Index n = P.rows();
        const Eigen::Index d = P.cols();
        if (n < 3 || d == 0 || Y_std.rows() != n || Y_std.cols() == 0) {
            return false;
        }
        const bool kernel_has_poly =
            family == ContinuumKernelFamily::LinearPlusMatern52 ||
            family == ContinuumKernelFamily::Poly2PlusSE ||
            family == ContinuumKernelFamily::Poly2PlusRQ;
        Eigen::MatrixXd H_train;
        Eigen::VectorXd h_star;
        bool use_affine = false;
        if (!kernel_has_poly && n >= d + 3) {
            Eigen::MatrixXd Ha(n, 1 + d);
            Ha.col(0).setOnes();
            Ha.rightCols(d) = P;
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(Ha);
            const auto& sv = svd.singularValues();
            if (sv.size() == 1 + d && sv[d] > 1e-6 * sv[0]) {
                H_train = std::move(Ha);
                h_star.resize(1 + d);
                h_star[0] = 1.0;
                h_star.tail(d) = q.transpose();
                use_affine = true;
            }
        }
        if (!use_affine) {
            H_train = Eigen::MatrixXd::Ones(n, 1);
            h_star = Eigen::VectorXd::Ones(1);
        }

        Eigen::MatrixXd K;
        Eigen::VectorXd ks;
        double kss = 1.0;
        const ScaledEuclideanDistance dist(Eigen::VectorXd::Constant(1, ls));
        switch (family) {
            case ContinuumKernelFamily::SquaredExponential: {
                const auto k = stationaryKernel(dist, SquaredExponential(1.0));
                assemble(k, P, q, K, ks, kss);
                break;
            }
            case ContinuumKernelFamily::Matern52: {
                const auto k = stationaryKernel(dist, Matern52(1.0));
                assemble(k, P, q, K, ks, kss);
                break;
            }
            case ContinuumKernelFamily::RationalQuadratic: {
                const auto k =
                    stationaryKernel(dist, RationalQuadratic(1.0, secondary));
                assemble(k, P, q, K, ks, kss);
                break;
            }
            case ContinuumKernelFamily::LinearPlusMatern52: {
                const auto k =
                    sumKernel(PolynomialKernel(1, secondary, 0.25, 1.0),
                              stationaryKernel(dist, Matern52(1.0)));
                assemble(k, P, q, K, ks, kss);
                break;
            }
            case ContinuumKernelFamily::Poly2PlusSE: {
                const auto k =
                    sumKernel(PolynomialKernel(2, secondary, 1.0, 1.0),
                              stationaryKernel(dist, SquaredExponential(1.0)));
                assemble(k, P, q, K, ks, kss);
                break;
            }
            case ContinuumKernelFamily::Poly2PlusRQ: {
                const auto k = sumKernel(
                    PolynomialKernel(2, secondary, 1.0, 1.0),
                    stationaryKernel(dist, RationalQuadratic(1.0, 2.0)));
                assemble(k, P, q, K, ks, kss);
                break;
            }
            case ContinuumKernelFamily::SpectralMixture2: {
                const double pi = std::acos(-1.0);
                const double v = 1.0 / (4.0 * pi * pi * ls * ls);
                std::vector<SpectralMixtureComponent> comps(2);
                comps[0].weight = 0.6;
                comps[0].mean = Eigen::VectorXd::Zero(1);
                comps[0].variance = Eigen::VectorXd::Constant(1, 0.5 * v);
                comps[1].weight = 0.4;
                comps[1].mean = Eigen::VectorXd::Constant(1, secondary);
                comps[1].variance = Eigen::VectorXd::Constant(1, v);
                const SpectralMixtureKernel k(std::move(comps));
                assemble(k, P, q, K, ks, kss);
                break;
            }
            case ContinuumKernelFamily::AutoBMA:
                return false;
        }
        Eigen::VectorXd w;
        double var_u = 0.0;
        double lml = -std::numeric_limits<double>::infinity();
        if (!evaluateAndPredict(K, ks, kss, Y_std, H_train, h_star, noise_var,
                                w, var_u, lml)) {
            return false;
        }
        out.weights = std::move(w);
        out.predictive_variance = var_u;
        out.log_marginal_likelihood = lml;
        out.selected_family = family;
        out.fitted_lengthscale = ls;
        out.fitted_secondary = secondary;
        out.used_affine_basis = use_affine;
        return true;
    }

    /// @brief Online Bayesian Model Averaging (BMA) over continuum kernel
    /// families.
    ///
    /// Evaluates {LinearPlusMatern52, Poly2PlusSE, RationalQuadratic, Matern52,
    /// SE} and combines their Kriging weight vectors by normalized
    /// marginal-likelihood posterior probabilities w_bma = sum_m p(M_m | y)
    /// w_m.
    static bool fitAutoBMA(const Eigen::MatrixXd& P,
                           const Eigen::RowVectorXd& q,
                           const Eigen::MatrixXd& Y_std, double noise_var,
                           SharedFactorPrediction& out)
    {
        static constexpr ContinuumKernelFamily kCandidates[] = {
            ContinuumKernelFamily::Poly2PlusSE,
            ContinuumKernelFamily::Poly2PlusRQ,
            ContinuumKernelFamily::RationalQuadratic,
            ContinuumKernelFamily::LinearPlusMatern52,
            ContinuumKernelFamily::SquaredExponential,
        };
        std::vector<SharedFactorPrediction> preds;
        preds.reserve(std::size(kCandidates));
        double max_lml = -std::numeric_limits<double>::infinity();
        std::size_t best_idx = 0;

        for (ContinuumKernelFamily fam: kCandidates) {
            SharedFactorPrediction p;
            if (fitFamily(fam, P, q, Y_std, noise_var, p)) {
                if (p.log_marginal_likelihood > max_lml) {
                    max_lml = p.log_marginal_likelihood;
                    best_idx = preds.size();
                }
                preds.push_back(std::move(p));
            }
        }
        if (preds.empty()) return false;

        // Softmax posterior model weights exp(lml_m - max_lml).
        std::vector<double> probs(preds.size(), 0.0);
        double sum_p = 0.0;
        for (std::size_t i = 0; i < preds.size(); ++i) {
            const double d = preds[i].log_marginal_likelihood - max_lml;
            probs[i] = d > -50.0 ? std::exp(d) : 0.0;
            sum_p += probs[i];
        }
        if (!(sum_p > 0.0)) return false;

        Eigen::VectorXd w_bma = Eigen::VectorXd::Zero(P.rows());
        double var_bma = 0.0;
        for (std::size_t i = 0; i < preds.size(); ++i) {
            const double pm = probs[i] / sum_p;
            w_bma.noalias() += pm * preds[i].weights;
            var_bma += pm * preds[i].predictive_variance;
        }
        // Law of total variance: add between-model weight dispersion term
        // scaled by unit target variance.
        for (std::size_t i = 0; i < preds.size(); ++i) {
            const double pm = probs[i] / sum_p;
            const Eigen::VectorXd dw = preds[i].weights - w_bma;
            var_bma += pm * dw.squaredNorm() / static_cast<double>(P.rows());
        }

        out = preds[best_idx];
        out.weights = std::move(w_bma);
        out.predictive_variance = var_bma;
        out.log_marginal_likelihood = max_lml + std::log(sum_p);
        return true;
    }
};

/// @brief Continuum FVM / geometric-invariant control-net descriptor.
///
/// Maps a 3D structured (nx x ny x nz) control net onto fixed-dimension
/// geometric invariants (centroid shift, bounding-box/principal axis extents,
/// directional edge-length moments, and hexahedral cell-volume moments - the
/// continuum FVM analog of local environment descriptors) so a GP stays
/// fixed-dimension even when arbitrary subsets of control points move.
inline Eigen::VectorXd structuredMeshDescriptor(
    const std::array<std::vector<double>, 3>& X, const std::array<int, 3>& dims)
{
    const int nx = dims[0], ny = dims[1], nz = dims[2];
    if (nx < 2 || ny < 2 || nz < 2) {
        throw std::invalid_argument(
            "invalid structured control net dimensions");
    }
    const std::size_t nx_u = static_cast<std::size_t>(nx);
    const std::size_t ny_u = static_cast<std::size_t>(ny);
    const std::size_t nz_u = static_cast<std::size_t>(nz);
    if (nx_u > std::numeric_limits<std::size_t>::max() / ny_u) {
        throw std::invalid_argument(
            "structured control net dimensions overflow");
    }
    const std::size_t nxy = nx_u * ny_u;
    if (nz_u > std::numeric_limits<std::size_t>::max() / nxy) {
        throw std::invalid_argument(
            "structured control net dimensions overflow");
    }
    const std::size_t n = nxy * nz_u;
    if (X[0].size() != n || X[1].size() != n || X[2].size() != n) {
        throw std::invalid_argument(
            "invalid structured control net dimensions");
    }
    auto idx = [nx_u, ny_u](int i, int j, int k) -> std::size_t {
        const std::size_t ii = static_cast<std::size_t>(i);
        const std::size_t jj = static_cast<std::size_t>(j);
        const std::size_t kk = static_cast<std::size_t>(k);
        return ii + nx_u * (jj + ny_u * kk);
    };
    auto pt = [&](int i, int j, int k) -> Eigen::Vector3d {
        const std::size_t r = idx(i, j, k);
        return {X[0][r], X[1][r], X[2][r]};
    };

    // 1. Global centroid (3) + second central moments (6) + east-face centroid
    // (3)
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (std::size_t r = 0; r < n; ++r) {
        mean += Eigen::Vector3d(X[0][r], X[1][r], X[2][r]);
    }
    mean /= static_cast<double>(n);

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (std::size_t r = 0; r < n; ++r) {
        const Eigen::Vector3d d(X[0][r] - mean[0], X[1][r] - mean[1],
                                X[2][r] - mean[2]);
        cov.noalias() += d * d.transpose();
    }
    cov /= static_cast<double>(n);

    Eigen::Vector3d east_mean = Eigen::Vector3d::Zero();
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            east_mean += pt(nx - 1, j, k);
        }
    }
    east_mean /= static_cast<double>(ny_u * nz_u);

    // 2. FVM-style hexahedral cell volumes (mean, std, min, max) + face-area
    // sums (3)
    double vol_sum = 0.0, vol_sq = 0.0;
    double vol_min = std::numeric_limits<double>::infinity();
    double vol_max = -std::numeric_limits<double>::infinity();
    double area_x = 0.0, area_y = 0.0, area_z = 0.0;
    const std::size_t ncells = (nx_u - 1) * (ny_u - 1) * (nz_u - 1);
    for (int k = 0; k < nz - 1; ++k) {
        for (int j = 0; j < ny - 1; ++j) {
            for (int i = 0; i < nx - 1; ++i) {
                const Eigen::Vector3d p000 = pt(i, j, k);
                const Eigen::Vector3d ex = pt(i + 1, j, k) - p000;
                const Eigen::Vector3d ey = pt(i, j + 1, k) - p000;
                const Eigen::Vector3d ez = pt(i, j, k + 1) - p000;
                const double vol = ex.dot(ey.cross(ez));
                vol_sum += vol;
                vol_sq += vol * vol;
                vol_min = std::min(vol_min, vol);
                vol_max = std::max(vol_max, vol);
                area_x += ey.cross(ez).norm();
                area_y += ez.cross(ex).norm();
                area_z += ex.cross(ey).norm();
            }
        }
    }
    const double inv_c = 1.0 / static_cast<double>(ncells);
    const double vol_mean = vol_sum * inv_c;
    const double vol_std =
        std::sqrt(std::max(0.0, vol_sq * inv_c - vol_mean * vol_mean));

    // Pack 19 smooth continuum geometric invariants.
    Eigen::VectorXd desc(19);
    desc.segment<3>(0) = mean;
    desc[3] = cov(0, 0);
    desc[4] = cov(1, 1);
    desc[5] = cov(2, 2);
    desc[6] = cov(0, 1);
    desc[7] = cov(0, 2);
    desc[8] = cov(1, 2);
    desc.segment<3>(9) = east_mean;
    desc[12] = vol_mean;
    desc[13] = vol_std;
    desc[14] = vol_min;
    desc[15] = vol_max;
    desc[16] = area_x * inv_c;
    desc[17] = area_y * inv_c;
    desc[18] = area_z * inv_c;
    return desc;
}

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_MULTIOUTPUT_POD_GP_H_
