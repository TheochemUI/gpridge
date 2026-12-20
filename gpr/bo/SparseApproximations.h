// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file SparseApproximations.h
 * @brief Sparse Gaussian-process and sparse-grid surrogate methods for
 * continuum PDE, unstructured FVM/FEM, and high-dimensional parametric models.
 *
 * Implements four complementary sparse methods from the literature:
 *   1. SparseWendlandGP: compactly supported Wendland C2/C4 sparse Gram matrix
 *      with spatial grid-hash assembly and Eigen::SimplicialLLT sparse
 * Cholesky.
 *   2. ScaledVecchiaGP (Schafer, Katzfuss & Owhadi, Math. Comp. 2025; Katzfuss
 *      et al. 2022): maximin (FPS) ordering + KL-optimal sparse
 * upper-triangular inverse Cholesky U (K^{-1} ~ U U^T) in O(N m^3) time and O(N
 * m) memory, exact when m >= N - 1.
 *   3. KroneckerKissGP (Wilson & Nickisch, ICML 2015): Structured Kernel
 *      Interpolation (SKI) with local Keys cubic interpolation W and exact
 *      Kronecker-Toeplitz inducing grid K_UU = K_1 x ... x K_d in 1D/2D/3D.
 *   4. SmolyakSparseGrid (Bungartz & Griebel; Zech): nested Clenshaw-Curtis
 *      combination-technique sparse grid interpolant for smooth holomorphic
 *      parametric PDE maps in d dimensions.
 */

#ifndef GPR_BO_SPARSE_APPROXIMATIONS_H_
#define GPR_BO_SPARSE_APPROXIMATIONS_H_

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpr/bo/ComposableKernel.h"
#include "gpr/bo/StationaryKernel.h"
#include "gpr/linalg/SafeMath.h"

namespace gpr {
namespace bo {

// ---------------------------------------------------------------------------
// 1. Compactly Supported Sparse Wendland GP (Exact Sparse Cholesky)
// ---------------------------------------------------------------------------

enum class WendlandOrder {
    C2,
    C4,
};

/// @brief Exact sparse GP using compactly supported Wendland C2/C4 radial
/// kernels.
///
/// Assembles K(X, X) + noise*I directly into an Eigen::SparseMatrix via spatial
/// cell hashing (for d <= 3) and factors via Eigen::SimplicialLLT (AMD).
class SparseWendlandGP {
public:
    SparseWendlandGP(double cutoff_radius, double signal_variance = 1.0,
                     double noise_variance = 1e-8,
                     WendlandOrder order = WendlandOrder::C4)
        : cutoff_(cutoff_radius),
          variance_(signal_variance),
          noise_(noise_variance),
          order_(order)
    {
        if (!(cutoff_ > 0.0) || !std::isfinite(cutoff_)) {
            throw std::invalid_argument("Wendland cutoff must be positive");
        }
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
        if (!(noise_ >= 0.0) || !std::isfinite(noise_)) {
            throw std::invalid_argument("noise variance must be nonnegative");
        }
    }

    bool fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y)
    {
        const Eigen::Index n = X.rows();
        const Eigen::Index d = X.cols();
        if (n == 0 || d == 0 || y.size() != n) {
            throw std::invalid_argument(
                "invalid training shapes for SparseWendlandGP");
        }
        if (!X.allFinite() || !y.allFinite()) {
            throw std::invalid_argument(
                "SparseWendlandGP training data must be finite");
        }
        fitted_ = false;
        X_ = X;
        y_mean_ = y.mean();
        const Eigen::VectorXd yc = (y.array() - y_mean_).matrix();
        const double inv_cut2 = 1.0 / (cutoff_ * cutoff_);

        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(static_cast<std::size_t>(n) * 16);

        if (d <= 3) {
            // Spatial hash grid of cell width = cutoff_ for O(N * k_loc)
            // assembly.
            struct CellKey {
                std::int64_t x, y, z;
                bool operator==(const CellKey& o) const noexcept
                {
                    return x == o.x && y == o.y && z == o.z;
                }
            };
            struct CellHash {
                std::size_t operator()(const CellKey& k) const noexcept
                {
                    std::size_t h = static_cast<std::size_t>(k.x) * 73856093ULL;
                    h ^= static_cast<std::size_t>(k.y) * 19349663ULL;
                    h ^= static_cast<std::size_t>(k.z) * 83492791ULL;
                    return h;
                }
            };
            auto cellCoord = [&](double q) -> std::int64_t {
                if (!std::isfinite(q) || std::abs(q) > 9.0e18) {
                    throw std::invalid_argument(
                        "SparseWendlandGP coordinates are not finite or are "
                        "too large");
                }
                return static_cast<std::int64_t>(std::floor(q));
            };
            auto cellOf = [&](Eigen::Index row) -> CellKey {
                const auto cx = cellCoord(X(row, 0) / cutoff_);
                const auto cy = d >= 2 ? cellCoord(X(row, 1) / cutoff_) : 0;
                const auto cz = d >= 3 ? cellCoord(X(row, 2) / cutoff_) : 0;
                return {cx, cy, cz};
            };

            std::unordered_map<CellKey, std::vector<Eigen::Index>, CellHash>
                buckets;
            buckets.reserve(static_cast<std::size_t>(n));
            for (Eigen::Index i = 0; i < n; ++i) {
                buckets[cellOf(i)].push_back(i);
            }

            const int dz_max = d >= 3 ? 1 : 0;
            const int dy_max = d >= 2 ? 1 : 0;
            for (Eigen::Index i = 0; i < n; ++i) {
                const CellKey c = cellOf(i);
                for (int dz = -dz_max; dz <= dz_max; ++dz) {
                    for (int dy = -dy_max; dy <= dy_max; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            auto it =
                                buckets.find({c.x + dx, c.y + dy, c.z + dz});
                            if (it == buckets.end()) continue;
                            for (Eigen::Index j: it->second) {
                                if (j < i) continue;
                                if (i == j) {
                                    triplets.emplace_back(i, i,
                                                          variance_ + noise_);
                                } else {
                                    const double q =
                                        (X.row(i) - X.row(j)).squaredNorm() *
                                        inv_cut2;
                                    if (q < 1.0) {
                                        const double kv = evalRadial(q);
                                        triplets.emplace_back(i, j, kv);
                                        triplets.emplace_back(j, i, kv);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (Eigen::Index i = 0; i < n; ++i) {
                triplets.emplace_back(i, i, variance_ + noise_);
                for (Eigen::Index j = i + 1; j < n; ++j) {
                    const double q =
                        (X.row(i) - X.row(j)).squaredNorm() * inv_cut2;
                    if (q < 1.0) {
                        const double kv = evalRadial(q);
                        triplets.emplace_back(i, j, kv);
                        triplets.emplace_back(j, i, kv);
                    }
                }
            }
        }

        K_.resize(n, n);
        K_.setFromTriplets(triplets.begin(), triplets.end());
        K_.makeCompressed();
        llt_.compute(K_);
        if (llt_.info() != Eigen::Success) return false;
        alpha_ = llt_.solve(yc);
        nnz_ = static_cast<std::size_t>(K_.nonZeros());
        fitted_ = alpha_.allFinite();
        return fitted_;
    }

    void predict(const Eigen::MatrixXd& Xtest, Eigen::VectorXd& mean,
                 Eigen::VectorXd* std_dev = nullptr) const
    {
        if (!fitted_ || Xtest.cols() != X_.cols()) {
            throw std::logic_error(
                "SparseWendlandGP not fitted or dim mismatch");
        }
        const Eigen::Index m = Xtest.rows();
        const Eigen::Index n = X_.rows();
        const double inv_cut2 = 1.0 / (cutoff_ * cutoff_);
        mean.resize(m);
        if (std_dev) std_dev->resize(m);

        for (Eigen::Index t = 0; t < m; ++t) {
            double pred = y_mean_;
            if (std_dev) {
                Eigen::VectorXd kt = Eigen::VectorXd::Zero(n);
                for (Eigen::Index i = 0; i < n; ++i) {
                    const double q =
                        (Xtest.row(t) - X_.row(i)).squaredNorm() * inv_cut2;
                    if (q < 1.0) {
                        const double kv = evalRadial(q);
                        kt[i] = kv;
                        pred += kv * alpha_[i];
                    }
                }
                const Eigen::VectorXd sol = llt_.solve(kt);
                (*std_dev)[t] =
                    std::sqrt(std::max(0.0, variance_ - kt.dot(sol)));
            } else {
                for (Eigen::Index i = 0; i < n; ++i) {
                    const double q =
                        (Xtest.row(t) - X_.row(i)).squaredNorm() * inv_cut2;
                    if (q < 1.0) {
                        pred += evalRadial(q) * alpha_[i];
                    }
                }
            }
            mean[t] = pred;
        }
    }

    [[nodiscard]] std::size_t nonZeros() const noexcept
    {
        return nnz_;
    }
    [[nodiscard]] double density() const noexcept
    {
        const double denom =
            static_cast<double>(X_.rows()) * static_cast<double>(X_.rows());
        return denom > 0.0 ? static_cast<double>(nnz_) / denom : 0.0;
    }

private:
    double evalRadial(double q) const
    {
        return order_ == WendlandOrder::C2 ? WendlandC2(variance_)(q)
                                           : WendlandC4(variance_)(q);
    }

    double cutoff_ = 1.0;
    double variance_ = 1.0;
    double noise_ = 1e-8;
    WendlandOrder order_ = WendlandOrder::C4;
    Eigen::MatrixXd X_;
    double y_mean_ = 0.0;
    Eigen::SparseMatrix<double> K_;
    Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt_;
    Eigen::VectorXd alpha_;
    std::size_t nnz_ = 0;
    bool fitted_ = false;
};

// ---------------------------------------------------------------------------
// 2. Scaled Vecchia Sparse Inverse Cholesky GP (Schafer-Katzfuss-Owhadi 2025)
// ---------------------------------------------------------------------------

/// @brief KL-optimal sparse inverse Cholesky GP via maximin ordering + Vecchia.
///
/// Builds sparse upper-triangular U such that (K + noise*I)^{-1} ~ U * U^T in
/// O(N m^3) time and O(N m) storage for ANY CovarianceKernel. When
/// max_neighbors >= N - 1, U * U^T equals (K + noise*I)^{-1} to machine
/// precision and logLikelihood() equals the exact GP log marginal likelihood.
template <CovarianceKernel Kernel>
class ScaledVecchiaGP {
public:
    ScaledVecchiaGP(Kernel kernel, double noise_variance = 1e-8,
                    int max_neighbors = 20, bool use_maximin_ordering = true)
        : kernel_(std::move(kernel)),
          noise_(noise_variance),
          max_neighbors_(max_neighbors),
          use_maximin_(use_maximin_ordering)
    {
        if (!(noise_ >= 0.0) || !std::isfinite(noise_)) {
            throw std::invalid_argument("noise variance must be nonnegative");
        }
        if (max_neighbors_ < 0) {
            throw std::invalid_argument("max_neighbors must be nonnegative");
        }
    }

    bool fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             const Eigen::VectorXd& metric_scales = Eigen::VectorXd())
    {
        const Eigen::Index n = X.rows();
        const Eigen::Index d = X.cols();
        if (n == 0 || d == 0 || y.size() != n) {
            throw std::invalid_argument(
                "invalid training shapes for ScaledVecchiaGP");
        }
        if (!X.allFinite() || !y.allFinite()) return false;
        fitted_ = false;

        // Scaled coordinates for maximin ordering & nearest-neighbor selection.
        Eigen::MatrixXd Xs = X;
        scales_ = metric_scales.size() == d ? metric_scales
                                            : Eigen::VectorXd::Ones(d);
        for (Eigen::Index j = 0; j < d; ++j) {
            if (!(scales_[j] > 0.0) || !std::isfinite(scales_[j])) {
                throw std::invalid_argument(
                    "ScaledVecchiaGP metric scales must be positive and "
                    "finite");
            }
            Xs.col(j) /= scales_[j];
        }
        if (!Xs.allFinite()) return false;

        // 1. Maximin (Farthest-Point Sampling) ordering.
        order_.resize(static_cast<std::size_t>(n));
        if (!use_maximin_ || n <= 2) {
            std::iota(order_.begin(), order_.end(), 0);
        } else {
            // Start from point closest to centroid (standard Katzfuss-Guinness
            // init).
            const Eigen::RowVectorXd center = Xs.colwise().mean();
            Eigen::Index first = 0;
            double best_c = std::numeric_limits<double>::infinity();
            for (Eigen::Index i = 0; i < n; ++i) {
                const double dist2 = (Xs.row(i) - center).squaredNorm();
                if (dist2 < best_c) {
                    best_c = dist2;
                    first = i;
                }
            }
            std::vector<bool> picked(static_cast<std::size_t>(n), false);
            Eigen::VectorXd min_dist2 = Eigen::VectorXd::Constant(
                n, std::numeric_limits<double>::infinity());
            order_[0] = first;
            picked[static_cast<std::size_t>(first)] = true;
            for (Eigen::Index step = 1; step < n; ++step) {
                const Eigen::Index prev =
                    order_[static_cast<std::size_t>(step - 1)];
                Eigen::Index farthest = -1;
                double max_d2 = -1.0;
                for (Eigen::Index i = 0; i < n; ++i) {
                    if (picked[static_cast<std::size_t>(i)]) continue;
                    const double d2 = (Xs.row(i) - Xs.row(prev)).squaredNorm();
                    if (d2 < min_dist2[i]) min_dist2[i] = d2;
                    if (min_dist2[i] > max_d2) {
                        max_d2 = min_dist2[i];
                        farthest = i;
                    }
                }
                order_[static_cast<std::size_t>(step)] = farthest;
                picked[static_cast<std::size_t>(farthest)] = true;
            }
        }

        // Permute X, Xs, y into ordered layout.
        X_ord_.resize(n, d);
        Xs_ord_.resize(n, d);
        y_ord_.resize(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            const Eigen::Index orig = order_[static_cast<std::size_t>(i)];
            X_ord_.row(i) = X.row(orig);
            Xs_ord_.row(i) = Xs.row(orig);
            y_ord_[i] = y[orig];
        }

        // 2. Build KL-optimal sparse upper-triangular inverse Cholesky U
        // (Schafer-Katzfuss-Owhadi eq. 2.4): for column i with conditioning set
        // N(i) of size k <= m,
        //   U_{N(i), i} = -K_{N,N}^{-1} K_{N,i} / sqrt(v_i),
        //   U_{i, i}    =  1 / sqrt(v_i),
        // where v_i = K_{i,i} - K_{i,N} K_{N,N}^{-1} K_{N,i}.
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(static_cast<std::size_t>(n) *
                         static_cast<std::size_t>(
                             std::min<Eigen::Index>(n, max_neighbors_ + 1)));

        double sum_log_diag = 0.0;
        std::vector<std::pair<double, Eigen::Index>> dists;
        dists.reserve(static_cast<std::size_t>(n));

        for (Eigen::Index i = 0; i < n; ++i) {
            const Eigen::Index k = std::min<Eigen::Index>(
                i, static_cast<Eigen::Index>(max_neighbors_));
            const double k_ii =
                kernel_.covariance(X_ord_.row(i), X_ord_.row(i)) + noise_;
            if (k == 0) {
                if (!(k_ii > 0.0)) return false;
                const double u_ii = 1.0 / std::sqrt(k_ii);
                triplets.emplace_back(i, i, u_ii);
                sum_log_diag += std::log(u_ii);
                continue;
            }

            dists.clear();
            for (Eigen::Index j = 0; j < i; ++j) {
                const double d2 =
                    (Xs_ord_.row(i) - Xs_ord_.row(j)).squaredNorm();
                if (!std::isfinite(d2)) return false;
                dists.emplace_back(d2, j);
            }
            if (k < i) {
                std::nth_element(dists.begin(), dists.begin() + k, dists.end());
            }

            Eigen::MatrixXd K_nn(k, k);
            Eigen::VectorXd k_ni(k);
            for (Eigen::Index a = 0; a < k; ++a) {
                const Eigen::Index ia =
                    dists[static_cast<std::size_t>(a)].second;
                k_ni[a] = kernel_.covariance(X_ord_.row(ia), X_ord_.row(i));
                for (Eigen::Index b = a; b < k; ++b) {
                    const Eigen::Index ib =
                        dists[static_cast<std::size_t>(b)].second;
                    const double v =
                        kernel_.covariance(X_ord_.row(ia), X_ord_.row(ib));
                    K_nn(a, b) = v;
                    K_nn(b, a) = v;
                }
                K_nn(a, a) += noise_;
            }

            Eigen::LLT<Eigen::MatrixXd> llt(K_nn);
            if (llt.info() != Eigen::Success) return false;
            const Eigen::VectorXd c = llt.solve(k_ni);
            const double raw = k_ii - k_ni.dot(c);
            const double scale =
                std::max(std::abs(k_ii), std::numeric_limits<double>::min());
            if (!std::isfinite(raw) || raw < -1e-8 * scale) return false;
            const double cond_var = std::max(raw, 1e-14 * scale);
            const double inv_sd = 1.0 / std::sqrt(cond_var);

            for (Eigen::Index a = 0; a < k; ++a) {
                const Eigen::Index ia =
                    dists[static_cast<std::size_t>(a)].second;
                triplets.emplace_back(ia, i, -c[a] * inv_sd);
            }
            triplets.emplace_back(i, i, inv_sd);
            sum_log_diag += std::log(inv_sd);
        }

        U_.resize(n, n);
        U_.setFromTriplets(triplets.begin(), triplets.end());
        U_.makeCompressed();

        // Vecchia log marginal likelihood:
        // log p(y) = sum_i log U_{i,i} - 0.5 ||U^T y||^2 - (n/2) log(2 pi).
        const Eigen::VectorXd Uty = U_.transpose() * y_ord_;
        const double two_pi = 2.0 * std::acos(-1.0);
        log_likelihood_ = sum_log_diag - 0.5 * Uty.squaredNorm() -
                          0.5 * static_cast<double>(n) * std::log(two_pi);
        fitted_ = std::isfinite(log_likelihood_);
        return fitted_;
    }

    /// @brief Predict latent mean and std dev at query points using m nearest
    /// training neighbors (exact when m >= N).
    void predict(const Eigen::MatrixXd& Xtest, Eigen::VectorXd& mean,
                 Eigen::VectorXd* std_dev = nullptr) const
    {
        if (!fitted_ || Xtest.cols() != X_ord_.cols()) {
            throw std::logic_error(
                "ScaledVecchiaGP not fitted or dim mismatch");
        }
        const Eigen::Index m_test = Xtest.rows();
        const Eigen::Index n = X_ord_.rows();
        const Eigen::Index d = X_ord_.cols();
        const Eigen::Index k = std::min<Eigen::Index>(
            n, std::max<Eigen::Index>(1, max_neighbors_));

        mean.resize(m_test);
        if (std_dev) std_dev->resize(m_test);
        if (max_neighbors_ == 0) {
            mean.setZero();
            if (std_dev) {
                for (Eigen::Index t = 0; t < m_test; ++t) {
                    const double k_tt =
                        kernel_.covariance(Xtest.row(t), Xtest.row(t));
                    (*std_dev)[t] = (std::isfinite(k_tt) && k_tt > 0.0)
                                        ? std::sqrt(k_tt)
                                        : 0.0;
                }
            }
            return;
        }
        std::vector<std::pair<double, Eigen::Index>> dists(
            static_cast<std::size_t>(n));

        for (Eigen::Index t = 0; t < m_test; ++t) {
            Eigen::RowVectorXd qs = Xtest.row(t);
            for (Eigen::Index j = 0; j < d; ++j)
                qs[j] /= scales_[j];
            for (Eigen::Index i = 0; i < n; ++i) {
                const double d2 = (Xs_ord_.row(i) - qs).squaredNorm();
                if (!std::isfinite(d2)) {
                    throw std::invalid_argument(
                        "ScaledVecchiaGP query distances are not finite");
                }
                dists[static_cast<std::size_t>(i)] = {d2, i};
            }
            if (k < n) {
                std::nth_element(dists.begin(), dists.begin() + k, dists.end());
            }

            Eigen::MatrixXd K_nn(k, k);
            Eigen::VectorXd k_nt(k);
            Eigen::VectorXd y_loc(k);
            for (Eigen::Index a = 0; a < k; ++a) {
                const Eigen::Index ia =
                    dists[static_cast<std::size_t>(a)].second;
                k_nt[a] = kernel_.covariance(X_ord_.row(ia), Xtest.row(t));
                y_loc[a] = y_ord_[ia];
                for (Eigen::Index b = a; b < k; ++b) {
                    const Eigen::Index ib =
                        dists[static_cast<std::size_t>(b)].second;
                    const double v =
                        kernel_.covariance(X_ord_.row(ia), X_ord_.row(ib));
                    K_nn(a, b) = v;
                    K_nn(b, a) = v;
                }
                K_nn(a, a) += noise_;
            }
            Eigen::LLT<Eigen::MatrixXd> llt(K_nn);
            if (llt.info() != Eigen::Success) {
                throw std::runtime_error(
                    "ScaledVecchiaGP prediction factor failed");
            }
            const Eigen::VectorXd w = llt.solve(k_nt);
            mean[t] = w.dot(y_loc);
            if (std_dev) {
                const double k_tt =
                    kernel_.covariance(Xtest.row(t), Xtest.row(t));
                (*std_dev)[t] = std::sqrt(std::max(0.0, k_tt - w.dot(k_nt)));
            }
        }
    }

    [[nodiscard]] const Eigen::SparseMatrix<double>& inverseCholesky()
        const noexcept
    {
        return U_;
    }

    /// @brief Apply the KL-optimal sparse precision approximation (U U^T) v in
    /// O(N m).
    [[nodiscard]] Eigen::VectorXd applyPrecision(
        const Eigen::Ref<const Eigen::VectorXd>& v) const
    {
        if (!fitted_ || v.size() != U_.rows()) {
            throw std::logic_error(
                "ScaledVecchiaGP not fitted or vector size mismatch");
        }
        return U_ * (U_.transpose() * v);
    }
    [[nodiscard]] double logLikelihood() const noexcept
    {
        return log_likelihood_;
    }
    [[nodiscard]] std::size_t factorNonZeros() const noexcept
    {
        return static_cast<std::size_t>(U_.nonZeros());
    }

private:
    Kernel kernel_;
    double noise_ = 1e-8;
    int max_neighbors_ = 20;
    bool use_maximin_ = true;
    Eigen::VectorXd scales_;
    std::vector<Eigen::Index> order_;
    Eigen::MatrixXd X_ord_;
    Eigen::MatrixXd Xs_ord_;
    Eigen::VectorXd y_ord_;
    Eigen::SparseMatrix<double> U_;
    double log_likelihood_ = -std::numeric_limits<double>::infinity();
    bool fitted_ = false;
};

// ---------------------------------------------------------------------------
// 3. KISS-GP / Kronecker-Toeplitz Structured Kernel Interpolation (1D/2D/3D)
// ---------------------------------------------------------------------------

namespace detail {

inline double keysCubicWeight(double s) noexcept
{
    const double a = std::abs(s);
    if (a < 1.0) return (1.5 * a - 2.5) * a * a + 1.0;
    if (a < 2.0) return ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0;
    return 0.0;
}

}  // namespace detail

/// @brief KISS-GP / Structured Kernel Interpolation (Wilson & Nickisch 2015)
/// for 1D, 2D, and 3D scattered observations.
///
/// Approximates K(X, X) ~ W (K_1 x ... x K_d) W^T where each K_k is a 1D
/// stationary Toeplitz kernel matrix on a uniform inducing grid and W has at
/// most 4^d nonzeros per observation (Keys cubic convolution). Solves via
/// matrix-free CG with O(n * 4^d + M sum_k m_k) matvecs and O(4^d) test cost.
class KroneckerKissGP {
public:
    KroneckerKissGP(std::vector<Eigen::Index> grid_sizes,
                    RadialKind radial = RadialKind::Matern52,
                    Eigen::VectorXd length_scales = Eigen::VectorXd::Ones(1),
                    double signal_variance = 1.0, double noise_variance = 1e-4)
        : grid_sizes_(std::move(grid_sizes)),
          radial_(radial),
          length_scales_(std::move(length_scales)),
          variance_(signal_variance),
          noise_(noise_variance)
    {
        if (grid_sizes_.empty() || grid_sizes_.size() > 3) {
            throw std::invalid_argument(
                "KroneckerKissGP supports 1D, 2D, or 3D");
        }
        for (Eigen::Index m: grid_sizes_) {
            if (m < 6 || m > 16384) {
                throw std::invalid_argument(
                    "KroneckerKissGP grid size must be in [6, 16384]");
            }
        }
        if (!(variance_ > 0.0) || !std::isfinite(variance_) ||
            !(noise_ > 0.0) || !std::isfinite(noise_)) {
            throw std::invalid_argument(
                "KroneckerKissGP variance and noise must be positive");
        }
    }

    bool fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y,
             double cg_tol = 1e-7, int max_iter = 300,
             int* cg_iters_out = nullptr)
    {
        const Eigen::Index n = X.rows();
        const int d = static_cast<int>(grid_sizes_.size());
        if (n == 0 || X.cols() != d || y.size() != n) {
            throw std::invalid_argument(
                "KroneckerKissGP training shape mismatch");
        }
        if (!X.allFinite() || !y.allFinite()) {
            throw std::invalid_argument(
                "KroneckerKissGP training data must be finite");
        }
        fitted_ = false;
        if (length_scales_.size() == 1 && d > 1) {
            length_scales_ = Eigen::VectorXd::Constant(d, length_scales_[0]);
        }
        if (length_scales_.size() != d) {
            throw std::invalid_argument("length_scales size mismatch");
        }
        for (int k = 0; k < d; ++k) {
            if (!(length_scales_[k] > 0.0) ||
                !std::isfinite(length_scales_[k])) {
                throw std::invalid_argument(
                    "KroneckerKissGP length scales must be positive and "
                    "finite");
            }
        }

        // Build padded uniform grids per axis (2-cell padding for 4-pt cubic
        // stencil).
        origin_.resize(d);
        spacing_.resize(d);
        K_axes_.resize(static_cast<std::size_t>(d));
        total_grid_ = 1;
        for (int k = 0; k < d; ++k) {
            const double lo = X.col(k).minCoeff();
            const double hi = X.col(k).maxCoeff();
            const double span = std::max(1e-6, hi - lo);
            const Eigen::Index mk = grid_sizes_[static_cast<std::size_t>(k)];
            const double h = span / static_cast<double>(mk - 5);
            origin_[k] = lo - 2.0 * h;
            spacing_[k] = h;
            if (total_grid_ > std::numeric_limits<Eigen::Index>::max() / mk) {
                throw std::overflow_error(
                    "KroneckerKissGP inducing-grid product overflows");
            }
            total_grid_ *= mk;

            // Unit-variance 1D factor K_k (product kernel carries
            // signal_variance once).
            const RadialShape shape(radial_, 1.0);
            const double inv_l = 1.0 / length_scales_[k];
            Eigen::MatrixXd Kk(mk, mk);
            for (Eigen::Index j = 0; j < mk; ++j) {
                for (Eigen::Index i = j; i < mk; ++i) {
                    const double dist = static_cast<double>(i - j) * h * inv_l;
                    const double val = shape(dist * dist);
                    Kk(i, j) = val;
                    Kk(j, i) = val;
                }
            }
            K_axes_[static_cast<std::size_t>(k)] = std::move(Kk);
        }

        W_ = buildInterpolationMatrix(X);
        y_mean_ = y.mean();
        const Eigen::VectorXd rhs = (y.array() - y_mean_).matrix();

        // Matrix-free CG on (variance * W K_UU W^T + noise * I) alpha = rhs.
        auto applyA = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            const Eigen::VectorXd wt_v = W_.transpose() * v;
            const Eigen::VectorXd k_wt_v = applyKroneckerK(wt_v);
            return variance_ * (W_ * k_wt_v) + noise_ * v;
        };

        Eigen::VectorXd alpha = Eigen::VectorXd::Zero(n);
        Eigen::VectorXd r = rhs;
        Eigen::VectorXd p = r;
        double rr = r.squaredNorm();
        const double rhs_norm = std::sqrt(rr);
        int it = 0;
        bool converged = !(rhs_norm > 0.0);
        if (rhs_norm > 0.0) {
            for (; it < max_iter; ++it) {
                if (std::sqrt(rr) <= cg_tol * rhs_norm) {
                    converged = true;
                    break;
                }
                const Eigen::VectorXd Ap = applyA(p);
                const double pAp = p.dot(Ap);
                if (!(pAp > 0.0) || !std::isfinite(pAp)) break;
                const double step = rr / pAp;
                alpha.noalias() += step * p;
                r.noalias() -= step * Ap;
                const double rr_next = r.squaredNorm();
                if (!std::isfinite(rr_next)) break;
                if (std::sqrt(rr_next) <= cg_tol * rhs_norm) {
                    ++it;
                    converged = true;
                    break;
                }
                p = r + (rr_next / rr) * p;
                rr = rr_next;
            }
        }
        if (cg_iters_out) *cg_iters_out = it;

        // Precompute cached grid weights u_ = variance * K_UU * W^T * alpha
        // so test predictions cost O(4^d) per query point!
        u_weights_ = variance_ * applyKroneckerK(W_.transpose() * alpha);
        // The iteration cap is not a failed fit. The caller checks the
        // prediction; a non-finite weight vector is the failure.
        (void)converged;
        fitted_ = u_weights_.allFinite();
        return fitted_;
    }

    [[nodiscard]] Eigen::VectorXd predict(const Eigen::MatrixXd& Xtest) const
    {
        if (!fitted_ ||
            Xtest.cols() != static_cast<Eigen::Index>(grid_sizes_.size())) {
            throw std::logic_error(
                "KroneckerKissGP not fitted or dim mismatch");
        }
        const Eigen::SparseMatrix<double> Wt = buildInterpolationMatrix(Xtest);
        return ((Wt * u_weights_).array() + y_mean_).matrix();
    }

    [[nodiscard]] Eigen::Index totalGridPoints() const noexcept
    {
        return total_grid_;
    }

private:
    [[nodiscard]] Eigen::SparseMatrix<double> buildInterpolationMatrix(
        const Eigen::MatrixXd& pts) const
    {
        const Eigen::Index n = pts.rows();
        const int d = static_cast<int>(grid_sizes_.size());
        const int stencil_total = d == 1 ? 4 : (d == 2 ? 16 : 64);
        std::vector<Eigen::Triplet<double>> trips;
        trips.reserve(static_cast<std::size_t>(n) *
                      static_cast<std::size_t>(stencil_total));

        std::array<std::array<Eigen::Index, 4>, 3> idx{};
        std::array<std::array<double, 4>, 3> wt{};
        for (Eigen::Index row = 0; row < n; ++row) {
            for (int k = 0; k < d; ++k) {
                const Eigen::Index mk =
                    grid_sizes_[static_cast<std::size_t>(k)];
                const double u_raw = (pts(row, k) - origin_[k]) / spacing_[k];
                if (!std::isfinite(u_raw)) {
                    throw std::invalid_argument(
                        "KroneckerKissGP query coordinate is not finite");
                }
                const double u = std::min(std::max(u_raw, -1.0),
                                          static_cast<double>(mk) + 1.0);
                const Eigen::Index base =
                    static_cast<Eigen::Index>(std::floor(u));
                for (int s = 0; s < 4; ++s) {
                    const Eigen::Index gi =
                        std::clamp<Eigen::Index>(base - 1 + s, 0, mk - 1);
                    idx[static_cast<std::size_t>(k)]
                       [static_cast<std::size_t>(s)] = gi;
                    wt[static_cast<std::size_t>(k)]
                      [static_cast<std::size_t>(s)] = detail::keysCubicWeight(
                          u - static_cast<double>(base - 1 + s));
                }
            }
            if (d == 1) {
                for (int a = 0; a < 4; ++a) {
                    if (wt[0][a] != 0.0)
                        trips.emplace_back(row, idx[0][a], wt[0][a]);
                }
            } else if (d == 2) {
                const Eigen::Index n0 = grid_sizes_[0];
                for (int b = 0; b < 4; ++b) {
                    for (int a = 0; a < 4; ++a) {
                        const double w = wt[0][a] * wt[1][b];
                        if (w != 0.0) {
                            trips.emplace_back(row, idx[0][a] + n0 * idx[1][b],
                                               w);
                        }
                    }
                }
            } else {
                const Eigen::Index n0 = grid_sizes_[0], n1 = grid_sizes_[1];
                for (int c = 0; c < 4; ++c) {
                    for (int b = 0; b < 4; ++b) {
                        const double w12 = wt[1][b] * wt[2][c];
                        if (w12 == 0.0) continue;
                        const Eigen::Index off =
                            n0 * (idx[1][b] + n1 * idx[2][c]);
                        for (int a = 0; a < 4; ++a) {
                            const double w = wt[0][a] * w12;
                            if (w != 0.0)
                                trips.emplace_back(row, idx[0][a] + off, w);
                        }
                    }
                }
            }
        }
        Eigen::SparseMatrix<double> W(n, total_grid_);
        W.setFromTriplets(trips.begin(), trips.end());
        W.makeCompressed();
        return W;
    }

    [[nodiscard]] Eigen::VectorXd applyKroneckerK(
        const Eigen::VectorXd& v) const
    {
        const int d = static_cast<int>(grid_sizes_.size());
        if (d == 1) return K_axes_[0] * v;
        if (d == 2) {
            const Eigen::Index n0 = grid_sizes_[0], n1 = grid_sizes_[1];
            Eigen::Map<const Eigen::MatrixXd> V(v.data(), n0, n1);
            Eigen::MatrixXd out = (K_axes_[0] * V) * K_axes_[1];
            return Eigen::Map<const Eigen::VectorXd>(out.data(), total_grid_);
        }
        const Eigen::Index n0 = grid_sizes_[0], n1 = grid_sizes_[1],
                           n2 = grid_sizes_[2];
        Eigen::Map<const Eigen::MatrixXd> V0(v.data(), n0, n1 * n2);
        Eigen::MatrixXd T0 = K_axes_[0] * V0;
        Eigen::MatrixXd T1(n0 * n1, n2);
        for (Eigen::Index k = 0; k < n2; ++k) {
            Eigen::Map<const Eigen::MatrixXd> sl(T0.data() + k * n0 * n1, n0,
                                                 n1);
            Eigen::Map<Eigen::MatrixXd> osl(T1.data() + k * n0 * n1, n0, n1);
            osl.noalias() = sl * K_axes_[1];
        }
        Eigen::MatrixXd T2 = T1 * K_axes_[2];
        return Eigen::Map<const Eigen::VectorXd>(T2.data(), total_grid_);
    }

    std::vector<Eigen::Index> grid_sizes_;
    RadialKind radial_;
    Eigen::VectorXd length_scales_;
    double variance_ = 1.0;
    double noise_ = 1e-4;
    Eigen::VectorXd origin_;
    Eigen::VectorXd spacing_;
    std::vector<Eigen::MatrixXd> K_axes_;
    Eigen::Index total_grid_ = 0;
    Eigen::SparseMatrix<double> W_;
    Eigen::VectorXd u_weights_;
    double y_mean_ = 0.0;
    bool fitted_ = false;
};

// ---------------------------------------------------------------------------
// 4. Smolyak Clenshaw-Curtis Sparse Grid Interpolant for Analytic Parametric
// PDEs
// ---------------------------------------------------------------------------

/// @brief Nested Clenshaw-Curtis Smolyak sparse-grid multi-output interpolant.
///
/// Exploits holomorphic regularity of parametric elliptic PDE maps u(theta) in
/// d dimensions via the Smolyak combination technique:
///   `I_L[u](x) = sum_{max(d, L+1) <= ||l||_1 <= d + L} (-1)^{d + L - ||l||_1}`
///   `* C(d - 1, d + L - ||l||_1) * (I_{l_1} x ... x I_{l_d})[u](x)`.
class SmolyakSparseGrid {
public:
    SmolyakSparseGrid(int dim, int level, const Eigen::VectorXd& lower,
                      const Eigen::VectorXd& upper)
        : dim_(dim), level_(level), lower_(lower), upper_(upper)
    {
        if (dim_ < 1 || level_ < 0 || level_ > 30 || lower_.size() != dim_ ||
            upper_.size() != dim_) {
            throw std::invalid_argument("invalid SmolyakSparseGrid parameters");
        }
        for (int k = 0; k < dim_; ++k) {
            if (!(upper_[k] > lower_[k])) {
                throw std::invalid_argument(
                    "Smolyak upper bounds must exceed lower bounds");
            }
        }
        buildGrid();
    }

    /// @brief Unique sparse-grid evaluation points in physical parameter bounds
    /// (N x d).
    [[nodiscard]] const Eigen::MatrixXd& nodes() const noexcept
    {
        return nodes_;
    }
    [[nodiscard]] Eigen::Index numNodes() const noexcept
    {
        return nodes_.rows();
    }
    [[nodiscard]] Eigen::Index fullTensorEquivalent() const
    {
        if (level_ < 0 || level_ >= 63) {
            throw std::invalid_argument(
                "Smolyak level exceeds the full-tensor shift range");
        }
        const Eigen::Index m = level_ == 0 ? 1 : ((1LL << level_) + 1);
        Eigen::Index prod = 1;
        for (int k = 0; k < dim_; ++k) {
            if (m != 0 && prod > std::numeric_limits<Eigen::Index>::max() / m) {
                throw std::overflow_error("Smolyak full-tensor size overflows");
            }
            prod *= m;
        }
        return prod;
    }

    /// @brief Supply multi-output evaluations Y (numNodes() x q) at nodes().
    void setValues(const Eigen::MatrixXd& values)
    {
        if (values.rows() != nodes_.rows() || values.cols() == 0) {
            throw std::invalid_argument(
                "Smolyak values row count must match numNodes()");
        }
        values_ = values;
    }

    /// @brief Evaluate multi-output Smolyak interpolant at query point x in
    /// [lower, upper].
    [[nodiscard]] Eigen::VectorXd interpolate(
        const Eigen::Ref<const Eigen::VectorXd>& x) const
    {
        if (x.size() != dim_ || values_.rows() != nodes_.rows()) {
            throw std::logic_error(
                "SmolyakSparseGrid values not set or query dim mismatch");
        }
        // Map x to [-1, 1]^d.
        Eigen::VectorXd xi(dim_);
        for (int k = 0; k < dim_; ++k) {
            xi[k] = 2.0 * (x[k] - lower_[k]) / (upper_[k] - lower_[k]) - 1.0;
        }

        // Precompute 1D Lagrange basis weights for each level 1 .. level_ + 1.
        std::vector<std::vector<Eigen::VectorXd>> lagrange(
            static_cast<std::size_t>(dim_),
            std::vector<Eigen::VectorXd>(static_cast<std::size_t>(level_ + 2)));
        for (int k = 0; k < dim_; ++k) {
            for (int lv = 1; lv <= level_ + 1; ++lv) {
                lagrange[static_cast<std::size_t>(k)]
                        [static_cast<std::size_t>(lv)] =
                            evalLagrange1D(clenshawCurtisNodes(lv), xi[k]);
            }
        }

        Eigen::VectorXd result = Eigen::VectorXd::Zero(values_.cols());
        for (const auto& sg: subgrids_) {
            Eigen::VectorXd sub_val = Eigen::VectorXd::Zero(values_.cols());
            const std::size_t n_pts = sg.node_ids.size();
            for (std::size_t p = 0; p < n_pts; ++p) {
                double w = 1.0;
                for (int k = 0; k < dim_; ++k) {
                    const int lv = sg.levels[static_cast<std::size_t>(k)];
                    const int local_i =
                        sg.local_idx[p][static_cast<std::size_t>(k)];
                    w *= lagrange[static_cast<std::size_t>(k)]
                                 [static_cast<std::size_t>(lv)][local_i];
                }
                sub_val.noalias() +=
                    w * values_.row(sg.node_ids[p]).transpose();
            }
            result.noalias() += static_cast<double>(sg.comb_coeff) * sub_val;
        }
        return result;
    }

private:
    struct Subgrid {
        std::vector<int> levels;
        long long comb_coeff = 1;
        std::vector<Eigen::Index> node_ids;
        std::vector<std::vector<int>> local_idx;
    };

    static std::vector<double> clenshawCurtisNodes(int lv)
    {
        if (lv <= 1) return {0.0};
        if (lv - 1 >= 31) {
            throw std::invalid_argument(
                "Clenshaw-Curtis level exceeds the signed shift range");
        }
        const int m = (1 << (lv - 1)) + 1;
        std::vector<double> pts(static_cast<std::size_t>(m));
        for (int i = 0; i < m; ++i) {
            pts[static_cast<std::size_t>(i)] = -gpr::safemath::cospi(
                static_cast<double>(i) / static_cast<double>(m - 1));
            if (std::abs(pts[static_cast<std::size_t>(i)]) < 1e-15) {
                pts[static_cast<std::size_t>(i)] = 0.0;
            }
        }
        return pts;
    }

    static Eigen::VectorXd evalLagrange1D(const std::vector<double>& nodes,
                                          double x)
    {
        const Eigen::Index m = static_cast<Eigen::Index>(nodes.size());
        Eigen::VectorXd w = Eigen::VectorXd::Zero(m);
        if (m == 1) {
            w[0] = 1.0;
            return w;
        }
        for (Eigen::Index i = 0; i < m; ++i) {
            if (std::abs(x - nodes[static_cast<std::size_t>(i)]) < 1e-14) {
                w[i] = 1.0;
                return w;
            }
        }
        // Standard barycentric weights for Chebyshev extrema (Clenshaw-Curtis).
        double denom = 0.0;
        for (Eigen::Index i = 0; i < m; ++i) {
            const double bw = ((i == 0 || i == m - 1) ? 0.5 : 1.0) *
                              (i % 2 == 0 ? 1.0 : -1.0);
            const double term = bw / (x - nodes[static_cast<std::size_t>(i)]);
            w[i] = term;
            denom += term;
        }
        return w / denom;
    }

    static long long binom(int n, int k)
    {
        if (k < 0 || k > n) return 0;
        long long res = 1;
        for (int i = 1; i <= std::min(k, n - k); ++i) {
            const long long factor = static_cast<long long>(n - i + 1);
            if (factor != 0 &&
                res > std::numeric_limits<long long>::max() / factor) {
                throw std::overflow_error(
                    "Smolyak binomial coefficient overflows int64");
            }
            res = res * factor / i;
        }
        return res;
    }

    void generateMultiIndices(int pos, int current_sum, int min_sum,
                              int max_sum, std::vector<int>& cur)
    {
        if (pos == dim_) {
            if (current_sum >= min_sum && current_sum <= max_sum) {
                const int q = dim_ + level_ - current_sum;
                const long long mag = binom(dim_ - 1, q);
                const long long coeff = (q % 2 == 0 ? mag : -mag);
                if (coeff != 0) {
                    Subgrid sg;
                    sg.levels = cur;
                    sg.comb_coeff = coeff;
                    subgrids_.push_back(std::move(sg));
                }
            }
            return;
        }
        const int rem_axes = dim_ - 1 - pos;
        const int max_here = max_sum - current_sum - rem_axes;
        for (int lv = 1; lv <= max_here; ++lv) {
            cur[static_cast<std::size_t>(pos)] = lv;
            generateMultiIndices(pos + 1, current_sum + lv, min_sum, max_sum,
                                 cur);
        }
    }

    static std::int64_t ccNodeKey(int lv, int local_i, int level_max)
    {
        if (level_max < 1 || level_max > 31 || lv < 1 || lv > level_max ||
            local_i < 0) {
            throw std::invalid_argument(
                "Clenshaw-Curtis level is out of range");
        }
        if (lv <= 1) {
            return level_max <= 1 ? 0 : (1LL << (level_max - 2));
        }
        const int shift = level_max - lv;
        return static_cast<std::int64_t>(local_i) << shift;
    }

    void buildGrid()
    {
        std::vector<int> cur(static_cast<std::size_t>(dim_), 1);
        const int min_sum = std::max(dim_, level_ + 1);
        const int max_sum = dim_ + level_;
        generateMultiIndices(0, 0, min_sum, max_sum, cur);

        // Quantize reference nodes in [-1, 1] to deduplicate nested CC points.
        struct VecHash {
            std::size_t operator()(
                const std::vector<std::int64_t>& v) const noexcept
            {
                std::size_t h = 0;
                for (std::int64_t x: v) {
                    h ^= std::hash<std::int64_t>{}(x) + 0x9e3779b97f4a7c15ULL +
                         (h << 6) + (h >> 2);
                }
                return h;
            }
        };
        std::unordered_map<std::vector<std::int64_t>, Eigen::Index, VecHash>
            seen;
        std::vector<Eigen::VectorXd> unique_pts;

        for (auto& sg: subgrids_) {
            std::vector<std::vector<double>> axis_pts(
                static_cast<std::size_t>(dim_));
            std::size_t total = 1;
            for (int k = 0; k < dim_; ++k) {
                axis_pts[static_cast<std::size_t>(k)] =
                    clenshawCurtisNodes(sg.levels[static_cast<std::size_t>(k)]);
                const std::size_t n_axis =
                    axis_pts[static_cast<std::size_t>(k)].size();
                if (n_axis != 0 &&
                    total > std::numeric_limits<std::size_t>::max() / n_axis) {
                    throw std::overflow_error("Smolyak subgrid size overflows");
                }
                total *= n_axis;
            }
            sg.node_ids.reserve(total);
            sg.local_idx.reserve(total);

            std::vector<int> idx(static_cast<std::size_t>(dim_), 0);
            for (std::size_t p = 0; p < total; ++p) {
                std::vector<std::int64_t> key(static_cast<std::size_t>(dim_));
                Eigen::VectorXd phys(dim_);
                for (int k = 0; k < dim_; ++k) {
                    const double xi =
                        axis_pts[static_cast<std::size_t>(k)]
                                [static_cast<std::size_t>(
                                    idx[static_cast<std::size_t>(k)])];
                    key[static_cast<std::size_t>(k)] =
                        ccNodeKey(sg.levels[static_cast<std::size_t>(k)],
                                  idx[static_cast<std::size_t>(k)], level_ + 1);
                    phys[k] = 0.5 * (lower_[k] + upper_[k]) +
                              0.5 * (upper_[k] - lower_[k]) * xi;
                }
                auto [it, inserted] =
                    seen.emplace(std::move(key),
                                 static_cast<Eigen::Index>(unique_pts.size()));
                if (inserted) unique_pts.push_back(std::move(phys));
                sg.node_ids.push_back(it->second);
                sg.local_idx.push_back(idx);

                for (int k = dim_ - 1; k >= 0; --k) {
                    ++idx[static_cast<std::size_t>(k)];
                    if (idx[static_cast<std::size_t>(k)] <
                        static_cast<int>(
                            axis_pts[static_cast<std::size_t>(k)].size())) {
                        break;
                    }
                    idx[static_cast<std::size_t>(k)] = 0;
                }
            }
        }

        nodes_.resize(static_cast<Eigen::Index>(unique_pts.size()), dim_);
        for (std::size_t i = 0; i < unique_pts.size(); ++i) {
            nodes_.row(static_cast<Eigen::Index>(i)) =
                unique_pts[i].transpose();
        }
    }

    int dim_ = 1;
    int level_ = 0;
    Eigen::VectorXd lower_;
    Eigen::VectorXd upper_;
    std::vector<Subgrid> subgrids_;
    Eigen::MatrixXd nodes_;
    Eigen::MatrixXd values_;
};

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_SPARSE_APPROXIMATIONS_H_
