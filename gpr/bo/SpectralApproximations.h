// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file SpectralApproximations.h
 * @brief Spectral, low-rank, and tensor-product SPDE approximations for
 * continuum PDE, finite-volume (FVM), spectral finite-element (GLL-SEM), and
 * isogeometric (IGA) Gaussian processes.
 *
 * Implements three families that excel on smooth continuum PDE manifolds and
 * structured discretizations (even where molecular PES approximations
 * struggle):
 *   1. OrthogonalSpectralFeatures + SpectralFeatureGP (Yu et al. 2016 ORFF +
 *      trig-paired Bochner features for SE, Matern-3/2, Matern-5/2, Rational
 *      Quadratic, and Spectral Mixture kernels),
 *   2. PivotedNystromGP (complete pivoted Cholesky Nystrom low-rank
 * multi-output GP for any ComposableKernel),
 *   3. KroneckerSpdeField (exact O(N sum_k n_k) Matern SPDE GMRF solves,
 *      log-determinants, marginal variances, sampling, and matrix-free PCG
 *      spatial GP regression on 1D/2D/3D tensor-product FVM, Gauss-Lobatto
 *      spectral element, and clamped B-spline spaces).
 */

#ifndef GPR_BO_SPECTRAL_APPROXIMATIONS_H_
#define GPR_BO_SPECTRAL_APPROXIMATIONS_H_

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/bo/ComposableKernel.h"
#include "gpr/linalg/SafeMath.h"

namespace gpr {
namespace bo {

// ---------------------------------------------------------------------------
// 1. Orthogonal Random Fourier Features (ORFF) for stationary Bochner kernels
// ---------------------------------------------------------------------------

enum class SpectralKernelKind {
    SquaredExponential,
    Matern32,
    Matern52,
    RationalQuadratic,
};

/// @brief Trig-paired Orthogonal Random Fourier Features (ORFF).
///
/// Uses QR-orthogonalized Gaussian frequency blocks scaled by chi_d radii
/// (Yu et al., NeurIPS 2016) and Bochner scale mixtures for Matern-3/2,
/// Matern-5/2 (Student-t spectral density), and Rational Quadratic (Gamma
/// spectral density). Emits 2 * n_pairs paired [cos(w^T x), sin(w^T x)]
/// features so k_hat(x, x) == signal_variance identically.
class OrthogonalSpectralFeatures {
public:
    OrthogonalSpectralFeatures(Eigen::Index input_dim, Eigen::Index n_pairs,
                               SpectralKernelKind kind,
                               Eigen::VectorXd length_scales,
                               double signal_variance = 1.0,
                               double rq_alpha = 1.0,
                               std::uint64_t seed = 0x50ec7a1ULL)
        : input_dim_(input_dim),
          n_pairs_(n_pairs),
          kind_(kind),
          length_scales_(std::move(length_scales)),
          signal_variance_(signal_variance),
          rq_alpha_(rq_alpha),
          seed_(seed)
    {
        if (input_dim_ <= 0 || n_pairs_ <= 0) {
            throw std::invalid_argument(
                "ORFF input_dim and n_pairs must be positive");
        }
        if (!(signal_variance_ > 0.0) || !std::isfinite(signal_variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
        if (length_scales_.size() == 1 && input_dim_ > 1) {
            length_scales_ =
                Eigen::VectorXd::Constant(input_dim_, length_scales_[0]);
        }
        if (length_scales_.size() != input_dim_) {
            throw std::invalid_argument(
                "ORFF length scales must match input_dim");
        }
        for (Eigen::Index d = 0; d < input_dim_; ++d) {
            if (!(length_scales_[d] > 0.0) ||
                !std::isfinite(length_scales_[d])) {
                throw std::invalid_argument("length scale must be positive");
            }
        }
        if (kind_ == SpectralKernelKind::RationalQuadratic &&
            (!(rq_alpha_ > 0.0) || !std::isfinite(rq_alpha_))) {
            throw std::invalid_argument(
                "rational quadratic alpha must be positive");
        }
        generateFrequencies();
    }

    /// @brief Construct ORFF directly from a Wilson-Adams
    /// SpectralMixtureKernel.
    static OrthogonalSpectralFeatures fromSpectralMixture(
        Eigen::Index input_dim, Eigen::Index n_pairs,
        const SpectralMixtureKernel& sm, std::uint64_t seed = 0x50ec7a1ULL)
    {
        if (input_dim <= 0 || n_pairs <= 0) {
            throw std::invalid_argument(
                "ORFF input_dim and n_pairs must be positive");
        }
        const auto& comps = sm.components();
        double total_w = 0.0;
        for (const auto& c: comps) {
            if (!(c.weight >= 0.0) || !std::isfinite(c.weight)) {
                throw std::invalid_argument(
                    "spectral mixture weights must be nonnegative");
            }
            total_w += c.weight;
        }
        if (!(total_w > 0.0) || !std::isfinite(total_w)) {
            throw std::invalid_argument(
                "spectral mixture weights must have positive sum");
        }

        OrthogonalSpectralFeatures out;
        out.input_dim_ = input_dim;
        out.n_pairs_ = n_pairs;
        out.kind_ = SpectralKernelKind::SquaredExponential;
        out.signal_variance_ = total_w;
        out.seed_ = seed;
        out.omega_.resize(n_pairs, input_dim);

        std::mt19937_64 rng(seed);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<double> probs;
        probs.reserve(comps.size());
        for (const auto& c: comps)
            probs.push_back(c.weight / total_w);
        std::discrete_distribution<std::size_t> comp_dist(probs.begin(),
                                                          probs.end());

        const double two_pi = 2.0 * std::acos(-1.0);
        for (Eigen::Index r = 0; r < n_pairs; ++r) {
            const auto& c = comps[comp_dist(rng)];
            for (Eigen::Index d = 0; d < input_dim; ++d) {
                if ((c.mean.size() != 1 && d >= c.mean.size()) ||
                    (c.variance.size() != 1 && d >= c.variance.size())) {
                    throw std::invalid_argument(
                        "spectral mixture component dimension mismatch");
                }
                const double mu = c.mean.size() == 1 ? c.mean[0] : c.mean[d];
                const double v =
                    c.variance.size() == 1 ? c.variance[0] : c.variance[d];
                if (!(v >= 0.0) || !std::isfinite(v) || !std::isfinite(mu)) {
                    throw std::invalid_argument(
                        "spectral mixture mean and variance must be finite");
                }
                out.omega_(r, d) = two_pi * (mu + std::sqrt(v) * normal(rng));
            }
        }
        return out;
    }

    [[nodiscard]] Eigen::Index featureDim() const noexcept
    {
        return 2 * n_pairs_;
    }

    [[nodiscard]] Eigen::Index inputDim() const noexcept
    {
        return input_dim_;
    }

    /// @brief Evaluate feature matrix Phi (n x 2*n_pairs) for row-major inputs
    /// X.
    [[nodiscard]] Eigen::MatrixXd transform(
        const Eigen::Ref<const Eigen::MatrixXd>& X) const
    {
        if (X.cols() != input_dim_) {
            throw std::invalid_argument("ORFF input dimension mismatch");
        }
        const Eigen::MatrixXd proj = X * omega_.transpose();
        const double scale =
            std::sqrt(signal_variance_ / static_cast<double>(n_pairs_));
        Eigen::MatrixXd phi(X.rows(), 2 * n_pairs_);
        phi.leftCols(n_pairs_) = scale * proj.array().cos().matrix();
        phi.rightCols(n_pairs_) = scale * proj.array().sin().matrix();
        return phi;
    }

    [[nodiscard]] Eigen::MatrixXd approximateKernel(
        const Eigen::Ref<const Eigen::MatrixXd>& left,
        const Eigen::Ref<const Eigen::MatrixXd>& right) const
    {
        return transform(left) * transform(right).transpose();
    }

private:
    OrthogonalSpectralFeatures() = default;

    void generateFrequencies()
    {
        std::mt19937_64 rng(seed_);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::chi_squared_distribution<double> chi_d(
            static_cast<double>(input_dim_));

        omega_.resize(n_pairs_, input_dim_);
        const Eigen::Index d = input_dim_;
        const Eigen::Index blocks = (n_pairs_ + d - 1) / d;

        for (Eigen::Index b = 0; b < blocks; ++b) {
            Eigen::MatrixXd G(d, d);
            for (Eigen::Index i = 0; i < d; ++i) {
                for (Eigen::Index j = 0; j < d; ++j) {
                    G(i, j) = normal(rng);
                }
            }
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(G);
            Eigen::MatrixXd Q =
                qr.householderQ() * Eigen::MatrixXd::Identity(d, d);
            const Eigen::MatrixXd R =
                qr.matrixQR().triangularView<Eigen::Upper>();
            for (Eigen::Index j = 0; j < d; ++j) {
                if (R(j, j) < 0.0) Q.col(j) *= -1.0;
            }
            const Eigen::Index row_start = b * d;
            const Eigen::Index rows_here = std::min(d, n_pairs_ - row_start);
            for (Eigen::Index r = 0; r < rows_here; ++r) {
                const double s = std::sqrt(chi_d(rng));
                omega_.row(row_start + r) = s * Q.row(r);
            }
        }

        // Apply Bochner spectral mixture scaling + inverse length scales.
        if (kind_ == SpectralKernelKind::Matern32 ||
            kind_ == SpectralKernelKind::Matern52) {
            const double two_nu =
                kind_ == SpectralKernelKind::Matern32 ? 3.0 : 5.0;
            std::chi_squared_distribution<double> chi_nu(two_nu);
            for (Eigen::Index r = 0; r < n_pairs_; ++r) {
                const double scale = std::sqrt(two_nu / chi_nu(rng));
                omega_.row(r) *= scale;
            }
        } else if (kind_ == SpectralKernelKind::RationalQuadratic) {
            std::gamma_distribution<double> gamma_dist(rq_alpha_, 1.0);
            for (Eigen::Index r = 0; r < n_pairs_; ++r) {
                const double tau = gamma_dist(rng) / rq_alpha_;
                omega_.row(r) *= std::sqrt(tau);
            }
        }

        for (Eigen::Index j = 0; j < d; ++j) {
            omega_.col(j) /= length_scales_[j];
        }
    }

    Eigen::Index input_dim_ = 0;
    Eigen::Index n_pairs_ = 0;
    SpectralKernelKind kind_ = SpectralKernelKind::SquaredExponential;
    Eigen::VectorXd length_scales_;
    double signal_variance_ = 1.0;
    double rq_alpha_ = 1.0;
    std::uint64_t seed_ = 0;
    Eigen::MatrixXd omega_;  ///< n_pairs x input_dim
};

/// @brief Multi-output Bayesian linear regression in ORFF spectral feature
/// space.
///
/// Solves (Phi^T Phi + sigma_n^2 I) W = Phi^T Y in O(n D^2 + D^3) for arbitrary
/// number of output columns q (e.g. POD modes) with one shared Cholesky factor.
class SpectralFeatureGP {
public:
    explicit SpectralFeatureGP(OrthogonalSpectralFeatures features,
                               double noise_variance = 1e-8,
                               bool include_affine_basis = true)
        : features_(std::move(features)),
          noise_variance_(noise_variance),
          include_affine_(include_affine_basis)
    {
        if (!(noise_variance_ > 0.0) || !std::isfinite(noise_variance_)) {
            throw std::invalid_argument("noise variance must be positive");
        }
    }

    bool fit(const Eigen::Ref<const Eigen::MatrixXd>& X,
             const Eigen::Ref<const Eigen::MatrixXd>& Y)
    {
        if (X.rows() == 0 || X.rows() != Y.rows() || Y.cols() == 0) {
            throw std::invalid_argument(
                "invalid training shapes for SpectralFeatureGP");
        }
        const Eigen::MatrixXd Phi = designMatrix(X);
        fitted_ = false;
        const Eigen::Index n = Phi.rows();
        const Eigen::Index cols = Phi.cols();
        if (cols <= 0 || !Phi.allFinite() || !Y.allFinite()) return false;
        const double sigma = std::sqrt(noise_variance_);
        if (!(sigma > 0.0) || !std::isfinite(sigma)) return false;
        // R from QR([Phi; sigma I]) satisfies R^T R = Phi^T Phi + sigma^2 I
        // without squaring the condition number of Phi.
        Eigen::MatrixXd aug(n + cols, cols);
        aug.topRows(n) = Phi;
        aug.bottomRows(cols).setZero();
        aug.bottomRows(cols).diagonal().setConstant(sigma);
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(aug);
        Eigen::MatrixXd R = Eigen::MatrixXd(
            qr.matrixQR().topRows(cols).triangularView<Eigen::Upper>());
        for (Eigen::Index i = 0; i < cols; ++i) {
            if (R(i, i) < 0.0) R.row(i) *= -1.0;
            if (!(R(i, i) > 0.0) || !std::isfinite(R(i, i))) return false;
        }
        const Eigen::MatrixXd Pty = Phi.transpose() * Y;
        const Eigen::MatrixXd tmp =
            R.transpose().triangularView<Eigen::Lower>().solve(Pty);
        weights_ = R.triangularView<Eigen::Upper>().solve(tmp);
        if (!weights_.allFinite()) return false;
        feature_r_ = std::move(R);
        fitted_ = true;
        return true;
    }

    void predict(const Eigen::Ref<const Eigen::MatrixXd>& Xtest,
                 Eigen::MatrixXd& mean,
                 Eigen::VectorXd* latent_variance = nullptr) const
    {
        if (!fitted_) {
            throw std::logic_error("SpectralFeatureGP is not fitted");
        }
        const Eigen::MatrixXd Phi = designMatrix(Xtest);
        mean = Phi * weights_;
        if (latent_variance != nullptr) {
            // sigma_n^2 * ||R^{-T} phi||^2, R^T R = Phi^T Phi + sigma_n^2 I.
            const Eigen::MatrixXd V =
                feature_r_.transpose().triangularView<Eigen::Lower>().solve(
                    Phi.transpose());
            *latent_variance =
                noise_variance_ * V.colwise().squaredNorm().transpose();
        }
    }

private:
    Eigen::MatrixXd designMatrix(
        const Eigen::Ref<const Eigen::MatrixXd>& X) const
    {
        const Eigen::MatrixXd raw = features_.transform(X);
        if (!include_affine_) return raw;
        const Eigen::Index n = X.rows();
        const Eigen::Index d = X.cols();
        Eigen::MatrixXd out(n, raw.cols() + 1 + d);
        out.leftCols(raw.cols()) = raw;
        out.col(raw.cols()).setOnes();
        out.rightCols(d) = X;
        return out;
    }

    OrthogonalSpectralFeatures features_;
    double noise_variance_ = 1e-8;
    bool include_affine_ = true;
    Eigen::MatrixXd feature_r_;
    Eigen::MatrixXd weights_;
    bool fitted_ = false;
};

// ---------------------------------------------------------------------------
// 2. Pivoted-Cholesky Low-Rank Nystrom Multi-Output GP
// ---------------------------------------------------------------------------

/// @brief Spectral low-rank Nystrom GP built via complete pivoted Cholesky.
///
/// Works for any CovarianceKernel and solves multi-output regression in
/// O(n m^2 + m^3) via the Woodbury identity. On analytic PDE manifolds whose
/// kernel spectra decay super-exponentially, achieves machine-level accuracy
/// at small rank m << n.
template <CovarianceKernel Kernel>
class PivotedNystromGP {
public:
    explicit PivotedNystromGP(Kernel kernel, double noise_variance = 1e-8,
                              Eigen::Index max_rank = 64,
                              double trace_tol = 1e-10)
        : kernel_(std::move(kernel)),
          noise_variance_(noise_variance),
          max_rank_(max_rank),
          trace_tol_(trace_tol)
    {
        if (!(noise_variance_ > 0.0) || !std::isfinite(noise_variance_)) {
            throw std::invalid_argument("noise variance must be positive");
        }
        if (max_rank_ <= 0) {
            throw std::invalid_argument("max_rank must be positive");
        }
        if (!(trace_tol_ >= 0.0) || !std::isfinite(trace_tol_)) {
            throw std::invalid_argument("trace_tol must be nonnegative");
        }
    }

    bool fit(const Eigen::Ref<const Eigen::MatrixXd>& X,
             const Eigen::Ref<const Eigen::MatrixXd>& Y)
    {
        const Eigen::Index n = X.rows();
        if (n == 0 || Y.rows() != n || Y.cols() == 0) {
            throw std::invalid_argument(
                "invalid training shapes for PivotedNystromGP");
        }
        fitted_ = false;
        const Eigen::Index r_cap = std::min(n, max_rank_);
        Eigen::VectorXd diag_rem(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            diag_rem[i] = kernel_.covariance(X.row(i), X.row(i));
        }
        const double total_trace = std::max(1e-300, diag_rem.sum());

        Eigen::MatrixXd F = Eigen::MatrixXd::Zero(n, r_cap);
        pivots_.clear();
        pivots_.reserve(static_cast<std::size_t>(r_cap));

        Eigen::Index rank = 0;
        for (Eigen::Index step = 0; step < r_cap; ++step) {
            Eigen::Index p = 0;
            const double max_d = diag_rem.maxCoeff(&p);
            if (!(max_d > 1e-14) ||
                diag_rem.cwiseMax(0.0).sum() <= trace_tol_ * total_trace) {
                break;
            }
            const double inv_sqrt = 1.0 / std::sqrt(max_d);
            Eigen::VectorXd col(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                col[i] = kernel_.covariance(X.row(i), X.row(p));
            }
            if (rank > 0) {
                col.noalias() -=
                    F.leftCols(rank) * F.row(p).head(rank).transpose();
            }
            col *= inv_sqrt;
            F.col(rank) = col;
            diag_rem.array() -= col.array().square();
            diag_rem[p] = 0.0;
            pivots_.push_back(p);
            ++rank;
        }
        if (rank == 0) return false;

        // Extract inducing points U = X[pivots_] and exact Cholesky L_UU.
        U_.resize(rank, X.cols());
        for (Eigen::Index j = 0; j < rank; ++j) {
            U_.row(j) = X.row(pivots_[static_cast<std::size_t>(j)]);
        }
        Eigen::MatrixXd K_uu(rank, rank);
        for (Eigen::Index j = 0; j < rank; ++j) {
            for (Eigen::Index i = j; i < rank; ++i) {
                const double v = kernel_.covariance(U_.row(i), U_.row(j));
                K_uu(i, j) = v;
                K_uu(j, i) = v;
            }
            K_uu(j, j) += 1e-13;
        }
        Eigen::LLT<Eigen::MatrixXd> uu_llt(K_uu);
        if (uu_llt.info() != Eigen::Success) return false;
        L_uu_ = uu_llt.matrixL();

        // Nystrom factor Phi = K_{XU} L_UU^{-T} (n x rank).
        Eigen::MatrixXd K_xu(n, rank);
        for (Eigen::Index j = 0; j < rank; ++j) {
            for (Eigen::Index i = 0; i < n; ++i) {
                K_xu(i, j) = kernel_.covariance(X.row(i), U_.row(j));
            }
        }
        const Eigen::MatrixXd Phi = L_uu_.triangularView<Eigen::Lower>()
                                        .solve(K_xu.transpose())
                                        .transpose();

        // Center target columns so low-rank Nystrom never shrinks non-zero
        // means toward 0.
        y_mean_ = Y.colwise().mean();
        const Eigen::MatrixXd Y_centered = Y.rowwise() - y_mean_;

        // Solve (Phi^T Phi + sigma_n^2 I) W = Phi^T Y_centered from the
        // augmented QR factor so the Gram matrix is never squared.
        const Eigen::Index cols = Phi.cols();
        const double sigma = std::sqrt(noise_variance_);
        if (cols <= 0 || !(sigma > 0.0) || !std::isfinite(sigma) ||
            !Phi.allFinite() || !Y_centered.allFinite()) {
            return false;
        }
        Eigen::MatrixXd aug(n + cols, cols);
        aug.topRows(n) = Phi;
        aug.bottomRows(cols).setZero();
        aug.bottomRows(cols).diagonal().setConstant(sigma);
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(aug);
        Eigen::MatrixXd R = Eigen::MatrixXd(
            qr.matrixQR().topRows(cols).triangularView<Eigen::Upper>());
        for (Eigen::Index i = 0; i < cols; ++i) {
            if (R(i, i) < 0.0) R.row(i) *= -1.0;
            if (!(R(i, i) > 0.0) || !std::isfinite(R(i, i))) return false;
        }
        const Eigen::MatrixXd Pty = Phi.transpose() * Y_centered;
        const Eigen::MatrixXd tmp =
            R.transpose().triangularView<Eigen::Lower>().solve(Pty);
        W_ = R.triangularView<Eigen::Upper>().solve(tmp);
        if (!W_.allFinite()) return false;
        M_r_ = std::move(R);
        rank_ = rank;
        residual_trace_ratio_ =
            std::max(0.0, diag_rem.cwiseMax(0.0).sum()) / total_trace;
        fitted_ = true;
        return true;
    }

    void predict(const Eigen::Ref<const Eigen::MatrixXd>& Xtest,
                 Eigen::MatrixXd& mean,
                 Eigen::VectorXd* latent_variance = nullptr) const
    {
        if (!fitted_) {
            throw std::logic_error("PivotedNystromGP is not fitted");
        }
        const Eigen::Index m = Xtest.rows();
        Eigen::MatrixXd K_tu(m, rank_);
        for (Eigen::Index j = 0; j < rank_; ++j) {
            for (Eigen::Index i = 0; i < m; ++i) {
                K_tu(i, j) = kernel_.covariance(Xtest.row(i), U_.row(j));
            }
        }
        const Eigen::MatrixXd Phi_t = L_uu_.triangularView<Eigen::Lower>()
                                          .solve(K_tu.transpose())
                                          .transpose();
        mean = (Phi_t * W_).rowwise() + y_mean_;
        if (latent_variance != nullptr) {
            const Eigen::MatrixXd V =
                M_r_.transpose().triangularView<Eigen::Lower>().solve(
                    Phi_t.transpose());
            latent_variance->resize(m);
            for (Eigen::Index i = 0; i < m; ++i) {
                const double k_tt =
                    kernel_.covariance(Xtest.row(i), Xtest.row(i));
                const double nystrom_proj = Phi_t.row(i).squaredNorm();
                const double posterior =
                    noise_variance_ * V.col(i).squaredNorm();
                // (k_tt - proj) + posterior keeps the small posterior term
                // when proj and k_tt are both large.
                (*latent_variance)[i] =
                    std::max(0.0, (k_tt - nystrom_proj) + posterior);
            }
        }
    }

    [[nodiscard]] Eigen::Index rank() const noexcept
    {
        return rank_;
    }
    [[nodiscard]] double residualTraceRatio() const noexcept
    {
        return residual_trace_ratio_;
    }

private:
    Kernel kernel_;
    double noise_variance_ = 1e-8;
    Eigen::Index max_rank_ = 64;
    double trace_tol_ = 1e-10;
    std::vector<Eigen::Index> pivots_;
    Eigen::MatrixXd U_;
    Eigen::MatrixXd L_uu_;
    Eigen::MatrixXd M_r_;
    Eigen::MatrixXd W_;
    Eigen::RowVectorXd y_mean_;
    Eigen::Index rank_ = 0;
    double residual_trace_ratio_ = 1.0;
    bool fitted_ = false;
};

// ---------------------------------------------------------------------------
// 3. Exact Kronecker Tensor-Product SPDE Matern Field (FVM, GLL-SEM, IGA)
// ---------------------------------------------------------------------------

enum class AxisBoundaryCondition {
    Neumann,
    Dirichlet,
};

/// @brief 1D mass and stiffness matrices (M, K) for one tensor-product axis.
struct AxisOperators1D {
    Eigen::MatrixXd mass;       ///< SPD mass matrix M_k (n_k x n_k)
    Eigen::MatrixXd stiffness;  ///< Symmetric PSD stiffness K_k (n_k x n_k)
    Eigen::VectorXd coords;     ///< Cell centers or nodal/Greville coordinates
};

namespace detail {

inline double bsplineBasis(int i, int p, double x, const std::vector<double>& t)
{
    if (p == 0) {
        return (t[static_cast<std::size_t>(i)] <= x &&
                x < t[static_cast<std::size_t>(i + 1)])
                   ? 1.0
                   : 0.0;
    }
    double a = 0.0;
    const double d1 =
        t[static_cast<std::size_t>(i + p)] - t[static_cast<std::size_t>(i)];
    if (d1 > 0.0) {
        a = ((x - t[static_cast<std::size_t>(i)]) / d1) *
            bsplineBasis(i, p - 1, x, t);
    }
    double b = 0.0;
    const double d2 = t[static_cast<std::size_t>(i + p + 1)] -
                      t[static_cast<std::size_t>(i + 1)];
    if (d2 > 0.0) {
        b = ((t[static_cast<std::size_t>(i + p + 1)] - x) / d2) *
            bsplineBasis(i + 1, p - 1, x, t);
    }
    return a + b;
}

inline double bsplineDeriv(int i, int p, double x, const std::vector<double>& t)
{
    if (p == 0) return 0.0;
    double a = 0.0;
    const double d1 =
        t[static_cast<std::size_t>(i + p)] - t[static_cast<std::size_t>(i)];
    if (d1 > 0.0) {
        a = (static_cast<double>(p) / d1) * bsplineBasis(i, p - 1, x, t);
    }
    double b = 0.0;
    const double d2 = t[static_cast<std::size_t>(i + p + 1)] -
                      t[static_cast<std::size_t>(i + 1)];
    if (d2 > 0.0) {
        b = (static_cast<double>(p) / d2) * bsplineBasis(i + 1, p - 1, x, t);
    }
    return a - b;
}

/// @brief Compute q-point Gauss-Legendre rule on [-1, 1] via Golub-Welsch.
inline void gaussLegendreRule(int q, Eigen::VectorXd& nodes,
                              Eigen::VectorXd& weights)
{
    nodes.resize(q);
    weights.resize(q);
    if (q == 1) {
        nodes[0] = 0.0;
        weights[0] = 2.0;
        return;
    }
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(q, q);
    for (int i = 0; i < q - 1; ++i) {
        const double k = static_cast<double>(i + 1);
        const double beta = k / std::sqrt(4.0 * k * k - 1.0);
        J(i, i + 1) = beta;
        J(i + 1, i) = beta;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(J);
    nodes = es.eigenvalues();
    weights = 2.0 * es.eigenvectors().row(0).array().square().matrix();
}

/// @brief P_n, P'_n, and P''_n by the Bonnet recurrences.
///
/// P'_n = n (x P_n - P_{n-1}) / (x^2 - 1) is undefined at x = +/- 1.
/// The same recurrence gives P''_n without forming p*(p+1) in int.
inline void legendreValueDerivs(int n, double x, double& p, double& dp,
                                double& d2p)
{
    if (n <= 0) {
        p = 1.0;
        dp = 0.0;
        d2p = 0.0;
        return;
    }
    if (n == 1) {
        p = x;
        dp = 1.0;
        d2p = 0.0;
        return;
    }
    double p0 = 1.0, p1 = x;
    double d0 = 0.0, d1 = 1.0;
    double s0 = 0.0, s1 = 0.0;
    for (int k = 2; k <= n; ++k) {
        const double pk = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) /
                          static_cast<double>(k);
        const double dk = (2.0 * k - 1.0) * p1 + d0;
        const double sk = (2.0 * k - 1.0) * d1 + s0;
        p0 = p1;
        p1 = pk;
        d0 = d1;
        d1 = dk;
        s0 = s1;
        s1 = sk;
    }
    p = p1;
    dp = d1;
    d2p = s1;
}

/// @brief Evaluate Legendre polynomial P_n(x) and its derivative P'_n(x).
inline std::pair<double, double> legendreAndDeriv(int n, double x)
{
    double p = 0.0, dp = 0.0, d2p = 0.0;
    legendreValueDerivs(n, x, p, dp, d2p);
    return {p, dp};
}

/// @brief (p+1)-point Gauss-Lobatto-Legendre (GLL) nodes and weights on [-1,
/// 1].
inline void gaussLobattoRule(int p, Eigen::VectorXd& nodes,
                             Eigen::VectorXd& weights)
{
    if (p < 1 || p >= std::numeric_limits<int>::max()) {
        throw std::invalid_argument("GLL order must be positive and in range");
    }
    const int n = p + 1;
    nodes.resize(n);
    weights.resize(n);
    nodes[0] = -1.0;
    nodes[n - 1] = 1.0;
    for (int i = 1; i < n - 1; ++i) {
        double x = -gpr::safemath::cospi(static_cast<double>(i) /
                                         static_cast<double>(p));
        for (int it = 0; it < 30; ++it) {
            double pn = 0.0, dpn = 0.0, d2pn = 0.0;
            legendreValueDerivs(p, x, pn, dpn, d2pn);
            if (!(d2pn != 0.0) || !std::isfinite(d2pn) || !std::isfinite(dpn)) {
                break;
            }
            const double dx = dpn / d2pn;
            if (!std::isfinite(dx)) break;
            x -= dx;
            if (x > 1.0) x = 1.0;
            if (x < -1.0) x = -1.0;
            if (std::abs(dx) < 1e-15) break;
        }
        nodes[i] = x;
    }
    for (int i = 1; i < n; ++i) {
        if (!std::isfinite(nodes[i]) || !(nodes[i] > nodes[i - 1])) {
            throw std::runtime_error("GLL nodes are not strictly increasing");
        }
    }
    // p*(p+1) overflows signed int at p >= 46341 and makes weights negative.
    const double denom =
        static_cast<double>(p) * (static_cast<double>(p) + 1.0);
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        throw std::runtime_error("GLL weight denominator is not positive");
    }
    for (int i = 0; i < n; ++i) {
        if (i == 0 || i == n - 1) {
            weights[i] = 2.0 / denom;
        } else {
            double pn = 0.0, dpn = 0.0, d2pn = 0.0;
            legendreValueDerivs(p, nodes[i], pn, dpn, d2pn);
            const double pn2 = pn * pn;
            if (!(pn2 > 0.0) || !std::isfinite(pn2)) {
                throw std::runtime_error(
                    "GLL interior Legendre value vanished");
            }
            weights[i] = 2.0 / (denom * pn2);
        }
    }
}

}  // namespace detail

/// @brief Build 1D cell-centered Finite Volume (FVM) TPFA operators.
///
/// Cell volumes form an exact diagonal mass matrix M_k, so consistent mass
/// equals lumped mass with zero lumping discrepancy on any structured 1D/2D/3D
/// FVM mesh.
inline AxisOperators1D buildFvm1D(
    const std::vector<double>& cell_edges,
    AxisBoundaryCondition bc_low = AxisBoundaryCondition::Neumann,
    AxisBoundaryCondition bc_high = AxisBoundaryCondition::Neumann)
{
    if (cell_edges.size() < 2) {
        throw std::invalid_argument("FVM axis requires at least 2 cell edges");
    }
    const Eigen::Index n = static_cast<Eigen::Index>(cell_edges.size()) - 1;
    AxisOperators1D op;
    op.mass = Eigen::MatrixXd::Zero(n, n);
    op.stiffness = Eigen::MatrixXd::Zero(n, n);
    op.coords.resize(n);

    for (Eigen::Index i = 0; i < n; ++i) {
        const double h = cell_edges[static_cast<std::size_t>(i + 1)] -
                         cell_edges[static_cast<std::size_t>(i)];
        if (!(h > 0.0) || !std::isfinite(h)) {
            throw std::invalid_argument(
                "FVM cell edges must be strictly increasing");
        }
        op.mass(i, i) = h;
        op.coords[i] = 0.5 * (cell_edges[static_cast<std::size_t>(i)] +
                              cell_edges[static_cast<std::size_t>(i + 1)]);
    }
    for (Eigen::Index i = 0; i < n - 1; ++i) {
        const double t = 1.0 / (op.coords[i + 1] - op.coords[i]);
        op.stiffness(i, i) += t;
        op.stiffness(i + 1, i + 1) += t;
        op.stiffness(i, i + 1) -= t;
        op.stiffness(i + 1, i) -= t;
    }
    if (bc_low == AxisBoundaryCondition::Dirichlet) {
        op.stiffness(0, 0) += 2.0 / op.mass(0, 0);
    }
    if (bc_high == AxisBoundaryCondition::Dirichlet) {
        op.stiffness(n - 1, n - 1) += 2.0 / op.mass(n - 1, n - 1);
    }
    return op;
}

/// @brief Build 1D Gauss-Lobatto-Legendre (GLL) Spectral Finite Element
/// operators.
///
/// Matches high-order spectral finite elements (as used in featom / NekRS /
/// SEM) with exact diagonal GLL mass matrix and spectral differentiation
/// stiffness.
inline AxisOperators1D buildLobattoSpectralElement1D(
    const std::vector<double>& breaks, int order,
    AxisBoundaryCondition bc_low = AxisBoundaryCondition::Neumann,
    AxisBoundaryCondition bc_high = AxisBoundaryCondition::Neumann)
{
    if (breaks.size() < 2 || order < 1) {
        throw std::invalid_argument(
            "GLL spectral element axis requires >= 2 breaks and order >= 1");
    }
    // nelem * order is evaluated in Eigen::Index. The int product wraps
    // (for example 65536 * 65536) and the assembly then writes off the end
    // of a tiny matrix. Also reject sizes whose dense matrix cannot be
    // addressed, and reject order == INT_MAX so order + 1 fits in int.
    if (breaks.size() > static_cast<std::size_t>(
                            std::numeric_limits<Eigen::Index>::max()) ||
        order >= std::numeric_limits<int>::max()) {
        throw std::invalid_argument(
            "GLL spectral element grid dimensions overflow");
    }
    const Eigen::Index nelem = static_cast<Eigen::Index>(breaks.size() - 1);
    const Eigen::Index order_idx = static_cast<Eigen::Index>(order);
    if (nelem > (std::numeric_limits<Eigen::Index>::max() - 1) / order_idx) {
        throw std::invalid_argument(
            "GLL spectral element grid dimensions overflow");
    }
    const Eigen::Index ntotal = nelem * order_idx + 1;
    {
        const std::size_t nu = static_cast<std::size_t>(ntotal);
        const std::size_t max_s = std::numeric_limits<std::size_t>::max();
        if (nu > max_s / sizeof(double) || nu > max_s / (nu * sizeof(double))) {
            throw std::invalid_argument(
                "GLL spectral element grid dimensions overflow");
        }
    }
    Eigen::VectorXd xi, w;
    detail::gaussLobattoRule(order, xi, w);
    const int nloc = order + 1;

    // Barycentric weights lambda_j = (-1)^j * sqrt(w_j). The running product
    // overflows to infinity near order 800. Any global scale cancels in D.
    Eigen::VectorXd bary(nloc);
    for (int i = 0; i < nloc; ++i) {
        if (!(w[i] > 0.0) || !std::isfinite(w[i])) {
            throw std::runtime_error("GLL quadrature weight is not positive");
        }
        const double sign = (i % 2 == 0) ? 1.0 : -1.0;
        bary[i] = sign * std::sqrt(w[i]);
    }
    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(nloc, nloc);
    for (int i = 0; i < nloc; ++i) {
        double row_sum = 0.0;
        for (int j = 0; j < nloc; ++j) {
            if (i == j) continue;
            const double dx = xi[i] - xi[j];
            if (!(dx != 0.0) || !std::isfinite(dx)) {
                throw std::runtime_error(
                    "GLL differentiation nodes are not distinct");
            }
            D(i, j) = (bary[j] / bary[i]) / dx;
            row_sum += D(i, j);
        }
        D(i, i) = -row_sum;
    }
    const Eigen::MatrixXd Kref = D.transpose() * w.asDiagonal() * D;

    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(ntotal, ntotal);
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(ntotal, ntotal);
    Eigen::VectorXd coords(ntotal);

    for (Eigen::Index e = 0; e < nelem; ++e) {
        const double a = breaks[static_cast<std::size_t>(e)];
        const double b = breaks[static_cast<std::size_t>(e + 1)];
        const double h = b - a;
        if (!(h > 0.0) || !std::isfinite(h)) {
            throw std::invalid_argument(
                "element breaks must be strictly increasing");
        }
        const Eigen::Index base = e * order_idx;
        for (int i = 0; i < nloc; ++i) {
            coords[base + i] = 0.5 * (a + b) + 0.5 * h * xi[i];
            M(base + i, base + i) += 0.5 * h * w[i];
            for (int j = 0; j < nloc; ++j) {
                K(base + i, base + j) += (2.0 / h) * Kref(i, j);
            }
        }
    }

    const Eigen::Index i0 = bc_low == AxisBoundaryCondition::Dirichlet ? 1 : 0;
    const Eigen::Index i1 =
        bc_high == AxisBoundaryCondition::Dirichlet ? ntotal - 1 : ntotal;
    const Eigen::Index nkeep = i1 - i0;
    if (nkeep <= 0) {
        throw std::invalid_argument(
            "Dirichlet BCs removed all GLL degrees of freedom");
    }
    AxisOperators1D op;
    op.mass = M.block(i0, i0, nkeep, nkeep);
    op.stiffness = K.block(i0, i0, nkeep, nkeep);
    op.coords = coords.segment(i0, nkeep);
    return op;
}

/// @brief Build 1D clamped B-spline consistent mass and stiffness operators
/// (IGA).
inline AxisOperators1D buildBSpline1D(
    const std::vector<double>& breaks, int degree,
    AxisBoundaryCondition bc_low = AxisBoundaryCondition::Neumann,
    AxisBoundaryCondition bc_high = AxisBoundaryCondition::Neumann)
{
    if (breaks.size() < 2 || degree < 1) {
        throw std::invalid_argument(
            "B-spline axis requires >= 2 breaks and degree >= 1");
    }
    for (std::size_t i = 0; i + 1 < breaks.size(); ++i) {
        if (!(breaks[i + 1] > breaks[i]) || !std::isfinite(breaks[i])) {
            throw std::invalid_argument(
                "B-spline breaks must be strictly increasing");
        }
    }
    std::vector<double> knots;
    knots.reserve(breaks.size() + 2 * static_cast<std::size_t>(degree));
    for (int k = 0; k < degree; ++k)
        knots.push_back(breaks.front());
    for (double b: breaks)
        knots.push_back(b);
    for (int k = 0; k < degree; ++k)
        knots.push_back(breaks.back());

    if (knots.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("B-spline knot count overflows int");
    }
    const int n = static_cast<int>(knots.size()) - degree - 1;
    Eigen::VectorXd gnodes, gweights;
    detail::gaussLegendreRule(degree + 1, gnodes, gweights);

    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd v(n), dv(n);

    for (std::size_t e = 0; e + 1 < breaks.size(); ++e) {
        const double a = breaks[e];
        const double c = breaks[e + 1];
        const double half = 0.5 * (c - a);
        const double mid = 0.5 * (a + c);
        for (int q = 0; q <= degree; ++q) {
            const double x =
                std::min(mid + half * gnodes[q], breaks.back() - 1e-13);
            const double wt = half * gweights[q];
            for (int i = 0; i < n; ++i) {
                v[i] = detail::bsplineBasis(i, degree, x, knots);
                dv[i] = detail::bsplineDeriv(i, degree, x, knots);
            }
            M.noalias() += wt * (v * v.transpose());
            K.noalias() += wt * (dv * dv.transpose());
        }
    }

    // Greville abscissae as natural 1D coordinates.
    Eigen::VectorXd greville(n);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int k = 1; k <= degree; ++k) {
            s += knots[static_cast<std::size_t>(i + k)];
        }
        greville[i] = s / static_cast<double>(degree);
    }

    const int i0 = bc_low == AxisBoundaryCondition::Dirichlet ? 1 : 0;
    const int i1 = bc_high == AxisBoundaryCondition::Dirichlet ? n - 1 : n;
    const int nkeep = i1 - i0;
    if (nkeep <= 0) {
        throw std::invalid_argument(
            "Dirichlet BCs removed all B-spline degrees of freedom");
    }
    AxisOperators1D op;
    op.mass = M.block(i0, i0, nkeep, nkeep);
    op.stiffness = K.block(i0, i0, nkeep, nkeep);
    op.coords = greville.segment(i0, nkeep);
    return op;
}

/// @brief Exact Kronecker tensor-product SPDE Matern GMRF on 1D/2D/3D grids.
///
/// Represents the precision Q_alpha = tau^2 * M * (M^{-1} (kappa^2 M +
/// K))^alpha on V = V_0 x ... x V_{d-1}, where axis k may be FVM, GLL spectral
/// element, or clamped B-spline (even mixed across axes). All operations
/// execute in O(N sum_k n_k) via per-axis generalized eigenbases U_k^T M_k U_k
/// = I, K_k U_k = M_k U_k Lambda_k, with zero dense N x N assembly.
class KroneckerSpdeField {
public:
    KroneckerSpdeField(std::vector<AxisOperators1D> axes, double kappa,
                       double alpha = 2.0, double tau = 1.0)
        : kappa_(kappa), alpha_(alpha), tau_(tau)
    {
        if (axes.empty() || axes.size() > 3) {
            throw std::invalid_argument(
                "KroneckerSpdeField supports 1D, 2D, or 3D tensor spaces");
        }
        if (!(kappa_ > 0.0) || !std::isfinite(kappa_)) {
            throw std::invalid_argument("SPDE kappa must be positive");
        }
        if (!(alpha_ > 0.0) || !std::isfinite(alpha_)) {
            throw std::invalid_argument("SPDE alpha must be positive");
        }
        if (!(tau_ > 0.0) || !std::isfinite(tau_)) {
            throw std::invalid_argument("SPDE tau must be positive");
        }

        dim_ = static_cast<int>(axes.size());
        dims_.resize(static_cast<std::size_t>(dim_));
        U_.resize(static_cast<std::size_t>(dim_));
        U_sq_.resize(static_cast<std::size_t>(dim_));
        M_U_.resize(static_cast<std::size_t>(dim_));
        M_U_sq_.resize(static_cast<std::size_t>(dim_));
        lambda_.resize(static_cast<std::size_t>(dim_));
        log_det_M_axis_.resize(static_cast<std::size_t>(dim_));

        total_dofs_ = 1;
        for (int k = 0; k < dim_; ++k) {
            const auto& ax = axes[static_cast<std::size_t>(k)];
            const Eigen::Index nk = ax.mass.rows();
            if (nk <= 0 || ax.mass.cols() != nk || ax.stiffness.rows() != nk ||
                ax.stiffness.cols() != nk) {
                throw std::invalid_argument("invalid 1D axis operator shape");
            }
            Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(
                ax.stiffness, ax.mass);
            if (es.info() != Eigen::Success) {
                throw std::runtime_error(
                    "generalized eigenproblem failed for SPDE axis");
            }
            Eigen::MatrixXd eigvecs = es.eigenvectors();
            Eigen::VectorXd eigvals = es.eigenvalues();
            if constexpr (gpr::safemath::hasRgsafemath()) {
                if (nk >= 2 && nk <= 128) {
                    try {
                        Eigen::MatrixXd x_ref = eigvecs;
                        Eigen::VectorXd l_ref = eigvals;
                        const Eigen::MatrixXd sym_k =
                            0.5 * (ax.stiffness + ax.stiffness.transpose());
                        const Eigen::MatrixXd sym_m =
                            0.5 * (ax.mass + ax.mass.transpose());
                        (void)gpr::safemath::ogitaAishimaSygevRefine(
                            sym_k, sym_m, x_ref, l_ref, 4, 1e-13);
                        if (x_ref.allFinite() && l_ref.allFinite()) {
                            eigvecs = std::move(x_ref);
                            eigvals = std::move(l_ref);
                        }
                    } catch (const std::exception&) {
                        // Fall back to Eigen's generalized eigensolver output.
                    }
                }
            }
            Eigen::LLT<Eigen::MatrixXd> m_llt(ax.mass);
            if (m_llt.info() != Eigen::Success) {
                throw std::invalid_argument("axis mass matrix is not SPD");
            }
            const Eigen::VectorXd log_diag =
                m_llt.matrixLLT().diagonal().array().log().matrix();
            const double ld_m = 2.0 * gpr::safemath::sum2(log_diag);

            dims_[static_cast<std::size_t>(k)] = nk;
            U_[static_cast<std::size_t>(k)] = eigvecs;
            U_sq_[static_cast<std::size_t>(k)] =
                eigvecs.array().square().matrix();
            M_U_[static_cast<std::size_t>(k)] = ax.mass * eigvecs;
            M_U_sq_[static_cast<std::size_t>(k)] =
                M_U_[static_cast<std::size_t>(k)].array().square().matrix();
            lambda_[static_cast<std::size_t>(k)] = eigvals.cwiseMax(0.0);
            log_det_M_axis_[static_cast<std::size_t>(k)] = ld_m;
            total_dofs_ *= nk;
        }

        // Assemble Kronecker spectrum E_{i0, i1, ...} = kappa^2 + sum_k
        // Lambda_k[i_k] (axis 0 fastest) and cache E^{+/- alpha} once so solves
        // never re-call pow().
        const double kap2 = kappa_ * kappa_;
        if (!std::isfinite(kap2)) {
            throw std::invalid_argument("SPDE kappa^2 overflowed");
        }
        eig_E_.resize(total_dofs_);
        if (dim_ == 1) {
            eig_E_ = lambda_[0].array() + kap2;
        } else if (dim_ == 2) {
            const Eigen::Index n0 = dims_[0], n1 = dims_[1];
            for (Eigen::Index j = 0; j < n1; ++j) {
                const double l1 = lambda_[1][j];
                for (Eigen::Index i = 0; i < n0; ++i) {
                    eig_E_[i + n0 * j] = kap2 + lambda_[0][i] + l1;
                }
            }
        } else {
            const Eigen::Index n0 = dims_[0], n1 = dims_[1], n2 = dims_[2];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_dofs_ >= 4096)
#endif
            for (Eigen::Index k = 0; k < n2; ++k) {
                const double l2 = lambda_[2][k];
                for (Eigen::Index j = 0; j < n1; ++j) {
                    const double l12 = kap2 + lambda_[1][j] + l2;
                    const Eigen::Index base = n0 * (j + n1 * k);
                    for (Eigen::Index i = 0; i < n0; ++i) {
                        eig_E_[base + i] = l12 + lambda_[0][i];
                    }
                }
            }
        }
        const double log_tau2 = 2.0 * std::log(tau_);
        if (!std::isfinite(log_tau2)) {
            throw std::invalid_argument("SPDE tau logarithm is not finite");
        }
        const double e_min = eig_E_.minCoeff();
        const double e_max = eig_E_.maxCoeff();
        if (!(e_min > 0.0) || !eig_E_.allFinite()) {
            throw std::runtime_error("SPDE spectrum is not positive");
        }
        // alpha > 0, so the weight range is attained at the spectrum ends.
        // Bound the log so tau^2 E^alpha and its inverse both stay finite.
        // std::pow(E, alpha) overflows on its own before that product does.
        const double log_w_min = log_tau2 + alpha_ * std::log(e_min);
        const double log_w_max = log_tau2 + alpha_ * std::log(e_max);
        if (!std::isfinite(log_w_min) || !std::isfinite(log_w_max) ||
            log_w_min <= -700.0 || log_w_max >= 700.0) {
            throw std::overflow_error("SPDE Matern spectral weight overflow");
        }
        eig_E_alpha_.resize(total_dofs_);
        inv_eig_E_alpha_.resize(total_dofs_);
        sqrt_inv_eig_E_alpha_.resize(total_dofs_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_dofs_ >= 4096)
#endif
        for (Eigen::Index i = 0; i < total_dofs_; ++i) {
            const double log_prec = log_tau2 + alpha_ * std::log(eig_E_[i]);
            eig_E_alpha_[i] = std::exp(log_prec);
            inv_eig_E_alpha_[i] = std::exp(-log_prec);
            sqrt_inv_eig_E_alpha_[i] = std::exp(-0.5 * log_prec);
        }
    }

    [[nodiscard]] Eigen::Index size() const noexcept
    {
        return total_dofs_;
    }
    [[nodiscard]] int dim() const noexcept
    {
        return dim_;
    }
    [[nodiscard]] const std::vector<Eigen::Index>& axisDims() const noexcept
    {
        return dims_;
    }

    /// @brief Exact prior solve x = Q_alpha^{-1} b in O(N sum_k n_k).
    [[nodiscard]] Eigen::VectorXd solvePrior(
        const Eigen::Ref<const Eigen::VectorXd>& b) const
    {
        requireSize(b);
        Eigen::VectorXd w =
            applyKronecker(b, /*transpose=*/true, /*use_MU=*/false);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_dofs_ >= 4096)
#endif
        for (Eigen::Index i = 0; i < total_dofs_; ++i) {
            w[i] *= inv_eig_E_alpha_[i];
        }
        return applyKronecker(w, /*transpose=*/false, /*use_MU=*/false);
    }

    /// @brief Exact precision action y = Q_alpha x in O(N sum_k n_k).
    ///
    /// Uses U^{-1} = U^T M and U^{-T} = M U, so Q_alpha x = tau^2 (M U)
    /// (E^alpha (U^T M x)).
    [[nodiscard]] Eigen::VectorXd applyPrecision(
        const Eigen::Ref<const Eigen::VectorXd>& x) const
    {
        requireSize(x);
        Eigen::VectorXd w =
            applyKronecker(x, /*transpose=*/true, /*use_MU=*/true);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_dofs_ >= 4096)
#endif
        for (Eigen::Index i = 0; i < total_dofs_; ++i) {
            w[i] *= eig_E_alpha_[i];
        }
        return applyKronecker(w, /*transpose=*/false, /*use_MU=*/true);
    }

    /// @brief Exact log|Q_alpha| = 2 N log(tau) + alpha sum log(E) + log|M|.
    [[nodiscard]] double logDeterminant() const
    {
        double log_det_M = 0.0;
        for (int k = 0; k < dim_; ++k) {
            const double mult = static_cast<double>(
                total_dofs_ / dims_[static_cast<std::size_t>(k)]);
            log_det_M += mult * log_det_M_axis_[static_cast<std::size_t>(k)];
        }
        return 2.0 * static_cast<double>(total_dofs_) * std::log(tau_) +
               alpha_ * eig_E_.array().log().sum() + log_det_M;
    }

    /// @brief Exact marginal prior variances diag(Q_alpha^{-1}) in O(N sum_k
    /// n_k).
    [[nodiscard]] Eigen::VectorXd marginalVariances() const
    {
        return applyKroneckerMatrices(inv_eig_E_alpha_, U_sq_,
                                      /*transpose=*/false);
    }

    /// @brief Exact precision diagonal diag(Q_alpha) in O(N sum_k n_k).
    [[nodiscard]] Eigen::VectorXd precisionDiagonal() const
    {
        return applyKroneckerMatrices(eig_E_alpha_, M_U_sq_,
                                      /*transpose=*/false);
    }

    /// @brief Exact prior sample x ~ N(0, Q_alpha^{-1}) from standard normal z.
    [[nodiscard]] Eigen::VectorXd sample(
        const Eigen::Ref<const Eigen::VectorXd>& standard_normal) const
    {
        requireSize(standard_normal);
        Eigen::VectorXd w(total_dofs_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_dofs_ >= 4096)
#endif
        for (Eigen::Index i = 0; i < total_dofs_; ++i) {
            w[i] = standard_normal[i] * sqrt_inv_eig_E_alpha_[i];
        }
        return applyKronecker(w, /*transpose=*/false, /*use_MU=*/false);
    }

    /// @brief Exact matrix-free spatial GP posterior mean for pointwise
    /// observations.
    ///
    /// Automatically dispatches to the exact OpenMP-tiled spectral Woodbury
    /// solver when m <= 256 (exact to machine precision in O(m^2 N / threads +
    /// m^3)) or fused-OpenMP preconditioned CG for large observation counts.
    [[nodiscard]] Eigen::VectorXd posteriorMean(
        const std::vector<Eigen::Index>& obs_indices,
        const Eigen::Ref<const Eigen::VectorXd>& y_obs, double noise_variance,
        double tol = 1e-10, int max_iter = 500,
        int* iterations_out = nullptr) const
    {
        if (obs_indices.size() != static_cast<std::size_t>(y_obs.size())) {
            throw std::invalid_argument("obs_indices and y_obs lengths differ");
        }
        if (!(noise_variance > 0.0) || !std::isfinite(noise_variance)) {
            throw std::invalid_argument("noise_variance must be positive");
        }
        const Eigen::Index m = static_cast<Eigen::Index>(obs_indices.size());
        if (m == 0) {
            if (iterations_out) *iterations_out = 0;
            return Eigen::VectorXd::Zero(total_dofs_);
        }
        for (Eigen::Index idx: obs_indices) {
            if (idx < 0 || idx >= total_dofs_) {
                throw std::out_of_range("observation index out of bounds");
            }
        }
        if (m <= 256) {
            return posteriorMeanWoodbury(obs_indices, y_obs, noise_variance,
                                         iterations_out);
        }
        return posteriorMeanPcg(obs_indices, y_obs, noise_variance, tol,
                                max_iter, iterations_out);
    }

    /// @brief Exact spectral Woodbury posterior mean:
    ///   mu = Q_alpha^{-1} P^T (sigma^2 I_m + P Q_alpha^{-1} P^T)^{-1} y.
    [[nodiscard]] Eigen::VectorXd posteriorMeanWoodbury(
        const std::vector<Eigen::Index>& obs_indices,
        const Eigen::Ref<const Eigen::VectorXd>& y_obs, double noise_variance,
        int* iterations_out = nullptr) const
    {
        const Eigen::Index m = static_cast<Eigen::Index>(obs_indices.size());
        Eigen::MatrixXd C_obs = Eigen::MatrixXd::Zero(m, m);

        if (dim_ == 1) {
            const Eigen::Index n0 = dims_[0];
            Eigen::MatrixXd A(n0, m);
            for (Eigen::Index a = 0; a < m; ++a) {
                A.col(a) = U_[0]
                               .row(obs_indices[static_cast<std::size_t>(a)])
                               .transpose()
                               .cwiseProduct(sqrt_inv_eig_E_alpha_);
            }
            C_obs.noalias() = A.transpose() * A;
        } else if (dim_ == 2) {
            const Eigen::Index n0 = dims_[0], n1 = dims_[1];
            std::vector<Eigen::Index> i0(static_cast<std::size_t>(m)),
                i1(static_cast<std::size_t>(m));
            for (Eigen::Index a = 0; a < m; ++a) {
                const Eigen::Index idx =
                    obs_indices[static_cast<std::size_t>(a)];
                i0[static_cast<std::size_t>(a)] = idx % n0;
                i1[static_cast<std::size_t>(a)] = idx / n0;
            }
            Eigen::MatrixXd A(total_dofs_, m);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n1 >= 4 && total_dofs_ >= 4096)
#endif
            for (Eigen::Index q = 0; q < n1; ++q) {
                for (Eigen::Index a = 0; a < m; ++a) {
                    const double u1 = U_[1](i1[static_cast<std::size_t>(a)], q);
                    const Eigen::Index row0 = i0[static_cast<std::size_t>(a)];
                    const Eigen::Index base = q * n0;
                    for (Eigen::Index p = 0; p < n0; ++p) {
                        A(base + p, a) = sqrt_inv_eig_E_alpha_[base + p] *
                                         U_[0](row0, p) * u1;
                    }
                }
            }
            C_obs.noalias() = A.transpose() * A;
        } else {
            const Eigen::Index n0 = dims_[0], n1 = dims_[1], n2 = dims_[2];
            const Eigen::Index n01 = n0 * n1;
            std::vector<Eigen::Index> i0(static_cast<std::size_t>(m)),
                i1(static_cast<std::size_t>(m)),
                i2(static_cast<std::size_t>(m));
            for (Eigen::Index a = 0; a < m; ++a) {
                const Eigen::Index idx =
                    obs_indices[static_cast<std::size_t>(a)];
                i0[static_cast<std::size_t>(a)] = idx % n0;
                i1[static_cast<std::size_t>(a)] = (idx / n0) % n1;
                i2[static_cast<std::size_t>(a)] = idx / n01;
            }
            Eigen::MatrixXd U01(n01, m);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 4 && n01 >= 256)
#endif
            for (Eigen::Index a = 0; a < m; ++a) {
                const Eigen::VectorXd u0 =
                    U_[0].row(i0[static_cast<std::size_t>(a)]).transpose();
                const Eigen::VectorXd u1 =
                    U_[1].row(i1[static_cast<std::size_t>(a)]).transpose();
                for (Eigen::Index q = 0; q < n1; ++q) {
                    U01.col(a).segment(q * n0, n0) = u1[q] * u0;
                }
            }
            std::vector<Eigen::MatrixXd> partials(static_cast<std::size_t>(n2),
                                                  Eigen::MatrixXd::Zero(m, m));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n2 >= 4)
#endif
            for (Eigen::Index r = 0; r < n2; ++r) {
                Eigen::MatrixXd A_r(n01, m);
                const Eigen::Index base = r * n01;
                const auto s_r = sqrt_inv_eig_E_alpha_.segment(base, n01);
                for (Eigen::Index a = 0; a < m; ++a) {
                    const double u2 = U_[2](i2[static_cast<std::size_t>(a)], r);
                    A_r.col(a) =
                        (u2 * s_r.array() * U01.col(a).array()).matrix();
                }
                partials[static_cast<std::size_t>(r)].noalias() =
                    A_r.transpose() * A_r;
            }
            for (const auto& P: partials)
                C_obs.noalias() += P;
        }

        C_obs.diagonal().array() += noise_variance;
        const Eigen::LLT<Eigen::MatrixXd> llt(C_obs);
        if (llt.info() != Eigen::Success) {
            return posteriorMeanPcg(obs_indices, y_obs, noise_variance, 1e-10,
                                    500, iterations_out);
        }
        const Eigen::VectorXd w = llt.solve(y_obs);
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(total_dofs_);
        for (Eigen::Index a = 0; a < m; ++a) {
            rhs[obs_indices[static_cast<std::size_t>(a)]] += w[a];
        }
        if (iterations_out) *iterations_out = 1;
        return solvePrior(rhs);
    }

    /// @brief Preconditioned CG posterior mean solver (used for large m > 256).
    [[nodiscard]] Eigen::VectorXd posteriorMeanPcg(
        const std::vector<Eigen::Index>& obs_indices,
        const Eigen::Ref<const Eigen::VectorXd>& y_obs, double noise_variance,
        double tol = 1e-10, int max_iter = 500,
        int* iterations_out = nullptr) const
    {
        const double inv_noise = 1.0 / noise_variance;
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(total_dofs_);
        for (std::size_t i = 0; i < obs_indices.size(); ++i) {
            rhs[obs_indices[i]] +=
                inv_noise * y_obs[static_cast<Eigen::Index>(i)];
        }

        auto applyH = [&](const Eigen::VectorXd& v) {
            Eigen::VectorXd out = applyPrecision(v);
            for (Eigen::Index idx: obs_indices) {
                out[idx] += inv_noise * v[idx];
            }
            return out;
        };

        Eigen::VectorXd x = Eigen::VectorXd::Zero(total_dofs_);
        Eigen::VectorXd r = rhs;
        const double rhs_norm = rhs.norm();
        if (rhs_norm == 0.0) {
            if (iterations_out) *iterations_out = 0;
            return x;
        }
        Eigen::VectorXd z = solvePrior(r);
        Eigen::VectorXd p = z;
        double rz = r.dot(z);
        int it = 0;
        for (; it < max_iter; ++it) {
            if (r.norm() <= tol * rhs_norm) break;
            const Eigen::VectorXd Ap = applyH(p);
            const double pAp = p.dot(Ap);
            if (!(pAp > 0.0)) break;
            const double alpha_step = rz / pAp;
            x.noalias() += alpha_step * p;
            r.noalias() -= alpha_step * Ap;
            if (r.norm() <= tol * rhs_norm) {
                ++it;
                break;
            }
            z = solvePrior(r);
            const double rz_next = r.dot(z);
            const double beta = rz_next / rz;
            p = z + beta * p;
            rz = rz_next;
        }
        if (iterations_out) *iterations_out = it;
        return x;
    }

private:
    void requireSize(const Eigen::Ref<const Eigen::VectorXd>& v) const
    {
        if (v.size() != total_dofs_) {
            throw std::invalid_argument(
                "vector size does not match KroneckerSpdeField DOFs");
        }
    }

    [[nodiscard]] Eigen::VectorXd applyKronecker(
        const Eigen::Ref<const Eigen::VectorXd>& v, bool transpose,
        bool use_MU) const
    {
        return applyKroneckerMatrices(v, use_MU ? M_U_ : U_, transpose);
    }

    [[nodiscard]] Eigen::VectorXd applyKroneckerMatrices(
        const Eigen::Ref<const Eigen::VectorXd>& v,
        const std::vector<Eigen::MatrixXd>& mats, bool transpose) const
    {
        if (dim_ == 1) {
            return transpose ? (mats[0].transpose() * v).eval()
                             : (mats[0] * v).eval();
        }
        if (dim_ == 2) {
            const Eigen::Index n0 = dims_[0], n1 = dims_[1];
            Eigen::Map<const Eigen::MatrixXd> V(v.data(), n0, n1);
            Eigen::MatrixXd tmp = transpose ? (mats[0].transpose() * V).eval()
                                            : (mats[0] * V).eval();
            Eigen::MatrixXd out = transpose
                                      ? (tmp * mats[1]).eval()
                                      : (tmp * mats[1].transpose()).eval();
            return Eigen::Map<const Eigen::VectorXd>(out.data(), total_dofs_);
        }
        // Fused Mode 0 + Mode 1 per slice k (stays hot in per-core L1/L2 cache,
        // halving memory traffic and eliminating one OpenMP barrier!).
        const Eigen::Index n0 = dims_[0], n1 = dims_[1], n2 = dims_[2];
        const Eigen::Index n01 = n0 * n1;
        Eigen::MatrixXd T1(n01, n2);
#ifdef _OPENMP
#pragma omp parallel if (n2 >= 4 && total_dofs_ >= 4096)
#endif
        {
            Eigen::MatrixXd tmp(n0, n1);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index k = 0; k < n2; ++k) {
                Eigen::Map<const Eigen::MatrixXd> sl(v.data() + k * n01, n0,
                                                     n1);
                Eigen::Map<Eigen::MatrixXd> out_sl(T1.data() + k * n01, n0, n1);
                if (transpose) {
                    tmp.noalias() = mats[0].transpose() * sl;
                    out_sl.noalias() = tmp * mats[1];
                } else {
                    tmp.noalias() = mats[0] * sl;
                    out_sl.noalias() = tmp * mats[1].transpose();
                }
            }
        }
        // Mode 2: ((n0*n1) x n2) * M2 (or * M2^T), parallelized across row
        // blocks.
        Eigen::MatrixXd T2(n01, n2);
        const Eigen::Index chunk = std::max<Eigen::Index>(1, n01 / 32);
        const Eigen::Index nchunks = (n01 + chunk - 1) / chunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nchunks >= 2 && \
                                                  total_dofs_ >= 4096)
#endif
        for (Eigen::Index ch = 0; ch < nchunks; ++ch) {
            const Eigen::Index r0 = ch * chunk;
            const Eigen::Index rc = std::min(chunk, n01 - r0);
            if (transpose) {
                T2.middleRows(r0, rc).noalias() =
                    T1.middleRows(r0, rc) * mats[2];
            } else {
                T2.middleRows(r0, rc).noalias() =
                    T1.middleRows(r0, rc) * mats[2].transpose();
            }
        }
        return Eigen::Map<const Eigen::VectorXd>(T2.data(), total_dofs_);
    }

    int dim_ = 0;
    double kappa_ = 1.0;
    double alpha_ = 2.0;
    double tau_ = 1.0;
    Eigen::Index total_dofs_ = 0;
    std::vector<Eigen::Index> dims_;
    std::vector<Eigen::MatrixXd> U_;
    std::vector<Eigen::MatrixXd> U_sq_;
    std::vector<Eigen::MatrixXd> M_U_;
    std::vector<Eigen::MatrixXd> M_U_sq_;
    std::vector<Eigen::VectorXd> lambda_;
    std::vector<double> log_det_M_axis_;
    Eigen::VectorXd eig_E_;
    Eigen::VectorXd eig_E_alpha_;
    Eigen::VectorXd inv_eig_E_alpha_;
    Eigen::VectorXd sqrt_inv_eig_E_alpha_;
};

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_SPECTRAL_APPROXIMATIONS_H_
