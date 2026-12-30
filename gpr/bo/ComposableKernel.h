// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ComposableKernel.h
 * @brief Composable scalar and continuum vector-field covariance kernels.
 *
 * Unlike molecular PES models (which require permutation-invariant 1/r
 * descriptors and strictly curl-free force blocks), continuum PDE, IGA,
 * finite-element, and finite-volume surrogates live on fixed parametric
 * spaces or structured spatial domains. This header supplies:
 *   - Non-stationary polynomial/linear kernels (exact Taylor drift capture),
 *   - Periodic and Wilson-Adams spectral-mixture kernels (oscillatory and
 *     multi-frequency stationary densities via Bochner's theorem),
 *   - General kernel combinators (SumKernel, ProductKernel, ScaleKernel,
 *     FeatureMapKernel) that compose kernels with independent metrics,
 *   - Matrix-valued Helmholtz / Lame vector-field kernels (curl-free,
 *     divergence-free, and blended elasticity blocks for 2D/3D vector fields).
 */

#ifndef GPR_BO_COMPOSABLE_KERNEL_H_
#define GPR_BO_COMPOSABLE_KERNEL_H_

#include <Eigen/Dense>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/bo/StationaryKernel.h"
#include "gpr/linalg/SafeMath.h"

namespace gpr {
namespace bo {

/// @brief Concept for any scalar covariance kernel usable by
/// ScalarGaussianProcess.
template <typename Kernel>
concept CovarianceKernel =
    requires(const Kernel& kernel, const Eigen::VectorXd& left,
             const Eigen::VectorXd& right) {
        {
            kernel.covariance(left, right)
        } -> std::convertible_to<double>;
    };

/// @brief Constant kernel k(x, y) = variance.
class ConstantKernel {
public:
    explicit ConstantKernel(double variance = 1.0) : variance_(variance)
    {
        if (!(variance_ >= 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument(
                "constant variance must be nonnegative");
        }
    }

    template <typename Left, typename Right>
    [[nodiscard]] double covariance(const Left& left, const Right& right) const
    {
        if (left.size() != right.size()) {
            throw std::invalid_argument("kernel operands differ");
        }
        return variance_;
    }

    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }

private:
    double variance_;
};

/// @brief Polynomial kernel k(x, y) = variance * (offset + sum_i x_i y_i /
/// l_i^2)^degree.
///
/// Degree 1 recovers the Bayesian linear regression kernel (exact first-order
/// Taylor drift on straight drags); degree 2 captures exact quadratic response.
class PolynomialKernel {
public:
    PolynomialKernel(int degree, double variance, double offset,
                     Eigen::VectorXd length_scales)
        : degree_(degree),
          variance_(variance),
          offset_(offset),
          length_scales_(std::move(length_scales))
    {
        if (degree_ < 1) {
            throw std::invalid_argument("polynomial degree must be >= 1");
        }
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
        if (!(offset_ >= 0.0) || !std::isfinite(offset_)) {
            throw std::invalid_argument(
                "polynomial offset must be nonnegative");
        }
        if (length_scales_.size() == 0) {
            throw std::invalid_argument("length scales are empty");
        }
        for (Eigen::Index i = 0; i < length_scales_.size(); ++i) {
            const double scale = length_scales_[i];
            const double inv_sq = 1.0 / (scale * scale);
            if (!(scale > 0.0) || !std::isfinite(scale) ||
                !std::isfinite(inv_sq)) {
                throw std::invalid_argument("length scale must be positive");
            }
        }
    }

    PolynomialKernel(int degree, double variance = 1.0, double offset = 1.0,
                     double length_scale = 1.0)
        : PolynomialKernel(degree, variance, offset,
                           Eigen::VectorXd::Constant(1, length_scale))
    {
    }

    template <typename Left, typename Right>
    [[nodiscard]] double covariance(const Left& left, const Right& right) const
    {
        const Eigen::Index count = left.size();
        if (right.size() != count) {
            throw std::invalid_argument("kernel operands differ");
        }
        if (length_scales_.size() != 1 && length_scales_.size() != count) {
            throw std::invalid_argument(
                "length scales do not match the vector");
        }
        double dot = 0.0;
        for (Eigen::Index d = 0; d < count; ++d) {
            const double ls = length_scales_.size() == 1 ? length_scales_[0]
                                                         : length_scales_[d];
            const double xi = left.coeff(d);
            const double yi = right.coeff(d);
            // A zero feature contributes nothing. Multiplying the scaled
            // values is NaN when one quotient overflows and the other is zero.
            if (!std::isfinite(xi) || !std::isfinite(yi)) return std::nan("");
            if (xi != 0.0 && yi != 0.0) {
                dot += (xi / ls) * (yi / ls);
            }
        }
        const double base = offset_ + dot;
        double power = 1.0;
        for (int p = 0; p < degree_; ++p) {
            power *= base;
        }
        return variance_ * power;
    }

    [[nodiscard]] int degree() const noexcept
    {
        return degree_;
    }
    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }
    [[nodiscard]] double offset() const noexcept
    {
        return offset_;
    }
    [[nodiscard]] const Eigen::VectorXd& lengthScales() const noexcept
    {
        return length_scales_;
    }

private:
    int degree_;
    double variance_;
    double offset_;
    Eigen::VectorXd length_scales_;
};

/// @brief Convenience linear kernel: k(x, y) = variance * (offset + x^T
/// Lambda^{-2} y).
inline PolynomialKernel linearKernel(double variance = 1.0, double offset = 0.0,
                                     double length_scale = 1.0)
{
    return PolynomialKernel(1, variance, offset, length_scale);
}

/// @brief Separable MacKay periodic kernel.
///
/// k(x, y) = variance * exp(-2 sum_d sin^2(pi (x_d - y_d) / period_d) / l_d^2).
class PeriodicKernel {
public:
    PeriodicKernel(double variance, Eigen::VectorXd periods,
                   Eigen::VectorXd length_scales)
        : variance_(variance),
          periods_(std::move(periods)),
          length_scales_(std::move(length_scales))
    {
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
        if (periods_.size() == 0 || length_scales_.size() == 0) {
            throw std::invalid_argument("periodic parameters are empty");
        }
        for (Eigen::Index i = 0; i < periods_.size(); ++i) {
            const double period = periods_[i];
            if (!(period > 0.0) || !std::isfinite(period) ||
                !std::isfinite(1.0 / period)) {
                throw std::invalid_argument("period must be positive");
            }
        }
        for (Eigen::Index i = 0; i < length_scales_.size(); ++i) {
            if (!(length_scales_[i] > 0.0) ||
                !std::isfinite(length_scales_[i])) {
                throw std::invalid_argument("length scale must be positive");
            }
        }
    }

    PeriodicKernel(double variance, double period, double length_scale)
        : PeriodicKernel(variance, Eigen::VectorXd::Constant(1, period),
                         Eigen::VectorXd::Constant(1, length_scale))
    {
    }

    template <typename Left, typename Right>
    [[nodiscard]] double covariance(const Left& left, const Right& right) const
    {
        const Eigen::Index count = left.size();
        if (right.size() != count) {
            throw std::invalid_argument("kernel operands differ");
        }
        if (periods_.size() != 1 && periods_.size() != count) {
            throw std::invalid_argument("periods do not match the vector");
        }
        if (length_scales_.size() != 1 && length_scales_.size() != count) {
            throw std::invalid_argument(
                "length scales do not match the vector");
        }
        double exponent = 0.0;
        for (Eigen::Index d = 0; d < count; ++d) {
            const double p = periods_.size() == 1 ? periods_[0] : periods_[d];
            const double l = length_scales_.size() == 1 ? length_scales_[0]
                                                        : length_scales_[d];
            const double delta = left.coeff(d) - right.coeff(d);
            if (!std::isfinite(delta)) return std::nan("");
            if (delta == 0.0) continue;
            const double phase = delta / p;
            if (!std::isfinite(phase)) return 0.0;
            const double s = gpr::safemath::sinpi(phase) / l;
            const double term = s * s;
            if (!std::isfinite(term)) return 0.0;
            exponent += 2.0 * term;
        }
        return variance_ * rgsafemath_exp_scalar(-exponent);
    }

private:
    double variance_;
    Eigen::VectorXd periods_;
    Eigen::VectorXd length_scales_;
};

/// @brief One component of a Wilson-Adams spectral mixture kernel.
struct SpectralMixtureComponent {
    double weight = 1.0;
    Eigen::VectorXd mean;      ///< frequency centers mu_q (length 1 or d)
    Eigen::VectorXd variance;  ///< spectral variances v_q > 0 (length 1 or d)
};

/// @brief Wilson & Adams (2013) Spectral Mixture kernel via Bochner's theorem.
///
/// k(tau) = sum_q w_q * prod_d exp(-2 pi^2 tau_d^2 v_{q,d}) * cos(2 pi tau_d
/// mu_{q,d}). Positive definite for all w_q >= 0, v_{q,d} > 0, and arbitrary
/// frequencies mu_{q,d}.
class SpectralMixtureKernel {
public:
    explicit SpectralMixtureKernel(
        std::vector<SpectralMixtureComponent> components)
        : components_(std::move(components))
    {
        if (components_.empty()) {
            throw std::invalid_argument(
                "spectral mixture requires at least one component");
        }
        for (const auto& c: components_) {
            if (!(c.weight >= 0.0) || !std::isfinite(c.weight)) {
                throw std::invalid_argument(
                    "spectral mixture weight must be nonnegative");
            }
            if (c.mean.size() == 0 || c.variance.size() == 0 ||
                c.mean.size() != c.variance.size()) {
                throw std::invalid_argument(
                    "spectral mixture mean and variance sizes must match");
            }
            if (!c.mean.allFinite()) {
                throw std::invalid_argument(
                    "spectral mixture mean must be finite");
            }
            for (Eigen::Index d = 0; d < c.variance.size(); ++d) {
                if (!(c.variance[d] > 0.0) || !std::isfinite(c.variance[d])) {
                    throw std::invalid_argument(
                        "spectral mixture variance must be positive");
                }
            }
        }
    }

    template <typename Left, typename Right>
    [[nodiscard]] double covariance(const Left& left, const Right& right) const
    {
        const Eigen::Index count = left.size();
        if (right.size() != count) {
            throw std::invalid_argument("kernel operands differ");
        }
        const double two_pi = 2.0 * std::acos(-1.0);
        const double two_pi2 = 0.5 * two_pi * two_pi;
        double sum = 0.0;
        for (const auto& c: components_) {
            if (c.mean.size() != 1 && c.mean.size() != count) {
                throw std::invalid_argument(
                    "spectral mixture dimension differs from input");
            }
            double exp_arg = 0.0;
            double cos_prod = 1.0;
            for (Eigen::Index d = 0; d < count; ++d) {
                const double tau = left.coeff(d) - right.coeff(d);
                const double mu = c.mean.size() == 1 ? c.mean[0] : c.mean[d];
                const double v =
                    c.variance.size() == 1 ? c.variance[0] : c.variance[d];
                exp_arg += two_pi2 * tau * tau * v;
                cos_prod *= gpr::safemath::cospi(2.0 * tau * mu);
            }
            sum += c.weight * rgsafemath_exp_scalar(-exp_arg) * cos_prod;
        }
        return sum;
    }

    [[nodiscard]] const std::vector<SpectralMixtureComponent>& components()
        const noexcept
    {
        return components_;
    }

private:
    std::vector<SpectralMixtureComponent> components_;
};

/// @brief Scaled kernel: c * k(x, y) with c >= 0.
template <CovarianceKernel Kernel>
class ScaleKernel {
public:
    ScaleKernel(double scale, Kernel kernel)
        : scale_(scale), kernel_(std::move(kernel))
    {
        if (!(scale_ >= 0.0) || !std::isfinite(scale_)) {
            throw std::invalid_argument("kernel scale must be nonnegative");
        }
    }

    template <typename Left, typename Right>
    [[nodiscard]] double covariance(const Left& left, const Right& right) const
    {
        return scale_ * kernel_.covariance(left, right);
    }

private:
    double scale_;
    Kernel kernel_;
};

/// @brief Sum of two kernels with independent metrics: k1(x, y) + k2(x, y).
template <CovarianceKernel LeftKernel, CovarianceKernel RightKernel>
class SumKernel {
public:
    SumKernel(LeftKernel left, RightKernel right)
        : left_(std::move(left)), right_(std::move(right))
    {
    }

    template <typename Left, typename Right>
    [[nodiscard]] double covariance(const Left& left, const Right& right) const
    {
        return left_.covariance(left, right) + right_.covariance(left, right);
    }

private:
    LeftKernel left_;
    RightKernel right_;
};

/// @brief Product of two kernels with independent metrics: k1(x, y) * k2(x, y).
template <CovarianceKernel LeftKernel, CovarianceKernel RightKernel>
class ProductKernel {
public:
    ProductKernel(LeftKernel left, RightKernel right)
        : left_(std::move(left)), right_(std::move(right))
    {
    }

    template <typename Left, typename Right>
    [[nodiscard]] double covariance(const Left& left, const Right& right) const
    {
        return left_.covariance(left, right) * right_.covariance(left, right);
    }

private:
    LeftKernel left_;
    RightKernel right_;
};

/// @brief Pullback kernel k(phi(x), phi(y)) through a continuum feature map
/// phi.
///
/// Enables composing any scalar kernel over geometric mesh descriptors (FVM
/// cell-volume/face-area invariants, local radial/angular moments, etc.).
template <typename FeatureMap, CovarianceKernel Kernel>
class FeatureMapKernel {
public:
    FeatureMapKernel(FeatureMap feature_map, Kernel kernel)
        : feature_map_(std::move(feature_map)), kernel_(std::move(kernel))
    {
    }

    template <typename Left, typename Right>
    [[nodiscard]] double covariance(const Left& left, const Right& right) const
    {
        const Eigen::VectorXd phi_left = feature_map_(left);
        const Eigen::VectorXd phi_right = feature_map_(right);
        return kernel_.covariance(phi_left, phi_right);
    }

private:
    FeatureMap feature_map_;
    Kernel kernel_;
};

template <CovarianceKernel Kernel>
ScaleKernel<Kernel> scaleKernel(double scale, Kernel kernel)
{
    return ScaleKernel<Kernel>(scale, std::move(kernel));
}

template <CovarianceKernel LeftKernel, CovarianceKernel RightKernel>
SumKernel<LeftKernel, RightKernel> sumKernel(LeftKernel left, RightKernel right)
{
    return SumKernel<LeftKernel, RightKernel>(std::move(left),
                                              std::move(right));
}

template <CovarianceKernel LeftKernel, CovarianceKernel RightKernel>
ProductKernel<LeftKernel, RightKernel> productKernel(LeftKernel left,
                                                     RightKernel right)
{
    return ProductKernel<LeftKernel, RightKernel>(std::move(left),
                                                  std::move(right));
}

template <typename FeatureMap, CovarianceKernel Kernel>
FeatureMapKernel<FeatureMap, Kernel> featureMapKernel(FeatureMap feature_map,
                                                      Kernel kernel)
{
    return FeatureMapKernel<FeatureMap, Kernel>(std::move(feature_map),
                                                std::move(kernel));
}

/// @brief Matrix-valued Helmholtz / Lame continuum vector-field kernel on R^d
/// (d = 2, 3).
///
/// Decomposes vector-field covariance into an irrotational (curl-free / P-wave)
/// component and a solenoidal (divergence-free / S-wave / incompressible CFD)
/// component:
///   K_cf(r) = sigma_p^2 * exp(-q_p / 2) * (I_d - r r^T / l_p^2)
///   K_df(r) = (sigma_s^2 / (d - 1)) * exp(-q_s / 2) * ((d - 1 - q_s) I_d + r
///   r^T / l_s^2) K(x, y) = K_cf(x - y) + K_df(x - y),   K(x, x) = (sigma_p^2 +
///   sigma_s^2) I_d.
///
/// Every column of K_df satisfies div(K_df(:, j)) = 0 identically; every column
/// of K_cf satisfies curl(K_cf(:, j)) = 0 identically.
class HelmholtzVectorKernel {
public:
    HelmholtzVectorKernel(int spatial_dim, double curl_free_variance,
                          double curl_free_lengthscale,
                          double div_free_variance, double div_free_lengthscale)
        : dim_(spatial_dim),
          sigma_p2_(curl_free_variance),
          ls_p_(curl_free_lengthscale),
          sigma_s2_(div_free_variance),
          ls_s_(div_free_lengthscale)
    {
        if (dim_ != 2 && dim_ != 3) {
            throw std::invalid_argument(
                "HelmholtzVectorKernel supports spatial_dim 2 or 3");
        }
        if (!(sigma_p2_ >= 0.0) || !std::isfinite(sigma_p2_) ||
            !(sigma_s2_ >= 0.0) || !std::isfinite(sigma_s2_) ||
            (sigma_p2_ + sigma_s2_ <= 0.0)) {
            throw std::invalid_argument(
                "Helmholtz variances must be nonnegative with positive sum");
        }
        const double inv_lp2 = 1.0 / (ls_p_ * ls_p_);
        const double inv_ls2 = 1.0 / (ls_s_ * ls_s_);
        if (!(ls_p_ > 0.0) || !std::isfinite(ls_p_) || !(ls_s_ > 0.0) ||
            !std::isfinite(ls_s_) || !std::isfinite(inv_lp2) ||
            !std::isfinite(inv_ls2)) {
            throw std::invalid_argument(
                "Helmholtz length scales must be positive");
        }
    }

    /// @brief Convenience incompressible / divergence-free kernel (Stokes, FVM
    /// velocity).
    static HelmholtzVectorKernel divergenceFree(int spatial_dim,
                                                double variance,
                                                double lengthscale)
    {
        return HelmholtzVectorKernel(spatial_dim, 0.0, lengthscale, variance,
                                     lengthscale);
    }

    /// @brief Convenience irrotational / curl-free kernel (potential flow,
    /// gradients).
    static HelmholtzVectorKernel curlFree(int spatial_dim, double variance,
                                          double lengthscale)
    {
        return HelmholtzVectorKernel(spatial_dim, variance, lengthscale, 0.0,
                                     lengthscale);
    }

    /// @brief d x d covariance matrix between positions left and right.
    [[nodiscard]] Eigen::MatrixXd block(
        const Eigen::Ref<const Eigen::VectorXd>& left,
        const Eigen::Ref<const Eigen::VectorXd>& right) const
    {
        if (left.size() != dim_ || right.size() != dim_) {
            throw std::invalid_argument(
                "HelmholtzVectorKernel input size must match spatial_dim");
        }
        const Eigen::VectorXd r = left - right;
        const double r2 = r.squaredNorm();
        if (std::isnan(r2)) {
            return Eigen::MatrixXd::Constant(dim_, dim_, std::nan(""));
        }
        const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(dim_, dim_);
        const Eigen::MatrixXd rr = r * r.transpose();
        Eigen::MatrixXd K = Eigen::MatrixXd::Zero(dim_, dim_);

        if (sigma_p2_ > 0.0) {
            const double inv_lp2 = 1.0 / (ls_p_ * ls_p_);
            const double qp = r2 * inv_lp2;
            const double decay = rgsafemath_exp_scalar(-0.5 * qp);
            // Keep the original product while it is finite. A zero separation
            // with an underflowed inverse square is sigma^2 I. An overflowed
            // separation decays to zero, which avoids Inf * 0.
            if (std::isfinite(inv_lp2) && std::isfinite(qp) &&
                std::isfinite(decay) && decay > 0.0) {
                K += sigma_p2_ * decay * (I - inv_lp2 * rr);
            } else if (r2 == 0.0) {
                K += sigma_p2_ * I;
            }
        }
        if (sigma_s2_ > 0.0) {
            const double inv_ls2 = 1.0 / (ls_s_ * ls_s_);
            const double qs = r2 * inv_ls2;
            const double decay = rgsafemath_exp_scalar(-0.5 * qs);
            const double dm1 = static_cast<double>(dim_ - 1);
            if (std::isfinite(inv_ls2) && std::isfinite(qs) &&
                std::isfinite(decay) && decay > 0.0) {
                K +=
                    (sigma_s2_ / dm1) * decay * ((dm1 - qs) * I + inv_ls2 * rr);
            } else if (r2 == 0.0) {
                K += sigma_s2_ * I;
            }
        }
        return K;
    }

    /// @brief Full (n*d) x (m*d) block-structured vector covariance matrix.
    [[nodiscard]] Eigen::MatrixXd matrix(
        const Eigen::MatrixXd& left_points,
        const Eigen::MatrixXd& right_points) const
    {
        if (left_points.cols() != dim_ || right_points.cols() != dim_) {
            throw std::invalid_argument(
                "HelmholtzVectorKernel point matrix columns differ from dim");
        }
        const Eigen::Index n = left_points.rows();
        const Eigen::Index m = right_points.rows();
        Eigen::MatrixXd out(n * dim_, m * dim_);
        for (Eigen::Index i = 0; i < n; ++i) {
            const Eigen::VectorXd xi = left_points.row(i).transpose();
            for (Eigen::Index j = 0; j < m; ++j) {
                const Eigen::VectorXd xj = right_points.row(j).transpose();
                out.block(i * dim_, j * dim_, dim_, dim_) = block(xi, xj);
            }
        }
        return out;
    }

    [[nodiscard]] int spatialDim() const noexcept
    {
        return dim_;
    }

private:
    int dim_;
    double sigma_p2_;
    double ls_p_;
    double sigma_s2_;
    double ls_s_;
};

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_COMPOSABLE_KERNEL_H_
