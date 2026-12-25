// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The joint energy-gradient Gaussian process of the C API model, written out
// from its definition: dense blocks in extended precision, one length scale
// for every atom pair, and none of the library's own code. Tests compare the
// library with it.
//
//   k(x, y) = s2 exp(-lambda |d|^2),   lambda = 1 / l^2,
//   d = phi(x) - phi(y),   phi_ab(x) = 1 / |x_a - x_b|  over the pairs a < b
//
// With J = d phi / d x the blocks of the joint prior are
//
//   cov(E_x, E_y) = k
//   cov(G_x, E_y) = -2 lambda k J_x^T d
//   cov(E_x, G_y) = +2 lambda k J_y^T d
//   cov(G_x, G_y) = 2 lambda k J_x^T J_y - 4 lambda^2 k (J_x^T d)(J_y^T d)^T
//
// A batch of n points has its n energies first, then component c of the
// gradient of point b at (1 + c) n + b, as in the C API.

#ifndef GPR_TESTS_DENSE_JOINT_REFERENCE_H_
#define GPR_TESTS_DENSE_JOINT_REFERENCE_H_

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "gpr/capi/gpridge_c.h"

namespace dense_joint_reference {

using Real = long double;
using Matrix = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic>;
using Vector = Eigen::Matrix<Real, Eigen::Dynamic, 1>;

struct Features {
    Vector value;
    Matrix jacobian;  ///< pairs by coordinates
};

inline Features inverseDistances(const double* x, int n_coords)
{
    const int atoms = n_coords / 3;
    const int pairs = atoms * (atoms - 1) / 2;
    Features out{Vector(pairs), Matrix::Zero(pairs, n_coords)};
    int pair = 0;
    for (int a = 0; a < atoms; ++a)
        for (int b = a + 1; b < atoms; ++b, ++pair) {
            Real step[3];
            Real squared = 0;
            for (int c = 0; c < 3; ++c) {
                step[c] = static_cast<Real>(x[3 * b + c]) - x[3 * a + c];
                squared += step[c] * step[c];
            }
            const Real inverse = 1 / std::sqrt(squared);
            out.value(pair) = inverse;
            for (int c = 0; c < 3; ++c) {
                const Real slope = step[c] * inverse * inverse * inverse;
                out.jacobian(pair, 3 * a + c) = slope;
                out.jacobian(pair, 3 * b + c) = -slope;
            }
        }
    return out;
}

inline std::vector<Features> featuresOf(const std::vector<double>& rows,
                                        int n_coords)
{
    std::vector<Features> out;
    for (std::size_t at = 0; at < rows.size();
         at += static_cast<std::size_t>(n_coords))
        out.push_back(inverseDistances(rows.data() + at, n_coords));
    return out;
}

/// The logarithms the library fits: log s2 and log l.
struct LogParameters {
    Real signal_variance = 0;
    Real length_scale = 0;
};

/// The logarithms a trained model holds.
inline LogParameters fitted(gpr_model_t model)
{
    double length_scale = 0.0, signal_variance = 0.0;
    if (gpr_model_n_lengthscales(model) != 1 ||
        gpr_model_get_lengthscales(model, &length_scale) != GPR_SUCCESS ||
        gpr_model_get_magn_sigma2(model, &signal_variance) != GPR_SUCCESS)
        throw std::runtime_error("the model has no single length scale");
    return {std::log(static_cast<Real>(signal_variance)),
            std::log(static_cast<Real>(length_scale))};
}

/// Joint prior covariance of two batches. `order` 1 and 2 give its first and
/// second derivative in log l. Every block is a combination of
/// c_m = lambda^m k with q = lambda |d|^2, and since d lambda / d log l is
/// -2 lambda,
///   c_m'  = (2 q - 2 m) c_m,
///   c_m'' = ((2 q - 2 m)^2 - 4 q) c_m.
/// The derivative in log s2 is the covariance itself.
inline Matrix priorCovariance(const std::vector<Features>& rows,
                              const std::vector<Features>& columns,
                              const LogParameters& w, int order = 0)
{
    const Eigen::Index n = static_cast<Eigen::Index>(rows.size());
    const Eigen::Index m = static_cast<Eigen::Index>(columns.size());
    const Eigen::Index d = rows.front().jacobian.cols();
    const Real lambda = std::exp(-2 * w.length_scale);
    Matrix out(n * (1 + d), m * (1 + d));
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < m; ++j) {
            const Features& x = rows[static_cast<std::size_t>(i)];
            const Features& y = columns[static_cast<std::size_t>(j)];
            const Vector delta = x.value - y.value;
            const Real q = lambda * delta.squaredNorm();
            const Real k = std::exp(w.signal_variance - q);
            Real c[3];
            for (int p = 0; p < 3; ++p) {
                const Real first = 2 * q - 2 * p;
                const Real factor = order == 0   ? Real(1)
                                    : order == 1 ? first
                                                 : first * first - 4 * q;
                c[p] = factor * std::pow(lambda, Real(p)) * k;
            }
            const Vector left = x.jacobian.transpose() * delta;
            const Vector right = y.jacobian.transpose() * delta;
            const Matrix inner = x.jacobian.transpose() * y.jacobian;
            out(i, j) = c[0];
            for (Eigen::Index a = 0; a < d; ++a) {
                out((1 + a) * n + i, j) = -2 * c[1] * left(a);
                out(i, (1 + a) * m + j) = 2 * c[1] * right(a);
                for (Eigen::Index b = 0; b < d; ++b)
                    out((1 + a) * n + i, (1 + b) * m + j) =
                        2 * c[1] * inner(a, b) - 4 * c[2] * left(a) * right(b);
            }
        }
    return out;
}

/// The process conditioned on energies E and gradients G at the rows R, with
/// the logarithms `w` held fixed.
///
/// The model works on (E - mean) / scale and G / scale, where the scale is the
/// unbiased standard deviation of the energies. `w` and `jitter` belong to
/// that frame; `noise` is the likelihood variance in the units of E and
/// applies to every channel.
class Posterior {
public:
    Posterior(const std::vector<double>& R, const std::vector<double>& E,
              const std::vector<double>& G, int n_coords,
              const LogParameters& w, Real noise, Real jitter)
        : w_(w), rows_(featuresOf(R, n_coords))
    {
        const Eigen::Index n = static_cast<Eigen::Index>(E.size());
        for (const double e: E)
            mean_ += e;
        mean_ /= n;
        Real squares = 0;
        for (const double e: E)
            squares += (e - mean_) * (e - mean_);
        scale_ = std::sqrt(squares / (n - 1));

        targets_.resize(n * (1 + n_coords));
        for (Eigen::Index i = 0; i < n; ++i) {
            targets_(i) = (E[static_cast<std::size_t>(i)] - mean_) / scale_;
            for (int c = 0; c < n_coords; ++c)
                targets_((1 + c) * n + i) =
                    G[static_cast<std::size_t>(i * n_coords + c)] / scale_;
        }
        diagonal_ = noise / (scale_ * scale_) + jitter;
        signal_ = priorCovariance(rows_, rows_, w_);
        covariance_ = signal_;
        covariance_.diagonal().array() += diagonal_;
        factor_.compute(covariance_);
        if (factor_.info() != Eigen::Success)
            throw std::runtime_error("the reference covariance is indefinite");
        weights_ = factor_.solve(targets_);
    }

    [[nodiscard]] Real scale() const
    {
        return scale_;
    }
    [[nodiscard]] Real diagonal() const
    {
        return diagonal_;
    }
    /// Covariance of the standardised observations, noise included.
    [[nodiscard]] const Matrix& covariance() const
    {
        return covariance_;
    }
    [[nodiscard]] const Vector& weights() const
    {
        return weights_;
    }
    [[nodiscard]] Matrix solve(const Matrix& right) const
    {
        return factor_.solve(right);
    }

    /// First derivatives of covariance() in log s2 and in log l.
    [[nodiscard]] std::vector<Matrix> covarianceSlopes() const
    {
        return {signal_, priorCovariance(rows_, rows_, w_, 1)};
    }

    /// Negative log marginal likelihood of the standardised observations.
    [[nodiscard]] Real objective() const
    {
        const Real log_determinant =
            2 * factor_.matrixLLT().diagonal().array().log().sum();
        return (targets_.dot(weights_) + log_determinant +
                static_cast<Real>(targets_.size()) *
                    std::log(2 * std::numbers::pi_v<Real>)) /
               2;
    }

    /// Its gradient in (log s2, log l):
    ///   tr(K^-1 K_i) / 2 - a^T K_i a / 2,   a = K^-1 y.
    [[nodiscard]] Eigen::Matrix<Real, 2, 1> objectiveGradient() const
    {
        const std::vector<Matrix> slope = covarianceSlopes();
        Eigen::Matrix<Real, 2, 1> out;
        for (int i = 0; i < 2; ++i)
            out(i) =
                (solve(slope[i]).trace() - weights_.dot(slope[i] * weights_)) /
                2;
        return out;
    }

    /// Its Hessian:
    ///   tr(K^-1 K_ij) / 2 - tr(K^-1 K_i K^-1 K_j) / 2
    ///   + a^T K_i K^-1 K_j a - a^T K_ij a / 2.
    [[nodiscard]] Eigen::Matrix<Real, 2, 2> objectiveHessian() const
    {
        const std::vector<Matrix> slope = covarianceSlopes();
        const Matrix solved[2] = {solve(slope[0]), solve(slope[1])};
        const Matrix curved = priorCovariance(rows_, rows_, w_, 2);
        Eigen::Matrix<Real, 2, 2> out;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                const Matrix& second = i + j == 0   ? slope[0]
                                       : i + j == 1 ? slope[1]
                                                    : curved;
                out(i, j) =
                    solve(second).trace() / 2 -
                    (solved[i].array() * solved[j].transpose().array()).sum() /
                        2 +
                    (slope[i] * weights_).dot(solved[j] * weights_) -
                    weights_.dot(second * weights_) / 2;
            }
        return out;
    }

    /// Prior covariance of the channels at Q with the observations, in the
    /// standardised frame, one row per channel.
    [[nodiscard]] Matrix cross(const std::vector<double>& Q,
                               int order = 0) const
    {
        return priorCovariance(featuresOf(Q, coordinates()), rows_, w_, order);
    }

    /// Posterior mean of the energies and gradients at Q.
    [[nodiscard]] Vector mean(const std::vector<double>& Q) const
    {
        Vector out = scale_ * (cross(Q) * weights_);
        out.head(static_cast<Eigen::Index>(Q.size()) / coordinates()).array() +=
            mean_;
        return out;
    }

    /// Derivative of mean(Q) in (log s2, log l), one column each:
    ///   scale (k_i - k K^-1 K_i) a.
    [[nodiscard]] Matrix meanSlopes(const std::vector<double>& Q) const
    {
        const std::vector<Matrix> slope = covarianceSlopes();
        const Matrix k = cross(Q);
        const Matrix k_slope[2] = {k, cross(Q, 1)};
        Matrix out(k.rows(), 2);
        for (int i = 0; i < 2; ++i)
            out.col(i) = scale_ * (k_slope[i] * weights_ -
                                   k * solve(slope[i] * weights_));
        return out;
    }

    /// Joint posterior covariance of the noise-free energies and gradients at
    /// Q, in the units of the observations.
    [[nodiscard]] Matrix jointCovariance(const std::vector<double>& Q) const
    {
        const std::vector<Features> points = featuresOf(Q, coordinates());
        const Matrix k = priorCovariance(points, rows_, w_);
        const Matrix solved = solve(k.transpose());
        return scale_ * scale_ *
               (priorCovariance(points, points, w_) - k * solved);
    }

private:
    [[nodiscard]] int coordinates() const
    {
        return static_cast<int>(rows_.front().jacobian.cols());
    }

    LogParameters w_;
    std::vector<Features> rows_;
    Real mean_ = 0;
    Real scale_ = 0;
    Real diagonal_ = 0;
    Vector targets_;
    Matrix signal_;
    Matrix covariance_;
    Eigen::LLT<Matrix> factor_;
    Vector weights_;
};

/// The constant of the rounding bounds of the tests: gamma = 8 M u for M
/// scalar observations and the unit roundoff u. A solve with a computed
/// Cholesky factor is exact for a matrix K + D with
///
///   |D|_2 <= (3 M + 1) u | |R^T| |R| |_2 <= (3 M + 1) u |R|_F^2
///          = (3 M + 1) u tr(K)
///
/// (N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
/// SIAM 2002, doi:10.1137/1.9780898718027, Theorem 10.4). gamma counts it for
/// the library and again for the reference, whose long double is a double on
/// some platforms, and leaves 2 M u for the entries of K, the mean and the
/// scale of the energies, which carry a few u each.
inline Real roundingUnit(const Posterior& dense)
{
    return static_cast<Real>(4 * dense.weights().size()) *
           std::numeric_limits<double>::epsilon();
}

}  // namespace dense_joint_reference

#endif  // GPR_TESTS_DENSE_JOINT_REFERENCE_H_
