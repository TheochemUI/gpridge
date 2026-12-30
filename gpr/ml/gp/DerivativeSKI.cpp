// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "gpr/ml/gp/DerivativeSKI.h"

#include <rgsafemath_exp.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gpr {
namespace ski {

namespace {

/// Keys' a = -1/2, the choice that makes the interpolant third-order accurate.
constexpr double kKeysA = -0.5;

double seKernel(double r, double lengthscale) noexcept
{
    const double s = r / lengthscale;
    return rgsafemath_exp_scalar(-0.5 * s * s);
}

}  // namespace

double cubicConvolutionWeight(double s) noexcept
{
    const double a = std::fabs(s);
    if (a < 1.0) {
        return ((kKeysA + 2.0) * a - (kKeysA + 3.0)) * a * a + 1.0;
    }
    if (a < 2.0) {
        return ((kKeysA * a - 5.0 * kKeysA) * a + 8.0 * kKeysA) * a -
               4.0 * kKeysA;
    }
    return 0.0;
}

double cubicConvolutionWeightDerivative(double s) noexcept
{
    const double a = std::fabs(s);
    // d|s|/ds is the sign; at s == 0 the weight is smooth with zero slope.
    const double sign = (s > 0.0) ? 1.0 : ((s < 0.0) ? -1.0 : 0.0);
    if (a < 1.0) {
        return sign * (3.0 * (kKeysA + 2.0) * a * a - 2.0 * (kKeysA + 3.0) * a);
    }
    if (a < 2.0) {
        return sign * (3.0 * kKeysA * a * a - 10.0 * kKeysA * a + 8.0 * kKeysA);
    }
    return 0.0;
}

UniformGrid::UniformGrid(double lo, double hi, Eigen::Index m)
{
    if (m < 4) throw std::invalid_argument("SKI grid needs at least 4 points");
    if (!(hi >= lo)) throw std::invalid_argument("SKI grid bounds inverted");
    m_ = m;
    // Two cells of padding at each end so an interior input keeps four
    // neighbours; a degenerate span still yields a usable unit spacing.
    // Those cells leave m - 5 steps between the endpoints. Zero steps cannot
    // cover a positive span: the quotient is Inf and indexOf is NaN.
    const double span = hi - lo;
    const Eigen::Index steps = m - 5;
    if (span > 0.0 && steps == 0) {
        throw std::invalid_argument(
            "SKI grid needs an interior interval to span a positive range");
    }
    h_ = (span > 0.0) ? span / static_cast<double>(steps) : 1.0;
    origin_ = lo - 2.0 * h_;
}

InterpolationWeights interpolate(const UniformGrid& grid,
                                 const Eigen::VectorXd& x)
{
    InterpolationWeights out;
    const Eigen::Index n = x.size();
    const Eigen::Index m = grid.size();
    out.W = Eigen::MatrixXd::Zero(n, m);
    out.dW = Eigen::MatrixXd::Zero(n, m);
    out.out_of_grid = 0;
    const double inv_h = 1.0 / grid.spacing();

    for (Eigen::Index i = 0; i < n; ++i) {
        const double t = grid.indexOf(x(i));
        const Eigen::Index base = static_cast<Eigen::Index>(std::floor(t));
        bool supported = false;
        for (Eigen::Index k = -1; k <= 2; ++k) {
            const Eigen::Index j = base + k;
            if (j < 0 || j >= m) continue;
            const double s = t - static_cast<double>(j);
            const double w = cubicConvolutionWeight(s);
            const double dw = cubicConvolutionWeightDerivative(s);
            // Keys' weight vanishes at |s| = 1 while its derivative there is
            // -/+ 1/2, so a zero weight does not mean the stencil point is
            // inert: dropping it on w == 0 zeroes the derivative row of every
            // input that lands on a grid node.
            if (w == 0.0 && dw == 0.0) continue;
            out.W(i, j) = w;
            // d/dx = d/ds * ds/dx, and ds/dx = 1/h.
            out.dW(i, j) = dw * inv_h;
            supported = true;
        }
        if (!supported) ++out.out_of_grid;
    }
    return out;
}

DerivativeSKI::DerivativeSKI(const Eigen::VectorXd& x, double lengthscale,
                             Eigen::Index m)
    : grid_(x.size() > 0 ? x.minCoeff() : 0.0,
            x.size() > 0 ? x.maxCoeff() : 0.0, m),
      x_(x),
      lengthscale_(lengthscale),
      n_(x.size())
{
    if (!(lengthscale > 0.0)) {
        throw std::invalid_argument("SKI lengthscale must be positive");
    }
    const InterpolationWeights w = interpolate(grid_, x);
    W_ = w.W;
    dW_ = w.dW;
    out_of_grid_ = w.out_of_grid;

    // A stationary kernel on a uniform grid gives a symmetric Toeplitz K_UU,
    // so its first row determines it.
    kuu_row_.resize(m);
    for (Eigen::Index j = 0; j < m; ++j) {
        kuu_row_(j) = seKernel(grid_.at(j) - grid_.at(0), lengthscale_);
    }
}

Eigen::VectorXd DerivativeSKI::applyGridKernel(const Eigen::VectorXd& v) const
{
    const Eigen::Index m = grid_.size();
    if (v.size() != m) {
        throw std::invalid_argument("grid kernel multiply: size mismatch");
    }
    // Direct Toeplitz application. An FFT would make this m log m; at the sizes
    // where D-SKI is even a candidate the quadratic form is not the bottleneck,
    // and this keeps the reference implementation exact.
    Eigen::VectorXd y(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        double acc = 0.0;
        for (Eigen::Index j = 0; j < m; ++j) {
            acc += kuu_row_(std::abs(i - j)) * v(j);
        }
        y(i) = acc;
    }
    return y;
}

Eigen::MatrixXd DerivativeSKI::denseJoint() const
{
    const Eigen::Index m = grid_.size();
    Eigen::MatrixXd kuu(m, m);
    for (Eigen::Index i = 0; i < m; ++i) {
        for (Eigen::Index j = 0; j < m; ++j) {
            kuu(i, j) = kuu_row_(std::abs(i - j));
        }
    }
    Eigen::MatrixXd stacked(2 * n_, m);
    stacked.topRows(n_) = W_;
    stacked.bottomRows(n_) = dW_;
    return stacked * kuu * stacked.transpose();
}

Eigen::MatrixXd DerivativeSKI::exactJoint(const Eigen::VectorXd& x,
                                          double lengthscale)
{
    const Eigen::Index n = x.size();
    const double l2 = lengthscale * lengthscale;
    Eigen::MatrixXd A(2 * n, 2 * n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            const double d = x(i) - x(j);
            const double k = seKernel(d, lengthscale);
            A(i, j) = k;
            // d/dx_i k = -(x_i - x_j)/l^2 k
            A(n + i, j) = -d / l2 * k;
            A(i, n + j) = d / l2 * k;
            // d2/dx_i dx_j k = (1/l^2 - d^2/l^4) k
            A(n + i, n + j) = (1.0 / l2 - d * d / (l2 * l2)) * k;
        }
    }
    return A;
}

double DerivativeSKI::approximationError() const
{
    const Eigen::MatrixXd exact = exactJoint(x_, lengthscale_);
    const Eigen::MatrixXd approx = denseJoint();
    const double denom = exact.norm();
    if (!(denom > 0.0)) return 0.0;
    return (approx - exact).norm() / denom;
}

Eigen::MatrixXd lanczosLowRank(const Eigen::MatrixXd& A, double tol,
                               Eigen::Index max_rank)
{
    const Eigen::Index n = A.rows();
    if (n == 0) return Eigen::MatrixXd();
    // A symmetric eigendecomposition is the exact answer Lanczos approximates;
    // using it here keeps the rank report about the kernel rather than about
    // Lanczos convergence, which is the quantity in question.
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(A);
    if (es.info() != Eigen::Success) return Eigen::MatrixXd();
    Eigen::VectorXd ev = es.eigenvalues();
    const double total = ev.cwiseMax(0.0).sum();
    if (!(total > 0.0)) return Eigen::MatrixXd::Zero(n, 0);

    // Descending order; keep the leading block holding (1 - tol) of the trace.
    Eigen::Index keep = 0;
    double acc = 0.0;
    const Eigen::Index cap = (max_rank > 0) ? std::min(max_rank, n) : n;
    for (Eigen::Index i = 0; i < cap; ++i) {
        const double lam = std::max(0.0, ev(n - 1 - i));
        acc += lam;
        ++keep;
        if (acc >= (1.0 - tol) * total) break;
    }
    Eigen::MatrixXd F(n, keep);
    for (Eigen::Index i = 0; i < keep; ++i) {
        const double lam = std::max(0.0, ev(n - 1 - i));
        F.col(i) = es.eigenvectors().col(n - 1 - i) * std::sqrt(lam);
    }
    return F;
}

DSkipReport dskipProduct(const Eigen::MatrixXd& x,
                         const Eigen::VectorXd& lengthscales, double tol,
                         Eigen::Index max_rank)
{
    DSkipReport report;
    const Eigen::Index n = x.rows();
    const Eigen::Index d = x.cols();
    if (n == 0 || d == 0 || lengthscales.size() != d) return report;

    // Start from the first dimension's factor, then fold in one dimension at a
    // time. The ARD product is elementwise (Hadamard) in the kernel matrices.
    Eigen::MatrixXd running = Eigen::MatrixXd::Ones(n, n);
    Eigen::MatrixXd exact = Eigen::MatrixXd::Ones(n, n);
    for (Eigen::Index dim = 0; dim < d; ++dim) {
        Eigen::MatrixXd factor(n, n);
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = 0; j < n; ++j) {
                factor(i, j) =
                    seKernel(x(i, dim) - x(j, dim), lengthscales(dim));
            }
        }
        exact = exact.cwiseProduct(factor);
        running = running.cwiseProduct(factor);
        // Compress the running product, which is what D-SKIP does after each
        // multiply to stop the rank compounding.
        const Eigen::MatrixXd F = lanczosLowRank(running, tol, max_rank);
        report.rank_after_product.push_back(F.cols());
        running = F * F.transpose();
    }

    const double denom = exact.norm();
    report.relative_error =
        (denom > 0.0) ? (running - exact).norm() / denom : 0.0;
    const Eigen::MatrixXd Fe = lanczosLowRank(exact, tol, 0);
    report.exact_rank = Fe.cols();
    report.rank_bounded = !report.rank_after_product.empty() &&
                          report.rank_after_product.back() < n;
    return report;
}

}  // namespace ski
}  // namespace gpr
