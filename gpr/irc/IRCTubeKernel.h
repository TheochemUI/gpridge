// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_IRC_TUBE_KERNEL_H_
#define GPR_IRC_TUBE_KERNEL_H_

#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpr::irc {

/// @brief Causal local residual Gaussian process along an affine mass-weighted
/// IRC tube with an exact O(n^3 + n^2 D) structured dense posterior.
///
/// Coordinates q are scaled by sqrt(M) / step around the accepted anchor x0,
/// with frozen unit tangent t, longitudinal abscissa s = t^T q, and transverse
/// offset z = (I - t t^T) q. The kernel is k(q, r) = A(s, s') + B(s, s') z^T z'
/// where A is Matern-5/2 conditioned on a(0) = a'(0) = 0 and B is Matern-5/2
/// conditioned on b(0) = 0, enforcing exact anchor interpolation f(0) = 0,
/// grad f(0) = 0 while leaving the physical Hessian sign unconstrained.
class IRCTubeKernel {
    using Matrix = Eigen::MatrixXd;
    using Vector = Eigen::VectorXd;
    struct Row {
        double s;
        int d;
    };

    std::vector<Row> v_, w_;
    Vector t_, alpha_, hvec_;
    double hcoef_ = 0.0;
    Matrix base_, correction_;

    static double radial(double x, int d)
    {
        constexpr double a = 2.2360679774997896964;
        const double r = std::abs(x);
        const double w = a * r;
        const double e = std::exp(-w);
        switch (d) {
            case 0:
                return (1.0 + w + w * w / 3.0) * e;
            case 1:
                return -(a * a / 3.0) * x * (1.0 + w) * e;
            case 2:
                return (a * a / 3.0) * (w * w - w - 1.0) * e;
            case 3:
                return (a * a * a * a / 3.0) * x * (3.0 - w) * e;
            default:
                throw std::logic_error("unsupported derivative");
        }
    }

    static double raw(Row x, Row y)
    {
        return (y.d % 2 ? -1.0 : 1.0) * radial(x.s - y.s, x.d + y.d);
    }

    static double k(Row x, Row y, bool a)
    {
        const Row zero{0.0, 0};
        const Row dzero{0.0, 1};
        double out = raw(x, y) - raw(x, zero) * raw(zero, y);
        if (a) out -= raw(x, dzero) * raw(dzero, y) / (5.0 / 3.0);
        return out;
    }

    static Matrix gram(const std::vector<Row>& l, const std::vector<Row>& r,
                       bool a)
    {
        Matrix m(static_cast<Eigen::Index>(l.size()),
                 static_cast<Eigen::Index>(r.size()));
        for (Eigen::Index i = 0; i < m.rows(); ++i) {
            for (Eigen::Index j = 0; j < m.cols(); ++j) {
                m(i, j) = k(l[static_cast<std::size_t>(i)],
                            r[static_cast<std::size_t>(j)], a);
            }
        }
        return m;
    }

    Matrix bmean(Row q) const
    {
        const Matrix bv = gram({q}, v_, false);
        return bv * base_ + gram({q}, w_, false) * correction_;
    }

    double amean(Row q) const
    {
        return (gram({q}, w_, true) * alpha_)(0);
    }

public:
    /// @brief Assemble the dense (D+1) x (D+1) joint [E, G] reference block.
    static Matrix jointBlock(const Vector& q, const Vector& r, const Vector& t)
    {
        const double s = t.dot(q);
        const double v = t.dot(r);
        const Vector z = q - s * t;
        const Vector w = r - v * t;
        const double zw = z.dot(w);
        auto a = [&](int i, int j) { return k({s, i}, {v, j}, true); };
        auto b = [&](int i, int j) { return k({s, i}, {v, j}, false); };
        Matrix B(q.size() + 1, q.size() + 1);
        B(0, 0) = a(0, 0) + b(0, 0) * zw;
        B.block(1, 0, q.size(), 1) = (a(1, 0) + b(1, 0) * zw) * t + b(0, 0) * w;
        B.block(0, 1, 1, q.size()) =
            ((a(0, 1) + b(0, 1) * zw) * t + b(0, 0) * z).transpose();
        B.bottomRightCorner(q.size(), q.size()) =
            (a(1, 1) + b(1, 1) * zw - b(0, 0)) * t * t.transpose() +
            b(1, 0) * t * z.transpose() + b(0, 1) * w * t.transpose();
        B.bottomRightCorner(q.size(), q.size()).diagonal().array() += b(0, 0);
        return B;
    }

    /// @brief Fit the structured posterior on n scaled observations (Q, E, G)
    /// along frozen tangent direction `tangent` with positive noise std `noise`.
    IRCTubeKernel(const Matrix& Q, const Vector& E, const Matrix& G,
                  const Vector& tangent, double noise)
    {
        if (Q.rows() == 0 || Q.cols() == 0 || E.size() != Q.rows() ||
            G.rows() != Q.rows() || G.cols() != Q.cols() ||
            tangent.size() != Q.cols() || !(tangent.norm() > 0.0) ||
            !std::isfinite(tangent.norm()) || !(noise > 0.0) ||
            !(noise * noise > 0.0) || !std::isfinite(noise * noise) ||
            !Q.allFinite() || !E.allFinite() || !G.allFinite() ||
            !tangent.allFinite()) {
            throw std::invalid_argument("invalid IRC tube data");
        }
        t_ = tangent.normalized();
        const Eigen::Index n = Q.rows();
        const Vector s = Q * t_;
        const Vector gs = G * t_;
        const Matrix Z = Q - s * t_.transpose();
        const Matrix gz = G - gs * t_.transpose();
        v_.reserve(static_cast<std::size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i) v_.push_back({s(i), 0});
        w_ = v_;
        w_.reserve(static_cast<std::size_t>(2 * n));
        for (Eigen::Index i = 0; i < n; ++i) w_.push_back({s(i), 1});

        Matrix A = gram(v_, v_, false);
        A.diagonal().array() += noise * noise;
        Eigen::LLT<Matrix> factor(A);
        if (factor.info() != Eigen::Success)
            throw std::runtime_error("transverse LLT failed");
        base_ = factor.solve(gz);

        const Matrix K = gram(w_, v_, false);
        const Matrix C = gram(w_, w_, false) - K * factor.solve(K.transpose());
        Matrix Z2(2 * n, Q.cols());
        Z2 << Z, Z;
        Matrix M = gram(w_, w_, true) + C.cwiseProduct(Z2 * Z2.transpose());
        M.diagonal().array() += noise * noise;
        M = (M + M.transpose()).eval() * 0.5;
        Vector Y(2 * n);
        Y << E, gs;
        Y -= ((K * base_).cwiseProduct(Z2)).rowwise().sum();
        Eigen::LLT<Matrix> llt(M);
        if (llt.info() != Eigen::Success)
            throw std::runtime_error("longitudinal LLT failed");
        alpha_ = llt.solve(Y);

        correction_ = alpha_.asDiagonal() * Z2;
        base_ -= factor.solve(K.transpose()) * correction_;
        base_ -= (base_ * t_) * t_.transpose();
        correction_ -= (correction_ * t_) * t_.transpose();
        hcoef_ = amean({0.0, 2});
        hvec_ = bmean({0.0, 1}).transpose();
    }

    /// @brief Evaluate posterior mean residual energy and scaled gradient at q.
    [[nodiscard]] std::pair<double, Vector> evaluate(const Vector& q) const
    {
        if (q.size() != t_.size() || !q.allFinite())
            throw std::invalid_argument("invalid tube query");
        const double s = t_.dot(q);
        const Vector z = q - s * t_;
        const Matrix b = bmean({s, 0});
        const Matrix db = bmean({s, 1});
        return {amean({s, 0}) + (b * z)(0),
                (amean({s, 1}) + (db * z)(0)) * t_ + b.transpose()};
    }

    /// @brief Apply exact rank-<=2 posterior mean Hessian correction at q = 0.
    [[nodiscard]] Vector hess0(const Vector& v) const
    {
        if (v.size() != t_.size() || !v.allFinite())
            throw std::invalid_argument("invalid tube Hessian direction");
        const double s = t_.dot(v);
        return (hcoef_ * s + hvec_.dot(v)) * t_ + s * hvec_;
    }

    /// @brief Assemble the dense rank-<=2 posterior mean Hessian at q = 0.
    [[nodiscard]] Matrix hess0() const
    {
        return hcoef_ * t_ * t_.transpose() + t_ * hvec_.transpose() +
               hvec_ * t_.transpose();
    }
};

}  // namespace gpr::irc

#endif
