// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "LocalGP.h"

#include <algorithm>
#include <cmath>
#include <limits>

#ifdef USE_RGMIN
#include "../ml/RgminLbfgs.h"
#endif

namespace gpr {
namespace neb {

LocalCartesianGP::LocalCartesianGP(Eigen::Index dim) : dim_(dim) {}

void LocalCartesianGP::setNoise(double energy_sigma, double gradient_sigma)
{
    noise_energy_ = std::max(energy_sigma, 1e-8);
    noise_gradient_ = std::max(gradient_sigma, 1e-8);
    conditioned_ = false;
}

void LocalCartesianGP::setWindow(int max_observations)
{
    window_ = std::max(2, max_observations);
    while (static_cast<int>(obs_.size()) > window_) obs_.pop_front();
    conditioned_ = false;
}

void LocalCartesianGP::setLengthScaleBounds(double lower, double upper)
{
    ell_lower_ = std::max(lower, 1e-4);
    ell_upper_ = std::max(upper, ell_lower_ * 2.0);
    ell_ = std::clamp(ell_, ell_lower_, ell_upper_);
}

void LocalCartesianGP::setHyperparameters(double signal_variance,
                                          double length_scale)
{
    if (std::isfinite(signal_variance) && signal_variance > 0.0)
        sf2_ = signal_variance;
    if (std::isfinite(length_scale) && length_scale > 0.0)
        ell_ = std::clamp(length_scale, ell_lower_, ell_upper_);
    conditioned_ = false;
}

bool LocalCartesianGP::add(const Eigen::VectorXd& x, double energy,
                           const Eigen::VectorXd& gradient,
                           double duplicate_distance)
{
    if (x.size() != dim_ || gradient.size() != dim_) return false;
    if (!std::isfinite(energy) || !x.allFinite() || !gradient.allFinite())
        return false;
    for (auto& o: obs_) {
        if ((o.x - x).norm() <= duplicate_distance) {
            o.x = x;
            o.energy = energy;
            o.gradient = gradient;
            conditioned_ = false;
            return true;
        }
    }
    obs_.push_back({x, energy, gradient});
    while (static_cast<int>(obs_.size()) > window_) obs_.pop_front();
    conditioned_ = false;
    return true;
}

double LocalCartesianGP::meanStatistic() const
{
    // The constant mean sits at the highest retained energy: a band's
    // images lie below the saddle, and a prior that returns to the barrier
    // height away from the data keeps a polish step from drifting into
    // unobserved low-energy regions.
    double m = -std::numeric_limits<double>::infinity();
    for (const auto& o: obs_) m = std::max(m, o.energy);
    return std::isfinite(m) ? m : 0.0;
}

Eigen::VectorXd LocalCartesianGP::targets() const
{
    Eigen::VectorXd y(rows());
    const double m = meanStatistic();
    Eigen::Index r = 0;
    for (const auto& o: obs_) {
        y(r) = o.energy - m;
        y.segment(r + 1, dim_) = o.gradient;
        r += dim_ + 1;
    }
    return y;
}

void LocalCartesianGP::assemble(double sf2, double ell, Eigen::MatrixXd& K,
                                Eigen::MatrixXd* dK_dlogell) const
{
    const Eigen::Index n = rows();
    const Eigen::Index b = dim_ + 1;
    K.setZero(n, n);
    if (dK_dlogell) dK_dlogell->setZero(n, n);
    const double inv2 = 1.0 / (ell * ell);
    const double inv4 = inv2 * inv2;
    const Eigen::Index count = static_cast<Eigen::Index>(obs_.size());
    for (Eigen::Index a = 0; a < count; ++a) {
        for (Eigen::Index c = a; c < count; ++c) {
            const Eigen::VectorXd r = obs_[a].x - obs_[c].x;
            const double q = r.squaredNorm() * inv2;
            const double k = sf2 * std::exp(-0.5 * q);
            auto block = K.block(a * b, c * b, b, b);
            block(0, 0) = k;
            block.row(0).segment(1, dim_) = (k * inv2) * r.transpose();
            block.col(0).segment(1, dim_) = (-k * inv2) * r;
            block.block(1, 1, dim_, dim_) =
                (k * inv2) * Eigen::MatrixXd::Identity(dim_, dim_) -
                (k * inv4) * (r * r.transpose());
            if (dK_dlogell) {
                auto dblock = dK_dlogell->block(a * b, c * b, b, b);
                dblock(0, 0) = k * q;
                dblock.row(0).segment(1, dim_) =
                    (k * (q - 2.0) * inv2) * r.transpose();
                dblock.col(0).segment(1, dim_) = (-k * (q - 2.0) * inv2) * r;
                dblock.block(1, 1, dim_, dim_) =
                    (k * (q - 2.0) * inv2) *
                        Eigen::MatrixXd::Identity(dim_, dim_) -
                    (k * (q - 4.0) * inv4) * (r * r.transpose());
            }
            if (c != a) {
                K.block(c * b, a * b, b, b) = block.transpose();
                if (dK_dlogell)
                    dK_dlogell->block(c * b, a * b, b, b) =
                        dK_dlogell->block(a * b, c * b, b, b).transpose();
            }
        }
    }
    for (Eigen::Index a = 0; a < count; ++a) {
        K(a * b, a * b) += noise_energy_ * noise_energy_;
        for (Eigen::Index i = 1; i < b; ++i)
            K(a * b + i, a * b + i) += noise_gradient_ * noise_gradient_;
    }
}

double LocalCartesianGP::objective(const Eigen::Vector2d& theta,
                                   Eigen::Vector2d& gradient) const
{
    const double sf2 = std::exp(theta(0));
    const double ell = std::exp(theta(1));
    const Eigen::Index n = rows();
    Eigen::MatrixXd K, dK;
    assemble(sf2, ell, K, &dK);
    Eigen::LLT<Eigen::MatrixXd> llt(K);
    if (llt.info() != Eigen::Success) {
        gradient.setZero();
        return std::numeric_limits<double>::infinity();
    }
    const Eigen::VectorXd y = targets();
    const Eigen::VectorXd alpha = llt.solve(y);
    const Eigen::MatrixXd L = llt.matrixL();
    double logdet = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) logdet += 2.0 * std::log(L(i, i));
    const double nlml = 0.5 * y.dot(alpha) + 0.5 * logdet +
                        0.5 * static_cast<double>(n) * std::log(2.0 * M_PI);
    const Eigen::MatrixXd Kinv =
        llt.solve(Eigen::MatrixXd::Identity(n, n));
    // d/dlog sf2: the kernel part of K scales with sf2, the noise does not.
    Eigen::MatrixXd dKs = K;
    for (Eigen::Index a = 0; a < static_cast<Eigen::Index>(obs_.size());
         ++a) {
        const Eigen::Index b = dim_ + 1;
        dKs(a * b, a * b) -= noise_energy_ * noise_energy_;
        for (Eigen::Index i = 1; i < b; ++i)
            dKs(a * b + i, a * b + i) -= noise_gradient_ * noise_gradient_;
    }
    const auto grad_for = [&](const Eigen::MatrixXd& dKm) {
        return -0.5 * alpha.dot(dKm * alpha) +
               0.5 * (Kinv.cwiseProduct(dKm)).sum();
    };
    gradient(0) = grad_for(dKs);
    gradient(1) = grad_for(dK);
    return nlml;
}

double LocalCartesianGP::negativeLogMarginalLikelihood() const
{
    Eigen::Vector2d g;
    return objective(Eigen::Vector2d(std::log(sf2_), std::log(ell_)), g);
}

double LocalCartesianGP::fit(int max_iterations)
{
    if (obs_.size() < 2) {
        condition();
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double lo = std::log(ell_lower_);
    const double hi = std::log(ell_upper_);
    const double sf_lo = std::log(1e-8);
    const double sf_hi = std::log(1e6);
    // A quadratic wall outside the admissible box keeps the unconstrained
    // quasi-Newton iterates inside it without a second solver.
    const auto penalised = [&](const Eigen::VectorXd& w, double& value,
                               Eigen::VectorXd& grad) {
        Eigen::Vector2d theta(w(0), w(1));
        Eigen::Vector2d g;
        value = objective(theta, g);
        grad.resize(2);
        grad << g(0), g(1);
        constexpr double wall = 1e3;
        const auto box = [&](int i, double a, double b) {
            if (theta(i) < a) {
                value += wall * (a - theta(i)) * (a - theta(i));
                grad(i) += -2.0 * wall * (a - theta(i));
            } else if (theta(i) > b) {
                value += wall * (theta(i) - b) * (theta(i) - b);
                grad(i) += 2.0 * wall * (theta(i) - b);
            }
        };
        box(0, sf_lo, sf_hi);
        box(1, lo, hi);
        if (!std::isfinite(value)) {
            value = 1e300;
            grad.setZero();
        }
    };
    Eigen::VectorXd w(2);
    w << std::log(sf2_), std::log(ell_);
    const double start = negativeLogMarginalLikelihood();
#ifdef USE_RGMIN
    if (max_iterations > 0) {
        funcmin::RgminLbfgs solver;
        solver.maxiter = static_cast<std::size_t>(max_iterations);
        solver.gtol = 1e-4;
        solver.memory = 8;
        solver.minimize(w, penalised);
    }
#else
    // Backtracking gradient descent on the two parameters.
    double value;
    Eigen::VectorXd grad;
    penalised(w, value, grad);
    double step = 0.5;
    for (int it = 0; it < max_iterations; ++it) {
        Eigen::VectorXd trial = w - step * grad;
        double tv;
        Eigen::VectorXd tg;
        penalised(trial, tv, tg);
        if (tv < value) {
            w = trial;
            value = tv;
            grad = tg;
            step *= 1.2;
        } else {
            step *= 0.5;
            if (step < 1e-6) break;
        }
    }
#endif
    const double sf2 = std::exp(std::clamp(w(0), sf_lo, sf_hi));
    const double ell = std::exp(std::clamp(w(1), lo, hi));
    const double before_sf2 = sf2_, before_ell = ell_;
    sf2_ = sf2;
    ell_ = ell;
    const double after = negativeLogMarginalLikelihood();
    // The fit never leaves the model worse than its warm start.
    if (!(after <= start) || !std::isfinite(after)) {
        sf2_ = before_sf2;
        ell_ = before_ell;
    }
    condition();
    return negativeLogMarginalLikelihood();
}

void LocalCartesianGP::condition()
{
    conditioned_ = false;
    if (obs_.empty()) return;
    Eigen::MatrixXd K;
    assemble(sf2_, ell_, K, nullptr);
    llt_.compute(K);
    if (llt_.info() != Eigen::Success) return;
    mean_ = meanStatistic();
    alpha_ = llt_.solve(targets());
    conditioned_ = alpha_.allFinite();
}

void LocalCartesianGP::crossBlock(const Eigen::VectorXd& x,
                                  Eigen::MatrixXd& Kx) const
{
    // Rows: energy and gradient at x; columns: every retained row.
    const Eigen::Index b = dim_ + 1;
    Kx.setZero(b, rows());
    const double inv2 = 1.0 / (ell_ * ell_);
    const double inv4 = inv2 * inv2;
    Eigen::Index c = 0;
    for (const auto& o: obs_) {
        const Eigen::VectorXd r = x - o.x;
        const double k = sf2_ * std::exp(-0.5 * r.squaredNorm() * inv2);
        auto block = Kx.block(0, c, b, b);
        block(0, 0) = k;
        block.row(0).segment(1, dim_) = (k * inv2) * r.transpose();
        block.col(0).segment(1, dim_) = (-k * inv2) * r;
        block.block(1, 1, dim_, dim_) =
            (k * inv2) * Eigen::MatrixXd::Identity(dim_, dim_) -
            (k * inv4) * (r * r.transpose());
        c += b;
    }
}

void LocalCartesianGP::predict(const Eigen::VectorXd& x, double& energy,
                               Eigen::VectorXd& gradient) const
{
    gradient.setZero(dim_);
    energy = mean_;
    if (!conditioned_ || x.size() != dim_) return;
    Eigen::MatrixXd Kx;
    crossBlock(x, Kx);
    const Eigen::VectorXd f = Kx * alpha_;
    energy = mean_ + f(0);
    gradient = f.segment(1, dim_);
}

double LocalCartesianGP::energyVariance(const Eigen::VectorXd& x) const
{
    if (!conditioned_ || x.size() != dim_) return sf2_;
    Eigen::MatrixXd Kx;
    crossBlock(x, Kx);
    const Eigen::VectorXd kstar = Kx.row(0).transpose();
    const Eigen::VectorXd v = llt_.matrixL().solve(kstar);
    return std::max(sf2_ - v.squaredNorm(), 0.0);
}

}  // namespace neb
}  // namespace gpr
