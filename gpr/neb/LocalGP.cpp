// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "LocalGP.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <rgsafemath_log.hpp>
#include <rgsafemath_scalar.hpp>

#include "../linalg/ExactSchur.h"
#include "../ml/PhaseTimers.h"
#include "../ml/RgminLbfgs.h"

namespace gpr {
namespace neb {

LocalCartesianGP::LocalCartesianGP(Eigen::Index input_dim,
                                   std::vector<Eigen::Index> gradient_dofs)
    : input_dim_(input_dim),
      dim_(static_cast<Eigen::Index>(gradient_dofs.size())),
      dofs_(std::move(gradient_dofs))
{
}

void LocalCartesianGP::setNoise(double energy_sigma, double gradient_sigma)
{
    noise_energy_ = std::max(energy_sigma, 1e-8);
    noise_gradient_ = std::max(gradient_sigma, 1e-8);
    conditioned_ = false;
    structure_changed_ = true;
}

void LocalCartesianGP::setWindow(int max_observations)
{
    window_ = std::max(2, max_observations);
    if (static_cast<int>(obs_.size()) > window_) {
        while (static_cast<int>(obs_.size()) > window_)
            obs_.pop_front();
        structure_changed_ = true;
        conditioned_ = false;
    }
}

void LocalCartesianGP::setLengthScaleBounds(double lower, double upper)
{
    ell_lower_ = std::max(lower, 1e-4);
    ell_upper_ = std::max(upper, ell_lower_ * 2.0);
    const double clamped = std::clamp(ell_, ell_lower_, ell_upper_);
    if (clamped != ell_) {
        ell_ = clamped;
        structure_changed_ = true;
        conditioned_ = false;
    }
}

void LocalCartesianGP::setHyperparameters(double signal_variance,
                                          double length_scale)
{
    if (std::isfinite(signal_variance) && signal_variance > 0.0)
        sf2_ = signal_variance;
    if (std::isfinite(length_scale) && length_scale > 0.0)
        ell_ = std::clamp(length_scale, ell_lower_, ell_upper_);
    conditioned_ = false;
    structure_changed_ = true;
}

void LocalCartesianGP::setHyperparametersFromData(double factor)
{
    if (obs_.size() < 2) return;
    std::vector<double> nearest;
    nearest.reserve(obs_.size());
    double e_min = std::numeric_limits<double>::infinity();
    double e_max = -std::numeric_limits<double>::infinity();
    for (std::size_t a = 0; a < obs_.size(); ++a) {
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t b = 0; b < obs_.size(); ++b) {
            if (a == b) continue;
            best = std::min(best, (obs_[a].x - obs_[b].x).norm());
        }
        if (std::isfinite(best) && best > 0.0) nearest.push_back(best);
        e_min = std::min(e_min, obs_[a].energy);
        e_max = std::max(e_max, obs_[a].energy);
    }
    if (nearest.empty()) return;
    std::nth_element(nearest.begin(),
                     nearest.begin() + static_cast<long>(nearest.size() / 2),
                     nearest.end());
    const double spacing = nearest[nearest.size() / 2];
    const double half_spread = 0.5 * (e_max - e_min);
    setHyperparameters(std::max(half_spread * half_spread, 1e-3),
                       std::max(factor, 1.0) * spacing);
}

bool LocalCartesianGP::add(const Eigen::VectorXd& x, double energy,
                           const Eigen::VectorXd& local_gradient,
                           double duplicate_distance)
{
    if (x.size() != input_dim_ || local_gradient.size() != dim_) return false;
    if (!std::isfinite(energy) || !x.allFinite() || !local_gradient.allFinite())
        return false;
    Eigen::VectorXd local(dim_);
    for (Eigen::Index k = 0; k < dim_; ++k) {
        const Eigen::Index dof = dofs_[static_cast<std::size_t>(k)];
        if (dof < 0 || dof >= x.size()) return false;
        local(k) = x(dof);
    }
    // The caller passes the reach, including a sameInputDistance() value.
    // One matching row is overwritten in place. Dropping every neighbour
    // and appending the new row reorders the window, so the history probe
    // and the live factor no longer name the same geometries.
    for (auto& observation: obs_) {
        const double dist = (observation.x - x).norm();
        if (std::isfinite(dist) && dist <= duplicate_distance) {
            observation.x = x;
            observation.local = local;
            observation.energy = energy;
            observation.gradient = local_gradient;
            conditioned_ = false;
            structure_changed_ = true;
            return true;
        }
    }
    obs_.push_back({x, local, energy, local_gradient});
    if (static_cast<int>(obs_.size()) > window_) {
        const int drop = std::max(1, window_ / 4);
        for (int k = 0; k < drop && obs_.size() > 1; ++k)
            obs_.pop_front();
        structure_changed_ = true;
    }
    conditioned_ = false;
    return true;
}

void LocalCartesianGP::retainedInputs(
    std::vector<Eigen::VectorXd>& inputs) const
{
    inputs.clear();
    inputs.reserve(obs_.size());
    for (const auto& observation: obs_)
        inputs.push_back(observation.x);
}

double LocalCartesianGP::sameInputDistance(double duplicate_distance) const
{
    // kernelBlock's energy entry is sf2 * exp(-0.5 * ||dx||^2 / ell^2).
    // assemble adds noise_energy_^2 on that diagonal. The reach is the
    // distance at which that entry has fallen from sf2 by the noise
    // variance, at ell_lower_. A closer pair is one row at every
    // admissible length scale.
    double reach = 0.0;
    if (std::isfinite(duplicate_distance))
        reach = std::max(0.0, duplicate_distance);
    else if (duplicate_distance > 0.0)
        reach = duplicate_distance;
    const double noise2 = noise_energy_ * noise_energy_;
    if (std::isfinite(sf2_) && std::isfinite(ell_lower_) && sf2_ > noise2 &&
        ell_lower_ > 0.0) {
        const double ratio = noise2 / sf2_;
        if (ratio > 0.0 && ratio < 1.0) {
            const double q = -2.0 * rgsafemath::log_table(1.0 - ratio);
            const double r = ell_lower_ * std::sqrt(q);
            if (std::isfinite(r)) reach = std::max(reach, r);
        }
    }
    return reach;
}

double LocalCartesianGP::meanStatistic() const
{
    // The constant mean sits at the highest retained energy: a band's
    // images lie below the saddle, and a prior that returns to the barrier
    // height away from the data keeps a polish step from drifting into
    // unobserved low-energy regions.
    double m = -std::numeric_limits<double>::infinity();
    for (const auto& o: obs_)
        m = std::max(m, o.energy);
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
        r += block();
    }
    return y;
}

void LocalCartesianGP::kernelBlock(const Observation& a, const Observation& b,
                                   double sf2, double ell,
                                   Eigen::Ref<Eigen::MatrixXd> out,
                                   Eigen::MatrixXd* dout) const
{
    const double inv2 = 1.0 / (ell * ell);
    const double inv4 = inv2 * inv2;
    const double q = (a.x - b.x).squaredNorm() * inv2;
    // A one-bit change in the covariance can change which observation the
    // moving window keeps. Use the same range reduction and fused scale
    // step on every host, including during length-scale optimization.
    const double k = sf2 * rgsafemath::exp_table(-0.5 * q);
    const Eigen::VectorXd r = a.local - b.local;
    out(0, 0) = k;
    out.row(0).segment(1, dim_) = (k * inv2) * r.transpose();
    out.col(0).segment(1, dim_) = (-k * inv2) * r;
    out.block(1, 1, dim_, dim_) = (-k * inv4) * (r * r.transpose());
    out.block(1, 1, dim_, dim_).diagonal().array() += k * inv2;
    if (dout) {
        Eigen::MatrixXd& d = *dout;
        d.resize(block(), block());
        d(0, 0) = k * q;
        d.row(0).segment(1, dim_) = (k * (q - 2.0) * inv2) * r.transpose();
        d.col(0).segment(1, dim_) = (-k * (q - 2.0) * inv2) * r;
        d.block(1, 1, dim_, dim_) =
            (-k * (q - 4.0) * inv4) * (r * r.transpose());
        d.block(1, 1, dim_, dim_).diagonal().array() += k * (q - 2.0) * inv2;
    }
}

void LocalCartesianGP::assemble(double sf2, double ell, Eigen::MatrixXd& K,
                                Eigen::MatrixXd* dK_dlogell) const
{
    const Eigen::Index n = rows();
    const Eigen::Index b = block();
    K.setZero(n, n);
    if (dK_dlogell) dK_dlogell->setZero(n, n);
    const Eigen::Index count = static_cast<Eigen::Index>(obs_.size());
    Eigen::MatrixXd dblock;
    for (Eigen::Index a = 0; a < count; ++a) {
        for (Eigen::Index c = a; c < count; ++c) {
            kernelBlock(obs_[static_cast<std::size_t>(a)],
                        obs_[static_cast<std::size_t>(c)], sf2, ell,
                        K.block(a * b, c * b, b, b),
                        dK_dlogell ? &dblock : nullptr);
            if (dK_dlogell) dK_dlogell->block(a * b, c * b, b, b) = dblock;
            if (c != a) {
                K.block(c * b, a * b, b, b) =
                    K.block(a * b, c * b, b, b).transpose();
                if (dK_dlogell)
                    dK_dlogell->block(c * b, a * b, b, b) = dblock.transpose();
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
    const double sf2 = rgsafemath::exp_table(theta(0));
    const double ell = rgsafemath::exp_table(theta(1));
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
    for (Eigen::Index i = 0; i < n; ++i)
        logdet += 2.0 * rgsafemath::log_table(L(i, i));
    const double nlml =
        0.5 * y.dot(alpha) + 0.5 * logdet +
        0.5 * static_cast<double>(n) * rgsafemath::log_table(2.0 * M_PI);
    const Eigen::MatrixXd Kinv = llt.solve(Eigen::MatrixXd::Identity(n, n));
    // d/dlog sf2: the kernel part of K scales with sf2, the noise does not.
    Eigen::MatrixXd dKs = K;
    const Eigen::Index b = block();
    for (Eigen::Index a = 0; a < static_cast<Eigen::Index>(obs_.size()); ++a) {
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
    return objective(Eigen::Vector2d(rgsafemath::log_table(sf2_),
                                     rgsafemath::log_table(ell_)),
                     g);
}

double LocalCartesianGP::fit(int max_iterations,
                             const std::function<bool()>& stop_requested)
{
    const auto require_budget = [&] {
        if (stop_requested && stop_requested()) throw WallClockLimitReached{};
    };
    require_budget();
    if (obs_.size() < 2) {
        condition();
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double lo = rgsafemath::log_table(ell_lower_);
    const double hi = rgsafemath::log_table(ell_upper_);
    const double sf_lo = rgsafemath::log_table(1e-8);
    const double sf_hi = rgsafemath::log_table(1e6);
    // A quadratic wall outside the admissible box keeps the unconstrained
    // quasi-Newton iterates inside it without a second solver.
    const auto penalised = [&](const Eigen::VectorXd& w, double& value,
                               Eigen::VectorXd& grad) {
        require_budget();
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
        if (!std::isfinite(value)) {
            value = 1e300;
            grad.setZero();
        }
        box(0, sf_lo, sf_hi);
        box(1, lo, hi);
    };
    Eigen::VectorXd w(2);
    w << rgsafemath::log_table(sf2_), rgsafemath::log_table(ell_);
    const double start = negativeLogMarginalLikelihood();
    if (max_iterations > 0) {
        funcmin::RgminLbfgs solver;
        solver.maxiter = static_cast<std::size_t>(max_iterations);
        solver.gtol = 1e-4;
        solver.memory = 8;
        solver.minimize(w, penalised);
        require_budget();
    }
    require_budget();
    const double sf2 = rgsafemath::exp_table(std::clamp(w(0), sf_lo, sf_hi));
    const double ell = rgsafemath::exp_table(std::clamp(w(1), lo, hi));
    const double before_sf2 = sf2_, before_ell = ell_;
    sf2_ = sf2;
    ell_ = ell;
    const double after = negativeLogMarginalLikelihood();
    // The fit never leaves the model worse than its warm start. A
    // non-finite warm start does not reject a finite improvement.
    if (!std::isfinite(after) || (std::isfinite(start) && after > start)) {
        sf2_ = before_sf2;
        ell_ = before_ell;
    }
    structure_changed_ = true;
    conditioned_ = false;
    require_budget();
    condition();
    require_budget();
    return negativeLogMarginalLikelihood();
}

void LocalCartesianGP::fullCondition()
{
    Eigen::MatrixXd K;
    assemble(sf2_, ell_, K, nullptr);
    Eigen::LLT<Eigen::MatrixXd> llt(K);
    if (llt.info() != Eigen::Success) {
        conditioned_ = false;
        factored_obs_ = 0;
        return;
    }
    L_ = llt.matrixL();
    factored_obs_ = static_cast<Eigen::Index>(obs_.size());
    structure_changed_ = false;
    mean_ = meanStatistic();
    alpha_ = L_.transpose().triangularView<Eigen::Upper>().solve(
        L_.triangularView<Eigen::Lower>().solve(targets()));
    conditioned_ = alpha_.allFinite();
}

bool LocalCartesianGP::appendCondition()
{
    const Eigen::Index b = block();
    const Eigen::Index n_old = factored_obs_ * b;
    const Eigen::Index count = static_cast<Eigen::Index>(obs_.size());
    const Eigen::Index n_new = (count - factored_obs_) * b;
    if (n_new <= 0 || n_old <= 0 || L_.rows() != n_old) return false;
    Eigen::MatrixXd Kno(n_new, n_old), Knn(n_new, n_new);
    for (Eigen::Index a = factored_obs_; a < count; ++a) {
        const Eigen::Index ra = (a - factored_obs_) * b;
        for (Eigen::Index c = 0; c < factored_obs_; ++c)
            kernelBlock(obs_[static_cast<std::size_t>(a)],
                        obs_[static_cast<std::size_t>(c)], sf2_, ell_,
                        Kno.block(ra, c * b, b, b), nullptr);
        for (Eigen::Index c = factored_obs_; c < count; ++c)
            kernelBlock(obs_[static_cast<std::size_t>(a)],
                        obs_[static_cast<std::size_t>(c)], sf2_, ell_,
                        Knn.block(ra, (c - factored_obs_) * b, b, b), nullptr);
        Knn(ra, ra) += noise_energy_ * noise_energy_;
        for (Eigen::Index i = 1; i < b; ++i)
            Knn(ra + i, ra + i) += noise_gradient_ * noise_gradient_;
    }
    // L_new = [L 0; B C] with B = Kno L^{-T} and C C^T = Knn - B B^T.
    const Eigen::MatrixXd B =
        L_.triangularView<Eigen::Lower>().solve(Kno.transpose()).transpose();
    const Eigen::MatrixXd S = Knn - B * B.transpose();
    Eigen::LLT<Eigen::MatrixXd> llt(S);
    if (llt.info() != Eigen::Success) return false;
    Eigen::MatrixXd L(n_old + n_new, n_old + n_new);
    L.setZero();
    L.topLeftCorner(n_old, n_old) = L_;
    L.bottomLeftCorner(n_new, n_old) = B;
    L.bottomRightCorner(n_new, n_new) = llt.matrixL();
    L_.swap(L);
    factored_obs_ = count;
    mean_ = meanStatistic();
    alpha_ = L_.transpose().triangularView<Eigen::Upper>().solve(
        L_.triangularView<Eigen::Lower>().solve(targets()));
    conditioned_ = alpha_.allFinite();
    return conditioned_;
}

void LocalCartesianGP::condition()
{
    conditioned_ = false;
    if (obs_.empty()) return;
    if (!structure_changed_ && factored_obs_ > 0 &&
        factored_obs_ <= static_cast<Eigen::Index>(obs_.size())) {
        if (factored_obs_ == static_cast<Eigen::Index>(obs_.size())) {
            mean_ = meanStatistic();
            alpha_ = L_.transpose().triangularView<Eigen::Upper>().solve(
                L_.triangularView<Eigen::Lower>().solve(targets()));
            conditioned_ = alpha_.allFinite();
            return;
        }
        if (appendCondition()) return;
    }
    fullCondition();
}

void LocalCartesianGP::crossBlock(const Eigen::VectorXd& x,
                                  Eigen::MatrixXd& Kx) const
{
    // Rows: energy and local gradient at x; columns: every retained row.
    Kx.resize(0, 0);
    if (x.size() != input_dim_) return;
    const Eigen::Index b = block();
    for (Eigen::Index k = 0; k < dim_; ++k) {
        const Eigen::Index dof = dofs_[static_cast<std::size_t>(k)];
        if (dof < 0 || dof >= x.size()) return;
    }
    Kx.resize(b, rows());
    Observation probe;
    probe.x = x;
    probe.local.resize(dim_);
    for (Eigen::Index k = 0; k < dim_; ++k)
        probe.local(k) = x(dofs_[static_cast<std::size_t>(k)]);
    Eigen::Index c = 0;
    for (const auto& o: obs_) {
        kernelBlock(probe, o, sf2_, ell_, Kx.block(0, c, b, b), nullptr);
        c += b;
    }
}

void LocalCartesianGP::predict(const Eigen::VectorXd& x, double& energy,
                               Eigen::VectorXd& local_gradient) const
{
    local_gradient.setZero(dim_);
    energy = mean_;
    if (!conditioned_ || x.size() != input_dim_) return;
    Eigen::MatrixXd Kx;
    crossBlock(x, Kx);
    if (Kx.rows() != block() || Kx.cols() != alpha_.size()) return;
    const Eigen::VectorXd f = Kx * alpha_;
    energy = mean_ + f(0);
    local_gradient = f.segment(1, dim_);
}

double LocalCartesianGP::energyVariance(const Eigen::VectorXd& x) const
{
    if (!conditioned_ || x.size() != input_dim_) return sf2_;
    Eigen::MatrixXd Kx;
    crossBlock(x, Kx);
    if (Kx.rows() != block() || Kx.cols() != L_.rows()) return sf2_;
    const Eigen::VectorXd kstar = Kx.row(0).transpose();
    const Eigen::VectorXd v = L_.triangularView<Eigen::Lower>().solve(kstar);
    if (!linalg::stablePosteriorVarianceEnabled())
        return std::max(sf2_ - v.squaredNorm(), 0.0);
    linalg::ExactSum pivot;
    pivot.add(sf2_);
    for (Eigen::Index row = 0; row < v.size(); ++row)
        pivot.addProduct(-v(row), v(row));
    double variance = pivot.value();
    linalg::requireStablePosteriorVariance(
        variance, sf2_,
        variance < 0.0 ? linalg::denseCholeskySchurRelativeError(L_) : 0.0);
    return variance;
}

}  // namespace neb
}  // namespace gpr
