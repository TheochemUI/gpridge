// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "LocalGP.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>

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
    std::vector<double> nearest(obs_.size(),
                                std::numeric_limits<double>::infinity());
    double e_min = std::numeric_limits<double>::infinity();
    double e_max = -std::numeric_limits<double>::infinity();
    for (std::size_t a = 0; a < obs_.size(); ++a) {
        for (std::size_t b = 0; b < a; ++b) {
            const double distance = localInputDistance(obs_[a].x, obs_[b].x);
            nearest[a] = std::min(nearest[a], distance);
            nearest[b] = std::min(nearest[b], distance);
        }
        e_min = std::min(e_min, obs_[a].energy);
        e_max = std::max(e_max, obs_[a].energy);
    }
    std::erase_if(nearest, [](double distance) {
        return !std::isfinite(distance) || distance <= 0.0;
    });
    if (nearest.empty()) return;
    std::nth_element(nearest.begin(),
                     nearest.begin() + static_cast<long>(nearest.size() / 2),
                     nearest.end());
    const double spacing = nearest[nearest.size() / 2];
    const double half_spread = 0.5 * (e_max - e_min);
    setHyperparameters(std::max(half_spread * half_spread, 1e-3),
                       std::max(factor, 1.0) * spacing);
}

bool LocalCartesianGP::localPosition(const Eigen::VectorXd& x,
                                     Eigen::VectorXd& local) const
{
    if (x.size() != input_dim_) return false;
    local.resize(dim_);
    for (Eigen::Index k = 0; k < dim_; ++k) {
        const Eigen::Index dof = dofs_[static_cast<std::size_t>(k)];
        if (dof < 0 || dof >= x.size()) return false;
        local(k) = x(dof);
    }
    return true;
}

bool LocalCartesianGP::add(const Eigen::VectorXd& x, double energy,
                           const Eigen::VectorXd& local_gradient,
                           double duplicate_distance)
{
    if (local_gradient.size() != dim_) return false;
    if (!std::isfinite(energy) || !x.allFinite() || !local_gradient.allFinite())
        return false;
    Eigen::VectorXd local;
    if (!localPosition(x, local)) return false;
    // The caller passes the reach, including a sameInputDistance() value.
    // One matching row is overwritten in place. Dropping every neighbour
    // and appending the new row reorders the window, so the history probe
    // and the live factor no longer name the same geometries.
    for (auto& observation: obs_) {
        const double dist = localInputDistance(observation.x, x);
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
    // The kernel's energy entry is sf2 * exp(-0.5 * ||dx||^2 / ell^2).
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
            const double q = -2.0 * safemath::ln1pCertified(-ratio);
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

Eigen::VectorXd LocalCartesianGP::targets(double mean) const
{
    Eigen::VectorXd y(rows());
    Eigen::Index r = 0;
    for (const auto& o: obs_) {
        y(r) = o.energy - mean;
        y.segment(r + 1, dim_) = o.gradient;
        r += block();
    }
    return y;
}

// Each assembly owns one displacement buffer. No state is shared between
// queries on the same conditioned model.
struct LocalCartesianGP::Kernel {
    double sf2;
    double inv2;
    Eigen::VectorXd r;

    Kernel(double signal, double length, Eigen::Index dim)
        : sf2(signal), inv2(1.0 / (length * length)), r(dim)
    {
    }

    void fill(const Eigen::VectorXd& x, const Eigen::VectorXd& local,
              const Observation& b, Eigen::Ref<Eigen::MatrixXd> out,
              Eigen::Ref<Eigen::MatrixXd>* dout = nullptr);
};

void LocalCartesianGP::Kernel::fill(const Eigen::VectorXd& x,
                                    const Eigen::VectorXd& local,
                                    const Observation& b,
                                    Eigen::Ref<Eigen::MatrixXd> out,
                                    Eigen::Ref<Eigen::MatrixXd>* dout)
{
    const Eigen::Index dim = r.size();
    const double q = localSquaredDistance(x, b.x) * inv2;
    // A one-bit change in the covariance can change which observation the
    // moving window keeps. Use the same range reduction and fused scale
    // step on every host, including during length-scale optimization.
    const double k = sf2 * safemath::expScalar(-0.5 * q);
    r = local - b.local;
    out(0, 0) = k;
    out.row(0).segment(1, dim) = (k * inv2) * r.transpose();
    // An energy variance uses only the first covariance row.
    if (out.rows() == 1 && !dout) return;
    const double inv4 = inv2 * inv2;
    out.col(0).segment(1, dim) = (-k * inv2) * r;
    // Materialize r_i r_j before scaling. Reassociation of a scaled
    // outer product can make the two halves differ by a rounding.
    auto dyad = out.block(1, 1, dim, dim);
    dyad.noalias() = r * r.transpose();
    if (dout) {
        auto& d = *dout;
        d(0, 0) = k * q;
        d.row(0).segment(1, dim) = (k * (q - 2.0) * inv2) * r.transpose();
        d.col(0).segment(1, dim) = (-k * (q - 2.0) * inv2) * r;
        d.block(1, 1, dim, dim) = (-k * (q - 4.0) * inv4) * dyad;
        d.block(1, 1, dim, dim).diagonal().array() += k * (q - 2.0) * inv2;
    }
    dyad *= -k * inv4;
    dyad.diagonal().array() += k * inv2;
}

void LocalCartesianGP::assemble(double sf2, double ell, Eigen::MatrixXd& K,
                                Eigen::MatrixXd* dK_dlogell,
                                Eigen::MatrixXd* cross) const
{
    const Eigen::Index b = block();
    const Eigen::Index count = static_cast<Eigen::Index>(obs_.size());
    const Eigen::Index start = cross ? factored_obs_ : 0;
    const Eigen::Index n = (count - start) * b;
    K.resize(n, n);
    if (cross) cross->resize(n, start * b);
    if (dK_dlogell) dK_dlogell->resize(n, n);
    Kernel kernel(sf2, ell, dim_);
    // In both the full and bordered factorizations, the later observation
    // is the row. The old-new rectangle and the new triangle meet at start.
    for (Eigen::Index a = start; a < count; ++a) {
        const auto& first = obs_[static_cast<std::size_t>(a)];
        const Eigen::Index row = (a - start) * b;
        for (Eigen::Index c = 0; c < start; ++c)
            kernel.fill(first.x, first.local, obs_[static_cast<std::size_t>(c)],
                        cross->block(row, c * b, b, b));
        for (Eigen::Index c = start; c <= a; ++c) {
            const Eigen::Index col = (c - start) * b;
            auto block = K.block(row, col, b, b);
            std::optional<Eigen::Ref<Eigen::MatrixXd>> derivative;
            if (dK_dlogell)
                derivative.emplace(dK_dlogell->block(row, col, b, b));
            kernel.fill(first.x, first.local, obs_[static_cast<std::size_t>(c)],
                        block, derivative ? &*derivative : nullptr);
            if (row == col) continue;
            K.block(col, row, b, b) = block.transpose();
            if (derivative)
                dK_dlogell->block(col, row, b, b) = derivative->transpose();
        }
    }
    applyNoise(K);
}

void LocalCartesianGP::applyNoise(Eigen::MatrixXd& K) const
{
    const double energy = noise_energy_ * noise_energy_;
    const double gradient = noise_gradient_ * noise_gradient_;
    for (Eigen::Index first = 0; first < K.rows(); first += block()) {
        K(first, first) += energy;
        K.diagonal().segment(first + 1, dim_).array() += gradient;
    }
}

double LocalCartesianGP::objective(const Eigen::Vector2d& theta,
                                   Eigen::Vector2d& gradient) const
{
    return evaluateObjective(safemath::expScalar(theta(0)),
                             safemath::expScalar(theta(1)), &gradient);
}

// A fitted covariance, its centered solve and its likelihood belong to
// the same physical parameters. A logarithm can lose their last bits.
struct LocalCartesianGP::ObjectiveFactor {
    double signal = 0.0;
    double length = 0.0;
    double mean = 0.0;
    double value = std::numeric_limits<double>::infinity();
    Eigen::VectorXd weights;
    std::optional<safemath::SpdFactor> factor;

    bool matches(double sf2, double ell) const noexcept
    {
        return factor && signal == sf2 && length == ell;
    }
};

double LocalCartesianGP::evaluateObjective(double sf2, double ell,
                                           Eigen::Vector2d* gradient,
                                           ObjectiveFactor* factor) const
{
    if (factor) factor->factor.reset();
    const Eigen::Index n = rows();
    Eigen::MatrixXd K, dK;
    assemble(sf2, ell, K, gradient ? &dK : nullptr);
    std::optional<safemath::SpdFactor> spd;
    try {
        spd.emplace(K.data(), static_cast<std::size_t>(n),
                    safemath::SpdFactor::col_major, 0.0);
    } catch (const std::exception&) {
        if (gradient) gradient->setZero();
        return std::numeric_limits<double>::infinity();
    }
    const double mean = meanStatistic();
    const Eigen::VectorXd y = targets(mean);
    Eigen::VectorXd alpha(n);
    try {
        spd->solve(y.data(), alpha.data(), 1, safemath::SpdFactor::col_major);
    } catch (const std::exception&) {
        if (gradient) gradient->setZero();
        return std::numeric_limits<double>::infinity();
    }
    const double logdet = spd->log_det();
    static const double log_two_pi =
        safemath::lnCertified(2.0 * std::numbers::pi);
    const double nlml = 0.5 * safemath::dot2(y, alpha) + 0.5 * logdet +
                        0.5 * static_cast<double>(n) * log_two_pi;
    // The inverse and both derivatives are needed only by the optimizer.
    if (gradient) {
        std::vector<double> inv_vec;
        try {
            inv_vec = spd->inverse();
        } catch (const std::exception&) {
            gradient->setZero();
            return std::numeric_limits<double>::infinity();
        }
        const Eigen::Map<const Eigen::MatrixXd> Kinv(inv_vec.data(), n, n);
        // dK / dlog(sf2) excludes noise. Recovering the signal by
        // subtracting a rounded diagonal can erase it entirely.
        const double slope = sf2 * (1.0 / (ell * ell));
        for (Eigen::Index first = 0; first < n; first += block()) {
            K(first, first) = sf2;
            K.diagonal().segment(first + 1, dim_).setConstant(slope);
        }
        // Near a stationary point the trace and quadratic form almost
        // cancel. Accumulate their difference before rounding the derivative.
        const auto grad_for = [&](const Eigen::MatrixXd& dKm) {
            linalg::ExactTripleSum sum;
            for (Eigen::Index j = 0; j < n; ++j) {
                for (Eigen::Index i = 0; i < n; ++i) {
                    sum.addProduct(Kinv(i, j), dKm(i, j));
                    sum.addTripleProduct(-alpha(i), dKm(i, j), alpha(j));
                }
            }
            return 0.5 * sum.value();
        };
        (*gradient)(0) = grad_for(K);
        (*gradient)(1) = grad_for(dK);
    }
    if (factor) {
        factor->signal = sf2;
        factor->length = ell;
        factor->mean = mean;
        factor->weights = std::move(alpha);
        factor->value = nlml;
        factor->factor = std::move(spd);
    }
    return nlml;
}

Eigen::Vector2d LocalCartesianGP::logParameters() const
{
    return {safemath::lnCertified(sf2_), safemath::lnCertified(ell_)};
}

double LocalCartesianGP::negativeLogMarginalLikelihood() const
{
    return evaluateObjective(sf2_, ell_, nullptr);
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
    const double lo = safemath::lnCertified(ell_lower_);
    const double hi = safemath::lnCertified(ell_upper_);
    const double sf_lo = safemath::lnCertified(1e-8);
    const double sf_hi = safemath::lnCertified(1e6);
    // The first line-search sample and the rollback comparison refer
    // to the same physical kernel. exp(log(p)) can differ from p, so
    // keep each untouched coordinate and factor the seed only once.
    const Eigen::Vector2d initial = logParameters();
    const auto physical = [&](int i, double theta) {
        if (theta == initial(i)) return i == 0 ? sf2_ : ell_;
        return safemath::expScalar(theta);
    };
    ObjectiveFactor seed, candidate;
    Eigen::Vector2d seed_gradient = Eigen::Vector2d::Zero();
    const double start = evaluateObjective(
        sf2_, ell_, max_iterations > 0 ? &seed_gradient : nullptr, &seed);

    // A quadratic wall outside the admissible box keeps the unconstrained
    // quasi-Newton iterates inside it without a second solver.
    const auto penalised = [&](const Eigen::VectorXd& w, double& value,
                               Eigen::VectorXd& grad) {
        require_budget();
        Eigen::Vector2d theta(w(0), w(1));
        Eigen::Vector2d g = seed_gradient;
        value = theta == initial
                    ? start
                    : evaluateObjective(physical(0, theta(0)),
                                        physical(1, theta(1)), &g, &candidate);
        grad = g;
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
    Eigen::VectorXd w = initial;
    if (max_iterations > 0) {
        funcmin::RgminLbfgs solver;
        solver.maxiter = static_cast<std::size_t>(max_iterations);
        solver.gtol = 1e-4;
        solver.memory = 8;
        solver.minimize(w, penalised);
        require_budget();
    }
    require_budget();
    // A fit with no step keeps the input parameters exactly, even for
    // an initial signal outside the optimizer's search interval.
    double sf2 = sf2_, ell = ell_;
    if (max_iterations > 0 && w != initial) {
        sf2 = physical(0, std::clamp(w(0), sf_lo, sf_hi));
        ell = physical(1, std::clamp(w(1), lo, hi));
    }
    double after = start;
    if (sf2 != sf2_ || ell != ell_) {
        after = candidate.matches(sf2, ell)
                    ? candidate.value
                    : evaluateObjective(sf2, ell, nullptr, &candidate);
    }
    require_budget();
    const bool rollback =
        !std::isfinite(after) || (std::isfinite(start) && after > start);
    ObjectiveFactor& accepted =
        rollback || (sf2 == sf2_ && ell == ell_) ? seed : candidate;
    if (accepted.factor) {
        spd_factor_ = std::make_shared<safemath::SpdFactor>(
            std::move(*accepted.factor));
        sf2_ = accepted.signal;
        ell_ = accepted.length;
        acceptFactor(&accepted);
    } else {
        condition();
    }
    require_budget();
    return rollback ? start : after;
}

void LocalCartesianGP::fullCondition()
{
    Eigen::MatrixXd K;
    assemble(sf2_, ell_, K, nullptr);
    const Eigen::Index n = K.rows();
    try {
        spd_factor_ = std::make_shared<safemath::SpdFactor>(
            K.data(), static_cast<std::size_t>(n),
            safemath::SpdFactor::col_major);
    } catch (const std::exception&) {
        spd_factor_.reset();
        conditioned_ = false;
        factored_obs_ = 0;
        return;
    }
    acceptFactor();
}

void LocalCartesianGP::acceptFactor(ObjectiveFactor* fitted)
{
    factored_obs_ = static_cast<Eigen::Index>(obs_.size());
    structure_changed_ = false;
    if (!fitted) {
        conditionTargets();
        return;
    }
    mean_ = fitted->mean;
    alpha_ = std::move(fitted->weights);
    conditioned_ = alpha_.size() == rows() && alpha_.allFinite();
}

void LocalCartesianGP::conditionTargets()
{
    mean_ = meanStatistic();
    const Eigen::VectorXd y = targets(mean_);
    conditioned_ = false;
    if (!spd_factor_ ||
        spd_factor_->dimension() != static_cast<std::size_t>(y.size()))
        return;
    alpha_.resize(y.size());
    try {
        spd_factor_->solve(y.data(), alpha_.data(), 1,
                           safemath::SpdFactor::col_major);
        conditioned_ = alpha_.allFinite();
    } catch (const std::exception&) {
        return;
    }
}

bool LocalCartesianGP::appendCondition()
{
    const Eigen::Index b = block();
    const Eigen::Index n_old = factored_obs_ * b;
    const Eigen::Index count = static_cast<Eigen::Index>(obs_.size());
    const Eigen::Index n_new = (count - factored_obs_) * b;
    if (n_new <= 0 || n_old <= 0 || spd_factor_.use_count() != 1 ||
        spd_factor_->dimension() != static_cast<std::size_t>(n_old))
        return false;
    Eigen::MatrixXd Kno, Knn;
    assemble(sf2_, ell_, Knn, nullptr, &Kno);
    // Certified rank-b Cholesky bordering: L_new = [L 0; B C] with
    // B = Kno L^{-T} and C C^T = Knn - B B^T. On error the factor stays intact.
    try {
        const std::vector<double> diag_packed =
            safemath::packLowerRowMajor(Knn);
        spd_factor_->border(Kno.data(), diag_packed.data(),
                            static_cast<std::size_t>(n_new),
                            safemath::SpdFactor::col_major);
    } catch (const std::exception&) {
        return false;
    }
    acceptFactor();
    return conditioned_;
}

void LocalCartesianGP::condition()
{
    conditioned_ = false;
    if (obs_.empty()) return;
    if (!structure_changed_ && factored_obs_ > 0 &&
        factored_obs_ <= static_cast<Eigen::Index>(obs_.size())) {
        if (factored_obs_ == static_cast<Eigen::Index>(obs_.size())) {
            conditionTargets();
            return;
        }
        if (appendCondition()) return;
    }
    fullCondition();
}

void LocalCartesianGP::crossBlock(const Eigen::VectorXd& x, Eigen::MatrixXd& Kx,
                                  bool energy_only) const
{
    // Rows: energy and local gradient at x; columns: every retained row.
    Kx.resize(0, 0);
    Eigen::VectorXd local;
    if (!localPosition(x, local)) return;
    const Eigen::Index b = block();
    const Eigen::Index height = energy_only ? 1 : b;
    Kx.resize(height, rows());
    Kernel kernel(sf2_, ell_, dim_);
    Eigen::Index c = 0;
    for (const auto& o: obs_) {
        kernel.fill(x, local, o, Kx.block(0, c, height, b));
        c += b;
    }
}

void LocalCartesianGP::predict(const Eigen::VectorXd& x, double& energy,
                               Eigen::VectorXd& local_gradient) const
{
    // Consume x before writing either output. The caller can reuse its
    // position buffer for the gradient, even when only a subset is active.
    Eigen::MatrixXd Kx;
    if (conditioned_) crossBlock(x, Kx, false);
    if (Kx.rows() != block() || Kx.cols() != alpha_.size()) {
        energy = mean_;
        local_gradient.setZero(dim_);
        return;
    }
    const Eigen::VectorXd f = safemath::gemvDot2(Kx, alpha_);
    energy = mean_ + f(0);
    local_gradient = f.segment(1, dim_);
}

double LocalCartesianGP::energyVariance(const Eigen::VectorXd& x) const
{
    if (!conditioned_ || x.size() != input_dim_) return sf2_;
    Eigen::MatrixXd Kx;
    crossBlock(x, Kx, true);
    if (Kx.rows() != 1 || !spd_factor_ ||
        spd_factor_->dimension() != static_cast<std::size_t>(Kx.cols()))
        return sf2_;
    const Eigen::VectorXd rhs = Kx.row(0).transpose();
    Eigen::VectorXd v(rhs.size());
    spd_factor_->forward(rhs.data(), v.data(), 1,
                         safemath::SpdFactor::col_major);
    linalg::ExactSum pivot;
    pivot.add(sf2_);
    for (Eigen::Index row = 0; row < v.size(); ++row)
        pivot.addProduct(-v(row), v(row));
    double variance = pivot.value();
    double error = 0.0;
    if (variance < 0.0) {
        const auto lower = spd_factor_->lower(safemath::SpdFactor::col_major);
        const Eigen::Map<const Eigen::MatrixXd> L(lower.data(), v.size(),
                                                  v.size());
        error = linalg::denseCholeskySchurRelativeError(L);
    }
    linalg::requireStablePosteriorVariance(variance, sf2_, error);
    return variance;
}

}  // namespace neb
}  // namespace gpr
