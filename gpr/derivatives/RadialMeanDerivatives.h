// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <type_traits>
#include <unsupported/Eigen/AutoDiff>
#include <vector>

#include "CountedReal.h"
#include "NestedAutoDiff.h"
#include "generated/RadialKernelJets.h"

namespace gpr::derivatives {

/// phi(s) of k(q, c) = sigma^2 phi(norm(q - c)^2) on scaled descriptors.
/// SquaredExponential is exp(-s), the HS-SVD dual descriptor kernel.
/// Matern profiles have rho = sqrt(s) and the usual sqrt(3), sqrt(5) rates.
enum class RadialProfile { SquaredExponential, Matern32, Matern52 };

/// Four evaluations of the same exact derivatives of a radial posterior mean.
///
/// Analytic contracts hand-written phi', phi'', phi''' through the radial
/// Hessian identity. Generated contracts the sympy cse coefficients of
/// generated/RadialKernelJets.h through the same identity. HyperDual
/// evaluates only phi with three nested scalar Eigen AutoDiff levels (centre
/// shift along g, then two coordinate directions), one pass per Hessian
/// entry or HVP component. Jet nests a vector Eigen AutoDiff gradient over
/// one scalar direction, so an HVP or a full Hessian is one pass.
enum class MeanDerivativeMethod { Analytic, Generated, HyperDual, Jet };

/// m(q) = sigma^2 sum_i [w_i phi(s_i) + g_i . grad_c phi(norm(q - c)^2) at c =
/// c_i], the posterior mean of energy and gradient observations at centres c_i.
struct RadialMeanExpansion {
    RadialProfile profile = RadialProfile::SquaredExponential;
    double magnitude = 1.0;            ///< sigma^2
    Eigen::MatrixXd centers;           ///< n x m centre descriptors
    Eigen::VectorXd energy_weights;    ///< n energy weights w
    Eigen::MatrixXd gradient_weights;  ///< n x m descriptor gradient weights g

    [[nodiscard]] bool valid() const
    {
        return centers.rows() > 0 && centers.cols() > 0 &&
               energy_weights.size() == centers.rows() &&
               gradient_weights.rows() == centers.rows() &&
               gradient_weights.cols() == centers.cols() &&
               centers.allFinite() && energy_weights.allFinite() &&
               gradient_weights.allFinite() && std::isfinite(magnitude);
    }
};

namespace detail {

template <typename Real>
using RealVector = Eigen::Matrix<Real, Eigen::Dynamic, 1>;
template <typename Real>
using RealMatrix = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic>;

template <typename Real>
Real profileValue(RadialProfile profile, const Real& s)
{
    using std::exp;
    using std::sqrt;
    const Real one = lift<Real>(1.0);
    switch (profile) {
        case RadialProfile::SquaredExponential:
            return exp(-s);
        case RadialProfile::Matern32: {
            const Real rate = lift<Real>(generated::kSqrt3) * sqrt(s);
            return (one + rate) * exp(-rate);
        }
        case RadialProfile::Matern52: {
            const Real rate = lift<Real>(generated::kSqrt5) * sqrt(s);
            return (one + rate + lift<Real>(5.0 / 3.0) * s) * exp(-rate);
        }
    }
    return lift<Real>(0.0);
}

/// Hand-derived phi^(1..3)(s), contracted as the generator documents.
template <typename Real>
generated::RadialTerms<Real> handTerms(RadialProfile profile, const Real& s,
                                       const Real& w, const Real& gr)
{
    using std::exp;
    using std::sqrt;
    Real d1 = lift<Real>(0.0);
    Real d2 = lift<Real>(0.0);
    Real d3 = lift<Real>(0.0);
    Real phi = lift<Real>(0.0);
    switch (profile) {
        case RadialProfile::SquaredExponential: {
            const Real e = exp(-s);
            phi = e;
            d1 = -e;
            d2 = e;
            d3 = -e;
            break;
        }
        case RadialProfile::Matern32: {
            const Real rho = sqrt(s);
            const Real e = exp(-generated::kSqrt3 * rho);
            phi = (1.0 + generated::kSqrt3 * rho) * e;
            d1 = -1.5 * e;
            d2 = (0.75 * generated::kSqrt3) * e / rho;
            d3 = -(0.375 * generated::kSqrt3) * e *
                 (generated::kSqrt3 * rho + 1.0) / (rho * rho * rho);
            break;
        }
        case RadialProfile::Matern52: {
            const Real rho = sqrt(s);
            const Real e = exp(-generated::kSqrt5 * rho);
            phi = (1.0 + generated::kSqrt5 * rho + (5.0 / 3.0) * s) * e;
            d1 = -(5.0 / 6.0) * (1.0 + generated::kSqrt5 * rho) * e;
            d2 = (25.0 / 12.0) * e;
            d3 = -(25.0 * generated::kSqrt5 / 24.0) * e / rho;
            break;
        }
    }
    generated::RadialTerms<Real> out;
    out.value = w * phi - 2.0 * d1 * gr;
    out.gradient_residual = 2.0 * w * d1 - 4.0 * d2 * gr;
    out.gradient_weight = -2.0 * d1;
    out.hessian_residual = 4.0 * w * d2 - 8.0 * d3 * gr;
    out.hessian_cross = -4.0 * d2;
    return out;
}

template <typename Real>
generated::RadialTerms<Real> generatedTerms(RadialProfile profile,
                                            const Real& s, const Real& w,
                                            const Real& gr)
{
    switch (profile) {
        case RadialProfile::SquaredExponential:
            return generated::squaredExponentialTerms(s, w, gr);
        case RadialProfile::Matern32:
            return generated::matern32Terms(s, w, gr);
        case RadialProfile::Matern52:
            return generated::matern52Terms(s, w, gr);
    }
    return {};
}

template <typename Real>
generated::RadialTerms<Real> closedTerms(MeanDerivativeMethod method,
                                         RadialProfile profile, const Real& s,
                                         const Real& w, const Real& gr)
{
    return method == MeanDerivativeMethod::Analytic
               ? handTerms(profile, s, w, gr)
               : generatedTerms(profile, s, w, gr);
}

template <typename Real>
struct Centres {
    RealMatrix<Real> centers;
    RealVector<Real> energy;
    RealMatrix<Real> gradient;
    Real magnitude;
};

template <typename Real>
Centres<Real> castCentres(const RadialMeanExpansion& e)
{
    return {e.centers.template cast<Real>(),
            e.energy_weights.template cast<Real>(),
            e.gradient_weights.template cast<Real>(), Real(e.magnitude)};
}

// ---- closed forms (Analytic, Generated) -----------------------------------

template <typename Real>
bool separatedByZero(const RealVector<Real>& offset)
{
    return plainValue(offset.squaredNorm()) == 0.0;
}

/// Limit of the closed-form contraction at zero separation.
///
/// The gradient weight is finite whenever phi'(0) is. The mean gradient is
/// that weight times the gradient observation. The mean Hessian is
/// gradient_residual times the identity when that coefficient is finite.
/// When the coefficient is a removable 0 * infinity and every gradient
/// weight on the centre is zero, the same limit is -w * gradient_weight.
/// A nonzero gradient weight on that centre leaves the Hessian without a
/// limit, and hessian_defined stays false.
template <typename Real>
struct SeparationLimit {
    Real gradient_weight{};
    Real hessian_coefficient{};
    bool hessian_defined = false;
};

template <typename Real>
SeparationLimit<Real> separationLimit(MeanDerivativeMethod method,
                                      RadialProfile profile, const Real& energy,
                                      const RealVector<Real>& gradient)
{
    const auto terms =
        closedTerms(method, profile, lift<Real>(0.0), energy, lift<Real>(0.0));
    SeparationLimit<Real> out;
    out.gradient_weight = terms.gradient_weight;
    if (!std::isfinite(plainValue(terms.gradient_weight))) return out;
    if (std::isfinite(plainValue(terms.gradient_residual))) {
        out.hessian_defined = true;
        out.hessian_coefficient = terms.gradient_residual;
        return out;
    }
    for (Eigen::Index axis = 0; axis < gradient.size(); ++axis) {
        if (plainValue(gradient(axis)) != 0.0) return out;
    }
    out.hessian_defined = true;
    out.hessian_coefficient = -energy * terms.gradient_weight;
    return out;
}

template <typename Real>
void markUndefined(RealVector<Real>& values)
{
    values.setConstant(lift<Real>(std::numeric_limits<double>::quiet_NaN()));
}

template <typename Real>
void markUndefined(RealMatrix<Real>& values)
{
    values.setConstant(lift<Real>(std::numeric_limits<double>::quiet_NaN()));
}

template <typename Real>
void closedGradient(MeanDerivativeMethod method, RadialProfile profile,
                    const Centres<Real>& c, const RealVector<Real>& q,
                    RealVector<Real>& gradient)
{
    gradient = RealVector<Real>::Zero(q.size());
    for (Eigen::Index i = 0; i < c.centers.rows(); ++i) {
        const RealVector<Real> offset = q - c.centers.row(i).transpose();
        const RealVector<Real> weights = c.gradient.row(i).transpose();
        if (separatedByZero(offset)) {
            const auto limit =
                separationLimit(method, profile, c.energy(i), weights);
            gradient += limit.gradient_weight * weights;
            continue;
        }
        const auto terms = closedTerms(method, profile, offset.dot(offset),
                                       c.energy(i), weights.dot(offset));
        gradient +=
            terms.gradient_residual * offset + terms.gradient_weight * weights;
    }
    gradient *= c.magnitude;
}

template <typename Real>
void closedHessianVector(MeanDerivativeMethod method, RadialProfile profile,
                         const Centres<Real>& c, const RealVector<Real>& q,
                         const RealVector<Real>& u, RealVector<Real>& action)
{
    action = RealVector<Real>::Zero(q.size());
    for (Eigen::Index i = 0; i < c.centers.rows(); ++i) {
        const RealVector<Real> r = q - c.centers.row(i).transpose();
        const RealVector<Real> g = c.gradient.row(i).transpose();
        if (separatedByZero(r)) {
            const auto limit = separationLimit(method, profile, c.energy(i), g);
            if (!limit.hessian_defined) {
                markUndefined(action);
                break;
            }
            action += limit.hessian_coefficient * u;
            continue;
        }
        const auto t =
            closedTerms(method, profile, r.dot(r), c.energy(i), g.dot(r));
        const Real ru = r.dot(u);
        const Real gu = g.dot(u);
        action += t.gradient_residual * u +
                  (t.hessian_residual * ru + t.hessian_cross * gu) * r +
                  (t.hessian_cross * ru) * g;
    }
    action *= c.magnitude;
}

template <typename Real>
void closedHessian(MeanDerivativeMethod method, RadialProfile profile,
                   const Centres<Real>& c, const RealVector<Real>& q,
                   RealMatrix<Real>& hessian)
{
    const Eigen::Index m = q.size();
    hessian = RealMatrix<Real>::Zero(m, m);
    for (Eigen::Index i = 0; i < c.centers.rows(); ++i) {
        const RealVector<Real> r = q - c.centers.row(i).transpose();
        const RealVector<Real> g = c.gradient.row(i).transpose();
        if (separatedByZero(r)) {
            const auto limit = separationLimit(method, profile, c.energy(i), g);
            if (!limit.hessian_defined) {
                markUndefined(hessian);
                break;
            }
            for (Eigen::Index k = 0; k < m; ++k)
                hessian(k, k) += limit.hessian_coefficient;
            continue;
        }
        const auto t =
            closedTerms(method, profile, r.dot(r), c.energy(i), g.dot(r));
        const RealVector<Real> br = t.hessian_residual * r;
        const RealVector<Real> cg = t.hessian_cross * g;
        const RealVector<Real> cr = t.hessian_cross * r;
        // Lower triangle, mirrored below: the tensor is symmetric.
        for (Eigen::Index k = 0; k < m; ++k) {
            hessian(k, k) +=
                t.gradient_residual + br(k) * r(k) + 2.0 * (cr(k) * g(k));
            for (Eigen::Index j = k + 1; j < m; ++j)
                hessian(j, k) += br(j) * r(k) + cr(j) * g(k) + cg(j) * r(k);
        }
    }
    for (Eigen::Index k = 0; k < m; ++k)
        for (Eigen::Index j = k + 1; j < m; ++j)
            hessian(k, j) = hessian(j, k);
    hessian *= c.magnitude;
}

// ---- forward-mode AD (HyperDual, Jet) ------------------------------------

template <typename Inner>
using Dual = Eigen::AutoDiffScalar<Eigen::Matrix<Inner, 1, 1>>;
template <typename Inner>
using VectorDual =
    Eigen::AutoDiffScalar<Eigen::Matrix<Inner, Eigen::Dynamic, 1>>;

/// sum_i sigma^2 [w_i phi + d/d(eps) phi(norm(q - c_i - eps g_i)^2)] with
/// Coordinate the doubly-differentiated query type. eps is the outermost
/// dual, so the gradient-observation term is read off its derivative.
template <typename Coordinate, typename Real>
Coordinate adMean(RadialProfile profile, const Centres<Real>& c,
                  const std::vector<Coordinate>& q)
{
    using Shift = Dual<Coordinate>;
    Coordinate mean = lift<Coordinate>(Real(0.0));
    const Eigen::Index m = static_cast<Eigen::Index>(q.size());
    for (Eigen::Index i = 0; i < c.centers.rows(); ++i) {
        Shift s = lift<Shift>(Real(0.0));
        for (Eigen::Index j = 0; j < m; ++j) {
            Shift centre(lift<Coordinate>(c.centers(i, j)));
            centre.derivatives()(0) = lift<Coordinate>(c.gradient(i, j));
            const Shift r = Shift(q[static_cast<std::size_t>(j)]) - centre;
            s += r * r;
        }
        const Shift k = profileValue(profile, s);
        mean += lift<Coordinate>(c.energy(i)) * k.value() + k.derivatives()(0);
    }
    return lift<Coordinate>(c.magnitude) * mean;
}

template <typename Real>
using HyperDualCoordinate = Dual<Dual<Real>>;

/// Query coordinates with first direction a and second direction b.
template <typename Real>
std::vector<HyperDualCoordinate<Real>> hyperDualQuery(const RealVector<Real>& q,
                                                      const RealVector<Real>& a,
                                                      const RealVector<Real>& b)
{
    using Inner = Dual<Real>;
    std::vector<HyperDualCoordinate<Real>> out;
    out.reserve(static_cast<std::size_t>(q.size()));
    for (Eigen::Index j = 0; j < q.size(); ++j) {
        Inner value(q(j));
        value.derivatives()(0) = a(j);
        HyperDualCoordinate<Real> x(value);
        x.derivatives()(0) = Inner(b(j));
        out.push_back(x);
    }
    return out;
}

/// d_b d_a m(q) and d_b m(q) in one hyper-dual pass.
template <typename Real>
void hyperDualPass(RadialProfile profile, const Centres<Real>& c,
                   const RealVector<Real>& q, const RealVector<Real>& a,
                   const RealVector<Real>& b, Real& second, Real& first)
{
    const auto mean = adMean(profile, c, hyperDualQuery(q, a, b));
    second = mean.derivatives()(0).derivatives()(0);
    first = mean.derivatives()(0).value();
}

template <typename Real>
void hyperDualGradient(RadialProfile profile, const Centres<Real>& c,
                       const RealVector<Real>& q, RealVector<Real>& gradient)
{
    const Eigen::Index m = q.size();
    gradient.resize(m);
    const RealVector<Real> zero = RealVector<Real>::Zero(m);
    Real unused;
    for (Eigen::Index k = 0; k < m; ++k)
        hyperDualPass(profile, c, q, zero,
                      RealVector<Real>(RealVector<Real>::Unit(m, k)), unused,
                      gradient(k));
}

template <typename Real>
void hyperDualHessianVector(RadialProfile profile, const Centres<Real>& c,
                            const RealVector<Real>& q,
                            const RealVector<Real>& u, RealVector<Real>& action)
{
    const Eigen::Index m = q.size();
    action.resize(m);
    Real unused;
    for (Eigen::Index k = 0; k < m; ++k)
        hyperDualPass(profile, c, q, u,
                      RealVector<Real>(RealVector<Real>::Unit(m, k)), action(k),
                      unused);
}

template <typename Real>
void hyperDualHessian(RadialProfile profile, const Centres<Real>& c,
                      const RealVector<Real>& q, RealMatrix<Real>& hessian)
{
    const Eigen::Index m = q.size();
    hessian.resize(m, m);
    Real unused;
    for (Eigen::Index k = 0; k < m; ++k)
        for (Eigen::Index j = k; j < m; ++j) {
            hyperDualPass(profile, c, q,
                          RealVector<Real>(RealVector<Real>::Unit(m, j)),
                          RealVector<Real>(RealVector<Real>::Unit(m, k)),
                          hessian(j, k), unused);
            hessian(k, j) = hessian(j, k);
        }
}

/// Jet HVP: a vector gradient under one scalar direction u. The gradient
/// of d_u m is H u, and the value level carries grad m.
template <typename Real>
void jetHessianVector(RadialProfile profile, const Centres<Real>& c,
                      const RealVector<Real>& q, const RealVector<Real>& u,
                      RealVector<Real>& action, RealVector<Real>* gradient)
{
    using Gradient = VectorDual<Real>;
    using Coordinate = Dual<Gradient>;
    const Eigen::Index m = q.size();
    std::vector<Coordinate> query;
    query.reserve(static_cast<std::size_t>(m));
    for (Eigen::Index j = 0; j < m; ++j) {
        Gradient value(q(j), m, j);
        Coordinate x(value);
        x.derivatives()(0) = Gradient(u(j), RealVector<Real>::Zero(m));
        query.push_back(x);
    }
    const Coordinate mean = adMean(profile, c, query);
    action = mean.derivatives()(0).derivatives();
    if (action.size() != m) action = RealVector<Real>::Zero(m);
    if (gradient != nullptr) *gradient = mean.value().derivatives();
}

/// Jet Hessian: nested vector gradients, one pass for every entry.
template <typename Real>
void jetHessian(RadialProfile profile, const Centres<Real>& c,
                const RealVector<Real>& q, RealMatrix<Real>& hessian)
{
    using Gradient = VectorDual<Real>;
    using Coordinate = VectorDual<Gradient>;
    const Eigen::Index m = q.size();
    std::vector<Coordinate> query;
    query.reserve(static_cast<std::size_t>(m));
    for (Eigen::Index j = 0; j < m; ++j) {
        Gradient value(q(j), m, j);
        Eigen::Matrix<Gradient, Eigen::Dynamic, 1> outer(m);
        for (Eigen::Index k = 0; k < m; ++k)
            outer(k) =
                Gradient(Real(k == j ? 1.0 : 0.0), RealVector<Real>::Zero(m));
        query.emplace_back(value, outer);
    }
    const Coordinate mean = adMean(profile, c, query);
    hessian = RealMatrix<Real>::Zero(m, m);
    for (Eigen::Index j = 0; j < mean.derivatives().size(); ++j) {
        const auto& row = mean.derivatives()(j).derivatives();
        for (Eigen::Index k = 0; k < row.size(); ++k)
            hessian(j, k) = row(k);
    }
}

/// Eigen nests AutoDiffScalar by converting a literal through each level;
/// over a class-type scalar such as CountedReal that takes two user
/// conversions at the third level, so the AD methods are double-only.
template <typename Real>
inline constexpr bool kDifferentiable = std::is_same_v<Real, double>;

template <typename Real>
bool allFinite(const RealVector<Real>& v)
{
    for (Eigen::Index i = 0; i < v.size(); ++i)
        if (!std::isfinite(plainValue(v(i)))) return false;
    return true;
}

template <typename Real>
bool allFinite(const RealMatrix<Real>& v)
{
    for (Eigen::Index i = 0; i < v.size(); ++i)
        if (!std::isfinite(plainValue(v.data()[i]))) return false;
    return true;
}

}  // namespace detail

/// Gradient of m at q. False on invalid input or a non-finite result.
/// Analytic and Generated substitute the finite limit at an exact centre.
/// HyperDual and Jet differentiate through sqrt(s) and refuse that point.
/// A Matern 3/2 mean Hessian with a nonzero gradient weight has no limit
/// at the centre, so every method refuses it. HyperDual and Jet need
/// Real = double and return false for a counting scalar.
template <typename Real = double>
bool radialMeanGradient(const RadialMeanExpansion& expansion,
                        MeanDerivativeMethod method,
                        const detail::RealVector<Real>& q,
                        detail::RealVector<Real>& gradient)
{
    gradient.resize(0);
    if (!expansion.valid() || q.size() != expansion.centers.cols())
        return false;
    const auto c = detail::castCentres<Real>(expansion);
    switch (method) {
        case MeanDerivativeMethod::Analytic:
        case MeanDerivativeMethod::Generated:
            detail::closedGradient(method, expansion.profile, c, q, gradient);
            break;
        case MeanDerivativeMethod::HyperDual:
            if constexpr (!detail::kDifferentiable<Real>)
                return false;
            else
                detail::hyperDualGradient(expansion.profile, c, q, gradient);
            break;
        case MeanDerivativeMethod::Jet:
            if constexpr (!detail::kDifferentiable<Real>) {
                return false;
            } else {
                detail::RealVector<Real> unused;
                detail::jetHessianVector(
                    expansion.profile, c, q,
                    detail::RealVector<Real>(
                        detail::RealVector<Real>::Zero(q.size())),
                    unused, &gradient);
            }
            break;
    }
    if (gradient.size() != q.size() || !detail::allFinite(gradient)) {
        gradient.resize(0);
        return false;
    }
    return true;
}

/// Hessian of m at q applied to u. False as for radialMeanGradient.
template <typename Real = double>
bool radialMeanHessianVector(const RadialMeanExpansion& expansion,
                             MeanDerivativeMethod method,
                             const detail::RealVector<Real>& q,
                             const detail::RealVector<Real>& u,
                             detail::RealVector<Real>& action)
{
    action.resize(0);
    if (!expansion.valid() || q.size() != expansion.centers.cols() ||
        u.size() != q.size())
        return false;
    const auto c = detail::castCentres<Real>(expansion);
    switch (method) {
        case MeanDerivativeMethod::Analytic:
        case MeanDerivativeMethod::Generated:
            detail::closedHessianVector(method, expansion.profile, c, q, u,
                                        action);
            break;
        case MeanDerivativeMethod::HyperDual:
            if constexpr (!detail::kDifferentiable<Real>)
                return false;
            else
                detail::hyperDualHessianVector(expansion.profile, c, q, u,
                                               action);
            break;
        case MeanDerivativeMethod::Jet:
            if constexpr (!detail::kDifferentiable<Real>)
                return false;
            else
                detail::jetHessianVector(
                    expansion.profile, c, q, u, action,
                    static_cast<detail::RealVector<Real>*>(nullptr));
            break;
    }
    if (action.size() != q.size() || !detail::allFinite(action)) {
        action.resize(0);
        return false;
    }
    return true;
}

/// Full Hessian of m at q. False as for radialMeanGradient.
template <typename Real = double>
bool radialMeanHessian(const RadialMeanExpansion& expansion,
                       MeanDerivativeMethod method,
                       const detail::RealVector<Real>& q,
                       detail::RealMatrix<Real>& hessian)
{
    hessian.resize(0, 0);
    if (!expansion.valid() || q.size() != expansion.centers.cols())
        return false;
    const auto c = detail::castCentres<Real>(expansion);
    switch (method) {
        case MeanDerivativeMethod::Analytic:
        case MeanDerivativeMethod::Generated:
            detail::closedHessian(method, expansion.profile, c, q, hessian);
            break;
        case MeanDerivativeMethod::HyperDual:
            if constexpr (!detail::kDifferentiable<Real>)
                return false;
            else
                detail::hyperDualHessian(expansion.profile, c, q, hessian);
            break;
        case MeanDerivativeMethod::Jet:
            if constexpr (!detail::kDifferentiable<Real>)
                return false;
            else
                detail::jetHessian(expansion.profile, c, q, hessian);
            break;
    }
    if (hessian.rows() != q.size() || hessian.cols() != q.size() ||
        !detail::allFinite(hessian)) {
        hessian.resize(0, 0);
        return false;
    }
    return true;
}

/// Cartesian pullback J^T H (J v) of the descriptor Hessian. The descriptor
/// curvature term sum_k (grad m)_k D^2 q_k is the caller's: it does not
/// depend on the kernel derivative method.
inline bool radialMeanCartesianHessianVector(
    const RadialMeanExpansion& expansion, MeanDerivativeMethod method,
    const Eigen::VectorXd& q, const Eigen::MatrixXd& jacobian,
    const Eigen::VectorXd& v, Eigen::VectorXd& action)
{
    action.resize(0);
    if (jacobian.rows() != q.size() || jacobian.cols() != v.size())
        return false;
    Eigen::VectorXd descriptor;
    if (!radialMeanHessianVector<double>(expansion, method, q, jacobian * v,
                                         descriptor))
        return false;
    action = jacobian.transpose() * descriptor;
    return action.allFinite();
}

}  // namespace gpr::derivatives
