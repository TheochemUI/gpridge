// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace gpr::optim {

/// One measured Hessian column: the central difference along a unit
/// direction is the maximum likelihood estimate of H u, and the stencil's
/// error estimate per entry (the even residual's cubic scale for a coarse
/// stencil, the Richardson truncation for a refined one) is the variance
/// of its observed information.
struct MeasuredHessianColumn {
    Eigen::VectorXd direction;
    Eigen::VectorXd action;
    Eigen::VectorXd variance;
    bool refined = false;
};

/// Posterior of the Hessian spectrum from the surrogate prior and the
/// measured columns (Max-and-Smooth, Hrafnkelsson et al. 2021,
/// doi:10.1214/20-BA1219; scripts/derive_smoothed_index_certificate.py).
/// The prior is the rotation-invariant Gaussian on symmetric matrices
/// around the surrogate Hessian with entry variances f_ab (v_add + v_rel
/// |P_aa P_bb|), the two variances the maximizers of the measured columns'
/// marginal.
/// Every measured column is a set of entry observations whose variances
/// are the stencil's own estimates scaled by one inflation factor, the
/// maximum likelihood scale of the asymmetries between the two
/// measurements of every doubly measured entry, never below one. The
/// posterior of each entry is the precision-weighted combination. The
/// spreads are the first-order posterior standard deviations of the
/// eigenvalues; the floors are the spreads that would remain once every
/// entry has been measured from both of its columns at the best precision
/// any entry has reached, the part no further column can remove. The
/// reported inflation is the largest column factor.
struct SmoothedCurvatureSpectrum {
    bool valid = false;
    /// Posterior mean of the k-th smallest eigenvalue, from samples of the
    /// entrywise posterior; level repulsion from uncertain entries shifts
    /// the low end down, which the eigenvalues of the mean matrix
    /// (~mean_curvatures~) do not show.
    Eigen::VectorXd curvatures;
    Eigen::VectorXd mean_curvatures;
    Eigen::MatrixXd modes;
    Eigen::VectorXd spreads;
    /// Spread from the measured entries' stencil errors alone, the
    /// unmeasured entries held at the prior mean: what refinement, not
    /// another column, would have to remove.
    Eigen::VectorXd measured_spreads;
    Eigen::VectorXd floors;
    Eigen::MatrixXd hessian;
    Eigen::MatrixXd measured_span;
    /// Fitted prior variances: an entry (a, b) of the surrogate's error has
    /// variance f_ab (v_add + v_rel |P_aa P_bb|), f = 1 on the diagonal and
    /// 1/2 off it, with P the surrogate in the working basis; the relative
    /// part lets stiff modes carry large absolute errors without lending
    /// them to soft ones.
    double prior_additive_variance = std::numeric_limits<double>::quiet_NaN();
    double prior_relative_variance = std::numeric_limits<double>::quiet_NaN();
    double stencil_inflation = std::numeric_limits<double>::quiet_NaN();
};

namespace detail {

/// Samples of the entrywise posterior per spectrum; the Monte Carlo error
/// of a spread is 1/sqrt(2 N) of the spread itself.
inline constexpr Eigen::Index kSpectrumSamples = 512;

/// Maximize sum_k [-log(a_k v + b_k u + s_k) - r_k^2 / (a_k v + b_k u + s_k)] / 2
/// over v, u >= 0 (additive and relative prior variances). Each term rises
/// in a coordinate only while r_k^2 exceeds the total variance, so each
/// coordinate's maximizer lies in [0, max_k (r_k^2 - s_k) / coefficient];
/// coordinate ascent by golden section in log scale, the origin compared
/// separately, until a sweep moves neither coordinate.
inline void maximizeEntryMarginal(const std::vector<double>& additive,
                                  const std::vector<double>& relative,
                                  const std::vector<double>& residual_sq,
                                  const std::vector<double>& noise,
                                  double& v, double& u)
{
    v = 0.0;
    u = 0.0;
    const auto objective = [&](double vv, double uu) {
        double total = 0.0;
        for (std::size_t k = 0; k < additive.size(); ++k) {
            const double variance =
                additive[k] * vv + relative[k] * uu + noise[k];
            total -= 0.5 * (std::log(variance) + residual_sq[k] / variance);
        }
        return total;
    };
    const double eps = std::numeric_limits<double>::epsilon();
    const double golden = 0.5 * (std::sqrt(5.0) - 1.0);
    // Maximize one coordinate with the other fixed.
    const auto line = [&](const std::vector<double>& coefficient,
                          double other_term, bool first) {
        double upper = 0.0;
        for (std::size_t k = 0; k < coefficient.size(); ++k)
            if (coefficient[k] > 0.0)
                upper = std::max(upper, (residual_sq[k] - noise[k] -
                                         other_term * (first ? relative[k]
                                                             : additive[k])) /
                                            coefficient[k]);
        const auto f = [&](double x) {
            return first ? objective(x, other_term) : objective(other_term, x);
        };
        if (!(upper > 0.0)) return 0.0;
        double lo = std::log(upper * eps), hi = std::log(upper);
        double x1 = hi - golden * (hi - lo), x2 = lo + golden * (hi - lo);
        double f1 = f(std::exp(x1)), f2 = f(std::exp(x2));
        while (hi - lo > std::sqrt(eps)) {
            if (f1 < f2) {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + golden * (hi - lo);
                f2 = f(std::exp(x2));
            } else {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - golden * (hi - lo);
                f1 = f(std::exp(x1));
            }
        }
        const double best = std::exp(0.5 * (lo + hi));
        return f(best) >= f(0.0) ? best : 0.0;
    };
    const bool has_relative =
        std::any_of(relative.begin(), relative.end(),
                    [](double c) { return c > 0.0; });
    for (int sweep = 0; sweep < 64; ++sweep) {
        const double v_new = line(additive, u, true);
        const double u_new = has_relative ? line(relative, v_new, false) : 0.0;
        const bool moved = std::abs(v_new - v) > std::sqrt(eps) * (1.0 + v) ||
                           std::abs(u_new - u) > std::sqrt(eps) * (1.0 + u);
        v = v_new;
        u = u_new;
        if (!moved) break;
    }
}

}  // namespace detail

/// Smooth the surrogate prior with the measured columns. Directions,
/// actions and variances are coordinates in one orthonormal basis of the
/// physical space; the prior is the surrogate Hessian in the same
/// coordinates (a zero matrix when no surrogate is available).
inline SmoothedCurvatureSpectrum smoothMeasuredCurvature(
    const Eigen::MatrixXd& prior,
    const std::vector<MeasuredHessianColumn>& columns)
{
    SmoothedCurvatureSpectrum out;
    const Eigen::Index d = prior.rows();
    if (d == 0 || prior.cols() != d || !prior.allFinite() || columns.empty())
        return out;
    const Eigen::Index m = static_cast<Eigen::Index>(columns.size());
    if (m > d) return out;
    Eigen::MatrixXd directions(d, m), actions(d, m), variances(d, m);
    for (Eigen::Index j = 0; j < m; ++j) {
        const auto& column = columns[static_cast<std::size_t>(j)];
        if (column.direction.size() != d || column.action.size() != d ||
            column.variance.size() != d || !column.direction.allFinite() ||
            !column.action.allFinite() || !column.variance.allFinite() ||
            !(column.variance.array() > 0.0).all())
            return out;
        directions.col(j) = column.direction;
        actions.col(j) = column.action;
        variances.col(j) = column.variance;
    }
    const double tolerance = std::sqrt(std::numeric_limits<double>::epsilon() *
                                       static_cast<double>(d));
    if ((directions.transpose() * directions -
         Eigen::MatrixXd::Identity(m, m))
            .norm() > tolerance)
        return out;
    // Orthonormal basis with the measured directions leading.
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(d, d);
    {
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(directions);
        Q = qr.householderQ() * Q;
        Q.leftCols(m) = directions;
        // Re-orthogonalize the complement against the measured columns.
        for (Eigen::Index j = m; j < d; ++j) {
            for (int pass = 0; pass < 2; ++pass)
                Q.col(j) -= Q.leftCols(j) * (Q.leftCols(j).transpose() * Q.col(j)).eval();
            const double norm = Q.col(j).norm();
            if (!(norm > tolerance)) return out;
            Q.col(j) /= norm;
        }
    }
    const Eigen::MatrixXd symmetric_prior = 0.5 * (prior + prior.transpose());
    const Eigen::MatrixXd P = Q.transpose() * symmetric_prior * Q;
    const Eigen::MatrixXd Y = Q.transpose() * actions;  // column j: H e_j
    // Independent entry errors rotate into a diagonal approximation of
    // the rotated covariance: Var(Q^T y)_b = sum_a Q_ab^2 Var(y_a).
    const Eigen::MatrixXd Qsq = Q.array().square().matrix();
    const Eigen::MatrixXd V = Qsq.transpose() * variances;

    // One inflation factor per column for the stencil's error model: the
    // maximum likelihood scale of the asymmetries between that column and
    // every other measured column at their shared entry, attributed to
    // both columns of each pair, never below one.
    Eigen::VectorXd inflation = Eigen::VectorXd::Ones(m);
    if (m >= 2) {
        Eigen::VectorXd ratio = Eigen::VectorXd::Zero(m);
        Eigen::VectorXd pairs = Eigen::VectorXd::Zero(m);
        for (Eigen::Index i = 0; i < m; ++i) {
            for (Eigen::Index j = i + 1; j < m; ++j) {
                const double asymmetry = Y(i, j) - Y(j, i);
                const double expected = V(i, j) + V(j, i);
                if (!(expected > 0.0)) continue;
                const double term = asymmetry * asymmetry / expected;
                ratio(i) += term;
                ratio(j) += term;
                pairs(i) += 1.0;
                pairs(j) += 1.0;
            }
        }
        for (Eigen::Index j = 0; j < m; ++j)
            if (pairs(j) > 0.0)
                inflation(j) = std::max(1.0, ratio(j) / pairs(j));
    }
    out.stencil_inflation = inflation.maxCoeff();

    // Marginal statistics of every entry (a <= b): precision-weighted mean
    // of its measurements and the summed precision.
    Eigen::MatrixXd sum_precision = Eigen::MatrixXd::Zero(d, d);
    Eigen::MatrixXd sum_weighted = Eigen::MatrixXd::Zero(d, d);
    double best_precision = 0.0;
    for (Eigen::Index j = 0; j < m; ++j) {
        for (Eigen::Index a = 0; a < d; ++a) {
            const double precision = 1.0 / (inflation(j) * V(a, j));
            const Eigen::Index row = std::min(a, j), col = std::max(a, j);
            sum_precision(row, col) += precision;
            sum_weighted(row, col) += precision * Y(a, j);
            best_precision = std::max(best_precision, precision);
        }
    }
    std::vector<double> additive, relative, residual_sq, noise;
    const auto prior_scale = [&](Eigen::Index a, Eigen::Index b) {
        return std::abs(P(a, a) * P(b, b));
    };
    for (Eigen::Index a = 0; a < d; ++a) {
        for (Eigen::Index b = a; b < d; ++b) {
            if (!(sum_precision(a, b) > 0.0)) continue;
            const double mean = sum_weighted(a, b) / sum_precision(a, b);
            const double f = a == b ? 1.0 : 0.5;
            additive.push_back(f);
            relative.push_back(f * prior_scale(a, b));
            residual_sq.push_back((mean - P(a, b)) * (mean - P(a, b)));
            noise.push_back(1.0 / sum_precision(a, b));
        }
    }
    double v = 0.0, u = 0.0;
    detail::maximizeEntryMarginal(additive, relative, residual_sq, noise, v, u);
    out.prior_additive_variance = v;
    out.prior_relative_variance = u;

    // Entrywise posterior, and the floor once both columns of every entry
    // have been measured at the best precision any entry has reached.
    Eigen::MatrixXd H = P, variance(d, d), floor_variance(d, d);
    for (Eigen::Index a = 0; a < d; ++a) {
        for (Eigen::Index b = a; b < d; ++b) {
            const double prior_variance =
                (a == b ? 1.0 : 0.5) * (v + u * prior_scale(a, b));
            if (prior_variance > 0.0) {
                const double prior_precision = 1.0 / prior_variance;
                const double total = prior_precision + sum_precision(a, b);
                H(a, b) = (prior_precision * P(a, b) + sum_weighted(a, b)) /
                          total;
                variance(a, b) = 1.0 / total;
                // A diagonal entry is measured once, by its own column; an
                // off-diagonal entry by both of its columns.
                const double full = a == b ? 1.0 : 2.0;
                floor_variance(a, b) =
                    1.0 / (prior_precision + full * best_precision);
            } else {
                // The marginal puts the surrogate within stencil precision
                // of every measured entry: the prior is the posterior.
                H(a, b) = P(a, b);
                variance(a, b) = 0.0;
                floor_variance(a, b) = 0.0;
            }
            H(b, a) = H(a, b);
            variance(b, a) = variance(a, b);
            floor_variance(b, a) = floor_variance(a, b);
        }
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(H);
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite())
        return out;
    out.mean_curvatures = spectrum.eigenvalues();
    out.modes = Q * spectrum.eigenvectors();
    out.hessian = Q * H * Q.transpose();
    out.measured_span = directions;
    // Posterior of the sorted eigenvalues by sampling the entrywise
    // posterior: independent Gaussian entries around the posterior mean
    // with the posterior (or floor) variances. The sample count fixes the
    // Monte Carlo error of a spread at 1/sqrt(2 N) of itself.
    const Eigen::Index samples = detail::kSpectrumSamples;
    std::mt19937_64 rng(0x5eedu);
    std::normal_distribution<double> normal;
    Eigen::MatrixXd drawn(samples, d), drawn_floor(samples, d),
        drawn_measured(samples, d);
    Eigen::MatrixXd measured_variance = variance;
    for (Eigen::Index a = 0; a < d; ++a)
        for (Eigen::Index b = 0; b < d; ++b)
            if (!(sum_precision(std::min(a, b), std::max(a, b)) > 0.0))
                measured_variance(a, b) = 0.0;
    Eigen::MatrixXd perturbed(d, d);
    for (Eigen::Index n = 0; n < samples; ++n) {
        Eigen::MatrixXd noise(d, d);
        for (Eigen::Index a = 0; a < d; ++a) {
            for (Eigen::Index b = a; b < d; ++b) {
                noise(a, b) = normal(rng);
                noise(b, a) = noise(a, b);
            }
        }
        for (int pass = 0; pass < 3; ++pass) {
            const Eigen::MatrixXd& sigma = pass == 0   ? variance
                                           : pass == 1 ? floor_variance
                                                       : measured_variance;
            perturbed = H + sigma.cwiseSqrt().cwiseProduct(noise);
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> sampled(
                perturbed, Eigen::EigenvaluesOnly);
            if (sampled.info() != Eigen::Success ||
                !sampled.eigenvalues().allFinite())
                return out;
            (pass == 0 ? drawn : pass == 1 ? drawn_floor : drawn_measured)
                .row(n) = sampled.eigenvalues().transpose();
        }
    }
    out.curvatures = drawn.colwise().mean().transpose();
    out.spreads.resize(d);
    out.floors.resize(d);
    out.measured_spreads.resize(d);
    const Eigen::VectorXd floor_mean = drawn_floor.colwise().mean().transpose();
    const Eigen::VectorXd measured_mean =
        drawn_measured.colwise().mean().transpose();
    const auto deviation = [&](const Eigen::MatrixXd& rows, Eigen::Index k,
                               double mean) {
        return std::sqrt((rows.col(k).array() - mean).square().sum() /
                         static_cast<double>(samples - 1));
    };
    for (Eigen::Index k = 0; k < d; ++k) {
        out.spreads(k) = deviation(drawn, k, out.curvatures(k));
        out.floors(k) = deviation(drawn_floor, k, floor_mean(k));
        out.measured_spreads(k) = deviation(drawn_measured, k, measured_mean(k));
    }
    out.valid = out.modes.allFinite() && out.spreads.allFinite() &&
                out.floors.allFinite() && out.measured_spreads.allFinite();
    return out;
}

/// The direction to measure for the k-th eigenvalue: the part of its
/// posterior mode outside the measured span, normalized. Empty when the
/// mode lies in the span to floating-point resolution, in which case no
/// further column changes the eigenvalue's first-order posterior.
inline Eigen::VectorXd nextSmoothedCurvatureDirection(
    const SmoothedCurvatureSpectrum& spectrum, Eigen::Index k)
{
    if (!spectrum.valid || k < 0 || k >= spectrum.modes.cols()) return {};
    Eigen::VectorXd residual = spectrum.modes.col(k);
    const auto& span = spectrum.measured_span;
    for (int pass = 0; pass < 2; ++pass)
        residual -= span * (span.transpose() * residual).eval();
    const double norm = residual.norm();
    if (!(norm > std::sqrt(std::numeric_limits<double>::epsilon() *
                           static_cast<double>(residual.size()))))
        return {};
    return residual / norm;
}

/// The softest direction of the posterior mean restricted to the
/// unmeasured complement, normalized; empty when nothing is unmeasured.
inline Eigen::VectorXd softestUnmeasuredDirection(
    const SmoothedCurvatureSpectrum& spectrum)
{
    if (!spectrum.valid) return {};
    const Eigen::Index d = spectrum.hessian.rows();
    const Eigen::Index m = spectrum.measured_span.cols();
    if (m >= d) return {};
    // Orthonormal complement of the measured span.
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(d, d);
    {
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(spectrum.measured_span);
        Q = qr.householderQ() * Q;
    }
    const Eigen::MatrixXd complement = Q.rightCols(d - m);
    const Eigen::MatrixXd block =
        complement.transpose() * spectrum.hessian * complement;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(
        0.5 * (block + block.transpose()));
    if (solver.info() != Eigen::Success) return {};
    Eigen::VectorXd direction = complement * solver.eigenvectors().col(0);
    for (int pass = 0; pass < 2; ++pass)
        direction -= spectrum.measured_span *
                     (spectrum.measured_span.transpose() * direction).eval();
    const double norm = direction.norm();
    if (!(norm > 0.0)) return {};
    return direction / norm;
}

/// The coarse column with the largest overlap with the k-th posterior
/// mode, the one whose refinement most reduces that eigenvalue's spread;
/// -1 when every overlapping column is refined already.
inline Eigen::Index coarseColumnToRefine(
    const SmoothedCurvatureSpectrum& spectrum,
    const std::vector<MeasuredHessianColumn>& columns, Eigen::Index k)
{
    if (!spectrum.valid || k < 0 || k >= spectrum.modes.cols()) return -1;
    const double independence = std::sqrt(
        std::numeric_limits<double>::epsilon() *
        static_cast<double>(spectrum.modes.rows()));
    Eigen::Index best = -1;
    double best_overlap = independence;
    for (std::size_t j = 0; j < columns.size(); ++j) {
        if (columns[j].refined) continue;
        const double overlap =
            std::abs(columns[j].direction.dot(spectrum.modes.col(k)));
        if (overlap > best_overlap) {
            best_overlap = overlap;
            best = static_cast<Eigen::Index>(j);
        }
    }
    return best;
}

}  // namespace gpr::optim
