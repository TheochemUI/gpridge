// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "../linalg/MpiCollectives.h"
#include "../linalg/ProbeExecutor.h"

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
/// The prior is a Gaussian on symmetric matrices
/// around the surrogate Hessian whose error is an eigenvalue error in the
/// surrogate's own eigenbasis (variance v_abs + v_rel lambda^2) plus a
/// coupling matrix of independent entries (variance v_cpl), the three
/// variances fitted from the joint likelihood of the measured entries.
/// Every measured column is a set of entry observations whose variances
/// are the stencil's own estimates, plus half the squared asymmetry of
/// the two measurements of every doubly measured entry on each of them. The
/// posterior retains the cross-entry covariance of the eigenvalue errors.
/// The spreads are sampled posterior standard deviations of the
/// eigenvalues; the floors are the spreads that would remain once every
/// entry has been measured from both of its columns at the best precision
/// any entry has reached, the part no further column can remove. The
/// reported inflation is the largest column factor.
struct SmoothedCurvatureSpectrum {
    bool valid = false;
    /// Spectrum samples evaluated by this process.
    Eigen::Index local_samples = 0;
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
    /// Fitted prior variances of the surrogate's error E = sum_k e_k v_k
    /// v_k^T + C in the surrogate's eigenbasis (v_k, lambda_k): an
    /// eigenvalue error e_k of variance v_abs + v_rel lambda_k^2 and a
    /// coupling matrix C of independent entries with variance v_cpl (half
    /// off the diagonal). Eigenvalue errors do not build a random-matrix
    /// bulk; only the couplings do, at their own, separately fitted scale.
    double prior_absolute_variance = std::numeric_limits<double>::quiet_NaN();
    double prior_relative_variance = std::numeric_limits<double>::quiet_NaN();
    double prior_coupling_variance = std::numeric_limits<double>::quiet_NaN();
    double stencil_inflation = std::numeric_limits<double>::quiet_NaN();
};

namespace detail {

/// Factor the Gaussian latent precision through its augmented square root.
/// The identity rows preserve prior uncertainty orthogonal to observations
/// without adding it to a normal matrix at the observation's precision scale.
inline Eigen::HouseholderQR<Eigen::MatrixXd> latentGaussianFactor(
    const Eigen::MatrixXd& design)
{
    Eigen::MatrixXd augmented(design.rows() + design.cols(), design.cols());
    augmented.topRows(design.rows()) = design;
    augmented.bottomRows(design.cols()).setIdentity();
    return Eigen::HouseholderQR<Eigen::MatrixXd>(augmented);
}

struct LatentGaussianEvidence {
    Eigen::VectorXd mean;
    double log_determinant = std::numeric_limits<double>::quiet_NaN();
    bool gram_factor = false;
};

/// Evidence needs the latent mean and determinant, not a covariance factor.
/// The precision is I + A^T A, so its least eigenvalue is at least one.
/// Use its Gram factor only when the dimension-scaled rounding estimate is
/// below sqrt(epsilon); precise observations retain the augmented QR solve.
inline LatentGaussianEvidence latentGaussianEvidence(
    const Eigen::MatrixXd& design, const Eigen::VectorXd& observation)
{
    LatentGaussianEvidence out;
    const double eps = std::numeric_limits<double>::epsilon();
    const double operations =
        static_cast<double>(design.rows() + design.cols() + 1);
    const double rounding = operations * eps;
    const double gram_error =
        rounding / (1.0 - rounding) * (1.0 + design.squaredNorm());
    if (rounding < 1.0 && gram_error <= std::sqrt(eps)) {
        Eigen::MatrixXd precision =
            Eigen::MatrixXd::Identity(design.cols(), design.cols());
        precision.selfadjointView<Eigen::Lower>().rankUpdate(
            design.transpose());
        const Eigen::LLT<Eigen::MatrixXd> factor(precision);
        if (factor.info() == Eigen::Success) {
            out.mean = factor.solve(design.transpose() * observation);
            out.log_determinant =
                2.0 * factor.matrixLLT().diagonal().array().log().sum();
            if (out.mean.allFinite() && std::isfinite(out.log_determinant)) {
                out.gram_factor = true;
                return out;
            }
        }
    }
    const auto factor = latentGaussianFactor(design);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(design.rows() + design.cols());
    rhs.head(design.rows()) = observation;
    out.mean = factor.solve(rhs);
    out.log_determinant = 2.0 * factor.matrixQR()
                                    .topRows(design.cols())
                                    .diagonal()
                                    .cwiseAbs()
                                    .array()
                                    .log()
                                    .sum();
    return out;
}

/// Conditional error in the unique symmetric entries. The independent
/// coupling residual and the latent eigenvalue errors form separate
/// Gaussian factors; their covariance is diagonal + factor * factor^T.
struct ConditionedEntryErrors {
    bool valid = false;
    Eigen::VectorXd mean;
    Eigen::VectorXd independent_deviation;
    Eigen::MatrixXd correlated_factor;
};

/// Condition D + B B^T on diagonal observation precisions. The factorized
/// system has one row per latent eigenvalue error. Entries with zero
/// observation precision retain their prior uncertainty and their
/// correlations with measured entries.
inline ConditionedEntryErrors conditionEntryErrors(
    const Eigen::MatrixXd& loading, const Eigen::VectorXd& coupling_variance,
    const Eigen::VectorXd& precision, const Eigen::VectorXd& weighted_residual)
{
    ConditionedEntryErrors out;
    const Eigen::ArrayXd attenuation =
        (1.0 + coupling_variance.array() * precision.array()).inverse();
    const Eigen::VectorXd independent_variance =
        coupling_variance.array() * attenuation;
    const Eigen::MatrixXd attenuated =
        attenuation.matrix().asDiagonal() * loading;
    const Eigen::VectorXd observation_scale =
        (precision.array() * attenuation).sqrt();
    const Eigen::MatrixXd design = observation_scale.asDiagonal() * loading;
    const auto factor = latentGaussianFactor(design);
    Eigen::VectorXd rhs =
        Eigen::VectorXd::Zero(loading.rows() + loading.cols());
    for (Eigen::Index i = 0; i < loading.rows(); ++i)
        if (precision(i) > 0.0)
            rhs(i) =
                observation_scale(i) * (weighted_residual(i) / precision(i));
    out.mean = independent_variance.cwiseProduct(weighted_residual);
    out.mean.noalias() += attenuated * factor.solve(rhs);
    out.independent_deviation = independent_variance.array().sqrt();
    const Eigen::MatrixXd upper = factor.matrixQR()
                                      .topRows(loading.cols())
                                      .triangularView<Eigen::Upper>();
    out.correlated_factor = upper.transpose()
                                .triangularView<Eigen::Lower>()
                                .solve(attenuated.transpose())
                                .transpose();
    // For A = [S B; I] = Q R, the observed rows obey B_i R^-1 = Q_i / S_i.
    // Strong observations use this identity to avoid cancellation in the
    // triangular solve at nearly exact precision. Weak observations retain
    // the solve so division by a small observation scale cannot amplify
    // the absolute rounding error in Q.
    if ((design.rowwise().squaredNorm().array() >= 1.0).any()) {
        const Eigen::MatrixXd orthogonal =
            factor.householderQ() *
            Eigen::MatrixXd::Identity(design.rows() + design.cols(),
                                      design.cols());
        for (Eigen::Index i = 0; i < loading.rows(); ++i)
            if (design.row(i).squaredNorm() >= 1.0)
                out.correlated_factor.row(i) =
                    (attenuation(i) / observation_scale(i)) * orthogonal.row(i);
    }
    out.valid = out.mean.allFinite() && out.independent_deviation.allFinite() &&
                out.correlated_factor.allFinite();
    return out;
}

/// Sampling resolution of the posterior spectrum, not a confidence level.
/// The sampling error of a spread depends on the eigenvalue distribution;
/// the Gaussian 1/sqrt(2 N) approximation is not a bound for sorted spectra.
inline constexpr Eigen::Index kSpectrumSamples = 128;

/// Joint evidence of measured symmetric entries. The latent eigenvalue
/// errors have one coefficient per surrogate mode; independent coupling
/// errors and stencil noise form the diagonal observation covariance.
struct StructuredEntryMarginal {
    Eigen::MatrixXd loading;
    Eigen::VectorXd lambda_squared;
    Eigen::VectorXd coupling;
    Eigen::VectorXd noise;
    Eigen::VectorXd residual;
    double log_likelihood_offset = 0.0;
    double reference_noise_logdet_offset = 0.0;

    /// With coupling held fixed, whitening followed by QR separates the
    /// observed residual into the loading's span and its orthogonal part.
    /// Only the span depends on the two eigenvalue-error variances. Its
    /// square root has at most d rows, independently of the measured entry
    /// count; the discarded residual norm and noise determinant are retained.
    StructuredEntryMarginal atFixedCoupling(double variance) const
    {
        const Eigen::VectorXd diagonal = noise + variance * coupling;
        const Eigen::VectorXd scale = diagonal.array().sqrt().inverse();
        const Eigen::MatrixXd whitened = scale.asDiagonal() * loading;
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(whitened);
        const Eigen::VectorXd rotated =
            qr.householderQ().adjoint() * scale.cwiseProduct(residual);
        const Eigen::Index width = std::min(loading.rows(), loading.cols());
        StructuredEntryMarginal reduced;
        reduced.loading =
            qr.matrixQR().topRows(width).triangularView<Eigen::Upper>();
        reduced.lambda_squared = lambda_squared;
        reduced.coupling = Eigen::VectorXd::Zero(width);
        reduced.noise = Eigen::VectorXd::Ones(width);
        reduced.residual = rotated.head(width);
        double logdet = 0.0;
        for (Eigen::Index i = 0; i < diagonal.size(); ++i) {
            const double ratio = variance * coupling(i) / noise(i);
            logdet += std::isfinite(ratio)
                          ? std::log1p(ratio)
                          : std::log(diagonal(i)) - std::log(noise(i));
        }
        reduced.log_likelihood_offset =
            log_likelihood_offset -
            0.5 * (logdet + rotated.tail(rotated.size() - width).squaredNorm());
        reduced.reference_noise_logdet_offset =
            reference_noise_logdet_offset + noise.array().log().sum();
        return reduced;
    }

    /// Log likelihood with the fixed noise log determinant omitted.
    /// Its value is invariant under a change of curvature units.
    double normalizedLogLikelihood(const std::vector<double>& variances) const
    {
        const double refused = -std::numeric_limits<double>::infinity();
        const Eigen::VectorXd diagonal = noise + variances[2] * coupling;
        if (!(diagonal.array() > 0.0).all() || !diagonal.allFinite())
            return refused;
        const Eigen::VectorXd deviation =
            (variances[0] + variances[1] * lambda_squared.array()).sqrt();
        const Eigen::VectorXd inverse_deviation =
            diagonal.array().sqrt().inverse();
        const Eigen::MatrixXd whitened =
            inverse_deviation.asDiagonal() * loading * deviation.asDiagonal();
        const Eigen::VectorXd y = inverse_deviation.cwiseProduct(residual);
        const auto latent = latentGaussianEvidence(whitened, y);
        if (!latent.mean.allFinite() || !std::isfinite(latent.log_determinant))
            return refused;
        // The residual and latent prior norms equal r^T C^-1 r without
        // subtracting two large quadratic forms for precise observations.
        const double quadratic = (y - whitened * latent.mean).squaredNorm() +
                                 latent.mean.squaredNorm();
        double logdet = latent.log_determinant;
        for (Eigen::Index i = 0; i < diagonal.size(); ++i) {
            const double ratio = variances[2] * coupling(i) / noise(i);
            logdet += std::isfinite(ratio)
                          ? std::log1p(ratio)
                          : std::log(diagonal(i)) - std::log(noise(i));
        }
        const double value = log_likelihood_offset - 0.5 * (logdet + quadratic);
        return std::isfinite(value) ? value : refused;
    }

    double operator()(const std::vector<double>& variances) const
    {
        return normalizedLogLikelihood(variances) -
               0.5 *
                   (noise.array().log().sum() + reference_noise_logdet_offset);
    }
};

/// Maximize sum_k [-log(sum_p c_pk v_p + s_k) - r_k^2 / (sum_p c_pk v_p + s_k)]
/// / 2 over the prior variances v_p >= 0, or the supplied joint evidence.
/// Each marginal term rises in a coordinate only
/// while r_k^2 exceeds the total variance, so each coordinate's maximizer lies
/// in [0, max_k (r_k^2 - s_k - other terms) / c_pk]; coordinate ascent by
/// golden section in log scale, the origin compared separately, until a sweep
/// yields no representable likelihood improvement. Joint fitting uses these
/// scales to initialize an expanding bracket and retains each coordinate's
/// feasible improvement. This is an inner variance fit, not a Lyapunov
/// function or a convergence guarantee for the saddle search.
inline void maximizeEntryMarginal(
    const std::vector<std::vector<double>>& coefficients,
    const std::vector<double>& residual_sq, const std::vector<double>& noise,
    std::vector<double>& variances, const std::vector<double>& warm_start = {},
    const StructuredEntryMarginal* joint = nullptr)
{
    const std::size_t parameters = coefficients.size();
    const std::size_t entries = residual_sq.size();
    variances.assign(parameters, 0.0);
    const auto total_variance = [&](std::size_t k) {
        double total = noise[k];
        for (std::size_t p = 0; p < parameters; ++p)
            total += coefficients[p][k] * variances[p];
        return total;
    };
    const auto objective = [&](const StructuredEntryMarginal* reduced =
                                   nullptr) {
        if (reduced != nullptr)
            return reduced->normalizedLogLikelihood(variances);
        if (joint != nullptr) return joint->normalizedLogLikelihood(variances);
        double total = 0.0;
        for (std::size_t k = 0; k < entries; ++k) {
            const double variance = total_variance(k);
            const double ratio = variance / noise[k];
            const double log_ratio =
                std::isfinite(ratio) ? std::log(ratio)
                                     : std::log(variance) - std::log(noise[k]);
            total -= 0.5 * (log_ratio + residual_sq[k] / variance);
        }
        return total;
    };
    const double eps = std::numeric_limits<double>::epsilon();
    const double golden = 0.5 * (std::sqrt(5.0) - 1.0);
    const auto line = [&](std::size_t p) {
        // The coupling fixes the whitening throughout either eigenvalue
        // variance line search. Factor that tall matrix once for this line.
        std::optional<StructuredEntryMarginal> reduced;
        if (joint != nullptr && p < 2 &&
            joint->loading.rows() > joint->loading.cols())
            reduced = joint->atFixedCoupling(variances[2]);
        const auto line_objective = [&]() {
            return objective(reduced ? &*reduced : nullptr);
        };
        double upper = 0.0;
        const double held = variances[p];
        const double at_held = line_objective();
        variances[p] = 0.0;
        // An entry this variance barely reaches (a coefficient at the
        // roundoff of the largest) does not set the bracket: it would
        // ask for an astronomical variance to explain its residual, which
        // the entries the variance does reach then rule out.
        double largest = 0.0;
        for (std::size_t k = 0; k < entries; ++k)
            largest = std::max(largest, coefficients[p][k]);
        const double reach = std::sqrt(eps) * largest;
        for (std::size_t k = 0; k < entries; ++k)
            if (coefficients[p][k] > reach)
                upper = std::max(upper, (residual_sq[k] - total_variance(k)) /
                                            coefficients[p][k]);
        const auto f = [&](double x) {
            variances[p] = x;
            return line_objective();
        };
        if (joint != nullptr) upper = std::max(upper, held);
        if (!(upper > 0.0)) {
            const double at_zero = line_objective();
            variances[p] = at_zero > at_held ? 0.0 : held;
            return at_zero > at_held;
        }
        if (joint != nullptr) {
            // The marginal bracket supplies a scale. Correlations change
            // its bound, so extend it while the joint evidence rises.
            double high_value = f(upper);
            while (upper < std::numeric_limits<double>::max() / 2.0) {
                const double expanded = f(2.0 * upper);
                if (!(expanded > high_value)) break;
                upper *= 2.0;
                high_value = expanded;
            }
        }
        // Search a dimensionless fraction of the bracket. Adding log(upper)
        // to every coordinate would carry the curvature units into rounding.
        double lo = std::log(eps), hi = 0.0;
        double x1 = hi - golden * (hi - lo), x2 = lo + golden * (hi - lo);
        double f1 = f(upper * std::exp(x1)), f2 = f(upper * std::exp(x2));
        while (hi - lo > std::sqrt(eps)) {
            if (f1 < f2) {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + golden * (hi - lo);
                f2 = f(upper * std::exp(x2));
            } else {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - golden * (hi - lo);
                f1 = f(upper * std::exp(x1));
            }
        }
        const double best = upper * std::exp(0.5 * (lo + hi));
        const double at_best = f(best);
        const double at_zero = f(0.0);
        variances[p] = at_held >= std::max(at_best, at_zero)
                           ? held
                           : (at_best >= at_zero ? best : 0.0);
        return std::max(at_best, at_zero) > at_held;
    };
    // Coordinate ascent from each single-variance start, the best end
    // point kept: starting from one variance alone avoids the ridge where
    // a variance that barely reaches an entry explains it at an enormous
    // value before the variance that does reach it is tried. A warm start
    // (the previous fit of a growing column set) replaces the starts.
    std::vector<double> best;
    double best_value = -std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> starts;
    if (warm_start.size() == parameters &&
        std::all_of(warm_start.begin(), warm_start.end(),
                    [](double v) { return std::isfinite(v) && v >= 0.0; })) {
        starts.push_back(warm_start);
    } else {
        for (std::size_t start = 0; start < parameters; ++start) {
            std::vector<double> one(parameters, 0.0);
            one[start] = -1.0;  // marker: the line search sets it
            starts.push_back(one);
        }
    }
    for (const auto& start: starts) {
        variances = start;
        for (std::size_t p = 0; p < parameters; ++p)
            if (variances[p] < 0.0) {
                variances[p] = 0.0;
                line(p);
            }
        // A variance has units of curvature squared. Stopping on its
        // absolute change makes the fit depend on the chosen units.
        // Every accepted coordinate strictly improves the same objective;
        // a sweep without such an improvement exhausts this ascent.
        for (;;) {
            bool moved = false;
            for (std::size_t coordinate = 0; coordinate < parameters;
                 ++coordinate) {
                // Coupling errors admit measured rotations of the
                // eigenbasis before eigenvalue errors adjust their scale.
                const std::size_t p =
                    joint != nullptr
                        ? (coordinate + parameters - 1) % parameters
                        : coordinate;
                moved = line(p) || moved;
            }
            if (!moved) break;
        }
        const double value = objective();
        if (best.empty() || value > best_value) {
            best = variances;
            best_value = value;
        }
    }
    variances = best;
}

}  // namespace detail

namespace detail {

struct PreparedCurvatureSpectrum {
    bool valid = false;
    SmoothedCurvatureSpectrum spectrum;
    Eigen::MatrixXd mean;
    Eigen::VectorXd precision;
    ConditionedEntryErrors posterior;
    ConditionedEntryErrors floor_posterior;
};

/// Smooth the surrogate prior with the measured columns. Directions,
/// actions and variances are coordinates in one orthonormal basis of the
/// physical space; the prior is the surrogate Hessian in the same
/// coordinates (a zero matrix when no surrogate is available).
inline PreparedCurvatureSpectrum prepareSmoothedCurvature(
    const Eigen::MatrixXd& prior,
    const std::vector<MeasuredHessianColumn>& columns,
    const SmoothedCurvatureSpectrum* previous = nullptr)
{
    PreparedCurvatureSpectrum prepared;
    auto& out = prepared.spectrum;
    const Eigen::Index d = prior.rows();
    if (d == 0 || prior.cols() != d || !prior.allFinite() || columns.empty())
        return prepared;
    const Eigen::Index m = static_cast<Eigen::Index>(columns.size());
    if (m > d) return prepared;
    Eigen::MatrixXd directions(d, m), actions(d, m), variances(d, m);
    for (Eigen::Index j = 0; j < m; ++j) {
        const auto& column = columns[static_cast<std::size_t>(j)];
        if (column.direction.size() != d || column.action.size() != d ||
            column.variance.size() != d || !column.direction.allFinite() ||
            !column.action.allFinite() || !column.variance.allFinite() ||
            !(column.variance.array() > 0.0).all())
            return prepared;
        directions.col(j) = column.direction;
        actions.col(j) = column.action;
        variances.col(j) = column.variance;
    }
    const double tolerance = std::sqrt(std::numeric_limits<double>::epsilon() *
                                       static_cast<double>(d));
    if ((directions.transpose() * directions - Eigen::MatrixXd::Identity(m, m))
            .norm() > tolerance)
        return prepared;
    // Orthonormal basis with the measured directions leading.
    Eigen::MatrixXd Q = Eigen::MatrixXd::Identity(d, d);
    {
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(directions);
        Q = qr.householderQ() * Q;
        Q.leftCols(m) = directions;
        // Re-orthogonalize the complement against the measured columns.
        for (Eigen::Index j = m; j < d; ++j) {
            for (int pass = 0; pass < 2; ++pass)
                Q.col(j) -= Q.leftCols(j) *
                            (Q.leftCols(j).transpose() * Q.col(j)).eval();
            const double norm = Q.col(j).norm();
            if (!(norm > tolerance)) return prepared;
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

    // Two measurements of one entry, from the two columns that share it,
    // disagree by their asymmetry; the stencil's own error estimates do
    // not always see it (a quartic cross term leaves no even residual).
    // Half the squared asymmetry is added to each of the two entries'
    // variances: local evidence, applied where it was observed. The
    // largest ratio of asymmetry to modelled error is reported.
    Eigen::MatrixXd V_adjusted = V;
    double inflation = 1.0;
    for (Eigen::Index i = 0; i < m; ++i) {
        for (Eigen::Index j = i + 1; j < m; ++j) {
            const double asymmetry = Y(i, j) - Y(j, i);
            const double expected = V(i, j) + V(j, i);
            if (expected > 0.0)
                inflation =
                    std::max(inflation, asymmetry * asymmetry / expected);
            V_adjusted(i, j) += 0.5 * asymmetry * asymmetry;
            V_adjusted(j, i) += 0.5 * asymmetry * asymmetry;
        }
    }
    out.stencil_inflation = inflation;

    // Marginal statistics of every entry (a <= b): precision-weighted mean
    // of its measurements and the summed precision.
    Eigen::MatrixXd sum_precision = Eigen::MatrixXd::Zero(d, d);
    Eigen::MatrixXd sum_weighted = Eigen::MatrixXd::Zero(d, d);
    // The precision a refinement reaches: the best any refined column's
    // entry has, or, before any column is refined, the best any entry
    // has. An entry both of whose columns are refined has nothing left
    // to gain (17_claisen: floors of 6e-6 under spreads of 0.02 that no
    // refinement moved bought 27 refinements before the wall).
    double best_precision = 0.0;
    double best_refined_precision = 0.0;
    for (Eigen::Index j = 0; j < m; ++j) {
        for (Eigen::Index a = 0; a < d; ++a) {
            const double precision = 1.0 / V_adjusted(a, j);
            const Eigen::Index row = std::min(a, j), col = std::max(a, j);
            sum_precision(row, col) += precision;
            sum_weighted(row, col) += precision * Y(a, j);
            best_precision = std::max(best_precision, precision);
            if (columns[static_cast<std::size_t>(j)].refined)
                best_refined_precision =
                    std::max(best_refined_precision, precision);
        }
    }
    if (best_refined_precision > 0.0) best_precision = best_refined_precision;
    const auto entry_refined = [&](Eigen::Index a, Eigen::Index b) {
        const bool a_done =
            a >= m || columns[static_cast<std::size_t>(a)].refined;
        const bool b_done =
            b >= m || columns[static_cast<std::size_t>(b)].refined;
        return (a < m || b < m) && a_done && b_done;
    };
    // The surrogate's eigenbasis in the working basis: W = Q^T V. An
    // eigenvalue error e_k enters entry (a, b) as e_k W_ak W_bk; a coupling
    // enters it directly.
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> surrogate(
        symmetric_prior);
    if (surrogate.info() != Eigen::Success) return prepared;
    const Eigen::MatrixXd W = Q.transpose() * surrogate.eigenvectors();
    const Eigen::MatrixXd W2 = W.array().square().matrix();
    const Eigen::VectorXd lambda2 = surrogate.eigenvalues().array().square();
    const auto prior_coefficients = [&](Eigen::Index a, Eigen::Index b) {
        const Eigen::ArrayXd shared =
            (W2.row(a).array() * W2.row(b).array()).transpose();
        const double f = a == b ? 1.0 : 0.5;
        return std::array<double, 3>{shared.sum(),
                                     (shared * lambda2.array()).sum(), f};
    };
    std::vector<std::vector<double>> coefficients(3);
    std::vector<double> residual_sq, noise;
    detail::StructuredEntryMarginal joint;
    const Eigen::Index observed = m * d - m * (m - 1) / 2;
    joint.loading.resize(observed, d);
    joint.lambda_squared = lambda2;
    joint.coupling.resize(observed);
    joint.noise.resize(observed);
    joint.residual.resize(observed);
    Eigen::Index observation = 0;
    for (Eigen::Index a = 0; a < d; ++a) {
        for (Eigen::Index b = a; b < d; ++b) {
            if (!(sum_precision(a, b) > 0.0)) continue;
            const double mean = sum_weighted(a, b) / sum_precision(a, b);
            const auto c = prior_coefficients(a, b);
            for (std::size_t p = 0; p < 3; ++p)
                coefficients[p].push_back(c[p]);
            residual_sq.push_back((mean - P(a, b)) * (mean - P(a, b)));
            noise.push_back(1.0 / sum_precision(a, b));
            joint.loading.row(observation) =
                W.row(a).array() * W.row(b).array();
            joint.coupling(observation) = c[2];
            joint.noise(observation) = noise.back();
            joint.residual(observation) = mean - P(a, b);
            ++observation;
        }
    }
    // A skipped counted entry leaves its joint row uninitialized.
    // Overflow in the rotated variance is what makes that precision zero.
    if (observation != observed) return prepared;
    std::vector<double> fitted;
    std::vector<double> warm;
    if (previous != nullptr && previous->valid)
        warm = {previous->prior_absolute_variance,
                previous->prior_relative_variance,
                previous->prior_coupling_variance};
    detail::maximizeEntryMarginal(coefficients, residual_sq, noise, fitted,
                                  warm);
    // Entry marginals initialize the three scales. Only joint evidence
    // tests whether the measured contrast lies in their covariance span.
    const auto initial = fitted;
    detail::maximizeEntryMarginal(coefficients, residual_sq, noise, fitted,
                                  initial, &joint);
    out.prior_absolute_variance = fitted[0];
    out.prior_relative_variance = fitted[1];
    out.prior_coupling_variance = fitted[2];
    // Eigenvalue errors share a latent coefficient across every matrix
    // entry. Marginal variances alone do not preserve this covariance.
    const Eigen::Index entries = d * (d + 1) / 2;
    const Eigen::VectorXd eigenvalue_deviation =
        (fitted[0] + fitted[1] * lambda2.array()).sqrt();
    Eigen::MatrixXd loading(entries, d);
    Eigen::VectorXd coupling_variance(entries), precision(entries),
        weighted_residual(entries), floor_precision(entries);
    Eigen::Index entry = 0;
    for (Eigen::Index a = 0; a < d; ++a) {
        for (Eigen::Index b = a; b < d; ++b) {
            loading.row(entry) = W.row(a).array() * W.row(b).array() *
                                 eigenvalue_deviation.transpose().array();
            coupling_variance(entry) = fitted[2] * (a == b ? 1.0 : 0.5);
            precision(entry) = sum_precision(a, b);
            weighted_residual(entry) =
                sum_weighted(a, b) - precision(entry) * P(a, b);
            // Symmetry supplies two observations of an off-diagonal entry;
            // a fully refined entry keeps the precision it has.
            floor_precision(entry) =
                entry_refined(a, b) ? std::max(precision(entry), 0.0)
                                    : (a == b ? 1.0 : 2.0) * best_precision;
            ++entry;
        }
    }
    auto posterior = detail::conditionEntryErrors(loading, coupling_variance,
                                                  precision, weighted_residual);
    auto floor_posterior = detail::conditionEntryErrors(
        loading, coupling_variance, floor_precision,
        Eigen::VectorXd::Zero(entries));
    if (!posterior.valid || !floor_posterior.valid) return prepared;
    Eigen::MatrixXd H = P;
    entry = 0;
    for (Eigen::Index a = 0; a < d; ++a)
        for (Eigen::Index b = a; b < d; ++b) {
            H(a, b) += posterior.mean(entry++);
            H(b, a) = H(a, b);
        }
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(H);
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite())
        return prepared;
    out.mean_curvatures = spectrum.eigenvalues();
    out.modes = Q * spectrum.eigenvectors();
    out.hessian = Q * H * Q.transpose();
    out.measured_span = directions;
    prepared.mean = std::move(H);
    prepared.precision = std::move(precision);
    prepared.posterior = std::move(posterior);
    prepared.floor_posterior = std::move(floor_posterior);
    prepared.valid = out.modes.allFinite() && out.hessian.allFinite();
    return prepared;
}

}  // namespace detail

/// Condition measured Hessian columns, then distribute independent spectrum
/// samples over the supplied process group. Local contexts enter no MPI.
inline SmoothedCurvatureSpectrum smoothMeasuredCurvature(
    const Eigen::MatrixXd& prior,
    const std::vector<MeasuredHessianColumn>& columns,
    const SmoothedCurvatureSpectrum* previous = nullptr,
    const linalg::MpiContext& context = linalg::MpiContext::local())
{
    auto prepared = detail::prepareSmoothedCurvature(prior, columns, previous);
    double failed = prepared.valid ? 0.0 : 1.0;
    linalg::ordered_sum_bcast(&failed, 1, context);
    if (failed != 0.0) return {};
    auto out = std::move(prepared.spectrum);
    const Eigen::Index d = prior.rows();
    const Eigen::Index entries = prepared.precision.size();
    const auto& H = prepared.mean;
    const auto& precision = prepared.precision;
    const auto& posterior = prepared.posterior;
    const auto& floor_posterior = prepared.floor_posterior;
    // Posterior of the sorted eigenvalues from correlated Gaussian matrix
    // samples around the posterior mean. The spreads describe posterior
    // uncertainty; their Monte Carlo estimation error is separate.
    const Eigen::Index samples = detail::kSpectrumSamples;
    // Saved stream states reproduce the serial draws without storing an
    // entries-by-samples noise matrix. Each callback owns its random state.
    struct RandomState {
        std::mt19937_64 engine{0x5eedu};
        std::normal_distribution<double> normal;
    };
    RandomState stream;
    std::vector<RandomState> streams;
    streams.reserve(samples);
    for (Eigen::Index n = 0; n < samples; ++n) {
        streams.push_back(stream);
        for (Eigen::Index j = 0; j < entries + d; ++j)
            (void)stream.normal(stream.engine);
    }
    Eigen::MatrixXd drawn = Eigen::MatrixXd::Zero(samples, d);
    Eigen::MatrixXd drawn_floor = drawn, drawn_measured = drawn;
    Eigen::VectorXi owned = Eigen::VectorXi::Zero(samples);
    const auto sample = [&](int n) {
        auto random = streams[static_cast<std::size_t>(n)];
        Eigen::VectorXd entry_noise(entries), latent_noise(d);
        for (Eigen::Index j = 0; j < entries; ++j)
            entry_noise(j) = random.normal(random.engine);
        for (Eigen::Index k = 0; k < d; ++k)
            latent_noise(k) = random.normal(random.engine);
        Eigen::MatrixXd perturbed(d, d);
        const Eigen::VectorXd draw =
            posterior.independent_deviation.cwiseProduct(entry_noise) +
            posterior.correlated_factor * latent_noise;
        const Eigen::VectorXd floor_draw =
            floor_posterior.independent_deviation.cwiseProduct(entry_noise) +
            floor_posterior.correlated_factor * latent_noise;
        for (int pass = 0; pass < 3; ++pass) {
            const Eigen::VectorXd& delta = pass == 1 ? floor_draw : draw;
            perturbed = H;
            Eigen::Index entry = 0;
            for (Eigen::Index a = 0; a < d; ++a)
                for (Eigen::Index b = a; b < d; ++b) {
                    if (pass != 2 || precision(entry) > 0.0)
                        perturbed(a, b) += delta(entry);
                    perturbed(b, a) = perturbed(a, b);
                    ++entry;
                }
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> sampled(
                perturbed, Eigen::EigenvaluesOnly);
            if (sampled.info() != Eigen::Success ||
                !sampled.eigenvalues().allFinite())
                return std::numeric_limits<double>::quiet_NaN();
            (pass == 0   ? drawn
             : pass == 1 ? drawn_floor
                         : drawn_measured)
                .row(n) = sampled.eigenvalues().transpose();
        }
        owned(n) = 1;
        return 1.0;
    };
    const auto status = linalg::ProbeExecutor{}.run(
        static_cast<int>(samples), sample,
        linalg::KernelInverse::Kind::RankLocal, context);
    if (!status.allFinite()) return out;
    out.local_samples = owned.sum();
    linalg::disjoint_sum_bcast(drawn.data(), static_cast<int>(drawn.size()),
                               context);
    linalg::disjoint_sum_bcast(drawn_floor.data(),
                               static_cast<int>(drawn_floor.size()), context);
    linalg::disjoint_sum_bcast(drawn_measured.data(),
                               static_cast<int>(drawn_measured.size()),
                               context);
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
        out.measured_spreads(k) =
            deviation(drawn_measured, k, measured_mean(k));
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

/// Bauer-Fike verdict on a mode: with u in the measured span, H u is a
/// combination of measured columns, the Rayleigh quotient theta and the
/// residual ||H u - theta u|| are measured, and some eigenvalue of H lies
/// within the residual of theta (Bauer 1960, Parlett 1998 Thm 4.5.1). The
/// upper bound theta + ||r|| below zero certifies a negative eigenvalue
/// from measurements alone. Returns the bound; +infinity when the mode
/// leaves the measured span beyond floating-point resolution.
inline double measuredUpperBound(
    const SmoothedCurvatureSpectrum& spectrum,
    const std::vector<MeasuredHessianColumn>& columns, Eigen::Index k)
{
    const double infinity = std::numeric_limits<double>::infinity();
    if (!spectrum.valid || k < 0 || k >= spectrum.modes.cols() ||
        columns.empty())
        return infinity;
    const Eigen::VectorXd u = spectrum.modes.col(k);
    const Eigen::Index m = static_cast<Eigen::Index>(columns.size());
    Eigen::VectorXd weights(m);
    Eigen::VectorXd in_span = Eigen::VectorXd::Zero(u.size());
    Eigen::VectorXd action = Eigen::VectorXd::Zero(u.size());
    for (Eigen::Index j = 0; j < m; ++j) {
        weights(j) = columns[static_cast<std::size_t>(j)].direction.dot(u);
        in_span += weights(j) * columns[static_cast<std::size_t>(j)].direction;
        action += weights(j) * columns[static_cast<std::size_t>(j)].action;
    }
    const double outside = (u - in_span).norm();
    if (!(outside <= std::sqrt(std::numeric_limits<double>::epsilon() *
                               static_cast<double>(u.size()))))
        return infinity;
    const double theta = u.dot(action);
    const double residual = (action - theta * u).norm();
    return theta + residual;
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
    const double independence =
        std::sqrt(std::numeric_limits<double>::epsilon() *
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
