// SPDX-License-Identifier: MIT
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace gpr::quantum::bench {
using PathHessianVector = Eigen::VectorXd;
using PathHessianMatrix = Eigen::MatrixXd;

enum class PeriodicHessianKernel {
    SquaredExponential,
    Matern32,
    PeriodizedMatern32
};

struct PeriodicHessianResidualFit {
    std::vector<PathHessianMatrix> prediction;
    std::vector<std::size_t> trainingIndices;
    double lengthScale{};
    double leaveOneOutRelativeRms{};
};

inline std::vector<double> periodicMassArclengthPhase(
    const std::vector<PathHessianVector>& path, const PathHessianVector& masses)
{
    if (path.size() < 2 || masses.size() == 0 || !masses.allFinite() ||
        (masses.array() <= 0).any())
        throw std::invalid_argument(
            "Periodic phase requires a finite path and positive masses");
    const PathHessianVector roots = masses.array().sqrt();
    std::vector<double> arclength(path.size(), 0.0);
    for (std::size_t i = 1; i < path.size(); ++i) {
        if (path[i].size() != masses.size() || !path[i].allFinite())
            throw std::invalid_argument(
                "Periodic phase received an invalid path point");
        arclength[i] =
            arclength[i - 1] +
            (roots.array() * (path[i] - path[i - 1]).array()).matrix().norm();
    }
    const double period =
        arclength.back() +
        (roots.array() * (path.front() - path.back()).array()).matrix().norm();
    if (!(period > 0) || !std::isfinite(period))
        throw std::invalid_argument(
            "Periodic path must have positive finite mass arclength");
    for (double& value: arclength)
        value /= period;
    return arclength;
}

inline double periodicHessianKernel(
    double a, double b, double length,
    PeriodicHessianKernel kernel = PeriodicHessianKernel::SquaredExponential)
{
    if (!(length > 0) || !std::isfinite(length))
        throw std::invalid_argument("Positive periodic kernel length required");
    if (!std::isfinite(a) || !std::isfinite(b))
        throw std::invalid_argument("Finite periodic kernel phases required");
    switch (kernel) {
        case PeriodicHessianKernel::SquaredExponential: {
            const double sine = std::sin(std::numbers::pi * (a - b));
            return std::exp(-2.0 * sine * sine / (length * length));
        }
        case PeriodicHessianKernel::Matern32: {
            const double sine = std::sin(std::numbers::pi * (a - b));
            // Euclidean distance on the unit circle preserves positive
            // definiteness.
            const double scaled = std::sqrt(3.) * 2. * std::abs(sine) / length;
            return std::isinf(scaled) ? 0. : (1. + scaled) * std::exp(-scaled);
        }
        case PeriodicHessianKernel::PeriodizedMatern32: {
            double separation = a - b;
            if (!std::isfinite(separation))
                separation = std::fmod(a, 1.) - std::fmod(b, 1.);
            const double delta = std::fmod(std::abs(separation), 1.);
            const double alpha = std::sqrt(3.) / length;
            if (std::isinf(alpha)) return delta == 0. ? 1. : 0.;
            const double q = std::exp(-alpha);
            const double denominator = -std::expm1(-alpha);
            const double t = alpha * q / denominator;
            const double left = alpha * delta;
            const double right = alpha * (1. - delta);
            // The two geometric tails sum the covariance over every image.
            const double numerator = std::exp(-left) * (1. + left + t) +
                                     std::exp(-right) * (1. + right + t);
            return numerator / (1. + q + 2. * t);
        }
    }
    throw std::invalid_argument("Unknown periodic Hessian covariance kernel");
}

inline std::size_t selectNextRateWeightedHessianSite(
    const std::vector<double>& phase,
    const std::vector<PathHessianMatrix>& logRateGradients,
    const std::vector<PathHessianMatrix>& observedResiduals,
    const std::vector<std::size_t>& selected, double lengthScale,
    double maximumArcGap = 0.0, double diagonalNoise = 1e-8,
    double* posteriorLogRateVarianceOut = nullptr,
    double* maximumVarianceReductionOut = nullptr,
    PeriodicHessianKernel kernel = PeriodicHessianKernel::SquaredExponential)
{
    const std::size_t n = phase.size(), m = selected.size();
    if (n < 2 || logRateGradients.size() != n ||
        observedResiduals.size() != n || !m || maximumArcGap < 0 ||
        !std::isfinite(maximumArcGap) || !(diagonalNoise > 0) ||
        !std::isfinite(diagonalNoise))
        throw std::invalid_argument(
            "Rate-weighted Hessian selection requires aligned phases, "
            "gradients, and labels");
    const Eigen::Index d = logRateGradients.front().rows();
    if (d < 1 || logRateGradients.front().cols() != d)
        throw std::invalid_argument(
            "Rate sensitivity matrices must be nonempty and square");
    for (const auto& gradient: logRateGradients)
        if (gradient.rows() != d || gradient.cols() != d ||
            !gradient.allFinite())
            throw std::invalid_argument(
                "Rate sensitivity matrices must have matching finite "
                "dimensions");
    const Eigen::Index symmetricComponents = d * (d + 1) / 2;
    Eigen::MatrixXd residualData(m, symmetricComponents);
    Eigen::Index row = 0;
    for (const auto index: selected) {
        if (index >= n || observedResiduals[index].rows() != d ||
            observedResiduals[index].cols() != d ||
            !observedResiduals[index].allFinite())
            throw std::invalid_argument(
                "Observed Hessian residuals must align with selected path "
                "sites");
        const auto& residual = observedResiduals[index];
        Eigen::Index component = 0;
        for (Eigen::Index a = 0; a < d; ++a)
            for (Eigen::Index b = a; b < d; ++b) {
                const double value = .5 * (residual(a, b) + residual(b, a));
                residualData(row, component++) = value;
            }
        ++row;
    }
    const double pooledScale =
        residualData.squaredNorm() / double(m * symmetricComponents);
    Eigen::MatrixXd componentCovariance =
        residualData.transpose() * residualData;
    componentCovariance.diagonal().array() += pooledScale;
    componentCovariance /= double(m + 1);
    Eigen::MatrixXd covariance(m, m);
    for (std::size_t i = 0; i < m; ++i) {
        if (selected[i] >= n)
            throw std::out_of_range(
                "Selected Hessian site is outside the periodic path");
        for (std::size_t j = 0; j < m; ++j)
            covariance(i, j) = periodicHessianKernel(
                phase[selected[i]], phase[selected[j]], lengthScale, kernel);
    }
    covariance.diagonal().array() += diagonalNoise;
    Eigen::LLT<Eigen::MatrixXd> factor(covariance);
    if (factor.info() != Eigen::Success)
        throw std::runtime_error("Rate-weighted kernel factorization failed");
    Eigen::MatrixXd allToSelected(n, m);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < m; ++j)
            allToSelected(i, j) = periodicHessianKernel(
                phase[i], phase[selected[j]], lengthScale, kernel);
    Eigen::MatrixXd prior(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            prior(i, j) =
                periodicHessianKernel(phase[i], phase[j], lengthScale, kernel);
    const Eigen::MatrixXd posterior =
        prior - allToSelected * factor.solve(allToSelected.transpose());
    const Eigen::MatrixXd posteriorSymmetric =
        (.5 * posterior + .5 * posterior.transpose()).eval();
    // A separable output covariance retains correlations between symmetric
    // Hessian components when contracting the linearized log-rate gradient.
    Eigen::MatrixXd influences(n, symmetricComponents);
    Eigen::Index component = 0;
    for (Eigen::Index a = 0; a < d; ++a)
        for (Eigen::Index b = a; b < d; ++b) {
            for (std::size_t j = 0; j < n; ++j)
                influences(static_cast<Eigen::Index>(j), component) =
                    a == b
                        ? logRateGradients[j](a, b)
                        : logRateGradients[j](a, b) + logRateGradients[j](b, a);
            ++component;
        }
    const Eigen::MatrixXd posteriorInfluences = posteriorSymmetric * influences;
    const Eigen::MatrixXd influenceCovariance =
        influences.transpose() * posteriorInfluences;
    const double posteriorLogRateVariance = std::max(
        0., (componentCovariance.array() * influenceCovariance.array()).sum());
    if (posteriorLogRateVarianceOut)
        *posteriorLogRateVarianceOut = posteriorLogRateVariance;
    std::vector<bool> used(n, false);
    for (const auto i: selected)
        used.at(i) = true;
    std::vector<std::size_t> ordered = selected;
    std::sort(
        ordered.begin(), ordered.end(),
        [&](std::size_t a, std::size_t b) { return phase[a] < phase[b]; });
    double largestGap = 0.;
    for (std::size_t i = 0; i < m; ++i) {
        const double next =
            i + 1 < m ? phase[ordered[i + 1]] : phase[ordered.front()] + 1.0;
        largestGap = std::max(largestGap, next - phase[ordered[i]]);
    }
    const bool enforceCoverage =
        maximumArcGap > 0 && largestGap > maximumArcGap;
    std::vector<bool> coverageAllowed(n, !enforceCoverage);
    if (enforceCoverage) {
        for (std::size_t i = 0; i < m; ++i) {
            const double left = phase[ordered[i]];
            const double right = i + 1 < m ? phase[ordered[i + 1]]
                                           : phase[ordered.front()] + 1.0;
            if (right - left < largestGap - 1e-12) continue;
            double nearestMidpoint = std::numeric_limits<double>::infinity();
            std::vector<std::pair<std::size_t, double>> candidates;
            for (std::size_t candidate = 0; candidate < n; ++candidate) {
                if (used[candidate]) continue;
                double point = phase[candidate];
                if (i + 1 == m && point < left) point += 1.0;
                if (point > left && point < right) {
                    const double distance =
                        std::abs(point - .5 * (left + right)) / (right - left);
                    candidates.push_back({candidate, distance});
                    nearestMidpoint = std::min(nearestMidpoint, distance);
                }
            }
            for (const auto& [candidate, distance]: candidates)
                if (distance <= nearestMidpoint + 1e-12)
                    coverageAllowed[candidate] = true;
        }
        if (std::none_of(coverageAllowed.begin(), coverageAllowed.end(),
                         [](bool allowed) { return allowed; }))
            std::fill(coverageAllowed.begin(), coverageAllowed.end(), true);
    }
    std::size_t best = n;
    double bestScore = -1;
    for (std::size_t candidate = 0; candidate < n; ++candidate) {
        if (used[candidate] || !coverageAllowed[candidate]) continue;
        const double variance =
            std::max(0.0, posteriorSymmetric(candidate, candidate));
        const Eigen::VectorXd response =
            posteriorInfluences.row(static_cast<Eigen::Index>(candidate))
                .transpose();
        const double score = response.dot(componentCovariance * response) /
                             std::max(variance + diagonalNoise,
                                      std::numeric_limits<double>::min());
        if (score > bestScore) {
            bestScore = score;
            best = candidate;
        }
    }
    if (best == n)
        throw std::runtime_error("No unmeasured periodic Hessian site remains");
    if (maximumVarianceReductionOut) *maximumVarianceReductionOut = bestScore;
    return best;
}

inline PeriodicHessianResidualFit fitPeriodicHessianResiduals(
    const std::vector<PathHessianVector>& path, const PathHessianVector& masses,
    const std::vector<PathHessianMatrix>& nativeHessians,
    const std::vector<PathHessianMatrix>& gpHessians,
    std::size_t maximumTrainingSites, double diagonalNoise = 1e-8,
    const std::vector<std::size_t>& requestedTrainingIndices = {},
    PeriodicHessianKernel covariance =
        PeriodicHessianKernel::SquaredExponential)
{
    const std::size_t n = path.size();
    const Eigen::Index d = masses.size();
    if (n < 2 || n != nativeHessians.size() || n != gpHessians.size() ||
        d == 0 || maximumTrainingSites < 2 || !(diagonalNoise > 0) ||
        !std::isfinite(diagonalNoise) || !masses.allFinite() ||
        (masses.array() <= 0).any())
        throw std::invalid_argument(
            "Periodic Hessian regression requires matching paths, Hessians, "
            "and positive masses");
    for (std::size_t i = 0; i < n; ++i)
        if (path[i].size() != d || !path[i].allFinite() ||
            nativeHessians[i].rows() != d || nativeHessians[i].cols() != d ||
            !nativeHessians[i].allFinite() || gpHessians[i].rows() != d ||
            gpHessians[i].cols() != d || !gpHessians[i].allFinite())
            throw std::invalid_argument(
                "Periodic Hessian regression received inconsistent coordinates "
                "or matrices");

    const std::vector<double> phase = periodicMassArclengthPhase(path, masses);

    const std::size_t count = std::min(maximumTrainingSites, n);
    std::vector<std::size_t> anchors;
    anchors.reserve(count);
    if (!requestedTrainingIndices.empty()) {
        if (requestedTrainingIndices.size() > count)
            throw std::invalid_argument(
                "Requested Hessian sites exceed the training budget");
        anchors = requestedTrainingIndices;
        std::sort(anchors.begin(), anchors.end());
        if (std::adjacent_find(anchors.begin(), anchors.end()) !=
                anchors.end() ||
            anchors.back() >= n)
            throw std::invalid_argument(
                "Requested Hessian sites must be distinct valid ring indices");
    } else {
        for (std::size_t k = 0; k < count; ++k) {
            const double target = double(k) / double(count);
            std::size_t best = 0;
            double distance = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < n; ++i) {
                double delta = std::abs(phase[i] - target);
                delta = std::min(delta, 1.0 - delta);
                if (delta < distance &&
                    std::find(anchors.begin(), anchors.end(), i) ==
                        anchors.end()) {
                    best = i;
                    distance = delta;
                }
            }
            if (!anchors.empty() && distance >= 1.0)
                throw std::runtime_error(
                    "Could not select distinct periodic Hessian sites");
            anchors.push_back(best);
        }
    }
    if (anchors.size() < 2)
        throw std::invalid_argument(
            "Periodic Hessian regression requires at least two labels");

    const Eigen::Index m = static_cast<Eigen::Index>(anchors.size()),
                       outputs = d * d;
    Eigen::MatrixXd residuals(m, outputs), reference(m, outputs);
    for (Eigen::Index row = 0; row < m; ++row) {
        const auto i = anchors[static_cast<std::size_t>(row)];
        const PathHessianMatrix residual =
            .5 * ((nativeHessians[i] - gpHessians[i]) +
                  (nativeHessians[i] - gpHessians[i]).transpose());
        residuals.row(row) =
            Eigen::Map<const Eigen::RowVectorXd>(residual.data(), outputs);
        reference.row(row) = Eigen::Map<const Eigen::RowVectorXd>(
            nativeHessians[i].data(), outputs);
    }
    const auto kernel = [covariance](double a, double b, double length) {
        return periodicHessianKernel(a, b, length, covariance);
    };
    constexpr double candidates[] = {.04, .055, .075, .10, .14,
                                     .20, .28,  .40,  .58};
    double bestScore = std::numeric_limits<double>::infinity(),
           bestLength = candidates[0];
    Eigen::MatrixXd bestAlpha;
    for (const double length: candidates) {
        Eigen::MatrixXd covariance(m, m);
        for (Eigen::Index i = 0; i < m; ++i)
            for (Eigen::Index j = 0; j < m; ++j)
                covariance(i, j) =
                    kernel(phase[anchors[static_cast<std::size_t>(i)]],
                           phase[anchors[static_cast<std::size_t>(j)]], length);
        covariance.diagonal().array() += diagonalNoise;
        Eigen::LLT<Eigen::MatrixXd> factor(covariance);
        if (factor.info() != Eigen::Success) continue;
        const Eigen::MatrixXd alpha = factor.solve(residuals);
        const Eigen::MatrixXd inverse =
            factor.solve(Eigen::MatrixXd::Identity(m, m));
        if (factor.info() != Eigen::Success || !alpha.allFinite() ||
            !inverse.allFinite())
            continue;
        double score = 0.;
        for (Eigen::Index i = 0; i < m; ++i) {
            if (!(inverse(i, i) > 0))
                throw std::runtime_error(
                    "Periodic Hessian regression covariance has a nonpositive "
                    "inverse diagonal");
            score += (alpha.row(i) / inverse(i, i)).squaredNorm();
        }
        if (score < bestScore) {
            bestScore = score;
            bestLength = length;
            bestAlpha = alpha;
        }
    }
    if (bestAlpha.rows() != m)
        throw std::runtime_error(
            "No positive-definite periodic Hessian regression kernel was "
            "found");
    double referenceNorm = reference.squaredNorm();
    const double loo =
        std::sqrt(bestScore /
                  std::max(referenceNorm, std::numeric_limits<double>::min()));
    PeriodicHessianResidualFit fit;
    fit.trainingIndices = anchors;
    fit.lengthScale = bestLength;
    fit.leaveOneOutRelativeRms = loo;
    fit.prediction.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        Eigen::RowVectorXd weights(m);
        for (Eigen::Index j = 0; j < m; ++j)
            weights[j] =
                kernel(phase[i], phase[anchors[static_cast<std::size_t>(j)]],
                       bestLength);
        const Eigen::RowVectorXd correction = weights * bestAlpha;
        PathHessianMatrix matrix = gpHessians[i];
        Eigen::Map<Eigen::RowVectorXd> flattened(matrix.data(), outputs);
        flattened += correction;
        fit.prediction.push_back(.5 * (matrix + matrix.transpose()));
    }
    return fit;
}
}  // namespace gpr::quantum::bench
