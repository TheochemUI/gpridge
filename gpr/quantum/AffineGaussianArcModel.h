// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "AffineGaussianJet.h"
#include "PotentialPath.h"

namespace gpr::quantum {
struct AffineGaussianArcOptions {
    enum class ArchiveSelection { Nearest, BalancedBand };
    double signalVariance{1.};
    double energyNoiseVariance{1e-12}, gradientNoiseVariance{1e-12};
    double initialLength{}, minimumLength{}, maximumLength{};
    double logLengthTolerance{1e-5};
    std::size_t maximumFitEvaluations{20};
    ArchiveSelection archiveSelection{ArchiveSelection::Nearest};
};

// Coordinates belong to one unwrapped physical chart supplied by the geometry
// layer. The quadratic mean is deterministic; this GP supplies search
// proposals. Physical rate curvature is assessed independently of the fitted
// posterior.
class AffineGaussianArcModel {
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    MassMetric metric_;
    M well_;
    AffineGaussianArcOptions options_;
    std::vector<V> points_;
    std::vector<PotentialEvaluation> values_;
    std::vector<std::size_t> fittedOwners_;
    std::unique_ptr<AffineGaussianJet> posterior_;
    std::size_t fittedSites_{}, fitEvaluations_{};
    Eigen::Index fittedSpan_{}, fittedTangent_{}, fittedNormal_{};
    double fittedLength_{};
    bool converged_{};
    static void require(bool yes, const char* message)
    {
        if (!yes) throw std::invalid_argument(message);
    }
    Eigen::Index find(const V& q) const
    {
        const V physical = metric_.physical(q);
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const V candidate = metric_.physical(points_[i]);
            const double scale = std::max({1., physical.cwiseAbs().maxCoeff(),
                                           candidate.cwiseAbs().maxCoeff()});
            if ((physical - candidate).cwiseAbs().maxCoeff() <=
                128 * std::numeric_limits<double>::epsilon() * scale)
                return i;
        }
        return -1;
    }
    void fit(const std::vector<std::size_t>& selected)
    {
        require(!selected.empty(),
                "At least one native Gaussian observation required");
        posterior_.reset();
        fittedOwners_.clear();
        fittedSites_ = 0;
        fittedSpan_ = fittedTangent_ = fittedNormal_ = 0;
        const auto n = selected.size();
        const auto d = metric_.dimension();
        M x(n, d), g(n, d);
        V e(n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto owner = selected[i];
            const V background = well_ * points_[owner];
            x.row(i) = metric_.physical(points_[owner]).transpose();
            e[i] = values_[owner].energy - .5 * points_[owner].dot(background);
            g.row(i) = ((values_[owner].gradient - background).array() *
                        metric_.roots().array())
                           .matrix()
                           .transpose();
        }
        std::vector<double> distances;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < i; ++j) {
                const double distance = (x.row(i) - x.row(j)).norm();
                if (distance > 0) distances.push_back(distance);
            }
        double pivot = options_.initialLength;
        if (!(pivot > 0)) {
            if (distances.empty())
                pivot = 1.;
            else {
                const auto mid = distances.begin() + distances.size() / 2;
                std::nth_element(distances.begin(), mid, distances.end());
                pivot = *mid;
            }
        }
        const double lower =
            options_.minimumLength > 0 ? options_.minimumLength : pivot / 16;
        const double upper =
            options_.maximumLength > 0 ? options_.maximumLength : pivot * 16;
        require(lower > 0 && upper >= lower && std::isfinite(upper),
                "Finite ordered Gaussian length bounds required");
        const double lo = std::log(lower), hi = std::log(upper);
        fitEvaluations_ = 0;
        converged_ = false;
        std::unique_ptr<AffineGaussianJet> best;
        double score = std::numeric_limits<double>::infinity(), bestLog = 0;
        std::vector<std::pair<double, double>> evaluated;
        auto available = [&] {
            return !options_.maximumFitEvaluations ||
                   fitEvaluations_ < options_.maximumFitEvaluations;
        };
        auto evaluate = [&](double t) {
            ++fitEvaluations_;
            double value = std::numeric_limits<double>::infinity();
            try {
                auto candidate = std::make_unique<AffineGaussianJet>(
                    x, e, g, std::exp(t), options_.signalVariance,
                    options_.energyNoiseVariance,
                    options_.gradientNoiseVariance);
                value = candidate->negativeLogLikelihood();
                if (value < score) {
                    score = value;
                    bestLog = t;
                    best = std::move(candidate);
                }
            } catch (const std::runtime_error&) {
            }
            evaluated.emplace_back(t, value);
            return value;
        };
        evaluate(std::clamp(
            fittedLength_ > 0 ? std::log(fittedLength_) : std::log(pivot), lo,
            hi));
        if (upper > lower) {
            for (unsigned j = 0; j < 9 && available(); ++j) {
                const double t = lo + (hi - lo) * j / 8.;
                if (std::none_of(evaluated.begin(), evaluated.end(),
                                 [&](const auto& v) { return v.first == t; }))
                    evaluate(t);
            }
            if (best && available()) {
                std::sort(evaluated.begin(), evaluated.end());
                double left = lo, right = hi;
                for (const auto& sample: evaluated) {
                    if (sample.first < bestLog) left = sample.first;
                    if (sample.first > bestLog) {
                        right = sample.first;
                        break;
                    }
                }
                constexpr double fraction = .3819660112501051518;
                while (available() &&
                       right - left > options_.logLengthTolerance) {
                    const double t =
                        bestLog - left > right - bestLog
                            ? bestLog - fraction * (bestLog - left)
                            : bestLog + fraction * (right - bestLog);
                    const double previous = bestLog;
                    const double value = evaluate(t);
                    if (bestLog != previous) {
                        if (t < previous)
                            right = previous;
                        else
                            left = previous;
                    } else if (t < previous)
                        left = t;
                    else
                        right = t;
                    if (!std::isfinite(value) && left == right) break;
                }
                converged_ = right - left <= options_.logLengthTolerance;
            }
        } else
            converged_ = true;
        require(
            bool(best),
            "No positive Gaussian covariance exists within the length bounds");
        fittedSpan_ = best->spanDimension();
        fittedTangent_ = best->tangentFactorDimension();
        fittedNormal_ = best->normalFactorDimension();
        posterior_ = std::move(best);
        fittedSites_ = n;
        fittedOwners_ = selected;
        fittedLength_ = std::exp(bestLog);
    }

public:
    struct PointVariance {
        double energy{}, massGradientTrace{}, cartesianGradientTrace{};
    };
    AffineGaussianArcModel(MassMetric metric, M well,
                           AffineGaussianArcOptions options = {})
        : metric_(std::move(metric)), well_(std::move(well)), options_(options)
    {
        require(well_.rows() == metric_.dimension() &&
                    well_.cols() == metric_.dimension() && well_.allFinite() &&
                    (well_ - well_.transpose()).norm() <=
                        1e-12 * std::max(1., well_.norm()),
                "Finite symmetric Gaussian background curvature required");
        require(
            options_.signalVariance > 0 && options_.energyNoiseVariance > 0 &&
                options_.gradientNoiseVariance > 0 &&
                options_.logLengthTolerance > 0 &&
                std::isfinite(options_.signalVariance) &&
                std::isfinite(options_.energyNoiseVariance) &&
                std::isfinite(options_.gradientNoiseVariance) &&
                std::isfinite(options_.logLengthTolerance) &&
                options_.initialLength >= 0 &&
                std::isfinite(options_.initialLength) &&
                options_.minimumLength >= 0 &&
                std::isfinite(options_.minimumLength) &&
                options_.maximumLength >= 0 &&
                std::isfinite(options_.maximumLength),
            "Positive Gaussian prior and finite observation controls required");
    }
    std::size_t addObservations(const std::vector<V>& q,
                                const std::vector<PotentialEvaluation>& values)
    {
        require(q.size() == values.size(),
                "Matching native energy-gradient observations required");
        std::size_t added = 0;
        for (std::size_t i = 0; i < q.size(); ++i) {
            require(q[i].size() == metric_.dimension() && q[i].allFinite() &&
                        values[i].gradient.size() == metric_.dimension() &&
                        values[i].gradient.allFinite() &&
                        std::isfinite(values[i].energy),
                    "Finite native observations in the supplied mass metric "
                    "required");
            if (find(q[i]) >= 0) continue;
            points_.push_back(q[i]);
            values_.push_back(values[i]);
            ++added;
        }
        if (added) posterior_.reset();
        return added;
    }
    void refitLocal(const std::vector<V>& q,
                    const std::vector<PotentialEvaluation>& values,
                    std::size_t maximumSites)
    {
        require(!q.empty() && maximumSites > 0,
                "Positive native Gaussian training budget required");
        addObservations(q, values);
        std::vector<std::size_t> selected;
        std::vector<bool> required(points_.size(), false);
        for (const auto& point: q) {
            const auto index = find(point);
            require(index >= 0, "Requested native observation is absent");
            if (!required[index]) {
                required[index] = true;
                selected.push_back(index);
            }
        }
        require(selected.size() <= maximumSites,
                "Training budget cannot exclude a requested native site");
        if (options_.archiveSelection ==
            AffineGaussianArcOptions::ArchiveSelection::Nearest) {
            std::vector<std::pair<double, std::size_t>> candidates;
            for (std::size_t i = 0; i < points_.size(); ++i)
                if (!required[i]) {
                    double distance = std::numeric_limits<double>::infinity();
                    for (const auto& point: q)
                        distance = std::min(distance,
                                            (point - points_[i]).squaredNorm());
                    candidates.emplace_back(distance, i);
                }
            std::stable_sort(candidates.begin(), candidates.end());
            for (const auto& candidate: candidates) {
                if (selected.size() == maximumSites) break;
                selected.push_back(candidate.second);
            }
            fit(selected);
            return;
        }
        // Each distinct current site receives one archived neighbour per
        // round, so density at one endpoint cannot consume the band budget.
        using Candidate = std::pair<double, std::size_t>;
        std::vector<std::vector<Candidate>> neighbours(selected.size());
        for (std::size_t anchor = 0; anchor < selected.size(); ++anchor) {
            auto& candidates = neighbours[anchor];
            for (std::size_t i = 0; i < points_.size(); ++i)
                if (!required[i])
                    candidates.emplace_back(
                        (points_[selected[anchor]] - points_[i]).squaredNorm(),
                        i);
            std::stable_sort(candidates.begin(), candidates.end());
        }
        std::vector<std::size_t> cursor(neighbours.size(), 0);
        while (selected.size() < maximumSites &&
               selected.size() < points_.size()) {
            const auto previous = selected.size();
            for (std::size_t anchor = 0; anchor < neighbours.size(); ++anchor) {
                auto& next = cursor[anchor];
                const auto& candidates = neighbours[anchor];
                while (next < candidates.size() &&
                       required[candidates[next].second])
                    ++next;
                if (next == candidates.size()) continue;
                const auto owner = candidates[next++].second;
                required[owner] = true;
                selected.push_back(owner);
                if (selected.size() == maximumSites) break;
            }
            if (selected.size() == previous) break;
        }
        fit(selected);
    }
    void refit(const std::vector<V>& q,
               const std::vector<PotentialEvaluation>& values)
    {
        addObservations(q, values);
        std::vector<std::size_t> all(points_.size());
        std::iota(all.begin(), all.end(), 0);
        fit(all);
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q) const
    {
        require(
            bool(posterior_),
            "Native Gaussian observations require fitting before prediction");
        std::vector<PotentialEvaluation> result;
        for (const auto& point: q) {
            const auto predicted =
                posterior_->predict(metric_.physical(point), false);
            result.push_back(
                {predicted.energy + .5 * point.dot(well_ * point),
                 metric_.gradient(predicted.gradient) + well_ * point});
        }
        return result;
    }
    std::function<bool(const V&, V&)> prepareHessian(const V& point) const
    {
        require(bool(posterior_),
                "A fitted Gaussian posterior is required for search curvature");
        const auto predicted =
            posterior_->predict(metric_.physical(point), false);
        const M curvature = well_ + metric_.hessian(predicted.hessian);
        return [curvature](const V& direction, V& result) {
            if (direction.size() != curvature.cols()) return false;
            result = curvature * direction;
            return result.allFinite();
        };
    }
    std::vector<PointVariance> posteriorPointVariance(
        const std::vector<V>& q) const
    {
        require(bool(posterior_),
                "A fitted Gaussian posterior is required for uncertainty");
        std::vector<PointVariance> result;
        for (const auto& point: q) {
            const auto predicted = posterior_->predict(metric_.physical(point));
            const double lengthSquared = fittedLength_ * fittedLength_;
            require(fittedLength_ > 0. && std::isfinite(fittedLength_) &&
                        lengthSquared > 0.,
                    "Gaussian length underflows the posterior variance scale");
            const double scale = std::isfinite(lengthSquared)
                                     ? options_.signalVariance / lengthSquared
                                     : 0.;
            require(std::isfinite(scale),
                    "Gaussian length underflows the posterior variance scale");
            require(predicted.energyVariance >=
                            -1e-12 * std::max(1., options_.signalVariance) &&
                        predicted.gradientVariance.minCoeff() >=
                            -1e-12 * std::max(1., scale),
                    "Gaussian posterior variance is negative");
            const V diagonal = predicted.gradientVariance.cwiseMax(0.);
            result.push_back(
                {std::max(0., predicted.energyVariance),
                 (diagonal.array() / metric_.roots().array().square()).sum(),
                 diagonal.sum()});
        }
        return result;
    }
    std::size_t observations() const
    {
        return points_.size();
    }
    std::size_t fittedObservations() const
    {
        return fittedSites_;
    }
    const std::vector<std::size_t>& fittedArchiveIndices() const noexcept
    {
        return fittedOwners_;
    }
    std::size_t fitEvaluations() const
    {
        return fitEvaluations_;
    }
    bool hyperparametersConverged() const
    {
        return converged_;
    }
    double fittedLength() const
    {
        return fittedLength_;
    }
    Eigen::Index spanDimension() const
    {
        return fittedSpan_;
    }
    Eigen::Index tangentFactorDimension() const
    {
        return fittedTangent_;
    }
    Eigen::Index normalFactorDimension() const
    {
        return fittedNormal_;
    }
};
}  // namespace gpr::quantum
