// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <limits>
#include <map>
#include <sstream>
#include <utility>

#include "LineIntegralNEB.h"
#include "LineIntegralString.h"
#include "gpr/auxiliary/MinImage.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/neb/NEBPath.h"

namespace gpr::quantum {
// The molecular GP is the joint energy/gradient model used by GPNEB. Its
// inverse-distance descriptor and periodic cell belong to AtomsConfiguration.
class LineIntegralGPModel {
public:
    struct PointVariance {
        double energy{}, massGradientTrace{}, cartesianGradientTrace{};
    };
    LineIntegralGPModel(const InputParameters& parameters,
                        AtomsConfiguration configuration, MassMetric metric,
                        bool pairLocalDirectional = true, bool useHssvd = true)
        : configuration_(std::move(configuration)),
          metric_(std::move(metric)),
          box_(configuration_.cell)
    {
        gp_.initialize(parameters, configuration_);
        gp_.setHssvdBackend(useHssvd);
        gp_.setPairLocalDirectionalTiles(pairLocalDirectional);
        observationChartRadius_ =
            .25 * geometry::uniqueImageRadius(configuration_.cell);
    }
    // A closed native return belongs to the model independently of acceptance.
    std::vector<PotentialEvaluation> observeNativeBatch(
        const std::vector<Eigen::VectorXd>& q,
        const LineIntegralNEBBatch& native)
    {
        if (!native)
            throw std::invalid_argument("Native batch callback required");
        auto values = native(q);
        addObservations(q, values);
        return values;
    }
    // Loading owned native observations does not optimize hyperparameters.
    // A changed data set must be fitted before any prediction is consumed.
    std::size_t addObservations(const std::vector<Eigen::VectorXd>& q,
                                const std::vector<PotentialEvaluation>& values)
    {
        if (q.size() != values.size())
            throw std::invalid_argument(
                "Matching native GP observations required");
        const auto before = archive_.R.rows();
        for (std::size_t j = 0; j < q.size(); ++j)
            if (q[j].size() != metric_.dimension() || !q[j].allFinite() ||
                values[j].gradient.size() != metric_.dimension() ||
                !values[j].gradient.allFinite() ||
                !std::isfinite(values[j].energy))
                throw std::invalid_argument(
                    "Finite matching native GP observations required");
        std::vector<Eigen::VectorXd> pending;
        std::vector<std::size_t> source;
        const double savedScale = observationScale_;
        const Eigen::VectorXd savedAnchor = observationAnchor_;
        const std::size_t savedOutside = outsideObservationChart_.size();
        std::vector<std::multimap<double, Eigen::Index>::iterator> inserted;
        bool committed = false;
        try {
            for (std::size_t j = 0; j < q.size(); ++j) {
                const Eigen::VectorXd x = metric_.physical(q[j]);
                if (!x.allFinite())
                    throw std::invalid_argument(
                        "Finite physical native GP coordinates required");
                if (findPhysicalObservation(x, &pending) >= 0) continue;
                if (before == 0 && pending.empty()) observationAnchor_ = x;
                const auto row =
                    before + static_cast<Eigen::Index>(pending.size());
                pending.push_back(x);
                source.push_back(j);
                observationScale_ =
                    std::max(observationScale_, x.cwiseAbs().maxCoeff());
                if (inObservationChart(x))
                    inserted.push_back(
                        observationCoordinates_.emplace(x[0], row));
                else
                    outsideObservationChart_.push_back(row);
            }
            if (!pending.empty()) {
                Observation added;
                added.R.resize(pending.size(), metric_.dimension());
                added.G.resize(pending.size(), metric_.dimension());
                added.E.resize(pending.size(), 1);
                for (std::size_t row = 0; row < pending.size(); ++row) {
                    added.R.row(row) = pending[row].transpose();
                    added.G.row(row) = (metric_.roots().array() *
                                        values[source[row]].gradient.array())
                                           .matrix()
                                           .transpose();
                    added.E(row, 0) = values[source[row]].energy;
                }
                fitted_ = false;
                if (before == 0)
                    archive_ = std::move(added);
                else
                    archive_.append(added);
                committed = true;
            }
        } catch (...) {
            if (!committed) {
                for (auto it = inserted.rbegin(); it != inserted.rend(); ++it)
                    observationCoordinates_.erase(*it);
                outsideObservationChart_.resize(savedOutside);
                observationScale_ = savedScale;
                observationAnchor_ = savedAnchor;
            }
            throw;
        }
        return static_cast<std::size_t>(archive_.R.rows() - before);
    }
    void refit(const std::vector<Eigen::VectorXd>& q,
               const std::vector<PotentialEvaluation>& values)
    {
        addObservations(q, values);
        observations_ = archive_;
        fit();
    }
    // Native ownership spans the archive. A bounded posterior retains every
    // requested site and fills its remaining rows by mass-metric proximity.
    void refitLocal(const std::vector<Eigen::VectorXd>& q,
                    const std::vector<PotentialEvaluation>& values,
                    std::size_t maximumSites)
    {
        if (q.empty() || maximumSites == 0)
            throw std::invalid_argument(
                "Local GP fitting requires sites and a positive budget");
        addObservations(q, values);
        std::vector<Eigen::VectorXd> physical;
        for (const auto& point: q)
            physical.push_back(metric_.physical(point));
        std::vector<Eigen::Index> selected;
        std::vector<bool> required(archive_.R.rows(), false);
        for (const auto& point: physical) {
            const auto row = findPhysicalObservation(point);
            if (row >= 0 && !required[row]) {
                selected.push_back(row);
                required[row] = true;
            }
        }
        if (selected.size() > maximumSites)
            throw std::invalid_argument(
                "Local GP budget cannot exclude a requested native site");
        std::vector<std::pair<double, Eigen::Index>> candidates;
        for (Eigen::Index row = 0; row < archive_.R.rows(); ++row)
            if (!required[row]) {
                double distance = std::numeric_limits<double>::infinity();
                const Eigen::VectorXd site = archive_.R.row(row).transpose();
                for (const auto& point: physical) {
                    const auto delta = geometry::flatMinimumImageDisplacement(
                        &box_, site, point);
                    distance = std::min(
                        distance, (delta.array() * metric_.roots().array())
                                      .matrix()
                                      .squaredNorm());
                }
                candidates.emplace_back(distance, row);
            }
        std::stable_sort(
            candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& candidate: candidates) {
            if (selected.size() == maximumSites) break;
            selected.push_back(candidate.second);
        }
        observations_.R.resize(selected.size(), archive_.R.cols());
        observations_.G.resize(selected.size(), archive_.G.cols());
        observations_.E.resize(selected.size(), archive_.E.cols());
        for (std::size_t row = 0; row < selected.size(); ++row) {
            observations_.R.row(row) = archive_.R.row(selected[row]);
            observations_.G.row(row) = archive_.G.row(selected[row]);
            observations_.E.row(row) = archive_.E.row(selected[row]);
        }
        fit();
    }
    // Fit a posterior around unevaluated band coordinates while requiring only
    // selected archive owners. No predicted value can enter the native archive.
    void refitArchivedLocal(const std::vector<Eigen::VectorXd>& targets,
                            const std::vector<Eigen::VectorXd>& required,
                            std::size_t maximumSites)
    {
        if (targets.empty() || maximumSites == 0 || archive_.R.rows() == 0)
            throw std::invalid_argument(
                "Archived local GP fitting requires a native archive and "
                "positive budget");
        std::vector<Eigen::VectorXd> physicalTargets;
        for (const auto& point: targets) {
            if (point.size() != metric_.dimension() || !point.allFinite())
                throw std::invalid_argument(
                    "Finite mass-coordinate GP targets required");
            physicalTargets.push_back(metric_.physical(point));
        }
        std::vector<Eigen::Index> selected;
        std::vector<bool> included(archive_.R.rows(), false);
        for (const auto& point: required) {
            if (point.size() != metric_.dimension() || !point.allFinite())
                throw std::invalid_argument(
                    "Finite required native GP archive sites required");
            const auto row = findPhysicalObservation(metric_.physical(point));
            if (row < 0)
                throw std::invalid_argument(
                    "Required GP site has no native observation owner");
            if (!included[row]) {
                selected.push_back(row);
                included[row] = true;
            }
        }
        if (selected.size() > maximumSites)
            throw std::invalid_argument(
                "Local GP budget cannot exclude a required native observation");
        std::vector<std::pair<double, Eigen::Index>> candidates;
        for (Eigen::Index row = 0; row < archive_.R.rows(); ++row)
            if (!included[row]) {
                const Eigen::VectorXd site = archive_.R.row(row).transpose();
                double distance = std::numeric_limits<double>::infinity();
                for (const auto& point: physicalTargets) {
                    const auto delta = geometry::flatMinimumImageDisplacement(
                        &box_, site, point);
                    distance = std::min(
                        distance, (delta.array() * metric_.roots().array())
                                      .matrix()
                                      .squaredNorm());
                }
                candidates.emplace_back(distance, row);
            }
        std::stable_sort(
            candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& candidate: candidates) {
            if (selected.size() == maximumSites) break;
            selected.push_back(candidate.second);
        }
        observations_.R.resize(selected.size(), archive_.R.cols());
        observations_.G.resize(selected.size(), archive_.G.cols());
        observations_.E.resize(selected.size(), archive_.E.cols());
        for (std::size_t row = 0; row < selected.size(); ++row) {
            observations_.R.row(row) = archive_.R.row(selected[row]);
            observations_.G.row(row) = archive_.G.row(selected[row]);
            observations_.E.row(row) = archive_.E.row(selected[row]);
        }
        fit();
    }
    // The fitted background is retained while an independent, anchored
    // correction learns appended native sites. Its bounded suffix prevents
    // the conditional factor from growing with the ownership archive.
    bool refitWithActiveResidual(const std::vector<Eigen::VectorXd>& q,
                                 const std::vector<PotentialEvaluation>& values,
                                 std::size_t maximumBackgroundSites,
                                 std::size_t maximumAddedSites)
    {
        if (q.empty() || maximumBackgroundSites == 0 || maximumAddedSites == 0)
            throw std::invalid_argument(
                "Active GP fitting requires sites and positive budgets");
        addObservations(q, values);
        auto candidate = observations_;
        if (backgroundRows_ > 0 && static_cast<std::size_t>(backgroundRows_) <=
                                       maximumBackgroundSites) {
            for (Eigen::Index row = consumedArchiveRows_;
                 row < archive_.R.rows(); ++row) {
                bool present = false;
                for (Eigen::Index existing = 0; existing < candidate.R.rows();
                     ++existing)
                    if (samePhysical(candidate.R.row(existing).transpose(),
                                     archive_.R.row(row).transpose())) {
                        present = true;
                        break;
                    }
                if (!present) {
                    Observation one;
                    one.R = archive_.R.middleRows(row, 1);
                    one.G = archive_.G.middleRows(row, 1);
                    one.E = archive_.E.middleRows(row, 1);
                    candidate.append(one);
                }
            }
            for (const auto& point: q) {
                const Eigen::VectorXd x = metric_.physical(point);
                bool present = false;
                for (Eigen::Index row = 0; row < candidate.R.rows(); ++row)
                    if (samePhysical(candidate.R.row(row).transpose(), x)) {
                        present = true;
                        break;
                    }
                if (present) continue;
                for (Eigen::Index row = 0; row < archive_.R.rows(); ++row)
                    if (samePhysical(archive_.R.row(row).transpose(), x)) {
                        Observation one;
                        one.R = archive_.R.middleRows(row, 1);
                        one.G = archive_.G.middleRows(row, 1);
                        one.E = archive_.E.middleRows(row, 1);
                        candidate.append(one);
                        break;
                    }
            }
            const auto added = candidate.R.rows() - backgroundRows_;
            if (added > 0 &&
                static_cast<std::size_t>(added) <= maximumAddedSites &&
                gp_.fitActivePosterior(
                    candidate, std::vector<bool>(configuration_.n_pt, true))) {
                observations_ = std::move(candidate);
                consumedArchiveRows_ = archive_.R.rows();
                fitted_ = true;
                return true;
            }
        }
        refitLocal(q, values, std::max(maximumBackgroundSites, q.size()));
        return false;
    }
    // Balanced neighbourhoods condition a fitted posterior with archived native
    // rows. The kernel and ownership archive remain fixed; each target receives
    // its nearest available site before another selection round begins.
    std::size_t conditionArchivedAround(
        const std::vector<Eigen::VectorXd>& targets,
        std::size_t maximumAddedSites)
    {
        if (!fitted_)
            throw std::logic_error(
                "Fit a native background before archive conditioning");
        if (targets.empty())
            throw std::invalid_argument(
                "Nonempty archive conditioning targets required");
        std::vector<Eigen::VectorXd> physical;
        for (const auto& target: targets) {
            if (target.size() != metric_.dimension() || !target.allFinite())
                throw std::invalid_argument(
                    "Finite matching archive targets required");
            physical.push_back(metric_.physical(target));
            if (!physical.back().allFinite())
                throw std::overflow_error(
                    "Archive target exceeds physical coordinate range");
        }
        if (maximumAddedSites == 0) return 0;
        using Neighbour = std::pair<double, Eigen::Index>;
        std::vector<std::vector<Neighbour>> regions(targets.size());
        for (Eigen::Index row = 0; row < archive_.R.rows(); ++row) {
            const Eigen::VectorXd site = archive_.R.row(row).transpose();
            bool present = false;
            for (Eigen::Index fitted = 0; fitted < observations_.R.rows();
                 ++fitted)
                if (samePhysical(site,
                                 observations_.R.row(fitted).transpose())) {
                    present = true;
                    break;
                }
            if (present) continue;
            double nearest = std::numeric_limits<double>::infinity();
            std::size_t region = 0;
            for (std::size_t j = 0; j < physical.size(); ++j) {
                const auto delta = geometry::flatMinimumImageDisplacement(
                    &box_, site, physical[j]);
                const double distance =
                    (delta.array() * metric_.roots().array())
                        .matrix()
                        .squaredNorm();
                if (!std::isfinite(distance))
                    throw std::overflow_error(
                        "Archive neighbourhood distance exceeds range");
                if (distance < nearest) {
                    nearest = distance;
                    region = j;
                }
            }
            regions[region].emplace_back(nearest, row);
        }
        for (auto& region: regions)
            std::stable_sort(
                region.begin(), region.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<Eigen::Index> selected;
        std::vector<std::size_t> next(regions.size(), 0);
        bool added = true;
        while (selected.size() < maximumAddedSites && added) {
            added = false;
            for (std::size_t j = 0;
                 j < regions.size() && selected.size() < maximumAddedSites; ++j)
                if (next[j] < regions[j].size()) {
                    selected.push_back(regions[j][next[j]++].second);
                    added = true;
                }
        }
        if (selected.empty()) return 0;
        auto candidate = observations_;
        for (const auto row: selected) {
            Observation one;
            one.R = archive_.R.middleRows(row, 1);
            one.G = archive_.G.middleRows(row, 1);
            one.E = archive_.E.middleRows(row, 1);
            candidate.append(one);
        }
        fitted_ = false;
        if (!gp_.conditionActivePosterior(candidate)) {
            const Coord added = candidate.R.bottomRows(selected.size());
            Eigen::MatrixXd covariance;
            gp_.calculateObservationPosteriorCovariance(added, covariance,
                                                        false);
            covariance.diagonal() +=
                gp_.calculateObservationNoiseDiagonal(added);
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
                covariance, Eigen::EigenvaluesOnly);
            std::ostringstream error;
            error.precision(17);
            error << "Archived native Gaussian conditioning failed; channels="
                  << covariance.rows();
            if (spectrum.info() == Eigen::Success)
                error << "; minimum_eigenvalue="
                      << spectrum.eigenvalues().minCoeff()
                      << "; maximum_eigenvalue="
                      << spectrum.eigenvalues().maxCoeff();
            error << "; minimum_diagonal=" << covariance.diagonal().minCoeff()
                  << "; maximum_entry=" << covariance.cwiseAbs().maxCoeff();
            throw std::runtime_error(error.str());
        }
        observations_ = std::move(candidate);
        consumedArchiveRows_ = archive_.R.rows();
        fitted_ = true;
        return selected.size();
    }
    // Only the requested owned measurements condition the fitted background.
    // Kernel parameters and the physical output transform remain fixed.
    bool conditionNativeBatch(const std::vector<Eigen::VectorXd>& q,
                              const std::vector<PotentialEvaluation>& values)
    {
        if (!fitted_)
            throw std::logic_error(
                "Fit native observations before conditioning");
        auto candidate = observations_;
        addObservations(q, values);
        for (const auto& point: q) {
            const Eigen::VectorXd x = metric_.physical(point);
            bool present = false;
            for (Eigen::Index row = 0; row < candidate.R.rows(); ++row)
                if (samePhysical(candidate.R.row(row).transpose(), x)) {
                    present = true;
                    break;
                }
            if (present) continue;
            const auto row = findPhysicalObservation(x);
            if (row < 0)
                throw std::logic_error(
                    "Native measurement is absent from its archive");
            Observation one;
            one.R = archive_.R.middleRows(row, 1);
            one.G = archive_.G.middleRows(row, 1);
            one.E = archive_.E.middleRows(row, 1);
            candidate.append(one);
        }
        if (candidate.R.rows() == observations_.R.rows()) {
            fitted_ = true;
            return true;
        }
        fitted_ = false;
        if (!gp_.conditionActivePosterior(candidate)) return false;
        observations_ = std::move(candidate);
        consumedArchiveRows_ = archive_.R.rows();
        fitted_ = true;
        return true;
    }

    bool hasConditionedResidual() const noexcept
    {
        return fitted_ && gp_.hasActivePosterior();
    }

private:
    void fit()
    {
        if (observations_.R.rows() == 0)
            throw std::invalid_argument(
                "At least one native GP observation required");
        fitted_ = false;
        backgroundRows_ = 0;
        const bool cold = !gp_.hasBeenOptimized();
        gp_.setHyperparameters(observations_, configuration_, cold, cold, cold);
        gp_.optimize(observations_);
        if (!gp_.isDecomposedSuccessfully())
            throw std::runtime_error(
                "LI-NEB GP posterior factorization failed");
        fitted_ = true;
        backgroundRows_ = observations_.R.rows();
        consumedArchiveRows_ = archive_.R.rows();
        // A finite posterior supplies proposals. Hyperparameter stationarity is
        // a separate diagnostic; path acceptance uses native energies and
        // forces.
        if (gp_.failedOptim()) {
            std::vector<Eigen::VectorXd> training;
            for (Eigen::Index row = 0; row < observations_.R.rows(); ++row)
                training.push_back(
                    metric_.weighted(observations_.R.row(row).transpose()));
            (void)evaluate(training);
        }
    }

public:
    std::vector<PotentialEvaluation> evaluate(
        const std::vector<Eigen::VectorXd>& q)
    {
        if (!q.empty() && !fitted_)
            throw std::logic_error(
                "Native GP observations require fitting before prediction");
        std::vector<PotentialEvaluation> values;
        for (const auto& p: q) {
            if (p.size() != metric_.dimension() || !p.allFinite())
                throw std::invalid_argument(
                    "Finite mass-coordinate GP prediction sites required");
            Observation prediction;
            prediction.R.resize(1, p.size());
            prediction.R.row(0) = metric_.physical(p).transpose();
            gp_.calculatePotentialDispatched(prediction);
            if (prediction.E.rows() != 1 || prediction.E.cols() != 1 ||
                prediction.G.rows() != 1 || prediction.G.cols() != p.size())
                throw std::runtime_error("LI-NEB GP prediction shape mismatch");
            if (!std::isfinite(prediction.E(0, 0)))
                throw std::runtime_error(
                    "Nonfinite LI-NEB GP energy prediction");
            const Eigen::VectorXd gradient =
                metric_.gradient(prediction.G.row(0).transpose());
            if (gradient.size() != p.size() || !gradient.allFinite())
                throw std::runtime_error(
                    "Nonfinite LI-NEB GP gradient prediction");
            values.push_back({prediction.E(0, 0), gradient});
        }
        return values;
    }
    // Marginal physical-gradient uncertainties transformed to the mass metric.
    std::vector<PointVariance> posteriorPointVariance(
        const std::vector<Eigen::VectorXd>& q)
    {
        if (q.empty()) return {};
        if (!fitted_)
            throw std::logic_error(
                "Native GP observations require fitting before uncertainty "
                "prediction");
        std::vector<Observation> storage(q.size());
        std::vector<Observation*> queries;
        queries.reserve(q.size());
        for (std::size_t j = 0; j < q.size(); ++j) {
            if (q[j].size() != metric_.dimension() || !q[j].allFinite())
                throw std::invalid_argument(
                    "Finite mass-coordinate GP uncertainty sites required");
            auto& point = storage[j];
            point.R.resize(1, metric_.dimension());
            point.R.row(0) = metric_.physical(q[j]).transpose();
            point.E.resize(1, 1);
            point.E.setZero();
            point.G.resize(1, metric_.dimension());
            point.G.setZero();
            queries.push_back(&point);
        }
        gp_.calculateVarianceBatch(queries);
        std::vector<PointVariance> result(q.size());
        for (std::size_t j = 0; j < q.size(); ++j) {
            if (storage[j].E.rows() != 1 || storage[j].E.cols() != 1 ||
                storage[j].G.rows() != 1 ||
                storage[j].G.cols() != metric_.dimension() ||
                !storage[j].E.allFinite() || !storage[j].G.allFinite())
                throw std::runtime_error(
                    "GP gradient-variance shape or values are invalid");
            double massTrace = 0., cartesianTrace = 0.;
            for (Eigen::Index k = 0; k < metric_.dimension(); ++k) {
                const double variance = storage[j].G(0, k);
                if (variance < -1e-12 * std::max(1., std::abs(variance)))
                    throw std::runtime_error(
                        "GP reports a negative marginal gradient variance");
                const double nonnegative = std::max(0., variance);
                cartesianTrace += nonnegative;
                massTrace +=
                    nonnegative / (metric_.roots()[k] * metric_.roots()[k]);
            }
            result[j] = {std::max(0., storage[j].E(0, 0)), massTrace,
                         cartesianTrace};
        }
        return result;
    }
    // Joint latent energies precede one query block per mass-gradient
    // coordinate. Measurement noise uses the same mass transformation as latent
    // gradients.
    Eigen::VectorXd observationNoiseDiagonal(
        const std::vector<Eigen::VectorXd>& q) const
    {
        if (q.empty()) return Eigen::VectorXd(0);
        if (!fitted_)
            throw std::logic_error(
                "Fit native observations before noise prediction");
        const Eigen::Index dimension = metric_.dimension();
        const auto count = static_cast<Eigen::Index>(q.size());
        if (std::cmp_greater(q.size(),
                             static_cast<std::size_t>(
                                 std::numeric_limits<Eigen::Index>::max() /
                                 (dimension + 1))))
            throw std::invalid_argument("GP noise channel count is too large");
        Coord positions(count, dimension);
        for (Eigen::Index j = 0; j < count; ++j) {
            if (q[j].size() != dimension || !q[j].allFinite())
                throw std::invalid_argument(
                    "Finite matching measurement sites required");
            positions.row(j) = metric_.physical(q[j]).transpose();
        }
        Eigen::VectorXd noise =
            gp_.calculateObservationNoiseDiagonal(positions);
        if (noise.size() != count * (dimension + 1))
            throw std::runtime_error("GP noise channel count differs");
        for (Eigen::Index k = 0; k < dimension; ++k)
            noise.segment(count * (k + 1), count) /=
                metric_.roots()[k] * metric_.roots()[k];
        return noise;
    }

    Eigen::MatrixXd posteriorObservationCovariance(
        const std::vector<Eigen::VectorXd>& q)
    {
        if (q.empty()) return Eigen::MatrixXd(0, 0);
        if (!fitted_)
            throw std::logic_error(
                "Fit native observations before joint uncertainty prediction");
        const Eigen::Index dimension = metric_.dimension();
        const auto maximumCount = static_cast<std::size_t>(
            std::numeric_limits<Eigen::Index>::max() / (dimension + 1));
        if (std::cmp_greater(q.size(), maximumCount))
            throw std::invalid_argument("GP joint channel count is too large");
        const auto count = static_cast<Eigen::Index>(q.size());
        Coord positions(count, dimension);
        for (Eigen::Index j = 0; j < count; ++j) {
            if (q[j].size() != dimension || !q[j].allFinite())
                throw std::invalid_argument(
                    "Finite matching mass-coordinate uncertainty sites "
                    "required");
            positions.row(j) = metric_.physical(q[j]).transpose();
        }
        Eigen::MatrixXd covariance;
        gp_.calculateObservationPosteriorCovariance(positions, covariance,
                                                    false);
        const Eigen::Index channels = count * (dimension + 1);
        if (covariance.rows() != channels || covariance.cols() != channels ||
            !covariance.allFinite())
            throw std::runtime_error(
                "Joint GP covariance dimensions or values differ");
        Eigen::VectorXd scales = Eigen::VectorXd::Ones(channels);
        for (Eigen::Index k = 0; k < dimension; ++k)
            scales.segment(count * (k + 1), count)
                .setConstant(1 / metric_.roots()[k]);
        covariance =
            (scales.asDiagonal() * covariance * scales.asDiagonal()).eval();
        if (!covariance.allFinite())
            throw std::runtime_error(
                "Mass-coordinate GP covariance is nonfinite");
        return covariance;
    }

    // Joint latent GP uncertainty of a weighted energy sum in physical units.
    // Energy weights precede zero weights for every Cartesian gradient channel.
    double posteriorEnergyFunctionalVariance(
        const std::vector<Eigen::VectorXd>& q,
        const Eigen::VectorXd& energyWeights)
    {
        if (q.size() != static_cast<std::size_t>(energyWeights.size()) ||
            !energyWeights.allFinite())
            throw std::invalid_argument(
                "Finite matching GP energy-functional weights required");
        if (q.empty()) return 0.;
        if (!fitted_)
            throw std::logic_error(
                "Native GP observations require fitting before uncertainty "
                "prediction");
        const Eigen::Index dimension = metric_.dimension();
        if (q.size() >
            static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max() /
                                     (dimension + 1)))
            throw std::invalid_argument(
                "GP energy-functional channel count is too large");
        const auto count = static_cast<Eigen::Index>(q.size());
        Coord positions(count, dimension);
        for (Eigen::Index j = 0; j < count; ++j) {
            if (q[j].size() != dimension || !q[j].allFinite())
                throw std::invalid_argument(
                    "Finite mass-coordinate GP uncertainty sites required");
            positions.row(j) = metric_.physical(q[j]).transpose();
        }
        Eigen::VectorXd weights =
            Eigen::VectorXd::Zero(count * (dimension + 1));
        weights.head(count) = energyWeights;
        const double variance =
            gp_.calculateObservationFunctionalVariance(positions, weights);
        if (!std::isfinite(variance))
            throw std::runtime_error("Nonfinite GP energy-functional variance");
        return variance;
    }
    // H_q v = M^(-1/2) H_x M^(-1/2) v. The prepared physical
    // posterior includes its mean and residual; consume it before refitting.
    GaussianProcessRegression::MeanHessianAction prepareHessian(
        const Eigen::VectorXd& q)
    {
        if (!fitted_) return {};
        Coord position(1, q.size());
        position.row(0) = metric_.physical(q).transpose();
        auto physical = gp_.prepareMeanHessian(position);
        if (!physical) return {};
        const Eigen::VectorXd roots = metric_.roots();
        return [physical = std::move(physical), roots](
                   const Eigen::VectorXd& direction, Eigen::VectorXd& result) {
            if (direction.size() != roots.size() || !direction.allFinite())
                return false;
            const Eigen::VectorXd cartesian = direction.array() / roots.array();
            Eigen::VectorXd response;
            if (!physical(cartesian, response) ||
                response.size() != roots.size() || !response.allFinite())
                return false;
            result = response.array() / roots.array();
            return result.allFinite();
        };
    }
    bool hyperparametersConverged() const noexcept
    {
        return fitted_ && !gp_.failedOptim();
    }
    Eigen::Index observations() const
    {
        return archive_.R.rows();
    }
    std::size_t observationIdentityComparisons() const noexcept
    {
        return observationIdentityComparisons_;
    }
    Eigen::Index fittedObservations() const
    {
        return fitted_ ? observations_.R.rows() : 0;
    }
    bool hasFittedObservation(const Eigen::VectorXd& q) const
    {
        if (!fitted_) return false;
        const auto x = metric_.physical(q);
        for (Eigen::Index row = 0; row < observations_.R.rows(); ++row)
            if (samePhysical(observations_.R.row(row).transpose(), x))
                return true;
        return false;
    }
    std::size_t directionalPairTiles() const
    {
        return gp_.pair_local_directional_tiles_for_testing_;
    }
    // Validation points must be absent under the same periodic geometry rule
    // that selects the model's native observations.
    bool hasObservation(const Eigen::VectorXd& q) const
    {
        return hasPhysicalObservation(metric_.physical(q));
    }
    bool ownsNativeObservation(const Eigen::VectorXd& q) const
    {
        return hasObservation(q);
    }
    // Distance in the inverse-distance feature metric used by the fitted GP.
    double nearestNativeDistance(const Eigen::VectorXd& q) const
    {
        if (archive_.R.rows() == 0 || q.size() != metric_.dimension() ||
            !q.allFinite())
            return std::numeric_limits<double>::infinity();
        const Eigen::VectorXd point = metric_.physical(q);
        const auto& lengths =
            gp_.getSexpAtCovarianceFunction().getLengthScaleRef();
        if (lengths.size() == 0)
            throw std::runtime_error(
                "The fitted GP has no inverse-distance length scales");
        const Eigen::Index atoms = configuration_.atoms_mov.type.size();
        auto squaredFeatureDistance = [&](const Eigen::VectorXd& site) {
            double squared = 0.;
            if (atoms < 0 || site.size() < 3 * atoms ||
                point.size() < 3 * atoms)
                throw std::invalid_argument(
                    "GP trust metric dimension is not three coordinates per "
                    "atom");
            for (Eigen::Index i = 0; i < atoms; ++i)
                for (Eigen::Index j = i + 1; j < atoms; ++j) {
                    const auto pair = configuration_.pairtype(
                        configuration_.atoms_mov.type(0, i),
                        configuration_.atoms_mov.type(0, j));
                    if (pair < 0 ||
                        (lengths.size() != 1 && pair >= lengths.size()))
                        continue;
                    const double length =
                        lengths.size() == 1 ? lengths.data()[0] : lengths(pair);
                    const double left =
                        box_.displacement(site.segment<3>(3 * i),
                                          site.segment<3>(3 * j))
                            .norm();
                    const double right =
                        box_.displacement(point.segment<3>(3 * i),
                                          point.segment<3>(3 * j))
                            .norm();
                    if (!(length > 0.) || !std::isfinite(length) ||
                        !(left > 0.) || !(right > 0.))
                        throw std::domain_error(
                            "The GP trust metric requires finite nonzero pair "
                            "distances");
                    const double delta = (1. / left - 1. / right) / length;
                    squared += delta * delta;
                }
            return squared;
        };
        double squared = std::numeric_limits<double>::infinity();
        for (Eigen::Index row = 0; row < archive_.R.rows(); ++row)
            squared = std::min(squared, squaredFeatureDistance(
                                            archive_.R.row(row).transpose()));
        return std::sqrt(squared);
    }
    bool nativeObservation(const Eigen::VectorXd& q,
                           PotentialEvaluation& value) const
    {
        if (q.size() != metric_.dimension() || !q.allFinite())
            throw std::invalid_argument(
                "Finite mass-coordinate native observation required");
        const auto row = findPhysicalObservation(metric_.physical(q));
        if (row < 0) return false;
        value.energy = archive_.E(row, 0);
        value.gradient =
            (archive_.G.row(row).transpose().array() / metric_.roots().array())
                .matrix();
        return true;
    }

private:
    bool hasPhysicalObservation(const Eigen::VectorXd& x) const
    {
        return findPhysicalObservation(x) >= 0;
    }
    bool inObservationChart(const Eigen::VectorXd& x) const
    {
        if (!box_.periodic()) return true;
        if (!(observationChartRadius_ > 0.) ||
            !std::isfinite(observationChartRadius_))
            return false;
        if (observationAnchor_.size() != x.size()) return false;
        for (Eigen::Index atom = 0; atom + 2 < x.size(); atom += 3)
            if (!((x.segment<3>(atom) - observationAnchor_.segment<3>(atom))
                      .stableNorm() < observationChartRadius_))
                return false;
        return true;
    }
    // Each chart point lies within one quarter of minimage's unique-image
    // radius from the anchor, atom by atom. Two chart points therefore have
    // raw displacements strictly within half that radius: their minimum image
    // is Cartesian. One coordinate supplies a conservative search interval.
    // Outside points use exhaustive matching, including translated images.
    // samePhysical owns every identity decision and its original tolerance.
    Eigen::Index findPhysicalObservation(
        const Eigen::VectorXd& x,
        const std::vector<Eigen::VectorXd>* pending = nullptr) const
    {
        const auto count =
            archive_.R.rows() +
            static_cast<Eigen::Index>(pending ? pending->size() : 0);
        if (count == 0) return -1;
        Eigen::Index first = -1;
        auto consider = [&](Eigen::Index row) {
            if (first >= 0 && row >= first) return;
            if (row >= archive_.R.rows() &&
                (pending == nullptr || row - archive_.R.rows() < 0 ||
                 static_cast<std::size_t>(row - archive_.R.rows()) >=
                     pending->size()))
                throw std::logic_error(
                    "LI-NEB observation index is outside the archive");
            const Eigen::VectorXd point =
                row < archive_.R.rows()
                    ? Eigen::VectorXd(archive_.R.row(row).transpose())
                    : (*pending)[static_cast<std::size_t>(row -
                                                          archive_.R.rows())];
            ++observationIdentityComparisons_;
            if (samePhysical(point, x)) first = row;
        };
        if (!inObservationChart(x)) {
            for (Eigen::Index row = 0; row < count; ++row) {
                consider(row);
                if (first >= 0) break;
            }
            return first;
        }
        const double scale =
            std::max({1., observationScale_, x.cwiseAbs().maxCoeff()});
        const double eps = std::numeric_limits<double>::epsilon();
        const double tolerance = std::max(1e-12, 128 * eps * scale);
        const double width =
            std::nextafter(tolerance, std::numeric_limits<double>::infinity());
        const auto begin = observationCoordinates_.lower_bound(std::nextafter(
            x[0] - width, -std::numeric_limits<double>::infinity()));
        const auto end = observationCoordinates_.upper_bound(std::nextafter(
            x[0] + width, std::numeric_limits<double>::infinity()));
        for (auto entry = begin; entry != end; ++entry)
            consider(entry->second);
        for (const auto row: outsideObservationChart_)
            consider(row);
        return first;
    }
    bool samePhysical(const Eigen::VectorXd& previous,
                      const Eigen::VectorXd& x) const
    {
        const auto delta =
            geometry::flatMinimumImageDisplacement(&box_, previous, x);
        const double scale = std::max(
            {1., previous.cwiseAbs().maxCoeff(), x.cwiseAbs().maxCoeff()});
        const double tolerance = std::max(
            1e-12, 128 * std::numeric_limits<double>::epsilon() * scale);
        return delta.cwiseAbs().maxCoeff() <= tolerance;
    }
    GaussianProcessRegression gp_;
    AtomsConfiguration configuration_;
    MassMetric metric_;
    geometry::PairBox box_;
    Observation observations_;
    Observation archive_;
    std::multimap<double, Eigen::Index> observationCoordinates_;
    std::vector<Eigen::Index> outsideObservationChart_;
    Eigen::VectorXd observationAnchor_;
    double observationChartRadius_{};
    double observationScale_ = 1.;
    mutable std::size_t observationIdentityComparisons_{};
    Eigen::Index backgroundRows_{};
    Eigen::Index consumedArchiveRows_{};
    bool fitted_{};
};

// SIDPP acts on physical Cartesian coordinates, not on mass coordinates.
// The shared NEBPath implementation supplies minimum-image pair geometry.
inline std::vector<Eigen::VectorXd> lineIntegralSIDPPSeed(
    neb::NEBPath& physicalBand, int atoms, const std::vector<char>& moving,
    const MassMetric& metric, double alpha = .33)
{
    physicalBand.initializeSIDPP(atoms, moving, alpha);
    std::vector<Eigen::VectorXd> result;
    for (int j = 0; j < physicalBand.numImages(); ++j)
        result.push_back(metric.weighted(physicalBand.image(j).positions));
    return result;
}

enum class LineIntegralProposalAcceptance { ForceDescent, AdmissibleBand };

struct GPLineIntegralNEBOptions {
    LineIntegralNEBOptions path;
    std::size_t maximumOuterIterations{64}, innerIterations{200},
        nativeRecoveryIterations{8};
    double maximumProposalDisplacement{.1}, nativeTrustRadius{.01};
    LineIntegralProposalAcceptance proposalAcceptance{
        LineIntegralProposalAcceptance::ForceDescent};
    std::size_t nativeInteriorCorrections{4};
    bool geometricSurrogateForces{false};
    bool stringMethod{false};
};
struct GPLineIntegralNEBResult {
    LineIntegralNEBResult native;
    std::size_t outerIterations{}, surrogateEvaluations{}, refits{};
    std::size_t interiorCorrectionBatches{}, interiorCorrectionPoints{};
    std::size_t selectiveNativeQueries{}, fullBandValidations{},
        innerTrustRegionExits{};
};

// AIE outer loop: the surrogate moves the contour endpoints and the interior
// together. Every convergence decision uses native values at every current
// band coordinate, including independently corrected interior points.
template <class Model>
GPLineIntegralNEBResult optimizeGPLineIntegralNEB(
    const std::vector<Eigen::VectorXd>& initial,
    const LineIntegralNEBBatch& potential, Model& model,
    const GPLineIntegralNEBOptions& options = {},
    const std::function<void(const GPLineIntegralNEBResult&)>& retain = {})
{
    if (!(options.maximumProposalDisplacement > 0) ||
        !std::isfinite(options.maximumProposalDisplacement) || !potential)
        throw std::invalid_argument(
            "Positive finite GP proposal radius and native calculator "
            "required");
    if (options.path.jctcCompatible && options.stringMethod)
        throw std::invalid_argument(
            "JCTC-compatible constraints require the LI-NEB path method");
    GPLineIntegralNEBResult result;
    std::vector<Eigen::VectorXd> measuredPoints;
    std::vector<PotentialEvaluation> measuredValues;
    auto observe = [&](const auto& q) {
        auto values = potential(q);
        if (values.size() != q.size())
            throw std::runtime_error("Native GP LI-NEB batch shape mismatch");
        measuredPoints.insert(measuredPoints.end(), q.begin(), q.end());
        measuredValues.insert(measuredValues.end(), values.begin(),
                              values.end());
        return values;
    };
    auto native = [&](const auto& q) {
        ++result.native.batchEvaluations;
        result.native.evaluations += q.size();
        return observe(q);
    };
    LineIntegralFIREState fireState;
    std::vector<Eigen::VectorXd> fireAnchor;
    auto fireMotionMatches = [&](const std::vector<Eigen::VectorXd>& path) {
        if (!fireState.initialized || fireAnchor.size() != path.size())
            return false;
        for (std::size_t j = 0; j < path.size(); ++j) {
            if (fireAnchor[j].size() != path[j].size()) return false;
            if ((fireAnchor[j] - path[j]).squaredNorm() != 0.) return false;
        }
        return true;
    };
    auto resetFireMotion = [&] {
        if (!fireState.initialized) return;
        for (auto& v: fireState.velocity)
            v.setZero();
        fireState.positiveSteps = 0;
        fireState.negativeSteps = 0;
    };
    auto measured = [&](const auto& q, const auto& v) {
        const auto& o = options.path;
        double spring = o.spring, contour = o.contour,
               contourRight = o.contourRight;
        if (o.jctcCompatible && fireState.initialized &&
            fireState.constraintsInitialized) {
            spring = fireState.spring;
            contour = fireState.contourLeft;
            contourRight = fireState.contourRight;
        }
        return evaluateLineIntegralNEB(q, v, o.energy, spring, contour, o.hbar,
                                       o.action, o.jctcCompatible, contourRight,
                                       o.actionForceCutoff);
    };
    auto forceCriteria = [&](const LineIntegralNEBState& state) {
        return state.maximumForce < options.path.forceTolerance &&
               (!options.path.jctcCompatible ||
                state.transverseForceSum <
                    options.path.transverseForceSumTolerance);
    };
    auto contourCriteria = [&](const LineIntegralNEBState& state) {
        return options.path.jctcCompatible ||
               state.endpointEnergyError < options.path.energyTolerance;
    };
    auto nativeCriteria = [&](const LineIntegralNEBState& state) {
        return forceCriteria(state) && contourCriteria(state) &&
               state.turningOrientationsQualified;
    };
    result.native.path = initial;
    result.native.native = native(initial);
    result.native.state = measured(initial, result.native.native);
    for (std::size_t outer = 0; outer <= options.maximumOuterIterations;
         ++outer) {
        result.outerIterations = outer;
        auto& current = result.native;
        // Native Newton corrections close the contour independently of the GP
        // interpolation error. Only the two changed endpoints require new
        // forces.
        for (int correction = 0; correction < 12; ++correction) {
            std::vector<Eigen::VectorXd> endpoints;
            std::vector<std::size_t> indices;
            for (auto j: {std::size_t(0), current.path.size() - 1}) {
                const auto& value = current.native[j];
                const double residual = value.energy - options.path.energy;
                if (std::abs(residual) < .2 * options.path.energyTolerance)
                    continue;
                const double norm2 = value.gradient.squaredNorm();
                if (!(norm2 > 0) || !std::isfinite(norm2))
                    throw std::domain_error(
                        "Native turning contour has no finite normal");
                Eigen::VectorXd step = -residual / norm2 * value.gradient;
                if (!step.allFinite())
                    throw std::domain_error(
                        "Native turning contour step is not finite");
                const double length = step.norm();
                if (!std::isfinite(length))
                    throw std::domain_error(
                        "Native turning contour step is not finite");
                if (length > options.maximumProposalDisplacement)
                    step *= options.maximumProposalDisplacement / length;
                endpoints.push_back(current.path[j] + step);
                indices.push_back(j);
            }
            if (indices.empty()) break;
            const auto values = native(endpoints);
            if (values.size() != indices.size())
                throw std::runtime_error("Native contour batch shape mismatch");
            for (std::size_t k = 0; k < indices.size(); ++k) {
                current.path[indices[k]] = endpoints[k];
                current.native[indices[k]] = values[k];
            }
        }
        try {
            current.state = measured(current.path, current.native);
        } catch (const std::domain_error& error) {
            current.failure = error.what();
            current.converged = false;
            if (retain) retain(result);
            return result;
        }
        current.converged = nativeCriteria(current.state);
        if (retain) retain(result);
        if (!current.state.turningOrientationsQualified &&
            forceCriteria(current.state) && contourCriteria(current.state)) {
            current.failure =
                "LI-NEB turning orientation does not enter the forbidden "
                "region";
            return result;
        }
        if (current.converged) {
            current.failure.clear();
            return result;
        }
        if (outer == options.maximumOuterIterations) break;
        model.refit(measuredPoints, measuredValues);
        ++result.refits;
        auto inner = options.path;
        inner.maximumIterations = options.innerIterations;
        inner.geometricPreconditioning = options.geometricSurrogateForces;
        auto surrogate = [&](const auto& q) {
            result.surrogateEvaluations += q.size();
            return model.evaluate(q);
        };
        auto propose = [&]() {
            auto path = current.path;
            try {
                if (!options.stringMethod && options.path.jctcCompatible &&
                    !fireMotionMatches(current.path))
                    resetFireMotion();
                if (options.stringMethod)
                    path = optimizeLineIntegralString(current.path, surrogate,
                                                      inner)
                               .path;
                else {
                    auto optimized = optimizeLineIntegralNEB(
                        current.path, surrogate, inner, {},
                        options.path.jctcCompatible ? &fireState : nullptr);
                    if (options.path.jctcCompatible)
                        fireAnchor = optimized.path;
                    path = std::move(optimized.path);
                }
            } catch (const std::domain_error&) {
            }
            return path;
        };
        auto proposal = propose();
        bool accepted = false;
        double radius = options.maximumProposalDisplacement;
        for (int attempt = 0; attempt < 12; ++attempt) {
            if (proposal.size() != current.path.size())
                throw std::runtime_error("LI-NEB proposal image count differs");
            double maximum = 0;
            for (std::size_t j = 0; j < proposal.size(); ++j) {
                if (proposal[j].size() != current.path[j].size())
                    throw std::runtime_error(
                        "LI-NEB proposal image dimension differs");
                maximum =
                    std::max(maximum, (proposal[j] - current.path[j]).norm());
            }
            if (maximum <= 1e-12) break;
            const double fraction = maximum > radius ? radius / maximum : 1.;
            auto trial = current.path;
            for (std::size_t j = 0; j < trial.size(); ++j)
                trial[j] += fraction * (proposal[j] - current.path[j]);
            auto values = native(trial);
            auto restoration = options.path;
            restoration.maximumStep = radius;
            const auto repaired = restoreLineIntegralInterior(
                trial, values, current.native, restoration, native,
                options.nativeInteriorCorrections);
            result.interiorCorrectionBatches += repaired.batchEvaluations;
            result.interiorCorrectionPoints += repaired.pointEvaluations;
            double restoredDisplacement = 0;
            for (std::size_t j = 0; j < trial.size(); ++j)
                restoredDisplacement = std::max(
                    restoredDisplacement, (trial[j] - current.path[j]).norm());
            try {
                auto state = measured(trial, values);
                // No GP-only stationarity or action is reported as native
                // evidence.
                if (state.turningOrientationsQualified &&
                    restoredDisplacement > 1e-12 &&
                    (options.proposalAcceptance ==
                         LineIntegralProposalAcceptance::AdmissibleBand ||
                     state.maximumForce < current.state.maximumForce)) {
                    current.path = std::move(trial);
                    current.native = std::move(values);
                    current.state = std::move(state);
                    accepted = true;
                    break;
                }
            } catch (const std::domain_error&) {
            }
            // Rejected native bands and contour corrections remain training
            // data. Each new proposal uses those forces inside a contracted
            // trust region.
            model.refit(measuredPoints, measuredValues);
            ++result.refits;
            proposal = propose();
            radius *= .5;
        }
        if (!accepted) {
            auto recovery = options.path;
            recovery.maximumIterations = options.nativeRecoveryIterations;
            const auto savedCalls = current.evaluations,
                       savedBatches = current.batchEvaluations;
            if (options.path.jctcCompatible && !fireMotionMatches(current.path))
                resetFireMotion();
            auto recovered = optimizeLineIntegralNEB(
                current.path, observe, recovery, {},
                options.path.jctcCompatible ? &fireState : nullptr);
            if (options.path.jctcCompatible) fireAnchor = recovered.path;
            recovered.evaluations += savedCalls;
            recovered.batchEvaluations += savedBatches;
            current = std::move(recovered);
        }
        ++current.iterations;
    }
    result.native.failure = "GP LI-NEB outer iteration limit";
    return result;
}
}  // namespace gpr::quantum
