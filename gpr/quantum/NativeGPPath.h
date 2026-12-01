// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "PotentialPath.h"

namespace gpr::quantum {
// Native energies and gradients certify every accepted path. The fitted
// molecular GP supplies only the Newton search curvature; physical Hessians
// remain owned by the native callback used for fluctuation measurements.
// The model, metric and this owner must outlive its returned callbacks.
template <class Model>
class NativeGPPath {
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    Model& model_;
    MassMetric metric_;
    PathPotential native_;
    std::size_t budget_, reservedHistorySites_;
    std::vector<V> points_;
    std::vector<PotentialEvaluation> values_;
    bool dirty_{}, referenceEnabled_{}, referenceCorrectionValid_{},
        referencePredictionValid_{};
    std::size_t referenceRevision_{};
    PotentialEvaluation referencePrediction_;
    V referencePhysical_;
    M referenceHessian_, referenceCorrection_;
    std::size_t fits_{}, curvatures_{}, referenceCurvatures_{};
    double fitSeconds_{}, curvatureSeconds_{}, curvaturePreparationSeconds_{},
        curvatureApplicationSeconds_{};
    double nativeCallbackSeconds_{}, observationSeconds_{};
    std::vector<PotentialEvaluation> observe(const std::vector<V>& physical)
    {
        const auto begin = std::chrono::steady_clock::now();
        std::vector<PotentialEvaluation> values;
        if (native_.evaluateBatch)
            values = native_.evaluateBatch(physical);
        else
            for (const auto& x: physical)
                values.push_back(native_.evaluate(x));
        const auto measured = std::chrono::steady_clock::now();
        nativeCallbackSeconds_ +=
            std::chrono::duration<double>(measured - begin).count();
        if (values.size() != physical.size())
            throw std::runtime_error("Native GP path batch shape differs");
        std::vector<V> q;
        std::vector<PotentialEvaluation> weighted;
        for (std::size_t j = 0; j < physical.size(); ++j) {
            if (physical[j].size() != metric_.dimension() ||
                !physical[j].allFinite() || !std::isfinite(values[j].energy) ||
                values[j].gradient.size() != metric_.dimension() ||
                !values[j].gradient.allFinite())
                throw std::runtime_error(
                    "Finite matching native GP path observations required");
            q.push_back(metric_.weighted(physical[j]));
            weighted.push_back(
                {values[j].energy, metric_.gradient(values[j].gradient)});
        }
        if (!physical.empty()) {
            model_.addObservations(q, weighted);
            points_ = std::move(q);
            values_ = std::move(weighted);
            dirty_ = true;
        }
        observationSeconds_ += std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - measured)
                                   .count();
        return values;
    }
    M gpPhysicalCurvature(const V& physical)
    {
        const auto begin = std::chrono::steady_clock::now();
        auto action = model_.prepareHessian(metric_.weighted(physical));
        const auto prepared = std::chrono::steady_clock::now();
        if (!action)
            throw std::runtime_error(
                "The molecular GP supplies no search Hessian");
        const auto d = metric_.dimension();
        M h(d, d);
        for (Eigen::Index axis = 0; axis < d; ++axis) {
            V column;
            if (!action(V::Unit(d, axis), column) || column.size() != d ||
                !column.allFinite())
                throw std::runtime_error("Invalid GP mass-curvature action");
            h.col(axis) = column;
        }
        const auto applied = std::chrono::steady_clock::now();
        M result = metric_.roots().asDiagonal() * M(.5 * (h + h.transpose())) *
                   metric_.roots().asDiagonal();
        const auto end = std::chrono::steady_clock::now();
        ++curvatures_;
        curvatureSeconds_ += std::chrono::duration<double>(end - begin).count();
        curvaturePreparationSeconds_ +=
            std::chrono::duration<double>(prepared - begin).count();
        curvatureApplicationSeconds_ +=
            std::chrono::duration<double>(applied - prepared).count();
        return result;
    }
    void ensureFitted()
    {
        if (points_.empty())
            throw std::logic_error(
                "Native observations must precede GP prediction");
        if (dirty_) {
            const auto begin = std::chrono::steady_clock::now();
            const auto count =
                std::min(budget_ - reservedHistorySites_, points_.size());
            std::vector<V> anchors;
            std::vector<PotentialEvaluation> values;
            for (std::size_t j = 0; j < count; ++j) {
                const auto index =
                    count == 1 ? 0 : j * (points_.size() - 1) / (count - 1);
                anchors.push_back(points_[index]);
                values.push_back(values_[index]);
            }
            model_.refitLocal(anchors, values, budget_);
            ++fits_;
            dirty_ = false;
            referenceCorrectionValid_ = false;
            referencePredictionValid_ = false;
            fitSeconds_ += std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - begin)
                               .count();
        }
    }
    M curvature(const V& physical)
    {
        ensureFitted();
        M result = gpPhysicalCurvature(physical);
        if (referenceEnabled_) {
            if (!referenceCorrectionValid_) {
                referenceCorrection_ =
                    referenceHessian_ - gpPhysicalCurvature(referencePhysical_);
                ++referenceCurvatures_;
                referenceCorrectionValid_ = true;
            }
            result += referenceCorrection_;
            if (!result.allFinite())
                throw std::runtime_error(
                    "Nonfinite calibrated search curvature");
        }
        return result;
    }

    void ensureTaylorReference()
    {
        ensureFitted();
        if (!referenceCorrectionValid_) {
            referenceCorrection_ =
                referenceHessian_ - gpPhysicalCurvature(referencePhysical_);
            if (!referenceCorrection_.allFinite())
                throw std::runtime_error(
                    "Nonfinite Taylor curvature correction");
            ++referenceCurvatures_;
            referenceCorrectionValid_ = true;
        }
        if (!referencePredictionValid_) {
            const auto values =
                model_.evaluate({metric_.weighted(referencePhysical_)});
            if (values.size() != 1 || !std::isfinite(values[0].energy) ||
                values[0].gradient.size() != metric_.dimension() ||
                !values[0].gradient.allFinite())
                throw std::runtime_error(
                    "Invalid GP Taylor reference prediction");
            referencePrediction_ = values[0];
            referencePrediction_.gradient =
                metric_.roots().cwiseProduct(referencePrediction_.gradient);
            if (!referencePrediction_.gradient.allFinite())
                throw std::runtime_error(
                    "Nonfinite physical Taylor reference gradient");
            referencePredictionValid_ = true;
        }
    }
    std::vector<PotentialEvaluation> taylorValues(
        const std::vector<V>& physical,
        const PotentialEvaluation& nativeReferenceValue,
        std::size_t referenceRevision)
    {
        if (physical.empty()) return {};
        if (referenceRevision != referenceRevision_)
            throw std::logic_error(
                "Taylor potential requires its bound reference calibration");
        std::vector<V> weighted;
        weighted.reserve(physical.size());
        for (const auto& point: physical) {
            if (point.size() != metric_.dimension() || !point.allFinite())
                throw std::invalid_argument(
                    "Finite matching physical Taylor sites required");
            weighted.push_back(metric_.weighted(point));
        }
        ensureTaylorReference();
        auto values = model_.evaluate(weighted);
        if (values.size() != physical.size())
            throw std::runtime_error("Taylor surrogate batch shape differs");
        const V gradientCorrection =
            nativeReferenceValue.gradient - referencePrediction_.gradient;
        for (std::size_t j = 0; j < values.size(); ++j) {
            auto& value = values[j];
            if (!std::isfinite(value.energy) ||
                value.gradient.size() != metric_.dimension() ||
                !value.gradient.allFinite())
                throw std::runtime_error("Invalid GP Taylor prediction");
            const V delta = physical[j] - referencePhysical_;
            const V gpGradient = metric_.roots().cwiseProduct(value.gradient);
            value.energy = nativeReferenceValue.energy +
                           (value.energy - referencePrediction_.energy) +
                           gradientCorrection.dot(delta) +
                           .5 * delta.dot(referenceCorrection_ * delta);
            value.gradient = nativeReferenceValue.gradient +
                             (gpGradient - referencePrediction_.gradient) +
                             referenceCorrection_ * delta;
            if (!std::isfinite(value.energy) || !value.gradient.allFinite())
                throw std::runtime_error(
                    "Nonfinite native Taylor surrogate value");
        }
        return values;
    }

public:
    // Reserved capacity limits mandatory current-batch anchors. The model
    // selects the remaining archive sites; their age is not prescribed.
    NativeGPPath(Model& model, MassMetric metric, PathPotential native,
                 std::size_t fitSites = 24,
                 std::size_t reservedHistorySites = 0)
        : model_(model),
          metric_(std::move(metric)),
          native_(std::move(native)),
          budget_(fitSites),
          reservedHistorySites_(reservedHistorySites)
    {
        if ((!native_.evaluate && !native_.evaluateBatch) || fitSites < 2 ||
            reservedHistorySites >= fitSites)
            throw std::invalid_argument(
                "Native forces, at least two GP fitting sites and a history "
                "reserve smaller than the fitting budget required");
    }
    // The physical reference calibrates the search matrix:
    // B(x)=H_native(reference)+H_GP(x)-H_GP(reference). Native energies,
    // gradients and fluctuation Hessians retain their original ownership.
    void calibrateSearchCurvature(const V& referencePhysical,
                                  const M& nativePhysicalHessian)
    {
        const auto d = metric_.dimension();
        if (referencePhysical.size() != d || !referencePhysical.allFinite() ||
            nativePhysicalHessian.rows() != d ||
            nativePhysicalHessian.cols() != d ||
            !nativePhysicalHessian.allFinite() ||
            (nativePhysicalHessian - nativePhysicalHessian.transpose()).norm() >
                1e-12 * std::max(1., nativePhysicalHessian.norm()))
            throw std::invalid_argument(
                "Finite physical reference coordinates and a matching "
                "symmetric native Hessian required");
        referencePhysical_ = referencePhysical;
        referenceHessian_ =
            .5 * (nativePhysicalHessian + nativePhysicalHessian.transpose());
        referenceEnabled_ = true;
        referenceCorrectionValid_ = false;
        referencePredictionValid_ = false;
        ++referenceRevision_;
    }
    // The scalar surrogate shares the calibrated search Hessian and matches
    // the supplied native energy/gradient at the physical reference. Native
    // labels and fluctuation Hessians retain their original ownership. Each
    // returned potential is bound to its installed reference calibration.
    PathPotential taylorSurrogatePotential(
        PotentialEvaluation nativeReferenceValue)
    {
        if (!referenceEnabled_ || !std::isfinite(nativeReferenceValue.energy) ||
            nativeReferenceValue.gradient.size() != metric_.dimension() ||
            !nativeReferenceValue.gradient.allFinite())
            throw std::invalid_argument(
                "Calibrated reference and finite matching physical native "
                "value required");
        const auto revision = referenceRevision_;
        auto result = native_;
        result.evaluate = [this, nativeReferenceValue, revision](const V& x) {
            return taylorValues({x}, nativeReferenceValue, revision).at(0);
        };
        result.evaluateBatch = [this, nativeReferenceValue,
                                revision](const std::vector<V>& points) {
            return taylorValues(points, nativeReferenceValue, revision);
        };
        result.hessian = {};
        result.searchHessian = [this, revision](const V& x) {
            if (revision != referenceRevision_)
                throw std::logic_error(
                    "Taylor potential requires its bound reference "
                    "calibration");
            return curvature(x);
        };
        return result;
    }
    PathPotential potential()
    {
        auto result = native_;
        result.evaluate = [this](const V& x) { return observe({x}).at(0); };
        result.evaluateBatch = [this](const auto& x) { return observe(x); };
        result.searchHessian = [this](const V& x) { return curvature(x); };
        return result;
    }
    PathPotential surrogatePotential()
    {
        auto result = native_;
        result.evaluate = [this](const V& x) {
            ensureFitted();
            auto value = model_.evaluate({metric_.weighted(x)}).at(0);
            value.gradient = metric_.roots().cwiseProduct(value.gradient);
            return value;
        };
        result.evaluateBatch = [this](const std::vector<V>& x) {
            if (x.empty()) return std::vector<PotentialEvaluation>{};
            ensureFitted();
            std::vector<V> q;
            q.reserve(x.size());
            for (const auto& point: x)
                q.push_back(metric_.weighted(point));
            auto values = model_.evaluate(q);
            for (auto& value: values)
                value.gradient = metric_.roots().cwiseProduct(value.gradient);
            return values;
        };
        result.hessian = {};
        result.searchHessian = [this](const V& x) { return curvature(x); };
        return result;
    }
    std::size_t fits() const noexcept
    {
        return fits_;
    }
    std::size_t searchHessians() const noexcept
    {
        return curvatures_;
    }
    std::size_t referenceSearchHessians() const noexcept
    {
        return referenceCurvatures_;
    }
    bool hasSearchCurvatureReference() const noexcept
    {
        return referenceEnabled_;
    }
    double fitSeconds() const noexcept
    {
        return fitSeconds_;
    }
    double nativeCallbackSeconds() const noexcept
    {
        return nativeCallbackSeconds_;
    }
    double observationSeconds() const noexcept
    {
        return observationSeconds_;
    }
    // Curvature timing excludes refitting and includes the saddle-reference
    // query when calibration requests one. Preparation and application are
    // components of the total, not additional disjoint work.
    double searchCurvatureSeconds() const noexcept
    {
        return curvatureSeconds_;
    }
    double curvaturePreparationSeconds() const noexcept
    {
        return curvaturePreparationSeconds_;
    }
    double curvatureApplicationSeconds() const noexcept
    {
        return curvatureApplicationSeconds_;
    }
};
}  // namespace gpr::quantum
