// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/quantum/PotentialPath.h"

namespace gpr::quantum {
// The referenced model owns residual training targets and must start empty.
// Native labels remain in this owner's exact mass-coordinate archive. The
// deterministic mean changes neither posterior variances nor native ownership.
template <class Model>
class QuadraticMeanGPModel {
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    Model& residual_;
    V reference_, gradient_;
    double energy_;
    M hessian_;
    struct NativeRecord {
        V point;
        PotentialEvaluation value;
    };
    std::vector<NativeRecord> native_;

    void validatePoint(const V& point) const
    {
        if (point.size() != reference_.size() || !point.allFinite())
            throw std::invalid_argument(
                "Finite matching mass-coordinate mean sites required");
    }
    PotentialEvaluation mean(const V& point) const
    {
        validatePoint(point);
        const V delta = point - reference_;
        PotentialEvaluation value{
            energy_ + gradient_.dot(delta) + .5 * delta.dot(hessian_ * delta),
            V(gradient_ + hessian_ * delta)};
        if (!std::isfinite(value.energy) || !value.gradient.allFinite())
            throw std::invalid_argument(
                "Finite quadratic mean values required");
        return value;
    }
    std::vector<PotentialEvaluation> residualValues(
        const std::vector<V>& points,
        const std::vector<PotentialEvaluation>& values) const
    {
        if (points.size() != values.size())
            throw std::invalid_argument(
                "Matching native mean observations required");
        std::vector<PotentialEvaluation> result;
        result.reserve(values.size());
        for (std::size_t j = 0; j < points.size(); ++j) {
            const auto background = mean(points[j]);
            if (!std::isfinite(values[j].energy) ||
                values[j].gradient.size() != reference_.size() ||
                !values[j].gradient.allFinite())
                throw std::invalid_argument(
                    "Finite matching native energy and gradient required");
            result.push_back({values[j].energy - background.energy,
                              V(values[j].gradient - background.gradient)});
            if (!std::isfinite(result.back().energy) ||
                !result.back().gradient.allFinite())
                throw std::invalid_argument("Finite residual targets required");
        }
        return result;
    }
    const NativeRecord* findNative(const V& point) const
    {
        for (const auto& record: native_)
            if ((record.point.array() == point.array()).all()) return &record;
        return nullptr;
    }
    void retainNative(const std::vector<V>& points,
                      const std::vector<PotentialEvaluation>& values)
    {
        for (std::size_t j = 0; j < points.size(); ++j)
            if (!findNative(points[j]))
                native_.push_back({points[j], values[j]});
    }

public:
    using HessianAction = std::function<bool(const V&, V&)>;

    QuadraticMeanGPModel(Model& residual, V reference, double energy,
                         V gradient, M hessian)
        : residual_(residual),
          reference_(std::move(reference)),
          gradient_(std::move(gradient)),
          energy_(energy),
          hessian_(std::move(hessian))
    {
        const auto d = reference_.size();
        if (d == 0 || !reference_.allFinite() || !std::isfinite(energy_) ||
            gradient_.size() != d || !gradient_.allFinite() ||
            hessian_.rows() != d || hessian_.cols() != d ||
            !hessian_.allFinite() ||
            (hessian_ - hessian_.transpose()).norm() >
                1e-12 * std::max(1., hessian_.norm()))
            throw std::invalid_argument(
                "Finite matching mean reference, gradient and symmetric "
                "Hessian required");
        if constexpr (requires { residual_.observations(); })
            if (residual_.observations() != 0)
                throw std::invalid_argument(
                    "Quadratic mean requires an empty residual model");
        hessian_ = M(.5 * (hessian_ + hessian_.transpose()));
    }
    std::size_t addObservations(
        const std::vector<V>& points,
        const std::vector<PotentialEvaluation>& nativeValues)
    {
        const auto transformed = residualValues(points, nativeValues);
        const auto added = residual_.addObservations(points, transformed);
        retainNative(points, nativeValues);
        return added;
    }
    void refitLocal(const std::vector<V>& points,
                    const std::vector<PotentialEvaluation>& nativeValues,
                    std::size_t maximumSites)
    {
        const auto transformed = residualValues(points, nativeValues);
        addObservations(points, nativeValues);
        residual_.refitLocal(points, transformed, maximumSites);
    }
    void refit(const std::vector<V>& points,
               const std::vector<PotentialEvaluation>& nativeValues)
        requires requires(Model& model,
                          const std::vector<PotentialEvaluation>& values) {
            model.refit(points, values);
        }
    {
        const auto transformed = residualValues(points, nativeValues);
        addObservations(points, nativeValues);
        residual_.refit(points, transformed);
    }
    void refitArchivedLocal(const std::vector<V>& targets,
                            const std::vector<V>& required,
                            std::size_t maximumSites)
        requires requires(Model& model) {
            model.refitArchivedLocal(targets, required, maximumSites);
        }
    {
        for (const auto& point: targets)
            validatePoint(point);
        for (const auto& point: required)
            validatePoint(point);
        residual_.refitArchivedLocal(targets, required, maximumSites);
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& points)
    {
        for (const auto& point: points)
            validatePoint(point);
        auto result = residual_.evaluate(points);
        if (result.size() != points.size())
            throw std::runtime_error("Residual prediction count differs");
        for (std::size_t j = 0; j < points.size(); ++j) {
            if (!std::isfinite(result[j].energy) ||
                result[j].gradient.size() != reference_.size() ||
                !result[j].gradient.allFinite())
                throw std::runtime_error("Invalid residual mean prediction");
            const auto background = mean(points[j]);
            result[j].energy += background.energy;
            result[j].gradient += background.gradient;
            if (!std::isfinite(result[j].energy) ||
                !result[j].gradient.allFinite())
                throw std::runtime_error("Nonfinite restored mean prediction");
        }
        return result;
    }
    HessianAction prepareHessian(const V& point)
    {
        validatePoint(point);
        auto action = residual_.prepareHessian(point);
        if (!action) return {};
        return [action = std::move(action), hessian = hessian_](
                   const V& direction, V& result) {
            if (direction.size() != hessian.rows() || !direction.allFinite())
                return false;
            V residual;
            if (!action(direction, residual) ||
                residual.size() != hessian.rows() || !residual.allFinite())
                return false;
            result = residual + hessian * direction;
            return result.allFinite();
        };
    }
    auto posteriorPointVariance(const std::vector<V>& points)
        requires requires(Model& model) {
            model.posteriorPointVariance(points);
        }
    {
        for (const auto& point: points)
            validatePoint(point);
        if constexpr (requires { residual_.fittedObservations(); })
            if (!points.empty() && residual_.fittedObservations() == 0)
                throw std::logic_error(
                    "Fit residual observations before variance prediction");
        return residual_.posteriorPointVariance(points);
    }
    bool nativeObservation(const V& point, PotentialEvaluation& value) const
    {
        validatePoint(point);
        const auto* record = findNative(point);
        if (!record) return false;
        value = record->value;
        return true;
    }
    bool ownsNativeObservation(const V& point) const
    {
        validatePoint(point);
        return findNative(point) != nullptr;
    }
    bool hasObservation(const V& point) const
    {
        return ownsNativeObservation(point);
    }
    auto observations() const
        requires requires(const Model& model) { model.observations(); }
    {
        return residual_.observations();
    }
    auto fittedObservations() const
        requires requires(const Model& model) { model.fittedObservations(); }
    {
        return residual_.fittedObservations();
    }
    auto observationIdentityComparisons() const
        requires requires(const Model& model) {
            model.observationIdentityComparisons();
        }
    {
        return residual_.observationIdentityComparisons();
    }
    bool hasFittedObservation(const V& point) const
        requires requires(const Model& model) {
            model.hasFittedObservation(point);
        }
    {
        validatePoint(point);
        return residual_.hasFittedObservation(point);
    }
    double nearestNativeDistance(const V& point) const
        requires requires(const Model& model) {
            model.nearestNativeDistance(point);
        }
    {
        validatePoint(point);
        return residual_.nearestNativeDistance(point);
    }
    bool hyperparametersConverged() const
        requires requires(const Model& model) {
            model.hyperparametersConverged();
        }
    {
        return residual_.hyperparametersConverged();
    }
    auto directionalPairTiles() const
        requires requires(const Model& model) { model.directionalPairTiles(); }
    {
        return residual_.directionalPairTiles();
    }
    bool hasConditionedResidual() const
        requires requires(const Model& model) {
            model.hasConditionedResidual();
        }
    {
        return residual_.hasConditionedResidual();
    }
};
}  // namespace gpr::quantum
