// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "KernelOperator.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>

#include "ConditionedKernel.h"
#include "SexpatCF.h"
#include "SpeciesEnvironmentKernel.h"

namespace gpr {

namespace {

using ExtendedVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
using ExtendedMatrix =
    Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;

// The Gaussian is differentiated analytically before any Cartesian pullback.
// Training gradient coefficients enter through the descriptor Jacobian once.
bool accumulateGaussianHermiteJet(
    const Eigen::VectorXd& delta, const Eigen::VectorXd& contraction,
    const Eigen::VectorXd& rate, double energy_weight,
    long double inverse_variance, long double magnitude,
    ExtendedVector& gradient, ExtendedVector& action)
{
    if (delta.size() != contraction.size() || delta.size() != rate.size() ||
        delta.size() != gradient.size() || delta.size() != action.size() ||
        !delta.allFinite() || !contraction.allFinite() || !rate.allFinite() ||
        !std::isfinite(energy_weight) || !(inverse_variance > 0.0L) ||
        !std::isfinite(inverse_variance) || !std::isfinite(magnitude))
        return false;
    const ExtendedVector r = delta.cast<long double>();
    const ExtendedVector b = contraction.cast<long double>();
    const ExtendedVector v = rate.cast<long double>();
    const long double c = inverse_variance;
    const long double kernel =
        magnitude * std::exp(-0.5L * c * r.squaredNorm());
    const long double scalar = energy_weight - c * r.dot(b);
    const ExtendedVector coefficient = c * (r * scalar + b);
    gradient += kernel * coefficient;
    action += kernel * (c * r.dot(v) * coefficient - c * scalar * v +
                        c * c * r * v.dot(b));
    return true;
}

void requireFiniteSquare(const Eigen::MatrixXd& matrix, const char* name)
{
    if (matrix.rows() != matrix.cols() || matrix.rows() <= 0 ||
        !matrix.allFinite()) {
        throw std::invalid_argument(std::string(name) +
                                    " has invalid shape or values");
    }
}

Eigen::Index channelOffset(Eigen::Index channel, Eigen::Index n_points)
{
    return channel < 0 ? Eigen::Index{0} : n_points + channel * n_points;
}

void requireMatchingShape(const Eigen::MatrixXd& left,
                          const Eigen::MatrixXd& right, const char* name)
{
    if (left.rows() != right.rows() || left.cols() != right.cols()) {
        throw std::invalid_argument(std::string(name) +
                                    " have mismatched shape");
    }
}

}  // namespace

KernelOperator::CrossCovarianceFunction makeKernelCrossCovariance(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training)
{
    if (!kernel || training.cols() <= 0 || !training.allFinite())
        throw std::invalid_argument("invalid fitted covariance operand");
    if (auto prepared = kernel->prepareCrossCovariance(training))
        return prepared;
    return [kernel = std::move(kernel),
            training](const Eigen::MatrixXd& query) -> Eigen::MatrixXd {
        return kernel->jointEnergyGradientCrossCovariance(query, training);
    };
}

KernelOperator::MeanFunction makeKernelMean(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights)
{
    if (!kernel || training.cols() <= 0 || !training.allFinite() ||
        weights.size() != training.rows() * (training.cols() + 1) ||
        !weights.allFinite())
        throw std::invalid_argument("invalid fitted kernel mean");
    if (auto prepared = kernel->prepareMean(training, weights)) return prepared;
    return [kernel = std::move(kernel), training,
            weights](const Eigen::MatrixXd& query) -> Eigen::VectorXd {
        return kernel->applyJointCrossCovariance(query, training, weights);
    };
}

namespace {

void requireFittedKernel(const std::shared_ptr<const KernelOperator>& kernel,
                         const Eigen::MatrixXd& training,
                         const Eigen::VectorXd& weights, const char* what)
{
    if (!kernel || training.cols() <= 0 || !training.allFinite() ||
        weights.size() != training.rows() * (training.cols() + 1) ||
        !weights.allFinite())
        throw std::invalid_argument(what);
}

KernelOperator::MeanHessianPreparation prepareFromVector(
    KernelOperator::MeanHessianFunction fitted, Eigen::Index dof)
{
    return
        [fitted = std::move(fitted), dof](
            const Eigen::VectorXd& position) -> KernelOperator::HessianAction {
            if (position.size() != dof || !position.allFinite()) return {};
            return [fitted, position](const Eigen::VectorXd& direction,
                                      Eigen::VectorXd& action) {
                return fitted(position, direction, action);
            };
        };
}

}  // namespace

KernelOperator::MeanHessianFunction makeAnalyticKernelMeanHessianVector(
    const std::shared_ptr<const KernelOperator>& kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights)
{
    requireFittedKernel(kernel, training, weights,
                        "invalid fitted kernel derivative");
    return kernel->prepareMeanHessianVector(training, weights);
}

KernelOperator::MeanHessianPreparation makeAnalyticKernelMeanHessian(
    const std::shared_ptr<const KernelOperator>& kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights)
{
    requireFittedKernel(kernel, training, weights,
                        "invalid fitted kernel Hessian");
    if (auto prepare = kernel->prepareMeanHessian(training, weights))
        return prepare;
    if (auto fitted = kernel->prepareMeanHessianVector(training, weights))
        return prepareFromVector(std::move(fitted), training.cols());
    return {};
}

KernelOperator::MeanHessianFunction makeKernelMeanHessianVector(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights)
{
    if (auto prepared =
            makeAnalyticKernelMeanHessianVector(kernel, training, weights))
        return prepared;
    return [kernel = std::move(kernel), training, weights](
               const Eigen::VectorXd& position,
               const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
        return kernel->meanHessianVector(training, weights, position, direction,
                                         action);
    };
}

RefusalAwareHessianPreparation makeRefusalAwareKernelMeanHessian(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights,
    bool* all_exact, bool* has_exact_or_refusal)
{
    if (!kernel || training.cols() <= 0 || !training.allFinite() ||
        weights.size() != training.rows() * (training.cols() + 1) ||
        !weights.allFinite())
        throw std::invalid_argument("invalid fitted kernel Hessian");
    if (const auto* conditioned =
            dynamic_cast<const ConditionedKernel*>(kernel.get())) {
        const auto [positions, combined] =
            conditioned->meanExpansion(training, weights);
        return makeRefusalAwareKernelMeanHessian(conditioned->childKernel(),
                                                 positions, combined, all_exact,
                                                 has_exact_or_refusal);
    }
    if (training.rows() == 0) {
        if (all_exact != nullptr) *all_exact = true;
        if (has_exact_or_refusal != nullptr) *has_exact_or_refusal = true;
        const Eigen::Index dof = training.cols();
        return [dof](const Eigen::VectorXd& position,
                     bool& exact_refusal) -> RefusalAwareHessianAction {
            if (position.size() != dof || !position.allFinite()) {
                exact_refusal = true;
                return {};
            }
            return [dof](const Eigen::VectorXd& direction,
                         Eigen::VectorXd& result, bool& exact_refusal) {
                if (direction.size() != dof || !direction.allFinite()) {
                    exact_refusal = true;
                    return false;
                }
                result = Eigen::VectorXd::Zero(dof);
                return true;
            };
        };
    }
    const auto& current = *kernel;
    if (const auto* sum = dynamic_cast<const Sum*>(kernel.get());
        sum != nullptr && typeid(current) == typeid(Sum)) {
        struct SummandTerm {
            RefusalAwareHessianPreparation prepare;
            bool all_exact = false;
            bool has_exact_or_refusal = false;
        };
        std::vector<SummandTerm> terms;
        terms.reserve(sum->summands().size());
        bool every_exact = !sum->summands().empty();
        bool any_exact_or_refusal = false;
        for (const auto& child: sum->summands()) {
            if (!child)
                throw std::invalid_argument("invalid fitted kernel Hessian");
            SummandTerm term;
            term.prepare = makeRefusalAwareKernelMeanHessian(
                child, training, weights, &term.all_exact,
                &term.has_exact_or_refusal);
            every_exact = every_exact && term.all_exact;
            any_exact_or_refusal =
                any_exact_or_refusal || term.has_exact_or_refusal;
            terms.push_back(std::move(term));
        }
        if (all_exact != nullptr) *all_exact = every_exact;
        if (has_exact_or_refusal != nullptr)
            *has_exact_or_refusal = any_exact_or_refusal;
        const Eigen::Index dof = training.cols();
        return [terms = std::move(terms), dof, any_exact_or_refusal](
                   const Eigen::VectorXd& position,
                   bool& exact_refusal) -> RefusalAwareHessianAction {
            if (position.size() != dof || !position.allFinite()) {
                if (any_exact_or_refusal) exact_refusal = true;
                return {};
            }
            struct PreparedAction {
                RefusalAwareHessianAction apply;
                bool has_exact_or_refusal = false;
            };
            std::vector<PreparedAction> actions;
            actions.reserve(terms.size());
            bool query_failed = false;
            for (const auto& term: terms) {
                bool child_refused = false;
                auto action = term.prepare(position, child_refused);
                if (child_refused) exact_refusal = true;
                if (!action) {
                    query_failed = true;
                    if (term.has_exact_or_refusal) exact_refusal = true;
                } else {
                    actions.push_back(
                        {std::move(action), term.has_exact_or_refusal});
                }
            }
            if (query_failed) return {};
            return [actions = std::move(actions), dof, any_exact_or_refusal](
                       const Eigen::VectorXd& direction,
                       Eigen::VectorXd& action, bool& exact_refusal) {
                if (direction.size() != dof || !direction.allFinite()) {
                    if (any_exact_or_refusal) exact_refusal = true;
                    return false;
                }
                ExtendedVector result = ExtendedVector::Zero(dof);
                bool failed = false;
                for (const auto& prepared: actions) {
                    Eigen::VectorXd term;
                    bool child_refused = false;
                    if (!prepared.apply(direction, term, child_refused) ||
                        term.size() != dof || !term.allFinite()) {
                        failed = true;
                        if (child_refused || prepared.has_exact_or_refusal)
                            exact_refusal = true;
                    } else if (!failed) {
                        result += term.cast<long double>();
                    }
                }
                if (failed) return false;
                action = result.cast<double>();
                if (!action.allFinite()) {
                    if (any_exact_or_refusal) exact_refusal = true;
                    return false;
                }
                return true;
            };
        };
    }
    if (const auto* scaled = dynamic_cast<const Scaled*>(kernel.get());
        scaled != nullptr && typeid(current) == typeid(Scaled)) {
        bool child_exact = false;
        bool child_signal = false;
        auto child = makeRefusalAwareKernelMeanHessian(
            scaled->child(), training, weights, &child_exact, &child_signal);
        if (all_exact != nullptr) *all_exact = child_exact;
        if (has_exact_or_refusal != nullptr)
            *has_exact_or_refusal = child_signal;
        const long double factor = static_cast<long double>(scaled->scale());
        const Eigen::Index dof = training.cols();
        return [child = std::move(child), factor, dof, child_signal](
                   const Eigen::VectorXd& position,
                   bool& exact_refusal) -> RefusalAwareHessianAction {
            auto action = child(position, exact_refusal);
            if (!action) return {};
            return [action = std::move(action), factor, dof, child_signal](
                       const Eigen::VectorXd& direction,
                       Eigen::VectorXd& result, bool& exact_refusal) {
                if (!action(direction, result, exact_refusal) ||
                    result.size() != dof)
                    return false;
                if (factor == 0.0L) {
                    result.setZero();
                    return true;
                }
                const Eigen::VectorXd narrowed =
                    (result.cast<long double>() * factor).cast<double>();
                if (!narrowed.allFinite()) {
                    result.resize(0);
                    if (child_signal) exact_refusal = true;
                    return false;
                }
                result = narrowed;
                return true;
            };
        };
    }
    // Refused is the kernel's answer. A subclass that still prepares a
    // Hessian does not turn that answer into a product.
    if (kernel->meanCurvature() == KernelOperator::MeanCurvature::Refused) {
        if (all_exact != nullptr) *all_exact = false;
        if (has_exact_or_refusal != nullptr) *has_exact_or_refusal = true;
        const Eigen::Index dof = training.cols();
        return [dof](const Eigen::VectorXd& position,
                     bool& exact_refusal) -> RefusalAwareHessianAction {
            (void)position;
            (void)dof;
            exact_refusal = true;
            return {};
        };
    }
    if (auto prepare = kernel->prepareMeanHessian(training, weights)) {
        if (all_exact != nullptr) *all_exact = true;
        if (has_exact_or_refusal != nullptr) *has_exact_or_refusal = true;
        const Eigen::Index dof = training.cols();
        return [prepare = std::move(prepare), dof](
                   const Eigen::VectorXd& position,
                   bool& exact_refusal) -> RefusalAwareHessianAction {
            if (position.size() != dof || !position.allFinite()) {
                exact_refusal = true;
                return {};
            }
            auto action = prepare(position);
            if (!action) {
                exact_refusal = true;
                return {};
            }
            return [action = std::move(action), dof](
                       const Eigen::VectorXd& direction,
                       Eigen::VectorXd& result, bool& exact_refusal) {
                if (direction.size() != dof || !direction.allFinite() ||
                    !action(direction, result) || result.size() != dof ||
                    !result.allFinite()) {
                    exact_refusal = true;
                    return false;
                }
                return true;
            };
        };
    }
    const bool leaf_refuses =
        kernel->meanCurvature() != KernelOperator::MeanCurvature::Unknown;
    if (all_exact != nullptr) *all_exact = false;
    if (has_exact_or_refusal != nullptr) *has_exact_or_refusal = leaf_refuses;
    const auto fitted = makeKernelMeanHessianVector(kernel, training, weights);
    const Eigen::Index dof = training.cols();
    return [fitted, dof, leaf_refuses](
               const Eigen::VectorXd& position,
               bool& exact_refusal) -> RefusalAwareHessianAction {
        if (position.size() != dof || !position.allFinite()) {
            if (leaf_refuses) exact_refusal = true;
            return {};
        }
        return [fitted, position, dof, leaf_refuses](
                   const Eigen::VectorXd& direction, Eigen::VectorXd& result,
                   bool& exact_refusal) {
            if (direction.size() != dof || !direction.allFinite()) {
                if (leaf_refuses) exact_refusal = true;
                return false;
            }
            bool applied = false;
            try {
                applied = fitted(position, direction, result);
            } catch (const geometry::UndefinedInternalCoordinate&) {
                exact_refusal = true;
                return false;
            }
            if (!applied || result.size() != dof || !result.allFinite()) {
                if (leaf_refuses) exact_refusal = true;
                return false;
            }
            return true;
        };
    };
}

KernelOperator::MeanHessianPreparation makeKernelMeanHessian(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights)
{
    if (auto prepare = makeAnalyticKernelMeanHessian(kernel, training, weights))
        return prepare;
    auto refusal_prepare =
        makeRefusalAwareKernelMeanHessian(std::move(kernel), training, weights);
    return
        [refusal_prepare = std::move(refusal_prepare)](
            const Eigen::VectorXd& position) -> KernelOperator::HessianAction {
            bool exact_refusal = false;
            auto action = refusal_prepare(position, exact_refusal);
            if (!action) return {};
            return
                [action = std::move(action)](const Eigen::VectorXd& direction,
                                             Eigen::VectorXd& result) {
                    bool direction_refusal = false;
                    return action(direction, result, direction_refusal);
                };
        };
}

KernelOperator::MeanHessianMatrixFunction makeKernelMeanHessianMatrix(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights)
{
    if (!kernel || training.cols() <= 0 || !training.allFinite() ||
        weights.size() != training.rows() * (training.cols() + 1) ||
        !weights.allFinite())
        throw std::invalid_argument("invalid fitted kernel Hessian");
    using Status = KernelOperator::MeanHessianStatus;
    // The refusal-aware action checks each column's length and finiteness,
    // so a matrix built from successful columns is finite.
    return [prepare = makeRefusalAwareKernelMeanHessian(std::move(kernel),
                                                        training, weights)](
               const Eigen::VectorXd& position,
               Eigen::MatrixXd& hessian) -> Status {
        hessian.resize(0, 0);
        bool exact_refusal = false;
        const auto action = prepare(position, exact_refusal);
        if (!action)
            return exact_refusal ? Status::Refused : Status::Unavailable;
        const Eigen::Index dof = position.size();
        Eigen::MatrixXd result(dof, dof);
        Eigen::VectorXd column;
        for (Eigen::Index j = 0; j < dof; ++j) {
            if (!action(Eigen::VectorXd::Unit(dof, j), column, exact_refusal))
                return exact_refusal ? Status::Refused : Status::Unavailable;
            result.col(j) = column;
        }
        hessian = std::move(result);
        return Status::Computed;
    };
}

KernelOperator::CrossCovarianceFunction Sum::prepareCrossCovariance(
    const Eigen::MatrixXd& training) const
{
    std::vector<CrossCovarianceFunction> terms;
    terms.reserve(summands_.size());
    for (const auto& kernel: summands_)
        terms.push_back(makeKernelCrossCovariance(kernel, training));
    return [terms = std::move(terms)](
               const Eigen::MatrixXd& query) -> Eigen::MatrixXd {
        Eigen::MatrixXd result = terms.front()(query);
        for (std::size_t i = 1; i < terms.size(); ++i) {
            const Eigen::MatrixXd term = terms[i](query);
            if (term.rows() != result.rows() || term.cols() != result.cols())
                throw std::invalid_argument(
                    "sum covariance operands have mismatched shape");
            result += term;
        }
        return result;
    };
}

KernelOperator::MeanFunction Sum::prepareMean(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    std::vector<MeanFunction> terms;
    terms.reserve(summands_.size());
    for (const auto& kernel: summands_)
        terms.push_back(makeKernelMean(kernel, training, weights));
    return [terms = std::move(terms)](
               const Eigen::MatrixXd& query) -> Eigen::VectorXd {
        Eigen::VectorXd result = terms.front()(query);
        for (std::size_t i = 1; i < terms.size(); ++i) {
            const Eigen::VectorXd term = terms[i](query);
            if (term.size() != result.size())
                throw std::invalid_argument(
                    "sum kernel products have mismatched shape");
            result += term;
        }
        return result;
    };
}

KernelOperator::MeanHessianFunction Sum::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    // One summand without its own preparation leaves the sum with none, so
    // the posterior probes it and falls back to the stencil instead of
    // taking a stand-in for that summand as an analytic Hessian.
    std::vector<MeanHessianFunction> terms;
    terms.reserve(summands_.size());
    for (const auto& kernel: summands_) {
        auto term =
            makeAnalyticKernelMeanHessianVector(kernel, training, weights);
        if (!term) return {};
        terms.push_back(std::move(term));
    }
    return [terms = std::move(terms)](const Eigen::VectorXd& position,
                                      const Eigen::VectorXd& direction,
                                      Eigen::VectorXd& action) {
        ExtendedVector result = ExtendedVector::Zero(position.size());
        for (const auto& evaluate: terms) {
            Eigen::VectorXd term;
            if (!evaluate(position, direction, term) ||
                term.size() != position.size())
                return false;
            result += term.cast<long double>();
        }
        action = result.cast<double>();
        return action.allFinite();
    };
}

KernelOperator::MeanHessianPreparation Sum::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    // Exact only when every summand prepares its own Hessian. A generic
    // wrapper would mark the sum exact and turn "no analytic contraction"
    // into a final refusal.
    if (training.cols() <= 0 || !training.allFinite() ||
        weights.size() != training.rows() * (training.cols() + 1) ||
        !weights.allFinite())
        throw std::invalid_argument("invalid fitted kernel Hessian");
    std::vector<MeanHessianPreparation> terms;
    terms.reserve(summands_.size());
    for (const auto& kernel: summands_) {
        if (!kernel)
            throw std::invalid_argument("invalid fitted kernel Hessian");
        auto term = kernel->prepareMeanHessian(training, weights);
        if (!term) return {};
        terms.push_back(std::move(term));
    }
    return [terms = std::move(terms), dof = training.cols()](
               const Eigen::VectorXd& position) -> HessianAction {
        if (position.size() != dof || !position.allFinite()) return {};
        std::vector<HessianAction> actions;
        actions.reserve(terms.size());
        for (const auto& prepare: terms) {
            auto action = prepare(position);
            if (!action) return {};
            actions.push_back(std::move(action));
        }
        return [actions = std::move(actions), dof](
                   const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
            if (direction.size() != dof || !direction.allFinite()) return false;
            ExtendedVector result = ExtendedVector::Zero(dof);
            for (const auto& apply: actions) {
                Eigen::VectorXd term;
                if (!apply(direction, term) || term.size() != dof) return false;
                result += term.cast<long double>();
            }
            action = result.cast<double>();
            return action.allFinite();
        };
    };
}

bool KernelOperator::meanHessianVector(const Coord&, const Eigen::VectorXd&,
                                       const Eigen::VectorXd&,
                                       const Eigen::VectorXd&,
                                       Eigen::VectorXd&) const
{
    return false;
}

bool GeodesicHeat::meanHessianVector(const Coord& training,
                                     const Eigen::VectorXd& weights,
                                     const Eigen::VectorXd& position,
                                     const Eigen::VectorXd& direction,
                                     Eigen::VectorXd& action) const
{
    return kernel_->meanHessianVector(training, weights, position, direction,
                                      action);
}

KernelOperator::MeanCurvature Sum::meanCurvature() const noexcept
{
    bool exact = true;
    for (const auto& kernel: summands_) {
        const MeanCurvature term = kernel->meanCurvature();
        if (term == MeanCurvature::Refused) return MeanCurvature::Refused;
        exact = exact && term == MeanCurvature::Exact;
    }
    return exact ? MeanCurvature::Exact : MeanCurvature::Unknown;
}

bool Sum::meanHessianVector(const Coord& training,
                            const Eigen::VectorXd& weights,
                            const Eigen::VectorXd& position,
                            const Eigen::VectorXd& direction,
                            Eigen::VectorXd& action) const
{
    ExtendedVector sum = ExtendedVector::Zero(position.size());
    for (const auto& kernel: summands_) {
        if (!kernel) return false;
        Eigen::VectorXd term;
        if (auto prepare = kernel->prepareMeanHessian(training, weights)) {
            const auto apply = prepare(position);
            if (!apply || !apply(direction, term) ||
                term.size() != position.size())
                return false;
        } else if (!kernel->meanHessianVector(training, weights, position,
                                              direction, term) ||
                   term.size() != position.size()) {
            return false;
        }
        sum += term.cast<long double>();
    }
    action = sum.cast<double>();
    return action.allFinite();
}

bool Pullback::meanHessianVector(const Coord& training,
                                 const Eigen::VectorXd& weights,
                                 const Eigen::VectorXd& position,
                                 const Eigen::VectorXd& direction,
                                 Eigen::VectorXd& action) const
{
    const Eigen::Index n = training.rows(), dof = position.size();
    if (dof <= 0 || training.cols() != dof || weights.size() != n * (dof + 1) ||
        direction.size() != dof || !training.allFinite() ||
        !weights.allFinite() || !position.allFinite() || !direction.allFinite())
        return false;
    if (n <= 0) {
        action = Eigen::VectorXd::Zero(dof);
        return true;
    }
    if (squared_exponential_->derivative() !=
        ManifoldEnergyForceKernel::Derivative::Value)
        return false;
    const long double length =
        static_cast<long double>(squared_exponential_->lengthScale());
    const long double inverse_variance = 1.0L / (length * length);
    const long double magnitude =
        static_cast<long double>(squared_exponential_->magnitudeVariance());
    if (!(length > 0.0L) || !(inverse_variance > 0.0L) ||
        !std::isfinite(inverse_variance) || !std::isfinite(magnitude))
        return false;
    const auto& coordinates = chart();
    try {
        const Eigen::VectorXd q = coordinates.coordinates(position);
        const Eigen::MatrixXd jacobian = coordinates.jacobian(position);
        if (q.size() != coordinates.rank() ||
            jacobian.rows() != coordinates.rank() || jacobian.cols() != dof ||
            !q.allFinite() || !jacobian.allFinite()) {
            action.resize(0);
            return false;
        }
        const Eigen::VectorXd rate = jacobian * direction;
        ExtendedVector gradient = ExtendedVector::Zero(q.size());
        ExtendedVector hessian = ExtendedVector::Zero(q.size());
        for (Eigen::Index row = 0; row < n; ++row) {
            Eigen::VectorXd coefficients(dof);
            for (Eigen::Index d = 0; d < dof; ++d)
                coefficients(d) = weights((d + 1) * n + row);
            const Eigen::VectorXd x = training.row(row).transpose();
            const Eigen::VectorXd z = coordinates.coordinates(x);
            const Eigen::MatrixXd j_train = coordinates.jacobian(x);
            if (z.size() != q.size() || j_train.rows() != q.size() ||
                j_train.cols() != dof || !z.allFinite() ||
                !j_train.allFinite()) {
                action.resize(0);
                return false;
            }
            if (!accumulateGaussianHermiteJet(
                    z - q, j_train * coefficients, rate, weights(row),
                    inverse_variance, magnitude, gradient, hessian)) {
                action.resize(0);
                return false;
            }
        }
        ExtendedVector result =
            jacobian.transpose().cast<long double>() * hessian;
        // A chart that does not implement directionalJacobian refuses: an empty
        // default is not a request to difference the Jacobian. An affine chart
        // implements it and returns zero.
        if (direction.norm() > 0.0) {
            if (!coordinates.providesDirectionalJacobian()) {
                action.resize(0);
                return false;
            }
            const Eigen::MatrixXd curvature =
                coordinates.directionalJacobian(position, direction);
            if (curvature.rows() != jacobian.rows() ||
                curvature.cols() != jacobian.cols() || !curvature.allFinite()) {
                action.resize(0);
                return false;
            }
            result += curvature.transpose().cast<long double>() * gradient;
        }
        action = result.cast<double>();
        if (!action.allFinite()) {
            action.resize(0);
            return false;
        }
        return true;
    } catch (const geometry::UndefinedInternalCoordinate&) {
        action.resize(0);
        return false;
    }
}

KernelOperator::MeanHessianPreparation Pullback::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    // A chart that cannot supply curvature has no prepared Hessian. The
    // directional path refuses; it does not difference the Jacobian.
    const Eigen::Index n = training.rows(), dof = training.cols();
    if (dof <= 0 || weights.size() != n * (dof + 1) || !training.allFinite() ||
        !weights.allFinite())
        return {};
    if (n <= 0) {
        return [dof](const Eigen::VectorXd& position) -> HessianAction {
            if (position.size() != dof || !position.allFinite()) return {};
            return [dof](const Eigen::VectorXd& direction,
                         Eigen::VectorXd& action) {
                if (direction.size() != dof || !direction.allFinite())
                    return false;
                action = Eigen::VectorXd::Zero(dof);
                return true;
            };
        };
    }
    if (!chart().providesDirectionalJacobian()) return {};
    if (squared_exponential_->derivative() !=
        ManifoldEnergyForceKernel::Derivative::Value)
        return {};

    struct TrainingJetSite {
        Eigen::VectorXd coordinates;
        ExtendedVector contraction;
        long double energy_weight = 0.0L;
    };
    const auto& coordinates = chart();
    std::vector<TrainingJetSite> sites;
    sites.reserve(static_cast<std::size_t>(n));
    try {
        for (Eigen::Index row = 0; row < n; ++row) {
            Eigen::VectorXd coefficients(dof);
            for (Eigen::Index d = 0; d < dof; ++d)
                coefficients(d) = weights((d + 1) * n + row);
            const Eigen::VectorXd x = training.row(row).transpose();
            const Eigen::VectorXd q_train = coordinates.coordinates(x);
            const Eigen::MatrixXd j_train = coordinates.jacobian(x);
            if (q_train.size() != coordinates.rank() ||
                j_train.rows() != coordinates.rank() || j_train.cols() != dof ||
                !q_train.allFinite() || !j_train.allFinite())
                return {};
            sites.push_back({q_train,
                             (j_train * coefficients).cast<long double>(),
                             static_cast<long double>(weights(row))});
        }
    } catch (const geometry::UndefinedInternalCoordinate&) {
        return {};
    }
    const long double c =
        1.0L / (static_cast<long double>(squared_exponential_->lengthScale()) *
                static_cast<long double>(squared_exponential_->lengthScale()));
    const long double magnitude =
        static_cast<long double>(squared_exponential_->magnitudeVariance());
    if (!(c > 0.0L) || !std::isfinite(c) || !std::isfinite(magnitude))
        return {};
    auto sites_ptr =
        std::make_shared<const std::vector<TrainingJetSite>>(std::move(sites));

    return [kernel = *this, sites = std::move(sites_ptr), dof, c,
            magnitude](const Eigen::VectorXd& position) -> HessianAction {
        if (position.size() != dof || !position.allFinite()) return {};
        const auto& chart_ref = kernel.chart();
        try {
            const Eigen::VectorXd q = chart_ref.coordinates(position);
            const Eigen::MatrixXd jacobian = chart_ref.jacobian(position);
            if (q.size() != chart_ref.rank() ||
                jacobian.rows() != chart_ref.rank() || jacobian.cols() != dof ||
                !q.allFinite() || !jacobian.allFinite())
                return {};

            struct QueryJetSite {
                ExtendedVector r;
                ExtendedVector b;
                ExtendedVector coefficient;
                long double kernel = 0.0L;
                long double scalar = 0.0L;
            };
            std::vector<QueryJetSite> query_sites;
            query_sites.reserve(sites->size());
            ExtendedVector gradient = ExtendedVector::Zero(q.size());
            for (const auto& site: *sites) {
                const ExtendedVector r =
                    (site.coordinates - q).cast<long double>();
                const long double k =
                    magnitude * std::exp(-0.5L * c * r.squaredNorm());
                const long double scalar =
                    site.energy_weight - c * r.dot(site.contraction);
                const ExtendedVector coefficient =
                    c * (r * scalar + site.contraction);
                gradient += k * coefficient;
                query_sites.push_back(
                    {r, site.contraction, coefficient, k, scalar});
            }
            return [kernel, position, jacobian,
                    query_sites = std::move(query_sites),
                    gradient = std::move(gradient), dof,
                    c](const Eigen::VectorXd& direction,
                       Eigen::VectorXd& action) {
                if (direction.size() != dof || !direction.allFinite())
                    return false;
                const ExtendedVector v =
                    (jacobian * direction).cast<long double>();
                ExtendedVector hessian = ExtendedVector::Zero(jacobian.rows());
                for (const auto& site: query_sites) {
                    hessian +=
                        site.kernel *
                        (c * site.r.dot(v) * site.coefficient -
                         c * site.scalar * v + c * c * site.r * v.dot(site.b));
                }
                ExtendedVector result =
                    jacobian.transpose().cast<long double>() * hessian;
                if (direction.norm() > 0.0) {
                    const auto& chart_ref = kernel.chart();
                    Eigen::MatrixXd curvature;
                    try {
                        curvature =
                            chart_ref.directionalJacobian(position, direction);
                    } catch (const geometry::UndefinedInternalCoordinate&) {
                        action.resize(0);
                        return false;
                    }
                    if (curvature.rows() != jacobian.rows() ||
                        curvature.cols() != jacobian.cols()) {
                        action.resize(0);
                        return false;
                    }
                    result +=
                        curvature.transpose().cast<long double>() * gradient;
                }
                const Eigen::VectorXd narrowed = result.cast<double>();
                if (!narrowed.allFinite()) {
                    action.resize(0);
                    return false;
                }
                action = narrowed;
                return true;
            };
        } catch (const geometry::UndefinedInternalCoordinate&) {
            return {};
        }
    };
}

KernelOperator::MeanHessianFunction Pullback::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    auto prepare = prepareMeanHessian(training, weights);
    if (!prepare) return {};
    return [prepare = std::move(prepare)](const Eigen::VectorXd& position,
                                          const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& action) {
        const auto apply = prepare(position);
        return static_cast<bool>(apply) && apply(direction, action);
    };
}

bool SpeciesEnvironmentKernel::meanHessianVector(
    const Coord& training, const Eigen::VectorXd& weights,
    const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
    Eigen::VectorXd& action) const
{
    // The contraction below is the squared-exponential Hermite jet. Matern
    // 5/2 does not share those second derivatives.
    if (matern52_) return false;
    const Eigen::Index n = training.rows(), dof = position.size();
    if (n <= 0 || dof <= 0 || training.cols() != dof ||
        weights.size() != n * (dof + 1) || direction.size() != dof ||
        !training.allFinite() || !weights.allFinite() ||
        !position.allFinite() || !direction.allFinite())
        return false;
    return applyMeanHessianBasis(*prepareMeanBasis(training, weights), position,
                                 direction, action);
}

KernelOperator::MeanHessianFunction
SpeciesEnvironmentKernel::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    if (matern52_) return {};
    const Eigen::Index dimensions = training.cols();
    return [kernel = *this, basis = prepareMeanBasis(training, weights),
            dimensions](const Eigen::VectorXd& position,
                        const Eigen::VectorXd& direction,
                        Eigen::VectorXd& action) {
        return position.size() == dimensions &&
               kernel.applyMeanHessianBasis(*basis, position, direction,
                                            action);
    };
}

bool SpeciesEnvironmentKernel::applyMeanHessianBasis(
    const MeanBasis& basis, const Eigen::VectorXd& position,
    const Eigen::VectorXd& direction, Eigen::VectorXd& action) const
{
    const Eigen::Index dof = position.size();
    if (dof <= 0 || direction.size() != dof || !position.allFinite() ||
        !direction.allFinite())
        return false;
    const auto query = descriptor_(position);
    if (validateEnvironments(query) != dof ||
        query.values.cols() != basis.values.cols())
        return false;
    const double norm = direction.norm();
    if (norm == 0.0) {
        action = Eigen::VectorXd::Zero(dof);
        return true;
    }
    const Eigen::VectorXd unit = direction / norm;
    const double coordinate_scale = position.cwiseAbs().maxCoeff() > 1.0
                                        ? position.cwiseAbs().maxCoeff()
                                        : 1.0;
    const double absolute_step =
        std::pow(std::numeric_limits<double>::epsilon(), 0.2);
    const double resolved_step =
        8.0 * std::numeric_limits<double>::epsilon() * coordinate_scale;
    const double step =
        absolute_step > resolved_step ? absolute_step : resolved_step;
    const auto minus2 = descriptor_(position - 2.0 * step * unit);
    const auto minus1 = descriptor_(position - step * unit);
    const auto plus1 = descriptor_(position + step * unit);
    const auto plus2 = descriptor_(position + 2.0 * step * unit);
    for (const auto* stencil: {&minus2, &minus1, &plus1, &plus2})
        if (validateEnvironments(*stencil) != dof ||
            stencil->atomic_numbers != query.atomic_numbers ||
            stencil->values.cols() != query.values.cols())
            return false;
    std::vector<ExtendedVector> partial(query.values.rows());
    execution_.forEach(query.values.rows(), [&](std::size_t a) {
        const int species = query.atomic_numbers[a];
        const auto found = length_scales_.find(species);
        const double length =
            found == length_scales_.end() ? 1.0 : found->second;
        const long double length_l = static_cast<long double>(length);
        if (!(length_l > 0.0L) || !std::isfinite(length_l)) {
            partial[a].resize(0);
            return;
        }
        const auto& jacobian = query.jacobians[a];
        if (plus1.jacobians[a].rows() != jacobian.rows() ||
            plus1.jacobians[a].cols() != jacobian.cols() ||
            minus1.jacobians[a].rows() != jacobian.rows() ||
            minus1.jacobians[a].cols() != jacobian.cols() ||
            plus2.jacobians[a].rows() != jacobian.rows() ||
            plus2.jacobians[a].cols() != jacobian.cols() ||
            minus2.jacobians[a].rows() != jacobian.rows() ||
            minus2.jacobians[a].cols() != jacobian.cols() ||
            !jacobian.allFinite() || !plus1.jacobians[a].allFinite() ||
            !minus1.jacobians[a].allFinite() ||
            !plus2.jacobians[a].allFinite() ||
            !minus2.jacobians[a].allFinite()) {
            partial[a].resize(0);
            return;
        }
        const Eigen::VectorXd rate = jacobian.transpose() * direction;
        ExtendedVector gradient = ExtendedVector::Zero(query.values.cols());
        ExtendedVector hessian = ExtendedVector::Zero(query.values.cols());
        const long double inverse_variance = 1.0L / (length_l * length_l);
        for (Eigen::Index term = 0; term < basis.values.rows(); ++term) {
            if (basis.species[term] != species) continue;
            if (!accumulateGaussianHermiteJet(
                    (basis.values.row(term) - query.values.row(a)).transpose(),
                    basis.force_weights.row(term).transpose(), rate,
                    basis.energy_weights(term), inverse_variance,
                    static_cast<long double>(magnitude_variance_), gradient,
                    hessian)) {
                partial[a].resize(0);
                return;
            }
        }
        const Eigen::MatrixXd curvature =
            (norm / (12.0 * step)) *
            (8.0 * (plus1.jacobians[a] - minus1.jacobians[a]) -
             (plus2.jacobians[a] - minus2.jacobians[a]));
        partial[a] = jacobian.cast<long double>() * hessian +
                     curvature.cast<long double>() * gradient;
    });
    ExtendedVector result = ExtendedVector::Zero(dof);
    for (const auto& contribution: partial) {
        if (contribution.size() != dof) return false;
        result += contribution;
    }
    const Eigen::VectorXd narrowed = result.cast<double>();
    if (!narrowed.allFinite()) {
        action.resize(0);
        return false;
    }
    action = narrowed;
    return true;
}

Eigen::VectorXd KernelOperator::jointEnergyGradientDiagonal(
    const Eigen::MatrixXd& positions) const
{
    if (positions.cols() <= 0 || !positions.allFinite())
        throw std::invalid_argument(
            "kernel operator positions have invalid shape or values");
    const Eigen::Index count = positions.rows();
    const Eigen::Index channels = positions.cols() + 1;
    Eigen::VectorXd diagonal(count * channels);
    const auto prepared = prepareJointCovarianceTiles(positions);
    for (Eigen::Index row = 0; row < count; ++row) {
        const Eigen::MatrixXd self =
            prepared
                ? prepared(row, row)
                : jointEnergyGradientCovariance(positions.middleRows(row, 1));
        if (self.rows() != channels || self.cols() != channels ||
            (self.size() != 0 && !self.allFinite()))
            throw std::invalid_argument("invalid joint covariance self block");
        for (Eigen::Index channel = 0; channel < channels; ++channel)
            diagonal(channel * count + row) = self(channel, channel);
    }
    return diagonal;
}

Eigen::VectorXd KernelOperator::energyDiagonal(
    const Eigen::MatrixXd& positions) const
{
    if (positions.cols() <= 0 || !positions.allFinite())
        throw std::invalid_argument(
            "kernel operator positions have invalid shape or values");
    Eigen::VectorXd result(positions.rows());
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Eigen::MatrixXd point = positions.middleRows(row, 1);
        const Eigen::MatrixXd block = covarianceBlock(point, point, -1, -1);
        if (block.rows() != 1 || block.cols() != 1 || !block.allFinite())
            throw std::invalid_argument("invalid energy covariance diagonal");
        result(row) = block(0, 0);
    }
    return result;
}

Eigen::MatrixXd KernelOperator::energyCorrelationDistances(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    if (left_positions.cols() <= 0 || right_positions.cols() <= 0 ||
        left_positions.cols() != right_positions.cols() ||
        !left_positions.allFinite() || !right_positions.allFinite()) {
        throw std::invalid_argument(
            "kernel operator positions have invalid shape or values");
    }
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Constant(left_positions.rows(), right_positions.rows(),
                                  std::numeric_limits<double>::infinity());
    if (left_positions.rows() == 0 || right_positions.rows() == 0)
        return result;
    const Eigen::VectorXd left_variance = energyDiagonal(left_positions);
    const Eigen::VectorXd right_variance = energyDiagonal(right_positions);
    const Eigen::MatrixXd covariance =
        covarianceBlock(left_positions, right_positions, -1, -1);
    if (covariance.rows() != result.rows() ||
        covariance.cols() != result.cols()) {
        throw std::invalid_argument(
            "kernel operator positions have invalid shape or values");
    }
    for (Eigen::Index i = 0; i < result.rows(); ++i) {
        if (!(left_variance(i) > 0.0) || !std::isfinite(left_variance(i)))
            continue;
        for (Eigen::Index j = 0; j < result.cols(); ++j) {
            if (!(right_variance(j) > 0.0) || !std::isfinite(right_variance(j)))
                continue;
            const double covariance_ij = covariance(i, j);
            if (!std::isfinite(covariance_ij))
                throw std::invalid_argument(
                    "kernel operator positions have invalid shape or values");
            if (!(covariance_ij > 0.0)) continue;
            // Strip the powers of two before the logs. log(cov) - log(var)
            // cancels the exponent of an extreme scale and loses about an
            // ulp of that exponent, which moves sqrt(-2 log rho) by more
            // than 1e-14. The mantissa logs stay O(1).
            int exp_c = 0;
            int exp_l = 0;
            int exp_r = 0;
            const double mant_c = std::frexp(covariance_ij, &exp_c);
            const double mant_l = std::frexp(left_variance(i), &exp_l);
            const double mant_r = std::frexp(right_variance(j), &exp_r);
            if (!(mant_c > 0.0) || !(mant_l > 0.0) || !(mant_r > 0.0)) continue;
            const double log_correlation =
                std::log(mant_c) - 0.5 * std::log(mant_l) -
                0.5 * std::log(mant_r) +
                (static_cast<double>(exp_c) -
                 0.5 * static_cast<double>(exp_l + exp_r)) *
                    std::log(2.0);
            if (!std::isfinite(log_correlation)) continue;
            result(i, j) = log_correlation >= 0.0
                               ? 0.0
                               : std::sqrt(-2.0 * log_correlation);
        }
    }
    return result;
}

Eigen::MatrixXd KernelOperator::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    if (left_positions.cols() != right_positions.cols() ||
        left_positions.cols() <= 0 || !left_positions.allFinite() ||
        !right_positions.allFinite()) {
        throw std::invalid_argument(
            "kernel operator positions have invalid shape or values");
    }
    const Eigen::Index n_left = left_positions.rows();
    const Eigen::Index n_right = right_positions.rows();
    const Eigen::Index dimensions = left_positions.cols();
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(n_left * (dimensions + 1),
                                                   n_right * (dimensions + 1));
    for (Eigen::Index left_channel = -1; left_channel < dimensions;
         ++left_channel) {
        const Eigen::Index row0 = channelOffset(left_channel, n_left);
        for (Eigen::Index right_channel = -1; right_channel < dimensions;
             ++right_channel) {
            const Eigen::Index col0 = channelOffset(right_channel, n_right);
            const Eigen::MatrixXd block = covarianceBlock(
                left_positions, right_positions, left_channel, right_channel);
            if (block.rows() != n_left || block.cols() != n_right ||
                (block.size() != 0 && !block.allFinite()))
                throw std::invalid_argument("invalid joint covariance block");
            result.block(row0, col0, n_left, n_right) = block;
        }
    }
    return result;
}

Eigen::MatrixXd KernelOperator::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    return jointEnergyGradientCrossCovariance(positions, positions);
}

Eigen::VectorXd KernelOperator::applyJointCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions,
    const Eigen::VectorXd& weights) const
{
    if (left_positions.cols() <= 0 || right_positions.cols() <= 0 ||
        left_positions.cols() != right_positions.cols() ||
        !left_positions.allFinite() || !right_positions.allFinite() ||
        weights.size() !=
            right_positions.rows() * (right_positions.cols() + 1) ||
        !weights.allFinite())
        throw std::invalid_argument("invalid joint covariance product inputs");
    if (left_positions.rows() == 0 || right_positions.rows() == 0)
        return Eigen::VectorXd::Zero(left_positions.rows() *
                                     (left_positions.cols() + 1));
    return jointEnergyGradientCrossCovariance(left_positions, right_positions) *
           weights;
}

Sum::Sum(std::vector<std::shared_ptr<const KernelOperator>> summands)
    : summands_(std::move(summands))
{
    if (summands_.empty()) {
        throw std::invalid_argument("sum kernel requires at least one summand");
    }
    for (const auto& summand: summands_) {
        if (!summand) {
            throw std::invalid_argument("sum kernel rejects a null summand");
        }
    }
}

KernelOperator::JointCovarianceTileFunction Sum::prepareJointCovarianceTiles(
    const Eigen::MatrixXd& positions) const
{
    std::vector<JointCovarianceTileFunction> tiles;
    tiles.reserve(summands_.size());
    std::shared_ptr<const Eigen::MatrixXd> fallback_positions;
    for (const auto& kernel: summands_) {
        auto prepared = kernel->prepareJointCovarianceTiles(positions);
        if (!prepared) {
            if (!fallback_positions)
                fallback_positions =
                    std::make_shared<const Eigen::MatrixXd>(positions);
            prepared = [kernel, rows = fallback_positions](
                           Eigen::Index i, Eigen::Index j) -> Eigen::MatrixXd {
                if (i < 0 || j < 0 || i >= rows->rows() || j >= rows->rows())
                    throw std::out_of_range(
                        "sum covariance tile index is invalid");
                return kernel->jointEnergyGradientCrossCovariance(
                    rows->middleRows(i, 1), rows->middleRows(j, 1));
            };
        }
        tiles.push_back(std::move(prepared));
    }
    return [tiles = std::move(tiles)](Eigen::Index i, Eigen::Index j) {
        Eigen::MatrixXd result = tiles.front()(i, j);
        for (std::size_t k = 1; k < tiles.size(); ++k) {
            const Eigen::MatrixXd term = tiles[k](i, j);
            requireMatchingShape(result, term, "sum kernel joint covariances");
            result += term;
        }
        return result;
    };
}

Eigen::VectorXd Sum::energyDiagonal(const Eigen::MatrixXd& positions) const
{
    Eigen::VectorXd result = summands_.front()->energyDiagonal(positions);
    for (std::size_t i = 1; i < summands_.size(); ++i) {
        const Eigen::VectorXd term = summands_[i]->energyDiagonal(positions);
        if (term.size() != result.size())
            throw std::invalid_argument(
                "sum kernel energy diagonals have mismatched shape");
        result += term;
    }
    return result;
}

Eigen::MatrixXd Sum::covarianceBlock(const Eigen::MatrixXd& left_positions,
                                     const Eigen::MatrixXd& right_positions,
                                     Eigen::Index left_channel,
                                     Eigen::Index right_channel) const
{
    Eigen::MatrixXd result = summands_.front()->covarianceBlock(
        left_positions, right_positions, left_channel, right_channel);
    for (std::size_t i = 1; i < summands_.size(); ++i) {
        const Eigen::MatrixXd block = summands_[i]->covarianceBlock(
            left_positions, right_positions, left_channel, right_channel);
        requireMatchingShape(result, block, "sum kernel covariance blocks");
        result += block;
    }
    return result;
}

Eigen::MatrixXd Sum::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    Eigen::MatrixXd result =
        summands_.front()->jointEnergyGradientCrossCovariance(left_positions,
                                                              right_positions);
    for (std::size_t i = 1; i < summands_.size(); ++i) {
        const Eigen::MatrixXd term =
            summands_[i]->jointEnergyGradientCrossCovariance(left_positions,
                                                             right_positions);
        requireMatchingShape(result, term, "sum kernel joint covariances");
        result += term;
    }
    return result;
}

Eigen::VectorXd Sum::applyJointCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions,
    const Eigen::VectorXd& weights) const
{
    Eigen::VectorXd result = summands_.front()->applyJointCrossCovariance(
        left_positions, right_positions, weights);
    for (std::size_t i = 1; i < summands_.size(); ++i) {
        const Eigen::VectorXd term = summands_[i]->applyJointCrossCovariance(
            left_positions, right_positions, weights);
        if (term.size() != result.size())
            throw std::invalid_argument(
                "sum kernel products have mismatched shape");
        result += term;
    }
    return result;
}

Scaled::Scaled(std::shared_ptr<const KernelOperator> child, double scale)
    : child_(std::move(child)), scale_(scale)
{
    if (!child_)
        throw std::invalid_argument("scaled kernel requires a non-null child");
    if (!std::isfinite(scale_) || scale_ < 0.0)
        throw std::invalid_argument(
            "scaled kernel requires a finite nonnegative scale");
}

KernelOperator::JointCovarianceTileFunction Scaled::prepareJointCovarianceTiles(
    const Eigen::MatrixXd& positions) const
{
    auto tile = child_->prepareJointCovarianceTiles(positions);
    if (!tile) {
        auto rows = std::make_shared<const Eigen::MatrixXd>(positions);
        tile = [child = child_, rows](Eigen::Index i,
                                      Eigen::Index j) -> Eigen::MatrixXd {
            if (i < 0 || j < 0 || i >= rows->rows() || j >= rows->rows())
                throw std::out_of_range(
                    "scaled covariance tile index is invalid");
            return child->jointEnergyGradientCrossCovariance(
                rows->middleRows(i, 1), rows->middleRows(j, 1));
        };
    }
    const double s = scale_;
    return [tile = std::move(tile), s](Eigen::Index i, Eigen::Index j) {
        Eigen::MatrixXd value = tile(i, j);
        if (s == 0.0)
            value.setZero();
        else
            value *= s;
        return value;
    };
}

KernelOperator::CrossCovarianceFunction Scaled::prepareCrossCovariance(
    const Eigen::MatrixXd& training) const
{
    auto inner = makeKernelCrossCovariance(child_, training);
    const double s = scale_;
    return [inner = std::move(inner),
            s](const Eigen::MatrixXd& query) -> Eigen::MatrixXd {
        Eigen::MatrixXd value = inner(query);
        if (s == 0.0)
            value.setZero();
        else
            value *= s;
        return value;
    };
}

KernelOperator::MeanFunction Scaled::prepareMean(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    auto inner = makeKernelMean(child_, training, weights);
    const double s = scale_;
    return [inner = std::move(inner),
            s](const Eigen::MatrixXd& query) -> Eigen::VectorXd {
        Eigen::VectorXd value = inner(query);
        if (s == 0.0) return Eigen::VectorXd::Zero(value.size());
        const ExtendedVector scaled =
            value.cast<long double>() * static_cast<long double>(s);
        const Eigen::VectorXd result = scaled.cast<double>();
        if (!result.allFinite())
            throw std::invalid_argument("invalid fitted kernel mean");
        return result;
    };
}

KernelOperator::MeanHessianFunction Scaled::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    auto inner = makeAnalyticKernelMeanHessianVector(child_, training, weights);
    if (!inner) return {};
    const double s = scale_;
    return [inner = std::move(inner), s](const Eigen::VectorXd& position,
                                         const Eigen::VectorXd& direction,
                                         Eigen::VectorXd& action) {
        if (!inner(position, direction, action)) return false;
        if (s == 0.0) {
            action.setZero();
            return true;
        }
        const Eigen::VectorXd narrowed =
            (action.cast<long double>() * static_cast<long double>(s))
                .cast<double>();
        if (!narrowed.allFinite()) {
            action.resize(0);
            return false;
        }
        action = narrowed;
        return true;
    };
}

KernelOperator::MeanHessianPreparation Scaled::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    auto inner = child_->prepareMeanHessian(training, weights);
    if (!inner) return {};
    const double s = scale_;
    return [inner = std::move(inner),
            s](const Eigen::VectorXd& position) -> HessianAction {
        auto apply = inner(position);
        if (!apply) return {};
        return [apply = std::move(apply), s](const Eigen::VectorXd& direction,
                                             Eigen::VectorXd& action) {
            if (!apply(direction, action)) return false;
            if (s == 0.0) {
                action.setZero();
                return true;
            }
            const Eigen::VectorXd narrowed =
                (action.cast<long double>() * static_cast<long double>(s))
                    .cast<double>();
            if (!narrowed.allFinite()) {
                action.resize(0);
                return false;
            }
            action = narrowed;
            return true;
        };
    };
}

bool Scaled::meanHessianVector(const Coord& training,
                               const Eigen::VectorXd& weights,
                               const Eigen::VectorXd& position,
                               const Eigen::VectorXd& direction,
                               Eigen::VectorXd& action) const
{
    if (!child_->meanHessianVector(training, weights, position, direction,
                                   action))
        return false;
    if (scale_ == 0.0) {
        action.setZero();
        return true;
    }
    const Eigen::VectorXd narrowed =
        (action.cast<long double>() * static_cast<long double>(scale_))
            .cast<double>();
    if (!narrowed.allFinite()) {
        action.resize(0);
        return false;
    }
    action = narrowed;
    return true;
}

KernelOperator::MeanCurvature Scaled::meanCurvature() const noexcept
{
    return child_->meanCurvature();
}

Eigen::VectorXd Scaled::energyDiagonal(const Eigen::MatrixXd& positions) const
{
    Eigen::VectorXd value = child_->energyDiagonal(positions);
    if (scale_ == 0.0) return Eigen::VectorXd::Zero(value.size());
    return scale_ * value;
}

Eigen::MatrixXd Scaled::covarianceBlock(const Eigen::MatrixXd& left_positions,
                                        const Eigen::MatrixXd& right_positions,
                                        Eigen::Index left_channel,
                                        Eigen::Index right_channel) const
{
    Eigen::MatrixXd value = child_->covarianceBlock(
        left_positions, right_positions, left_channel, right_channel);
    if (scale_ == 0.0)
        value.setZero();
    else
        value *= scale_;
    return value;
}

Eigen::MatrixXd Scaled::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    Eigen::MatrixXd value = child_->jointEnergyGradientCrossCovariance(
        left_positions, right_positions);
    if (scale_ == 0.0)
        value.setZero();
    else
        value *= scale_;
    return value;
}

Eigen::MatrixXd Scaled::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    Eigen::MatrixXd value = child_->jointEnergyGradientCovariance(positions);
    if (scale_ == 0.0)
        value.setZero();
    else
        value *= scale_;
    return value;
}
Eigen::VectorXd Scaled::applyJointCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions,
    const Eigen::VectorXd& weights) const
{
    Eigen::VectorXd value = child_->applyJointCrossCovariance(
        left_positions, right_positions, weights);
    if (scale_ == 0.0) return Eigen::VectorXd::Zero(value.size());
    const Eigen::VectorXd scaled =
        (value.cast<long double>() * static_cast<long double>(scale_))
            .cast<double>();
    if (!scaled.allFinite())
        throw std::invalid_argument("invalid joint covariance product inputs");
    return scaled;
}

Pullback::Pullback(std::shared_ptr<const geometry::CoordinateChart> chart,
                   double magnitude_variance, double length_scale)
    : squared_exponential_(std::make_shared<ManifoldEnergyForceKernel>(
          std::move(chart), magnitude_variance, length_scale))
{
}

Pullback::Pullback(
    std::shared_ptr<const ManifoldEnergyForceKernel> squared_exponential)
    : squared_exponential_(std::move(squared_exponential))
{
    if (!squared_exponential_) {
        throw std::invalid_argument(
            "pullback requires a squared-exponential chart kernel");
    }
}

KernelOperator::JointCovarianceTileFunction
Pullback::prepareJointCovarianceTiles(const Eigen::MatrixXd& positions) const
{
    return squared_exponential_->prepareJointCovarianceTiles(positions);
}

Eigen::VectorXd Pullback::energyDiagonal(const Eigen::MatrixXd& positions) const
{
    if (positions.cols() != chart().anchor().size() || !positions.allFinite())
        throw std::invalid_argument(
            "manifold covariance positions have invalid shape or values");
    const Eigen::Index dof = positions.cols();
    const auto& coordinates = chart();
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Eigen::VectorXd cartesian = positions.row(row).transpose();
        const Eigen::VectorXd q = coordinates.coordinates(cartesian);
        const Eigen::MatrixXd jacobian = coordinates.jacobian(cartesian);
        if (q.size() != coordinates.rank() ||
            jacobian.rows() != coordinates.rank() || jacobian.cols() != dof ||
            !q.allFinite() || !jacobian.allFinite()) {
            throw std::runtime_error(
                "manifold covariance coordinate evaluation is invalid");
        }
    }
    using Derivative = ManifoldEnergyForceKernel::Derivative;
    const auto derivative = squared_exponential_->derivative();
    const double value = derivative == Derivative::LogLengthScale ||
                                 derivative == Derivative::LogLengthScale2
                             ? 0.0
                             : squared_exponential_->magnitudeVariance();
    if (!std::isfinite(value))
        throw std::runtime_error(
            "manifold covariance coordinate evaluation is invalid");
    return Eigen::VectorXd::Constant(positions.rows(), value);
}

Eigen::MatrixXd Pullback::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    return squared_exponential_->covarianceBlock(
        left_positions, right_positions, left_channel, right_channel);
}

Eigen::MatrixXd Pullback::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    return squared_exponential_->jointEnergyGradientCrossCovariance(
        left_positions, right_positions);
}

Eigen::MatrixXd Pullback::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    return squared_exponential_->jointEnergyGradientCovariance(positions);
}

Project::Project(std::shared_ptr<const geometry::InternalCoordinateChart> chart)
    : constrained_(std::move(chart))
{
}

Project::Project(ConstrainedChartCovariance constrained)
    : constrained_(std::move(constrained))
{
}

Eigen::MatrixXd Project::apply(const Eigen::MatrixXd& K_q) const
{
    return constrained_.projectLatent(K_q);
}

Eigen::MatrixXd Project::applyField(const Eigen::MatrixXd& K_q,
                                    Eigen::Index n_points) const
{
    return constrained_.projectLatentField(K_q, n_points);
}

double Project::ambientVariance(const Eigen::MatrixXd& K_q,
                                const Eigen::VectorXd& v) const
{
    return constrained_.ambientVariance(K_q, v);
}

Kronecker::Kronecker(Eigen::MatrixXd gram) : gram_(std::move(gram))
{
    requireFiniteSquare(gram_, "kronecker gram");
}

Kronecker Kronecker::identity(Eigen::Index dimension)
{
    if (dimension <= 0) {
        throw std::invalid_argument(
            "kronecker identity requires a positive dimension");
    }
    return Kronecker(Eigen::MatrixXd::Identity(dimension, dimension));
}

Eigen::MatrixXd Kronecker::apply(const Eigen::MatrixXd& scalar_kernel) const
{
    requireFiniteSquare(scalar_kernel, "kronecker scalar kernel");
    const Eigen::Index n = scalar_kernel.rows();
    const Eigen::Index m = gram_.rows();
    Eigen::MatrixXd result(n * m, n * m);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            result.block(i * m, j * m, m, m) = scalar_kernel(i, j) * gram_;
        }
    }
    return result;
}

GeodesicHeat::GeodesicHeat(
    std::shared_ptr<const GeodesicHeatEnergyForceKernel> kernel)
    : kernel_(std::move(kernel))
{
    if (!kernel_) {
        throw std::invalid_argument(
            "geodesic heat operator requires a heat kernel");
    }
}

Eigen::VectorXd GeodesicHeat::energyDiagonal(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = kernel_->dimensions();
    if (positions.cols() < dimensions || !positions.allFinite())
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    const Eigen::VectorXd diagonal =
        kernel_->energyDiagonal(positions.leftCols(dimensions));
    if (diagonal.size() != positions.rows() ||
        (diagonal.size() != 0 && !diagonal.allFinite()))
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    return diagonal;
}

Eigen::MatrixXd GeodesicHeat::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const Eigen::Index dimensions = kernel_->dimensions();
    const Eigen::Index ambient = left_positions.cols();
    if (ambient != right_positions.cols() || ambient < dimensions ||
        !left_positions.allFinite() || !right_positions.allFinite()) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    }
    if (left_channel < -1 || left_channel >= ambient || right_channel < -1 ||
        right_channel >= ambient) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    }
    if (left_channel >= dimensions || right_channel >= dimensions)
        return Eigen::MatrixXd::Zero(left_positions.rows(),
                                     right_positions.rows());
    const Coord left = left_positions.leftCols(dimensions);
    const Coord right = right_positions.leftCols(dimensions);
    const Eigen::MatrixXd block =
        kernel_->covarianceBlock(left, right, left_channel, right_channel);
    if (block.rows() != left_positions.rows() ||
        block.cols() != right_positions.rows() ||
        (block.size() != 0 && !block.allFinite())) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    }
    return block;
}

Eigen::MatrixXd GeodesicHeat::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    const Eigen::Index dimensions = kernel_->dimensions();
    const Eigen::Index ambient = left_positions.cols();
    if (ambient != right_positions.cols() || ambient < dimensions ||
        !left_positions.allFinite() || !right_positions.allFinite()) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    }
    const Coord left = left_positions.leftCols(dimensions);
    const Coord right = right_positions.leftCols(dimensions);
    const Eigen::MatrixXd core =
        kernel_->jointEnergyGradientCrossCovariance(left, right);
    const Eigen::Index core_rows = left_positions.rows() * (dimensions + 1);
    const Eigen::Index core_cols = right_positions.rows() * (dimensions + 1);
    if (core.rows() != core_rows || core.cols() != core_cols ||
        (core.size() != 0 && !core.allFinite())) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    }
    if (ambient == dimensions) return core;
    // Extra Cartesian channels follow the embedded [E; G] block.
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(left_positions.rows() * (ambient + 1),
                              right_positions.rows() * (ambient + 1));
    result.topLeftCorner(core_rows, core_cols) = core;
    return result;
}

Eigen::MatrixXd GeodesicHeat::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    return jointEnergyGradientCrossCovariance(positions, positions);
}

}  // namespace gpr
