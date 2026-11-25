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
#include "Matern52.h"
#include "RadialMeanHessian.h"
#include "SexpatCF.h"
#include "SpeciesEnvironmentKernel.h"

namespace gpr {

namespace {

using ExtendedVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
using ExtendedMatrix =
    Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;

// The Gaussian is differentiated analytically before any Cartesian pullback.
// Training gradient coefficients enter through the descriptor Jacobian once.
void accumulateGaussianHermiteJet(const Eigen::VectorXd& delta,
                                  const Eigen::VectorXd& contraction,
                                  const Eigen::VectorXd& rate,
                                  double energy_weight, double inverse_variance,
                                  double magnitude, ExtendedVector& gradient,
                                  ExtendedVector& action)
{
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
    requireFittedKernel(kernel, training, weights,
                        "invalid fitted kernel derivative");
    if (auto prepare = kernel->prepareMeanHessian(training, weights)) {
        return [prepare = std::move(prepare)](const Eigen::VectorXd& position,
                                              const Eigen::VectorXd& direction,
                                              Eigen::VectorXd& action) {
            const auto apply = prepare(position);
            return apply && apply(direction, action);
        };
    }
    if (auto prepared = kernel->prepareMeanHessianVector(training, weights))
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
            std::vector<RefusalAwareHessianAction> actions;
            actions.reserve(terms.size());
            bool query_failed = false;
            for (const auto& term: terms) {
                bool child_refused = false;
                auto action = term.prepare(position, child_refused);
                if (child_refused) exact_refusal = true;
                if (!action) {
                    query_failed = true;
                    if (term.has_exact_or_refusal || any_exact_or_refusal)
                        exact_refusal = true;
                } else {
                    actions.push_back(std::move(action));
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
                for (const auto& apply: actions) {
                    Eigen::VectorXd term;
                    bool child_refused = false;
                    if (!apply(direction, term, child_refused) ||
                        term.size() != dof || !term.allFinite()) {
                        failed = true;
                        if (child_refused || any_exact_or_refusal)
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
    const auto* pullback = dynamic_cast<const Pullback*>(kernel.get());
    const bool leaf_refuses =
        dynamic_cast<const Matern52*>(kernel.get()) != nullptr ||
        dynamic_cast<const Sexpat*>(kernel.get()) != nullptr ||
        (pullback != nullptr &&
         pullback->squaredExponential().derivative() !=
             ManifoldEnergyForceKernel::Derivative::Value) ||
        static_cast<bool>(kernel->prepareMeanHessianMatrix(training, weights));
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
            if (direction.size() != dof || !direction.allFinite() ||
                !fitted(position, direction, result) || result.size() != dof ||
                !result.allFinite()) {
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
    if (auto dense = kernel->prepareMeanHessianMatrix(training, weights))
        return dense;
    return [prepare = makeKernelMeanHessian(kernel, training, weights)](
               const Eigen::VectorXd& position, Eigen::MatrixXd& hessian) {
        const auto action = prepare(position);
        if (!action) return false;
        const Eigen::Index dof = position.size();
        hessian.resize(dof, dof);
        Eigen::VectorXd column;
        for (Eigen::Index j = 0; j < dof; ++j) {
            if (!action(Eigen::VectorXd::Unit(dof, j), column) ||
                column.size() != dof)
                return false;
            hessian.col(j) = column;
        }
        return hessian.allFinite();
    };
}

namespace radial {

std::shared_ptr<const AffineChartMeanHessian> AffineChartMeanHessian::make(
    Profile profile, double variance, double length,
    const geometry::CoordinateChart& chart, const Eigen::MatrixXd& training,
    const Eigen::VectorXd& weights)
{
    const auto* affine =
        dynamic_cast<const geometry::AffineCoordinateChart*>(&chart);
    const Eigen::Index n = training.rows(), dof = training.cols();
    if (affine == nullptr || n <= 0 || dof != affine->anchor().size() ||
        weights.size() != n * (dof + 1) || !training.allFinite() ||
        !weights.allFinite() || !(variance > 0.0) || !(length > 0.0))
        return nullptr;
    const Eigen::MatrixXd& basis = affine->tangentBasis();
    const Eigen::MatrixXd centres =
        (training.rowwise() - affine->anchor().transpose()) * basis;
    const Eigen::MatrixXd gradient_weights =
        Eigen::Map<const Eigen::MatrixXd>(weights.data() + n, n, dof);
    return std::shared_ptr<const AffineChartMeanHessian>(
        new AffineChartMeanHessian(
            ChartMeanHessian(profile, variance, length, centres,
                             weights.head(n), gradient_weights * basis),
            basis, affine->anchor()));
}

bool AffineChartMeanHessian::query(const Eigen::VectorXd& position,
                                   ChartMeanHessian::Query& prepared) const
{
    if (position.size() != anchor_.size() || !position.allFinite())
        return false;
    return hessian_.prepare(basis_.transpose() * (position - anchor_),
                            prepared);
}

KernelOperator::HessianAction AffineChartMeanHessian::action(
    const Eigen::VectorXd& position) const
{
    auto prepared = std::make_shared<ChartMeanHessian::Query>();
    if (!query(position, *prepared)) return {};
    return [self = shared_from_this(),
            prepared = std::shared_ptr<const ChartMeanHessian::Query>(
                std::move(prepared))](const Eigen::VectorXd& direction,
                                      Eigen::VectorXd& action) {
        if (direction.size() != self->anchor_.size() || !direction.allFinite())
            return false;
        Eigen::VectorXd chart_action;
        self->hessian_.apply(*prepared, self->basis_.transpose() * direction,
                             chart_action);
        action.noalias() = self->basis_ * chart_action;
        return action.allFinite();
    };
}

bool AffineChartMeanHessian::dense(const Eigen::VectorXd& position,
                                   Eigen::MatrixXd& hessian) const
{
    ChartMeanHessian::Query prepared;
    if (!query(position, prepared)) return false;
    Eigen::MatrixXd chart_hessian;
    hessian_.dense(prepared, chart_hessian);
    hessian.noalias() = basis_ * (chart_hessian * basis_.transpose());
    return hessian.allFinite();
}

KernelOperator::MeanHessianPreparation affineMeanHessian(
    std::shared_ptr<const AffineChartMeanHessian> expansion)
{
    if (!expansion) return {};
    return [expansion = std::move(expansion)](const Eigen::VectorXd& position) {
        return expansion->action(position);
    };
}

KernelOperator::MeanHessianFunction affineMeanHessianVector(
    std::shared_ptr<const AffineChartMeanHessian> expansion)
{
    if (!expansion) return {};
    return [expansion = std::move(expansion)](const Eigen::VectorXd& position,
                                              const Eigen::VectorXd& direction,
                                              Eigen::VectorXd& action) {
        const auto apply = expansion->action(position);
        return apply && apply(direction, action);
    };
}

KernelOperator::MeanHessianMatrixFunction affineMeanHessianMatrix(
    std::shared_ptr<const AffineChartMeanHessian> expansion)
{
    if (!expansion) return {};
    return [expansion = std::move(expansion)](const Eigen::VectorXd& position,
                                              Eigen::MatrixXd& hessian) {
        return expansion->dense(position, hessian);
    };
}

}  // namespace radial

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
        auto term = makeAnalyticKernelMeanHessian(kernel, training, weights);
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

KernelOperator::MeanHessianMatrixFunction Sum::prepareMeanHessianMatrix(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    // Exact only when every summand prepares its own dense Hessian. A
    // generic wrapper would mark the sum exact.
    if (training.cols() <= 0 || !training.allFinite() ||
        weights.size() != training.rows() * (training.cols() + 1) ||
        !weights.allFinite())
        throw std::invalid_argument("invalid fitted kernel Hessian");
    std::vector<MeanHessianMatrixFunction> terms;
    terms.reserve(summands_.size());
    for (const auto& kernel: summands_) {
        if (!kernel)
            throw std::invalid_argument("invalid fitted kernel Hessian");
        auto dense = kernel->prepareMeanHessianMatrix(training, weights);
        if (!dense) return {};
        terms.push_back(std::move(dense));
    }
    return [terms = std::move(terms), dof = training.cols()](
               const Eigen::VectorXd& position, Eigen::MatrixXd& hessian) {
        if (position.size() != dof || !position.allFinite()) return false;
        hessian = Eigen::MatrixXd::Zero(dof, dof);
        Eigen::MatrixXd term;
        for (const auto& evaluate: terms) {
            if (!evaluate(position, term) || term.rows() != dof ||
                term.cols() != dof)
                return false;
            hessian += term;
        }
        return hessian.allFinite();
    };
}

namespace {

std::shared_ptr<const radial::AffineChartMeanHessian> pullbackExpansion(
    const ManifoldEnergyForceKernel& kernel, const Eigen::MatrixXd& training,
    const Eigen::VectorXd& weights)
{
    if (kernel.derivative() != ManifoldEnergyForceKernel::Derivative::Value)
        return nullptr;
    return radial::AffineChartMeanHessian::make(
        radial::Profile::SquaredExponential, kernel.magnitudeVariance(),
        kernel.lengthScale(), kernel.chart(), training, weights);
}

}  // namespace

KernelOperator::MeanHessianPreparation Pullback::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    return radial::affineMeanHessian(
        pullbackExpansion(*squared_exponential_, training, weights));
}

KernelOperator::MeanHessianFunction Pullback::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    return radial::affineMeanHessianVector(
        pullbackExpansion(*squared_exponential_, training, weights));
}

KernelOperator::MeanHessianMatrixFunction Pullback::prepareMeanHessianMatrix(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    return radial::affineMeanHessianMatrix(
        pullbackExpansion(*squared_exponential_, training, weights));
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
    if (n <= 0 || dof <= 0 || training.cols() != dof ||
        weights.size() != n * (dof + 1) || direction.size() != dof ||
        !training.allFinite() || !weights.allFinite() ||
        !position.allFinite() || !direction.allFinite() ||
        squared_exponential_->derivative() !=
            ManifoldEnergyForceKernel::Derivative::Value)
        return false;
    const auto& coordinates = chart();
    const Eigen::VectorXd q = coordinates.coordinates(position);
    const Eigen::MatrixXd jacobian = coordinates.jacobian(position);
    const Eigen::VectorXd rate = jacobian * direction;
    ExtendedVector gradient = ExtendedVector::Zero(q.size());
    ExtendedVector hessian = ExtendedVector::Zero(q.size());
    for (Eigen::Index row = 0; row < n; ++row) {
        Eigen::VectorXd coefficients(dof);
        for (Eigen::Index d = 0; d < dof; ++d)
            coefficients(d) = weights((d + 1) * n + row);
        const Eigen::VectorXd x = training.row(row).transpose();
        accumulateGaussianHermiteJet(
            coordinates.coordinates(x) - q,
            coordinates.jacobian(x) * coefficients, rate, weights(row),
            1.0 / std::pow(squared_exponential_->lengthScale(), 2),
            squared_exponential_->magnitudeVariance(), gradient, hessian);
    }
    ExtendedVector result = jacobian.transpose().cast<long double>() * hessian;
    // A chart that does not implement directionalJacobian refuses: an empty
    // default is not a request to difference the Jacobian. An affine chart
    // implements it and returns zero.
    if (direction.norm() > 0.0) {
        if (!coordinates.providesDirectionalJacobian()) {
            action.resize(0);
            return false;
        }
        Eigen::MatrixXd curvature;
        try {
            curvature = coordinates.directionalJacobian(position, direction);
        } catch (const geometry::UndefinedInternalCoordinate&) {
            action.resize(0);
            return false;
        }
        if (curvature.rows() != jacobian.rows() ||
            curvature.cols() != jacobian.cols()) {
            action.resize(0);
            return false;
        }
        result += curvature.transpose().cast<long double>() * gradient;
    }
    action = result.cast<double>();
    return action.allFinite();
}

bool SpeciesEnvironmentKernel::meanHessianVector(
    const Coord& training, const Eigen::VectorXd& weights,
    const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
    Eigen::VectorXd& action) const
{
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
    const double step = std::pow(std::numeric_limits<double>::epsilon(), 0.2);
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
        const auto& jacobian = query.jacobians[a];
        const Eigen::VectorXd rate = jacobian.transpose() * direction;
        ExtendedVector gradient = ExtendedVector::Zero(query.values.cols());
        ExtendedVector hessian = ExtendedVector::Zero(query.values.cols());
        for (Eigen::Index term = 0; term < basis.values.rows(); ++term) {
            if (basis.species[term] != species) continue;
            accumulateGaussianHermiteJet(
                (basis.values.row(term) - query.values.row(a)).transpose(),
                basis.force_weights.row(term).transpose(), rate,
                basis.energy_weights(term), 1.0 / (length * length),
                magnitude_variance_, gradient, hessian);
        }
        const Eigen::MatrixXd curvature =
            (norm / (12.0 * step)) *
            (8.0 * (plus1.jacobians[a] - minus1.jacobians[a]) -
             (plus2.jacobians[a] - minus2.jacobians[a]));
        partial[a] = jacobian.cast<long double>() * hessian +
                     curvature.cast<long double>() * gradient;
    });
    ExtendedVector result = ExtendedVector::Zero(dof);
    for (const auto& contribution: partial)
        result += contribution;
    action = result.cast<double>();
    return action.allFinite();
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
        if (self.rows() != channels || self.cols() != channels)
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
        result(row) = covarianceBlock(point, point, -1, -1)(0, 0);
    }
    return result;
}

Eigen::MatrixXd KernelOperator::energyCorrelationDistances(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Constant(left_positions.rows(), right_positions.rows(),
                                  std::numeric_limits<double>::infinity());
    if (left_positions.rows() == 0 || right_positions.rows() == 0)
        return result;
    const Eigen::VectorXd left_variance = energyDiagonal(left_positions);
    const Eigen::VectorXd right_variance = energyDiagonal(right_positions);
    const Eigen::MatrixXd covariance =
        covarianceBlock(left_positions, right_positions, -1, -1);
    for (Eigen::Index i = 0; i < result.rows(); ++i) {
        if (!(left_variance(i) > 0.0) || !std::isfinite(left_variance(i)))
            continue;
        for (Eigen::Index j = 0; j < result.cols(); ++j) {
            if (!(right_variance(j) > 0.0) || !std::isfinite(right_variance(j)))
                continue;
            // Separate square roots avoid a product of extreme variances.
            const double correlation = covariance(i, j) /
                                       std::sqrt(left_variance(i)) /
                                       std::sqrt(right_variance(j));
            if (correlation > 0.0 && std::isfinite(correlation))
                result(i, j) =
                    std::sqrt(-2.0 * std::log(std::min(1.0, correlation)));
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
            result.block(row0, col0, n_left, n_right) = covarianceBlock(
                left_positions, right_positions, left_channel, right_channel);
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
    using Derivative = ManifoldEnergyForceKernel::Derivative;
    const auto derivative = squared_exponential_->derivative();
    const double value = derivative == Derivative::LogLengthScale ||
                                 derivative == Derivative::LogLengthScale2
                             ? 0.0
                             : squared_exponential_->magnitudeVariance();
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
    if (positions.cols() < dimensions)
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    return kernel_->energyDiagonal(positions.leftCols(dimensions));
}

Eigen::MatrixXd GeodesicHeat::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const Eigen::Index dimensions = kernel_->dimensions();
    if (left_positions.cols() < dimensions ||
        right_positions.cols() < dimensions) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    }
    const Coord left = left_positions.leftCols(dimensions);
    const Coord right = right_positions.leftCols(dimensions);
    return kernel_->covarianceBlock(left, right, left_channel, right_channel);
}

Eigen::MatrixXd GeodesicHeat::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    const Eigen::Index dimensions = kernel_->dimensions();
    if (left_positions.cols() < dimensions ||
        right_positions.cols() < dimensions) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    }
    const Coord left = left_positions.leftCols(dimensions);
    const Coord right = right_positions.leftCols(dimensions);
    return kernel_->jointEnergyGradientCrossCovariance(left, right);
}

Eigen::MatrixXd GeodesicHeat::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    return jointEnergyGradientCrossCovariance(positions, positions);
}

}  // namespace gpr
