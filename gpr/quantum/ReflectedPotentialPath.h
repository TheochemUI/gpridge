// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/LU>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

#include "gpr/quantum/NativeNewtonKrylov.h"
#include "gpr/quantum/PotentialPath.h"
#include "gpr/quantum/SearchKktFactor.h"
namespace gpr::quantum {
// The cache owns only GP search algebra. Native forces and Jacobian actions
// are evaluated at every path. Invalidate it when replacing callbacks inside
// the same PathPotential owner or changing their physical interpretation.
class ReflectedSearchCache {
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    M normals_;
    SearchKktFactor<> factor_;
    V roots_, origin_, target_;
    const PathPotential* owner_{};
    std::size_t nodes_{}, factorizations_{}, reuses_{}, probes_{},
        acceptedProbes_{}, reusedProbes_{}, solves_{}, meritSolves_{};
    double assemblySeconds_{}, factorizationSeconds_{}, solveSeconds_{},
        meritAlgebraSeconds_{};
    Eigen::Index dimension_{};
    double duration_{}, differenceStep_{};
    bool keyed_{}, refresh_{true};

public:
    void invalidate()
    {
        factor_.clear();
        refresh_ = true;
    }
    void useSparseSolver(bool enabled)
    {
        if (enabled != factor_.sparseEnabled()) {
            factor_.setSparseEnabled(enabled);
            refresh_ = true;
        }
    }
    bool sparseSolverEnabled() const noexcept
    {
        return factor_.sparseEnabled();
    }
    bool usingSparseSolver() const noexcept
    {
        return factor_.usingSparse();
    }
    std::size_t sparseFactorizations() const noexcept
    {
        return factor_.sparseFactorizations();
    }
    std::size_t sparseDenseFallbacks() const noexcept
    {
        return factor_.denseFallbacks();
    }
    std::size_t searchResidualChecks() const noexcept
    {
        return factor_.residualChecks();
    }
    double searchResidualCheckSeconds() const noexcept
    {
        return factor_.residualCheckSeconds();
    }
    const std::string& sparseFallbackReason() const noexcept
    {
        return factor_.fallbackReason();
    }
    std::size_t factorizations() const noexcept
    {
        return factorizations_;
    }
    std::size_t reuses() const noexcept
    {
        return reuses_;
    }
    std::size_t probes() const noexcept
    {
        return probes_;
    }
    std::size_t acceptedProbes() const noexcept
    {
        return acceptedProbes_;
    }
    std::size_t reusedProbes() const noexcept
    {
        return reusedProbes_;
    }
    std::size_t solves() const noexcept
    {
        return solves_;
    }
    std::size_t meritSolves() const noexcept
    {
        return meritSolves_;
    }
    double assemblySeconds() const noexcept
    {
        return assemblySeconds_;
    }
    double factorizationSeconds() const noexcept
    {
        return factorizationSeconds_;
    }
    double solveSeconds() const noexcept
    {
        return solveSeconds_;
    }
    double meritAlgebraSeconds() const noexcept
    {
        return meritAlgebraSeconds_;
    }
    void recordAssembly(double seconds) noexcept
    {
        assemblySeconds_ += seconds;
    }
    void recordMeritAlgebra(double seconds) noexcept
    {
        meritAlgebraSeconds_ += seconds;
        ++meritSolves_;
    }
    void recordProbe() noexcept
    {
        ++probes_;
    }
    void recordProbeAcceptance() noexcept
    {
        ++acceptedProbes_;
    }
    void recordProbeReuse() noexcept
    {
        ++reusedProbes_;
    }
    bool needsRefresh() const noexcept
    {
        return refresh_ || factor_.matrix().size() == 0;
    }
    void requestRefresh(bool value = true) noexcept
    {
        refresh_ = value;
    }
    void bind(std::size_t nodes, const MassMetric& metric, const M& normals,
              const V& target, double duration, double differenceStep,
              const PathPotential& owner, double linearTolerance = 1e-8)
    {
        factor_.setTolerance(linearTolerance);
        auto same = [](const auto& a, const auto& b) {
            return a.rows() == b.rows() && a.cols() == b.cols() &&
                   (a.array() == b.array()).all();
        };
        const bool matches =
            keyed_ && owner_ == &owner && nodes_ == nodes &&
            dimension_ == metric.dimension() && duration_ == duration &&
            differenceStep_ == differenceStep && same(roots_, metric.roots()) &&
            same(origin_, metric.origin()) && same(normals_, normals) &&
            same(target_, target);
        if (matches) return;
        invalidate();
        nodes_ = nodes;
        dimension_ = metric.dimension();
        duration_ = duration;
        differenceStep_ = differenceStep;
        owner_ = &owner;
        roots_ = metric.roots();
        origin_ = metric.origin();
        normals_ = normals;
        target_ = target;
        keyed_ = true;
    }
    void build(M matrix)
    {
        const auto begin = std::chrono::steady_clock::now();
        factor_.compute(std::move(matrix));
        factorizationSeconds_ += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - begin)
                                     .count();
        ++factorizations_;
        refresh_ = false;
    }
    V solve(const V& rhs)
    {
        const auto begin = std::chrono::steady_clock::now();
        V result = factor_.solve(rhs);
        solveSeconds_ += std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
        ++solves_;
        return result;
    }
    void reuse() noexcept
    {
        ++reuses_;
    }
    const M& matrix() const noexcept
    {
        return factor_.matrix();
    }
    // Explicit dense-factor access materializes the same KKT factor even
    // when the selected search backend is sparse.
    const Eigen::PartialPivLU<M>& factor() const
    {
        return factor_.denseFactor();
    }
};
// Assess supplied physical values at the exact half-ring coordinates. No
// projection or potential evaluation is performed; stationarity qualification
// applies to these values and does not infer a physical rate.
inline PotentialPathResult assessReflectedPotentialPath(
    const std::vector<Eigen::VectorXd>& halfMassPath, const MassMetric& metric,
    const std::vector<PotentialEvaluation>& physicalValues,
    const PathConstraints& gauge, const PotentialPathOptions& options = {})
{
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    const std::size_t m = halfMassPath.size();
    const Eigen::Index d = metric.dimension(), nd = m * d,
                       k = gauge.target.size();
    if (m < 2 || physicalValues.size() != m || !(options.duration > 0) ||
        !std::isfinite(options.duration) || !(options.forceTolerance > 0) ||
        !std::isfinite(options.forceTolerance) || !(options.maximumStep > 0) ||
        !std::isfinite(options.maximumStep) || !options.maximumBacktracks ||
        !(options.hbar > 0) || !std::isfinite(options.hbar) ||
        !(options.hessianStep > 0) || !std::isfinite(options.hessianStep) ||
        !(options.linearTolerance > 0) ||
        !std::isfinite(options.linearTolerance) ||
        !(options.constraintTolerance > 0) ||
        !std::isfinite(options.constraintTolerance) ||
        !std::isfinite(options.energyShift) ||
        !(options.nativeJacobianProbeContraction >= 0 &&
          options.nativeJacobianProbeContraction < 1) ||
        !std::isfinite(options.nativeJacobianProbeContraction) ||
        options.retainQuadratic || options.harmonicReferenceHessian.size() ||
        !gauge.target.allFinite() || gauge.normals.size() != m)
        throw std::invalid_argument(
            "Reflected primitive path, supplied physical values and matching "
            "rigid gauge required");
    M normals(nd, k);
    V path(nd);
    for (std::size_t j = 0; j < m; ++j) {
        if (halfMassPath[j].size() != d || !halfMassPath[j].allFinite() ||
            gauge.normals[j].rows() != d || gauge.normals[j].cols() != k ||
            !gauge.normals[j].allFinite() ||
            !std::isfinite(physicalValues[j].energy) ||
            physicalValues[j].gradient.size() != d ||
            !physicalValues[j].gradient.allFinite())
            throw std::invalid_argument(
                "Finite matching reflected coordinates, physical values and "
                "gauge blocks required");
        path.segment(j * d, d) = halfMassPath[j];
        // A zero-column matrix stores no data. middleRows at a nonzero row
        // would offset that null pointer.
        if (k > 0) normals.middleRows(j * d, d) = gauge.normals[j];
    }
    if ((normals.transpose() * normals - M::Identity(k, k)).norm() >
        1e-10 * std::max<Eigen::Index>(1, k))
        throw std::invalid_argument(
            "Orthonormal reflected gauge columns required");
    const double h = options.duration / (2 * m), spring = 1 / (h * h);
    V gradient(nd);
    PotentialPathResult result;
    for (std::size_t j = 0; j < m; ++j) {
        V g = metric.gradient(physicalValues[j].gradient);
        if (j) g += spring * (halfMassPath[j] - halfMassPath[j - 1]);
        if (j + 1 < m) g += spring * (halfMassPath[j] - halfMassPath[j + 1]);
        gradient.segment(j * d, d) = g;
        result.fullForce = std::max(result.fullForce, g.norm());
        result.action +=
            2 * h * (physicalValues[j].energy - options.energyShift);
        if (j)
            result.action +=
                (halfMassPath[j] - halfMassPath[j - 1]).squaredNorm() / h;
    }
    result.actionOverHbar = result.action / options.hbar;
    result.constraintResidual =
        (normals.transpose() * path - gauge.target).norm();
    result.normalForces = normals.transpose() * gradient;
    if (!gradient.allFinite() || !std::isfinite(result.fullForce) ||
        !std::isfinite(result.action) ||
        !std::isfinite(result.actionOverHbar) ||
        !std::isfinite(result.constraintResidual) ||
        !result.normalForces.allFinite())
        throw std::runtime_error("Nonfinite reflected path assessment");
    result.converged = result.fullForce <= options.forceTolerance &&
                       result.constraintResidual <= options.constraintTolerance;
    result.fullStationarityQualified = result.converged;
    result.conditionalStationarityQualified = result.converged;
    result.conditionalForce = result.fullForce;
    if (!result.converged)
        result.failure =
            "Supplied reflected path does not satisfy force and gauge "
            "tolerances";
    for (std::size_t j = 0; j < 2 * m; ++j) {
        const auto index = j < m ? j : 2 * m - 1 - j;
        result.path.push_back(halfMassPath[index]);
        result.physicalPath.push_back(metric.physical(halfMassPath[index]));
        result.energies.push_back(physicalValues[index].energy);
        result.fullGradient.push_back(gradient.segment(index * d, d));
    }
    result.conditionalGradient = result.fullGradient;
    return result;
}

// A bond-centred time-reflection chart stores m nodes and reconstructs the
// full ring as [q0,...,q(m-1),q(m-1),...,q0]. It fixes the phase by reflection,
// retaining the physical unstable mode. Dense Newton supplies a molecular
// reference; no rate or fluctuation determinant is inferred from convergence.
inline PotentialPathResult optimizeReflectedPotentialPath(
    const std::vector<Eigen::VectorXd>& initial, const MassMetric& metric,
    const PathPotential& potential, const PathConstraints& gauge,
    const PotentialPathOptions& options = {},
    ReflectedSearchCache* retainedSearch = nullptr)
{
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    const std::size_t m = initial.size();
    const Eigen::Index d = metric.dimension(), nd = m * d,
                       k = gauge.target.size();
    if (m < 2 || (!potential.evaluate && !potential.evaluateBatch) ||
        !(options.duration > 0) || !std::isfinite(options.duration) ||
        !(options.forceTolerance > 0) ||
        !std::isfinite(options.forceTolerance) || !(options.maximumStep > 0) ||
        !std::isfinite(options.maximumStep) || !options.maximumBacktracks ||
        !(options.hbar > 0) || !std::isfinite(options.hbar) ||
        !(options.hessianStep > 0) || !std::isfinite(options.hessianStep) ||
        !(options.linearTolerance > 0) ||
        !std::isfinite(options.linearTolerance) ||
        !(options.constraintTolerance > 0) ||
        !std::isfinite(options.constraintTolerance) ||
        !std::isfinite(options.energyShift) ||
        !(options.nativeJacobianProbeContraction >= 0 &&
          options.nativeJacobianProbeContraction < 1) ||
        !std::isfinite(options.nativeJacobianProbeContraction) ||
        options.retainQuadratic || options.harmonicReferenceHessian.size() ||
        !gauge.target.allFinite() || gauge.normals.size() != m)
        throw std::invalid_argument(
            "Reflected primitive path, native forces and matching rigid gauge "
            "required");
    if (d <= 0 || metric.roots().size() != d)
        throw std::invalid_argument(
            "Mass roots do not match the reflected coordinate dimension");
    for (Eigen::Index root = 0; root < d; ++root)
        if (!std::isfinite(metric.roots()[root]) ||
            !(std::abs(metric.roots()[root]) > 0))
            throw std::invalid_argument("Nonzero finite mass roots required");
    const double h = options.duration / (2 * m), spring = 1 / (h * h);
    M normals(nd, k);
    V path(nd);
    for (std::size_t j = 0; j < m; ++j) {
        if (initial[j].size() != d || !initial[j].allFinite() ||
            gauge.normals[j].rows() != d || gauge.normals[j].cols() != k ||
            !gauge.normals[j].allFinite())
            throw std::invalid_argument(
                "Finite reflected coordinates and matching gauge blocks "
                "required");
        path.segment(j * d, d) = initial[j];
        // A zero-column matrix stores no data. middleRows at a nonzero row
        // would offset that null pointer.
        if (k > 0) normals.middleRows(j * d, d) = gauge.normals[j];
    }
    if ((normals.transpose() * normals - M::Identity(k, k)).norm() >
        1e-10 * std::max<Eigen::Index>(1, k))
        throw std::invalid_argument(
            "Orthonormal reflected gauge columns required");
    path -= normals * (normals.transpose() * path - gauge.target);
    PotentialPathResult result;
    struct State {
        std::vector<PotentialEvaluation> values;
        V gradient;
        double force{}, action{}, constraint{};
    };
    auto evaluate = [&](const V& q) {
        State state;
        std::vector<V> points;
        for (std::size_t j = 0; j < m; ++j)
            points.push_back(metric.physical(q.segment(j * d, d)));
        result.evaluations += m;
        if (potential.evaluateBatch) {
            ++result.batchEvaluations;
            state.values = potential.evaluateBatch(points);
        } else
            for (const auto& x: points)
                state.values.push_back(potential.evaluate(x));
        if (state.values.size() != m)
            throw std::runtime_error("Reflected native batch shape differs");
        state.gradient.resize(nd);
        for (std::size_t j = 0; j < m; ++j) {
            auto& value = state.values[j];
            if (!std::isfinite(value.energy) || value.gradient.size() != d ||
                !value.gradient.allFinite())
                throw std::runtime_error("Invalid reflected native return");
            value.gradient = metric.gradient(value.gradient);
            V g = value.gradient;
            if (j)
                g += spring * (q.segment(j * d, d) - q.segment((j - 1) * d, d));
            if (j + 1 < m)
                g += spring * (q.segment(j * d, d) - q.segment((j + 1) * d, d));
            state.gradient.segment(j * d, d) = g;
            state.force = std::max(state.force, g.norm());
            state.action += 2 * h * (value.energy - options.energyShift);
            if (j)
                state.action +=
                    (q.segment(j * d, d) - q.segment((j - 1) * d, d))
                        .squaredNorm() /
                    h;
        }
        state.constraint = (normals.transpose() * q - gauge.target).norm();
        return state;
    };
    auto hessian = [&](const V& q) {
        M full = M::Zero(nd + k, nd + k);
        for (std::size_t j = 0; j < m; ++j) {
            const V x = metric.physical(q.segment(j * d, d));
            M physical;
            if (potential.searchHessian) {
                physical = potential.searchHessian(x);
                ++result.searchHessianEvaluations;
            } else if (potential.hessian) {
                physical = potential.hessian(x);
                ++result.hessianEvaluations;
            } else {
                physical.resize(d, d);
                for (Eigen::Index a = 0; a < d; ++a) {
                    V p = x, b = x;
                    p[a] += options.hessianStep;
                    b[a] -= options.hessianStep;
                    auto point = [&](const V& x) {
                        if (potential.evaluate) return potential.evaluate(x);
                        ++result.batchEvaluations;
                        const auto values = potential.evaluateBatch({x});
                        if (values.size() != 1)
                            throw std::runtime_error(
                                "Reflected Hessian batch shape differs");
                        return values.front();
                    };
                    const auto vp = point(p), vb = point(b);
                    result.evaluations += 2;
                    if (vp.gradient.size() != d || vb.gradient.size() != d ||
                        !vp.gradient.allFinite() || !vb.gradient.allFinite())
                        throw std::runtime_error(
                            "Invalid reflected native Hessian gradient");
                    physical.col(a) =
                        (vp.gradient - vb.gradient) / (2 * options.hessianStep);
                }
                ++result.hessianEvaluations;
            }
            if (physical.rows() != d || physical.cols() != d ||
                !physical.allFinite())
                throw std::runtime_error(
                    "Invalid reflected physical curvature");
            result.maximumHessianAsymmetry =
                std::max(result.maximumHessianAsymmetry,
                         (physical - physical.transpose()).norm());
            full.block(j * d, j * d, d, d) =
                metric.hessian(M(.5 * (physical + physical.transpose()))) +
                double((j > 0) + (j + 1 < m)) * spring * M::Identity(d, d);
            if (j) {
                full.block(j * d, (j - 1) * d, d, d) =
                    -spring * M::Identity(d, d);
                full.block((j - 1) * d, j * d, d, d) =
                    -spring * M::Identity(d, d);
            }
        }
        full.topRightCorner(nd, k) = normals;
        full.bottomLeftCorner(k, nd) = normals.transpose();
        return full;
    };
    ReflectedSearchCache localSearch;
    const bool reusableSearch =
        bool(potential.searchHessian) && options.nativeJacobianRefinement;
    if (retainedSearch && !reusableSearch) retainedSearch->invalidate();
    auto& searchCache =
        reusableSearch && retainedSearch ? *retainedSearch : localSearch;
    if (reusableSearch)
        searchCache.bind(m, metric, normals, gauge.target, options.duration,
                         options.hessianStep, potential,
                         options.linearTolerance);
    auto state = evaluate(path);
    auto blueNorm2 = [](const V& row) {
        double peak = 0.;
        for (Eigen::Index i = 0; i < row.size(); ++i) {
            const double magnitude = std::abs(row[i]);
            if (!std::isfinite(magnitude))
                return std::numeric_limits<double>::infinity();
            peak = std::max(peak, magnitude);
        }
        if (peak == 0.) return 0.;
        double sum = 0.;
        for (Eigen::Index i = 0; i < row.size(); ++i) {
            const double scaled = row[i] / peak;
            sum = std::fma(scaled, scaled, sum);
        }
        const double norm = peak * std::sqrt(sum);
        return std::isfinite(norm) ? norm
                                   : std::numeric_limits<double>::infinity();
    };
    for (std::size_t iteration = 0; iteration <= options.maximumIterations;
         ++iteration) {
        result.iterations = iteration;
        PathIteration history;
        history.iteration = iteration;
        history.fullForce = state.force;
        history.action = state.action;
        history.evaluations = result.evaluations;
        history.hessianEvaluations = result.hessianEvaluations;
        result.history.push_back(history);
        if (state.force <= options.forceTolerance &&
            state.constraint <= options.constraintTolerance) {
            result.converged = true;
            break;
        }
        if (iteration == options.maximumIterations) {
            result.failure = "Reflected native path iteration limit";
            break;
        }
        const bool rebuilt = !reusableSearch || searchCache.needsRefresh();
        if (rebuilt) {
            const auto begin = std::chrono::steady_clock::now();
            M assembled = hessian(path);
            searchCache.recordAssembly(
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              begin)
                    .count());
            searchCache.build(std::move(assembled));
        } else
            searchCache.reuse();
        const auto& matrix = searchCache.matrix();
        V rhs(nd + k);
        rhs.head(nd) = -state.gradient;
        rhs.tail(k) = gauge.target - normals.transpose() * path;
        V step = searchCache.solve(rhs);
        if (!step.allFinite() ||
            (matrix * step - rhs).norm() >
                options.linearTolerance * std::max(1., rhs.norm())) {
            result.failure =
                "Reflected Newton solve fails its native residual check";
            break;
        }
        std::optional<std::pair<V, State>> searchProbe;
        if (reusableSearch && options.nativeJacobianProbeContraction > 0) {
            double largest = 0;
            for (std::size_t j = 0; j < m; ++j)
                largest = std::max(largest, step.segment(j * d, d).norm());
            const double scale = largest > options.maximumStep
                                     ? options.maximumStep / largest
                                     : 1.;
            V candidate = path + scale * step.head(nd);
            candidate -=
                normals * (normals.transpose() * candidate - gauge.target);
            auto next = evaluate(candidate);
            searchCache.recordProbe();
            const double target = options.nativeJacobianProbeContraction;
            const double nextNorm = blueNorm2(next.gradient);
            const double stateNorm = blueNorm2(state.gradient);
            const bool decreases = std::isfinite(nextNorm) &&
                                   std::isfinite(stateNorm) &&
                                   nextNorm < stateNorm;
            const bool contracted =
                decreases && (stateNorm == 0. ? nextNorm == 0.
                                              : nextNorm / stateNorm <= target);
            const bool useful =
                contracted || (std::isfinite(next.force) &&
                               next.force <= options.forceTolerance);
            if (decreases && useful &&
                next.constraint <= options.constraintTolerance) {
                path = std::move(candidate);
                state = std::move(next);
                ++result.acceptedSteps;
                searchCache.recordProbeAcceptance();
                continue;
            }
            searchProbe.emplace(std::move(candidate), std::move(next));
        }
        auto evaluateTrial = [&](const V& candidate) {
            if (searchProbe &&
                (candidate.array() == searchProbe->first.array()).all()) {
                searchCache.recordProbeReuse();
                return searchProbe->second;
            }
            return evaluate(candidate);
        };
        if (potential.searchHessian && options.nativeJacobianRefinement) {
            auto project = [&](const V& v) -> V {
                return v - normals * (normals.transpose() * v);
            };
            auto nativeAction = [&](const V& vector) -> V {
                const V direction = project(vector);
                double size = 0;
                for (std::size_t j = 0; j < m; ++j)
                    size = std::max(size, (direction.segment(j * d, d).array() /
                                           metric.roots().array())
                                              .abs()
                                              .maxCoeff());
                if (!(size > 0) || !std::isfinite(size)) {
                    if (size == 0) return V::Zero(nd);
                    throw std::runtime_error(
                        "Reflected Jacobian probe scale is nonfinite");
                }
                const double delta = options.hessianStep / size;
                if (!(delta > 0) || !std::isfinite(delta))
                    throw std::runtime_error(
                        "Reflected Jacobian probe step vanished");
                const auto plus = evaluate(path + delta * direction),
                           minus = evaluate(path - delta * direction);
                V response(nd);
                for (std::size_t j = 0; j < m; ++j) {
                    V value =
                        (plus.values[j].gradient - minus.values[j].gradient) /
                        (2 * delta);
                    if (j)
                        value += spring * (direction.segment(j * d, d) -
                                           direction.segment((j - 1) * d, d));
                    if (j + 1 < m)
                        value += spring * (direction.segment(j * d, d) -
                                           direction.segment((j + 1) * d, d));
                    response.segment(j * d, d) = value;
                }
                return project(response);
            };
            auto precondition = [&](const V& v) -> V {
                V right = V::Zero(nd + k);
                right.head(nd) = project(v);
                const V solved = searchCache.solve(right);
                return project(V(solved.head(nd)));
            };
            const auto refined = refineNativeNewtonStep(
                nativeAction, precondition, -project(state.gradient),
                project(V(step.head(nd))));
            step.head(nd) = refined.step;
            if (!step.head(nd).allFinite()) {
                result.failure = "Reflected Newton refinement is nonfinite";
                break;
            }
            result.history.back().linearResidual = refined.residualNorm;
            // Reuse an owned search matrix while its native Krylov response
            // remains effective. Native Jacobian actions follow every path.
            searchCache.requestRefresh(!refined.converged ||
                                       refined.iterations > 8);
        }
        double largest = 0;
        for (std::size_t j = 0; j < m; ++j)
            largest = std::max(largest, step.segment(j * d, d).norm());
        double scale =
            largest > options.maximumStep ? options.maximumStep / largest : 1.;
        bool accepted = false;
        for (std::size_t trial = 0;
             scale > 0 && trial < options.maximumBacktracks;
             ++trial, scale *= .5) {
            V candidate = path + scale * step.head(nd);
            candidate -=
                normals * (normals.transpose() * candidate - gauge.target);
            auto next = evaluateTrial(candidate);
            const double nextNorm = blueNorm2(next.gradient);
            const double stateNorm = blueNorm2(state.gradient);
            const bool decreases =
                potential.searchHessian
                    ? std::isfinite(nextNorm) && std::isfinite(stateNorm) &&
                          nextNorm < stateNorm
                    : std::isfinite(next.force) && std::isfinite(state.force) &&
                          next.force < state.force;
            if (decreases && next.constraint <= options.constraintTolerance) {
                path = std::move(candidate);
                state = std::move(next);
                accepted = true;
                ++result.acceptedSteps;
                break;
            }
        }
        if (!accepted && potential.searchHessian) {
            // The native residual merit has feasible gradient P J F. Two
            // native force batches supply J F without constructing the full
            // physical Hessian. Search curvature only preconditions descent.
            double physicalSize = 0;
            for (std::size_t j = 0; j < m; ++j)
                physicalSize = std::max(
                    physicalSize, (state.gradient.segment(j * d, d).array() /
                                   metric.roots().array())
                                      .abs()
                                      .maxCoeff());
            if (physicalSize > 0 && std::isfinite(physicalSize) &&
                options.hessianStep / physicalSize > 0) {
                const double delta = options.hessianStep / physicalSize;
                const auto plus = evaluate(path + delta * state.gradient);
                const auto minus = evaluate(path - delta * state.gradient);
                V meritGradient =
                    (plus.gradient - minus.gradient) / (2 * delta);
                meritGradient -=
                    normals * (normals.transpose() * meritGradient);
                const auto meritBegin = std::chrono::steady_clock::now();
                const M jacobian = matrix.topLeftCorner(nd, nd);
                // Regularization resolves roundoff in the squared search
                // operator without imposing a force floor on a resolved soft
                // mode.
                const double regularizer = std::max(
                    1e-15, std::sqrt(std::numeric_limits<double>::epsilon()) *
                               jacobian.norm() / std::sqrt(double(nd)));
                M positive = M::Zero(nd + k, nd + k);
                positive.topLeftCorner(nd, nd) =
                    jacobian.transpose() * jacobian;
                positive.topLeftCorner(nd, nd).diagonal().array() +=
                    regularizer * regularizer;
                positive.topRightCorner(nd, k) = normals;
                positive.bottomLeftCorner(k, nd) = normals.transpose();
                V descentRhs = V::Zero(nd + k);
                descentRhs.head(nd) = -meritGradient;
                V descent = positive.partialPivLu().solve(descentRhs).head(nd);
                searchCache.recordMeritAlgebra(
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - meritBegin)
                        .count());
                descent -= normals * (normals.transpose() * descent);
                double slope = meritGradient.dot(descent);
                if (!descent.allFinite() || !(slope < 0)) {
                    descent = -meritGradient;
                    slope = -meritGradient.squaredNorm();
                }
                largest = 0;
                for (std::size_t j = 0; j < m; ++j)
                    largest =
                        std::max(largest, descent.segment(j * d, d).norm());
                scale = largest > options.maximumStep
                            ? options.maximumStep / largest
                            : 1.;
                for (std::size_t trial = 0; slope < 0 && scale > 0 &&
                                            trial < options.maximumBacktracks;
                     ++trial, scale *= .5) {
                    V candidate = path + scale * descent;
                    candidate -= normals * (normals.transpose() * candidate -
                                            gauge.target);
                    auto next = evaluateTrial(candidate);
                    const double nextNorm = blueNorm2(next.gradient);
                    const double stateNorm = blueNorm2(state.gradient);
                    const double margin = 2e-4 * scale * slope;
                    bool sufficient = false;
                    if (std::isfinite(nextNorm) && std::isfinite(stateNorm) &&
                        std::isfinite(margin)) {
                        if (stateNorm == 0.)
                            sufficient = nextNorm == 0. && !(margin < 0);
                        else {
                            const double ratio = nextNorm / stateNorm;
                            const double scaledMargin =
                                margin / (stateNorm * stateNorm);
                            sufficient =
                                std::isfinite(ratio) &&
                                (std::isfinite(scaledMargin)
                                     ? ratio * ratio <= 1. + scaledMargin
                                     : ratio < 1.);
                        }
                    }
                    if (sufficient &&
                        next.constraint <= options.constraintTolerance) {
                        path = std::move(candidate);
                        state = std::move(next);
                        accepted = true;
                        ++result.acceptedSteps;
                        break;
                    }
                }
            }
        }
        if (!accepted && potential.searchHessian &&
            options.nativeJacobianRefinement && !rebuilt) {
            state = evaluate(path);
            searchCache.requestRefresh();
            continue;
        }
        if (!accepted) {
            result.failure = "Reflected native path force does not decrease";
            break;
        }
    }
    result.action = state.action;
    result.actionOverHbar = state.action / options.hbar;
    result.fullForce = state.force;
    result.constraintResidual = state.constraint;
    result.fullStationarityQualified = result.converged;
    result.conditionalStationarityQualified = result.converged;
    result.conditionalForce = state.force;
    result.normalForces = normals.transpose() * state.gradient;
    for (std::size_t j = 0; j < 2 * m; ++j) {
        const auto index = j < m ? j : 2 * m - 1 - j;
        result.path.push_back(path.segment(index * d, d));
        result.physicalPath.push_back(metric.physical(result.path.back()));
        result.energies.push_back(state.values[index].energy);
        result.fullGradient.push_back(state.gradient.segment(index * d, d));
    }
    result.conditionalGradient = result.fullGradient;
    return result;
}
}  // namespace gpr::quantum
