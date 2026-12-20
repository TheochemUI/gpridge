// SPDX-License-Identifier: MIT
#include "PotentialPath.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "HarmonicReference.h"
#include "TwistedConstraintNewton.h"

namespace gpr::quantum {
namespace {
using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;
using Nodes = std::vector<Vector>;
void finiteVector(const Vector& value, Eigen::Index d)
{
    if (value.size() != d || !value.allFinite())
        throw std::invalid_argument(
            "Finite matching vector dimension required");
}
}  // namespace

MassMetric::MassMetric(Vector masses, Vector origin)
    : origin_(std::move(origin))
{
    if (!masses.size() || masses.size() != origin_.size() ||
        !masses.allFinite() || !origin_.allFinite() ||
        (masses.array() <= 0).any())
        throw std::invalid_argument(
            "Finite positive masses and matching origin required");
    roots_ = masses.array().sqrt().matrix();
}
Vector MassMetric::physical(const Vector& q) const
{
    finiteVector(q, dimension());
    return origin_ + q.cwiseQuotient(roots_);
}
Vector MassMetric::weighted(const Vector& x) const
{
    finiteVector(x, dimension());
    return (x - origin_).cwiseProduct(roots_);
}
Vector MassMetric::gradient(const Vector& g) const
{
    finiteVector(g, dimension());
    return g.cwiseQuotient(roots_);
}
Matrix MassMetric::hessian(const Matrix& h) const
{
    if (h.rows() != dimension() || h.cols() != dimension() || !h.allFinite())
        throw std::invalid_argument(
            "Finite matching Hessian dimension required");
    return roots_.cwiseInverse().asDiagonal() * h *
           roots_.cwiseInverse().asDiagonal();
}
AffinePathBoundary physicalPathBoundary(const MassMetric& m,
                                        const Matrix& linear,
                                        const Vector& translation)
{
    finiteVector(translation, m.dimension());
    if (linear.rows() != m.dimension() || linear.cols() != m.dimension() ||
        !linear.allFinite())
        throw std::invalid_argument(
            "Finite matching physical boundary required");
    AffinePathBoundary out;
    out.twist =
        m.roots().asDiagonal() * linear * m.roots().cwiseInverse().asDiagonal();
    out.offset =
        m.roots().cwiseProduct(linear * m.origin() + translation - m.origin());
    if ((out.twist.transpose() * out.twist -
         Matrix::Identity(m.dimension(), m.dimension()))
            .norm() > 1e-12 * m.dimension())
        throw std::invalid_argument(
            "Physical boundary must preserve the mass metric");
    return out;
}

PotentialPathResult optimizePotentialPath(const Nodes& initial,
                                          const MassMetric& metric,
                                          const PathPotential& potential,
                                          const AffinePathBoundary& boundary,
                                          const PathConstraints& constraints,
                                          const PotentialPathOptions& options)
{
    const auto n = initial.size();
    const Eigen::Index d = metric.dimension(), k = constraints.target.size();
    if (!n || (!potential.evaluate && !potential.evaluateBatch) ||
        !(options.duration > 0) || !std::isfinite(options.duration) ||
        !(options.hbar > 0) || !std::isfinite(options.hbar) ||
        !(options.forceTolerance > 0) ||
        !std::isfinite(options.forceTolerance) ||
        !(options.constraintTolerance > 0) ||
        !std::isfinite(options.constraintTolerance) ||
        !(options.linearTolerance > 0) ||
        !std::isfinite(options.linearTolerance) || !(options.maximumStep > 0) ||
        !std::isfinite(options.maximumStep) || !(options.hessianStep > 0) ||
        !std::isfinite(options.hessianStep) ||
        !std::isfinite(2. * options.hessianStep) ||
        !std::isfinite(options.energyShift) || !options.maximumBacktracks ||
        boundary.twist.rows() != d || boundary.twist.cols() != d ||
        !boundary.twist.allFinite() ||
        (boundary.twist.transpose() * boundary.twist - Matrix::Identity(d, d))
                .norm() > 1e-12 * d)
        throw std::invalid_argument(
            "Invalid cyclic potential path configuration");
    finiteVector(boundary.offset, d);
    finiteVector(constraints.target, k);
    std::vector<Matrix> normals = constraints.normals;
    if (!k && normals.empty()) normals.assign(n, Matrix(d, 0));
    if (normals.size() != n)
        throw std::invalid_argument("One constraint block per node required");
    Matrix gram = Matrix::Zero(k, k);
    for (std::size_t j = 0; j < n; ++j) {
        finiteVector(initial[j], d);
        if (normals[j].rows() != d || normals[j].cols() != k ||
            !normals[j].allFinite())
            throw std::invalid_argument(
                "Matching finite constraint blocks required");
        gram += normals[j].transpose() * normals[j];
    }
    if ((gram - Matrix::Identity(k, k)).norm() >
        1e-10 * std::max<Eigen::Index>(1, k))
        throw std::invalid_argument(
            "Global constraint columns must be orthonormal");
    const double h = options.duration / n;
    if (!(h > 0) || !std::isfinite(h) || !std::isfinite(h * h) ||
        !std::isfinite(2. / h))
        throw std::invalid_argument("Finite positive time step required");
    const bool split = options.harmonicReferenceHessian.size() != 0;
    const Matrix referenceHessian =
        split ? options.harmonicReferenceHessian : Matrix::Zero(d, d);
    if (referenceHessian.rows() != d || referenceHessian.cols() != d)
        throw std::invalid_argument(
            "Harmonic reference must match the mass dimension");
    const HarmonicReference reference(referenceHessian, h,
                                      options.referenceDiscretization);
    PotentialPathResult result;
    result.path = initial;
    auto coordinate = [&](const Nodes& p) {
        Vector value = -constraints.target;
        for (std::size_t j = 0; j < n; ++j)
            value += normals[j].transpose() * p[j];
        return value;
    };
    auto enforce = [&](Nodes& p) {
        const Vector error = coordinate(p);
        for (std::size_t j = 0; j < n; ++j)
            p[j] -= normals[j] * error;
    };
    enforce(result.path);
    auto checkedPoint = [&](PotentialEvaluation value) {
        if (!std::isfinite(value.energy))
            throw std::runtime_error("Potential energy is not finite");
        value.gradient = metric.gradient(value.gradient);
        return value;
    };
    auto point = [&](const Vector& q) {
        ++result.evaluations;
        if (potential.evaluate)
            return checkedPoint(potential.evaluate(metric.physical(q)));
        ++result.batchEvaluations;
        const auto values = potential.evaluateBatch({metric.physical(q)});
        if (values.size() != 1)
            throw std::runtime_error(
                "Potential batch returned the wrong number of points");
        return checkedPoint(values.front());
    };
    struct State {
        Nodes gradient, full, conditional;
        std::vector<double> energies;
        Vector normal, endpointGradient;
        double endpointEnergy = 0;
        double action = 0, fullForce = 0, conditionalForce = 0, constraint = 0;
    };
    auto evaluate = [&](const Nodes& p) {
        State state;
        state.normal = Vector::Zero(k);
        std::vector<PotentialEvaluation> values;
        const Vector endpointCoordinate =
            boundary.twist * p.front() + boundary.offset;
        if (potential.evaluateBatch) {
            Nodes physical;
            for (const auto& q: p)
                physical.push_back(metric.physical(q));
            physical.push_back(metric.physical(endpointCoordinate));
            result.evaluations += physical.size();
            ++result.batchEvaluations;
            values = potential.evaluateBatch(physical);
            if (values.size() != physical.size())
                throw std::runtime_error(
                    "Potential batch returned the wrong number of points");
            for (auto& value: values)
                value = checkedPoint(std::move(value));
        } else {
            for (const auto& q: p)
                values.push_back(point(q));
            values.push_back(point(endpointCoordinate));
        }
        for (std::size_t j = 0; j < n; ++j) {
            const auto& value = values[j];
            state.energies.push_back(value.energy);
            state.full.push_back(value.gradient);
        }
        const auto& endpoint = values.back();
        state.endpointEnergy = endpoint.energy;
        state.endpointGradient = endpoint.gradient;
        if (split) {
            const Nodes gradients = state.full;
            state.full.assign(n, Vector::Zero(d));
            for (std::size_t j = 0; j < n; ++j) {
                const bool closing = j + 1 == n;
                const Vector next =
                    closing
                        ? Vector(boundary.twist * p.front() + boundary.offset)
                        : p[j + 1];
                const PotentialEvaluation left{state.energies[j], gradients[j]};
                const PotentialEvaluation right =
                    closing ? endpoint
                            : PotentialEvaluation{state.energies[j + 1],
                                                  gradients[j + 1]};
                const auto link = reference.evaluate(p[j], next, left, right,
                                                     options.energyShift);
                state.action += link.action;
                state.full[j] += link.leftGradient / h;
                if (closing)
                    state.full[0] +=
                        boundary.twist.transpose() * link.rightGradient / h;
                else
                    state.full[j + 1] += link.rightGradient / h;
            }
            for (std::size_t j = 0; j < n; ++j) {
                state.gradient.push_back(h * state.full[j]);
                state.normal += normals[j].transpose() * state.full[j];
                state.fullForce =
                    std::max(state.fullForce, state.full[j].norm());
            }
        } else {
            state.full[0] = .5 * (state.full[0] + boundary.twist.transpose() *
                                                      endpoint.gradient);
            for (std::size_t j = 0; j < n; ++j) {
                const Vector previous =
                    j ? p[j - 1]
                      : Vector(boundary.twist.transpose() *
                               (p.back() - boundary.offset));
                const Vector next =
                    j + 1 < n
                        ? p[j + 1]
                        : Vector(boundary.twist * p.front() + boundary.offset);
                state.full[j] += (2 * p[j] - previous - next) / (h * h);
                state.gradient.push_back(h * state.full[j]);
                state.normal += normals[j].transpose() * state.full[j];
                state.fullForce =
                    std::max(state.fullForce, state.full[j].norm());
                state.action += h * (state.energies[j] - options.energyShift) +
                                (next - p[j]).squaredNorm() / (2 * h);
            }
            state.action += .5 * h * (endpoint.energy - state.energies[0]);
        }
        for (std::size_t j = 0; j < n; ++j) {
            state.conditional.push_back(state.full[j] -
                                        normals[j] * state.normal);
            state.conditionalForce = std::max(state.conditionalForce,
                                              state.conditional.back().norm());
        }
        state.constraint = coordinate(p).norm();
        if (!std::isfinite(state.action) || !std::isfinite(state.fullForce) ||
            !std::isfinite(state.conditionalForce))
            throw std::runtime_error("Path action or residual is not finite");
        return state;
    };
    auto pointHessian = [&](const Vector& q, bool search) {
        Matrix physical(d, d);
        const bool approximate = search && bool(potential.searchHessian);
        if (approximate)
            ++result.searchHessianEvaluations;
        else
            ++result.hessianEvaluations;
        const auto& callback =
            approximate ? potential.searchHessian : potential.hessian;
        if (callback) {
            physical = metric.hessian(callback(metric.physical(q)));
            const double defect = (physical - physical.transpose()).norm();
            if (defect > 1e-10 * std::max(1., physical.norm()))
                throw std::runtime_error(
                    "Potential curvature callback is not symmetric");
        } else
            for (Eigen::Index axis = 0; axis < d; ++axis) {
                Vector plus = q, minus = q;
                plus[axis] += options.hessianStep;
                minus[axis] -= options.hessianStep;
                const Vector gp = point(plus).gradient,
                             gm = point(minus).gradient;
                physical.col(axis) = (gp - gm) / (2 * options.hessianStep);
            }
        if (!physical.allFinite())
            throw std::runtime_error("Potential curvature is not finite");
        result.maximumHessianAsymmetry =
            std::max(result.maximumHessianAsymmetry,
                     (physical - physical.transpose()).norm());
        return Matrix(.5 * (physical + physical.transpose()));
    };
    auto segments = [&](const Nodes& p, bool search) {
        std::vector<Matrix> hessians;
        for (const auto& q: p)
            hessians.push_back(pointHessian(q, search));
        hessians.push_back(
            pointHessian(boundary.twist * p.front() + boundary.offset, search));
        std::vector<gaussian::Segment> out;
        for (std::size_t j = 0; j < n; ++j)
            out.push_back(reference.quadratic(hessians[j], hessians[j + 1]));
        return out;
    };
    auto blocks = [&](const Nodes& p) {
        if (split) {
            const auto links = segments(p, true);
            std::vector<Matrix> out;
            out.push_back(links.front().A + boundary.twist.transpose() *
                                                links.back().rightEndpoint() *
                                                boundary.twist);
            for (std::size_t j = 1; j < n; ++j)
                out.push_back(links[j - 1].rightEndpoint() + links[j].A);
            return out;
        }
        std::vector<Matrix> out;
        for (const auto& q: p)
            out.push_back(pointHessian(q, true));
        const Matrix endpoint =
            pointHessian(boundary.twist * p.front() + boundary.offset, true);
        out[0] = .5 * (out[0] +
                       boundary.twist.transpose() * endpoint * boundary.twist);
        for (auto& block: out)
            block = h * block + (2 / h) * Matrix::Identity(d, d);
        return out;
    };
    State state;
    bool hasState = false;
    auto metricResidual = [&](const State& s) {
        return options.requireFullStationarity ? s.fullForce
                                               : s.conditionalForce;
    };
    auto record = [&](const TwistedConstraintStep* solved) {
        PathIteration item;
        item.iteration = result.iterations;
        item.evaluations = result.evaluations;
        item.hessianEvaluations = result.hessianEvaluations;
        item.searchHessianEvaluations = result.searchHessianEvaluations;
        item.batchEvaluations = result.batchEvaluations;
        item.action = state.action;
        item.fullForce = state.fullForce;
        item.conditionalForce = state.conditionalForce;
        item.constraintResidual = state.constraint;
        item.normalForces = state.normal;
        if (solved) {
            item.multipliers = solved->multipliers;
            item.linearResidual = solved->relativeResidual;
            item.linearConstraintResidual = solved->constraintResidual;
        }
        result.history.push_back(std::move(item));
    };
    try {
        state = evaluate(result.path);
        hasState = true;
        record(nullptr);
        while (metricResidual(state) > options.forceTolerance &&
               result.iterations < options.maximumIterations) {
            ++result.iterations;
            const auto solved = solveTwistedConstraints(
                blocks(result.path), state.gradient, normals,
                reference.kernel().L, boundary.twist, -coordinate(result.path));
            if (!solved.invertible ||
                solved.relativeResidual > options.linearTolerance ||
                solved.constraintResidual > options.constraintTolerance) {
                record(&solved);
                result.failure =
                    "Constrained cyclic Newton solve fails its residual checks";
                break;
            }
            double maximum = 0;
            for (const auto& v: solved.displacement)
                maximum = std::max(maximum, v.norm());
            double scale = maximum > options.maximumStep
                               ? options.maximumStep / maximum
                               : 1.;
            bool accepted = false;
            for (std::size_t trial = 0; trial < options.maximumBacktracks;
                 ++trial, scale *= .5) {
                Nodes candidate = result.path;
                for (std::size_t j = 0; j < n; ++j)
                    candidate[j] += scale * solved.displacement[j];
                enforce(candidate);
                State next = evaluate(candidate);
                if (metricResidual(next) < metricResidual(state) &&
                    next.constraint <= options.constraintTolerance) {
                    result.path = std::move(candidate);
                    state = std::move(next);
                    ++result.acceptedSteps;
                    accepted = true;
                    record(&solved);
                    break;
                }
            }
            if (!accepted) {
                record(&solved);
                result.failure =
                    "Path residual does not decrease on the supplied affine "
                    "slice";
                break;
            }
        }
    } catch (const std::exception& error) {
        result.failure = error.what();
    }
    if (hasState) {
        result.action = state.action;
        result.actionOverHbar = state.action / options.hbar;
        result.energies = state.energies;
        result.endpointEnergy = state.endpointEnergy;
        result.endpointGradient = state.endpointGradient;
        result.fullGradient = state.full;
        result.conditionalGradient = state.conditional;
        result.normalForces = state.normal;
        result.fullForce = state.fullForce;
        result.conditionalForce = state.conditionalForce;
        result.constraintResidual = state.constraint;
        result.fullStationarityQualified =
            state.fullForce <= options.forceTolerance &&
            state.constraint <= options.constraintTolerance;
        result.conditionalStationarityQualified =
            state.conditionalForce <= options.forceTolerance &&
            state.constraint <= options.constraintTolerance;
        result.converged = options.requireFullStationarity
                               ? result.fullStationarityQualified
                               : result.conditionalStationarityQualified;
        if (!std::isfinite(result.actionOverHbar)) {
            result.converged = false;
            result.fullStationarityQualified = false;
            result.conditionalStationarityQualified = false;
            if (result.failure.empty())
                result.failure = "Path action over hbar is not finite";
        } else if (!result.converged && result.failure.empty())
            result.failure = "Maximum path iterations reached";
        if (options.retainQuadratic) {
            try {
                result.fluctuationSegments = segments(result.path, false);
            } catch (const std::exception& error) {
                result.failure = error.what();
                result.converged = false;
            }
        }
    }
    try {
        for (const auto& q: result.path)
            result.physicalPath.push_back(metric.physical(q));
    } catch (const std::exception& error) {
        result.physicalPath.clear();
        result.converged = false;
        result.fullStationarityQualified = false;
        result.conditionalStationarityQualified = false;
        if (result.failure.empty()) result.failure = error.what();
    }
    return result;
}
}  // namespace gpr::quantum
