// SPDX-License-Identifier: MIT
#include "ZeroEnergyGeodesic.h"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "GeodesicMeshProjection.h"
#include "SphereEnergyProjection.h"

namespace gpr::quantum {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
void require(bool value, const char* message)
{
    if (!value) throw std::invalid_argument(message);
}
struct MeshGeometry {
    V tangent, curvature;
    double speed{}, left{}, right{};
};
MeshGeometry meshGeometry(const V& previous, const V& point, const V& next,
                          double left, double right)
{
    const double scale = std::max(left, right);
    left /= scale;
    right /= scale;
    const V first =
        (right / left * (point - previous) + left / right * (next - point)) /
        (left + right);
    const V second = 2 * ((next - point) / right - (point - previous) / left) /
                     (left + right);
    const double speed = first.norm();
    require(speed > 0 && std::isfinite(speed) && second.allFinite(),
            "Resolved graded geodesic derivative required");
    const V tangent = first / speed;
    const V curvature =
        (second - tangent.dot(second) * tangent) / (speed * speed);
    require(curvature.allFinite(), "Finite graded geodesic curvature required");
    return {tangent, curvature, speed, left, right};
}
double kahanDiffOfProducts(double a, double b, double c, double d)
{
    const double product = c * d;
    const double productError = std::fma(-c, d, product);
    return std::fma(a, b, -product) + productError;
}
double blueNorm2(const V& row)
{
    double peak = 0.;
    for (Eigen::Index i = 0; i < row.size(); ++i) {
        const double magnitude = std::abs(row[i]);
        if (!std::isfinite(magnitude)) return magnitude;
        peak = std::max(peak, magnitude);
    }
    if (peak == 0.) return 0.;
    double sum = 0.;
    for (Eigen::Index i = 0; i < row.size(); ++i) {
        const double scaled = row[i] / peak;
        sum = std::fma(scaled, scaled, sum);
    }
    return peak * std::sqrt(sum);
}
double blueNorm2(const std::vector<V>& rows)
{
    Eigen::Index count = 0;
    for (const auto& row: rows)
        count += row.size();
    V stacked(count);
    Eigen::Index cursor = 0;
    for (const auto& row: rows) {
        stacked.segment(cursor, row.size()) = row;
        cursor += row.size();
    }
    return blueNorm2(stacked);
}
}  // namespace
ZeroEnergyGeodesicEvaluation evaluateZeroEnergyGeodesic(
    const M& omega, double radius, const std::vector<V>& path,
    const std::vector<PotentialEvaluation>& native, double stiffness,
    const std::vector<M>& hessians)
{
    return evaluateZeroEnergyGeodesic(omega, radius, path, native, stiffness,
                                      hessians, {});
}
ZeroEnergyGeodesicEvaluation evaluateZeroEnergyGeodesic(
    const M& omega, double radius, const std::vector<V>& path,
    const std::vector<PotentialEvaluation>& native, double stiffness,
    const std::vector<M>& hessians, const std::vector<double>& meshWeights)
{
    const auto n = path.size();
    require(n >= 3 && native.size() == n &&
                (hessians.empty() || hessians.size() == n),
            "Matching geodesic nodes and native values required");
    require(meshWeights.empty() || meshWeights.size() + 1 == n,
            "One graded mesh weight per geodesic link required");
    for (double weight: meshWeights)
        require(weight > 0 && std::isfinite(weight),
                "Positive finite geodesic mesh weights required");
    const auto d = path.front().size();
    const M identity = M::Identity(d, d);
    require(d > 0 && omega.rows() == d && omega.cols() == d &&
                omega.allFinite() &&
                (omega - omega.transpose()).norm() <=
                    1e-12 * std::max(1., omega.norm()) &&
                radius > 0 && std::isfinite(radius) && stiffness > 0 &&
                std::isfinite(stiffness),
            "Positive geodesic well, radius and mesh scale required");
    Eigen::SelfAdjointEigenSolver<M> spectrum(omega);
    require(spectrum.info() == Eigen::Success &&
                spectrum.eigenvalues().minCoeff() > 0,
            "Positive harmonic well root required");
    for (std::size_t j = 0; j < n; ++j) {
        require(path[j].size() == d && path[j].allFinite() &&
                    native[j].gradient.size() == d &&
                    native[j].gradient.allFinite() &&
                    std::isfinite(native[j].energy),
                "Invalid native geodesic point");
        if (j + 1 < n && !(native[j].energy > 0))
            throw std::domain_error(
                "Interior geodesic nodes must remain in the forbidden region");
        if (!hessians.empty())
            require(hessians[j].rows() == d && hessians[j].cols() == d &&
                        hessians[j].allFinite() &&
                        (hessians[j] - hessians[j].transpose()).norm() <
                            1e-12 * std::max(1., hessians[j].norm()),
                    "Invalid geodesic search curvature");
    }
    std::vector<double> lengths;
    std::vector<V> unit;
    for (std::size_t j = 0; j + 1 < n; ++j) {
        const V delta = path[j + 1] - path[j];
        const double length = delta.norm();
        require(length > 0 && std::isfinite(length),
                "Distinct finite geodesic nodes required");
        lengths.push_back(length);
        unit.push_back(delta / length);
    }
    ZeroEnergyGeodesicEvaluation out;
    out.residual.assign(n, V::Zero(d));
    if (!hessians.empty()) {
        out.lower.assign(n, M::Zero(d, d));
        out.diagonal = out.lower;
        out.upper = out.lower;
    }
    const double r = path.front().norm();
    require(r > 0 && std::isfinite(r),
            "Nonzero harmonic matching cut required");
    const V radial = path.front() / r, t0 = unit.front();
    const M pr = identity - radial * radial.transpose();
    const double radicand = 2 * native.front().energy;
    if (!(radicand > 0) || !std::isfinite(radicand))
        throw std::domain_error(
            "Entrance momentum radicand is not finite and positive");
    const double p = std::sqrt(radicand), frequency = omega.trace() / d;
    const V momentum = omega * path.front() - p * t0;
    const V angular = pr * momentum;
    out.residual.front() = angular + frequency * (r - radius) * radial;
    out.momentumResidual = angular.norm();
    out.radiusResidual = std::abs(r - radius);
    out.tailPointsOutward = (omega * path.front()).dot(t0) > 0;
    if (!hessians.empty())
        for (int side = 0; side < 2; ++side) {
            const M dq = M((side == 0 ? 1. : 0.) * identity);
            const M dr = pr * dq / r, dt = (identity - t0 * t0.transpose()) /
                                           lengths.front() *
                                           ((side == 0 ? -1. : 1.) * identity);
            const M dm = omega * dq -
                         t0 * native.front().gradient.transpose() * dq / p -
                         p * dt;
            M block = pr * dm -
                      (momentum.dot(radial) * identity +
                       radial * momentum.transpose()) *
                          dr +
                      frequency * (radial * radial.transpose() * dq +
                                   (r - radius) * dr);
            if (side == 0)
                out.diagonal.front() = block;
            else
                out.upper.front() = block;
        }
    for (std::size_t j = 1; j + 1 < n; ++j) {
        const double a = lengths[j - 1], b = lengths[j], sum = a + b;
        const V u = unit[j - 1], v = unit[j], both = u + v;
        const double norm = both.norm();
        require(norm > 1e-12,
                "Geodesic links cannot reverse at an interior node");
        V t = both / norm, kappa = 2 * (v - u) / sum;
        double mesh = a - b;
        MeshGeometry graded;
        if (!meshWeights.empty()) {
            graded = meshGeometry(path[j - 1], path[j], path[j + 1],
                                  meshWeights[j - 1], meshWeights[j]);
            t = graded.tangent;
            kappa = graded.curvature;
            mesh = 2 * kahanDiffOfProducts(graded.right, a, graded.left, b) /
                   (graded.left + graded.right);
        }
        const V g = native[j].gradient;
        const M projection = identity - t * t.transpose();
        const V force = projection * g - 2 * native[j].energy * kappa;
        out.forceResidual = std::max(out.forceResidual, force.norm());
        out.meshResidual = std::max(out.meshResidual, std::abs(mesh));
        out.residual[j] = force + stiffness * mesh * t;
        if (!hessians.empty())
            for (int side = -1; side <= 1; ++side) {
                const M prev = M((side == -1 ? 1. : 0.) * identity),
                        here = M((side == 0 ? 1. : 0.) * identity),
                        next = M((side == 1 ? 1. : 0.) * identity);
                const M du = (identity - u * u.transpose()) / a * (here - prev),
                        dv = (identity - v * v.transpose()) / b * (next - here);
                M dt = projection * (du + dv) / norm;
                const Eigen::RowVectorXd dl = u.transpose() * (here - prev) +
                                              v.transpose() * (next - here);
                Eigen::RowVectorXd dc = u.transpose() * (here - prev) -
                                        v.transpose() * (next - here);
                M dk = 2 * (dv - du) / sum - kappa * dl / sum;
                if (!meshWeights.empty()) {
                    const double hm = graded.left, hp = graded.right,
                                 speed = graded.speed;
                    const M dw =
                        (hp / hm * (here - prev) + hm / hp * (next - here)) /
                        (hm + hp);
                    const M dz = 2 * ((next - here) / hp - (here - prev) / hm) /
                                 (hm + hp);
                    const V second = 2 *
                                     ((path[j + 1] - path[j]) / hp -
                                      (path[j] - path[j - 1]) / hm) /
                                     (hm + hp);
                    dt = projection * dw / speed;
                    dk = (projection * dz -
                          (second.dot(t) * identity + t * second.transpose()) *
                              dt) /
                             (speed * speed) -
                         2 * kappa * (t.transpose() * dw) / speed;
                    dc = 2 *
                         (hp * u.transpose() * (here - prev) -
                          hm * v.transpose() * (next - here)) /
                         (hm + hp);
                }
                const M block = projection * hessians[j] * here -
                                (g.dot(t) * identity + t * g.transpose()) * dt -
                                2 * kappa * g.transpose() * here -
                                2 * native[j].energy * dk +
                                stiffness * (t * dc + mesh * dt);
                if (side == -1)
                    out.lower[j] = block;
                else if (side == 0)
                    out.diagonal[j] = block;
                else
                    out.upper[j] = block;
            }
    }
    const auto last = n - 1;
    const V t = unit.back(), g = native.back().gradient;
    const M projection = identity - t * t.transpose();
    const double length = lengths.back(), energy = native.back().energy;
    const V transverse = projection * g;
    out.residual.back() = transverse + (energy / length) * t;
    out.forceResidual = std::max(out.forceResidual, transverse.norm());
    out.turningEnergyResidual = std::abs(energy);
    out.turningPointsInward = g.dot(t) < 0;
    if (!hessians.empty())
        for (int side = 0; side < 2; ++side) {
            const M here = M((side == 1 ? 1. : 0.) * identity);
            const M delta = M((side == 1 ? 1. : -1.) * identity),
                    dt = projection * delta / length;
            const Eigen::RowVectorXd dl = t.transpose() * delta;
            const M block =
                projection * hessians[last] * here +
                ((-g.dot(t) + energy / length) * identity - t * g.transpose()) *
                    dt +
                t * (g.transpose() * here / length -
                     energy * dl / (length * length));
            if (side == 0)
                out.lower.back() = block;
            else
                out.diagonal.back() = block;
        }
    for (const auto& value: out.residual)
        require(value.allFinite(), "Nonfinite geodesic residual");
    return out;
}
std::vector<V> solveZeroEnergyGeodesicStep(
    const ZeroEnergyGeodesicEvaluation& state)
{
    const auto n = state.residual.size();
    require(n >= 3 && state.lower.size() == n && state.diagonal.size() == n &&
                state.upper.size() == n,
            "Geodesic Jacobian blocks required");
    const auto d = state.residual.front().size();
    require(d > 0, "Nonempty geodesic metric required");
    for (std::size_t j = 0; j < n; ++j) {
        require(state.residual[j].size() == d && state.residual[j].allFinite(),
                "Invalid geodesic Newton source");
        for (const M* block:
             {&state.lower[j], &state.diagonal[j], &state.upper[j]})
            require(
                block->rows() == d && block->cols() == d && block->allFinite(),
                "Invalid geodesic Newton block");
    }
    std::vector<M> forward(n);
    std::vector<V> rhs(n), step(n);
    for (std::size_t j = 0; j < n; ++j) {
        M pivot = state.diagonal[j];
        V source = -state.residual[j];
        if (j) {
            pivot -= state.lower[j] * forward[j - 1];
            source -= state.lower[j] * rhs[j - 1];
        }
        Eigen::FullPivLU<M> solve(pivot);
        if (solve.rank() != d)
            throw std::runtime_error("Unresolved geodesic block pivot");
        rhs[j] = solve.solve(source);
        if (j + 1 < n) forward[j] = solve.solve(state.upper[j]);
    }
    for (std::size_t j = n; j-- > 0;)
        step[j] = j + 1 == n ? rhs[j] : V(rhs[j] - forward[j] * step[j + 1]);
    std::vector<V> equationResidual, equationSource;
    for (std::size_t j = 0; j < n; ++j) {
        V r = state.diagonal[j] * step[j] + state.residual[j];
        if (j) r += state.lower[j] * step[j - 1];
        if (j + 1 < n) r += state.upper[j] * step[j + 1];
        equationResidual.push_back(std::move(r));
        equationSource.push_back(state.residual[j]);
    }
    const double error = blueNorm2(equationResidual);
    const double scale = blueNorm2(equationSource);
    if (!std::isfinite(error) || error > 1e-8 * std::max(1., scale))
        throw std::runtime_error(
            "Geodesic step fails its original block equations");
    return step;
}
ZeroEnergyGeodesicResult optimizeZeroEnergyGeodesic(
    const M& omega, double radius, const std::vector<V>& initial,
    const ZeroEnergyGeodesicPotential& potential,
    const ZeroEnergyGeodesicOptions& options,
    const std::function<void(const ZeroEnergyGeodesicResult&)>& retain)
{
    require(bool(potential.evaluate) && bool(potential.searchHessians),
            "Native geodesic value and search-curvature callbacks required");
    for (double value:
         {options.forceTolerance, options.momentumTolerance,
          options.radiusTolerance, options.meshTolerance,
          options.energyTolerance, options.maximumStep, options.meshStiffness})
        require(value > 0 && std::isfinite(value),
                "Positive finite geodesic search scales required");
    require(options.maximumBacktracks > 0,
            "Geodesic line search needs at least one trial");
    std::size_t evaluations = 0, batches = 0, hessians = 0, proposals = 0,
                rejectedProposals = 0;
    auto measure = [&](const std::vector<V>& q, bool* observed = nullptr) {
        ZeroEnergyGeodesicResult result;
        result.path = q;
        result.native = potential.evaluate(q);
        evaluations += q.size();
        ++batches;
        if (observed) *observed = true;
        result.evaluation = evaluateZeroEnergyGeodesic(
            omega, radius, q, result.native, options.meshStiffness, {},
            options.meshWeights);
        const auto& e = result.evaluation;
        result.converged = e.tailPointsOutward && e.turningPointsInward &&
                           e.forceResidual <= options.forceTolerance &&
                           e.momentumResidual <= options.momentumTolerance &&
                           e.radiusResidual <= options.radiusTolerance &&
                           e.meshResidual <= options.meshTolerance &&
                           e.turningEnergyResidual <= options.energyTolerance;
        result.evaluations = evaluations;
        result.batchEvaluations = batches;
        result.searchHessianEvaluations = hessians;
        result.modelProposals = proposals;
        result.rejectedModelProposals = rejectedProposals;
        return result;
    };
    require(initial.size() >= 3 && initial.front().size() > 0 &&
                initial.front().allFinite() && radius > 0 &&
                std::isfinite(radius) && initial.front().norm() > 0,
            "A finite nonzero initial matching cut is required");
    auto feasibleInitial = initial;
    const double initialRadius = feasibleInitial.front().norm();
    require(
        std::abs(initialRadius - radius) <= options.maximumStep * (1 + 1e-12),
        "Initial matching-radius restoration exceeds the native displacement "
        "bound");
    feasibleInitial.front() *= radius / initialRadius;
    auto state = measure(feasibleInitial);
    if (retain) retain(state);
    // The merit scales each independent boundary, transverse-force, mesh and
    // turning-energy equation by its own physical tolerance.
    for (std::size_t iteration = 0;
         !state.converged && iteration < options.maximumIterations;
         ++iteration) {
        // Momentum and radius have separate physical tolerances. Their merit
        // uses each trial's tangent frame so a rotated angular residual cannot
        // acquire the radial constraint's units or tolerance.
        auto frameNorm = [&](const ZeroEnergyGeodesicResult& point,
                             bool includeTurningEnergy = true) {
            const auto& q = point.path;
            const auto& e = point.evaluation;
            double norm =
                std::hypot(e.momentumResidual / options.momentumTolerance,
                           e.radiusResidual / options.radiusTolerance);
            for (std::size_t j = 1; j + 1 < q.size(); ++j) {
                const V left = (q[j] - q[j - 1]).normalized(),
                        right = (q[j + 1] - q[j]).normalized();
                const V tangent = options.meshWeights.empty()
                                      ? V((left + right).normalized())
                                      : meshGeometry(q[j - 1], q[j], q[j + 1],
                                                     options.meshWeights[j - 1],
                                                     options.meshWeights[j])
                                            .tangent;
                const double along = e.residual[j].dot(tangent);
                const V transverse = e.residual[j] - along * tangent;
                norm = std::hypot(
                    norm, blueNorm2(transverse) / options.forceTolerance);
                norm = std::hypot(norm, along / (options.meshStiffness *
                                                 options.meshTolerance));
            }
            const V chord = q.back() - q[q.size() - 2],
                    tangent = chord.normalized();
            const double along = e.residual.back().dot(tangent);
            const V transverse = e.residual.back() - along * tangent;
            norm = std::hypot(norm,
                              blueNorm2(transverse) / options.forceTolerance);
            return includeTurningEnergy
                       ? std::hypot(norm, along * chord.norm() /
                                              options.energyTolerance)
                       : norm;
        };
        const double initialFrameNorm = frameNorm(state);
        const V initialMesh =
            geodesicMeshConstraints(state.path, options.meshWeights);
        double trialStepLimit = options.maximumStep;
        auto attempt = [&](const std::vector<V>& step,
                           std::size_t maximumBacktracks, const V& meshChange,
                           bool returnAfterObservation = false) {
            double maximum = 0;
            for (const auto& value: step) {
                const double length = value.norm();
                if (!std::isfinite(length)) return false;
                maximum = std::max(maximum, length);
            }
            double scale =
                maximum > trialStepLimit ? trialStepLimit / maximum : 1.;
            if (!std::isfinite(scale) || !(scale > 0)) return false;
            for (std::size_t trial = 0; trial < maximumBacktracks && scale > 0;
                 ++trial, scale *= .5) {
                auto q = state.path;
                for (std::size_t j = 0; j < q.size(); ++j)
                    q[j] += scale * step[j];
                const double rawRadius = q.front().norm();
                if (!(rawRadius > 0) || !std::isfinite(rawRadius)) continue;
                q.front() *= radius / rawRadius;
                try {
                    q = retractGeodesicMesh(q, options.meshWeights,
                                            options.meshTolerance / 16.,
                                            initialMesh + scale * meshChange);
                } catch (const std::domain_error&) {
                    continue;
                }
                double displacement = 0;
                for (std::size_t j = 0; j < q.size(); ++j)
                    displacement =
                        std::max(displacement, (q[j] - state.path[j]).norm());
                if (displacement > options.maximumStep * (1 + 1e-12)) continue;
                bool observed = false;
                try {
                    auto next = measure(q, &observed);
                    if (options.restoreTurningEnergy &&
                        next.evaluation.turningEnergyResidual >
                            options.energyTolerance &&
                        frameNorm(next, false) < initialFrameNorm) {
                        std::vector<ZeroEnergyGeodesicResult> contours;
                        projectSphereEnergy(
                            next.path[next.path.size() - 2], next.path.back(),
                            next.native.back(), 0., options.energyTolerance,
                            [&](const V& point) {
                                if ((point - state.path.back()).norm() >
                                    options.maximumStep * (1 + 1e-12))
                                    throw std::domain_error(
                                        "Native contour restoration exceeds "
                                        "the displacement bound");
                                auto restored = next.path;
                                restored.back() = point;
                                contours.push_back(measure(restored));
                                return contours.back().native.back();
                            });
                        for (auto& contour: contours) {
                            const auto& e = contour.evaluation;
                            if ((state.evaluation.tailPointsOutward &&
                                 !e.tailPointsOutward) ||
                                (state.evaluation.turningPointsInward &&
                                 !e.turningPointsInward))
                                continue;
                            if (frameNorm(contour) < frameNorm(next))
                                next = std::move(contour);
                        }
                    }
                    if ((state.evaluation.tailPointsOutward &&
                         !next.evaluation.tailPointsOutward) ||
                        (state.evaluation.turningPointsInward &&
                         !next.evaluation.turningPointsInward)) {
                        if (returnAfterObservation) return false;
                        continue;
                    }
                    if (next.converged || frameNorm(next) < initialFrameNorm) {
                        next.acceptedSteps = state.acceptedSteps + 1;
                        state = std::move(next);
                        if (retain) retain(state);
                        return true;
                    }
                    if (returnAfterObservation) return false;
                } catch (const std::invalid_argument&) {
                    if (returnAfterObservation && observed) return false;
                    continue;
                } catch (const std::domain_error&) {
                    if (returnAfterObservation && observed) return false;
                    continue;
                }
            }
            return false;
        };
        bool accepted = false;
        if (potential.propose)
            for (std::size_t modelTrial = 0; modelTrial < 2 && !accepted;
                 ++modelTrial) {
                state.evaluations = evaluations;
                state.batchEvaluations = batches;
                state.searchHessianEvaluations = hessians;
                state.modelProposals = proposals;
                state.rejectedModelProposals = rejectedProposals;
                const auto proposed = potential.propose(state);
                if (!proposed.empty()) {
                    require(proposed.size() == state.path.size(),
                            "Geodesic model proposal image count differs");
                    std::vector<V> step;
                    double maximum = 0;
                    bool finiteProposal = true;
                    for (std::size_t j = 0; j < proposed.size(); ++j) {
                        require(proposed[j].size() == state.path[j].size(),
                                "Invalid geodesic model proposal metric or "
                                "coordinate");
                        const V delta = proposed[j] - state.path[j];
                        const double length = delta.norm();
                        if (!proposed[j].allFinite() ||
                            !std::isfinite(length)) {
                            finiteProposal = false;
                            break;
                        }
                        step.push_back(delta);
                        maximum = std::max(maximum, length);
                    }
                    if (!finiteProposal) {
                        ++proposals;
                        ++rejectedProposals;
                        continue;
                    }
                    if (maximum > 0) {
                        ++proposals;
                        try {
                            auto endpoint = proposed;
                            const double endpointRadius =
                                endpoint.front().norm();
                            if (!(endpointRadius > 0) ||
                                !std::isfinite(endpointRadius))
                                throw std::domain_error(
                                    "Finite model matching cut required");
                            endpoint.front() *= radius / endpointRadius;
                            const V meshChange =
                                geodesicMeshConstraints(endpoint,
                                                        options.meshWeights) -
                                initialMesh;
                            accepted = attempt(step, options.maximumBacktracks,
                                               meshChange, true);
                        } catch (const std::domain_error&) {
                            accepted = false;
                        }
                        if (!accepted) {
                            ++rejectedProposals;
                            trialStepLimit =
                                .5 * std::min(trialStepLimit, maximum);
                        }
                    } else
                        break;
                } else
                    break;
            }
        if (!accepted) {
            trialStepLimit = options.maximumStep;
            const auto search = potential.searchHessians(state.path);
            hessians += state.path.size();
            auto quadratic = evaluateZeroEnergyGeodesic(
                omega, radius, state.path, state.native, options.meshStiffness,
                search, options.meshWeights);
            const auto d = state.path.front().size();
            const V radial = state.path.front().normalized();
            const M identity = M::Identity(d, d),
                    projection = identity - radial * radial.transpose();
            // Parallel transport removes K*r from the Cartesian residual
            // derivative, where K=dt*t^T-t*dt^T. The resulting Newton equation
            // decreases the separate physical and mesh residual components.
            auto transport = [&](M& block, const V& tangent, const V& residual,
                                 const M& dt) {
                const double along = residual.dot(tangent);
                const V transverse = residual - along * tangent;
                block += tangent * (transverse.transpose() * dt) - along * dt;
            };
            transport(quadratic.diagonal.front(), radial,
                      quadratic.residual.front(),
                      projection / state.path.front().norm());
            for (std::size_t j = 1; j + 1 < state.path.size(); ++j) {
                const V previous = state.path[j] - state.path[j - 1],
                        next = state.path[j + 1] - state.path[j];
                const double a = previous.norm(), b = next.norm();
                const V u = previous / a, v = next / b, both = u + v;
                V tangent = both.normalized();
                MeshGeometry graded;
                if (!options.meshWeights.empty()) {
                    graded = meshGeometry(
                        state.path[j - 1], state.path[j], state.path[j + 1],
                        options.meshWeights[j - 1], options.meshWeights[j]);
                    tangent = graded.tangent;
                }
                const M normal = identity - tangent * tangent.transpose();
                for (int side = -1; side <= 1; ++side) {
                    const double before = side == -1 ? 1. : 0.,
                                 here = side == 0 ? 1. : 0.,
                                 after = side == 1 ? 1. : 0.;
                    M dt;
                    if (options.meshWeights.empty()) {
                        const M derivative =
                            (here - before) / a *
                                (identity - u * u.transpose()) +
                            (after - here) / b * (identity - v * v.transpose());
                        dt = (derivative -
                              tangent * (tangent.transpose() * derivative)) /
                             both.norm();
                    } else {
                        const double hm = graded.left, hp = graded.right;
                        const double coefficient = (hp / hm * (here - before) +
                                                    hm / hp * (after - here)) /
                                                   (hm + hp);
                        dt = (coefficient / graded.speed) * normal;
                    }
                    M& block = side == -1 ? quadratic.lower[j]
                                          : (side == 0 ? quadratic.diagonal[j]
                                                       : quadratic.upper[j]);
                    transport(block, tangent, quadratic.residual[j], dt);
                }
            }
            const V chord =
                        state.path.back() - state.path[state.path.size() - 2],
                    tangent = chord.normalized();
            const M turnNormal = identity - tangent * tangent.transpose();
            transport(quadratic.lower.back(), tangent,
                      quadratic.residual.back(), M(-turnNormal / chord.norm()));
            transport(quadratic.diagonal.back(), tangent,
                      quadratic.residual.back(), M(turnNormal / chord.norm()));
            std::vector<V> step;
            try {
                step = solveZeroEnergyGeodesicStep(quadratic);
            } catch (const std::exception& error) {
                state.failure = error.what();
                break;
            }
            accepted = attempt(step, options.maximumBacktracks, -initialMesh);
        }
        if (!accepted) {
            state.failure =
                "Native geodesic residual does not decrease along the search "
                "step";
            break;
        }
    }
    if (!state.converged && state.failure.empty())
        state.failure = "Maximum native geodesic iterations reached";
    state.evaluations = evaluations;
    state.batchEvaluations = batches;
    state.searchHessianEvaluations = hessians;
    state.modelProposals = proposals;
    state.rejectedModelProposals = rejectedProposals;
    return state;
}
}  // namespace gpr::quantum
