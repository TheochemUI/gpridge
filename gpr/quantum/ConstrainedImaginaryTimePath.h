// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpr/quantum/PotentialPath.h"

namespace gpr::quantum {

struct ConstrainedImaginaryTimeSample {
    double time{};
    double pathCoordinate{};
    double pathVelocity{};
    Eigen::VectorXd position;
    Eigen::VectorXd velocity;
};

struct ConstrainedImaginaryTimeTrajectory {
    std::vector<ConstrainedImaginaryTimeSample> samples;
    double halfPeriod{};
    double period{};
    double temperature{};
    double maximumEnergyDrift{};
    std::string turningPointEvent;
    double turningPointCoordinateCorrection{};
};

struct IsoenergyTurningPointRefinement {
    std::vector<Eigen::VectorXd> path;
    std::size_t energyEvaluations{};
    double maximumDisplacement{};
    double initialMaximumEnergyResidual{};
    double maximumEnergyResidual{};
};

// Project both path ends onto the common energy contour before constructing
// the periodic orbit. The instanton energy integral requires equal turning
// energies at the two ends.
template <class NativeEvaluate, class NativeEnergy>
inline IsoenergyTurningPointRefinement refineIsoenergyTurningPoints(
    const std::vector<Eigen::VectorXd>& cartesianPath, double contourEnergy,
    NativeEvaluate&& evaluate, NativeEnergy&& nativeEnergy,
    std::size_t maximumIterations = 32, double maximumStepBohr = .1,
    double energyTolerance = 1e-12)
{
    using V = Eigen::VectorXd;
    if (cartesianPath.size() < 3 || !std::isfinite(contourEnergy) ||
        !maximumIterations || !(maximumStepBohr > 0) ||
        !std::isfinite(maximumStepBohr) || !(energyTolerance > 0) ||
        !std::isfinite(energyTolerance))
        throw std::invalid_argument(
            "Finite contour energy and turning-point controls required");
    IsoenergyTurningPointRefinement result;
    result.path = cartesianPath;
    for (const auto endpoint: {std::size_t{0}, result.path.size() - 1}) {
        V& x = result.path[endpoint];
        const V initial = x;
        for (std::size_t iteration = 0; iteration < maximumIterations;
             ++iteration) {
            const double residual = nativeEnergy(x) - contourEnergy;
            ++result.energyEvaluations;
            result.initialMaximumEnergyResidual = std::max(
                result.initialMaximumEnergyResidual, std::abs(residual));
            if (std::abs(residual) <= energyTolerance) break;
            const auto value = evaluate(x);
            if (value.gradient.size() != x.size() ||
                !value.gradient.allFinite())
                throw std::runtime_error(
                    "Native turning-point gradient has the wrong shape");
            const double norm2 = value.gradient.squaredNorm();
            if (!(norm2 > 0) || !std::isfinite(norm2))
                throw std::domain_error("Turning contour has no finite normal");
            V step = (-residual / norm2) * value.gradient;
            if (step.norm() > maximumStepBohr)
                step *= maximumStepBohr / step.norm();
            bool accepted = false;
            for (double scale = 1.; scale >= 1. / 256.; scale *= .5) {
                const V candidate = x + scale * step;
                const double candidateResidual =
                    nativeEnergy(candidate) - contourEnergy;
                ++result.energyEvaluations;
                if (std::abs(candidateResidual) < std::abs(residual)) {
                    x = candidate;
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
                throw std::runtime_error(
                    "Turning-point contour projection stalled");
        }
        const double residual = std::abs(nativeEnergy(x) - contourEnergy);
        ++result.energyEvaluations;
        result.maximumEnergyResidual =
            std::max(result.maximumEnergyResidual, residual);
        result.maximumDisplacement =
            std::max(result.maximumDisplacement, (x - initial).norm());
        if (residual > energyTolerance)
            throw std::runtime_error(
                "Turning point did not reach the common energy contour");
    }
    return result;
}

class CartesianNaturalCubicPath {
public:
    using V = Eigen::VectorXd;

private:
    std::vector<double> knots_;
    std::vector<V> values_;
    std::vector<V> second_;

public:
    explicit CartesianNaturalCubicPath(const std::vector<V>& path)
        : values_(path)
    {
        if (path.size() < 3)
            throw std::invalid_argument(
                "Cartesian spline requires at least three path nodes");
        knots_.resize(path.size());
        knots_[0] = 0.;
        for (std::size_t j = 1; j < path.size(); ++j) {
            if (path[j].size() != path.front().size() || !path[j].allFinite())
                throw std::invalid_argument(
                    "Finite consistent Cartesian path coordinates required");
            const double length = (path[j] - path[j - 1]).norm();
            if (!(length > 0) || !std::isfinite(length))
                throw std::invalid_argument(
                    "Distinct Cartesian path nodes required");
            knots_[j] = knots_[j - 1] + length;
        }
        const double total = knots_.back();
        if (!(total > 0) || !std::isfinite(total))
            throw std::invalid_argument(
                "Finite Cartesian path length required");
        for (double& knot: knots_)
            knot /= total;
        second_.assign(path.size(), V::Zero(path.front().size()));
        const Eigen::Index interior =
            static_cast<Eigen::Index>(path.size() - 2);
        Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(interior, interior);
        Eigen::MatrixXd rhs =
            Eigen::MatrixXd::Zero(interior, path.front().size());
        for (Eigen::Index i = 0; i < interior; ++i) {
            const std::size_t j = static_cast<std::size_t>(i + 1);
            const double left = knots_[j] - knots_[j - 1],
                         right = knots_[j + 1] - knots_[j];
            matrix(i, i) = 2 * (left + right);
            if (i) matrix(i, i - 1) = left;
            if (i + 1 < interior) matrix(i, i + 1) = right;
            rhs.row(i) = 6 * ((path[j + 1] - path[j]) / right -
                              (path[j] - path[j - 1]) / left)
                                 .transpose();
        }
        const Eigen::MatrixXd curvature = matrix.ldlt().solve(rhs);
        if (!curvature.allFinite())
            throw std::runtime_error("Cartesian natural spline solve failed");
        for (Eigen::Index i = 0; i < interior; ++i)
            second_[static_cast<std::size_t>(i + 1)] =
                curvature.row(i).transpose();
    }

    std::pair<V, V> evaluate(double r) const
    {
        if (!std::isfinite(r))
            throw std::invalid_argument(
                "Finite Cartesian path coordinate required");
        auto upper = std::upper_bound(knots_.begin(), knots_.end(), r);
        std::size_t i =
            upper == knots_.begin() ? 0
            : upper == knots_.end()
                ? knots_.size() - 2
                : static_cast<std::size_t>(upper - knots_.begin() - 1);
        const double h = knots_[i + 1] - knots_[i], z = r - knots_[i];
        const V b = (values_[i + 1] - values_[i]) / h -
                    h * (2 * second_[i] + second_[i + 1]) / 6.;
        const V c = second_[i] / 2.;
        const V d = (second_[i + 1] - second_[i]) / (6 * h);
        return {values_[i] + z * (b + z * (c + z * d)),
                b + z * (2 * c + 3 * z * d)};
    }

    std::pair<V, V> derivatives(double r) const
    {
        if (!std::isfinite(r))
            throw std::invalid_argument(
                "Finite Cartesian path coordinate required");
        auto upper = std::upper_bound(knots_.begin(), knots_.end(), r);
        std::size_t i =
            upper == knots_.begin() ? 0
            : upper == knots_.end()
                ? knots_.size() - 2
                : static_cast<std::size_t>(upper - knots_.begin() - 1);
        const double h = knots_[i + 1] - knots_[i], z = r - knots_[i];
        const V b = (values_[i + 1] - values_[i]) / h -
                    h * (2 * second_[i] + second_[i + 1]) / 6.;
        const V c = second_[i] / 2.;
        const V d = (second_[i + 1] - second_[i]) / (6 * h);
        return {b + z * (2 * c + 3 * z * d), 2 * c + 6 * z * d};
    }
};

// Integrates constrained Newton motion on the natural cubic Cartesian spline
// under the inverted physical potential. Coordinates and masses use atomic
// units.
template <class NativeEvaluate, class NativeEnergy>
inline ConstrainedImaginaryTimeTrajectory integrateConstrainedImaginaryTimePath(
    const std::vector<Eigen::VectorXd>& cartesianPath,
    const Eigen::VectorXd& masses, NativeEvaluate&& evaluate,
    NativeEnergy&& nativeEnergy, double timeStep = 4.,
    double boltzmann = 3.1668152e-6, std::size_t maximumSteps = 1000000,
    double endTolerance = 1e-3)
{
    using V = Eigen::VectorXd;
    if (masses.size() < 9 || masses.size() % 3 || !masses.allFinite() ||
        !(masses.array() > 0).all() || !(timeStep > 0) ||
        !std::isfinite(timeStep) || !(boltzmann > 0) ||
        !std::isfinite(boltzmann) || !maximumSteps || !(endTolerance > 0) ||
        !std::isfinite(endTolerance))
        throw std::invalid_argument(
            "Finite masses and imaginary-time integration controls required");
    for (const auto& x: cartesianPath)
        if (x.size() != masses.size() || !x.allFinite())
            throw std::invalid_argument(
                "Cartesian path and mass dimensions differ");
    CartesianNaturalCubicPath spline(cartesianPath);
    struct State {
        double r{}, v{};
    };
    auto rhs = [&](const State& y) {
        const auto [x, dx] = spline.evaluate(y.r);
        const auto [unused, d2x] = spline.derivatives(y.r);
        (void)unused;
        const auto value = evaluate(x);
        if (value.gradient.size() != masses.size() ||
            !value.gradient.allFinite())
            throw std::runtime_error(
                "Native imaginary-time path gradient has the wrong shape");
        const double metric = dx.dot(masses.cwiseProduct(dx));
        if (!(metric > 0) || !std::isfinite(metric))
            throw std::domain_error("Cartesian spline has zero mass speed");
        const double force = dx.dot(value.gradient);
        const double curvature = dx.dot(masses.cwiseProduct(d2x));
        const double acceleration = (force - curvature * y.v * y.v) / metric;
        if (!std::isfinite(acceleration))
            throw std::runtime_error(
                "Nonfinite constrained imaginary-time acceleration");
        return State{y.v, acceleration};
    };
    auto add = [](const State& a, const State& b, double scale) {
        return State{a.r + scale * b.r, a.v + scale * b.v};
    };
    auto advance = [&](const State& y, double dt) {
        const State k1 = rhs(y), k2 = rhs(add(y, k1, .5 * dt));
        const State k3 = rhs(add(y, k2, .5 * dt)), k4 = rhs(add(y, k3, dt));
        return State{y.r + dt * (k1.r + 2 * k2.r + 2 * k3.r + k4.r) / 6.,
                     y.v + dt * (k1.v + 2 * k2.v + 2 * k3.v + k4.v) / 6.};
    };
    ConstrainedImaginaryTimeTrajectory result;
    State state{0., 0.};
    double time = 0.;
    const auto [x0, dx0] = spline.evaluate(0.);
    (void)dx0;
    const double energy0 = -nativeEnergy(x0);
    result.samples.push_back(
        {time, state.r, state.v, x0, V::Zero(masses.size())});
    bool reachedTurningPoint = false;
    for (std::size_t step = 0; step < maximumSteps; ++step) {
        double acceptedStep = timeStep;
        State next = advance(state, timeStep);
        if (state.v > 0. && next.v <= 0.) {
            double low = 0., high = timeStep;
            for (int iteration = 0; iteration < 64; ++iteration) {
                const double middle = .5 * (low + high);
                if (advance(state, middle).v > 0.)
                    low = middle;
                else
                    high = middle;
            }
            acceptedStep = .5 * (low + high);
            next = advance(state, acceptedStep);
            result.turningPointCoordinateCorrection = std::abs(next.r - 1.);
            if (result.turningPointCoordinateCorrection > endTolerance)
                throw std::runtime_error(
                    "Imaginary-time velocity reversal lies away from the "
                    "opposite turning point");
            next.r = 1.;
            next.v = 0.;
            result.turningPointEvent = "velocity-reversal";
            reachedTurningPoint = true;
        }
        state = next;
        time += acceptedStep;
        const auto [x, dx] = spline.evaluate(state.r);
        const double energy = nativeEnergy(x);
        const double kinetic =
            .5 * state.v * state.v * dx.dot(masses.cwiseProduct(dx));
        result.maximumEnergyDrift = std::max(
            result.maximumEnergyDrift, std::abs(kinetic - energy - energy0));
        result.samples.push_back({time, state.r, state.v, x, dx * state.v});
        if (reachedTurningPoint) break;
    }
    if (!reachedTurningPoint)
        throw std::runtime_error(
            "Imaginary-time trajectory did not reach the opposite turning "
            "point");
    result.halfPeriod = time;
    result.period = 2 * time;
    result.temperature = 1. / (boltzmann * result.period);
    if (!(result.period > 0) || !std::isfinite(result.temperature))
        throw std::runtime_error(
            "Imaginary-time trajectory has an invalid period");
    return result;
}

inline std::vector<Eigen::VectorXd> sampleBondCenteredImaginaryTimeRing(
    const ConstrainedImaginaryTimeTrajectory& trajectory, std::size_t fullBeads)
{
    if (fullBeads < 4 || fullBeads % 2 || trajectory.samples.size() < 2 ||
        !(trajectory.period > 0) || !std::isfinite(trajectory.period))
        throw std::invalid_argument(
            "Even full ring and complete imaginary-time trajectory required");
    const std::size_t halfBeads = fullBeads / 2;
    std::vector<Eigen::VectorXd> half(halfBeads);
    std::size_t segment = 0;
    for (std::size_t bead = 0; bead < halfBeads; ++bead) {
        const double target =
            trajectory.period * (double(bead) + .5) / double(fullBeads);
        while (segment + 1 < trajectory.samples.size() &&
               target >= trajectory.samples[segment + 1].time)
            ++segment;
        if (segment + 1 >= trajectory.samples.size())
            throw std::out_of_range(
                "Ring time lies beyond the imaginary-time trajectory");
        const auto& a = trajectory.samples[segment];
        const auto& b = trajectory.samples[segment + 1];
        const double dt = b.time - a.time, tau = target - a.time,
                     fraction = tau / dt;
        half[bead] =
            a.position + a.velocity * tau +
            fraction * fraction * (b.position - a.position - a.velocity * dt);
    }
    std::vector<Eigen::VectorXd> ring(fullBeads);
    for (std::size_t bead = 0; bead < halfBeads; ++bead) {
        ring[bead] = half[bead];
        ring[fullBeads - 1 - bead] = half[bead];
    }
    return ring;
}

}  // namespace gpr::quantum
