// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "QuadraticFrame.h"

#include <Eigen/QR>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <utility>

#include "../auxiliary/InternalCoordinates.h"
#include "../auxiliary/ReactiveAtomTypes.h"

namespace gpr::optim {
namespace {

/// Least-norm right inverse of a chart Jacobian on mass-weighted
/// coordinates; empty when its rows are dependent.
Eigen::MatrixXd liftOf(const Eigen::MatrixXd& jacobian)
{
    if (jacobian.rows() == 0 || !jacobian.allFinite()) return {};
    const Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> factor(
        jacobian);
    if (factor.info() != Eigen::Success || factor.rank() != jacobian.rows())
        return {};
    return factor.pseudoInverse();
}

}  // namespace

QuadraticFrame::QuadraticFrame(Eigen::VectorXd anchor,
                               Eigen::VectorXd root_masses)
    : anchor_(std::move(anchor)), root_(std::move(root_masses))
{
    if (anchor_.size() == 0 || root_.size() != anchor_.size() ||
        !anchor_.allFinite() || !root_.allFinite() ||
        !(root_.array() > 0.0).all())
        throw std::invalid_argument(
            "quadratic frame needs a finite geometry and positive masses");
}

QuadraticFrame::QuadraticFrame(
    std::shared_ptr<const geometry::InternalCoordinateChart> chart,
    Eigen::VectorXd root_masses)
    : QuadraticFrame(chart ? chart->anchor() : Eigen::VectorXd(),
                     std::move(root_masses))
{
    chart_ = std::move(chart);
    jacobian_ =
        chart_->tangentBasis().transpose() * root_.cwiseInverse().asDiagonal();
    lift_ = liftOf(jacobian_);
    if (lift_.size() == 0)
        throw std::invalid_argument(
            "quadratic frame needs a chart with independent coordinates");
}

Eigen::MatrixXd QuadraticFrame::coordinateCurvature(
    const Eigen::VectorXd& positions, const Eigen::MatrixXd& lift,
    const Eigen::VectorXd& gradient) const
{
    try {
        const Eigen::MatrixXd cartesian =
            chart_->weightedHessian(positions, lift.transpose() * gradient);
        return root_.cwiseInverse().asDiagonal() * cartesian *
               root_.cwiseInverse().asDiagonal();
    } catch (const geometry::UndefinedInternalCoordinate&) {
        return {};
    }
}

Eigen::MatrixXd QuadraticFrame::coordinateHessian(
    const Eigen::MatrixXd& hessian, const Eigen::VectorXd& gradient) const
{
    if (!internal()) return hessian;
    const Eigen::MatrixXd curvature =
        coordinateCurvature(anchor_, lift_, gradient);
    if (curvature.size() == 0) return {};
    return hessian - curvature;
}

Eigen::VectorXd QuadraticFrame::reach(const Eigen::VectorXd& step) const
{
    const Eigen::VectorXd cartesian = step.cwiseQuotient(root_);
    if (!internal()) return anchor_ + cartesian;
    try {
        auto report = chart_->internalCoordinates().retractLinearizedReport(
            anchor_, cartesian);
        if (report.status != geometry::RetractionStatus::Retracted ||
            !report.positions.allFinite())
            return {};
        return std::move(report.positions);
    } catch (const geometry::UndefinedInternalCoordinate&) {
        return {};
    } catch (const geometry::InternalCoordinateRetractionFailed&) {
        return {};
    }
}

QuadraticFrame::Prediction QuadraticFrame::predict(
    const Eigen::MatrixXd& coordinate_hessian, const Eigen::VectorXd& gradient,
    const Eigen::VectorXd& positions) const
{
    Prediction out;
    out.positions = positions;
    if (!internal()) {
        out.coordinates = (positions - anchor_).cwiseProduct(root_);
        const Eigen::VectorXd response = coordinate_hessian * out.coordinates;
        out.energy_change = (gradient + 0.5 * response).dot(out.coordinates);
        out.carried_gradient = gradient;
        out.gradient = gradient + response;
        out.valid = out.gradient.allFinite();
        return out;
    }
    try {
        out.coordinates = chart_->coordinates(positions);
        out.jacobian =
            chart_->jacobian(positions) * root_.cwiseInverse().asDiagonal();
    } catch (const geometry::UndefinedInternalCoordinate&) {
        return out;
    }
    const Eigen::VectorXd coordinate_gradient = lift_.transpose() * gradient;
    const Eigen::VectorXd response =
        lift_.transpose() * (coordinate_hessian * (lift_ * out.coordinates));
    out.energy_change =
        (coordinate_gradient + 0.5 * response).dot(out.coordinates);
    out.carried_gradient = out.jacobian.transpose() * coordinate_gradient;
    out.gradient = out.carried_gradient + out.jacobian.transpose() * response;
    out.valid = out.coordinates.allFinite() && out.jacobian.allFinite() &&
                out.gradient.allFinite();
    return out;
}

Eigen::MatrixXd QuadraticFrame::carryHessian(
    const Eigen::MatrixXd& coordinate_hessian, const Prediction& arrival,
    const Eigen::VectorXd& measured_gradient, const SecantUpdate& update) const
{
    if (!arrival.valid) return {};
    const Eigen::VectorXd change = measured_gradient - arrival.carried_gradient;
    if (!internal()) {
        Eigen::MatrixXd carried = coordinate_hessian;
        update(carried, arrival.coordinates, change);
        return carried;
    }
    const Eigen::MatrixXd lift = liftOf(arrival.jacobian);
    if (lift.size() == 0) return {};
    const Eigen::MatrixXd transport = lift_ * arrival.jacobian;
    Eigen::MatrixXd carried =
        transport.transpose() * coordinate_hessian * transport;
    carried = 0.5 * (carried + carried.transpose()).eval();
    update(carried, lift * arrival.coordinates, change);
    const Eigen::MatrixXd curvature =
        coordinateCurvature(arrival.positions, lift, measured_gradient);
    if (curvature.size() == 0) return {};
    return carried + curvature;
}

Eigen::VectorXd QuadraticFrame::carryDirection(const Eigen::VectorXd& direction,
                                               const Prediction& arrival) const
{
    if (!internal()) return direction.normalized();
    const Eigen::MatrixXd lift = liftOf(arrival.jacobian);
    if (lift.size() == 0) return direction.normalized();
    return (lift * (jacobian_ * direction)).normalized();
}

std::size_t carryingFrame(
    const std::vector<QuadraticFrame>& frames,
    const std::vector<QuadraticFrame::Prediction>& arrivals,
    const Eigen::VectorXd& measured_gradient)
{
    const std::size_t count = std::min(frames.size(), arrivals.size());
    std::size_t straight = count;
    std::size_t internal = count;
    for (std::size_t k = 0; k < count; ++k) {
        std::size_t& place = frames[k].internal() ? internal : straight;
        if (arrivals[k].valid && place == count) place = k;
    }
    if (internal == count) return straight == count ? 0 : straight;
    if (straight == count) return internal;
    const Eigen::VectorXd& expected = arrivals[straight].gradient;
    const double apart = (arrivals[internal].gradient - expected).norm();
    const double missed = (measured_gradient - expected).norm();
    return missed < 0.5 * apart ? straight : internal;
}

std::shared_ptr<const geometry::InternalCoordinateChart> spanningInternalChart(
    const Eigen::VectorXd& positions, const std::vector<int>& atomic_numbers,
    const std::array<double, 9>& cell, Eigen::Index dimension)
{
    const Eigen::Index dof = positions.size();
    // Internal coordinates leave the translations of a cell and the rigid
    // motions of a molecule out. Frozen atoms fix that frame, and every
    // moving coordinate is then a vibration.
    if (dof < 9 || dof % 3 != 0 || dimension < 1 || dimension + 3 > dof)
        return nullptr;
    const int n_atoms = static_cast<int>(dof / 3);
    using Bonds = std::vector<std::pair<int, int>>;
    const std::array<std::function<Bonds()>, 3> graphs = {
        [&] {
            return geometry::connectedBondGraph(positions, atomic_numbers,
                                                cell);
        },
        [&] {
            return geometry::relativeNeighborhoodBondGraph(n_atoms, positions,
                                                           {}, cell);
        },
        [&] {
            return geometry::gabrielBondGraph(n_atoms, positions, {}, cell);
        }};
    for (const auto& graph: graphs) {
        // A species without a covalent radius, coincident atoms and an
        // undefined primitive each rule out one graph.
        try {
            auto primitives =
                geometry::primitiveTopologyFromBondGraph(n_atoms, graph());
            auto chart =
                std::make_shared<const geometry::InternalCoordinateChart>(
                    std::make_shared<const geometry::InternalCoordinateSet>(
                        n_atoms, std::vector<char>{}, std::move(primitives),
                        cell),
                    positions);
            if (chart->rank() == dimension) return chart;
        } catch (const std::invalid_argument&) {
        }
    }
    return nullptr;
}

}  // namespace gpr::optim
