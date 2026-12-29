// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "EndpointConnectivity.h"

#include <array>
#include <exception>

#include "../neb/RgsaddleClient.h"
#include "../neb/RgsaddleSurface.h"

namespace gpr::optim::endpoint_detail {
namespace {

std::string formatBonds(std::vector<std::string> edges)
{
    std::sort(edges.begin(), edges.end());
    std::ostringstream out;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (i != 0) out << ",";
        out << edges[i];
    }
    return out.str();
}

}  // namespace

RelaxedPoint relaxWithLbfgs(MinimizerState& state, Eigen::VectorXd x,
                            double tolerance, int max_steps,
                            double initial_step, double max_move, int memory)
{
    RelaxedPoint point;
    point.position = std::move(x);
    point.stopped = state.stopped;
    if (state.failed || state.stopped || point.position.size() != state.n ||
        state.n <= 0 || state.n % 3 != 0 || !(tolerance > 0.0) ||
        !std::isfinite(tolerance) || max_steps < 0)
        return point;

    neb::RgsaddleClient::requireCompatible();
    rgsaddle_irc_relax_config_t config{};
    config.version = RGSADDLE_VERSION_INIT;
    config.force_tol = tolerance;
    config.initial_step = initial_step;
    config.max_atom_move = max_move > 0.0
                               ? std::min(max_move, endpointAtomLimit)
                               : endpointAtomLimit;
    config.max_steps = max_steps;
    config.memory = memory;

    struct Callback {
        MinimizerState& state;
        std::exception_ptr error;
    } callback{state, {}};
    const auto surface =
        [](void* context,
           rgsaddle_surface_request_t* request) noexcept -> rgsaddle_status_t {
        auto& host = *static_cast<Callback*>(context);
        return neb::detail::evaluateSurface(
            request, [&](const auto& positions, Observation& batch) {
                if (positions.rows() != 1 || positions.cols() != host.state.n)
                    return RGSADDLE_SHAPE;
                try {
                    double energy = 0.0;
                    Eigen::VectorXd gradient;
                    if (!host.state.oracle(positions.row(0).transpose(), energy,
                                           gradient))
                        return RGSADDLE_SURFACE_FAILED;
                    batch.E.setConstant(1, 1, energy);
                    batch.G = gradient.transpose();
                    return RGSADDLE_OK;
                } catch (...) {
                    host.error = std::current_exception();
                    return RGSADDLE_SURFACE_FAILED;
                }
            });
    };
    rgsaddle_report_t report{};
    const auto status =
        rgsaddle_irc_relax(&config, state.n / 3, point.position.data(), surface,
                           &callback, &point.energy, &report);
    if (callback.error) std::rethrow_exception(callback.error);
    if (status != RGSADDLE_OK) {
        point.stopped = state.stopped;
        state.failed = !state.stopped;
        return point;
    }
    point.max_force = report.max_force;
    point.steps = static_cast<int>(report.iteration);
    point.converged = report.status == RGSADDLE_STATUS_CONVERGED;
    return point;
}

bool matchEndpoints(EndpointConnectivityReport& report,
                    const Eigen::VectorXd& reactant,
                    const Eigen::VectorXd& product,
                    const std::vector<int>& atomic_numbers)
{
    neb::RgsaddleClient::requireCompatible();
    const std::size_t n = atomic_numbers.size();
    if (n == 0 || n > std::numeric_limits<std::size_t>::max() / n ||
        n > static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max() /
                                     3))
        return false;
    const auto size = static_cast<Eigen::Index>(3 * n);
    if (reactant.size() != size || product.size() != size ||
        report.forward_position.size() != size ||
        report.reverse_position.size() != size)
        return false;
    std::vector<double> radii;
    radii.reserve(n);
    for (int number: atomic_numbers)
        radii.push_back(geometry::covalentRadiusOr(number, 0.0));
    std::vector<std::uint8_t> masks(n * (n - 1) / 2);
    rgsaddle_irc_match_t match{};
    // A probe without a resolved positive mode has no harmonic radius.
    const auto curvature = [](double value) {
        return std::isnan(value) ? 0.0 : value;
    };
    const int status = rgsaddle_irc_match_endpoints(
        static_cast<std::int64_t>(n), radii.data(), 1.2, reactant.data(),
        product.data(), report.forward_position.data(),
        report.reverse_position.data(), report.comparison_tolerance,
        curvature(report.lambda_reactant), curvature(report.lambda_product),
        &match, masks.data());
    if (status != RGSADDLE_OK) return false;

    report.separation = match.separation;
    report.reactant_ball = match.radii[0];
    report.product_ball = match.radii[1];
    report.forward_reactant = match.rmsd[0][0];
    report.forward_product = match.rmsd[0][1];
    report.reverse_reactant = match.rmsd[1][0];
    report.reverse_product = match.rmsd[1][1];
    report.graph_applicable = match.graph_applicable != 0;
    report.ball_applicable = match.balls_applicable != 0;
    report.graph_connected = !report.unresolved && match.graph != 0;
    report.ball_matched = !report.unresolved && match.balls != 0;
    report.connected = !report.unresolved && !report.ambiguous &&
                       report.forward_force < report.comparison_tolerance &&
                       report.reverse_force < report.comparison_tolerance &&
                       match.assignment != 0;

    std::array<std::vector<std::string>, 4> bonds;
    std::size_t pair = 0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const auto mask = masks[pair++];
            if (!mask) continue;
            const auto edge = std::to_string(i) + "-" + std::to_string(j);
            for (std::size_t k = 0; k < bonds.size(); ++k)
                if (mask & (1u << k)) bonds[k].push_back(edge);
        }
    }
    report.reactant_bonds = formatBonds(std::move(bonds[0]));
    report.product_bonds = formatBonds(std::move(bonds[1]));
    report.forward_bonds = formatBonds(std::move(bonds[2]));
    report.reverse_bonds = formatBonds(std::move(bonds[3]));
    return true;
}

}  // namespace gpr::optim::endpoint_detail
