// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <string>

#include "OieOracleConsensus.h"

namespace gpr::neb {

/// Independent Cartesian force measurements for a central-difference Hessian.
/// Column zero is the center; columns 2*j+1 and 2*j+2 displace coordinate j.
struct CartesianOracleStencil {
    Eigen::MatrixXd positions;
    detail::OwnedImageState observations;
    double displacement = 0.0;
    double wall_seconds = 0.0;

    bool complete() const
    {
        return positions.cols() > 0 &&
               observations.valid.size() ==
                   static_cast<std::size_t>(positions.cols()) &&
               std::all_of(observations.valid.begin(), observations.valid.end(),
                           [](char valid) { return valid != 0; });
    }
};

/// Every displacement of the stencil is one point of one oracle step: the
/// points are shared out over the ranks and each rank's points go through
/// @p batch_oracle in one call when one is given.
template <typename Oracle>
CartesianOracleStencil evaluateCartesianOracleStencil(
    const Eigen::VectorXd& center, double displacement, const Oracle& oracle,
    const NEBBatchOracle* batch_oracle = nullptr, Eigen::Index batch_chunk = 0)
{
    if (center.size() == 0 || center.size() % 3 != 0 || !center.allFinite() ||
        !(displacement > 0.0) || !std::isfinite(displacement))
        throw std::invalid_argument("invalid Cartesian oracle stencil");
    const auto start = std::chrono::steady_clock::now();
    const Eigen::VectorXd x = detail::broadcastRootVector(center);
    CartesianOracleStencil result;
    result.displacement = displacement;
    result.positions = x.replicate(1, 2 * x.size() + 1);
    for (Eigen::Index j = 0; j < x.size(); ++j) {
        result.positions(j, 2 * j + 1) += displacement;
        result.positions(j, 2 * j + 2) -= displacement;
    }
    result.observations = detail::evaluateOwnedOraclePositions(
        result.positions, oracle, batch_oracle, batch_chunk);
    result.wall_seconds = detail::allreduceFinitePositiveMaximum(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count());
    return result;
}

/// Write measured gradients in eV/A without Hessian projection or mass
/// weighting.
inline void writeCartesianOracleStencil(const std::string& path,
                                        const CartesianOracleStencil& stencil,
                                        const std::vector<int>& atomic_numbers,
                                        const std::array<double, 9>& cell,
                                        int oracle_calls)
{
    std::ofstream output(path);
    output << std::setprecision(17);
    const auto write_array = [&](Eigen::Index count, auto value) {
        output << '[';
        for (Eigen::Index i = 0; i < count; ++i) {
            if (i) output << ',';
            output << value(i);
        }
        output << ']';
    };
    const auto write_rows = [&](const Eigen::MatrixXd& matrix) {
        output << '[';
        for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
            if (row) output << ',';
            write_array(matrix.cols(),
                        [&](auto col) { return matrix(row, col); });
        }
        output << ']';
    };
    output << "{\"schema_version\":1,\"complete\":"
           << (stencil.complete() ? "true" : "false")
           << ",\"displacement_A\":" << stencil.displacement
           << ",\"wall_s\":" << stencil.wall_seconds
           << ",\"oracle_calls\":" << oracle_calls << ",\"atomic_numbers\":";
    write_array(atomic_numbers.size(),
                [&](auto i) { return atomic_numbers[i]; });
    output << ",\"cell_A\":";
    write_array(cell.size(), [&](auto i) { return cell[i]; });
    output << ",\"positions_A\":";
    write_rows(stencil.positions.transpose());
    output << ",\"energies_eV\":";
    write_array(stencil.observations.energy.size(),
                [&](auto i) { return stencil.observations.energy[i]; });
    output << ",\"gradients_eV_per_A\":";
    write_rows(stencil.observations.gradient);
    output << "}\n";
    output.close();
    if (!output)
        throw std::runtime_error("cannot write Cartesian oracle stencil");
}

}  // namespace gpr::neb
