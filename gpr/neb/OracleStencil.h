// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <system_error>

#include "GPNEB.h"
#include "OieOracleConsensus.h"
#include "gpr/optimization/PhysicalCurvatureBasis.h"

namespace gpr::neb {

/// Independent Cartesian force measurements for a central-difference Hessian.
/// Column zero is the center; columns 2*k+1 and 2*k+2 displace the center
/// by plus and minus the displacement along column k of `directions`, an
/// orthonormal Cartesian set (gpr::optim::vibrationalStencilDirections).
struct CartesianOracleStencil {
    Eigen::MatrixXd positions;
    Eigen::MatrixXd directions;
    detail::OwnedImageState observations;
    double displacement = 0.0;
    double wall_seconds = 0.0;
    bool center_reused = false;

    bool complete() const
    {
        return positions.cols() > 0 &&
               observations.valid.size() ==
                   static_cast<std::size_t>(positions.cols()) &&
               std::all_of(observations.valid.begin(), observations.valid.end(),
                           [](char valid) { return valid != 0; });
    }
};

/// One raw, full Cartesian oracle measurement in the caller's physical frame.
/// The caller guarantees the same species, cell, potential and oracle context
/// as the stencil. Energy is absolute; the gradient has every atomic component
/// without projection, mass weighting or frozen-atom padding.
struct CartesianOracleCenter {
    Eigen::VectorXd position;
    double energy = 0.0;
    Eigen::VectorXd gradient;
};

namespace detail {

template <typename Oracle>
CartesianOracleStencil evaluateCartesianOracleStencilImpl(
    const Eigen::VectorXd& center, double displacement,
    const Eigen::MatrixXd& directions, const Oracle& oracle,
    const CartesianOracleCenter* measured_center,
    const NEBBatchOracle* batch_oracle, Eigen::Index batch_chunk)
{
    if (center.size() == 0 || center.size() % 3 != 0 || !center.allFinite() ||
        !(displacement > 0.0) || !std::isfinite(displacement) ||
        directions.rows() != center.size() || directions.cols() == 0 ||
        directions.cols() > center.size() || !directions.allFinite())
        throw std::invalid_argument("invalid Cartesian oracle stencil");
    const auto start = std::chrono::steady_clock::now();
    const Eigen::VectorXd x = broadcastRootVector(center);
    CartesianOracleStencil result;
    result.displacement = displacement;
    // Every rank displaces along rank zero's directions.
    const Eigen::VectorXd flat =
        broadcastRootVector(Eigen::Map<const Eigen::VectorXd>(
            directions.data(), directions.size()));
    result.directions = Eigen::Map<const Eigen::MatrixXd>(
        flat.data(), directions.rows(), directions.cols());
    result.positions.resize(x.size(), 2 * result.directions.cols() + 1);
    result.positions.col(0) = x;
    result.positions.rightCols(2 * result.directions.cols()) =
        gpr::optim::centralDifferencePoints(x, displacement, result.directions);
    if (measured_center != nullptr) {
        Eigen::VectorXd reuse(1);
        const bool valid =
            measured_center->position.size() == x.size() &&
            measured_center->position.allFinite() &&
            (measured_center->position.array() == x.array()).all() &&
            std::isfinite(measured_center->energy) &&
            measured_center->gradient.size() == x.size() &&
            measured_center->gradient.allFinite();
        reuse(0) = valid ? 1.0 : 0.0;
        result.center_reused = broadcastRootVector(reuse)(0) == 1.0;
    }
    std::pair<double, Eigen::VectorXd> retained;
    if (result.center_reused && measured_center != nullptr)
        retained = {measured_center->energy, measured_center->gradient};
    result.observations = evaluateOwnedOraclePositions(
        result.positions, oracle, batch_oracle, batch_chunk,
        result.center_reused ? &retained : nullptr);
    result.wall_seconds = allreduceFinitePositiveMaximum(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count());
    return result;
}

}  // namespace detail

/// Every displacement of the stencil is one point of one oracle step: the
/// points are shared out over the ranks and each rank's points go through
/// @p batch_oracle in one call when one is given. @p directions are the
/// stencil's orthonormal Cartesian directions, normally
/// gpr::optim::vibrationalStencilDirections at @p center.
template <typename Oracle>
CartesianOracleStencil evaluateCartesianOracleStencil(
    const Eigen::VectorXd& center, double displacement,
    const Eigen::MatrixXd& directions, const Oracle& oracle,
    const NEBBatchOracle* batch_oracle = nullptr, Eigen::Index batch_chunk = 0)
{
    return detail::evaluateCartesianOracleStencilImpl(
        center, displacement, directions, oracle, nullptr, batch_oracle,
        batch_chunk);
}

/// Reuse rank zero's exact measured center, retaining all 2*K+1 rows and their
/// original owners. An invalid, stale or partial root measurement falls back
/// to measuring the full stencil. Other ranks need not supply a measurement.
template <typename Oracle>
CartesianOracleStencil evaluateCartesianOracleStencil(
    const Eigen::VectorXd& center, double displacement,
    const Eigen::MatrixXd& directions, const Oracle& oracle,
    const CartesianOracleCenter& measured_center,
    const NEBBatchOracle* batch_oracle = nullptr, Eigen::Index batch_chunk = 0)
{
    return detail::evaluateCartesianOracleStencilImpl(
        center, displacement, directions, oracle, &measured_center,
        batch_oracle, batch_chunk);
}

/// Central differences of the gradient along each stencil direction, one
/// column per direction. Empty for an incomplete stencil.
inline Eigen::MatrixXd stencilDirectionalActions(
    const CartesianOracleStencil& stencil)
{
    const Eigen::Index count = stencil.directions.cols();
    if (!stencil.complete() || count == 0 ||
        stencil.positions.cols() != 2 * count + 1 ||
        stencil.observations.gradient.rows() != stencil.positions.cols())
        return {};
    Eigen::MatrixXd actions(stencil.positions.rows(), count);
    for (Eigen::Index k = 0; k < count; ++k)
        actions.col(k) = (stencil.observations.gradient.row(2 * k + 1) -
                          stencil.observations.gradient.row(2 * k + 2))
                             .transpose() /
                         (2.0 * stencil.displacement);
    return actions;
}

/// The stencil's Cartesian Hessian columns, column j the action along
/// coordinate j (gpr::optim::hessianColumnsFromDirections about the
/// measured center gradient). Empty for an incomplete stencil.
inline Eigen::MatrixXd stencilHessianColumns(
    const CartesianOracleStencil& stencil)
{
    const Eigen::MatrixXd actions = stencilDirectionalActions(stencil);
    if (actions.size() == 0) return {};
    return gpr::optim::hessianColumnsFromDirections(
        stencil.positions.col(0),
        stencil.observations.gradient.row(0).transpose(), stencil.directions,
        actions);
}

/// Mode-direction probes and the bounds they support. Rows are Cartesian
/// geometries and raw gradients, in the same frame as the central stencil.
/// Absent when the coarse stencil already fixed the index.
struct CartesianStencilRefinement {
    Eigen::MatrixXd positions;
    Eigen::MatrixXd gradients;
    double negative_upper = 0.0;
    double positive_lower = 0.0;
    double negative_pair_upper = 0.0;
    bool first_order = false;
    bool higher_order = false;
};

/// Explicit --oracle-stencil path, or oracle-stencil.json beside the run's
/// output (the HDF5 path for a band, the geometry for a dimer). The parent
/// directory is created by the writer, so a search persists the stencil
/// without a directory prepared ahead of time.
inline std::string oracleStencilDestination(const std::string& requested,
                                            const std::string& anchor)
{
    if (!requested.empty()) return requested;
    std::filesystem::path directory = ".";
    if (!anchor.empty()) {
        const std::filesystem::path file(anchor);
        if (file.has_parent_path() && !file.parent_path().empty())
            directory = file.parent_path();
    }
    return (directory / "oracle-stencil.json").string();
}

/// An unresolved force-stop stencil exits 0 and must not read as certified.
/// label is "unresolved", "yes", or "no". certified is true only for "yes".
struct SaddleCertificateReport {
    const char* label = "no";
    bool certified = false;
};

inline SaddleCertificateReport saddleCertificateReport(
    bool otherwise_certified, bool stencil_measured, bool force_stop_certified,
    bool inconclusive)
{
    if (stencil_measured && inconclusive && !force_stop_certified)
        return {"unresolved", false};
    if (otherwise_certified) return {"yes", true};
    return {"no", false};
}

inline const char* stencilIndexLabel(bool first_order, bool higher_order)
{
    if (first_order && !higher_order) return "first_order";
    if (higher_order && !first_order) return "higher_order";
    return "unresolved";
}

/// Write measured gradients in eV/A without Hessian projection or mass
/// weighting. Schema 1 is the central-difference stencil along the
/// Cartesian axes. Schema 2 is that stencil plus the refinement probes and
/// the bounds they support, so a later reader can reach the same index
/// without another oracle call. Schema 3 adds `directions`, one row per
/// stencil direction (rows 2k+1 and 2k+2 of the positions displace along
/// row k), and may carry the schema 2 refinement block; it is written
/// whenever the directions are not the Cartesian axes.
/// Parent directories of @p path are created.
inline void writeCartesianOracleStencil(
    const std::string& path, const CartesianOracleStencil& stencil,
    const std::vector<int>& atomic_numbers, const std::array<double, 9>& cell,
    int oracle_calls, const CartesianStencilRefinement* refinement = nullptr)
{
    const std::filesystem::path destination(path);
    if (destination.has_parent_path() && !destination.parent_path().empty()) {
        std::error_code mkdir_error;
        std::filesystem::create_directories(destination.parent_path(),
                                            mkdir_error);
        if (mkdir_error)
            throw std::runtime_error("cannot write Cartesian oracle stencil: " +
                                     path + ": " + mkdir_error.message());
    }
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
    const bool write_refinement =
        refinement != nullptr && refinement->positions.rows() > 0 &&
        refinement->positions.cols() == refinement->gradients.cols() &&
        refinement->positions.rows() == refinement->gradients.rows();
    const bool write_directions =
        stencil.directions.size() > 0 &&
        !(stencil.directions.rows() == stencil.directions.cols() &&
          stencil.directions.isIdentity(0.0));
    output << "{\"schema_version\":"
           << (write_directions ? 3 : (write_refinement ? 2 : 1))
           << ",\"complete\":" << (stencil.complete() ? "true" : "false")
           << ",\"displacement_A\":" << stencil.displacement << ",\"wall_s\":";
    // A zero duration is reported as NaN. JSON has no token for it.
    if (std::isfinite(stencil.wall_seconds))
        output << stencil.wall_seconds;
    else
        output << "null";
    output << ",\"oracle_calls\":" << oracle_calls;
    if (stencil.center_reused) output << ",\"center_reused\":true";
    output << ",\"atomic_numbers\":";
    write_array(atomic_numbers.size(),
                [&](auto i) { return atomic_numbers[i]; });
    output << ",\"cell_A\":";
    write_array(cell.size(), [&](auto i) { return cell[i]; });
    output << ",\"positions_A\":";
    write_rows(stencil.positions.transpose());
    if (write_directions) {
        output << ",\"directions\":";
        write_rows(stencil.directions.transpose());
    }
    output << ",\"energies_eV\":";
    write_array(stencil.observations.energy.size(),
                [&](auto i) { return stencil.observations.energy[i]; });
    output << ",\"gradients_eV_per_A\":";
    write_rows(stencil.observations.gradient);
    if (write_refinement) {
        output << ",\"refinement\":{\"positions_A\":";
        write_rows(refinement->positions);
        output << ",\"gradients_eV_per_A\":";
        write_rows(refinement->gradients);
        const char* index = stencilIndexLabel(refinement->first_order,
                                              refinement->higher_order);
        // A bound the refinement did not establish is infinite, and JSON
        // has no token for that: it is written as null.
        const auto write_bound = [&](const char* key, double value) {
            output << ",\"" << key << "\":";
            if (std::isfinite(value))
                output << value;
            else
                output << "null";
        };
        write_bound("negative_upper", refinement->negative_upper);
        write_bound("positive_lower", refinement->positive_lower);
        write_bound("negative_pair_upper", refinement->negative_pair_upper);
        output << ",\"index\":\"" << index << "\",\"first_order\":"
               << (std::strcmp(index, "first_order") == 0 ? "true" : "false")
               << ",\"higher_order\":"
               << (std::strcmp(index, "higher_order") == 0 ? "true" : "false")
               << '}';
    }
    output << "}\n";
    output.close();
    if (!output)
        throw std::runtime_error("cannot write Cartesian oracle stencil: " +
                                 path);
}

}  // namespace gpr::neb
