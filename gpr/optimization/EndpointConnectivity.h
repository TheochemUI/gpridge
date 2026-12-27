// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPRIDGEIZATION_ENDPOINT_CONNECTIVITY_H_
#define GPRIDGEIZATION_ENDPOINT_CONNECTIVITY_H_

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef GPR_HAVE_OPENBLAS
extern "C" void openblas_set_num_threads(int);
#endif

#include <rgmin.h>

#include "../auxiliary/CorderoRadii.h"
#include "../auxiliary/Distance.h"
#include "../auxiliary/ForceNorm.h"
#include "../auxiliary/IRAAlign.h"
#include "../ml/RgminAbi.h"
#include "CartesianMasses.h"
#include "PhysicalCurvatureBasis.h"
#include "StencilIndex.h"

namespace gpr::optim {

/// One geometry the oracle has already answered. A later request at
/// these coordinates, bit for bit, uses this energy and gradient.
struct KnownOracleRow {
    Eigen::VectorXd position;
    double energy = 0.0;
    Eigen::VectorXd gradient;
};

/// Downhill ends of a saddle, compared with the endpoints after those
/// endpoints have been relaxed on the same surface.
///
/// A fixed distance to the deposited coordinates rejects a walk that
/// reached the reactant basin when the deposited reactant still sits
/// up the wall. CH3O's forward end is 0.340 Å from that deposit and
/// 0.746 Å from the product; a 0.30 Å ball misses it. The distance
/// below keeps the file's atom labels and removes only rigid motion,
/// the same indexing the bond graph uses.
struct EndpointConnectivityReport {
    bool reported = false;
    /// The walks are the two endpoints. When the endpoint bond graphs
    /// differ, each end is a force-converged minimum whose graph is one
    /// endpoint's and not the other's. When the graphs are the same,
    /// the fixed-label balls decide. A conformer of a basin is the
    /// same graph at another minimum; its distance is a diagnostic.
    bool connected = false;
    /// The two L-BFGS ends have the bond graphs of the two relaxed
    /// endpoints, one each. False when the endpoints share a graph
    /// (`graph_applicable` is then false and the log prints graph=na).
    bool graph_connected = false;
    /// False when the relaxed endpoints have one bond graph.
    bool graph_applicable = true;
    /// False when the fixed-label separation does not put each
    /// endpoint outside the other's harmonic match ball. The log
    /// prints ball=na. The radius formula is unchanged.
    bool ball_applicable = true;
    /// The fixed-label balls assign the two ends to different
    /// endpoints. A diagnostic when the graphs differ.
    bool ball_matched = false;
    /// The L-BFGS end still has a negative vibrational eigenvalue below
    /// minus the stencil resolution, after a step off that mode.
    bool ambiguous = false;
    /// The IRC stopped before the walk finished. A converged search is
    /// not withdrawn: the ball and the graph are unresolved, not a miss.
    bool unresolved = false;
    /// `--irc-certificate off`. The walk is not run.
    bool skipped = false;
    double separation = std::numeric_limits<double>::quiet_NaN();
    double reactant_ball = std::numeric_limits<double>::quiet_NaN();
    double product_ball = std::numeric_limits<double>::quiet_NaN();
    double lambda_reactant = std::numeric_limits<double>::quiet_NaN();
    double lambda_product = std::numeric_limits<double>::quiet_NaN();
    double lowest_reactant = std::numeric_limits<double>::quiet_NaN();
    double lowest_product = std::numeric_limits<double>::quiet_NaN();
    double resolution_reactant = std::numeric_limits<double>::quiet_NaN();
    double resolution_product = std::numeric_limits<double>::quiet_NaN();
    /// Lowest mass-weighted vibrational eigenvalue of a measured
    /// Cartesian spectrum at the returned image. Quiet when that
    /// spectrum was not measured.
    double saddle_curvature = std::numeric_limits<double>::quiet_NaN();
    /// True when `saddle_curvature` is that measured eigenvalue. False
    /// when the walk used a model direction that the true force showed
    /// to be downhill: one descent direction, not an index.
    bool saddle_index_measured = true;
    /// True central curvature along the walked direction,
    /// (g(x+hd) − g(x−hd))·d / (2h), when the spectrum was not measured.
    double directional_curvature = std::numeric_limits<double>::quiet_NaN();
    /// The search had not stored the saddle stencil, and this walk
    /// measured it. The counts use the vibrational index rule: a mode
    /// is negative below minus the stencil resolution, unresolved inside
    /// it, and the gate passes for exactly one negative mode.
    bool measured_index = false;
    int index_negative = 0;
    int index_unresolved = 0;
    bool index_first_order = false;
    bool index_higher_order = false;
    double index_resolution = std::numeric_limits<double>::quiet_NaN();
    int index_calls = 0;
    double forward_reactant = std::numeric_limits<double>::quiet_NaN();
    double forward_product = std::numeric_limits<double>::quiet_NaN();
    double reverse_reactant = std::numeric_limits<double>::quiet_NaN();
    double reverse_product = std::numeric_limits<double>::quiet_NaN();
    double deposited_forward_reactant =
        std::numeric_limits<double>::quiet_NaN();
    double deposited_forward_product = std::numeric_limits<double>::quiet_NaN();
    double deposited_reverse_reactant =
        std::numeric_limits<double>::quiet_NaN();
    double deposited_reverse_product = std::numeric_limits<double>::quiet_NaN();
    double forward_force = std::numeric_limits<double>::quiet_NaN();
    double reverse_force = std::numeric_limits<double>::quiet_NaN();
    /// Oracle calls spent on each IRC, steepest descent through the
    /// L-BFGS polish and the negative-mode check.
    int forward_calls = 0;
    int reverse_calls = 0;
    /// Steepest-descent steps plus L-BFGS steps on that side.
    int forward_steps = 0;
    int reverse_steps = 0;
    int calls = 0;
    /// Oracle calls by the work that spent them. Deposit is the L-BFGS
    /// of the two endpoints. The checks are the vibrational minimum
    /// spectra, or the complete stencil when that spectrum cannot
    /// resolve the sign. Descent is the steepest-descent walk, polish
    /// its L-BFGS.
    int calls_deposit = 0;
    int calls_endpoint_check = 0;
    int calls_saddle = 0;
    int calls_descent = 0;
    int calls_polish = 0;
    int calls_end_check = 0;
    int calls_energy = 0;
    /// Time inside the oracle, and time in the bond-graph and distance
    /// comparison after the walks. The rest of the certificate is the
    /// solver and the Hessians' algebra.
    double oracle_seconds = 0;
    double match_seconds = 0;
    double reactant_energy = std::numeric_limits<double>::quiet_NaN();
    double product_energy = std::numeric_limits<double>::quiet_NaN();
    double forward_energy = std::numeric_limits<double>::quiet_NaN();
    double reverse_energy = std::numeric_limits<double>::quiet_NaN();
    /// Saved saddle, the unit mode the kick used, and the two ends.
    /// A second walk from these is the replay.
    Eigen::VectorXd saddle_positions;
    Eigen::VectorXd mode;
    double kick = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd forward_position;
    Eigen::VectorXd reverse_position;
    double walk_separation = std::numeric_limits<double>::quiet_NaN();
    /// Force at which the walks and the endpoints were compared. Equals
    /// the requested tolerance, or the tighter one below when a walk
    /// had stopped outside both harmonic balls.
    double comparison_tolerance = std::numeric_limits<double>::quiet_NaN();
    /// Bond graphs: sorted "i-j" pairs inside 1.2 times the Cordero radii.
    std::string reactant_bonds;
    std::string product_bonds;
    std::string forward_bonds;
    std::string reverse_bonds;
};

/// Relaxed endpoints for one run. A later saddle on the same deposits
/// reuses the minima and their curvatures.
struct RelaxedEndpointCache {
    Eigen::VectorXd deposited_reactant;
    Eigen::VectorXd deposited_product;
    std::vector<int> atomic_numbers;
    double tolerance = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd relaxed_reactant;
    Eigen::VectorXd relaxed_product;
    double lambda_reactant = std::numeric_limits<double>::quiet_NaN();
    double lambda_product = std::numeric_limits<double>::quiet_NaN();
    bool ready = false;
};

inline const char* endpointConnectivityLabel(
    const EndpointConnectivityReport& report) noexcept
{
    if (report.skipped) return "skipped";
    if (report.unresolved) return "unresolved";
    if (!report.reported) return "unavailable";
    if (report.ambiguous) return "ambiguous";
    if (!report.graph_applicable && !report.ball_applicable)
        return "not applicable";
    return report.connected ? "connected" : "not connected";
}

/// Standard atomic weight (amu) for the elements in the Baker and
/// Birkholz sets. An unlisted element keeps unit mass; the caller can
/// pass masses it already trusts instead.
inline double atomicMassAmu(int atomic_number) noexcept
{
    switch (atomic_number) {
        case 1:
            return 1.008;
        case 6:
            return 12.011;
        case 7:
            return 14.007;
        case 8:
            return 15.999;
        case 9:
            return 18.998;
        case 12:
            return 24.305;
        case 14:
            return 28.085;
        case 15:
            return 30.974;
        case 16:
            return 32.06;
        case 17:
            return 35.45;
        case 35:
            return 79.904;
        default:
            return 1.0;
    }
}

/// Bonds as sorted index pairs. The cutoff is 1.2 times the sum of the
/// Cordero radii. Atom order is the file order, which the walk keeps.
inline std::string bondGraph(const Eigen::VectorXd& positions,
                             const std::vector<int>& atomic_numbers)
{
    std::vector<std::string> edges;
    if (positions.size() <= 0 || positions.size() % 3 != 0 ||
        static_cast<std::size_t>(positions.size() / 3) != atomic_numbers.size())
        return {};
    const Eigen::Index n = positions.size() / 3;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double ri = geometry::covalentRadiusOr(
            atomic_numbers[static_cast<std::size_t>(i)], 0.0);
        if (!(ri > 0.0)) continue;
        for (Eigen::Index j = i + 1; j < n; ++j) {
            const double rj = geometry::covalentRadiusOr(
                atomic_numbers[static_cast<std::size_t>(j)], 0.0);
            if (!(rj > 0.0)) continue;
            const double cutoff = 1.2 * (ri + rj);
            const double dx = positions(3 * i) - positions(3 * j);
            const double dy = positions(3 * i + 1) - positions(3 * j + 1);
            const double dz = positions(3 * i + 2) - positions(3 * j + 2);
            if (dx * dx + dy * dy + dz * dz <= cutoff * cutoff)
                edges.push_back(std::to_string(static_cast<long long>(i)) +
                                "-" +
                                std::to_string(static_cast<long long>(j)));
        }
    }
    std::sort(edges.begin(), edges.end());
    std::ostringstream out;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (i != 0) out << ",";
        out << edges[i];
    }
    return out.str();
}

inline Eigen::VectorXd massesFromAtomicNumbers(const std::vector<int>& numbers)
{
    Eigen::VectorXd masses(static_cast<Eigen::Index>(numbers.size()));
    for (std::size_t i = 0; i < numbers.size(); ++i)
        masses(static_cast<Eigen::Index>(i)) = atomicMassAmu(numbers[i]);
    return masses;
}

/// Rigidly aligned RMSD in the file's atom order. Rigid motion is removed and
/// atoms are not re-paired. The bond graph is indexed the same way, so
/// a label swap that keeps the permutation-aware distance at zero stays
/// a real separation here.
inline double labelledRmsd(const Eigen::VectorXd& reference,
                           const Eigen::VectorXd& mobile,
                           const std::vector<int>& atomic_numbers)
{
    const Eigen::Index n = reference.size();
    if (n <= 0 || n != mobile.size() || n % 3 != 0 ||
        atomic_numbers.size() != static_cast<std::size_t>(n / 3))
        return std::numeric_limits<double>::quiet_NaN();
    return aux::rigidAlignedRmsd(reference, mobile);
}

/// RMSD after a rigid alignment and a re-pairing that only exchanges
/// atoms of the same element. The length is the root mean square over
/// atoms. One start pairs by sorted distances, which a rotation does
/// not change; the other pairs in the lab frame. Both are repeated
/// until the assignment stops improving, and the smaller RMSD is kept.
/// The certificate distance does not use this: a degenerate
/// rearrangement would then sit on top of itself.
inline double permutationAwareRmsd(const Eigen::VectorXd& reference,
                                   const Eigen::VectorXd& mobile_in,
                                   const std::vector<int>& atomic_numbers)
{
    const Eigen::Index n = reference.size();
    if (n <= 0 || n != mobile_in.size() || n % 3 != 0 ||
        atomic_numbers.size() != static_cast<std::size_t>(n / 3) ||
        n / 3 >
            static_cast<Eigen::Index>(std::numeric_limits<int>::max() / 3) ||
        !reference.allFinite() || !mobile_in.allFinite())
        return std::numeric_limits<double>::quiet_NaN();
    const int n_atoms = static_cast<int>(n / 3);
    std::vector<int> elements = atomic_numbers;
    std::sort(elements.begin(), elements.end());
    elements.erase(std::unique(elements.begin(), elements.end()),
                   elements.end());
    const auto signature = [&](const Eigen::VectorXd& geometry, int atom) {
        std::vector<double> out;
        const Eigen::Vector3d here = geometry.segment<3>(3 * atom);
        for (const int element: elements) {
            std::vector<double> distances;
            for (int other = 0; other < n_atoms; ++other) {
                if (other == atom) continue;
                if (atomic_numbers[static_cast<std::size_t>(other)] != element)
                    continue;
                distances.push_back(
                    (geometry.segment<3>(3 * other) - here).norm());
            }
            std::sort(distances.begin(), distances.end());
            out.insert(out.end(), distances.begin(), distances.end());
        }
        return out;
    };
    const auto assign = [&](const Eigen::VectorXd& from, auto cost_of) {
        double diameter2 = 0.0;
        for (int i = 0; i < n_atoms; ++i)
            for (int j = 0; j < n_atoms; ++j)
                diameter2 = std::max(diameter2, (reference.segment<3>(3 * i) -
                                                 from.segment<3>(3 * j))
                                                    .squaredNorm());
        Eigen::MatrixXd cost(n_atoms, n_atoms);
        double max_same = 0.0;
        for (int i = 0; i < n_atoms; ++i) {
            for (int j = 0; j < n_atoms; ++j) {
                if (atomic_numbers[static_cast<std::size_t>(i)] !=
                    atomic_numbers[static_cast<std::size_t>(j)])
                    continue;
                const double value = cost_of(i, j);
                cost(i, j) = value;
                if (std::isfinite(value) && value > max_same) max_same = value;
            }
        }
        const double diameter_blocked =
            diameter2 * static_cast<double>(n_atoms) + diameter2;
        const double cost_blocked =
            max_same * static_cast<double>(n_atoms) + max_same + 1.0;
        const double blocked = std::max(diameter_blocked, cost_blocked);
        for (int i = 0; i < n_atoms; ++i) {
            for (int j = 0; j < n_atoms; ++j) {
                if (atomic_numbers[static_cast<std::size_t>(i)] !=
                    atomic_numbers[static_cast<std::size_t>(j)])
                    cost(i, j) = blocked;
            }
        }
        return aux::solve_assignment_indices(cost);
    };
    const auto permute = [&](const Eigen::VectorXd& source,
                             const std::vector<int>& assignment) {
        Eigen::VectorXd out(n);
        for (int i = 0; i < n_atoms; ++i)
            out.segment<3>(3 * i) =
                source.segment<3>(3 * assignment[static_cast<std::size_t>(i)]);
        return out;
    };
    std::vector<std::vector<double>> reference_signature(n_atoms);
    std::vector<std::vector<double>> mobile_signature(n_atoms);
    for (int atom = 0; atom < n_atoms; ++atom) {
        reference_signature[static_cast<std::size_t>(atom)] =
            signature(reference, atom);
        mobile_signature[static_cast<std::size_t>(atom)] =
            signature(mobile_in, atom);
    }
    const auto by_signature = assign(mobile_in, [&](int i, int j) {
        const auto& left = reference_signature[static_cast<std::size_t>(i)];
        const auto& right = mobile_signature[static_cast<std::size_t>(j)];
        double sum = 0.0;
        for (std::size_t k = 0; k < left.size() && k < right.size(); ++k) {
            const double gap = left[k] - right[k];
            sum += gap * gap;
        }
        return sum;
    });
    if (by_signature.size() != static_cast<std::size_t>(n_atoms))
        return std::numeric_limits<double>::quiet_NaN();
    const auto iterated = [&](Eigen::VectorXd mobile) {
        double best = std::numeric_limits<double>::infinity();
        for (int round = 0; round < n_atoms; ++round) {
            const Eigen::VectorXd aligned =
                aux::kabschAlignProductToReactant(reference, mobile);
            if (aligned.size() != n || !aligned.allFinite())
                return std::numeric_limits<double>::quiet_NaN();
            const double rmsd = (aligned - reference).norm() /
                                std::sqrt(static_cast<double>(n_atoms));
            if (!(rmsd < best)) break;
            best = rmsd;
            const auto assignment = assign(aligned, [&](int i, int j) {
                return (reference.segment<3>(3 * i) - aligned.segment<3>(3 * j))
                    .squaredNorm();
            });
            if (assignment.size() != static_cast<std::size_t>(n_atoms))
                return std::numeric_limits<double>::quiet_NaN();
            bool identity = true;
            for (int i = 0; i < n_atoms; ++i)
                identity =
                    identity && assignment[static_cast<std::size_t>(i)] == i;
            if (identity) break;
            mobile = permute(mobile, assignment);
        }
        return best;
    };
    const double from_geometry = iterated(mobile_in);
    const double from_signature = iterated(permute(mobile_in, by_signature));
    if (!std::isfinite(from_geometry)) return from_signature;
    if (!std::isfinite(from_signature)) return from_geometry;
    return std::min(from_geometry, from_signature);
}

inline void appendIrcProfile(std::ostream& line,
                             const EndpointConnectivityReport& report)
{
    line << "\nIRC profile: deposit=" << report.calls_deposit
         << " endpoint_check=" << report.calls_endpoint_check
         << " saddle=" << report.calls_saddle
         << " descent=" << report.calls_descent
         << " polish=" << report.calls_polish
         << " end_check=" << report.calls_end_check
         << " energy=" << report.calls_energy
         << " oracle_s=" << report.oracle_seconds
         << " match_s=" << report.match_seconds;
}

inline std::string formatEndpointConnectivity(
    const EndpointConnectivityReport& report)
{
    std::ostringstream line;
    line << std::setprecision(8);
    line << "Endpoint connectivity: " << endpointConnectivityLabel(report);
    if (report.skipped) {
        line << "\n  ball=skipped graph=skipped";
        return line.str();
    }
    if (!report.reported) {
        appendIrcProfile(line, report);
        return line.str();
    }
    line << "\n  separation_A=" << report.separation
         << " reactant_ball_A=" << report.reactant_ball
         << " product_ball_A=" << report.product_ball
         << " lambda_reactant=" << report.lambda_reactant
         << " lambda_product=" << report.lambda_product
         << " lowest_reactant=" << report.lowest_reactant
         << " lowest_product=" << report.lowest_product
         << " resolution_reactant=" << report.resolution_reactant
         << " resolution_product=" << report.resolution_product;
    if (report.saddle_index_measured) {
        line << " saddle_curvature=" << report.saddle_curvature;
    } else {
        line
            << " directional_curvature=" << report.directional_curvature
            << "\nSaddle index: descent direction verified; index not measured";
    }
    line << "\n  forward_reactant_A=" << report.forward_reactant
         << " forward_product_A=" << report.forward_product
         << " reverse_reactant_A=" << report.reverse_reactant
         << " reverse_product_A=" << report.reverse_product
         << "\n  deposited_forward_reactant_A="
         << report.deposited_forward_reactant
         << " deposited_forward_product_A=" << report.deposited_forward_product
         << " deposited_reverse_reactant_A="
         << report.deposited_reverse_reactant
         << " deposited_reverse_product_A=" << report.deposited_reverse_product
         << "\n  forward_force=" << report.forward_force
         << " reverse_force=" << report.reverse_force
         << " forward_calls=" << report.forward_calls
         << " reverse_calls=" << report.reverse_calls
         << " forward_steps=" << report.forward_steps
         << " reverse_steps=" << report.reverse_steps
         << " walk_separation_A=" << report.walk_separation
         << " comparison_force=" << report.comparison_tolerance
         << " calls=" << report.calls
         << " reactant_energy=" << report.reactant_energy
         << " product_energy=" << report.product_energy
         << " forward_energy=" << report.forward_energy
         << " reverse_energy=" << report.reverse_energy << " ball="
         << (report.unresolved ? "unresolved"
                               : (!report.ball_applicable
                                      ? "na"
                                      : (report.ball_matched ? "yes" : "no")))
         << " graph="
         << (report.unresolved
                 ? "unresolved"
                 : (!report.graph_applicable
                        ? "na"
                        : (report.graph_connected ? "yes" : "no")))
         << "\n  reactant_bonds=" << report.reactant_bonds
         << "\n  product_bonds=" << report.product_bonds
         << "\n  forward_bonds=" << report.forward_bonds
         << "\n  reverse_bonds=" << report.reverse_bonds;
    appendIrcProfile(line, report);
    return line.str();
}

/// Directions of the IRC's Hessian stencils at a free geometry: the held
/// validation directions when they fit, so rows measured at the saddle are
/// read again, and otherwise the requested stencil. Full is every
/// coordinate. Vibrational is vibrationalStencilDirections.
inline Eigen::MatrixXd ircStencilDirections(
    const Eigen::VectorXd& center, const Eigen::VectorXd& masses,
    const Eigen::MatrixXd* held_directions,
    VibrationalStencil mode = VibrationalStencil::Full)
{
    if (held_directions != nullptr &&
        held_directions->rows() == center.size() &&
        held_directions->cols() > 0 &&
        held_directions->cols() <= center.size() &&
        held_directions->allFinite())
        return *held_directions;
    return stencilDirectionsForMode(mode, center, masses, /*periodic=*/false,
                                    /*anchored=*/false);
}

/// Central-difference Hessian along `directions`, as Cartesian columns:
/// `columns.col(j)` is d(gradient)/dx_j (hessianColumnsFromDirections,
/// which reads the center gradient when rigid columns were removed). The
/// resolution is the antisymmetric residual of the measured block: of the
/// whole matrix for a complete stencil, of directions^T raw directions when
/// the rigid columns were rebuilt rather than measured.
inline bool cartesianHessianColumns(
    Eigen::MatrixXd& columns, double& resolution, const Eigen::VectorXd& center,
    double step, const Eigen::MatrixXd& directions,
    const std::function<bool(const Eigen::VectorXd&, Eigen::VectorXd&)>&
        gradient_at,
    Eigen::MatrixXd* raw_columns = nullptr)
{
    const Eigen::Index dof = center.size();
    if (!(step > 0.0) || dof == 0 || !center.allFinite() ||
        directions.rows() != dof || directions.cols() == 0)
        return false;
    const Eigen::MatrixXd points =
        centralDifferencePoints(center, step, directions);
    Eigen::MatrixXd actions(dof, directions.cols());
    for (Eigen::Index k = 0; k < directions.cols(); ++k) {
        Eigen::VectorXd g_plus(dof);
        Eigen::VectorXd g_minus(dof);
        if (!gradient_at(points.col(2 * k), g_plus) ||
            !gradient_at(points.col(2 * k + 1), g_minus))
            return false;
        actions.col(k) = (g_plus - g_minus) / (2.0 * step);
    }
    Eigen::VectorXd center_gradient;
    if (directions.cols() < dof) {
        center_gradient.resize(dof);
        if (!gradient_at(center, center_gradient)) return false;
    }
    const Eigen::MatrixXd raw = hessianColumnsFromDirections(
        center, center_gradient, directions, actions);
    if (raw.rows() != dof || raw.cols() != dof) return false;
    columns.resize(dof, dof);
    const Eigen::MatrixXd full = 0.5 * (raw - raw.transpose());
    const Eigen::MatrixXd antisym =
        directions.cols() < dof
            ? Eigen::MatrixXd(directions.transpose() * full * directions)
            : full;
    resolution = largestSingularValue(antisym);
    if (raw_columns != nullptr) *raw_columns = raw;
    columns = 0.5 * (raw + raw.transpose());
    return columns.allFinite() && std::isfinite(resolution);
}

inline Eigen::MatrixXd cartesianRigidMotions(const Eigen::VectorXd& positions)
{
    const Eigen::Index n = positions.size() / 3;
    if (n <= 0) return Eigen::MatrixXd::Zero(positions.size(), 6);
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (Eigen::Index i = 0; i < n; ++i)
        centre += positions.segment<3>(3 * i);
    centre /= static_cast<double>(n);
    Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(positions.size(), 6);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::Vector3d r = positions.segment<3>(3 * i) - centre;
        for (int k = 0; k < 3; ++k) {
            basis(3 * i + k, k) = 1.0;
            Eigen::Vector3d axis = Eigen::Vector3d::Zero();
            axis(k) = 1.0;
            basis.block<3, 1>(3 * i, 3 + k) = r.cross(axis);
        }
    }
    return basis;
}

/// Component of `displacement` orthogonal to rigid translation and rotation
/// at `positions`. The rank is the numerical rank of that basis.
inline Eigen::VectorXd projectOutRigidMotions(const Eigen::VectorXd& positions,
                                              Eigen::VectorXd displacement)
{
    if (displacement.size() != positions.size() || positions.size() < 3 ||
        !positions.allFinite() || !displacement.allFinite())
        return displacement;
    const Eigen::MatrixXd rigid = cartesianRigidMotions(positions);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        rigid, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::Index rank = svd.rank();
    if (rank <= 0) return displacement;
    const Eigen::MatrixXd span = svd.matrixU().leftCols(rank);
    displacement -= span * (span.transpose() * displacement);
    return displacement;
}

/// Lowest mass-weighted curvature and its Cartesian direction, plus the
/// smallest positive Cartesian vibrational eigenvalue (eV/A^2).
struct EndpointSpectrum {
    bool ok = false;
    double curvature = 0.0;
    Eigen::VectorXd cartesian;
    /// Unit Cartesian direction of the lowest Cartesian vibrational eigenvalue.
    Eigen::VectorXd cartesian_lowest;
    double lambda_min = std::numeric_limits<double>::quiet_NaN();
    double lambda_max = std::numeric_limits<double>::quiet_NaN();
    double lowest = std::numeric_limits<double>::quiet_NaN();
    double resolution = 0.0;
    /// Cartesian vibrational modes stiffer than one stencil step can
    /// carry at the force tolerance. The descent leaves these out so
    /// the step is not force/λ_max of a bond stretch.
    Eigen::MatrixXd stiff;
    /// Sum of the cubed orders of the projected eigenproblems a Lanczos
    /// probe solved before it returned. A complete stencil solves none.
    double ritz_cost = 0.0;
};

inline EndpointSpectrum spectrumOfColumns(const Eigen::MatrixXd& hessian,
                                          double resolution,
                                          const Eigen::VectorXd& positions,
                                          const Eigen::VectorXd& masses,
                                          double stiff_floor)
{
    EndpointSpectrum out;
    out.resolution = resolution;
    if (hessian.rows() != positions.size() ||
        hessian.cols() != positions.size() || !hessian.allFinite() ||
        !std::isfinite(resolution) || positions.size() <= 0 ||
        positions.size() % 3 != 0 || !positions.allFinite() ||
        masses.size() != positions.size() / 3 || !masses.allFinite() ||
        (masses.array() <= 0.0).any())
        return out;
    const Eigen::Index dof = positions.size();
    const Eigen::VectorXd inv_root =
        cartesianMasses(masses.cwiseSqrt().cwiseInverse());
    const Eigen::MatrixXd weighted =
        hessian.cwiseProduct(inv_root * inv_root.transpose());
    const Eigen::MatrixXd vibrational =
        vibrationalComplement(positions, masses);
    if (vibrational.cols() == 0) return out;
    const Eigen::MatrixXd reduced =
        vibrational.transpose() * weighted * vibrational;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(reduced);
    if (solver.info() != Eigen::Success) return out;
    const Eigen::VectorXd mass_weighted =
        vibrational * solver.eigenvectors().col(0);
    out.cartesian = mass_weighted.cwiseProduct(inv_root);
    out.curvature = solver.eigenvalues()(0);
    if (!(out.cartesian.norm() > 0.0) || !out.cartesian.allFinite() ||
        !std::isfinite(out.curvature))
        return out;

    const Eigen::MatrixXd rigid = cartesianRigidMotions(positions);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
    const Eigen::MatrixXd cartesian_vib =
        svd.matrixU().rightCols(dof - svd.rank());
    if (cartesian_vib.cols() == 0) return out;
    const Eigen::MatrixXd cartesian_reduced =
        cartesian_vib.transpose() * hessian * cartesian_vib;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> cartesian_solver(
        cartesian_reduced);
    if (cartesian_solver.info() != Eigen::Success) return out;
    if (cartesian_solver.eigenvalues().size() > 0) {
        out.lowest = cartesian_solver.eigenvalues()(0);
        out.cartesian_lowest =
            cartesian_vib * cartesian_solver.eigenvectors().col(0);
        const double norm = out.cartesian_lowest.norm();
        if (norm > 0.0) out.cartesian_lowest /= norm;
    }
    double reaction_scale = std::abs(out.curvature);
    const double cart_norm2 = out.cartesian.squaredNorm();
    if (!(std::abs(cart_norm2 - 1.0) <= 1e-8) && cart_norm2 > 0.0) {
        const double rayleigh =
            out.cartesian.dot(hessian * out.cartesian) / cart_norm2;
        if (std::isfinite(rayleigh)) reaction_scale = std::abs(rayleigh);
    }
    const double floor = std::max(out.resolution, 0.0);
    std::vector<Eigen::Index> stiff_cols;
    for (Eigen::Index i = 0; i < cartesian_solver.eigenvalues().size(); ++i) {
        const double value = cartesian_solver.eigenvalues()(i);
        if (value > floor && !std::isfinite(out.lambda_min))
            out.lambda_min = value;
        if (std::isfinite(value)) out.lambda_max = value;
        if (value > std::max(reaction_scale, stiff_floor))
            stiff_cols.push_back(i);
    }
    if (!stiff_cols.empty()) {
        out.stiff.resize(dof, static_cast<Eigen::Index>(stiff_cols.size()));
        for (Eigen::Index c = 0; c < out.stiff.cols(); ++c)
            out.stiff.col(c) =
                cartesian_vib * cartesian_solver.eigenvectors().col(
                                    stiff_cols[static_cast<std::size_t>(c)]);
    }
    out.ok = true;
    return out;
}

/// The spectrum of one Hessian stencil along `held_directions`, or along
/// the default full Cartesian stencil at `positions` (ircStencilDirections).
inline EndpointSpectrum spectrumAt(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    double step,
    const std::function<bool(const Eigen::VectorXd&, Eigen::VectorXd&)>&
        gradient_at,
    double stiff_floor = std::numeric_limits<double>::infinity(),
    Eigen::MatrixXd* raw_columns = nullptr,
    const Eigen::MatrixXd* held_directions = nullptr)
{
    EndpointSpectrum out;
    Eigen::MatrixXd hessian;
    if (positions.size() <= 0 || positions.size() % 3 != 0 ||
        masses.size() != positions.size() / 3)
        return out;
    if (!cartesianHessianColumns(
            hessian, out.resolution, positions, step,
            ircStencilDirections(positions, masses, held_directions),
            gradient_at, raw_columns))
        return out;
    return spectrumOfColumns(hessian, out.resolution, positions, masses,
                             stiff_floor);
}

/// A minimum spectrum cached by the exact coordinate bytes. Matching
/// coordinates return the stored spectrum without another stencil.
struct MinimumSpectrumCache {
    struct Key {
        Eigen::VectorXd position;
        bool operator==(const Key& other) const
        {
            return position.size() == other.position.size() &&
                   std::memcmp(position.data(), other.position.data(),
                               sizeof(double) * static_cast<std::size_t>(
                                                    position.size())) == 0;
        }
    };
    struct Hash {
        std::size_t operator()(const Key& key) const noexcept
        {
            const auto* bytes =
                reinterpret_cast<const unsigned char*>(key.position.data());
            const std::size_t n =
                sizeof(double) * static_cast<std::size_t>(key.position.size());
            std::size_t hash = 14695981039346656037ull;
            for (std::size_t i = 0; i < n; ++i) {
                hash ^= bytes[i];
                hash *= 1099511628211ull;
            }
            return hash;
        }
    };
    std::unordered_map<Key, EndpointSpectrum, Hash> spectra;

    bool recall(const Eigen::VectorXd& position, EndpointSpectrum& out) const
    {
        const auto found = spectra.find(Key{position});
        if (found == spectra.end()) return false;
        out = found->second;
        return out.ok;
    }

    void store(const Eigen::VectorXd& position,
               const EndpointSpectrum& spectrum)
    {
        if (!spectrum.ok || position.size() == 0 || !position.allFinite())
            return;
        spectra.emplace(Key{position}, spectrum);
    }
};

/// Lanczos on the Cartesian vibrational complement, with true-oracle
/// Hessian-vector products.
///
/// Central differences along the orthonormal complement of rigid motion
/// are the vibrational operator. A Ritz value is an upper bound on the
/// lowest eigenvalue (Courant--Fischer), so one below minus the measured
/// asymmetry, with its full-space residual inside both that asymmetry and
/// the gap to the next Ritz value, proves a negative mode. The same
/// residual test cannot prove there is no negative mode: a direction
/// outside an invariant subspace can carry either sign
/// (scripts/derive_krylov_index_certificate.py). Positive definiteness is
/// the spectrum at exhaustion of the complement. A Krylov subspace that
/// stalls is extended by the least-represented complement direction. The
/// probe reports nothing when that extension is impossible or a product
/// cannot be measured; the caller then builds the complete stencil.
template <typename GradientAt>
EndpointSpectrum probeVibrationalMinimum(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    double step, const GradientAt& gradient_at,
    double stiff_floor = std::numeric_limits<double>::infinity())
{
    EndpointSpectrum out;
    const Eigen::Index dof = positions.size();
    if (!(step > 0.0) || dof <= 0 || dof % 3 != 0 || masses.size() != dof / 3 ||
        !positions.allFinite() || !masses.allFinite() ||
        (masses.array() <= 0.0).any())
        return out;
    const Eigen::MatrixXd rigid = cartesianRigidMotions(positions);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
    const Eigen::Index rank = svd.rank();
    if (rank < 0 || rank >= dof) return out;
    const Eigen::MatrixXd basis = svd.matrixU().rightCols(dof - rank);
    const Eigen::Index m = basis.cols();
    if (m <= 0) return out;
    const double roundoff = std::sqrt(std::numeric_limits<double>::epsilon()) *
                            std::sqrt(static_cast<double>(m));

    const auto product = [&](const Eigen::VectorXd& reduced,
                             Eigen::VectorXd& action) {
        const Eigen::VectorXd direction = basis * reduced;
        if (!(direction.norm() > 0.0) || !direction.allFinite()) return false;
        const Eigen::MatrixXd points =
            centralDifferencePoints(positions, step, direction);
        Eigen::VectorXd plus(dof);
        Eigen::VectorXd minus(dof);
        if (!gradient_at(points.col(0), plus) ||
            !gradient_at(points.col(1), minus) || plus.size() != dof ||
            minus.size() != dof || !plus.allFinite() || !minus.allFinite())
            return false;
        action = basis.transpose() * ((plus - minus) / (2.0 * step));
        return action.size() == m && action.allFinite();
    };
    const auto orthogonalize = [&](Eigen::VectorXd& direction,
                                   const Eigen::MatrixXd& span,
                                   Eigen::Index columns) {
        if (columns <= 0) return;
        const auto basis_now = span.leftCols(columns);
        for (int pass = 0; pass < 2; ++pass)
            direction -= basis_now * (basis_now.transpose() * direction);
    };

    Eigen::MatrixXd directions(m, m);
    Eigen::MatrixXd actions(m, m);
    Eigen::MatrixXd projected(m, m);
    Eigen::MatrixXd symmetric(m, m);
    Eigen::VectorXd row_sq_norms = Eigen::VectorXd::Zero(m);
    double actions_sq_norm = 0.0;
    // Cholesky factor of symmetric, extended by one row per column. While it
    // exists the lowest Ritz value is positive and no negative mode can be
    // certified. Every later matrix contains this one, so a factor that
    // fails once does not come back (Cauchy interlacing).
    Eigen::MatrixXd ritz_factor(m, m);
    bool ritz_positive = true;
    double ritz_cost = 0.0;
    Eigen::Index columns = 0;
    while (columns < m) {
        Eigen::VectorXd direction(m);
        if (columns == 0) {
            direction.setOnes();
        } else {
            // Check Rayleigh--Ritz every step for small systems and early
            // Krylov dimensions (bit-for-bit identical on molecules m <= 48),
            // and stride checks for large systems (m > 48) while advancing
            // the Krylov basis with Lanczos H*v_{k-1} in between. Past 64
            // columns a check needs a Ritz value that is not positive: a
            // spectrum in every 16th step of a minimum is O(m^4) as well.
            const bool check_ritz = (m <= 48) || (columns <= 32) ||
                                    (columns <= 64 && (columns % 4 == 0)) ||
                                    (columns % 16 == 0 && !ritz_positive);
            Eigen::VectorXd residual;
            if (check_ritz) {
                const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
                    symmetric.topLeftCorner(columns, columns));
                const double order = static_cast<double>(columns);
                ritz_cost += order * order * order;
                if (spectrum.info() != Eigen::Success ||
                    !spectrum.eigenvalues().allFinite())
                    return {};
                const Eigen::VectorXd coordinate =
                    spectrum.eigenvectors().col(0);
                const double theta = spectrum.eigenvalues()(0);
                residual = actions.leftCols(columns) * coordinate -
                           theta * (directions.leftCols(columns) * coordinate);
                // Full residual, before the part inside the Krylov subspace is
                // removed. That norm bounds the distance from theta to the
                // spectrum.
                const double residual_norm = residual.norm();
                if (columns >= 2 && std::isfinite(theta) &&
                    std::isfinite(residual_norm)) {
                    const double next = spectrum.eigenvalues()(1);
                    const double gap = next - theta;
                    // resolution = sigma_max(antisymmetric) >= 0, so
                    // theta + residual_norm < -resolution cannot hold when
                    // theta + residual_norm >= 0. Only compute the SVD when a
                    // negative mode could actually certify.
                    if (theta + residual_norm < 0.0 && gap > residual_norm) {
                        const Eigen::MatrixXd antisymmetric =
                            0.5 * (projected.topLeftCorner(columns, columns) -
                                   projected.topLeftCorner(columns, columns)
                                       .transpose());
                        const double resolution =
                            largestSingularValue(antisymmetric);
                        if (std::isfinite(resolution)) {
                            const double noise = std::max(resolution, roundoff);
                            // The interval (theta ± residual) contains an
                            // eigenvalue of the vibrational operator. Inside
                            // the gap, and inside the stencil's own asymmetry,
                            // the Ritz vector is that mode.
                            if (theta + residual_norm < -resolution &&
                                residual_norm <= noise) {
                                out.resolution = resolution;
                                out.ritz_cost = ritz_cost;
                                out.lowest = theta;
                                out.lambda_max =
                                    spectrum.eigenvalues()(columns - 1);
                                const double floor = std::max(resolution, 0.0);
                                for (Eigen::Index i = 0; i < columns; ++i) {
                                    const double value =
                                        spectrum.eigenvalues()(i);
                                    if (value > floor &&
                                        !std::isfinite(out.lambda_min))
                                        out.lambda_min = value;
                                }
                                Eigen::VectorXd cartesian =
                                    basis *
                                    (directions.leftCols(columns) * coordinate);
                                const double norm = cartesian.norm();
                                if (!(norm > 0.0) || !cartesian.allFinite())
                                    return {};
                                cartesian /= norm;
                                out.cartesian_lowest = cartesian;
                                out.cartesian = cartesian;
                                double mass_norm = 0.0;
                                for (Eigen::Index atom = 0;
                                     atom < masses.size(); ++atom)
                                    mass_norm += masses(atom) *
                                                 cartesian.segment<3>(3 * atom)
                                                     .squaredNorm();
                                out.curvature =
                                    mass_norm > 0.0 ? theta / mass_norm : theta;
                                out.ok = std::isfinite(out.curvature);
                                return out;
                            }
                        }
                    }
                }
            } else {
                residual = actions.col(columns - 1);
            }
            orthogonalize(residual, directions, columns);
            const double outside =
                roundoff * (1.0 + std::sqrt(actions_sq_norm));
            if (!(residual.norm() > outside)) {
                Eigen::Index least = 0;
                row_sq_norms.minCoeff(&least);
                residual = Eigen::VectorXd::Unit(m, least);
                orthogonalize(residual, directions, columns);
            }
            direction = residual;
        }
        const double norm = direction.norm();
        if (!(norm > roundoff) || !direction.allFinite()) return {};
        direction /= norm;
        Eigen::VectorXd action;
        if (!product(direction, action)) return {};
        directions.col(columns) = direction;
        actions.col(columns) = action;
        projected.col(columns).head(columns + 1) =
            directions.leftCols(columns + 1).transpose() * action;
        if (columns > 0) {
            projected.row(columns).head(columns) =
                direction.transpose() * actions.leftCols(columns);
        }
        symmetric(columns, columns) = projected(columns, columns);
        for (Eigen::Index r = 0; r < columns; ++r) {
            const double s =
                0.5 * (projected(r, columns) + projected(columns, r));
            symmetric(r, columns) = s;
            symmetric(columns, r) = s;
        }
        if (ritz_positive) {
            Eigen::VectorXd row = symmetric.col(columns).head(columns);
            if (columns > 0)
                ritz_factor.topLeftCorner(columns, columns)
                    .triangularView<Eigen::Lower>()
                    .solveInPlace(row);
            const double pivot =
                symmetric(columns, columns) - row.squaredNorm();
            ritz_positive = pivot > 0.0;
            if (ritz_positive) {
                ritz_factor.row(columns).head(columns) = row.transpose();
                ritz_factor(columns, columns) = std::sqrt(pivot);
            }
        }
        row_sq_norms += direction.cwiseAbs2();
        actions_sq_norm += action.squaredNorm();
        ++columns;
    }

    const Eigen::MatrixXd antisymmetric =
        0.5 * (projected - projected.transpose());
    const double resolution = largestSingularValue(antisymmetric);
    if (!symmetric.allFinite() || !std::isfinite(resolution)) return {};
    const Eigen::MatrixXd full_directions = basis * directions;
    const Eigen::MatrixXd hessian =
        full_directions * symmetric * full_directions.transpose();
    out =
        spectrumOfColumns(hessian, resolution, positions, masses, stiff_floor);
    out.ritz_cost = ritz_cost;
    return out;
}

/// Vibrational Lanczos when the probe produced a spectrum. The complete
/// stencil (spectrumAt) is used only when the probe cannot be measured. A
/// spectrum
/// stored at these coordinates is returned as it stands. A
/// curvature inside the measured asymmetry is not a second stencil: the
/// sign test is the same comparison, `lowest < -resolution`.
template <typename GradientAt>
EndpointSpectrum spectrumForMinimumCheck(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    double step, const GradientAt& gradient_at,
    MinimumSpectrumCache* cache = nullptr,
    double stiff_floor = std::numeric_limits<double>::infinity())
{
    if (cache != nullptr) {
        EndpointSpectrum cached;
        if (cache->recall(positions, cached)) return cached;
    }
    const EndpointSpectrum vibrational = probeVibrationalMinimum(
        positions, masses, step, gradient_at, stiff_floor);
    EndpointSpectrum out =
        vibrational.ok
            ? vibrational
            : spectrumAt(positions, masses, step, gradient_at, stiff_floor);
    if (cache != nullptr && out.ok) cache->store(positions, out);
    return out;
}

/// A symmetric matrix from a model, judged with the same resolution as a
/// measured stencil: the singular value of its antisymmetric part.
inline EndpointSpectrum spectrumOfModelHessian(const Eigen::MatrixXd& raw,
                                               const Eigen::VectorXd& positions,
                                               const Eigen::VectorXd& masses,
                                               double stiff_floor)
{
    if (raw.rows() != positions.size() || raw.cols() != positions.size() ||
        !raw.allFinite())
        return {};
    const Eigen::MatrixXd antisym = 0.5 * (raw - raw.transpose());
    const double resolution = largestSingularValue(antisym);
    return spectrumOfColumns(0.5 * (raw + raw.transpose()), resolution,
                             positions, masses, stiff_floor);
}

/// Match ball around a relaxed minimum.
///
/// A residual max-atom force `tolerance` moves a quadratic minimum by
/// at most `tolerance / λ_min` in RMSD. The Cartesian gradient then
/// has L2 norm at most `tolerance * sqrt(N)`, the displacement has L2
/// norm at most that over λ_min, and dividing by `sqrt(N)` cancels the
/// atom count. Rigid motions are absent from λ_min and from the Kabsch
/// RMSD, so they do not belong in the ball. Each of the walk and the
/// relaxed endpoint can sit one residual from the true minimum, so the
/// RMSD between them is at most twice that. The ball is also not larger
/// than half the RMSD between the two relaxed minima.
inline double endpointMatchBall(double tolerance, double lambda_min,
                                double half_separation) noexcept
{
    double ball = std::numeric_limits<double>::infinity();
    if (lambda_min > 0.0 && std::isfinite(lambda_min) && tolerance > 0.0)
        ball = 2.0 * tolerance / lambda_min;
    if (half_separation > 0.0 && std::isfinite(half_separation))
        ball = std::min(ball, half_separation);
    return ball;
}

/// The harmonic radius is the largest distance the force tolerance
/// still counts as one minimum. The endpoints are two centres when
/// the labelled separation exceeds both radii. A smaller separation
/// is one minimum counted twice: the field is ball=na, and the
/// radius used for a resolved pair is unchanged.
inline bool labelledEndpointsResolve(double separation,
                                     double harmonic_reactant,
                                     double harmonic_product) noexcept
{
    if (!(separation > 0.0) || !std::isfinite(separation)) return false;
    const auto outside = [&](double harmonic) {
        if (!std::isfinite(harmonic)) return false;
        if (!(harmonic > 0.0)) return true;
        return separation > harmonic;
    };
    return outside(harmonic_reactant) && outside(harmonic_product);
}

inline bool insideEndpointBall(double to_this, double to_other,
                               double ball) noexcept
{
    return std::isfinite(to_this) && std::isfinite(to_other) &&
           std::isfinite(ball) && ball > 0.0 && to_this < to_other &&
           to_this < ball;
}

namespace endpoint_detail {

struct MinimizerState {
    std::function<bool(const Eigen::VectorXd&, double&, Eigen::VectorXd&)>
        oracle;
    Eigen::Index n = 0;
    Eigen::VectorXd last_x;
    Eigen::VectorXd last_gradient;
    double last_energy = 0.0;
    bool have = false;
    bool failed = false;
    /// The IRC wall fired inside an oracle call. Distinct from a failed
    /// evaluation: the walk is unfinished, not rejected.
    bool stopped = false;
    int calls = 0;
};

/// Oracle rows held by coordinate bits. A second request for a geometry
/// already answered returns that energy and gradient and is not another
/// evaluation. A neighbour, even one ulp away, is a different row.
struct OracleMemory {
    struct Key {
        Eigen::VectorXd position;
        bool operator==(const Key& other) const
        {
            return position.size() == other.position.size() &&
                   std::memcmp(position.data(), other.position.data(),
                               sizeof(double) * static_cast<std::size_t>(
                                                    position.size())) == 0;
        }
    };
    struct KeyHash {
        std::size_t operator()(const Key& key) const noexcept
        {
            const auto* bytes =
                reinterpret_cast<const unsigned char*>(key.position.data());
            const std::size_t n =
                sizeof(double) * static_cast<std::size_t>(key.position.size());
            std::size_t hash = 14695981039346656037ull;
            for (std::size_t i = 0; i < n; ++i) {
                hash ^= bytes[i];
                hash *= 1099511628211ull;
            }
            return hash;
        }
    };
    struct Row {
        double energy = 0.0;
        Eigen::VectorXd gradient;
    };
    std::unordered_map<Key, Row, KeyHash> rows;

    bool recall(const Eigen::VectorXd& position, double& energy,
                Eigen::VectorXd& gradient) const
    {
        const auto found = rows.find(Key{position});
        if (found == rows.end()) return false;
        energy = found->second.energy;
        gradient = found->second.gradient;
        return true;
    }

    bool holds(const Eigen::VectorXd& position) const
    {
        return rows.find(Key{position}) != rows.end();
    }

    void add(const Eigen::VectorXd& position, double energy,
             const Eigen::VectorXd& gradient)
    {
        if (position.size() == 0 || gradient.size() != position.size() ||
            !position.allFinite() || !gradient.allFinite() ||
            !std::isfinite(energy))
            return;
        rows.emplace(Key{position}, Row{energy, gradient});
    }
};

inline rgmin_status_t minimizerValueGradient(void* user,
                                             const DLManagedTensorVersioned* x,
                                             double* value,
                                             DLManagedTensorVersioned* gradient)
{
    auto* state = static_cast<MinimizerState*>(user);
    if (state->failed || x == nullptr || x->dl_tensor.data == nullptr ||
        gradient == nullptr || gradient->dl_tensor.data == nullptr ||
        value == nullptr)
        return RGMIN_INTERNAL_ERROR;
    const double* coordinates = reinterpret_cast<const double*>(
        static_cast<const std::uint8_t*>(x->dl_tensor.data) +
        static_cast<std::size_t>(x->dl_tensor.byte_offset));
    Eigen::Map<const Eigen::VectorXd> position(coordinates, state->n);
    if (!(state->have && state->last_x.size() == state->n &&
          state->last_x == position)) {
        double energy = 0.0;
        Eigen::VectorXd force(state->n);
        if (!state->oracle(position, energy, force) || !std::isfinite(energy) ||
            force.size() != state->n || !force.allFinite()) {
            state->failed = true;
            return RGMIN_INTERNAL_ERROR;
        }
        state->last_x = position;
        state->last_energy = energy;
        state->last_gradient = std::move(force);
        state->have = true;
    }
    *value = state->last_energy;
    auto* destination = reinterpret_cast<double*>(
        static_cast<std::uint8_t*>(gradient->dl_tensor.data) +
        static_cast<std::size_t>(gradient->dl_tensor.byte_offset));
    Eigen::Map<Eigen::VectorXd> out(destination, state->n);
    out = state->last_gradient;
    return RGMIN_SUCCESS;
}

struct RelaxedPoint {
    Eigen::VectorXd position;
    double max_force = std::numeric_limits<double>::infinity();
    bool converged = false;
    /// A negative vibrational eigenvalue remains after the step-off.
    bool negative_remains = false;
    /// The IRC budget expired before this end was finished.
    bool stopped = false;
    /// Steepest-descent accepts plus L-BFGS iterations.
    int steps = 0;
    double energy = std::numeric_limits<double>::quiet_NaN();
};

inline RelaxedPoint relaxWithLbfgs(MinimizerState& state, Eigen::VectorXd x,
                                   double tolerance, int max_steps,
                                   double initial_step, double max_move,
                                   int memory,
                                   const std::function<bool()>* stop = nullptr)
{
    RelaxedPoint out;
    out.position = x;
    if (x.size() != state.n || !(tolerance > 0.0) || max_steps <= 0) return out;
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    rgmin_control_t control{};
    control.gtol = 0.0;
    control.maxiter = 1;
    control.istep = initial_step > 0.0 ? initial_step : 1.0;
    control.memory = static_cast<std::size_t>(std::max(memory, 1));
    control.maxmove = max_move > 0.0 ? max_move : 0.0;
    rgmin_solver_t* solver = rgmin_solver_create(
        RGMIN_LBFGS, &control, static_cast<std::size_t>(state.n));
    if (solver == nullptr) return out;
    // The endpoint walk delegates the whole step to rgmin. Bound each
    // atom by the eOn limit (angstrom) and by the local reach.
    constexpr double atom_limit = 0.2;
    const double cap =
        max_move > 0.0 ? std::min(max_move, atom_limit) : atom_limit;
    if (rgmin_solver_set_lbfgs_capped(solver, cap) != 0) {
        rgmin_solver_free(solver);
        return out;
    }
    DLManagedTensorVersioned* tensor = rgmin_tensor_borrow_cpu_f64(
        x.data(), static_cast<std::size_t>(state.n));
    if (tensor == nullptr) {
        rgmin_solver_free(solver);
        return out;
    }
    double energy = 0.0;
    Eigen::VectorXd gradient(state.n);
    if (!state.oracle(x, energy, gradient)) {
        if (state.stopped)
            out.stopped = true;
        else
            state.failed = true;
        rgmin_tensor_free(tensor);
        rgmin_solver_free(solver);
        return out;
    }
    state.have = true;
    state.last_x = x;
    state.last_energy = energy;
    state.last_gradient = gradient;
    out.max_force =
        gpr::forceNorm(gradient, ConvergenceNormType::MAX_FORCE_ON_ATOM);
    for (int step = 0; step < max_steps && !state.failed; ++step) {
        if (stop != nullptr && (*stop)()) {
            out.stopped = true;
            break;
        }
        if (out.max_force < tolerance) {
            out.converged = true;
            break;
        }
        const Eigen::VectorXd previous = x;
        rgmin_report_t outcome{};
        const rgmin_status_t status = rgmin_solver_step_fg(
            solver, minimizerValueGradient, &state, tensor, &outcome);
        if (status != RGMIN_SUCCESS) break;
        ++out.steps;
        if (!(state.have && state.last_x.size() == state.n)) break;
        x = state.last_x;
        gradient = state.last_gradient;
        out.max_force =
            gpr::forceNorm(gradient, ConvergenceNormType::MAX_FORCE_ON_ATOM);
        if (x == previous && !(out.max_force < tolerance)) break;
    }
    out.position = x;
    out.energy = state.last_energy;
    out.converged = out.max_force < tolerance && x.allFinite();
    rgmin_tensor_free(tensor);
    rgmin_solver_free(solver);
    return out;
}

}  // namespace endpoint_detail

/// @brief Terminal geometries of an independently measured two-way IRC.
/// Order and units are those of the saddle, with three coordinates per atom.
struct TracedIrcEnds {
    Eigen::VectorXd forward;
    Eigen::VectorXd reverse;
};

/// Relax the deposited endpoints once, walk downhill both ways from the
/// saddle with the same L-BFGS and the same force tolerance, and decide
/// whether those walks are the two relaxed minima. `held_directions` are
/// the directions of a stencil the search measured at the saddle, whose
/// rows `known` carries; the saddle Hessian is measured along them.
/// With `traced`, the caller supplies both directions and validates the
/// saddle independently. Only endpoint relaxation and matching run here.
template <typename Oracle>
EndpointConnectivityReport reportEndpointConnectivity(
    const Eigen::VectorXd& saddle, const Eigen::VectorXd& masses,
    double force_tolerance, const Eigen::VectorXd& reactant,
    const Eigen::VectorXd& product, const std::vector<int>& atomic_numbers,
    Oracle oracle, RelaxedEndpointCache* cache = nullptr,
    double hessian_step = defaultStencilStep(),
    const std::function<bool()>* stop = nullptr,
    const std::vector<KnownOracleRow>* known = nullptr,
    const Eigen::MatrixXd* model_hessian = nullptr,
    const Eigen::MatrixXd* held_directions = nullptr,
    VibrationalStencil stencil = VibrationalStencil::Full,
    const TracedIrcEnds* traced = nullptr)
{
    EndpointConnectivityReport report;
    const Eigen::Index dof = saddle.size();
    const Eigen::Index n_atoms = masses.size();
    if (dof == 0 || dof % 3 != 0 || n_atoms * 3 != dof ||
        reactant.size() != dof || product.size() != dof ||
        static_cast<Eigen::Index>(atomic_numbers.size()) != n_atoms ||
        !saddle.allFinite() || !masses.allFinite() ||
        (masses.array() <= 0.0).any() || !reactant.allFinite() ||
        !product.allFinite() || !(force_tolerance > 0.0) ||
        !std::isfinite(force_tolerance) || !(hessian_step > 0.0) ||
        !std::isfinite(hessian_step))
        return report;
    if (traced != nullptr &&
        (traced->forward.size() != dof || traced->reverse.size() != dof ||
         !traced->forward.allFinite() || !traced->reverse.allFinite()))
        return report;

    // A replay from the saved saddle must not inherit the search's
    // BLAS thread count. A threaded GEMM changes the Hessian's
    // summation order, the imaginary mode moves by a few ulps, and
    // L-BFGS ends in the same basin at a different point. The mode
    // sign is fixed below, so the two directions do not swap. L-BFGS
    // is a new solver on each walk; it does not keep the search's pairs.
    Eigen::setNbThreads(1);
#ifdef GPR_HAVE_OPENBLAS
    openblas_set_num_threads(1);
#endif

    endpoint_detail::MinimizerState state;
    state.n = dof;
    endpoint_detail::OracleMemory memory;
    if (known != nullptr) {
        for (const KnownOracleRow& row: *known)
            memory.add(row.position, row.energy, row.gradient);
    }
    int* call_bucket = &report.calls_deposit;
    state.oracle = [&](const Eigen::VectorXd& position, double& energy,
                       Eigen::VectorXd& gradient) {
        if (stop != nullptr && (*stop)()) {
            state.stopped = true;
            return false;
        }
        if (!position.allFinite()) return false;
        if (memory.recall(position, energy, gradient)) return true;
        const auto started = std::chrono::steady_clock::now();
        const auto sample = oracle(position);
        report.oracle_seconds += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - started)
                                     .count();
        energy = sample.first;
        gradient = sample.second;
        if (!(std::isfinite(energy) && gradient.size() == position.size() &&
              gradient.allFinite()))
            return false;
        memory.add(position, energy, gradient);
        ++state.calls;
        ++*call_bucket;
        return true;
    };
    const auto gradient_at = [&](const Eigen::VectorXd& position,
                                 Eigen::VectorXd& gradient) {
        double energy = 0.0;
        if (!state.oracle(position, energy, gradient)) {
            if (!state.stopped) state.failed = true;
            return false;
        }
        return true;
    };
    // Endpoint and walk-end minima. The saddle stencil below stays the
    // complete measurement. A vibrational product that cannot be taken
    // does not by itself fail the certificate: the complete stencil is
    // the measurement when the sign is unresolved. A wall stop is not
    // that stencil.
    MinimumSpectrumCache minimum_cache;
    const auto minimum_at = [&](const Eigen::VectorXd& position) {
        EndpointSpectrum cached;
        if (minimum_cache.recall(position, cached)) return cached;
        const auto sample = [&](const Eigen::VectorXd& queried,
                                Eigen::VectorXd& gradient) {
            double energy = 0.0;
            return state.oracle(queried, energy, gradient);
        };
        const EndpointSpectrum vibrational =
            probeVibrationalMinimum(position, masses, hessian_step, sample);
        if (state.stopped) return EndpointSpectrum{};
        // An unresolved curvature is still this probe's spectrum. Building
        // the complete stencil as well repeats the minimum measurement.
        EndpointSpectrum out =
            vibrational.ok
                ? vibrational
                : spectrumAt(position, masses, hessian_step, gradient_at);
        if (out.ok) minimum_cache.store(position, out);
        return out;
    };

    const double reach =
        std::max((saddle - reactant).norm(), (saddle - product).norm());
    // The L-BFGS memory is one vibrational window. Filling it and then
    // walking it again is what puts the deposit under the force tolerance.
    // One window can leave the force above the tolerance, and the certificate
    // then has nothing to report. The force test stops earlier. The reach
    // bound is the distance the walk can be asked to travel, in the steps
    // that measured the curvature.
    const auto finite_steps = [](double numer, double denom) {
        if (!(denom > 0.0) || !std::isfinite(denom) || !std::isfinite(numer) ||
            !(numer >= 0.0))
            return 0;
        const double ratio = numer / denom;
        if (!std::isfinite(ratio)) return 0;
        const double rounded = std::ceil(ratio);
        const double limit =
            static_cast<double>(std::numeric_limits<int>::max());
        if (!std::isfinite(rounded) || rounded >= limit) return 0;
        if (!(rounded > 0.0)) return 1;
        return static_cast<int>(rounded);
    };
    const int vibrational =
        dof > static_cast<Eigen::Index>(std::numeric_limits<int>::max())
            ? std::numeric_limits<int>::max()
            : std::max(1, static_cast<int>(dof) - 6);
    const int window = vibrational > std::numeric_limits<int>::max() / 2
                           ? std::numeric_limits<int>::max()
                           : vibrational + vibrational;
    const int reached =
        finite_steps(std::max(reach, hessian_step), hessian_step);
    const int max_steps = std::max(
        window, reached > 0 ? reached : std::numeric_limits<int>::max());

    // A deposited endpoint can already be under the force tolerance
    // and still have a negative mode (CH3O's reactant). The same
    // L-BFGS then stops on the force and never enters the basin the
    // saddle walk finds. Leave each resolved negative mode before
    // the match.
    const auto settle = [&](const Eigen::VectorXd& start, int& relaxation,
                            int& check) {
        call_bucket = &relaxation;
        endpoint_detail::RelaxedPoint point =
            endpoint_detail::relaxWithLbfgs(
                state, start, force_tolerance, max_steps, hessian_step,
                std::max(reach, hessian_step), vibrational, stop);
        EndpointSpectrum spec;
        for (int pass = 0;
             pass < vibrational && point.converged && !state.failed;
             ++pass) {
            call_bucket = &check;
            spec = minimum_at(point.position);
            call_bucket = &relaxation;
            if (!spec.ok || !(spec.lowest < -spec.resolution)) break;
            Eigen::VectorXd direction = projectOutRigidMotions(
                point.position, spec.cartesian_lowest);
            if (!(direction.norm() > 0.0)) break;
            direction.normalize();
            const double alpha =
                force_tolerance /
                std::max(std::abs(spec.lowest), spec.resolution);
            const Eigen::VectorXd kick = alpha * direction;
            if (!kick.allFinite() || !(kick.norm() > 0.0)) {
                state.failed = true;
                break;
            }
            double energy_plus = 0.0;
            double energy_minus = 0.0;
            Eigen::VectorXd gradient(dof);
            const Eigen::VectorXd plus = point.position + kick;
            const Eigen::VectorXd minus = point.position - kick;
            if (!state.oracle(plus, energy_plus, gradient) ||
                !state.oracle(minus, energy_minus, gradient)) {
                if (state.stopped)
                    point.stopped = true;
                else
                    state.failed = true;
                break;
            }
            const double sign = energy_plus < energy_minus ? 1.0 : -1.0;
            Eigen::VectorXd walked = point.position + sign * kick;
            double energy =
                energy_plus < energy_minus ? energy_plus : energy_minus;
            const int push_cap =
                finite_steps(std::max(reach, kick.norm()),
                             std::max(kick.norm(), hessian_step));
            if (push_cap <= 0) {
                state.failed = true;
                break;
            }
            for (int pushed = 1; pushed < push_cap && !state.failed;
                 ++pushed) {
                const Eigen::VectorXd trial = walked + sign * kick;
                double trial_energy = 0.0;
                if (!state.oracle(trial, trial_energy, gradient)) {
                    if (state.stopped)
                        point.stopped = true;
                    else
                        state.failed = true;
                    break;
                }
                if (!(trial_energy < energy)) break;
                const double travelled = permutationAwareRmsd(
                    point.position, trial, atomic_numbers);
                walked = trial;
                energy = trial_energy;
                if (std::isfinite(travelled) && reach > 0.0 &&
                    travelled > reach)
                    break;
                if (gpr::forceNorm(gradient,
                                   ConvergenceNormType::MAX_FORCE_ON_ATOM) >
                    force_tolerance)
                    break;
            }
            point = endpoint_detail::relaxWithLbfgs(
                state, walked, force_tolerance, max_steps,
                kick.norm() > 0.0 ? kick.norm() : hessian_step,
                std::max(reach, kick.norm()), vibrational, stop);
            if (point.stopped) break;
            spec = EndpointSpectrum{};
        }
        if (point.converged && !state.failed && !spec.ok) {
            call_bucket = &check;
            spec = minimum_at(point.position);
            call_bucket = &relaxation;
        }
        return std::pair{point, spec};
    };

    const bool cache_hit =
        cache != nullptr && cache->ready &&
        cache->tolerance == force_tolerance &&
        cache->atomic_numbers == atomic_numbers &&
        cache->deposited_reactant.size() == dof &&
        cache->deposited_product.size() == dof &&
        cache->deposited_reactant == reactant &&
        cache->deposited_product == product &&
        cache->relaxed_reactant.size() == dof &&
        cache->relaxed_product.size() == dof &&
        cache->relaxed_reactant.allFinite() &&
        cache->relaxed_product.allFinite() &&
        std::isfinite(cache->lambda_reactant) && cache->lambda_reactant > 0.0 &&
        std::isfinite(cache->lambda_product) && cache->lambda_product > 0.0;

    Eigen::VectorXd relaxed_reactant;
    Eigen::VectorXd relaxed_product;
    if (cache_hit) {
        relaxed_reactant = cache->relaxed_reactant;
        relaxed_product = cache->relaxed_product;
        report.lambda_reactant = cache->lambda_reactant;
        report.lambda_product = cache->lambda_product;
    } else {
        const auto reactant_settled = settle(
            reactant, report.calls_deposit, report.calls_endpoint_check);
        const auto product_settled = settle(
            product, report.calls_deposit, report.calls_endpoint_check);
        const auto& reactant_min = reactant_settled.first;
        const auto& product_min = product_settled.first;
        const auto& reactant_spectrum = reactant_settled.second;
        const auto& product_spectrum = product_settled.second;
        if (reactant_min.stopped || product_min.stopped || state.stopped) {
            report.calls = state.calls;
            report.unresolved = true;
            report.reported = true;
            return report;
        }
        if (!reactant_min.converged || !product_min.converged || state.failed) {
            report.calls = state.calls;
            report.ambiguous = true;
            report.reported = false;
            return report;
        }
        relaxed_reactant = reactant_min.position;
        relaxed_product = product_min.position;
        if (!reactant_spectrum.ok || !product_spectrum.ok || state.failed) {
            report.calls = state.calls;
            return report;
        }
        if (!std::isfinite(reactant_spectrum.lowest) ||
            !std::isfinite(reactant_spectrum.resolution) ||
            reactant_spectrum.lowest < -reactant_spectrum.resolution ||
            !std::isfinite(product_spectrum.lowest) ||
            !std::isfinite(product_spectrum.resolution) ||
            product_spectrum.lowest < -product_spectrum.resolution) {
            report.calls = state.calls;
            report.ambiguous = true;
            report.reported = false;
            return report;
        }
        report.lambda_reactant = reactant_spectrum.lambda_min;
        report.lambda_product = product_spectrum.lambda_min;
        report.lowest_reactant = reactant_spectrum.lowest;
        report.lowest_product = product_spectrum.lowest;
        report.resolution_reactant = reactant_spectrum.resolution;
        report.resolution_product = product_spectrum.resolution;
        if (cache != nullptr) {
            cache->deposited_reactant = reactant;
            cache->deposited_product = product;
            cache->atomic_numbers = atomic_numbers;
            cache->tolerance = force_tolerance;
            cache->relaxed_reactant = relaxed_reactant;
            cache->relaxed_product = relaxed_product;
            cache->lambda_reactant = report.lambda_reactant;
            cache->lambda_product = report.lambda_product;
            cache->ready = true;
        }
    }

    report.separation =
        labelledRmsd(relaxed_reactant, relaxed_product, atomic_numbers);
    const double half_separation =
        report.separation > 0.0 ? 0.5 * report.separation : 0.0;
    const double harmonic_reactant =
        endpointMatchBall(force_tolerance, report.lambda_reactant,
                          std::numeric_limits<double>::infinity());
    const double harmonic_product =
        endpointMatchBall(force_tolerance, report.lambda_product,
                          std::numeric_limits<double>::infinity());
    report.ball_applicable =
        std::isfinite(harmonic_reactant) && harmonic_reactant > 0.0 &&
        std::isfinite(harmonic_product) && harmonic_product > 0.0 &&
        labelledEndpointsResolve(report.separation, harmonic_reactant,
                                 harmonic_product);
    report.reactant_ball = endpointMatchBall(
        force_tolerance, report.lambda_reactant, half_separation);
    report.product_ball = endpointMatchBall(
        force_tolerance, report.lambda_product, half_separation);

    const auto finish = [&](const endpoint_detail::RelaxedPoint& forward,
                            const endpoint_detail::RelaxedPoint& reverse) {
        report.calls = state.calls;
        report.unresolved = forward.stopped || reverse.stopped || state.stopped;
        if (state.failed || !forward.position.allFinite() ||
            !reverse.position.allFinite() || forward.position.size() != dof ||
            reverse.position.size() != dof) {
            if (report.unresolved) report.reported = true;
            return report;
        }

        report.forward_force = forward.max_force;
        report.reverse_force = reverse.max_force;
        report.forward_steps = forward.steps;
        report.reverse_steps = reverse.steps;
        report.forward_position = forward.position;
        report.reverse_position = reverse.position;
        report.forward_energy = forward.energy;
        report.reverse_energy = reverse.energy;
        const auto match_started = std::chrono::steady_clock::now();
        report.forward_reactant =
            labelledRmsd(relaxed_reactant, forward.position, atomic_numbers);
        report.forward_product =
            labelledRmsd(relaxed_product, forward.position, atomic_numbers);
        report.reverse_reactant =
            labelledRmsd(relaxed_reactant, reverse.position, atomic_numbers);
        report.reverse_product =
            labelledRmsd(relaxed_product, reverse.position, atomic_numbers);
        report.deposited_forward_reactant =
            permutationAwareRmsd(reactant, forward.position, atomic_numbers);
        report.deposited_forward_product =
            permutationAwareRmsd(product, forward.position, atomic_numbers);
        report.deposited_reverse_reactant =
            permutationAwareRmsd(reactant, reverse.position, atomic_numbers);
        report.deposited_reverse_product =
            permutationAwareRmsd(product, reverse.position, atomic_numbers);
        report.walk_separation = permutationAwareRmsd(
            forward.position, reverse.position, atomic_numbers);
        report.comparison_tolerance = force_tolerance;
        report.reported = true;
        report.ambiguous = forward.negative_remains || reverse.negative_remains;
        report.reactant_bonds = bondGraph(relaxed_reactant, atomic_numbers);
        report.product_bonds = bondGraph(relaxed_product, atomic_numbers);
        report.forward_bonds = bondGraph(forward.position, atomic_numbers);
        report.reverse_bonds = bondGraph(reverse.position, atomic_numbers);
        report.match_seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - match_started)
                                   .count();
        const bool forward_reactant_graph =
            report.forward_bonds == report.reactant_bonds &&
            report.forward_bonds != report.product_bonds;
        const bool forward_product_graph =
            report.forward_bonds == report.product_bonds &&
            report.forward_bonds != report.reactant_bonds;
        const bool reverse_reactant_graph =
            report.reverse_bonds == report.reactant_bonds &&
            report.reverse_bonds != report.product_bonds;
        const bool reverse_product_graph =
            report.reverse_bonds == report.product_bonds &&
            report.reverse_bonds != report.reactant_bonds;
        if (report.reactant_bonds == report.product_bonds) {
            report.graph_applicable = false;
        } else {
            report.graph_connected =
                !report.unresolved &&
                forward_reactant_graph != forward_product_graph &&
                reverse_reactant_graph != reverse_product_graph &&
                forward_reactant_graph != reverse_reactant_graph;
        }
        const auto matched = [&](const EndpointConnectivityReport& current) {
            const bool forward_reactant =
                insideEndpointBall(current.forward_reactant,
                                   current.forward_product, current.reactant_ball);
            const bool forward_product =
                insideEndpointBall(current.forward_product,
                                   current.forward_reactant, current.product_ball);
            const bool reverse_reactant =
                insideEndpointBall(current.reverse_reactant,
                                   current.reverse_product, current.reactant_ball);
            const bool reverse_product =
                insideEndpointBall(current.reverse_product,
                                   current.reverse_reactant, current.product_ball);
            const bool forward_one = forward_reactant != forward_product;
            const bool reverse_one = reverse_reactant != reverse_product;
            return forward_one && reverse_one &&
                   forward_reactant != reverse_reactant;
        };
        report.ball_matched =
            !report.unresolved && report.ball_applicable && matched(report);
        // A conformer is another minimum of the same bond graph. The
        // half-separation ball rejects it. When the graphs differ, the
        // end is the endpoint's if it is a minimum and carries that graph.
        // Energy and the fixed-label distances above stay diagnostics.
        // Identical graphs cannot be assigned that way, so the balls decide.
        const bool minima = report.forward_force < force_tolerance &&
                            report.reverse_force < force_tolerance;
        if (!report.graph_applicable) {
            report.connected = !report.unresolved && !report.ambiguous &&
                               report.ball_matched && minima;
        } else {
            report.connected = !report.unresolved && !report.ambiguous && minima &&
                               report.graph_connected;
        }
        call_bucket = &report.calls_energy;
        const auto energy_of = [&](const Eigen::VectorXd& position) {
            double energy = 0.0;
            Eigen::VectorXd gradient(dof);
            if (!state.oracle(position, energy, gradient))
                return std::numeric_limits<double>::quiet_NaN();
            return energy;
        };
        // Fill only energies the walk did not already take at that
        // geometry. A later oracle call can be refused by the wall, and
        // must not wipe an energy the accepted step recorded.
        if (!std::isfinite(report.reactant_energy))
            report.reactant_energy = energy_of(relaxed_reactant);
        if (!std::isfinite(report.product_energy))
            report.product_energy = energy_of(relaxed_product);
        if (!std::isfinite(report.forward_energy))
            report.forward_energy = energy_of(forward.position);
        if (!std::isfinite(report.reverse_energy))
            report.reverse_energy = energy_of(reverse.position);
        report.calls = state.calls;
        return report;
    };

    if (traced != nullptr) {
        // The caller holds the saddle stencil. Certify both ends on the
        // same surface as the deposits, including a step off a residual
        // negative mode when a low force has stopped the path on a ridge.
        report.saddle_index_measured = false;
        const auto polish = [&](const Eigen::VectorXd& start, int& calls) {
            const int before = state.calls;
            auto [point, spectrum] =
                settle(start, report.calls_polish, report.calls_end_check);
            calls = state.calls - before;
            point.negative_remains =
                !point.converged || !spectrum.ok ||
                !std::isfinite(spectrum.lowest) ||
                !std::isfinite(spectrum.resolution) ||
                spectrum.lowest < -spectrum.resolution;
            return point;
        };
        const auto forward = polish(traced->forward, report.forward_calls);
        const auto reverse = polish(traced->reverse, report.reverse_calls);
        return finish(forward, reverse);
    }

    // A mode is stiff when it is stiffer than the imaginary mode and a
    // stencil step along it already exceeds the force tolerance. The
    // first bound keeps a mode softer than the reaction coordinate in
    // the descent. The second is the bond stretch whose λ_max made
    // force/λ_max creep. Floppy modes stay.
    call_bucket = &report.calls_saddle;
    const double stiff_floor = force_tolerance / hessian_step;
    // The saddle is measured along the validation stencil's directions, so
    // the rows the search measured there are read again.
    const Eigen::MatrixXd saddle_directions =
        ircStencilDirections(saddle, masses, held_directions, stencil);
    const Eigen::MatrixXd saddle_points =
        centralDifferencePoints(saddle, hessian_step, saddle_directions);
    bool stencil_held = saddle_points.cols() > 0;
    for (Eigen::Index j = 0; j < saddle_points.cols() && stencil_held; ++j)
        stencil_held = memory.holds(saddle_points.col(j));
    // The vibrational index rule. A stored stencil was already judged by
    // the search, so only a Hessian this walk measures is reported here.
    const auto note_measured_index = [&](const Eigen::MatrixXd& raw) {
        if (stencil_held) return;
        const auto decision = decideMeasuredIndex(
            raw, saddle, masses, hessian_step,
            [&](const Eigen::MatrixXd& points) {
                Eigen::MatrixXd rows(points.cols(), points.rows());
                for (Eigen::Index i = 0; i < points.cols(); ++i) {
                    double energy = 0.0;
                    Eigen::VectorXd gradient(points.rows());
                    if (!state.oracle(points.col(i), energy, gradient)) {
                        rows.resize(0, 0);
                        return rows;
                    }
                    rows.row(i) = gradient.transpose();
                }
                return rows;
            },
            &saddle_directions);
        if (!std::isfinite(decision.resolution)) return;
        report.measured_index = true;
        report.index_resolution = decision.resolution;
        report.index_calls = report.calls_saddle;
        report.index_negative = decision.negative;
        report.index_unresolved = decision.unresolved;
        report.index_first_order = decision.first_order;
        report.index_higher_order = decision.higher_order;
    };
    EndpointSpectrum saddle_spectrum;
    bool model_mode = false;
    Eigen::MatrixXd measured_columns;
    if (!stencil_held && model_hessian != nullptr) {
        saddle_spectrum =
            spectrumOfModelHessian(*model_hessian, saddle, masses, stiff_floor);
        model_mode = saddle_spectrum.ok &&
                     saddle_spectrum.curvature < -saddle_spectrum.resolution;
    }
    if (!model_mode) {
        saddle_spectrum =
            spectrumAt(saddle, masses, hessian_step, gradient_at, stiff_floor,
                       &measured_columns, &saddle_directions);
        if (saddle_spectrum.ok) note_measured_index(measured_columns);
    }
    call_bucket = &report.calls_descent;
    if (saddle_spectrum.ok) report.saddle_curvature = saddle_spectrum.curvature;
    // A negative eigenvalue inside the stencil resolution is not an
    // imaginary mode. Rigid translation and rotation are removed before
    // the step: a mass-weighted mode can still carry them in Cartesian,
    // and stepping along that part leaves the IRC.
    if (state.stopped) {
        report.calls = state.calls;
        report.unresolved = true;
        report.reported = true;
        return report;
    }
    if (!saddle_spectrum.ok ||
        !(saddle_spectrum.curvature < -saddle_spectrum.resolution) ||
        state.failed) {
        report.calls = state.calls;
        return report;
    }
    // The eigensolver's sign is arbitrary. Orient forward toward the
    // product along the Kabsch-aligned endpoint chord when that
    // projection resolves the sign; otherwise make the first component
    // within a relative 1e-3 of the maximum magnitude positive so a
    // symmetric saddle does not flip forward and reverse on 1e-5 noise.
    const Eigen::VectorXd aligned_reactant =
        aux::kabschAlignProductToReactant(saddle, relaxed_reactant);
    const Eigen::VectorXd aligned_product =
        aux::kabschAlignProductToReactant(saddle, relaxed_product);
    Eigen::VectorXd reaction_chord;
    if (aligned_reactant.size() == dof && aligned_product.size() == dof &&
        aligned_reactant.allFinite() && aligned_product.allFinite()) {
        reaction_chord =
            projectOutRigidMotions(saddle, aligned_product - aligned_reactant);
        const double chord_norm = reaction_chord.norm();
        if (chord_norm > 0.0)
            reaction_chord /= chord_norm;
        else
            reaction_chord.resize(0);
    }
    const auto signed_mode = [&](const EndpointSpectrum& spec) {
        Eigen::VectorXd direction =
            projectOutRigidMotions(saddle, spec.cartesian);
        if (!(direction.norm() > 0.0)) return direction;
        direction.normalize();
        constexpr double kRelativeTieTolerance = 1e-3;
        if (reaction_chord.size() == dof) {
            const double projection = direction.dot(reaction_chord);
            if (std::abs(projection) > kRelativeTieTolerance) {
                if (projection < 0.0) direction = -direction;
                return direction;
            }
        }
        const double biggest = direction.cwiseAbs().maxCoeff();
        const double tie_floor = (1.0 - kRelativeTieTolerance) * biggest;
        Eigen::Index pivot = 0;
        for (Eigen::Index i = 0; i < direction.size(); ++i) {
            if (std::abs(direction(i)) >= tie_floor) {
                pivot = i;
                break;
            }
        }
        if (direction(pivot) < 0.0) direction = -direction;
        return direction;
    };
    Eigen::VectorXd mode = signed_mode(saddle_spectrum);
    // A model Hessian is not the measured stencil. Keep it only when it
    // produced a direction and the true force confirms that direction is
    // imaginary: the central difference of the directional derivative is
    // negative. Otherwise the measured stencil decides, as it does when
    // no model is supplied.
    const auto measure_saddle = [&]() {
        if (state.stopped) return false;
        call_bucket = &report.calls_saddle;
        saddle_spectrum =
            spectrumAt(saddle, masses, hessian_step, gradient_at, stiff_floor,
                       &measured_columns, &saddle_directions);
        call_bucket = &report.calls_descent;
        if (saddle_spectrum.ok) note_measured_index(measured_columns);
        if (!saddle_spectrum.ok ||
            !(saddle_spectrum.curvature < -saddle_spectrum.resolution) ||
            state.failed)
            return false;
        report.saddle_curvature = saddle_spectrum.curvature;
        mode = signed_mode(saddle_spectrum);
        return mode.norm() > 0.0;
    };
    if (model_mode && mode.norm() > 0.0) {
        call_bucket = &report.calls_saddle;
        Eigen::VectorXd slope_plus(dof);
        Eigen::VectorXd slope_minus(dof);
        const bool probed =
            gradient_at(saddle + hessian_step * mode, slope_plus) &&
            gradient_at(saddle - hessian_step * mode, slope_minus);
        call_bucket = &report.calls_descent;
        const double directional =
            probed ? (slope_plus - slope_minus).dot(mode) / (2.0 * hessian_step)
                   : 0.0;
        const bool imaginary = probed && directional < 0.0;
        if (imaginary) {
            // The model eigenvalue is not a measured spectrum. The true
            // number is the curvature of this one direction, and it does
            // not say how many other directions are negative.
            report.saddle_index_measured = false;
            report.directional_curvature = directional;
            report.saddle_curvature = std::numeric_limits<double>::quiet_NaN();
        }
        if (!imaginary) {
            if (state.stopped) {
                report.calls = state.calls;
                report.unresolved = true;
                report.reported = true;
                return report;
            }
            if (!measure_saddle()) {
                report.calls = state.calls;
                return report;
            }
        }
    } else if (model_mode && !measure_saddle()) {
        report.calls = state.calls;
        return report;
    }
    if (!(mode.norm() > 0.0)) {
        report.calls = state.calls;
        return report;
    }
    report.saddle_positions = saddle;
    report.mode = mode;
    double alpha = force_tolerance / std::abs(saddle_spectrum.curvature);
    if (half_separation > 0.0) {
        const double kick_rmsd =
            (alpha * mode).norm() / std::sqrt(static_cast<double>(n_atoms));
        if (kick_rmsd > half_separation) alpha *= half_separation / kick_rmsd;
    }
    if (!std::isfinite(alpha) || !(alpha > 0.0)) {
        report.calls = state.calls;
        return report;
    }
    report.kick = alpha;

    const auto irc = [&](double sign) {
        endpoint_detail::RelaxedPoint out;
        out.position = saddle + sign * alpha * mode;
        if (!out.position.allFinite()) {
            state.failed = true;
            return out;
        }
        double energy = 0.0;
        Eigen::VectorXd gradient(dof);
        if (!state.oracle(out.position, energy, gradient)) {
            if (state.stopped)
                out.stopped = true;
            else
                state.failed = true;
            return out;
        }
        out.energy = energy;
        out.max_force =
            gpr::forceNorm(gradient, ConvergenceNormType::MAX_FORCE_ON_ATOM);
        // λ_max is the stiffest vibrational mode. The descent direction
        // is -g_i/m_i with the saddle modes stiffer than
        // tolerance/stencil removed, and the length is the Newton step
        // of the curvature that direction meets,
        // E(s) = E - slope·s + ½ k s². force/λ_max is the Newton step
        // of a bond stretch, so it creeps when the force is soft and
        // the walk spends the reach/stencil cap. k above the stencil
        // resolution gives slope/k. k below it does not bound the step:
        // the probe is a descent, and the next length grows by the
        // ratio of the slopes at its ends, up to the endpoint reach.
        // A rise shortens the trial to slope/k. The descent stops when
        // a step no longer lowers the energy. That force is not the end.
        const double floor_curvature = saddle_spectrum.resolution;
        double carried_step = hessian_step;
        for (int step = 0; step < max_steps && !state.failed; ++step) {
            if (stop != nullptr && (*stop)()) {
                out.stopped = true;
                break;
            }
            if (out.max_force < force_tolerance) break;
            Eigen::VectorXd driving = gradient;
            if (saddle_spectrum.stiff.cols() > 0 &&
                saddle_spectrum.stiff.rows() == gradient.size()) {
                const Eigen::VectorXd coeff =
                    saddle_spectrum.stiff.transpose() * gradient;
                const Eigen::VectorXd soft =
                    gradient - saddle_spectrum.stiff * coeff;
                if (soft.norm() > 0.0) driving = soft;
            }
            Eigen::VectorXd direction(dof);
            for (Eigen::Index k = 0; k < dof; ++k)
                direction(k) = -driving(k) / masses(k / 3);
            if (!(direction.norm() > 0.0)) break;
            direction.normalize();
            const double slope = -gradient.dot(direction);
            if (!(slope > 0.0)) break;
            double step_length =
                carried_step > 0.0 ? carried_step : hessian_step;
            if (reach > 0.0) step_length = std::min(step_length, reach);
            if (!std::isfinite(step_length)) step_length = hessian_step;
            bool accepted = false;
            bool extended = false;
            for (int trial_index = 0;
                 trial_index < vibrational && step_length > 0.0;
                 ++trial_index) {
                const Eigen::VectorXd trial =
                    out.position + step_length * direction;
                double trial_energy = 0.0;
                Eigen::VectorXd trial_gradient(dof);
                if (!state.oracle(trial, trial_energy, trial_gradient)) {
                    if (state.stopped)
                        out.stopped = true;
                    else
                        state.failed = true;
                    break;
                }
                const double curvature =
                    2.0 * (trial_energy - energy + slope * step_length) /
                    (step_length * step_length);
                const bool bounded =
                    curvature > floor_curvature && std::isfinite(curvature);
                const bool descends = trial_energy < energy;
                if (bounded) {
                    double newton = slope / curvature;
                    if (!std::isfinite(newton) || !(newton > 0.0)) break;
                    if (reach > 0.0) newton = std::min(newton, reach);
                    if (descends && !extended && newton > step_length) {
                        step_length = newton;
                        extended = true;
                        continue;
                    }
                    if (!descends && newton < step_length) {
                        step_length = newton;
                        continue;
                    }
                } else if (!descends) {
                    break;
                }
                if (!descends) break;
                out.position = trial;
                energy = trial_energy;
                out.energy = energy;
                const double slope_trial = -trial_gradient.dot(direction);
                gradient = std::move(trial_gradient);
                out.max_force = gpr::forceNorm(
                    gradient, ConvergenceNormType::MAX_FORCE_ON_ATOM);
                if (!bounded && slope_trial > slope) {
                    const double grown = step_length * (slope_trial / slope);
                    carried_step = grown;
                    if (reach > 0.0)
                        carried_step = std::min(carried_step, reach);
                    if (!std::isfinite(carried_step))
                        carried_step = step_length;
                } else {
                    carried_step = step_length;
                }
                accepted = true;
                ++out.steps;
                break;
            }
            if (out.stopped || !accepted) break;
        }
        // The descent has slowed. Finish on the true surface with
        // rgmin's L-BFGS, then leave a negative mode the force test
        // would have kept.
        if (!out.stopped) {
            const int descended = out.steps;
            if (!std::isfinite(carried_step)) carried_step = hessian_step;
            call_bucket = &report.calls_polish;
            out = endpoint_detail::relaxWithLbfgs(
                state, out.position, force_tolerance, max_steps, carried_step,
                std::max(reach, carried_step), vibrational, stop);
            out.steps += descended;
            if (stop != nullptr && (*stop)()) out.stopped = true;
        }
        call_bucket = &report.calls_end_check;
        // The L-BFGS geometry is the end. A negative mode is stepped off
        // and relaxed again. Ambiguous means that mode is still there.
        EndpointSpectrum spec;
        for (int pass = 0; pass < vibrational && !state.failed && !out.stopped;
             ++pass) {
            if (stop != nullptr && (*stop)()) {
                out.stopped = true;
                break;
            }
            spec = minimum_at(out.position);
            if (!spec.ok || !(spec.lowest < -spec.resolution)) break;
            Eigen::VectorXd direction =
                projectOutRigidMotions(out.position, spec.cartesian_lowest);
            if (!(direction.norm() > 0.0)) break;
            direction.normalize();
            const double leave =
                force_tolerance /
                std::max(std::abs(spec.lowest), spec.resolution);
            double energy_plus = 0.0;
            double energy_minus = 0.0;
            Eigen::VectorXd probe(dof);
            if (!state.oracle(out.position + leave * direction, energy_plus,
                              probe) ||
                !state.oracle(out.position - leave * direction, energy_minus,
                              probe)) {
                if (state.stopped)
                    out.stopped = true;
                else
                    state.failed = true;
                break;
            }
            const double side = energy_plus < energy_minus ? 1.0 : -1.0;
            const int before_leave = out.steps;
            out = endpoint_detail::relaxWithLbfgs(
                state, out.position + side * leave * direction, force_tolerance,
                max_steps, leave, std::max(reach, leave), vibrational, stop);
            out.steps += before_leave;
            if (out.stopped) break;
            spec = EndpointSpectrum{};
        }
        if (!spec.ok && !state.failed) spec = minimum_at(out.position);
        out.negative_remains = !spec.ok || !std::isfinite(spec.lowest) ||
                               !std::isfinite(spec.resolution) ||
                               spec.lowest < -spec.resolution;
        return out;
    };

    const int forward_before = state.calls;
    const auto forward = irc(1.0);
    report.forward_calls = state.calls - forward_before;
    const int reverse_before = state.calls;
    const auto reverse = irc(-1.0);
    report.reverse_calls = state.calls - reverse_before;
    return finish(forward, reverse);
}

/// @brief Relax two measured path ends and compare them with the deposited
/// reactant and product. The caller supplies an independently checked saddle.
template <typename Oracle>
EndpointConnectivityReport assessTracedIrc(
    const Eigen::VectorXd& saddle, const Eigen::VectorXd& masses,
    double force_tolerance, const Eigen::VectorXd& reactant,
    const Eigen::VectorXd& product, const std::vector<int>& atomic_numbers,
    const TracedIrcEnds& ends, Oracle oracle, RelaxedEndpointCache& deposits,
    double hessian_step = defaultStencilStep())
{
    return reportEndpointConnectivity(
        saddle, masses, force_tolerance, reactant, product, atomic_numbers,
        std::move(oracle), &deposits, hessian_step, nullptr, nullptr, nullptr,
        nullptr, VibrationalStencil::Full, &ends);
}

/// Exact record of the saddle, the mode, and both walk ends. Hex
/// floating point round-trips, so a replay from the written saddle
/// sees the same bits the walk used.
inline bool writeIrcCertificate(const std::string& path,
                                const EndpointConnectivityReport& report,
                                const std::vector<int>& atomic_numbers)
{
    if (!report.reported || report.saddle_positions.size() == 0 ||
        report.saddle_positions.size() != report.mode.size() ||
        report.forward_position.size() != report.saddle_positions.size() ||
        report.reverse_position.size() != report.saddle_positions.size() ||
        atomic_numbers.size() >
            static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max() /
                                     3) ||
        static_cast<Eigen::Index>(atomic_numbers.size()) * 3 !=
            report.saddle_positions.size() ||
        !report.saddle_positions.allFinite() || !report.mode.allFinite() ||
        !report.forward_position.allFinite() ||
        !report.reverse_position.allFinite())
        return false;
    std::ofstream out(path);
    if (!out) return false;
    // max_digits10 round-trips a double through extraction. Hex floats
    // do not: operator>> reads the leading 0 and stops.
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "irc-certificate 1\n";
    out << "n_atoms " << atomic_numbers.size() << "\n";
    out << "atomic_numbers";
    for (const int z: atomic_numbers)
        out << ' ' << z;
    out << "\nkick " << report.kick << "\n";
    out << "forward_energy " << report.forward_energy << "\n";
    out << "forward_force " << report.forward_force << "\n";
    out << "forward_steps " << report.forward_steps << "\n";
    out << "forward_calls " << report.forward_calls << "\n";
    out << "reverse_energy " << report.reverse_energy << "\n";
    out << "reverse_force " << report.reverse_force << "\n";
    out << "reverse_steps " << report.reverse_steps << "\n";
    out << "reverse_calls " << report.reverse_calls << "\n";
    out << "reactant_energy " << report.reactant_energy << "\n";
    out << "product_energy " << report.product_energy << "\n";
    const auto row = [&](const char* name, const Eigen::VectorXd& values) {
        out << name;
        for (Eigen::Index i = 0; i < values.size(); ++i)
            out << ' ' << values(i);
        out << '\n';
    };
    row("saddle", report.saddle_positions);
    row("mode", report.mode);
    row("forward", report.forward_position);
    row("reverse", report.reverse_position);
    if (!report.saddle_index_measured)
        out << "descent direction verified; index not measured\n";
    out.flush();
    return static_cast<bool>(out);
}

struct IrcCertificateRecord {
    std::vector<int> atomic_numbers;
    double kick = std::numeric_limits<double>::quiet_NaN();
    double forward_energy = std::numeric_limits<double>::quiet_NaN();
    double forward_force = std::numeric_limits<double>::quiet_NaN();
    int forward_steps = 0;
    int forward_calls = 0;
    double reverse_energy = std::numeric_limits<double>::quiet_NaN();
    double reverse_force = std::numeric_limits<double>::quiet_NaN();
    int reverse_steps = 0;
    int reverse_calls = 0;
    double reactant_energy = std::numeric_limits<double>::quiet_NaN();
    double product_energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd saddle;
    Eigen::VectorXd mode;
    Eigen::VectorXd forward;
    Eigen::VectorXd reverse;
};

inline bool readIrcCertificate(const std::string& path,
                               IrcCertificateRecord& record)
{
    std::ifstream in(path);
    if (!in) return false;
    std::string label;
    int version = 0;
    if (!(in >> label >> version) || label != "irc-certificate" || version != 1)
        return false;
    std::size_t n_atoms = 0;
    if (!(in >> label >> n_atoms) || label != "n_atoms" || n_atoms == 0 ||
        n_atoms > static_cast<std::size_t>(
                      std::numeric_limits<Eigen::Index>::max() / 3))
        return false;
    if (!(in >> label) || label != "atomic_numbers") return false;
    record.atomic_numbers.resize(n_atoms);
    for (std::size_t i = 0; i < n_atoms; ++i) {
        if (!(in >> record.atomic_numbers[i])) return false;
    }
    const auto scalar = [&](const char* name, double& value) {
        std::string got;
        return static_cast<bool>(in >> got >> value) && got == name;
    };
    const auto integer = [&](const char* name, int& value) {
        std::string got;
        return static_cast<bool>(in >> got >> value) && got == name;
    };
    if (!scalar("kick", record.kick) ||
        !scalar("forward_energy", record.forward_energy) ||
        !scalar("forward_force", record.forward_force) ||
        !integer("forward_steps", record.forward_steps) ||
        !integer("forward_calls", record.forward_calls) ||
        !scalar("reverse_energy", record.reverse_energy) ||
        !scalar("reverse_force", record.reverse_force) ||
        !integer("reverse_steps", record.reverse_steps) ||
        !integer("reverse_calls", record.reverse_calls) ||
        !scalar("reactant_energy", record.reactant_energy) ||
        !scalar("product_energy", record.product_energy))
        return false;
    const auto vector = [&](const char* name, Eigen::VectorXd& values) {
        std::string got;
        if (!(in >> got) || got != name) return false;
        values.resize(static_cast<Eigen::Index>(3 * n_atoms));
        for (Eigen::Index i = 0; i < values.size(); ++i) {
            if (!(in >> values(i))) return false;
        }
        return true;
    };
    return vector("saddle", record.saddle) && vector("mode", record.mode) &&
           vector("forward", record.forward) &&
           vector("reverse", record.reverse);
}

}  // namespace gpr::optim

#endif  // GPRIDGEIZATION_ENDPOINT_CONNECTIVITY_H_
