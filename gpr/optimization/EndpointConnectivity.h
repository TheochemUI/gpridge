// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_OPTIMIZATION_ENDPOINT_CONNECTIVITY_H_
#define GPR_OPTIMIZATION_ENDPOINT_CONNECTIVITY_H_

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../auxiliary/Distance.h"
#include "../auxiliary/ForceNorm.h"
#include "../auxiliary/IRAAlign.h"
#include "StencilIndex.h"

#ifdef USE_RGMIN
#include <rgmin.h>

#include "../ml/RgminAbi.h"
#endif

namespace gpr::optim {

/// Downhill ends of a saddle, compared with the endpoints after those
/// endpoints have been relaxed on the same surface.
///
/// A fixed distance to the deposited coordinates rejects a walk that
/// reached the reactant basin when the deposited reactant still sits
/// up the wall. CH3O's forward end is 0.340 Å from that deposit and
/// 0.746 Å from the product; a 0.30 Å ball misses it. The comparison
/// here is the permutation-aware Kabsch RMSD to the relaxed minima.
struct EndpointConnectivityReport {
    bool reported = false;
    bool connected = false;
    /// A walk stopped above the force tolerance. That is not a mismatch.
    bool ambiguous = false;
    double separation = std::numeric_limits<double>::quiet_NaN();
    double reactant_ball = std::numeric_limits<double>::quiet_NaN();
    double product_ball = std::numeric_limits<double>::quiet_NaN();
    double lambda_reactant = std::numeric_limits<double>::quiet_NaN();
    double lambda_product = std::numeric_limits<double>::quiet_NaN();
    double lowest_reactant = std::numeric_limits<double>::quiet_NaN();
    double lowest_product = std::numeric_limits<double>::quiet_NaN();
    double resolution_reactant = std::numeric_limits<double>::quiet_NaN();
    double resolution_product = std::numeric_limits<double>::quiet_NaN();
    double forward_reactant = std::numeric_limits<double>::quiet_NaN();
    double forward_product = std::numeric_limits<double>::quiet_NaN();
    double reverse_reactant = std::numeric_limits<double>::quiet_NaN();
    double reverse_product = std::numeric_limits<double>::quiet_NaN();
    double deposited_forward_reactant = std::numeric_limits<double>::quiet_NaN();
    double deposited_forward_product = std::numeric_limits<double>::quiet_NaN();
    double deposited_reverse_reactant = std::numeric_limits<double>::quiet_NaN();
    double deposited_reverse_product = std::numeric_limits<double>::quiet_NaN();
    double forward_force = std::numeric_limits<double>::quiet_NaN();
    double reverse_force = std::numeric_limits<double>::quiet_NaN();
    int calls = 0;
    double walk_separation = std::numeric_limits<double>::quiet_NaN();
    /// Force at which the walks and the endpoints were compared. Equals
    /// the requested tolerance, or the tighter one below when a walk
    /// had stopped outside both harmonic balls.
    double comparison_tolerance = std::numeric_limits<double>::quiet_NaN();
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
    if (!report.reported) return "unavailable";
    if (report.ambiguous) return "ambiguous";
    return report.connected ? "connected" : "not connected";
}

/// Standard atomic weight (amu) for the elements in the Baker and
/// Birkholz sets. An unlisted element keeps unit mass; the caller can
/// pass masses it already trusts instead.
inline double atomicMassAmu(int atomic_number) noexcept
{
    switch (atomic_number) {
        case 1: return 1.008;
        case 6: return 12.011;
        case 7: return 14.007;
        case 8: return 15.999;
        case 9: return 18.998;
        case 12: return 24.305;
        case 14: return 28.085;
        case 15: return 30.974;
        case 16: return 32.06;
        case 17: return 35.45;
        case 35: return 79.904;
        default: return 1.0;
    }
}

inline Eigen::VectorXd massesFromAtomicNumbers(const std::vector<int>& numbers)
{
    Eigen::VectorXd masses(static_cast<Eigen::Index>(numbers.size()));
    for (std::size_t i = 0; i < numbers.size(); ++i)
        masses(static_cast<Eigen::Index>(i)) = atomicMassAmu(numbers[i]);
    return masses;
}

/// RMSD after a rigid alignment and a re-pairing that only exchanges
/// atoms of the same element. The length is the root mean square over
/// atoms. One start pairs by sorted distances, which a rotation does
/// not change; the other pairs in the lab frame. Both are repeated
/// until the assignment stops improving, and the smaller RMSD is kept.
inline double permutationAwareRmsd(const Eigen::VectorXd& reference,
                                   const Eigen::VectorXd& mobile_in,
                                   const std::vector<int>& atomic_numbers)
{
    const Eigen::Index n = reference.size();
    const int n_atoms = static_cast<int>(atomic_numbers.size());
    if (n == 0 || n != mobile_in.size() || n % 3 != 0 ||
        n_atoms * 3 != static_cast<int>(n) || !reference.allFinite() ||
        !mobile_in.allFinite())
        return std::numeric_limits<double>::quiet_NaN();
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
                diameter2 = std::max(
                    diameter2,
                    (reference.segment<3>(3 * i) - from.segment<3>(3 * j))
                        .squaredNorm());
        const double blocked =
            diameter2 * static_cast<double>(n_atoms) + diameter2;
        Eigen::MatrixXd cost(n_atoms, n_atoms);
        for (int i = 0; i < n_atoms; ++i) {
            for (int j = 0; j < n_atoms; ++j) {
                if (atomic_numbers[static_cast<std::size_t>(i)] !=
                    atomic_numbers[static_cast<std::size_t>(j)]) {
                    cost(i, j) = blocked;
                    continue;
                }
                cost(i, j) = cost_of(i, j);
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

inline std::string formatEndpointConnectivity(
    const EndpointConnectivityReport& report)
{
    std::ostringstream line;
    line << std::setprecision(8);
    line << "Endpoint connectivity: " << endpointConnectivityLabel(report);
    if (!report.reported) return line.str();
    line << "\n  separation_A=" << report.separation
         << " reactant_ball_A=" << report.reactant_ball
         << " product_ball_A=" << report.product_ball
         << " lambda_reactant=" << report.lambda_reactant
         << " lambda_product=" << report.lambda_product
         << " lowest_reactant=" << report.lowest_reactant
         << " lowest_product=" << report.lowest_product
         << " resolution_reactant=" << report.resolution_reactant
         << " resolution_product=" << report.resolution_product
         << "\n  forward_reactant_A=" << report.forward_reactant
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
         << " walk_separation_A=" << report.walk_separation
         << " comparison_force=" << report.comparison_tolerance
         << " calls=" << report.calls;
    return line.str();
}

/// Cartesian central-difference Hessian. `columns.col(j)` is
/// d(gradient)/dx_j. The antisymmetric residual is the resolution.
inline bool cartesianHessianColumns(Eigen::MatrixXd& columns, double& resolution,
                                    const Eigen::VectorXd& center, double step,
                                    const std::function<bool(const Eigen::VectorXd&,
                                                             Eigen::VectorXd&)>&
                                        gradient_at)
{
    const Eigen::Index dof = center.size();
    if (!(step > 0.0) || dof == 0 || !center.allFinite()) return false;
    columns.resize(dof, dof);
    Eigen::MatrixXd raw(dof, dof);
    for (Eigen::Index j = 0; j < dof; ++j) {
        Eigen::VectorXd plus = center;
        Eigen::VectorXd minus = center;
        plus(j) += step;
        minus(j) -= step;
        Eigen::VectorXd g_plus(dof);
        Eigen::VectorXd g_minus(dof);
        if (!gradient_at(plus, g_plus) || !gradient_at(minus, g_minus))
            return false;
        raw.col(j) = (g_plus - g_minus) / (2.0 * step);
    }
    const Eigen::MatrixXd antisym = 0.5 * (raw - raw.transpose());
    resolution = antisym.size() == 0
                     ? 0.0
                     : Eigen::JacobiSVD<Eigen::MatrixXd>(antisym)
                           .singularValues()(0);
    columns = 0.5 * (raw + raw.transpose());
    return columns.allFinite() && std::isfinite(resolution);
}

inline Eigen::MatrixXd cartesianRigidMotions(const Eigen::VectorXd& positions)
{
    const Eigen::Index n = positions.size() / 3;
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (Eigen::Index i = 0; i < n; ++i) centre += positions.segment<3>(3 * i);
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

/// Lowest mass-weighted curvature and its Cartesian direction, plus the
/// smallest positive Cartesian vibrational eigenvalue (eV/A^2).
struct EndpointSpectrum {
    bool ok = false;
    double curvature = 0.0;
    Eigen::VectorXd cartesian;
    /// Unit Cartesian direction of the lowest Cartesian vibrational eigenvalue.
    Eigen::VectorXd cartesian_lowest;
    double lambda_min = std::numeric_limits<double>::quiet_NaN();
    double lowest = std::numeric_limits<double>::quiet_NaN();
    double resolution = 0.0;
};

inline EndpointSpectrum spectrumAt(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses, double step,
    const std::function<bool(const Eigen::VectorXd&, Eigen::VectorXd&)>&
        gradient_at)
{
    EndpointSpectrum out;
    Eigen::MatrixXd hessian;
    if (!cartesianHessianColumns(hessian, out.resolution, positions, step,
                                 gradient_at))
        return out;
    const Eigen::Index dof = positions.size();
    Eigen::VectorXd inv_root(dof);
    for (Eigen::Index k = 0; k < dof; ++k)
        inv_root(k) = 1.0 / std::sqrt(masses(k / 3));
    const Eigen::MatrixXd weighted =
        hessian.cwiseProduct(inv_root * inv_root.transpose());
    const Eigen::MatrixXd vibrational = vibrationalComplement(positions, masses);
    if (vibrational.cols() == 0) return out;
    const Eigen::MatrixXd reduced =
        vibrational.transpose() * weighted * vibrational;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(reduced);
    if (solver.info() != Eigen::Success) return out;
    const Eigen::VectorXd mass_weighted =
        vibrational * solver.eigenvectors().col(0);
    out.cartesian.resize(dof);
    for (Eigen::Index k = 0; k < dof; ++k)
        out.cartesian(k) = mass_weighted(k) * inv_root(k);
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
    const double floor = std::max(out.resolution, 0.0);
    for (Eigen::Index i = 0; i < cartesian_solver.eigenvalues().size(); ++i) {
        const double value = cartesian_solver.eigenvalues()(i);
        if (value > floor) {
            out.lambda_min = value;
            break;
        }
    }
    out.ok = true;
    return out;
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

inline bool insideEndpointBall(double to_this, double to_other,
                               double ball) noexcept
{
    return std::isfinite(to_this) && std::isfinite(to_other) &&
           std::isfinite(ball) && ball > 0.0 && to_this < to_other &&
           to_this < ball;
}

#ifdef USE_RGMIN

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
    int calls = 0;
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
        ++state->calls;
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
};

inline RelaxedPoint relaxWithLbfgs(MinimizerState& state, Eigen::VectorXd x,
                                   double tolerance, int max_steps,
                                   double initial_step, double max_move,
                                   int memory)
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
    rgmin_solver_set_atom_maxmove(solver, 0.0);
    DLManagedTensorVersioned* tensor = rgmin_tensor_borrow_cpu_f64(
        x.data(), static_cast<std::size_t>(state.n));
    if (tensor == nullptr) {
        rgmin_solver_free(solver);
        return out;
    }
    double energy = 0.0;
    Eigen::VectorXd gradient(state.n);
    if (!state.oracle(x, energy, gradient)) {
        state.failed = true;
        rgmin_tensor_free(tensor);
        rgmin_solver_free(solver);
        return out;
    }
    ++state.calls;
    state.have = true;
    state.last_x = x;
    state.last_energy = energy;
    state.last_gradient = gradient;
    out.max_force = gpr::forceNorm(gradient, ConvergenceNormType::MAX_FORCE_ON_ATOM);
    for (int step = 0; step < max_steps && !state.failed; ++step) {
        if (out.max_force < tolerance) {
            out.converged = true;
            break;
        }
        const Eigen::VectorXd previous = x;
        rgmin_report_t outcome{};
        const rgmin_status_t status = rgmin_solver_step_fg(
            solver, minimizerValueGradient, &state, tensor, &outcome);
        if (status != RGMIN_SUCCESS) break;
        if (!(state.have && state.last_x.size() == state.n)) break;
        x = state.last_x;
        gradient = state.last_gradient;
        out.max_force =
            gpr::forceNorm(gradient, ConvergenceNormType::MAX_FORCE_ON_ATOM);
        if (x == previous && !(out.max_force < tolerance)) break;
    }
    out.position = x;
    out.converged = out.max_force < tolerance && x.allFinite();
    rgmin_tensor_free(tensor);
    rgmin_solver_free(solver);
    return out;
}

}  // namespace endpoint_detail

/// Relax the deposited endpoints once, walk downhill both ways from the
/// saddle with the same L-BFGS and the same force tolerance, and decide
/// whether those walks are the two relaxed minima.
template <typename Oracle>
EndpointConnectivityReport reportEndpointConnectivity(
    const Eigen::VectorXd& saddle, const Eigen::VectorXd& masses,
    double force_tolerance, const Eigen::VectorXd& reactant,
    const Eigen::VectorXd& product, const std::vector<int>& atomic_numbers,
    Oracle oracle, RelaxedEndpointCache* cache = nullptr,
    double hessian_step = defaultStencilStep())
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
        !std::isfinite(force_tolerance) || !(hessian_step > 0.0))
        return report;

    endpoint_detail::MinimizerState state;
    state.n = dof;
    state.oracle = [&](const Eigen::VectorXd& position, double& energy,
                       Eigen::VectorXd& gradient) {
        const auto sample = oracle(position);
        energy = sample.first;
        gradient = sample.second;
        return std::isfinite(energy) && gradient.size() == position.size() &&
               gradient.allFinite();
    };
    const auto gradient_at = [&](const Eigen::VectorXd& position,
                                 Eigen::VectorXd& gradient) {
        double energy = 0.0;
        if (!state.oracle(position, energy, gradient)) {
            state.failed = true;
            return false;
        }
        ++state.calls;
        return true;
    };

    const double reach =
        std::max((saddle - reactant).norm(), (saddle - product).norm());
    // The L-BFGS window is the vibrational dimension. Filling it and
    // then walking it again is what puts a quartic well under the force
    // tolerance; the force test stops the loop earlier.
    const int vibrational = std::max(1, static_cast<int>(dof) - 6);
    const int max_steps = 4 * vibrational;

    const bool cache_hit =
        cache != nullptr && cache->ready &&
        cache->tolerance == force_tolerance &&
        cache->atomic_numbers == atomic_numbers &&
        cache->deposited_reactant.size() == dof &&
        cache->deposited_product.size() == dof &&
        cache->deposited_reactant == reactant &&
        cache->deposited_product == product &&
        cache->relaxed_reactant.size() == dof &&
        cache->relaxed_product.size() == dof;

    Eigen::VectorXd relaxed_reactant;
    Eigen::VectorXd relaxed_product;
    if (cache_hit) {
        relaxed_reactant = cache->relaxed_reactant;
        relaxed_product = cache->relaxed_product;
        report.lambda_reactant = cache->lambda_reactant;
        report.lambda_product = cache->lambda_product;
    } else {
        // A deposited endpoint can already be under the force tolerance
        // and still have a negative mode (CH3O's reactant). The same
        // L-BFGS then stops on the force and never enters the basin the
        // saddle walk finds. Leave each resolved negative mode before
        // the match.
        const auto settle = [&](const Eigen::VectorXd& start) {
            endpoint_detail::RelaxedPoint point = endpoint_detail::relaxWithLbfgs(
                state, start, force_tolerance, max_steps, hessian_step,
                std::max(reach, hessian_step), vibrational);
            EndpointSpectrum spec;
            for (int pass = 0; pass < vibrational && point.converged &&
                               !state.failed;
                 ++pass) {
                spec = spectrumAt(point.position, masses, hessian_step,
                                  gradient_at);
                if (!spec.ok || !(spec.lowest < -spec.resolution) ||
                    !(spec.cartesian_lowest.norm() > 0.0))
                    break;
                const double alpha =
                    force_tolerance /
                    std::max(std::abs(spec.lowest), spec.resolution);
                const Eigen::VectorXd kick = alpha * spec.cartesian_lowest;
                double energy_plus = 0.0;
                double energy_minus = 0.0;
                Eigen::VectorXd gradient(dof);
                const Eigen::VectorXd plus = point.position + kick;
                const Eigen::VectorXd minus = point.position - kick;
                if (!state.oracle(plus, energy_plus, gradient) ||
                    !state.oracle(minus, energy_minus, gradient)) {
                    state.failed = true;
                    break;
                }
                state.calls += 2;
                const double sign = energy_plus < energy_minus ? 1.0 : -1.0;
                Eigen::VectorXd walked = point.position + sign * kick;
                double energy = energy_plus < energy_minus ? energy_plus
                                                           : energy_minus;
                const int push_cap = std::max(
                    1, static_cast<int>(std::ceil(
                           std::max(reach, kick.norm()) /
                           std::max(kick.norm(), hessian_step))));
                for (int pushed = 1; pushed < push_cap && !state.failed;
                     ++pushed) {
                    const Eigen::VectorXd trial = walked + sign * kick;
                    double trial_energy = 0.0;
                    if (!state.oracle(trial, trial_energy, gradient)) {
                        state.failed = true;
                        break;
                    }
                    ++state.calls;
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
                    std::max(reach, kick.norm()), vibrational);
            }
            if (point.converged && !state.failed && !spec.ok)
                spec = spectrumAt(point.position, masses, hessian_step,
                                  gradient_at);
            return std::pair{point, spec};
        };
        const auto reactant_settled = settle(reactant);
        const auto product_settled = settle(product);
        const auto& reactant_min = reactant_settled.first;
        const auto& product_min = product_settled.first;
        const auto& reactant_spectrum = reactant_settled.second;
        const auto& product_spectrum = product_settled.second;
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
        permutationAwareRmsd(relaxed_reactant, relaxed_product, atomic_numbers);
    const double half_separation =
        report.separation > 0.0 ? 0.5 * report.separation : 0.0;
    report.reactant_ball = endpointMatchBall(
        force_tolerance, report.lambda_reactant, half_separation);
    report.product_ball = endpointMatchBall(
        force_tolerance, report.lambda_product, half_separation);

    const auto saddle_spectrum =
        spectrumAt(saddle, masses, hessian_step, gradient_at);
    if (!saddle_spectrum.ok || !(saddle_spectrum.curvature < 0.0) ||
        state.failed) {
        report.calls = state.calls;
        return report;
    }
    double alpha = force_tolerance / std::abs(saddle_spectrum.curvature);
    Eigen::VectorXd kick = alpha * saddle_spectrum.cartesian;
    const double kick_rmsd =
        kick.norm() / std::sqrt(static_cast<double>(n_atoms));
    if (half_separation > 0.0 && kick_rmsd > half_separation)
        kick *= half_separation / kick_rmsd;

    const auto descend = [&](double sign, double tolerance, int steps) {
        const double alpha_scale =
            tolerance / std::max(force_tolerance, tolerance);
        const Eigen::VectorXd step = alpha_scale * kick;
        Eigen::VectorXd x = saddle + sign * step;
        double energy = 0.0;
        Eigen::VectorXd gradient(dof);
        if (!state.oracle(x, energy, gradient)) {
            state.failed = true;
            return endpoint_detail::RelaxedPoint{};
        }
        ++state.calls;
        // The kick sits on the tolerance contour. A force already under
        // the tolerance there has not left the ridge.
        int pushed = 0;
        while (!state.failed &&
               gpr::forceNorm(gradient,
                              ConvergenceNormType::MAX_FORCE_ON_ATOM) <
                   tolerance &&
               pushed < static_cast<int>(n_atoms)) {
            x += sign * step;
            if (!state.oracle(x, energy, gradient)) {
                state.failed = true;
                break;
            }
            ++state.calls;
            ++pushed;
            const double moved =
                permutationAwareRmsd(saddle, x, atomic_numbers);
            if (std::isfinite(moved) && half_separation > 0.0 &&
                moved > half_separation)
                break;
        }
        if (state.failed) return endpoint_detail::RelaxedPoint{};
        return endpoint_detail::relaxWithLbfgs(
            state, x, tolerance, steps,
            step.norm() > 0.0 ? step.norm() : hessian_step,
            std::max(reach, step.norm()), vibrational);
    };

    const auto forward = descend(1.0, force_tolerance, max_steps);
    const auto reverse = descend(-1.0, force_tolerance, max_steps);
    report.calls = state.calls;
    if (state.failed || !forward.position.allFinite() ||
        !reverse.position.allFinite() || forward.position.size() != dof ||
        reverse.position.size() != dof)
        return report;

    report.forward_force = forward.max_force;
    report.reverse_force = reverse.max_force;
    report.forward_reactant = permutationAwareRmsd(
        relaxed_reactant, forward.position, atomic_numbers);
    report.forward_product = permutationAwareRmsd(
        relaxed_product, forward.position, atomic_numbers);
    report.reverse_reactant = permutationAwareRmsd(
        relaxed_reactant, reverse.position, atomic_numbers);
    report.reverse_product = permutationAwareRmsd(
        relaxed_product, reverse.position, atomic_numbers);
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
    if (!forward.converged || !reverse.converged) {
        report.ambiguous = true;
        return report;
    }
    const auto matched = [&](const EndpointConnectivityReport& current) {
        const bool forward_reactant = insideEndpointBall(
            current.forward_reactant, current.forward_product,
            current.reactant_ball);
        const bool forward_product = insideEndpointBall(
            current.forward_product, current.forward_reactant,
            current.product_ball);
        const bool reverse_reactant = insideEndpointBall(
            current.reverse_reactant, current.reverse_product,
            current.reactant_ball);
        const bool reverse_product = insideEndpointBall(
            current.reverse_product, current.reverse_reactant,
            current.product_ball);
        const bool forward_one = forward_reactant != forward_product;
        const bool reverse_one = reverse_reactant != reverse_product;
        return forward_one && reverse_one &&
               forward_reactant != reverse_reactant;
    };
    report.connected = matched(report);
    if (report.connected) return report;

    // A walk outside both balls is not yet evidence of a third basin.
    // The harmonic ball is the residual of the resolved λ_min. Along a
    // softer or anharmonic direction the same max-atom tolerance can
    // stop a walk that still belongs to one of the endpoints. The
    // comparison force is the one at which the stiffest resolved
    // ball is no larger than the stencil that measured λ_min, and no
    // larger than half the endpoint separation.
    // Both walks and both endpoints are relaxed to it, then compared
    // again. A pass that does not reach the force keeps the rejection:
    // an unfinished tighter walk is not a connection.
    const double length =
        half_separation > 0.0 ? std::min(hessian_step, half_separation)
                              : hessian_step;
    // The softest resolved curvature would demand a force the flat
    // direction never meets (bicyclobutane: λ = 0.24 gives 0.001 eV/Å,
    // and the descent stalls above it). The stiffest resolved curvature
    // still puts its own harmonic ball at the stencil, and that force
    // is the one a repeated descent from the saddle can reach.
    double stiffer = 0.0;
    if (report.lambda_reactant > 0.0 && std::isfinite(report.lambda_reactant))
        stiffer = report.lambda_reactant;
    if (report.lambda_product > 0.0 && std::isfinite(report.lambda_product))
        stiffer = std::max(stiffer, report.lambda_product);
    // The ball is two residuals, and it is placed at half the stencil
    // so the geometries being compared sit inside the neighborhood the
    // Hessian was measured in, not on the edge of that step.
    const double tighter = stiffer * length / 4.0;
    if (!(tighter > 0.0) || !std::isfinite(tighter) ||
        !(tighter < force_tolerance))
        return report;

    // First continue from where the loose tolerance stopped. A shelf
    // whose force sits between the two tolerances finishes on that
    // call. A flat spot whose line search will not move is descended
    // again from the saddle, where the tighter force is applied from
    // the first step.
    const auto polish = [&](const Eigen::VectorXd& start) {
        return endpoint_detail::relaxWithLbfgs(
            state, start, tighter, 40 * vibrational, hessian_step,
            std::max(reach, hessian_step), vibrational);
    };
    auto forward_again = polish(forward.position);
    auto reverse_again = polish(reverse.position);
    auto reactant_again = polish(relaxed_reactant);
    auto product_again = polish(relaxed_product);
    if (!state.failed &&
        !(forward_again.converged && reverse_again.converged)) {
        forward_again = descend(1.0, tighter, 40 * vibrational);
        reverse_again = descend(-1.0, tighter, 40 * vibrational);
    }
    report.calls = state.calls;
    if (state.failed || !reactant_again.converged || !product_again.converged ||
        !forward_again.converged || !reverse_again.converged)
        return report;

    const auto reactant_spectrum =
        spectrumAt(reactant_again.position, masses, hessian_step, gradient_at);
    const auto product_spectrum =
        spectrumAt(product_again.position, masses, hessian_step, gradient_at);
    if (!reactant_spectrum.ok || !product_spectrum.ok || state.failed)
        return report;
    relaxed_reactant = reactant_again.position;
    relaxed_product = product_again.position;
    report.lambda_reactant = reactant_spectrum.lambda_min;
    report.lambda_product = product_spectrum.lambda_min;
    report.lowest_reactant = reactant_spectrum.lowest;
    report.lowest_product = product_spectrum.lowest;
    report.resolution_reactant = reactant_spectrum.resolution;
    report.resolution_product = product_spectrum.resolution;
    report.separation = permutationAwareRmsd(
        relaxed_reactant, relaxed_product, atomic_numbers);
    const double half =
        report.separation > 0.0 ? 0.5 * report.separation : 0.0;
    report.reactant_ball =
        endpointMatchBall(tighter, report.lambda_reactant, half);
    report.product_ball =
        endpointMatchBall(tighter, report.lambda_product, half);
    report.forward_force = forward_again.max_force;
    report.reverse_force = reverse_again.max_force;
    report.forward_reactant = permutationAwareRmsd(
        relaxed_reactant, forward_again.position, atomic_numbers);
    report.forward_product = permutationAwareRmsd(
        relaxed_product, forward_again.position, atomic_numbers);
    report.reverse_reactant = permutationAwareRmsd(
        relaxed_reactant, reverse_again.position, atomic_numbers);
    report.reverse_product = permutationAwareRmsd(
        relaxed_product, reverse_again.position, atomic_numbers);
    report.deposited_forward_reactant = permutationAwareRmsd(
        reactant, forward_again.position, atomic_numbers);
    report.deposited_forward_product = permutationAwareRmsd(
        product, forward_again.position, atomic_numbers);
    report.deposited_reverse_reactant = permutationAwareRmsd(
        reactant, reverse_again.position, atomic_numbers);
    report.deposited_reverse_product = permutationAwareRmsd(
        product, reverse_again.position, atomic_numbers);
    report.walk_separation = permutationAwareRmsd(
        forward_again.position, reverse_again.position, atomic_numbers);
    report.comparison_tolerance = tighter;
    report.connected = matched(report);
    if (cache != nullptr && cache->ready) {
        cache->relaxed_reactant = relaxed_reactant;
        cache->relaxed_product = relaxed_product;
        cache->lambda_reactant = report.lambda_reactant;
        cache->lambda_product = report.lambda_product;
    }
    return report;
}

#else

template <typename Oracle>
EndpointConnectivityReport reportEndpointConnectivity(
    const Eigen::VectorXd&, const Eigen::VectorXd&, double,
    const Eigen::VectorXd&, const Eigen::VectorXd&, const std::vector<int>&,
    Oracle, RelaxedEndpointCache* = nullptr, double = defaultStencilStep())
{
    return {};
}

#endif

}  // namespace gpr::optim

#endif  // GPR_OPTIMIZATION_ENDPOINT_CONNECTIVITY_H_
