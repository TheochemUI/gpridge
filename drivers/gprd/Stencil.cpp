// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <Eigen/QR>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <vector>

#include "drivers/gprd/Gprd.h"
#include "gpr/auxiliary/MinImage.h"

namespace gprd::driver {

namespace {

/// @brief Keep the moving atoms in what the verdict hands to the search.
///
/// The stencil displaces and differentiates the whole frame, and the search
/// moves only the moving atoms. The directions, the Hessian, the mode basis
/// and the refinement rows go into its coordinates. The published points and
/// gradients keep every atom.
void keepMovingCoordinates(const gpr::AtomsConfiguration& atoms,
                           StencilVerdict& verdict)
{
    const Eigen::Index count = atoms.is_frozen.size();
    std::vector<Eigen::Index> kept;
    for (Eigen::Index atom = 0; atom < count; ++atom)
        if (atoms.is_frozen(0, atom) == MOVING_ATOM)
            for (Eigen::Index axis = 0; axis < 3; ++axis)
                kept.push_back(3 * atom + axis);
    const Eigen::Index dof = 3 * count;
    const auto moving = static_cast<Eigen::Index>(kept.size());
    if (moving == dof || moving == 0) return;
    for (Eigen::VectorXd* direction: {&verdict.kick, &verdict.weak_direction})
        if (direction->size() == dof) *direction = (*direction)(kept).eval();
    if (verdict.cartesian_hessian.rows() == dof)
        verdict.cartesian_hessian =
            verdict.cartesian_hessian(kept, kept).eval();
    if (verdict.mass_weighted_basis.rows() == dof)
        verdict.mass_weighted_basis =
            verdict.mass_weighted_basis(kept, Eigen::all).eval();
    sliceFullAtomSeedToMovingColumns(verdict.refinement_rows, atoms, moving);
}

}  // namespace

WeakPairProbe probeWeakPair(const CliArgs& cli, atmd::AtomicDimer& dimer,
                            const std::array<double, 9>& cell,
                            pot::PotentialWrapper& potential,
                            const Eigen::VectorXd& weak_direction)
{
    WeakPairProbe out;
    const auto& atoms = dimer.atoms_config;
    gpr::Coord positions;
    aux::ProblemSetUp setup;
    setup.updateConf(dimer.getFinalCoordOfMidPoint().transpose(), atoms,
                     positions);
    const gpr::Coord& orientation = dimer.getFinalOrientation();
    if (orientation.rows() < 1 || orientation.cols() != positions.cols())
        return out;
    (void)cell;
    const auto calls_before = dimer.getTotalForceCalls();
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        if (!dimer.measureCurvatureProbes(points.transpose(), potential,
                                          out.rows))
            return Eigen::MatrixXd{};
        return Eigen::MatrixXd(out.rows.G);
    };
    out.ritz = gpr::optim::probePairRitz(
        positions.row(0).transpose(), atoms.atomic_masses,
        orientation.row(0).transpose(), weak_direction, cli.oracle_stencil_step,
        gradients);
    out.calls = static_cast<int>(dimer.getTotalForceCalls() - calls_before);
    return out;
}

bool publishDimerOracleStencil(const CliArgs& cli,
                               const gpr::neb::CartesianOracleStencil& stencil,
                               const std::vector<int>& numbers,
                               const std::array<double, 9>& cell, int calls,
                               const StencilVerdict* verdict)
{
    if (verdict != nullptr && verdict->index_evaluated &&
        shouldReportProcessStatus())
        std::cout << "Cartesian saddle certificate: first_order="
                  << verdict->certified
                  << " higher_order=" << verdict->higher_order
                  << " negative_upper=" << verdict->negative_upper
                  << " positive_lower=" << verdict->weak_lower_bound
                  << " negative_pair_upper=" << verdict->negative_pair_upper
                  << '\n';
    int written = 1;
    if (shouldReportProcessStatus()) {
        try {
            gpr::neb::CartesianStencilRefinement refinement;
            const gpr::neb::CartesianStencilRefinement* recorded = nullptr;
            if (verdict != nullptr && verdict->refinement_points.cols() > 0 &&
                verdict->refinement_gradients.rows() ==
                    verdict->refinement_points.cols()) {
                refinement.positions = verdict->refinement_points.transpose();
                refinement.gradients = verdict->refinement_gradients;
                refinement.negative_upper = verdict->negative_upper;
                refinement.positive_lower = verdict->weak_lower_bound;
                refinement.negative_pair_upper = verdict->negative_pair_upper;
                refinement.first_order = verdict->certified;
                refinement.higher_order = verdict->higher_order;
                recorded = &refinement;
            }
            gpr::neb::writeCartesianOracleStencil(
                gpr::neb::oracleStencilDestination(cli.oracle_stencil_output,
                                                   cli.pos_file),
                stencil, numbers, cell, calls, recorded);
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            written = 0;
        }
        std::cout << "Cartesian validation stencil: calls=" << calls
                  << " wall_s=" << std::setprecision(17) << stencil.wall_seconds
                  << " complete=" << stencil.complete() << '\n';
    }
#ifdef GPR_HAVE_MPI
    int mpi_active = 0;
    MPI_Initialized(&mpi_active);
    if (mpi_active) MPI_Bcast(&written, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    return written != 0;
}

bool fullRawRefinementCandidate(const atmd::AtomicDimer& dimer,
                                const gpr::Observation& raw)
{
    const auto& atoms = dimer.atoms_config;
    const Eigen::Index dimension = atoms.positions.cols();
    if (!dimer.lastRefinementReachedIndexOne() || dimension == 0 ||
        dimension % 3 != 0 || atoms.positions.rows() != 1 ||
        !atoms.positions.allFinite() || raw.R.rows() != 1 ||
        raw.R.cols() != dimension || !raw.R.allFinite() || raw.E.rows() != 1 ||
        raw.E.cols() != 1 || !raw.E.allFinite() || raw.G.rows() != 1 ||
        raw.G.cols() != dimension || !raw.G.allFinite() ||
        atoms.is_frozen.rows() != 1 ||
        atoms.is_frozen.cols() != dimension / 3 ||
        (atoms.is_frozen.array() != MOVING_ATOM).any() ||
        atoms.atomicNrs.size() != dimension / 3 ||
        atoms.atomic_masses.size() != dimension / 3 ||
        !atoms.atomic_masses.allFinite() ||
        (atoms.atomic_masses.array() <= 0.0).any())
        return false;
    gpr::Coord expanded;
    aux::ProblemSetUp setup;
    setup.updateConf(raw.R, atoms, expanded);
    if (expanded.rows() != 1 || expanded.cols() != dimension ||
        !(expanded.array() == raw.R.array()).all())
        return false;
    const auto zero = dimer.getEnergyZeroLevel();
    if (zero.rows() != 1 || zero.cols() != 1 || !zero.allFinite()) return false;
    const double relative_energy = raw.E(0, 0) - zero(0, 0);
    return std::isfinite(relative_energy) &&
           std::isfinite(relative_energy + zero(0, 0)) &&
           relative_energy + zero(0, 0) == raw.E(0, 0) &&
           dimer.convergenceForceNorm(raw.R.row(0), raw.G.row(0)) <
               dimer.getConvergenceForce();
}

/// Symmetric secant update (Murtagh-Sargent and Powell-symmetric-Broyden,
/// weighted by the angle between the residual and the step) of a Cartesian
/// Hessian from a measured displacement ~s~ and gradient change ~y~.
void bofillUpdate(Eigen::MatrixXd& matrix, const Eigen::VectorXd& s,
                  const Eigen::VectorXd& y)
{
    (void)gpr::optim::SecantHessian::update(
        matrix, gpr::optim::SecantHessianMethod::Bofill, s, y);
}

SurrogateIndexProbe probeSurrogateIndex(const CliArgs& cli,
                                        atmd::AtomicDimer& dimer,
                                        const std::array<double, 9>& cell,
                                        pot::PotentialWrapper& potential)
{
    SurrogateIndexProbe out;
    const auto& atoms = dimer.atoms_config;
    gpr::Coord positions;
    aux::ProblemSetUp setup;
    setup.updateConf(dimer.getFinalCoordOfMidPoint().transpose(), atoms,
                     positions);
    const Eigen::VectorXd center = positions.row(0).transpose();
    const Eigen::Index dof = center.size();
    const Eigen::VectorXd& masses = atoms.atomic_masses;
    const gpr::Coord& orientation = dimer.getFinalOrientation();
    if (dof < 6 || masses.size() * 3 != dof || orientation.rows() < 1 ||
        orientation.cols() != dof) {
        out.declined = "no midpoint orientation to pair with";
        return out;
    }
    Eigen::VectorXd root(dof);
    for (Eigen::Index k = 0; k < dof; ++k)
        root(k) = std::sqrt(masses(k / 3));
    // Candidate soft directions beside the dimer's mode: the turn of the
    // smaller side of every acyclic covalent bond, the generic soft modes
    // of a molecule, then the surrogate's second mode. The surrogate has
    // no data along a spectator torsion and ranks it high; the chemical
    // bond graph names it outright. (The Gabriel graph the charts use
    // joins non-bonded neighbours too and puts every bond on a cycle.)
    std::vector<Eigen::VectorXd> candidates;
    candidates.push_back(orientation.row(0).transpose());
    if (cli.secant_seed_curvature) {
        // A secant that resolves no negative mode adds no candidate; the
        // dimer's own direction is already the first one.
        std::optional<Eigen::VectorXd> seeded =
            gpr::optim::secantResolvedNegativeMode(dimer.secantHessian());
        if (seeded && seeded->size() == dof) {
            if (seeded->dot(candidates.front()) < 0.0) *seeded *= -1.0;
            candidates.insert(candidates.begin() + 1, std::move(*seeded));
        }
    }
    std::vector<int> numbers(atoms.atomicNrs.data(),
                             atoms.atomicNrs.data() + atoms.atomicNrs.size());
    std::vector<std::pair<int, int>> bonds;
    if (static_cast<Eigen::Index>(numbers.size()) * 3 == dof) {
        try {
            bonds = gpr::geometry::covalentBondGraph(center, numbers, cell);
        } catch (const std::exception&) {
        }
    }
    const auto rotations =
        gpr::optim::fragmentRotationDirections(center, bonds);
    for (Eigen::Index j = 0; j < rotations.directions.cols(); ++j)
        candidates.push_back(rotations.directions.col(j));
    out.turning_bonds = static_cast<int>(rotations.directions.cols());
    Eigen::MatrixXd hessian = dimer.gpMeanHessianAtMidpoint();
    if (hessian.rows() == dof && hessian.cols() == dof) {
        const auto proposal = gpr::optim::analyzeStencilIndex(
            hessian, center, masses, nullptr, false,
            gpr::geometry::cellIsMicLattice(atoms.cell));
        if (proposal.valid && proposal.modes.cols() > 1) {
            const Eigen::VectorXd direction =
                proposal.modes.col(1).cwiseQuotient(root);
            if (direction.allFinite() && direction.norm() > 0.0)
                candidates.push_back(direction.normalized());
        }
    } else {
        hessian.resize(0, 0);
    }
    if (cli.secant_seed_curvature && hessian.rows() == dof &&
        hessian.cols() == dof && dimer.secantHessian().available()) {
        const Eigen::MatrixXd unseeded_hessian = hessian;
        const auto seed_status = gpr::optim::seedHessianFromSecant(
            hessian, dimer.secantHessian(), Eigen::MatrixXd::Ones(dof, dof),
            gpr::optim::SecantSeedSupport::MeasuredSteps);
        if (seed_status != gpr::optim::SecantSeedStatus::Seeded) {
            hessian = unseeded_hessian;
            std::cout << "[secant-seed] surrogate-index probe keeps the "
                         "unseeded Hessian: "
                      << gpr::optim::secantSeedStatusName(seed_status) << "\n";
        }
    }
    if (candidates.size() < 2) {
        out.declined = "no turning bond and no surrogate mode to probe";
        return out;
    }
    Eigen::MatrixXd span(dof, static_cast<Eigen::Index>(candidates.size()));
    for (std::size_t j = 0; j < candidates.size(); ++j)
        span.col(static_cast<Eigen::Index>(j)) = candidates[j];
    out.proposed = true;
    out.directions = static_cast<int>(candidates.size()) - 1;
    const auto calls_before = dimer.getTotalForceCalls();
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        if (!dimer.measureCurvatureProbes(points.transpose(), potential,
                                          out.rows))
            return Eigen::MatrixXd{};
        return Eigen::MatrixXd(out.rows.G);
    };
    const auto probe = gpr::optim::probeSubspaceRitz(
        center, masses, span, cli.oracle_stencil_step, gradients);
    out.calls = static_cast<int>(dimer.getTotalForceCalls() - calls_before);
    if (!probe.measured || probe.values.size() < 2) {
        out.proposed = false;
        out.declined = "subspace probe not measured";
        return out;
    }
    out.lower = probe.values(0);
    out.upper = probe.values(1);
    out.tolerance = probe.asymmetry;
    if (!(probe.values(1) < -out.tolerance)) return out;
    out.proven = true;
    if (hessian.size() == 0) return out;
    // Every measured Hessian action corrects the surrogate along the
    // direction it displaced; the refinement starts from that model.
    for (Eigen::Index j = 0; j + 1 < probe.points.cols(); j += 2) {
        const Eigen::VectorXd s = probe.points.col(j) - probe.points.col(j + 1);
        const Eigen::VectorXd y =
            (probe.gradients.row(j) - probe.gradients.row(j + 1)).transpose();
        if (s.allFinite() && y.allFinite()) bofillUpdate(hessian, s, y);
    }
    out.cartesian_hessian = hessian;
    // The stencil's criterion for a soft second mode: the force the model
    // makes over one translation limit along it stays inside the
    // convergence threshold, in the configured norm.
    Eigen::VectorXd along = probe.directions.col(1);
    if (along.norm() > 0.0) {
        along *= dimer.getMaxStepLength() / along.norm();
        const Eigen::RowVectorXd response = (hessian * along).transpose();
        out.soft = dimer.convergenceForceNorm(center.transpose(), response) <=
                   dimer.getConvergenceForce();
    }
    return out;
}

bool measureDimerOracleStencil(const CliArgs& cli,
                               const atmd::AtomicDimer& dimer,
                               const std::array<double, 9>& cell,
                               pot::PotentialWrapper& potential,
                               StencilVerdict* verdict,
                               const gpr::Observation* raw_candidate,
                               bool publish)
{
    // Calls of the stencil alone: the validation reuses exactly these rows.
    const auto& atoms = dimer.atoms_config;
    gpr::Coord positions;
    aux::ProblemSetUp setup;
    if (raw_candidate != nullptr)
        setup.updateConf(raw_candidate->R, atoms, positions);
    else
        setup.updateConf(dimer.getFinalCoordOfMidPoint().transpose(), atoms,
                         positions);
    std::vector<int> numbers(atoms.atomicNrs.data(),
                             atoms.atomicNrs.data() + atoms.atomicNrs.size());
    int local_calls = 0;
    const auto handed = gpr::neb::readForceStopHandoff(
        cli.gp_seed_archive, positions.row(0).transpose());
    const auto oracle = [&](const Eigen::VectorXd& point) {
        if (handed && handed->positions.cols() > 0 &&
            handed->gradients.rows() == handed->positions.cols()) {
            const Eigen::Index nearest =
                gpr::optim::forceStopHeldColumn(handed->positions, point);
            if (nearest >= 0) {
                const double energy =
                    nearest < static_cast<Eigen::Index>(handed->energies.size())
                        ? handed->energies[static_cast<std::size_t>(nearest)]
                        : 0.0;
                return std::pair<double, Eigen::VectorXd>{
                    energy, handed->gradients.row(nearest).transpose()};
            }
        }
        double energy = 0.0;
        Eigen::VectorXd forces(point.size());
        // evaluateOwnedOraclePositions swallows this callback's exceptions,
        // so a throw here never reaches the search and splits the later
        // allreduce. A non-finite row only stops this rank's new calls.
        if (dimer.wallClockLimitReached())
            return std::pair<double, Eigen::VectorXd>{
                std::numeric_limits<double>::quiet_NaN(), Eigen::VectorXd{}};
        ++local_calls;
        potential.force(numbers.size(), point.data(), numbers.data(),
                        forces.data(), &energy, nullptr, cell.data());
        return std::pair<double, Eigen::VectorXd>{energy, -forces};
    };
    gpr::neb::NEBBatchOracle batch_oracle;
    if (potential.hasForceBatch()) {
        batch_oracle = [&](const std::vector<Eigen::VectorXd>& batch_points)
            -> std::vector<std::pair<double, Eigen::VectorXd>> {
            const std::size_t count = batch_points.size();
            std::vector<std::pair<double, Eigen::VectorXd>> out(
                count,
                {std::numeric_limits<double>::quiet_NaN(), Eigen::VectorXd{}});
            if (count == 0) return out;
            const auto dof_size = static_cast<Eigen::Index>(numbers.size() * 3);
            std::vector<std::size_t> missing;
            missing.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                const Eigen::VectorXd& point = batch_points[i];
                if (point.size() != dof_size || !point.allFinite()) continue;
                if (handed && handed->positions.cols() > 0 &&
                    handed->gradients.rows() == handed->positions.cols()) {
                    const Eigen::Index nearest =
                        gpr::optim::forceStopHeldColumn(handed->positions,
                                                        point);
                    if (nearest >= 0) {
                        const double energy =
                            nearest < static_cast<Eigen::Index>(
                                          handed->energies.size())
                                ? handed->energies[static_cast<std::size_t>(
                                      nearest)]
                                : 0.0;
                        out[i] = {energy,
                                  handed->gradients.row(nearest).transpose()};
                        continue;
                    }
                }
                missing.push_back(i);
            }
            if (missing.empty() || dimer.wallClockLimitReached()) return out;
            if (missing.size() == 1) {
                const std::size_t idx = missing.front();
                double energy = 0.0;
                Eigen::VectorXd forces(dof_size);
                ++local_calls;
                potential.force(numbers.size(), batch_points[idx].data(),
                                numbers.data(), forces.data(), &energy, nullptr,
                                cell.data());
                out[idx] = {energy, -forces};
                return out;
            }
            const std::size_t B = missing.size();
            const auto stride = static_cast<std::size_t>(dof_size);
            std::vector<double> R(B * stride);
            std::vector<double> F(B * stride, 0.0);
            std::vector<double> U(B, 0.0);
            for (std::size_t k = 0; k < B; ++k) {
                std::copy_n(batch_points[missing[k]].data(), stride,
                            R.data() + k * stride);
            }
            local_calls += static_cast<int>(B);
            potential.forceBatch(static_cast<long>(numbers.size()), B, R.data(),
                                 numbers.data(), F.data(), U.data(),
                                 cell.data());
            for (std::size_t k = 0; k < B; ++k) {
                out[missing[k]] = {U[k], -Eigen::Map<const Eigen::VectorXd>(
                                             F.data() + k * stride, dof_size)};
            }
            return out;
        };
    }
    const gpr::neb::NEBBatchOracle* batch_ptr =
        batch_oracle ? &batch_oracle : nullptr;
    // full measures every coordinate. vibrational keeps the complement of
    // rigid motion, and a lone atom is measured in every coordinate either way.
    // lanczos certifies the saddle index matrix-free with rgsaddle
    // block-Lanczos.
    gpr::optim::VibrationalStencil stencil_mode =
        gpr::optim::VibrationalStencil::Full;
    if (!gpr::optim::parseVibrationalStencil(cli.vibrational_stencil,
                                             stencil_mode))
        throw std::invalid_argument(
            "--vibrational-stencil requires full, vibrational, or lanczos");
    const Eigen::VectorXd stencil_center = positions.row(0).transpose();
    gpr::neb::CartesianOracleStencil stencil;
    int stencil_local_calls = 0;
    if (stencil_mode == gpr::optim::VibrationalStencil::Lanczos) {
        const auto t0 = std::chrono::steady_clock::now();
        const Eigen::VectorXd x =
            gpr::neb::detail::broadcastRootVector(stencil_center);
        const Eigen::Index dof = x.size();
        const Eigen::Index n_atoms = dof / 3;
        Eigen::VectorXd masses = Eigen::VectorXd::Ones(n_atoms);
        if (atoms.atomic_masses.size() == n_atoms) masses = atoms.atomic_masses;
        const bool any_frozen = atoms.is_frozen.size() == n_atoms &&
                                (atoms.is_frozen.array() != MOVING_ATOM).any();
        Eigen::VectorXi frozen_flags;
        if (any_frozen) {
            frozen_flags.resize(n_atoms);
            for (Eigen::Index i = 0; i < n_atoms; ++i)
                frozen_flags(i) = atoms.is_frozen(0, i) != MOVING_ATOM ? 1 : 0;
        }
        const bool anchored = any_frozen || n_atoms == 1;
        const bool periodic = gpr::geometry::cellIsMicLattice(atoms.cell);

        bool reuse = false;
        double center_energy = 0.0;
        Eigen::VectorXd center_grad;
        if (raw_candidate != nullptr && raw_candidate->R.rows() >= 1 &&
            raw_candidate->R.cols() == dof && raw_candidate->G.rows() >= 1 &&
            raw_candidate->G.cols() == dof && raw_candidate->E.rows() >= 1 &&
            raw_candidate->E.cols() >= 1 &&
            raw_candidate->R.row(0).allFinite() &&
            raw_candidate->G.row(0).allFinite() &&
            std::isfinite(raw_candidate->E(0, 0)) &&
            (raw_candidate->R.row(0).transpose().array() == x.array()).all()) {
            reuse = true;
            center_energy = raw_candidate->E(0, 0);
            center_grad = raw_candidate->G.row(0).transpose();
        } else if (raw_candidate == nullptr && !any_frozen) {
            const Eigen::VectorXd mid_pos = dimer.getFinalCoordOfMidPoint();
            const Eigen::VectorXd mid_grad = dimer.getFinalGradientAtMidPoint();
            const auto zero = dimer.getEnergyZeroLevel();
            if (mid_pos.size() == dof && mid_grad.size() == dof &&
                mid_pos.allFinite() && mid_grad.allFinite() &&
                (mid_pos.array() == x.array()).all() && zero.rows() == 1 &&
                zero.cols() == 1 && zero.allFinite() &&
                std::isfinite(dimer.getFinalEnergy())) {
                reuse = true;
                center_energy = dimer.getFinalEnergy() + zero(0, 0);
                center_grad = mid_grad;
            }
        }
        {
            Eigen::VectorXd flag(1);
            flag(0) = reuse ? 1.0 : 0.0;
            reuse = gpr::neb::detail::broadcastRootVector(flag)(0) == 1.0;
            if (reuse) {
                center_grad =
                    gpr::neb::detail::broadcastRootVector(center_grad);
                Eigen::VectorXd evec(1);
                evec(0) = center_energy;
                center_energy = gpr::neb::detail::broadcastRootVector(evec)(0);
            }
        }

        Eigen::VectorXd mode_hint;
        const gpr::Coord& orient = dimer.getFinalOrientation();
        if (orient.rows() >= 1 && orient.row(0).allFinite() &&
            orient.row(0).norm() > 0.0) {
            if (orient.cols() == dof) {
                mode_hint = orient.row(0).transpose().normalized();
            } else if (any_frozen && atoms.is_frozen.size() == n_atoms) {
                std::vector<Eigen::Index> moving_idx;
                for (Eigen::Index atom = 0; atom < n_atoms; ++atom)
                    if (atoms.is_frozen(0, atom) == MOVING_ATOM)
                        for (Eigen::Index axis = 0; axis < 3; ++axis)
                            moving_idx.push_back(3 * atom + axis);
                if (static_cast<Eigen::Index>(moving_idx.size()) ==
                    orient.cols()) {
                    mode_hint = Eigen::VectorXd::Zero(dof);
                    for (Eigen::Index k = 0; k < orient.cols(); ++k)
                        mode_hint(moving_idx[static_cast<std::size_t>(k)]) =
                            orient(0, k);
                    if (mode_hint.norm() > 0.0) mode_hint.normalize();
                }
            }
        }
        if (mode_hint.size() == dof)
            mode_hint = gpr::neb::detail::broadcastRootVector(mode_hint);
        const Eigen::VectorXd* hint_ptr = mode_hint.size() == dof &&
                                                  mode_hint.allFinite() &&
                                                  mode_hint.norm() > 0.0
                                              ? &mode_hint
                                              : nullptr;

        std::vector<Eigen::VectorXd> rec_pos;
        std::vector<Eigen::VectorXd> rec_grad;
        std::vector<double> rec_energy;
        if (reuse) {
            rec_pos.push_back(x);
            rec_grad.push_back(center_grad);
            rec_energy.push_back(center_energy);
        }
        const auto force_fn = [&](const Eigen::VectorXd& point) {
            const Eigen::VectorXd p =
                gpr::neb::detail::broadcastRootVector(point);
            const auto observed =
                gpr::neb::detail::evaluateOwnedOraclePositions(
                    p, oracle, batch_ptr, cli.oracle_batch_chunk);
            if (!observed.complete(1)) return Eigen::VectorXd{};
            Eigen::VectorXd g = observed.gradient.row(0).transpose();
            rec_pos.push_back(p);
            rec_grad.push_back(g);
            rec_energy.push_back(observed.energy.front());
            return g;
        };
        const gpr::neb::detail::LanczosForceBatchFn force_batch_fn =
            [&](const Eigen::MatrixXd& points) -> Eigen::MatrixXd {
            const Eigen::MatrixXd P =
                gpr::neb::detail::broadcastRootArray(points);
            const auto observed =
                gpr::neb::detail::evaluateOwnedOraclePositions(
                    P, oracle, batch_ptr, cli.oracle_batch_chunk);
            if (!observed.complete(P.cols())) return {};
            for (Eigen::Index k = 0; k < P.cols(); ++k) {
                rec_pos.push_back(P.col(k));
                rec_grad.push_back(observed.gradient.row(k).transpose());
                rec_energy.push_back(
                    observed.energy[static_cast<std::size_t>(k)]);
            }
            return observed.gradient;
        };
        gpr::neb::NEBHvpOracle hvp_fn;
        if (potential.hasHvp()) {
            hvp_fn = [&](const Eigen::VectorXd& point,
                         const Eigen::VectorXd& dir) {
                const Eigen::VectorXd p =
                    gpr::neb::detail::broadcastRootVector(point);
                const Eigen::VectorXd d =
                    gpr::neb::detail::broadcastRootVector(dir);
                int rank = 0;
#ifdef GPR_HAVE_MPI
                int mpi_up = 0;
                MPI_Initialized(&mpi_up);
                if (mpi_up) {
                    int mpi_down = 0;
                    MPI_Finalized(&mpi_down);
                    if (!mpi_down) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
                }
#endif
                Eigen::VectorXd local_hv;
                if (rank == 0 && !dimer.wallClockLimitReached()) {
                    try {
                        ++local_calls;
                        local_hv = Eigen::VectorXd::Constant(
                            p.size(), std::numeric_limits<double>::quiet_NaN());
                        potential.hvp(static_cast<long>(numbers.size()),
                                      p.data(), numbers.data(), d.data(),
                                      local_hv.data(), cell.data());
                        if (!local_hv.allFinite()) local_hv.resize(0);
                    } catch (...) {
                        local_hv.resize(0);
                    }
                }
                return gpr::neb::detail::broadcastRootVector(local_hv);
            };
        }
        const auto lanczos = gpr::neb::detail::measureLanczosIndex(
            x, masses, cli.oracle_stencil_step, cli.oracle_stencil_step,
            force_fn, reuse ? &center_grad : nullptr,
            any_frozen ? &frozen_flags : nullptr, hint_ptr, nullptr, periodic,
            anchored, hvp_fn ? &hvp_fn : nullptr, &force_batch_fn);
        stencil_local_calls = local_calls;

        stencil.displacement = cli.oracle_stencil_step;
        stencil.center_reused = reuse;
        stencil.wall_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
        const Eigen::Index npts = static_cast<Eigen::Index>(rec_pos.size());
        if (npts > 0) {
            stencil.positions.resize(dof, npts);
            stencil.observations.gradient.resize(npts, dof);
            stencil.observations.energy = rec_energy;
            stencil.observations.valid.assign(
                static_cast<std::size_t>(npts),
                lanczos.measurement.measured ? char{1} : char{0});
            for (Eigen::Index k = 0; k < npts; ++k) {
                stencil.positions.col(k) = rec_pos[static_cast<std::size_t>(k)];
                stencil.observations.gradient.row(k) =
                    rec_grad[static_cast<std::size_t>(k)].transpose();
            }
        }
        if (verdict != nullptr && lanczos.measurement.measured) {
            const auto& m = lanczos.measurement;
            verdict->index_evaluated = true;
            verdict->certified = m.pass;
            verdict->higher_order = m.negative > 1;
            verdict->resolution = m.resolution;
            if (m.curvatures.size() >= 1)
                verdict->negative_upper = m.curvatures(0) + m.resolution;
            if (m.curvatures.size() >= 2) {
                verdict->negative_pair_upper = m.curvatures(1) + m.resolution;
                verdict->weak_lower_bound = m.curvatures(1) - m.resolution;
            }
            const Eigen::VectorXd root = gpr::optim::cartesianMassRoots(masses);
            const Eigen::Index k_modes = std::min<Eigen::Index>(
                m.curvatures.size(), lanczos.modes.cols());
            if (k_modes > 0 && lanczos.modes.rows() == dof) {
                const Eigen::MatrixXd mw_raw =
                    root.asDiagonal() * lanczos.modes.leftCols(k_modes);
                Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(dof, k_modes);
                if (mw_raw.allFinite()) {
                    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(mw_raw);
                    Q = qr.householderQ() *
                        Eigen::MatrixXd::Identity(dof, k_modes);
                    // Preserve column signs matching the Lanczos Ritz modes.
                    for (Eigen::Index c = 0; c < k_modes; ++c)
                        if (Q.col(c).dot(mw_raw.col(c)) < 0.0)
                            Q.col(c) = -Q.col(c);
                }
                verdict->mass_weighted_basis = Q;

                // Build a symmetric Cartesian Ritz Hessian: exact Lanczos
                // eigenvalues on the measured subspace and a positive ridge on
                // the unmeasured vibrational complement (zero on rigid/frozen).
                const Eigen::MatrixXd vib_dirs =
                    gpr::optim::vibrationalStencilDirections(
                        x, masses, periodic, anchored,
                        any_frozen ? &frozen_flags : nullptr);
                Eigen::MatrixXd B;
                if (vib_dirs.rows() == dof && vib_dirs.cols() > 0 &&
                    vib_dirs.allFinite()) {
                    if (vib_dirs.cols() == dof && vib_dirs.isIdentity(0.0)) {
                        B = Eigen::MatrixXd::Identity(dof, dof);
                    } else if (gpr::optim::directionsAreCoordinateAxes(
                                   vib_dirs)) {
                        B = vib_dirs;
                    } else {
                        const Eigen::MatrixXd weighted =
                            root.asDiagonal() * vib_dirs;
                        const Eigen::HouseholderQR<Eigen::MatrixXd> bqr(
                            weighted);
                        B = bqr.householderQ() *
                            Eigen::MatrixXd::Identity(dof, vib_dirs.cols());
                    }
                }
                const double lam_perp = std::max(
                    {1.0, m.curvatures.head(k_modes).cwiseAbs().maxCoeff(),
                     m.curvatures(k_modes - 1) + 1.0});
                Eigen::MatrixXd H_mw =
                    Q * m.curvatures.head(k_modes).asDiagonal() * Q.transpose();
                if (B.rows() == dof && B.cols() > 0) {
                    const Eigen::MatrixXd P_perp =
                        B * B.transpose() - Q * Q.transpose();
                    H_mw += lam_perp * P_perp;
                }
                const Eigen::MatrixXd H_cart =
                    root.asDiagonal() * H_mw * root.asDiagonal();
                verdict->cartesian_hessian =
                    0.5 * (H_cart + H_cart.transpose());
            }
            if (verdict->higher_order) {
                if (m.step.size() == dof && m.step.allFinite() &&
                    m.step.norm() > 0.0) {
                    verdict->kick = m.step.normalized();
                } else if (k_modes > 1) {
                    verdict->kick = lanczos.modes.col(1).normalized();
                }
                if (k_modes > 1 && verdict->cartesian_hessian.rows() == dof) {
                    Eigen::VectorXd along = lanczos.modes.col(1);
                    if (along.allFinite() && along.norm() > 0.0) {
                        along *= dimer.getMaxStepLength() / along.norm();
                        const Eigen::RowVectorXd response =
                            (verdict->cartesian_hessian * along).transpose();
                        verdict->soft_higher_order =
                            dimer.convergenceForceNorm(x.transpose(),
                                                       response) <=
                            dimer.getConvergenceForce();
                    }
                }
            }
            if (npts > 0) {
                verdict->refinement_points = stencil.positions;
                verdict->refinement_gradients = stencil.observations.gradient;
                verdict->refinement_rows.R = stencil.positions.transpose();
                verdict->refinement_rows.G = stencil.observations.gradient;
                verdict->refinement_rows.E.resize(npts, 1);
                for (Eigen::Index k = 0; k < npts; ++k)
                    verdict->refinement_rows.E(k, 0) =
                        stencil.observations
                            .energy[static_cast<std::size_t>(k)];
            }
            keepMovingCoordinates(atoms, *verdict);
        }
    } else {
        const Eigen::MatrixXd directions = gpr::neb::oracleStencilDirections(
            stencil_center, &atoms, stencil_mode);
        if (raw_candidate != nullptr) {
            const gpr::neb::CartesianOracleCenter measured{
                raw_candidate->R.row(0).transpose(), raw_candidate->E(0, 0),
                raw_candidate->G.row(0).transpose()};
            stencil = gpr::neb::evaluateCartesianOracleStencil(
                positions.row(0).transpose(), cli.oracle_stencil_step,
                directions, oracle, measured, batch_ptr,
                cli.oracle_batch_chunk);
        } else {
            stencil = gpr::neb::evaluateCartesianOracleStencil(
                positions.row(0).transpose(), cli.oracle_stencil_step,
                directions, oracle, batch_ptr, cli.oracle_batch_chunk);
        }
        stencil_local_calls = local_calls;
        const Eigen::MatrixXd columns =
            verdict != nullptr &&
                    atoms.atomic_masses.size() * 3 == positions.cols()
                ? gpr::neb::stencilHessianColumns(stencil)
                : Eigen::MatrixXd();
        if (columns.rows() == positions.cols()) {
            const Eigen::Index dof = positions.cols();
            const Eigen::VectorXd center = positions.row(0).transpose();
            const double h = cli.oracle_stencil_step;
            const Eigen::VectorXd& masses = atoms.atomic_masses;
            // Frozen atoms hold the geometry and have no mode of their own,
            // whatever the stencil displaced.
            const bool anchored =
                (atoms.is_frozen.array() != MOVING_ATOM).any();
            const Eigen::MatrixXd moving =
                anchored ? gpr::neb::oracleStencilDirections(
                               center, &atoms,
                               gpr::optim::VibrationalStencil::Vibrational)
                         : stencil.directions;
            const auto index = gpr::optim::analyzeStencilIndex(
                columns, center, masses, &moving, anchored,
                gpr::geometry::cellIsMicLattice(atoms.cell));
            verdict->resolution = index.resolution;
            const auto gradients = [&](const Eigen::MatrixXd& points) {
                const auto state =
                    gpr::neb::detail::evaluateOwnedOraclePositions(points,
                                                                   oracle);
                gpr::Observation& rows = verdict->refinement_rows;
                const Eigen::Index offset = rows.R.rows();
                rows.R.conservativeResize(offset + points.cols(),
                                          points.rows());
                rows.R.bottomRows(points.cols()) = points.transpose();
                rows.E.conservativeResize(offset + points.cols(), 1);
                for (Eigen::Index i = 0; i < points.cols(); ++i)
                    rows.E(offset + i, 0) =
                        state.energy[static_cast<std::size_t>(i)];
                rows.G.conservativeResize(offset + points.cols(),
                                          points.rows());
                rows.G.bottomRows(points.cols()) = state.gradient;
                for (char valid: state.valid)
                    if (!valid)
                        return Eigen::MatrixXd(Eigen::MatrixXd::Constant(
                            1, 1, std::numeric_limits<double>::quiet_NaN()));
                return Eigen::MatrixXd(state.gradient);
            };
            const auto certificate = gpr::optim::certifyAdaptiveStencilIndex(
                index, center, masses, h, gradients, cli.oracle_stencil_noise);
            verdict->refinement_points = certificate.refinement_points;
            verdict->refinement_gradients = certificate.refinement_gradients;
            verdict->index_evaluated = true;
            verdict->certified = certificate.first_order;
            verdict->higher_order = certificate.higher_order;
            verdict->negative_upper = certificate.negative_upper;
            verdict->negative_pair_upper = certificate.negative_pair_upper;
            verdict->mass_weighted_basis = index.modes;
            Eigen::VectorXd root(dof);
            for (Eigen::Index k = 0; k < dof; ++k)
                root(k) = std::sqrt(masses(k / 3));
            if (certificate.hessian.rows() == dof &&
                certificate.hessian.cols() == dof &&
                certificate.hessian.allFinite())
                verdict->cartesian_hessian =
                    root.asDiagonal() * certificate.hessian * root.asDiagonal();
            verdict->weak_modes_present =
                certificate.refined_positive_modes > 0 &&
                certificate.negative_upper < 0.0;
            verdict->weak_lower_bound = certificate.positive_lower;
            verdict->weak_uncertified = verdict->weak_modes_present &&
                                        !certificate.first_order &&
                                        !certificate.higher_order;
            verdict->weak_higher_order =
                certificate.higher_order && certificate.weak_higher_order;
            if (verdict->weak_uncertified || verdict->weak_higher_order) {
                // The refinement rows measure the Cartesian third derivative.
                // The continuation converts it to the bound's mass-weighted
                // units before choosing a displacement.
                const auto continuation = gpr::optim::weakModeContinuation(
                    certificate,
                    stencil.observations.gradient.row(0).transpose(),
                    index.resolution, dimer.getMaxStepLength());
                if (continuation.valid) {
                    verdict->weak_direction = continuation.direction;
                    verdict->weak_length = continuation.length;
                } else {
                    verdict->weak_uncertified = false;
                    verdict->weak_higher_order = false;
                }
            }
            if (certificate.higher_order) {
                verdict->kick =
                    certificate.escape.cwiseQuotient(root).normalized();
                // A second negative curvature is soft, like a weak one, when
                // the force the measured Hessian makes over one translation
                // limit along the coarse second mode stays inside the
                // convergence threshold, in the configured force norm: a
                // force-driven search stops anywhere along it.
                bool soft = certificate.weak_higher_order;
                if (!soft && index.modes.cols() > 1) {
                    Eigen::VectorXd along =
                        index.modes.col(1).cwiseQuotient(root);
                    along *= dimer.getMaxStepLength() / along.norm();
                    const Eigen::RowVectorXd response =
                        (verdict->cartesian_hessian * along).transpose();
                    soft = dimer.convergenceForceNorm(center.transpose(),
                                                      response) <=
                           dimer.getConvergenceForce();
                }
                verdict->soft_higher_order = soft;
            }
            keepMovingCoordinates(atoms, *verdict);
        }
    }
    // The stencil's allreduce has joined the ranks. Leave together.
    int wall_clock = dimer.wallClockLimitReached() ? 1 : 0;
#ifdef GPR_HAVE_MPI
    int wall_mpi = 0;
    MPI_Initialized(&wall_mpi);
    if (wall_mpi && MPI_Allreduce(MPI_IN_PLACE, &wall_clock, 1, MPI_INT,
                                  MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS)
        wall_clock = 1;
#endif
    if (wall_clock != 0) throw gpr::WallClockLimitReached{};
    const int calls = gpr::neb::reduceOracleProviderCalls(stencil_local_calls);
    if (verdict != nullptr) {
        verdict->refinement_calls = gpr::neb::reduceOracleProviderCalls(
            local_calls - stencil_local_calls);
        verdict->stencil_calls = calls;
    }
    const bool complete = stencil.complete();
    if (complete) {
        MeasuredStencil& last = lastMeasuredStencil();
        last.centre = raw_candidate != nullptr
                          ? Eigen::VectorXd(raw_candidate->R.row(0).transpose())
                          : Eigen::VectorXd(dimer.getFinalCoordOfMidPoint());
        last.calls = calls;
    }
    const bool written =
        !publish ||
        publishDimerOracleStencil(cli, stencil, numbers, cell, calls, verdict);
    if (verdict != nullptr) verdict->stencil = std::move(stencil);
    return written && complete;
}

}  // namespace gprd::driver
