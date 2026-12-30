// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>
#include <limits>
#include <vector>

#include "drivers/gprd/Gprd.h"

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
        const auto proposal =
            gpr::optim::analyzeStencilIndex(hessian, center, masses);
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
    // full measures every coordinate. vibrational keeps the complement of
    // rigid motion, and a lone atom is measured in every coordinate either way.
    gpr::optim::VibrationalStencil stencil_mode =
        gpr::optim::VibrationalStencil::Full;
    if (!gpr::optim::parseVibrationalStencil(cli.vibrational_stencil,
                                             stencil_mode))
        throw std::invalid_argument(
            "--vibrational-stencil requires full, vibrational, or lanczos");
    const Eigen::VectorXd stencil_center = positions.row(0).transpose();
    const Eigen::MatrixXd directions =
        gpr::neb::oracleStencilDirections(stencil_center, &atoms, stencil_mode);
    gpr::neb::CartesianOracleStencil stencil;
    if (raw_candidate != nullptr) {
        const gpr::neb::CartesianOracleCenter measured{
            raw_candidate->R.row(0).transpose(), raw_candidate->E(0, 0),
            raw_candidate->G.row(0).transpose()};
        stencil = gpr::neb::evaluateCartesianOracleStencil(
            positions.row(0).transpose(), cli.oracle_stencil_step, directions,
            oracle, measured);
    } else {
        stencil = gpr::neb::evaluateCartesianOracleStencil(
            positions.row(0).transpose(), cli.oracle_stencil_step, directions,
            oracle);
    }
    const int stencil_local_calls = local_calls;
    const Eigen::MatrixXd columns =
        verdict != nullptr && atoms.atomic_masses.size() * 3 == positions.cols()
            ? gpr::neb::stencilHessianColumns(stencil)
            : Eigen::MatrixXd();
    if (columns.rows() == positions.cols()) {
        const Eigen::Index dof = positions.cols();
        const Eigen::VectorXd center = positions.row(0).transpose();
        const double h = cli.oracle_stencil_step;
        const Eigen::VectorXd& masses = atoms.atomic_masses;
        // Frozen atoms hold the geometry and have no mode of their own,
        // whatever the stencil displaced.
        const bool anchored = (atoms.is_frozen.array() != MOVING_ATOM).any();
        const Eigen::MatrixXd moving =
            anchored ? gpr::neb::oracleStencilDirections(
                           center, &atoms,
                           gpr::optim::VibrationalStencil::Vibrational)
                     : stencil.directions;
        const auto index = gpr::optim::analyzeStencilIndex(
            columns, center, masses, &moving, anchored);
        verdict->resolution = index.resolution;
        const auto gradients = [&](const Eigen::MatrixXd& points) {
            const auto state =
                gpr::neb::detail::evaluateOwnedOraclePositions(points, oracle);
            gpr::Observation& rows = verdict->refinement_rows;
            const Eigen::Index offset = rows.R.rows();
            rows.R.conservativeResize(offset + points.cols(), points.rows());
            rows.R.bottomRows(points.cols()) = points.transpose();
            rows.E.conservativeResize(offset + points.cols(), 1);
            for (Eigen::Index i = 0; i < points.cols(); ++i)
                rows.E(offset + i, 0) =
                    state.energy[static_cast<std::size_t>(i)];
            rows.G.conservativeResize(offset + points.cols(), points.rows());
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
        verdict->weak_modes_present = certificate.refined_positive_modes > 0 &&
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
                certificate, stencil.observations.gradient.row(0).transpose(),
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
            verdict->kick = certificate.escape.cwiseQuotient(root).normalized();
            // A second negative curvature is soft, like a weak one, when
            // the force the measured Hessian makes over one translation
            // limit along the coarse second mode stays inside the
            // convergence threshold, in the configured force norm: a
            // force-driven search stops anywhere along it.
            bool soft = certificate.weak_higher_order;
            if (!soft && index.modes.cols() > 1) {
                Eigen::VectorXd along = index.modes.col(1).cwiseQuotient(root);
                along *= dimer.getMaxStepLength() / along.norm();
                const Eigen::RowVectorXd response =
                    (verdict->cartesian_hessian * along).transpose();
                soft =
                    dimer.convergenceForceNorm(center.transpose(), response) <=
                    dimer.getConvergenceForce();
            }
            verdict->soft_higher_order = soft;
        }
        keepMovingCoordinates(atoms, *verdict);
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
