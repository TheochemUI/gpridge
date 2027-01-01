// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>

#include "drivers/gprd/Gprd.h"
#include "gpr/prior/PotentialPriorMean.h"

namespace gprd::driver {

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

long executeDimerSearch(atmd::AtomicDimer& atomic_dimer,
                        pot::PotentialWrapper& potential, CliArgs& cli,
                        std::array<double, 9>& validation_cell,
                        bool& oracle_stencil_ok)
try {
    gpr::cli::checkResidualMean(
        cli.gp_prior_mean_potential, cli.potential, [&] {
            return gpr::priors::priorMeanRepeatsOracle(
                atomic_dimer.atoms_config, cli.gp_prior_mean_potential,
                cli.potential, potential);
        });
    // A stencil of an earlier search in this process certifies nothing here.
    lastMeasuredStencil() = MeasuredStencil{};
    atomic_dimer.setSecantHessianConfig(secantConfigFromCli(cli));
    // A requested certificate is measured, refined and published here.
    // Otherwise execute() measures its own index stencil before it claims a
    // saddle.
    const bool certificate_requested =
        cli.force_stop_certificate || !cli.oracle_stencil_output.empty();
    if (certificate_requested) atomic_dimer.setForceStopCertificateStep(0.0);
    const gpr::optim::ForceStopStencilPlan force_stop =
        gpr::optim::planForceStopStencil(gpr::optim::SaddleSearchFamily::Dimer,
                                         certificate_requested);
    for (int escapes = 0;; ++escapes) {
        atomic_dimer.execute(potential);
        if (atomic_dimer.getRelaxationTerminationReason() ==
            atmd::DimerRelaxationTerminationReason::WallClockLimit) {
            oracle_stencil_ok = false;
            return reportDimerSearch(atomic_dimer, false);
        }
        if (!gpr::optim::forceStopCertificatePlanned(force_stop)) {
            return reportDimerSearch(atomic_dimer, true);
        }
        const bool force_already_under_tolerance =
            atomic_dimer.getConverged() &&
            atomic_dimer.getFinalForceNormForConvergence() <
                atomic_dimer.getConvergenceForce();
        if (force_already_under_tolerance && force_stop.measure_stencil &&
            !force_stop.resume_force_loop) {
            // The force loop has stopped. One Cartesian stencil certifies
            // the geometry. More than one negative mode is refined along
            // those modes only, then certified by one more stencil.
            Eigen::VectorXd cached_center;
            StencilVerdict cached_verdict;
            bool have_cached_stencil = false;
            const auto measure_once = [&](StencilVerdict& verdict) {
                const Eigen::VectorXd center =
                    atomic_dimer.getFinalCoordOfMidPoint();
                if (have_cached_stencil &&
                    gpr::optim::sameStencilGeometry(center, cached_center)) {
                    verdict = cached_verdict;
                    verdict.stencil_calls = 0;
                    verdict.refinement_calls = 0;
                    return true;
                }
                const bool measured = measureDimerOracleStencil(
                    cli, atomic_dimer, validation_cell, potential, &verdict);
                if (measured && verdict.stencil.complete()) {
                    have_cached_stencil = true;
                    cached_center = center;
                    cached_verdict = verdict;
                }
                return measured;
            };
            const auto accept = [&](const StencilVerdict& verdict,
                                    bool measured) {
                const bool first_order = measured && verdict.certified &&
                                         !verdict.higher_order &&
                                         verdict.stencil.complete();
                if (!gpr::optim::forceStopStencilCertifies(measured,
                                                           first_order))
                    return false;
                // measure_once publishes the measured stencil. Its cached
                // verdict refers to the same artifact and spends no new calls.
                oracle_stencil_ok = true;
                return oracle_stencil_ok;
            };
            StencilVerdict current;
            const Eigen::Index dof =
                atomic_dimer.getFinalCoordOfMidPoint().size();
            const auto outcome = gpr::optim::runForceStopCertificate(
                [&]() {
                    gpr::optim::ForceStopMeasurement measured;
                    const bool have = measure_once(current);
                    measured.measured = have && current.stencil.complete();
                    measured.higher_order = have && current.higher_order;
                    measured.first_order = have && current.certified &&
                                           !current.higher_order &&
                                           current.stencil.complete();
                    measured.calls =
                        current.stencil_calls + current.refinement_calls;
                    if (shouldReportProcessStatus()) {
                        std::cout
                            << "Force tolerance stop: one Cartesian stencil"
                            << " first_order=" << measured.first_order
                            << " higher_order=" << measured.higher_order
                            << ".\n";
                        std::cout.flush();
                    }
                    if (measured.first_order) accept(current, have);
                    return measured;
                },
                [&]() {
                    if (current.cartesian_hessian.rows() != dof ||
                        current.cartesian_hessian.cols() != dof)
                        return -1;
                    if (shouldReportProcessStatus())
                        std::cout << "Force tolerance stop: higher-order "
                                     "stencil; refining along the soft "
                                     "modes.\n";
                    if (!atomic_dimer.refineSaddleFromMeasuredHessian(
                            current.cartesian_hessian, potential, nullptr,
                            current.resolution, /*complete_stencil=*/true))
                        return -1;
                    if (atomic_dimer.getFinalForceNormForConvergence() <
                        atomic_dimer.getConvergenceForce())
                        atomic_dimer.execute(potential);
                    if (!(atomic_dimer.getConverged() &&
                          atomic_dimer.getFinalForceNormForConvergence() <
                              atomic_dimer.getConvergenceForce()))
                        return -1;
                    // The index-one model is not the certificate. Measure
                    // the refined geometry. A positive return keeps that
                    // stencil; zero would accept the model and hide a
                    // higher-order reading.
                    return 1;
                },
                force_stop);
            if (outcome.certified && outcome.soft_refinements > 0 &&
                outcome.measurements == 1)
                oracle_stencil_ok = true;
            else if (!outcome.certified && outcome.needs_min_mode_escape &&
                     escapes < gpr::optim::forceStopMinModeEscapes() &&
                     atomic_dimer.restartFromHigherOrderPoint(
                         current.cartesian_hessian, current.kick,
                         current.refinement_rows, potential)) {
                if (shouldReportProcessStatus())
                    std::cout << "Force tolerance stop: higher-order "
                                 "certificate; min-mode escape.\n";
                continue;
            } else if (!outcome.certified) {
                oracle_stencil_ok = false;
            }
            return reportDimerSearch(atomic_dimer, oracle_stencil_ok);
        }
        break;
    }
    // The complete stencil is the acceptance measurement. A midpoint it
    // shows to be a higher-order saddle is not a result: the search
    // leaves it by an order-one search from that Hessian and runs
    // again, and the stencil is measured at the new midpoint. The
    // number of physical directions bounds the restarts. The search
    // is reported once, for the midpoint the last stencil measured.
    const Eigen::Index restarts =
        cli.dimer_index_recovery ? atomic_dimer.getFinalCoordOfMidPoint().size()
                                 : 0;
    const auto commit_refinement_candidate = [&](const gpr::Observation& raw) {
        const auto all_eligible = [&](const gpr::Observation& row) {
            int eligible =
                fullRawRefinementCandidate(atomic_dimer, row) ? 1 : 0;
#ifdef GPR_HAVE_MPI
            int mpi_active = 0;
            MPI_Initialized(&mpi_active);
            if (mpi_active &&
                MPI_Allreduce(MPI_IN_PLACE, &eligible, 1, MPI_INT, MPI_MIN,
                              MPI_COMM_WORLD) != MPI_SUCCESS)
                eligible = 0;
#endif
            return eligible != 0;
        };
        if (!all_eligible(raw)) return false;
        gpr::Observation canonical;
        canonical.R = gpr::neb::detail::broadcastRootVector(
                          Eigen::VectorXd(raw.R.row(0).transpose()))
                          .transpose();
        const Eigen::VectorXd energy = gpr::neb::detail::broadcastRootVector(
            Eigen::VectorXd::Constant(1, raw.E(0, 0)));
        canonical.E = gpr::FieldMatrixd::Constant(1, 1, energy(0));
        canonical.G = gpr::neb::detail::broadcastRootVector(
                          Eigen::VectorXd(raw.G.row(0).transpose()))
                          .transpose();
        if (!all_eligible(canonical)) return false;
        StencilVerdict candidate;
        const bool measured =
            measureDimerOracleStencil(cli, atomic_dimer, validation_cell,
                                      potential, &candidate, &canonical, false);
        const bool committed = atomic_dimer.commitExternallyCertifiedRefinement(
            canonical, candidate.cartesian_hessian,
            candidate.mass_weighted_basis, measured && candidate.certified);
        if (committed) {
            const auto& atoms = atomic_dimer.atoms_config;
            const std::vector<int> numbers(
                atoms.atomicNrs.data(),
                atoms.atomicNrs.data() + atoms.atomicNrs.size());
            oracle_stencil_ok = publishDimerOracleStencil(
                cli, candidate.stencil, numbers, validation_cell,
                candidate.stencil_calls, &candidate);
            if (shouldReportProcessStatus())
                std::cout << "Measured refinement endpoint accepted by "
                             "the complete Cartesian certificate.\n";
            return true;
        }
        oracle_stencil_ok = false;
        if (shouldReportProcessStatus())
            std::cout << "Measured refinement candidate stencil: calls="
                      << candidate.stencil_calls
                      << " refinement_calls=" << candidate.refinement_calls
                      << " wall_s=" << std::setprecision(17)
                      << candidate.stencil.wall_seconds
                      << " complete=" << candidate.stencil.complete()
                      << " first_order=" << candidate.certified
                      << "; continuing the search.\n";
        return false;
    };
    int weak_continuations = 0;
    // The last continuation: its direction, length and the resolution
    // of the stencil that chose it.
    Eigen::VectorXd continued_direction;
    double continued_length = 0.0;
    double continued_resolution = 0.0;
    for (Eigen::Index round = 0;; ++round) {
        if (!atomic_dimer.getConverged()) {
            // A relaxation that stopped on a measured index-zero midpoint
            // leaves the complete measured Hessian there. The order-one
            // refinement that leaves higher-order midpoints climbs its
            // softest mode from it, within the same restart bound.
            const Eigen::MatrixXd hessian =
                atomic_dimer.getMeasuredIndexZeroHessian();
            if (hessian.size() == 0 || round >= restarts) break;
            if (shouldReportProcessStatus())
                std::cout << "Measured index-zero midpoint: order-one "
                             "refinement from the complete measured "
                             "Hessian.\n";
            continued_direction.resize(0);
            gpr::Observation raw_candidate;
            if (!atomic_dimer.refineSaddleFromMeasuredHessian(
                    hessian, potential, &raw_candidate,
                    atomic_dimer.getMeasuredIndexZeroResolution(),
                    /*complete_stencil=*/true))
                break;
            if (commit_refinement_candidate(raw_candidate)) break;
            atomic_dimer.execute(potential);
            continue;
        }
        // A converged initial result receives the complete acceptance
        // stencil. Recovery candidates use measured chemical and
        // surrogate directions to detect a second negative mode before
        // repeating that stencil, within the same restart bound.
        if (round > 0 && round < restarts && continued_direction.size() == 0) {
            const auto surrogate = probeSurrogateIndex(
                cli, atomic_dimer, validation_cell, potential);
            if (!surrogate.proposed && shouldReportProcessStatus())
                std::cout << "Surrogate index probe: " << surrogate.declined
                          << "; measuring the complete stencil.\n";
            if (surrogate.proposed && shouldReportProcessStatus())
                std::cout << "Surrogate index probe: " << surrogate.directions
                          << " directions (" << surrogate.turning_bonds
                          << " turning bonds), lowest Ritz curvatures "
                          << std::setprecision(8) << surrogate.lower << ", "
                          << surrogate.upper << " (tolerance "
                          << surrogate.tolerance << ") in " << surrogate.calls
                          << " calls; "
                          << (surrogate.proven
                                  ? (surrogate.soft
                                         ? "soft second negative mode, "
                                           "measured refinement from the "
                                           "corrected surrogate Hessian."
                                         : "second negative mode, "
                                           "measuring the complete "
                                           "stencil.")
                                  : "no second negative mode proven, "
                                    "measuring the complete stencil.")
                          << "\n";
            if (surrogate.proven && surrogate.soft &&
                atomic_dimer.refineSaddleFromMeasuredHessian(
                    surrogate.cartesian_hessian, potential,
                    surrogate.tolerance)) {
                atomic_dimer.execute(potential);
                continue;
            }
        }
        // A midpoint reached by a weak-mode continuation is refused by
        // the four-call weak-pair probe while the pair still carries a
        // second negative curvature; the complete stencil is measured
        // only where the probe cannot refuse, or once the
        // continuations are spent.
        if (continued_direction.size() > 0 &&
            weak_continuations < cli.weak_mode_continuations) {
            const auto probe = probeWeakPair(cli, atomic_dimer, validation_cell,
                                             potential, continued_direction);
            const double tolerance =
                std::max(continued_resolution, probe.ritz.asymmetry);
            if (probe.ritz.measured && probe.ritz.upper < -tolerance) {
                if (shouldReportProcessStatus())
                    std::cout << "Weak-pair probe: Ritz curvatures "
                              << std::setprecision(8) << probe.ritz.lower
                              << ", " << probe.ritz.upper << " below -"
                              << tolerance << " in " << probe.calls
                              << " calls; second negative mode, "
                                 "continuing without the complete "
                                 "stencil.\n";
                ++weak_continuations;
                if (!atomic_dimer.restartAlongWeakMode(continued_direction,
                                                       continued_length,
                                                       probe.rows, potential))
                    break;
                atomic_dimer.execute(potential);
                continue;
            }
            if (shouldReportProcessStatus() && probe.ritz.measured)
                std::cout << "Weak-pair probe: Ritz curvatures "
                          << std::setprecision(8) << probe.ritz.lower << ", "
                          << probe.ritz.upper << " (tolerance " << tolerance
                          << ") in " << probe.calls
                          << " calls; measuring the complete stencil.\n";
        }
        StencilVerdict verdict;
        oracle_stencil_ok = measureDimerOracleStencil(
            cli, atomic_dimer, validation_cell, potential, &verdict);
        oracle_stencil_ok = oracle_stencil_ok && verdict.certified;
        if (verdict.weak_modes_present && shouldReportProcessStatus())
            std::cout << "Stencil weak modes: positive lower bound "
                      << std::setprecision(8) << verdict.weak_lower_bound
                      << ", "
                      << (verdict.weak_higher_order
                              ? "negative within the weak block"
                          : verdict.higher_order     ? "higher order"
                          : verdict.weak_uncertified ? "uncertified"
                                                     : "certified")
                      << ".\n";
        // A higher-order midpoint is left while the restarts allow: by
        // a measured second-order refinement from the stencil Hessian
        // when its second negative mode is soft, by the order-one search
        // otherwise. A midpoint whose weak modes the stencil cannot
        // certify positive is continued from along the softest weak
        // mode, where its curvature rises, a bounded number of times.
        const auto action = gpr::optim::nextStencilAction(
            verdict.higher_order && round < restarts, verdict.weak_higher_order,
            verdict.weak_uncertified, weak_continuations,
            cli.weak_mode_continuations);
        if (action == gpr::optim::StencilAction::AcceptUncertified) {
            // The bound is reached: the point is returned with the
            // verdict on record, not as a certified saddle.
            if (shouldReportProcessStatus())
                std::cout << "Weak-mode certification: uncertified after "
                          << weak_continuations
                          << " continuations; positive lower bound "
                          << std::setprecision(8) << verdict.weak_lower_bound
                          << ".\n";
            if (auto* tracker = gpr::track::activeRun()) {
                tracker->logParam("weak_modes_certified", "false");
                tracker->logParam("weak_modes_lower_bound",
                                  std::to_string(verdict.weak_lower_bound));
                tracker->flush();
            }
            break;
        }
        if (action == gpr::optim::StencilAction::Accept) {
            if (weak_continuations > 0 && shouldReportProcessStatus())
                std::cout << "Weak-mode certification: "
                          << (verdict.certified ? "certified" : "not certified")
                          << " after " << weak_continuations
                          << " continuations.\n";
            break;
        }
        if (action == gpr::optim::StencilAction::ContinueUncertified) {
            // Bounded continuation leaves index certification to the
            // complete stencil. The higher-order escape enables the
            // broader in-search recovery path.
            continued_direction = verdict.weak_direction;
            continued_length = verdict.weak_length;
            continued_resolution = verdict.resolution;
            if (!atomic_dimer.restartAlongWeakMode(
                    verdict.weak_direction, verdict.weak_length,
                    verdict.refinement_rows, potential))
                break;
        } else if (verdict.soft_higher_order) {
            // The second negative mode is soft: the stencil Hessian
            // seeds a measured second-order refinement, and the
            // refinement rows, all within one stencil step of the
            // midpoint it leaves, stay out of the training set.
            continued_direction.resize(0);
            // A refinement that steps below the saddle energy floor or
            // beyond its reach has left the saddle region; the
            // order-one restart from the same stencil Hessian takes
            // over at the refused midpoint. A refinement that moved and
            // ended, with or without an index-one model, hands its end
            // point to the next search.
            gpr::Observation raw_candidate;
            const bool refined = atomic_dimer.refineSaddleFromMeasuredHessian(
                verdict.cartesian_hessian, potential, &raw_candidate,
                verdict.resolution, /*complete_stencil=*/true);
            if (refined && commit_refinement_candidate(raw_candidate)) break;
            if (refined && !atomic_dimer.lastRefinementReachedIndexOne() &&
                shouldReportProcessStatus())
                std::cout << "Soft second mode: the measured refinement "
                             "ended without an index-one model; the "
                             "search continues from its end point.\n";
            if (!refined) {
                if (shouldReportProcessStatus())
                    std::cout << "Soft second mode: the measured "
                                 "refinement left the saddle region; "
                                 "order-one restart from the stencil "
                                 "Hessian.\n";
                if (!atomic_dimer.restartFromHigherOrderPoint(
                        verdict.cartesian_hessian, verdict.kick,
                        verdict.refinement_rows, potential))
                    break;
            }
        } else {
            // A higher-order restart leaves the continued line.
            continued_direction.resize(0);
            if (!atomic_dimer.restartFromHigherOrderPoint(
                    verdict.cartesian_hessian, verdict.kick,
                    verdict.refinement_rows, potential))
                break;
        }
        atomic_dimer.execute(potential);
    }
    return reportDimerSearch(atomic_dimer, oracle_stencil_ok);
} catch (const gpr::WallClockLimitReached&) {
    atomic_dimer.stopForWallClockLimit();
    oracle_stencil_ok = false;
    return reportDimerSearch(atomic_dimer, false);
}

}  // namespace gprd::driver
