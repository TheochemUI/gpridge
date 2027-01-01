// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>

#include "drivers/gprd/Gprd.h"

namespace gprd::driver {

int fitSeededObservations(atmd::AtomicDimer& dimer,
                          const std::string& report_path, bool warm_start,
                          bool full_data)
{
    gpr::Observation observations;
    observations.R = dimer.getMidPointCoordForAllObservationPointsRef();
    observations.E = dimer.getEnergyForAllObservationPointsRef();
    observations.G = dimer.getGradientForAllObservationPointsRef();
    if (observations.R.rows() == 0 ||
        observations.E.rows() != observations.R.rows() ||
        observations.G.rows() != observations.R.rows() ||
        !observations.R.allFinite() || !observations.E.allFinite() ||
        !observations.G.allFinite()) {
        std::cerr
            << "Error: fit-only mode requires finite archived observations.\n";
        return 2;
    }
    auto* gp = dimer.getGPRModel();
    if (!warm_start)
        gp->setHyperparameters(observations, dimer.atoms_config, true, true,
                               true);
    if (full_data) gp->setOptimizationSubsetHistory(0);
    const Eigen::VectorXd initial_parameters =
        gp->getSexpAtCovarianceFunction().combineParameters();
    gpr::PhaseTimers::reset();
    gp->resetProfileSplitTotals();
    const auto start = std::chrono::steady_clock::now();
    gp->optimize(observations);
    const double fit_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    gp->logProfileSplitSummary();
    // Snapshot the fit before training-error predictions enter the timers.
    // Scopes overlap: objective includes assembly and gradient, and condition
    // includes the full-data factorization. Their durations are not additive.
    using Timers = gpr::PhaseTimers;
    const auto& split = gp->profileSplitTotals();
    const std::vector<std::pair<const char*, double>> local_metrics{
        {"fit_seconds", fit_seconds},
        {"assembly_seconds", Timers::assembly_seconds},
        {"factorization_seconds", Timers::factorization_seconds},
        {"objective_seconds", Timers::objective_seconds},
        {"gradient_seconds", Timers::gradient_seconds},
        {"gradient_inverse_seconds", Timers::gradient_inverse_seconds},
        {"gradient_blocks_seconds", Timers::gradient_blocks_seconds},
        {"gradient_accumulate_seconds", Timers::gradient_accumulate_seconds},
        {"subset_seconds", Timers::subset_seconds},
        {"condition_seconds", Timers::condition_seconds},
        {"cholesky_seconds", Timers::cholesky_seconds},
        {"pair_covariance_seconds", Timers::pair_covariance_seconds},
        {"pair_contraction_seconds", Timers::pair_contraction_seconds},
        {"predict_seconds", Timers::predict_seconds},
        {"variance_seconds", Timers::variance_seconds},
        {"objective_count", static_cast<double>(Timers::objective_count)},
        {"objective_rows", static_cast<double>(Timers::objective_rows)},
        {"objective_channels", static_cast<double>(Timers::objective_channels)},
        {"gradient_count", static_cast<double>(Timers::gradient_count)},
        {"geometry_builds", static_cast<double>(Timers::geometry_builds)},
        {"factorization_count",
         static_cast<double>(Timers::factorization_count)},
        {"factorization_rows", static_cast<double>(Timers::factorization_rows)},
        {"pair_contraction_tiles",
         static_cast<double>(
             Timers::pair_contraction_tiles.load(std::memory_order_relaxed))},
        {"rss_peak_mb", Timers::rss_peak_mb},
        {"energy_covariance_seconds", split.energy_covariance_seconds},
        {"energy_factor_seconds", split.energy_factor_seconds},
        {"energy_posterior_seconds", split.energy_posterior_seconds},
        {"gradient_alpha_seconds", split.gradient_alpha_seconds},
        {"gradient_inverse_split_seconds", split.gradient_inverse_seconds},
        {"gradient_const_seconds", split.gradient_const_seconds},
        {"gradient_sexpat_seconds", split.gradient_sexpat_seconds},
        {"energy_split_calls", static_cast<double>(split.energy_calls)},
        {"gradient_split_calls", static_cast<double>(split.gradient_calls)},
    };
    std::vector<double> rank_metrics;
    rank_metrics.reserve(local_metrics.size());
    for (const auto& metric: local_metrics)
        rank_metrics.push_back(metric.second);
    std::vector<double> all_metrics = rank_metrics;
    int fit_ranks = 1;
#ifdef GPR_LINALG_SCALAPACK
    const auto fit_context = gp->mpiContext();
    fit_ranks = fit_context.nprocs;
    if (fit_ranks > 1) {
        all_metrics.resize(
            fit_context.rank == 0 ? local_metrics.size() * fit_ranks : 0);
        if (MPI_Gather(rank_metrics.data(),
                       static_cast<int>(rank_metrics.size()), MPI_DOUBLE,
                       all_metrics.data(),
                       static_cast<int>(rank_metrics.size()), MPI_DOUBLE, 0,
                       fit_context.comm) != MPI_SUCCESS)
            throw std::runtime_error("cannot collect GP fit phase metrics");
    }
#endif
    const Eigen::VectorXd fitted_parameters =
        gp->getSexpAtCovarianceFunction().combineParameters();
    double energy_error2 = 0.0, force_error2 = 0.0;
    for (Eigen::Index row = 0; row < observations.R.rows(); ++row) {
        gpr::Observation query;
        query.R = observations.R.row(row);
        gp->calculatePotentialDispatched(query);
        energy_error2 += std::pow(query.E(0, 0) - observations.E(row, 0), 2);
        force_error2 +=
            (query.G.row(0) - observations.G.row(row)).squaredNorm();
    }
    const double energy_rmse = std::sqrt(energy_error2 / observations.R.rows());
    const double force_rmse = std::sqrt(force_error2 / observations.G.size());
    const bool finite = fitted_parameters.allFinite() &&
                        std::isfinite(energy_rmse) && std::isfinite(force_rmse);
    if (shouldReportProcessStatus()) {
        std::ofstream report(report_path);
        if (!report)
            throw std::runtime_error("cannot open GP fit report: " +
                                     report_path);
        double reported_fit_seconds = fit_seconds;
        // The fit completes when its slowest rank finishes. Each rank keeps
        // its own phase durations in the detailed metrics below.
        for (int rank = 0; rank < fit_ranks; ++rank)
            reported_fit_seconds = std::max(
                reported_fit_seconds, all_metrics[rank * local_metrics.size()]);
        report << std::setprecision(17);
        const auto number = [&](double value) {
            if (std::isfinite(value))
                report << value;
            else
                report << "null";
        };
        const auto parameters = [&](const Eigen::VectorXd& values) {
            report << '[';
            for (Eigen::Index i = 0; i < values.size(); ++i) {
                if (i) report << ',';
                number(values(i));
            }
            report << ']';
        };
        report << "{\n  \"fit_kind\": \"" << (warm_start ? "warm" : "cold")
               << "\",\n  \"configured_subset_history\": "
               << gp->getOptimizationSubsetHistory()
               << ",\n  \"full_data_requested\": "
               << (full_data ? "true" : "false")
               << ",\n  \"oracle_calls\": " << dimer.getTotalForceCalls()
               << ",\n  \"observations\": " << observations.R.rows()
               << ",\n  \"optimizer_failed\": "
               << (gp->failedOptim() ? "true" : "false")
               << ",\n  \"fit_seconds\": " << reported_fit_seconds
               << ",\n  \"training_energy_rmse\": ";
        number(energy_rmse);
        report << ",\n  \"training_force_component_rmse\": ";
        number(force_rmse);
        report << ",\n  \"initial_log_parameters\": ";
        parameters(initial_parameters);
        report << ",\n  \"fitted_log_parameters\": ";
        parameters(fitted_parameters);
        report << ",\n  \"fit_phase_metrics_by_rank\": [";
        for (int rank = 0; rank < fit_ranks; ++rank) {
            if (rank) report << ',';
            report << "\n    {\"rank\": " << rank;
            for (std::size_t i = 0; i < local_metrics.size(); ++i) {
                report << ", \"" << local_metrics[i].first << "\": ";
                number(all_metrics[rank * local_metrics.size() + i]);
            }
            report << '}';
        }
        report << "\n  ]";
        report << "\n}\n";
    }
    return finite && !gp->failedOptim() && dimer.getTotalForceCalls() == 0 ? 0
                                                                           : 2;
}

MeasuredStencil& lastMeasuredStencil()
{
    static MeasuredStencil last;
    return last;
}

/// Evaluations of the stencil centred on the reported midpoint. That
/// stencil certified the result, so its cost is the validation's. A
/// stencil that refused a midpoint, a refinement probe and an escape are
/// search cost and stay in the search total.
long certificateCalls(const Eigen::VectorXd& reported_midpoint)
{
    const MeasuredStencil& last = lastMeasuredStencil();
    return gpr::optim::sameStencilGeometry(last.centre, reported_midpoint)
               ? last.calls
               : 0;
}

long reportDimerSearch(atmd::AtomicDimer& atomic_dimer, bool index_certified)
{
    // Final saddle estimate in a parseable block so single-ended campaigns
    // can align it against a reference geometry (IRA) without re-deriving
    // it from the trajectory. The search total is every oracle evaluation
    // of the run that produced the reported midpoint; the stencil that
    // certified that midpoint is reported on its own line.
    const long provider_calls = gpr::neb::reduceOracleProviderCalls(
        static_cast<int>(pot::oracleEvaluations()));
    const long certificate_calls =
        certificateCalls(atomic_dimer.getFinalCoordOfMidPoint());
    const long oracle_calls = provider_calls - certificate_calls;
    if (shouldReportProcessStatus()) {
        const Eigen::VectorXd x_final = atomic_dimer.getFinalCoordOfMidPoint();
        const auto energy_zero = atomic_dimer.getEnergyZeroLevel();
        const double zero = energy_zero.size() > 0 ? energy_zero(0, 0) : 0.0;
        atmd::writeDimerCampaignSummary(
            std::cout, atomic_dimer.getFinalEnergy() + zero,
            atomic_dimer.getConverged() && index_certified, zero);
        std::cout << "Oracle calls (dimer total): " << oracle_calls << "\n";
        std::cout << "Oracle calls (driver total): " << provider_calls << "\n";
        if (auto* prior_model = atomic_dimer.getGPRModel()) {
            // The prior mean is part of every prediction, so its cost is
            // reported beside the oracle cost when a potential mean is set.
            if (!prior_model->priorMeanPotential().empty()) {
                std::cout << "Prior mean time: "
                          << prior_model->priorMeanSeconds() << " s, "
                          << prior_model->priorMeanEvaluations()
                          << " evaluations\n";
            }
        }
        std::cout << "Seeded: " << (dimer_seed.seeded ? "yes" : "no") << "\n";
        if (dimer_seed.seeded) {
            std::cout << "Seed file: " << dimer_seed.file << "\n";
            std::cout << "Seed sha256: " << dimer_seed.hash << "\n";
        }
        std::cout << "Prior observations: " << dimer_seed.prior << "\n";
        if (!dimer_seed.state_dir.empty())
            if (auto* model = atomic_dimer.getGPRModel()) {
                try {
                    gpr::Observation trained;
                    trained.R =
                        atomic_dimer
                            .getMidPointCoordForAllObservationPointsRef();
                    trained.E =
                        atomic_dimer.getEnergyForAllObservationPointsRef();
                    // The search stores energies relative to its first oracle
                    // call. The file keeps the absolute oracle energies, the
                    // same shift the band harvester adds back. The output
                    // mean was fit in that relative frame, so the snapshot
                    // records it shifted by the same constant. The model
                    // that is still running is left unchanged; a reload
                    // standardizes the absolute rows with the saved mean.
                    if (zero != 0.0) trained.E.array() += zero;
                    trained.G =
                        atomic_dimer.getGradientForAllObservationPointsRef();
                    const double absolute_mean = model->outputMean() + zero;
                    const double output_scale = model->outputScale();
                    std::optional<double> recorded_mean;
                    if (zero != 0.0 && std::isfinite(absolute_mean) &&
                        std::isfinite(output_scale) && output_scale > 0.0)
                        recorded_mean = absolute_mean;
                    const auto path = dimer_seed.state_dir + "/gp-state.npz";
                    gpr::io::saveTrainedGpState(path, *model, trained,
                                                model->getAtomsConfig(),
                                                recorded_mean);
                    std::ofstream provenance(dimer_seed.state_dir +
                                             "/seed-provenance.txt");
                    provenance
                        << "seeded: " << (dimer_seed.seeded ? "yes" : "no")
                        << "\n";
                    if (dimer_seed.seeded) {
                        provenance << "seed_file: " << dimer_seed.file << "\n";
                        provenance << "seed_sha256: " << dimer_seed.hash
                                   << "\n";
                    }
                    provenance << "prior_observations: " << dimer_seed.prior
                               << "\n";
                } catch (const std::exception& error) {
                    gp_state_write_failed = true;
                    std::cerr
                        << "could not write gp-state.npz: " << error.what()
                        << '\n';
                }
            }
        gpr::optim::writeSecantCurvatureCounts(std::cout,
                                               atomic_dimer.secantCounts());
        if (atomic_dimer.getRelaxationTerminationReason() ==
            atmd::DimerRelaxationTerminationReason::WallClockLimit)
            std::cout << "wall-clock limit reached\n";
        if (certificate_calls > 0)
            std::cout << "Oracle calls (certificate): " << certificate_calls
                      << "\n";
        std::cout << "Final midpoint energy (eV): " << std::setprecision(12)
                  << atomic_dimer.getFinalEnergy() << "\n";
        std::cout << "Final midpoint force norm: "
                  << atomic_dimer.getFinalForceNormForConvergence() << "\n";
        std::cout << "Final midpoint curvature: "
                  << atomic_dimer.getFinalCurvature()
                  << "  (measured dimer direction)\n";
        std::cout << "Final midpoint coordinates (" << x_final.size() / 3
                  << " atoms):\n";
        for (Eigen::Index a = 0; a + 2 < x_final.size(); a += 3) {
            std::cout << "  " << std::setprecision(17) << x_final(a) << " "
                      << x_final(a + 1) << " " << x_final(a + 2) << "\n";
        }
        std::cout << "End of final midpoint coordinates\n";
    }
    std::cout << std::flush;
    return provider_calls;
}

}  // namespace gprd::driver
