// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>
#include <iostream>
#include <vector>

#include "drivers/gprd/Gprd.h"
#include "drivers/gprd/ResolvedRun.h"
#include "gpr/prior/PotentialPriorMean.h"

namespace gprd::driver {

int runGprd(int argc, char** argv)
{
    // BLAS threading default: this binary parallelizes across MPI
    // ranks, and the GP host code issues large numbers of small dense
    // Parallelism policy: see main_neb.cpp. Default BLAS/OMP to one thread
    // per rank (env wins); real scaling is MPI across ranks. OMP on our
    // disjoint-write loops is safe; BLAS T is a GEMM-association input --
    // algorithm must be basin-stable under that, not "pin the world to 1".
    setenv("OPENBLAS_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("MKL_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("OMP_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("RAYON_NUM_THREADS", "1", /*overwrite=*/0);

    // --help, --version and a rejected argv call std::exit inside parseCli.
    // std::exit skips destructors, so parse before MPI_Init; otherwise
    // MPI_Finalize never runs. --params replaces argv before that parse so
    // the stored command is what the run resolves.
    std::vector<std::string> params_storage;
    std::vector<char*> params_argv;
    const bool from_params =
        adoptResolvedParams(argc, argv, params_storage, params_argv);
    auto cli = parseCli(argc, argv);
    // Every return after a successful parse records the resolved parameters.
    // parseCli exits before this guard exists, so --help writes no file.
    struct ResolvedGuard {
        const CliArgs* cli = nullptr;
        int argc = 0;
        char** argv = nullptr;
        bool from_params = false;
        ~ResolvedGuard()
        {
            if (cli == nullptr) return;
            try {
                writeResolvedRun(*cli, argc, argv, from_params,
                                 std::to_string(pot::oracleEvaluations()));
            } catch (const std::exception& error) {
                std::cerr << "resolved parameters: " << error.what() << "\n";
            }
        }
    } resolved_guard{&cli, argc, argv, from_params};
    [[maybe_unused]] gpr::MpiLifetime mpi_lifetime(argc, argv);
    pot::resetOracleEvaluations();
    gp_state_write_failed = false;
    gpr::linalg::configureStablePosteriorVariance(
        cli.stable_posterior_variance);
    gpr::abi::requireAllOrExit();
    if (shouldReportProcessStatus()) {
        for (const auto& line: gpr::abi::reportLines())
            std::cout << line << "\n";
        std::cout << gpr::startup::annealLine(cli.gp_anneal_stage) << "\n";
    }

    gpr::linalg::configureDistributedFactorization(cli.linalg_mode);
    gpr::linalg::configureLinalgThreads(cli.linalg_threads);
    gpr::linalg::configureTileThreads(cli.linalg_threads);
    if (shouldReportProcessStatus())
        std::cout << gpr::startup::linalgLine(
                         gpr::linalg::distributedFactorizationName(
                             cli.linalg_mode),
                         cli.linalg_threads)
                  << "\n";
    if (cli.kernel_threads > 1 && cli.linalg_threads > 1)
        throw std::invalid_argument(
            "parallel kernel blocks require --linalg-threads 1");
    gpr::linalg::configureKernelThreads(cli.kernel_threads);
    gpr::linalg::configureEnvironmentGpu(cli.environment_gpu_library);
    gpr::linalg::configureTrainingProductLibrary(cli.training_product_library);
    applyNwchemSafeGpDefaults(cli);
    atmd::AtomicDimer atomic_dimer;
    std::array<double, 9> validation_cell{};
    bool oracle_stencil_ok = cli.oracle_stencil_output.empty();
    std::unique_ptr<gpr::track::MlflowRun> tracking_run;
    if (shouldReportProcessStatus()) {
        gpr::track::MlflowRun::Options options;
        options.store = cli.mlflow_store;
        options.tracking_uri = cli.mlflow_tracking_uri;
        options.experiment = cli.mlflow_experiment;
        options.run_name = cli.mlflow_run_name;
        options.timeout_seconds = cli.mlflow_timeout_seconds;
        for (const auto& tag: cli.mlflow_tags) {
            const std::size_t eq = tag.find('=');
            if (eq == std::string::npos) continue;
            options.tags[tag.substr(0, eq)] = tag.substr(eq + 1);
        }
        options.tags["stage"] = "search";
        options.tags["binary"] = "gprd";
        tracking_run = gpr::track::MlflowRun::start(options);
        if (tracking_run) {
            std::string argv_line;
            for (int i = 1; i < argc; ++i)
                argv_line += (i > 1 ? " " : "") + std::string(argv[i]);
            tracking_run->logParam("argv", argv_line);
            tracking_run->logParam("pos_file", cli.pos_file);
            tracking_run->logParam("config_file", cli.config_file);
            tracking_run->logParam("orient_file", cli.orient_file);
            tracking_run->logParam("linalg_threads",
                                   static_cast<long>(cli.linalg_threads));
            tracking_run->logParam("kernel_threads",
                                   static_cast<long>(cli.kernel_threads));
            tracking_run->logParam("environment_gpu_library",
                                   cli.environment_gpu_library);
            tracking_run->logParam("training_product_library",
                                   cli.training_product_library);
            tracking_run->flush();
            const std::filesystem::path pos = cli.pos_file;
            std::ofstream((pos.has_parent_path() ? pos.parent_path()
                                                 : std::filesystem::path(".")) /
                          "mlflow.run.json")
                << tracking_run->identityJson() << "\n";
            gpr::track::setActiveRun(tracking_run.get());
        }
    }

    if (!cli.pos_file.empty()) {
        gpr::InputParameters parameters;
        gpr::CanonicalDimerDefaultOptions dimer_defaults =
            gpr::gprdUnflaggedDimerOptions();
        dimer_defaults.report_level = cli.report_level;
        dimer_defaults.actdist_fro = cli.actdist_fro;
        dimer_defaults.evict_frozen = cli.evict_frozen ? 1 : 0;
        dimer_defaults.nn_frozen = cli.nn_frozen;
        dimer_defaults.nn_auto = cli.nn_auto ? 1 : 0;
        gpr::applyGprdDimerDefaults(parameters, dimer_defaults);

#ifndef USE_CAPNP
        if (hasBinaryConfigExtension(nullableCStr(cli.config_file))) {
            std::cerr << "Error: --config " << cli.config_file
                      << " is a binary Cap'n Proto config and requires "
                         "building with -Duse_capnp=true\n";
            return 1;
        }
#endif
        std::vector<int> archive_z;
        std::array<double, 9> archive_box{};
        std::string gp_state_path;
        dimer_seed.state_dir = gpr::io::outputDirectory(cli.pos_file);
        try {
            if (!cli.gp_init.empty() || !cli.restart.empty()) {
                std::string from_init;
                std::string from_restart;
                if (!cli.gp_init.empty())
                    from_init = gpr::io::resolveGpStatePath(cli.gp_init, false);
                if (!cli.restart.empty())
                    from_restart =
                        gpr::io::resolveGpStatePath(cli.restart, true);
                if (!from_init.empty() && !from_restart.empty() &&
                    std::filesystem::canonical(from_init) !=
                        std::filesystem::canonical(from_restart)) {
                    std::cerr << "--gp-init and --restart name different GP "
                                 "files\n";
                    return 2;
                }
                gp_state_path = !from_init.empty() ? from_init : from_restart;
            }
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 2;
        }
        setUpProblemFromCon(
            cli.pos_file.c_str(), nullableCStr(cli.config_file),
            nullableCStr(cli.orient_file), atomic_dimer, parameters, &archive_z,
            &archive_box, nullableCStr(cli.gp_seed_archive),
            nullableCStr(cli.gp_environment_types), cli.gp_fit_check_gradient,
            cli.gp_nonperiodic, nullableCStr(cli.curvature_mode),
            cli.report_level_provided ? cli.report_level : -1,
            cli.gp_seed_con_forces,
            gp_state_path.empty() ? nullptr : gp_state_path.c_str(),
            cli.max_outer_iterations);
        std::copy_n(parameters.cell_dimensions.value, validation_cell.size(),
                    validation_cell.begin());
        applyGpCliOptions(cli, atomic_dimer);
        applyDimerCliOptions(cli, atomic_dimer);
        const bool has_seed_kernel = applySeedKernel(
            nullableCStr(cli.gp_seed_archive), atomic_dimer,
            !cli.gp_environment_types.empty(), cli.gp_seed_noise == "archive");
        if (dimer_seed.seeded) {
            if (auto* model = atomic_dimer.getGPRModel()) {
                try {
                    if (gpr::io::applyTrainedGpState(
                            *model,
                            gpr::io::loadTrainedGpState(dimer_seed.file),
                            model->getAtomsConfig(), true))
                        atomic_dimer.preserveSeedKernel();
                    else
                        std::cerr << "saved GP kernel does not match this "
                                     "search; seed observations were loaded\n";
                } catch (const std::exception& error) {
                    std::cerr << error.what() << '\n';
                    return 2;
                }
            }
        }
        if (cli.gp_seed_noise == "archive" && !has_seed_kernel) {
            std::cerr << "Error: archive noise requires a compatible seed "
                         "kernel with a positive recorded variance.\n";
            return 1;
        }
        if (!cli.gp_fit_only.empty()) {
            if (cli.gp_fit_warm_start && !has_seed_kernel) {
                std::cerr
                    << "Error: a warm fit requires a compatible seed kernel.\n";
                return 2;
            }
            const int status = fitSeededObservations(
                atomic_dimer, cli.gp_fit_only, cli.gp_fit_warm_start,
                cli.gp_fit_full_data);
            return status;
        }
#ifdef USE_READCON_DB
        // Every accurate acquisition outlives the active training set:
        // the corpus records what the oracle paid for, so FPS subsets
        // and restarts stay non-destructive. Same contract as gprn.
        std::unique_ptr<gpr::neb::ObservationArchive> observation_archive;
        if (shouldReportProcessStatus() &&
            cli.gp_observation_archive != "off" && !archive_z.empty()) {
            std::string archive_dir = cli.gp_observation_archive;
            if (archive_dir == "auto") {
                const auto slash = cli.pos_file.find_last_of('/');
                archive_dir = (slash == std::string::npos
                                   ? std::string(".")
                                   : cli.pos_file.substr(0, slash)) +
                              "/obs-archive";
            }
            // A mismatched library is an error, not a disabled archive.
            ::gpr::readcon_db_abi::requireCompatibleLibrary();
            try {
                observation_archive =
                    std::make_unique<gpr::neb::ObservationArchive>(
                        archive_dir, archive_z, archive_box);
                atomic_dimer.setObservationArchive(observation_archive.get());
            } catch (const std::exception& e) {
                std::cerr << "observation archive disabled: " << e.what()
                          << std::endl;
            }
        }
        attachDimerTraceCorpus(cli, atomic_dimer);
#endif

        ::gpr::rgpot_abi::requireCompatibleLibrary();
        const bool oracle_plugin =
            !cli.potential_params.empty() || !cli.potential_payload.empty();
        const pot::OraclePathChoice oracle_choice = pot::selectOraclePath(
            cli.oracle_path, cli.potential, oracle_plugin);
        if (shouldReportProcessStatus()) {
            std::cout << pot::formatOraclePath(oracle_choice, cli.potential)
                      << "\n";
        }
        pot::recordOraclePath(oracle_choice);
        auto native_request = gpr::cli::potentialRequest(cli);
        if (oracle_choice.engine) {
            pot::EngineRequest request;
            request.potential = cli.potential;
            request.model_path = native_request.model_path;
            request.device = native_request.device;
            request.task_name = native_request.task_name;
            request.charge = native_request.charge;
            request.spin = native_request.spin;
            request.potential_config = native_request.config;
            request.library = cli.potential_library;
            request.engine_dir = cli.engine_dir;
            request.params_path = cli.potential_params;
            request.params_payload = cli.potential_payload;
            request.plugin_name = cli.plugin_name;
            request.cpmd_scf_max_iter = cli.cpmd_scf_max_iter;
            request.cpmd_scf_convergence = cli.cpmd_scf_convergence;
            request.cp2k_max_scf = cli.cp2k_max_scf;
            request.cp2k_eps_scf = cli.cp2k_eps_scf;
            request.lammps_params_path = cli.lammps_params;
            // The reporting rank hashes the model on a worker thread while
            // the engine loads it; the other ranks state no digest.
            const bool reporting = shouldReportProcessStatus();
            std::shared_future<std::string> model_digest;
            if (reporting)
                model_digest = pot::startModelDigest(request.model_path);
            pot::configureRgpotRuntime(native_request);
            std::string engine_error;
            pot::EngineBinding binding;
            std::shared_ptr<pot::EnginePotential> engine = pot::openEngine(
                request, engine_error, &binding, cli.linalg_threads);
            if (!engine) {
                std::cerr << "Error: oracle path engine: " << engine_error
                          << "\n";
                return 1;
            }
            if (reporting) {
                const pot::EngineReport engine_report =
                    pot::reportEngine(*engine, binding, model_digest.get());
                std::cout << pot::formatEngineReport(engine_report) << "\n";
                pot::recordEngineProvenance(engine_report);
            }
            auto potential = pot::EnginePotential::wrap(engine);
            executeDimerSearch(atomic_dimer, potential, cli, validation_cell,
                               oracle_stencil_ok);
        } else {
#ifdef USE_CAPNP
            if (native_request.potential == "nwchem" &&
                native_request.config.empty()) {
                const NwchemNormalizedRecipe recipe =
                    normalizeNwchemRecipe(cli);
                ::capnp::MallocMessageBuilder message;
                auto params =
                    message.initRoot<::PotentialConfig>().initNwchem();
                params.setBasis(cli.nwchem_basis);
                params.setTheory(recipe.theory);
                params.setScfType(recipe.scf_type);
                params.setCharge(cli.nwchem_charge);
                params.setMultiplicity(cli.nwchem_multiplicity);
                if (!recipe.dft_input_block.empty())
                    params.initInputBlocks(1).set(0, recipe.dft_input_block);
                auto words = capnp::messageToFlatArray(message);
                const auto bytes = words.asBytes();
                native_request.config.assign(bytes.begin(), bytes.end());
            }
#endif
#if defined(RGPOT_HAS_METATOMIC) || defined(RGPOT_HAS_UMA)
            if (native_request.potential == "uma" ||
                native_request.potential == "omol" ||
                native_request.potential == "metatomic")
                pot::configureRgpotRuntime(native_request);
#endif
            std::shared_ptr<rgpot::PotentialBase> backend =
                pot::makeRgpotPotential(native_request);
            auto potential =
                pot::PotentialWrapper::from_rgpot(std::move(backend));
            if (gpr::priors::priorMeanRepeatsOracle(atomic_dimer.atoms_config,
                                                    cli.gp_prior_mean_potential,
                                                    cli.potential, potential)) {
                std::cerr << "Error: --gp-prior-mean-potential agrees with "
                             "the oracle on the reactant, so the residual "
                             "carries no information\n";
                return 1;
            }
            executeDimerSearch(atomic_dimer, potential, cli, validation_cell,
                               oracle_stencil_ok);
        }
    } else {
        if (cli.potential_set) {
            std::cerr << "Error: --potential requires --pos\n";
            return 1;
        }
        // Legacy CuH2 path (no --pos)
#ifdef GPRD_HAS_RGPOT_CUH2
        setUpProblemCuH2(atomic_dimer, cli.gp_nonperiodic,
                         cli.max_outer_iterations);
        applyGpCliOptions(cli, atomic_dimer);
        applyDimerCliOptions(cli, atomic_dimer);
        const bool has_seed_kernel =
            applySeedKernel(nullableCStr(cli.gp_seed_archive), atomic_dimer,
                            false, cli.gp_seed_noise == "archive");
        if (cli.gp_seed_noise == "archive" && !has_seed_kernel) {
            std::cerr << "Error: archive noise requires a compatible seed "
                         "kernel with a positive recorded variance.\n";
            return 1;
        }
#ifdef USE_READCON_DB
        attachDimerTraceCorpus(cli, atomic_dimer);
#endif
        gprd::detail::CuH2Pot cuh2;
        auto potential = pot::PotentialWrapper::from_rgpot(cuh2);
        try {
            executeDimerSearch(atomic_dimer, potential, cli, validation_cell,
                               oracle_stencil_ok);
        } catch (const std::exception& ex) {
            std::cerr << "Error: potential evaluation failed: " << ex.what()
                      << '\n';
            return 2;
        }
#else
        if (cli.max_outer_iterations > 0)
            std::cerr << "Error: --max-outer-iterations applies on a dimer "
                         "search. This build has no legacy CuH2 path; pass "
                         "--pos.\n";
        else
            std::cerr << "Error: legacy CuH2 path requires rgpot CuH2Pot.hpp; "
                         "pass --pos for other potentials\n";
        return 1;
#endif
    }

    const int search_exit_code = atmd::convergenceExitCode(atomic_dimer);
    const int exit_code = search_exit_code == EXIT_SUCCESS && !oracle_stencil_ok
                              ? 2
                              : search_exit_code;
    if (tracking_run) {
        auto& t = *tracking_run;
        t.logMetric("search.oracle_total", atomic_dimer.getTotalForceCalls());
        t.logMetric("search.outer_iterations", atomic_dimer.getIterations());
        t.logMetric("search.converged", exit_code == EXIT_SUCCESS ? 1.0 : 0.0);
        t.logMetric("search.final_energy_ev", atomic_dimer.getFinalEnergy());
        t.logMetric("search.final_force",
                    atomic_dimer.getFinalForceNormForConvergence());
        t.logMetric("search.final_curvature", atomic_dimer.getFinalCurvature());
        t.setTag("search.converged", exit_code == EXIT_SUCCESS ? "yes" : "no");
        t.finish(gpr::track::MlflowRun::Status::Finished);
        gpr::track::setActiveRun(nullptr);
    }
    if (!oracle_stencil_ok && shouldReportProcessStatus() &&
        atomic_dimer.getRelaxationTerminationReason() !=
            atmd::DimerRelaxationTerminationReason::WallClockLimit)
        std::cerr << "Error: Cartesian stencil does not certify a first-order "
                     "saddle\n";
    if (search_exit_code != EXIT_SUCCESS && shouldReportProcessStatus()) {
        std::cerr << "Error: dimer search did not converge after "
                  << atomic_dimer.getIterations()
                  << " relaxation phases; final convergence force = "
                  << atomic_dimer.getFinalForceNormForConvergence() << '\n';
    }

    if (shouldReportProcessStatus()) {
        // Where the host time went, from the model's phase timers, in the
        // band driver's format: the hyperparameter objective, the
        // factorizations of the conditioned model, the predictions, the
        // residual model, and the oracle, so a campaign's breakdown closes.
        const auto phase_totals = gpr::PhaseTimers::runTotals();
        std::cout << "communication_seconds="
                  << phase_totals.communication_seconds << "\n";
        std::cout << "GP phase times: objective "
                  << phase_totals.objective_seconds << "s across "
                  << phase_totals.objective_count << " evaluations (assembly "
                  << phase_totals.assembly_seconds << "s, gradient "
                  << phase_totals.gradient_seconds << "s); factorization "
                  << phase_totals.factorization_seconds << "s across "
                  << phase_totals.factorization_count << " (cholesky "
                  << phase_totals.cholesky_seconds << "s); predict "
                  << phase_totals.predict_seconds << "s across "
                  << phase_totals.predict_count << " (variance "
                  << phase_totals.variance_seconds << "s across "
                  << phase_totals.variance_count << "); residual "
                  << phase_totals.residual_seconds << "s, correction "
                  << phase_totals.correction_seconds << "s, conditioning "
                  << phase_totals.condition_seconds << "s, subset "
                  << phase_totals.subset_seconds << "s, support "
                  << phase_totals.support_seconds << "s (refit "
                  << phase_totals.support_refit_seconds << "s), projection "
                  << (phase_totals.projection_assembly_seconds +
                      phase_totals.projection_factor_seconds +
                      phase_totals.projection_cross_seconds +
                      phase_totals.projection_solve_seconds +
                      phase_totals.projection_schur_seconds)
                  << "s across " << phase_totals.projection_count << ", oracle "
                  << phase_totals.oracle_seconds << "s\n";
        std::cout << "GP fit partition: setup " << phase_totals.setup_seconds
                  << "s, cache " << phase_totals.cache_seconds
                  << "s, descriptor " << phase_totals.descriptor_seconds
                  << "s, posterior " << phase_totals.posterior_seconds
                  << "s, curvature " << phase_totals.curvature_seconds
                  << "s, energy " << phase_totals.energy_seconds
                  << "s, optimizer schedule " << phase_totals.schedule_seconds
                  << "s\n";
#ifdef GPR_LINALG_KOKKOS
#define GPR_DEVICE_STRINGIFY_(x) #x
#define GPR_DEVICE_STRINGIFY(x) GPR_DEVICE_STRINGIFY_(x)
        // Whether the GP ran on the device: fits conditioned there against
        // fits that fell back to the host, and what crossed the boundary.
        std::cout << gpr::DeviceResidency::report(
                         GPR_DEVICE_STRINGIFY(GPR_KOKKOS_EXECUTION_KIND))
                  << "\n";
#undef GPR_DEVICE_STRINGIFY
#undef GPR_DEVICE_STRINGIFY_
#endif
        gpr::cite::please_cite(gpr::cite::CiteKey::GprDimer);
        gpr::cite::emit_citations(std::cerr, {}, cli.no_cite);
    }
    // MpiLifetime finalizes after this frame releases its communicators.
    if (gp_state_write_failed && exit_code == EXIT_SUCCESS) return EXIT_FAILURE;
    return exit_code;
}

int driverMain(int argc, char** argv)
{
    // An exception that escapes the driver ends the run with its message
    // and exit status 1, not std::terminate's abort and core dump.
    try {
        return runGprd(argc, argv);
    } catch (const std::exception& error) {
        return gpr::reportFatal("gprd", error.what());
    } catch (...) {
        return gpr::reportFatal("gprd", "unknown exception");
    }
}

}  // namespace gprd::driver
