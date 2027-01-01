// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>
#include <stdexcept>
#include <string>

#include "drivers/gprd/Gprd.h"
#include "gpr/ml/RgminOpt.h"
#include "managers/io/TomlConfigLoader.h"

namespace gprd::driver {

bool rgminMethodFromArg(std::string_view name, rgmin_method_t& out)
{
    if (name.find('\0') != std::string_view::npos) return false;
    const std::string spelling(name);
    rgmin_method_t parsed{};
    if (!funcmin::RgminOpt::methodFromName(spelling.c_str(), parsed))
        return false;
    if (parsed == RGMIN_PSO) return false;
    out = parsed;
    return true;
}

void applyHyperparameterMode(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    if (cli.hyperparameter_mode.empty() || !dimer.getGPRModel()) return;
    if (cli.hyperparameter_mode == "map_lbfgs" ||
        cli.hyperparameter_mode == "lbfgs" || cli.hyperparameter_mode == "bb") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::MAP_LBFGS);
    } else if (cli.hyperparameter_mode == "scg") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::SCG);
    } else if (cli.hyperparameter_mode == "inla") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::INLA);
    } else if (cli.hyperparameter_mode == "rgmin_scg") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::RGMIN_SCG);
    } else if (cli.hyperparameter_mode.rfind("rgmin:", 0) == 0) {
        rgmin_method_t m{};
        const std::string name = cli.hyperparameter_mode.substr(6);
        if (!rgminMethodFromArg(name, m)) {
            throw std::runtime_error(
                "unknown rgmin method in --hyperparameter-mode: " + name);
        }
        dimer.getGPRModel()->setRgminMethod(m);
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    } else {
        throw std::invalid_argument("unknown --hyperparameter-mode value: " +
                                    cli.hyperparameter_mode);
    }
}

gpr::HyperparameterObjectiveMode parseHyperparameterObjectiveMode(
    const std::string& objective)
{
    if (objective == "loo" || objective == "loocv" || objective == "loo_cv") {
        return gpr::HyperparameterObjectiveMode::LOO;
    }
    if (objective == "local-loo" || objective == "local_loo") {
        return gpr::HyperparameterObjectiveMode::LOCAL_LOO;
    }
    return gpr::HyperparameterObjectiveMode::NLML;
}

gpr::GPModelProfile parseModelProfile(const std::string& profile)
{
    if (profile == "chemgp" || profile == "chem_gp" || profile == "CHEMGP") {
        return gpr::GPModelProfile::CHEMGP;
    }
    if (profile == "gprd_zbl" || profile == "gprd-zbl" ||
        profile == "GPRD_ZBL" || profile == "zbl") {
        return gpr::GPModelProfile::GPRD_ZBL;
    }
    if (profile == "extended" || profile == "EXTENDED")
        return gpr::GPModelProfile::EXTENDED;
    throw std::invalid_argument("unknown --gp-model-profile value: " + profile);
}

void applyGpCliOptions(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    auto* gp = dimer.getGPRModel();
    if (!gp) return;
    const gpr::PairCutoff validate_cutoff(cli.gp_pair_cutoff,
                                          cli.gp_pair_cutoff_width);
    if (dimer.atoms_config.pair_cutoff != cli.gp_pair_cutoff ||
        dimer.atoms_config.pair_cutoff_width != cli.gp_pair_cutoff_width) {
        dimer.atoms_config.pair_cutoff = cli.gp_pair_cutoff;
        dimer.atoms_config.pair_cutoff_width = cli.gp_pair_cutoff_width;
        gp->updateConfiguration(dimer.atoms_config);
    }

    // Runtime GP switches require the descriptor created by AtomicDimer
    // initialization on the self-owned path.
    if (!cli.uncertainty_mode.empty()) {
        if (cli.uncertainty_mode == "laplace") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        } else if (cli.uncertainty_mode == "laplace-slice" ||
                   cli.uncertainty_mode == "laplace_slice") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::LAPLACE_SLICE);
            gp->setUsePsisLaplace(cli.use_psis_laplace);
            gp->setUsePsisDeterministicGrid(cli.use_psis_deterministic);
            gp->setUseDeltaMethod(cli.use_delta_method);
        } else if (cli.uncertainty_mode == "eb") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::EB);
        } else if (cli.uncertainty_mode == "svgd") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::SVGD);
        } else if (cli.uncertainty_mode == "bma") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::BMA);
        } else if (cli.uncertainty_mode == "map") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::MAP);
        } else {
            throw std::invalid_argument("unknown --uncertainty-mode value: " +
                                        cli.uncertainty_mode);
        }
    }

    const gpr::HyperparameterObjectiveMode hyperparameter_objective =
        parseHyperparameterObjectiveMode(cli.hyperparameter_objective);
    if (cli.hssvd_dual_chop_tol > 0.0)
        gp->setHssvdDualChopTolerance(cli.hssvd_dual_chop_tol);
    if (cli.hssvd_dual_randomized_sketch > 0)
        gp->setHssvdDualRandomizedSketch(cli.hssvd_dual_randomized_sketch);
    gp->setHssvdDualLapackRrr(cli.hssvd_dual_lapack_rrr);
    if (cli.hssvd_local_active_set_size > 0)
        gp->setHssvdLocalActiveSetSize(cli.hssvd_local_active_set_size);
    if (cli.hssvd_local_posterior_active_set_size > 0)
        gp->setHssvdLocalPosteriorActiveSetSize(
            cli.hssvd_local_posterior_active_set_size);
    if (cli.disable_output_norm) gp->setDisableOutputNormalization(true);
    gp->setOutputScaleFloor(cli.output_scale_floor);
    gp->setPhysicalPriorMeans(cli.use_zbl_prior_mean, cli.use_ff_prior_mean,
                             cli.gp_prior_mean_potential);
    gpr::detail::validateRigidNullDeflationConfiguration(
        cli.use_rigid_null_deflation, cli.principled_nugget);
    if (!cli.principled_nugget) gp->setPrincipledNugget(false);
    if (!cli.use_rigid_null_deflation) gp->setRigidNullDeflation(false);
    gp->setRigidNullDeflation(cli.use_rigid_null_deflation);
    gp->setUseLsPrior(cli.ls_prior);
    gp->setUseLogNormalMagnPrior(cli.lognormal_magn_prior);
    if (!cli.gp_population_prior.empty()) {
        std::ifstream table(cli.gp_population_prior);
        gpr::priors::PopulationPrior population;
        if (!table || !population.read(table)) {
            std::cerr << "Error: population prior table unreadable: "
                      << cli.gp_population_prior << "\n";
            std::exit(2);
        }
        gp->setPopulationPrior(std::move(population));
    }
    if (cli.theta_shift_skip_tol > 0.0) {
        gp->setObjectiveStationaritySkipThreshold(cli.theta_shift_skip_tol);
    }
    gp->setObjectiveStationaritySkipAuto(cli.theta_shift_skip_auto);
    gp->setVarianceSubsetConfigurations(std::max(0, cli.gp_variance_subset));
    gp->setVarianceSubsetFootprint(cli.gp_variance_subset < 0);
    gp->setAnnealStage(
        cli.gp_anneal_stage,
        static_cast<std::size_t>(std::max(0, cli.gp_anneal_budget)),
        static_cast<std::size_t>(std::max(1, cli.gp_anneal_replicas)),
        static_cast<std::size_t>(std::max(0, cli.gp_anneal_every)),
        0u);  // gprd has no seed flag: one deterministic stage
    if (cli.profile_energy_split) gp->setProfileEnergySplit(true);
    if (cli.profile_gradient_split) gp->setProfileGradientSplit(true);

    // The profile supplies defaults; explicit objective and factorization
    // choices apply to the resulting model, as in the NEB entry point.
    // The RFF count is uncertainty-mode-agnostic: the cutoff-gated
    // replacement serves the mean and the variance for every arm, and
    // the default arm is MAP, which is what an omitted --uncertainty-mode
    // leaves in place. Store the request before the profile. chemgp and
    // gprd_zbl clear a fixed count; automatic selection is put back after.
    if (cli.rff_features == -1) {
        if (!std::isfinite(cli.rff_force_tol_fraction) ||
            cli.rff_force_tol_fraction < 0.0 ||
            cli.rff_force_tol_fraction >= 1.0) {
            std::cerr << "--rff-force-tol-fraction must be in [0, 1)\n";
            std::exit(1);
        }
        gp->enableRFFFeatureSelection(cli.rff_force_tol_fraction);
    } else {
        gp->setRFFFeaturesRequested(cli.rff_features);
    }
    gp->setModelProfile(parseModelProfile(cli.model_profile));
    if (cli.rff_features == -1) {
        gp->enableRFFFeatureSelection(cli.rff_force_tol_fraction);
    }
    if (!cli.hyperparameter_objective.empty()) {
        gp->setHyperparameterObjectiveMode(hyperparameter_objective);
    }
    const bool objective_requires_hssvd =
        gp->getHyperparameterObjectiveMode() ==
        gpr::HyperparameterObjectiveMode::LOO;
    gp->setHssvdBackend(cli.use_hssvd || objective_requires_hssvd);
    gp->setPrincipledNugget(cli.principled_nugget);
    gp->setSubsetFailureEscalation(cli.subset_failure_escalation);
    gp->setRgminInitialLogMove(cli.gp_initial_log_move);
    gp->setRgminInitialLogMoveWholeSession(
        cli.gp_initial_log_move_whole_session);
    gp->setRgminWarmStart(cli.gp_map_warm_start);
    if (cli.scalapack_block_size > 0)
        gp->setScalapackBlockSize(cli.scalapack_block_size);
    if (cli.scalapack_nprow > 0) gp->setScalapackNprow(cli.scalapack_nprow);
    gp->setSkipUnchangedSubsetFit(cli.skip_unchanged_subset_fit);
    gp->setKappaMax(cli.kappa_max);
    gp->setHssvdObjectiveContractions(cli.use_hssvd_objective_contractions ||
                                      objective_requires_hssvd);
    gp->setActivePosteriorRefits(cli.gp_active_posterior);
    gp->setEnvironmentResidualDescriptor(
        gpr::GaussianProcessRegression::environmentResidualDescriptorFromName(
            cli.gp_environment_residual_descriptor));
    gp->setEnvironmentResiduals(cli.gp_environment_residuals);
    gp->setMetricKernel(
        gpr::GaussianProcessRegression::metricKernelChartFromName(
            cli.gp_metric_kernel),
        cli.gp_metric_kernel_only);
    gp->setAtomicEnvironmentModel(cli.gp_atomic_environments);
    gp->setAdditivePairResiduals(cli.gp_additive_pair_residuals);
    gp->setLengthScaleSeedChemicalFloor(cli.gp_ls_seed_chemical_floor);
    gp->setPriorMeanStatistic(cli.gp_prior_mean_statistic == "max"
                                  ? gpr::PriorMeanStatistic::Maximum
                                  : gpr::PriorMeanStatistic::Mean);
    // Keyed on the effective objective after the profile: the
    // trailing-noise gradient lives in the NLML paths only.
    gp->getLikGaussian().setOptimizeSigma2(
        cli.learn_noise && gp->getHyperparameterObjectiveMode() ==
                               gpr::HyperparameterObjectiveMode::NLML);
    gp->setRobustNu(cli.robust_nu);
    if (cli.variance_convention == "latent") {
        gp->setVarianceConvention(
            gpr::GaussianProcessRegression::VarianceConvention::Latent);
    } else if (cli.variance_convention == "predictive") {
        gp->setVarianceConvention(
            gpr::GaussianProcessRegression::VarianceConvention::Predictive);
    } else {
        std::cerr << "Unknown value for --gp-variance-convention: '"
                  << cli.variance_convention << "'\n";
        std::exit(1);
    }

    applyHyperparameterMode(cli, dimer);
    if (cli.preset == "otgpd") dimer.setOtgpdSearch(true);
}

/// Start the dimer's kernel from the band that placed the guess: the
/// band writes kernel.txt beside its observation archive; a matching
/// lengthscale vector (same atom types) is taken over together with the
/// signal and constant variances. The noise policy selects the archive or
/// the destination profile's physical likelihood variance.
bool applySeedKernel(const char* seed_archive_dir, atmd::AtomicDimer& dimer,
                     bool require_identity, bool preserve_source_noise)
{
    if (!seed_archive_dir || !*seed_archive_dir) return false;
    gpr::GaussianProcessRegression* gp = dimer.getGPRModel();
    if (!gp) return false;
    std::ifstream in(std::string(seed_archive_dir) + "/kernel.txt");
    if (!in) return false;
    if (!gpr::io::readSeedKernel(in, *gp, dimer.atoms_config, require_identity,
                                 preserve_source_noise)) {
        std::cerr << "Seed kernel is incompatible with the atomic model: "
                  << seed_archive_dir << "/kernel.txt\n";
        return false;
    }
    dimer.preserveSeedKernel();
    const auto& cov = gp->getSexpAtCovarianceFunction();
    std::cerr << "Seed kernel from " << seed_archive_dir
              << "/kernel.txt: magnSigma2=" << cov.getMagnSigma2()
              << " lengthscales=" << cov.getLengthScaleRef().size()
              << " physical_noise=" << gp->getSigma2() << " noise_policy="
              << (preserve_source_noise ? "archive" : "destination")
              << std::endl;
    return true;
}

gpr::optim::SecantHessianConfig secantConfigFromCli(const CliArgs& cli)
{
    gpr::optim::SecantHessianConfig config;
    if (cli.secant_hessian_method == "bfgs")
        config.method = gpr::optim::SecantHessianMethod::BFGS;
    else if (cli.secant_hessian_method == "sr1")
        config.method = gpr::optim::SecantHessianMethod::SR1;
    else if (cli.secant_hessian_method == "bofill")
        config.method = gpr::optim::SecantHessianMethod::Bofill;
    else
        throw std::invalid_argument(
            "--secant-hessian-method requires bfgs, sr1, or bofill");
    if (!std::isfinite(cli.secant_consistency_tolerance) ||
        cli.secant_consistency_tolerance < 0.0)
        throw std::invalid_argument(
            "--secant-consistency-tolerance must be finite and nonnegative");
    if (!std::isfinite(cli.secant_fd_step) || !(cli.secant_fd_step > 0.0))
        throw std::invalid_argument(
            "--secant-fd-step must be finite and positive");
    config.consistency_check = cli.secant_hessian_consistency;
    config.quadratic_prior_mean = cli.secant_quadratic_mean;
    config.seed_curvature = cli.secant_seed_curvature;
    config.consistency_relative_tolerance = cli.secant_consistency_tolerance;
    config.finite_difference_step = cli.secant_fd_step;
    return config;
}

void applyDimerCliOptions(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    dimer.setSecantHessianConfig(secantConfigFromCli(cli));
    dimer.setMaxWallSeconds(cli.max_wall_seconds);
    dimer.setMaxObservations(cli.gp_max_observations);
    if (cli.converged_force > 0.0)
        dimer.setConvergenceForce(cli.converged_force);
    dimer.setOracleBatchChunk(cli.oracle_batch_chunk);
    // An automatic selection preserves the norm from the parameter file.
    try {
        if (const auto norm =
                gpr::io::parseForceNormOption(cli.convergence_force_norm))
            dimer.setConvergenceForceNorm(static_cast<int>(*norm));
    } catch (const std::invalid_argument& err) {
        std::cerr << "Error: " << err.what() << "\n";
        std::exit(2);
    }
    if (cli.variance_accept_tau > 0.0) {
        dimer.setVarianceAcceptTau(cli.variance_accept_tau);
    }
    if (cli.variance_accept_tau_relative > 0.0) {
        dimer.setVarianceAcceptTauRelative(cli.variance_accept_tau_relative);
    } else if (cli.variance_accept_tau_relative < 0.0 &&
               (cli.use_psis_laplace || cli.use_delta_method) &&
               (cli.uncertainty_mode == "laplace-slice" ||
                cli.uncertainty_mode == "laplace_slice")) {
        dimer.setVarianceAcceptTauRelative(1.0e-5);
    }
    if (cli.dimer_imspe_soft_threshold > 0.0) {
        atmd::AtomicDimer::VarianceGateConfig vg =
            dimer.getVarianceGateConfig();
        vg.imspe_soft_threshold = cli.dimer_imspe_soft_threshold;
        dimer.setVarianceGateConfig(vg);
    }
    if (cli.dimer_imspe_history_size >= 0) {
        atmd::AtomicDimer::VarianceGateConfig vg =
            dimer.getVarianceGateConfig();
        vg.imspe_history_size = std::max(0, cli.dimer_imspe_history_size);
        dimer.setVarianceGateConfig(vg);
    }
    if (cli.dimer_pre_oracle_emd_near_skip) {
        atmd::AtomicDimer::VarianceGateConfig vg =
            dimer.getVarianceGateConfig();
        vg.pre_oracle_emd_near_skip = cli.dimer_pre_oracle_emd_near_skip;
        dimer.setVarianceGateConfig(vg);
    }
    const bool use_hssvd_analytic_curvature =
        cli.dimer_hssvd_analytic_curvature >= 0
            ? cli.dimer_hssvd_analytic_curvature != 0
            : cli.use_hssvd;
    if (cli.eval_image1_each_phase >= 0)
        dimer.setEvaluateImage1EachPhase(cli.eval_image1_each_phase != 0);
    else if (cli.use_hssvd)
        dimer.setEvaluateImage1EachPhase(gpr::defaultDimerImage1EachPhase(
            cli.use_hssvd, use_hssvd_analytic_curvature));
    dimer.setUseHssvdAnalyticCurvature(use_hssvd_analytic_curvature);
    if (cli.use_sella_internal_set)
        dimer.setUseSellaInternal(cli.use_sella_internal);
    // A requested Cartesian stencil owns terminal index recovery. Its full
    // Hessian and weak-mode refinements decide acceptance in execute_search;
    // measuring a projected Hessian first duplicates oracle evaluations.
    dimer.setRejectHigherIndexSurrogateConvergence(cli.dimer_index_recovery);
    dimer.setSaddleEnergyFloor(cli.dimer_energy_floor);
    dimer.setExternalTerminalCertificate(!cli.oracle_stencil_output.empty());
    {
        gpr::optim::VibrationalStencil mode =
            gpr::optim::VibrationalStencil::Full;
        if (!gpr::optim::parseVibrationalStencil(cli.vibrational_stencil,
                                                 mode)) {
            std::cerr << "Error: --vibrational-stencil requires full, "
                         "vibrational, or lanczos\n";
            std::exit(2);
        }
        dimer.setVibrationalStencil(mode);
    }
    dimer.setIndexFrequencyResolution(cli.dimer_index_frequency_resolution);
    // UA-Dimer: rotate against the surrogate's force-variance metric.
    dimer.setKappaDimer(cli.dimer_kappa_beta);
    dimer.setUncertaintyAwareRotation(cli.uncertainty_aware_rotation);
    dimer.setProjectMeasuredRotations(cli.dimer_project_rotations);
    if (cli.profile_dimer_times) dimer.setProfileDimerTimes(true);
}

#ifdef USE_READCON_DB
void attachDimerTraceCorpus(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    if (!shouldReportProcessStatus()) return;
    if (cli.gp_dimer_trace == "off" || cli.gp_dimer_trace.empty()) return;
    std::string dir = cli.gp_dimer_trace;
    if (dir == "auto") {
        const auto slash = cli.pos_file.find_last_of('/');
        dir = (slash == std::string::npos ? std::string(".")
                                          : cli.pos_file.substr(0, slash)) +
              "/dimer-trace";
    }
    try {
        dimer.setTraceCorpus(dir);
    } catch (const std::exception& e) {
        std::cerr << "dimer trace corpus disabled: " << e.what() << std::endl;
    }
}

#endif

bool isNwchemDftTheory(const std::string& theory)
{
    return theory == "dft" || theory == "sodft" || theory == "b3lyp" ||
           theory == "blyp" || theory == "pbe0" || theory == "pbe" ||
           theory == "hf" || theory == "svwn";
}

bool isNwchemHfScfType(const std::string& scf_type)
{
    return scf_type == "rhf" || scf_type == "uhf" || scf_type == "rohf" ||
           scf_type.empty();
}

NwchemNormalizedRecipe normalizeNwchemRecipe(const CliArgs& cli)
{
    NwchemNormalizedRecipe out;
    out.theory = cli.nwchem_theory;
    out.scf_type = cli.nwchem_scf_type;
    out.xc = cli.nwchem_dft_xc;

    if (isNwchemDftTheory(out.theory) && !out.xc.empty()) {
        if (isNwchemHfScfType(out.scf_type)) out.scf_type = out.xc;
    } else if (isNwchemDftTheory(out.theory) && out.xc.empty() &&
               !isNwchemHfScfType(out.scf_type)) {
        out.xc = out.scf_type;
    } else if (!isNwchemDftTheory(out.theory) && out.theory == "scf" &&
               !out.xc.empty()) {
        out.theory = "dft";
        if (isNwchemHfScfType(out.scf_type)) out.scf_type = out.xc;
    }

    if (out.theory == "dft" || out.theory == "sodft" || !out.xc.empty()) {
        const std::string xc_out =
            !out.xc.empty()
                ? out.xc
                : (!isNwchemHfScfType(out.scf_type) ? out.scf_type
                                                    : std::string("b3lyp"));
        std::string block = "dft\n  xc " + xc_out + "\n  iterations 200\n";
        if (cli.nwchem_multiplicity > 1) block += "  odft\n";
        if (cli.nwchem_dft_energy_convergence > 0.0) {
            block += "  convergence energy " +
                     std::to_string(cli.nwchem_dft_energy_convergence) + "\n";
        }
        block += "end\n";
        out.dft_input_block = std::move(block);
        if (out.xc.empty()) out.xc = xc_out;
    }
    return out;
}

// The host eigensolver is Eigen's self-adjoint solver. This oracle still
// clears the historical dual-RRR flag.
void applyNwchemSafeGpDefaults(CliArgs& cli)
{
    if (cli.potential != "nwchem") return;
    cli.hssvd_dual_lapack_rrr = false;
}

void applyOtgpdCliDefaults(CliArgs& cli)
{
    const auto refuse = [](bool conflict, const char* flag) {
        if (conflict)
            throw std::invalid_argument(std::string(flag) +
                                        " conflicts with --preset otgpd");
    };
    if (cli.model_profile_provided) {
        bool published_profile = false;
        try {
            published_profile = parseModelProfile(cli.model_profile) ==
                                gpr::GPModelProfile::GPRD_ZBL;
        } catch (const std::invalid_argument&) {
            published_profile = false;
        }
        refuse(!published_profile, "--gp-model-profile");
    }
    refuse(cli.use_hssvd_provided && cli.use_hssvd, "--gp-hssvd");
    refuse(cli.gp_max_observations_provided && cli.gp_max_observations != 0,
           "--gp-max-observations");
    refuse(cli.dimer_index_recovery_provided && cli.dimer_index_recovery,
           "--dimer-index-recovery");
    refuse(cli.principled_nugget_provided && cli.principled_nugget,
           "--principled-nugget");
    refuse(cli.ls_prior_provided && cli.ls_prior, "--ls-prior");
    refuse(
        cli.subset_failure_escalation_provided && cli.subset_failure_escalation,
        "--gp-subset-failure-escalation");
    refuse(!cli.hyperparameter_mode.empty() && cli.hyperparameter_mode != "scg",
           "--hyperparameter-mode");
    refuse(!cli.hyperparameter_objective.empty() &&
               parseHyperparameterObjectiveMode(cli.hyperparameter_objective) !=
                   gpr::HyperparameterObjectiveMode::NLML,
           "--hyperparameter-objective");
    refuse(!cli.curvature_mode.empty() && cli.curvature_mode != "exact",
           "--curvature-mode");
    refuse(!cli.uncertainty_mode.empty() && cli.uncertainty_mode != "map",
           "--uncertainty-mode");
    refuse(cli.theta_shift_skip_auto, "--theta-shift-skip-auto");
    refuse(cli.theta_shift_skip_tol > 0.0, "--theta-shift-skip-tol");
    refuse(cli.skip_unchanged_subset_fit, "--gp-skip-unchanged-subset-fit");
    refuse(cli.gp_anneal_stage, "--gp-anneal-stage");
    refuse(cli.rff_features != 0, "--rff-features");
    refuse(cli.learn_noise, "--gp-learn-noise");
    refuse(cli.use_zbl_prior_mean, "--gp-zbl-prior-mean");
    refuse(cli.use_ff_prior_mean, "--gp-ff-prior-mean");
    refuse(cli.lognormal_magn_prior, "--gp-lognormal-magn-prior");
    refuse(!cli.gp_population_prior.empty(), "--gp-population-prior");
    refuse(cli.gp_active_posterior, "--gp-active-posterior");
    refuse(cli.gp_atomic_environments, "--gp-atomic-environments");
    refuse(cli.gp_environment_residuals, "--gp-environment-residuals");
    refuse(cli.gp_additive_pair_residuals, "--gp-additive-pair-residuals");
    refuse(cli.gp_metric_kernel != "off", "--gp-metric-kernel");
    refuse(!cli.gp_environment_types.empty(), "--gp-environment-types");
    refuse(cli.gp_pair_cutoff != 0.0, "--gp-pair-cutoff");
    refuse(cli.use_rigid_null_deflation, "--gp-rigid-null-deflation");
    refuse(cli.robust_nu > 0.0, "--gp-robust-nu");
    refuse(cli.secant_quadratic_mean, "--secant-quadratic-mean");
    refuse(cli.secant_seed_curvature, "--secant-seed-curvature");
    refuse(cli.secant_hessian_consistency, "--secant-hessian-consistency");
    refuse(cli.uncertainty_aware_rotation, "--uncertainty-aware-rotation");
    refuse(cli.variance_accept_tau > 0.0, "--variance-accept-tau");
    refuse(cli.variance_accept_tau_relative > 0.0,
           "--variance-accept-tau-relative");
    refuse(cli.dimer_imspe_soft_threshold > 0.0,
           "--dimer-imspe-soft-threshold");
    refuse(cli.dimer_pre_oracle_emd_near_skip,
           "--dimer-pre-oracle-emd-near-skip");
    refuse(cli.dimer_hssvd_analytic_curvature > 0,
           "--dimer-hssvd-analytic-curvature");
    refuse(cli.gp_seed_con_forces, "--gp-seed-con-forces");
    refuse(cli.gp_seed_noise == "archive", "--gp-seed-noise");
    refuse(cli.dimer_kappa_beta != 0.0, "--dimer-kappa-beta");
    refuse(!cli.gp_seed_archive.empty(), "--gp-seed-archive");
    refuse(!cli.gp_init.empty(), "--gp-init");
    refuse(!cli.restart.empty(), "--restart");
    refuse(!cli.gp_fit_only.empty(), "--gp-fit-only");
    refuse(cli.gp_fit_warm_start, "--gp-fit-warm-start");
    refuse(cli.gp_fit_full_data, "--gp-fit-full-data");
    refuse(cli.gp_fit_check_gradient, "--gp-fit-check-gradient");
    refuse(cli.eval_image1_each_phase > 0, "--eval-image1-each-phase");
    refuse(cli.gp_map_warm_start, "--gp-map-warm-start");
    refuse(cli.gp_metric_kernel_only, "--gp-metric-kernel-only");
    refuse(cli.gp_ls_seed_chemical_floor, "--gp-ls-seed-chemical-floor");
    refuse(cli.gp_prior_mean_statistic != "mean", "--gp-prior-mean-statistic");
    refuse(cli.output_scale_floor, "--gp-output-scale-floor");
    refuse(!cli.dimer_project_rotations, "--dimer-project-rotations");
    refuse(!std::isnan(cli.dimer_energy_floor), "--dimer-energy-floor");

    cli.model_profile = "gprd_zbl";
    cli.use_hssvd = false;
    cli.gp_max_observations = 0;
    cli.dimer_index_recovery = false;
    cli.principled_nugget = false;
    cli.ls_prior = false;
    cli.subset_failure_escalation = false;
}

void applyOtgpdParameters(gpr::InputParameters& parameters)
{
    parameters.dimer_sep.value = 0.01;
    parameters.method_rot.value = "LBFGS_alg";
    parameters.method_trans.value = "LBFGS_alg";
    parameters.param_trans.value[0] = 0.1;
    parameters.param_trans.value[1] = 0.05;
    parameters.rotation_removal_projection_threshold.value = 50000;
    parameters.T_dimer.value = 0.01;
    parameters.convergence_force_norm.value =
        static_cast<int>(ConvergenceNormType::L2_NORM);
    parameters.T_anglerot_init.value = 0.0873;
    parameters.num_iter_initrot.value = 6;
    parameters.T_anglerot_gp.value = 0.1;
    parameters.num_iter_rot_gp.value = 10;
    parameters.divisor_T_dimer_gp.value = 10;
    parameters.disp_max.value = 0.5;
    parameters.ratio_at_limit.value = 2.0 / 3.0;
    parameters.num_bigiter.value = 300;
    parameters.num_iter.value = 200;
    parameters.islarge_num_iter.value = 1;
    parameters.eval_image1.value = 0;
    // The published code ignored initrot_nogp and rotated on the GP.
    parameters.initrot_nogp.value = 0;
    parameters.use_prune.value = false;
    parameters.gp_sigma2.value = 1e-7;
    parameters.sigma2.value = 1e-5;
    parameters.jitter_sigma2.value = 0;
    parameters.prior_mu.value = 0;
    parameters.prior_s2.value = 1;
    parameters.optimization_alg.value = "SCG_opt";
    parameters.max_iter.value = 400;
    parameters.tolerance_func.value = 1e-2;
    parameters.tolerance_sol.value = 1e-2;
    parameters.lambda.value = 100;
    parameters.lambda_limit.value = 1e16;
    parameters.es_dist_metric.value = DistanceMetricType::EMD;
    parameters.es_threshold.value = 0.4;
    parameters.es_use_adaptive_threshold.value = true;
    parameters.es_t_min.value = 0.15;
    parameters.es_delta_explore.value = 0.35;
    parameters.es_half_life.value = 50;
    parameters.es_adaptive_A.value = 1.3;
    parameters.es_adaptive_floor.value = 0.25;
    parameters.fps_metric.value = DistanceMetricType::EMD;
    parameters.fps_history.value = 10;
}

}  // namespace gprd::driver
