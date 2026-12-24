// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>

#include "drivers/gprd/Gprd.h"

namespace gprd::driver {

// Argv only. The library type is xts::optimize::Method.
bool rgminMethodFromArg(std::string_view name, rgmin_method_t& out)
{
    if (name == "lbfgs") {
        out = RGMIN_LBFGS;
        return true;
    }
    if (name == "bfgs") {
        out = RGMIN_BFGS;
        return true;
    }
    if (name == "sr1") {
        out = RGMIN_SR1;
        return true;
    }
    if (name == "sr2") {
        out = RGMIN_SR2;
        return true;
    }
    if (name == "steepest") {
        out = RGMIN_STEEPEST;
        return true;
    }
    if (name == "adam") {
        out = RGMIN_ADAM;
        return true;
    }
    if (name == "bb") {
        out = RGMIN_BB;
        return true;
    }
    if (name == "fire") {
        out = RGMIN_FIRE;
        return true;
    }
    if (name == "fire2") {
        out = RGMIN_FIRE2;
        return true;
    }
    if (name == "dogleg") {
        out = RGMIN_DOGLEG;
        return true;
    }
    if (name == "polak_ribiere") {
        out = RGMIN_POLAK_RIBIERE;
        return true;
    }
    if (name == "fletcher_reeves") {
        out = RGMIN_FLETCHER_REEVES;
        return true;
    }
    if (name == "hestenes_stiefel") {
        out = RGMIN_HESTENES_STIEFEL;
        return true;
    }
    if (name == "dai_yuan") {
        out = RGMIN_DAI_YUAN;
        return true;
    }
    if (name == "conjugate_descent") {
        out = RGMIN_CONJUGATE_DESCENT;
        return true;
    }
    if (name == "hager_zhang") {
        out = RGMIN_HAGER_ZHANG;
        return true;
    }
    if (name == "liu_storey") {
        out = RGMIN_LIU_STOREY;
        return true;
    }
    if (name == "fr_pr") {
        out = RGMIN_FR_PR;
        return true;
    }
    return false;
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

int parseConvergenceForceNorm(const std::string& norm)
{
    if (norm.empty() || norm == "l2" || norm == "l2_norm" || norm == "l2Norm")
        return static_cast<int>(ConvergenceNormType::L2_NORM);
    if (norm == "linf" || norm == "linf_norm" || norm == "linfNorm")
        return static_cast<int>(ConvergenceNormType::LINF_NORM);
    if (norm == "max_force_on_atom" || norm == "maxForceOnAtom")
        return static_cast<int>(ConvergenceNormType::MAX_FORCE_ON_ATOM);
    throw std::invalid_argument("unknown convergence force norm: " + norm);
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
    gp->setUseZBLPriorMean(cli.use_zbl_prior_mean);
    gpr::detail::validateRigidNullDeflationConfiguration(
        cli.use_rigid_null_deflation, cli.principled_nugget);
    if (!cli.principled_nugget) gp->setPrincipledNugget(false);
    if (!cli.use_rigid_null_deflation) gp->setRigidNullDeflation(false);
    gp->setRigidNullDeflation(cli.use_rigid_null_deflation);
    gp->setUseFFPriorMean(cli.use_ff_prior_mean);
    gp->setPriorMeanPotential(cli.gp_prior_mean_potential);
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
    // Documented default auto leaves the norm this search already has:
    // the parameter file, or L2 when that file does not select one.
    if (!cli.convergence_force_norm.empty() &&
        cli.convergence_force_norm != "auto") {
        try {
            dimer.setConvergenceForceNorm(
                parseConvergenceForceNorm(cli.convergence_force_norm));
        } catch (const std::invalid_argument& err) {
            std::cerr << "Error: " << err.what() << "\n";
            std::exit(2);
        }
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
            std::cerr << "Error: --vibrational-stencil requires full or "
                         "vibrational\n";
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

}  // namespace gprd::driver
