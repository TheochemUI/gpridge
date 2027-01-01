// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>
#include <iostream>
#include <limits>

#include "drivers/gprd/Gprd.h"
#include "gpr/capi/gpridge_c.h"

namespace gprd::driver {

namespace {

constexpr auto colorScheme = Argum::defaultColorScheme();

BasicColorizer<char> colorizer(colorScheme);

}  // namespace

bool shouldReportProcessStatus()
{
    return gpr::MpiLifetime::worldRank() == 0;
}

#ifndef USE_CAPNP
[[maybe_unused]] bool hasBinaryConfigExtension(const char* path)
{
    if (path == nullptr) return false;
    const std::string config_path(path);
    constexpr const char* extension = ".bin";
    constexpr std::size_t extension_size = 4;
    return config_path.size() >= extension_size &&
           config_path.compare(config_path.size() - extension_size,
                               extension_size, extension) == 0;
}

#endif

[[maybe_unused]] const char* nullableCStr(const std::string& value) noexcept
{
    return value.empty() ? nullptr : value.c_str();
}

double parseCliDouble(std::string_view value)
{
    return gpr::cli::requireCliDouble(nullptr, value);
}

int parseCliInt(std::string_view value)
{
    return gpr::cli::requireCliInt(nullptr, value);
}

bool parseCliBool(std::string_view flag, std::string_view value)
{
    if (value == "true" || value == "1" || value == "yes" || value == "on")
        return true;
    if (value == "false" || value == "0" || value == "no" || value == "off")
        return false;
    throw std::invalid_argument(std::string(flag) +
                                " expects true or false, got '" +
                                std::string(value) + "'");
}

CliArgs parseCli(int argc, char** argv)
{
    CliArgs args;
    args.supplied_fields = gpr::cli::explicitFields(argc, argv);
    const char* progname = (argc ? argv[0] : "gprd");

    using namespace Argum;
    Parser parser;

    parser.add(Option("--training-product-library")
                   .argName("PATH|scheme2:ENGINE")
                   .help("Scheme II product for training matrices. Supply a "
                         "GPU library path or a CPU engine, scheme2:fp64 or "
                         "scheme2:int8 (options :moduli=N :bits=B "
                         ":provider=mkl|onednn|builtin :library=PATH).")
                   .handler([&](std::string_view value) {
                       args.training_product_library = value;
                   }));

    parser.add(Option("--predict-sum")
                   .argName("compensated|scheme1|scheme2|kernel_float")
                   .help("Predict product. compensated sums each TwoProductFMA "
                         "expansion and rounds once, and is the default. "
                         "scheme1 is Ozaki Scheme I, scheme2 is Ozaki Scheme "
                         "II, and kernel_float is the Scheme II product formed "
                         "with kernel_float vectors.")
                   .handler([](std::string_view value) {
                       const std::string text(value);
                       if (!gpr::linalg::selectPredictProduct(text.c_str())) {
                           throw std::invalid_argument(
                               "unknown --predict-sum " + text);
                       }
                   }));

    parser.add(
        Option("--help").help("show this help message and exit").handler([&]() {
            auto helpText = parser.formatHelp(progname);
            std::cout << colorizer.heading("gprd - Help") << "\n\n";
            std::cout << helpText;
            std::exit(0);
        }));

    parser.add(
        Option("--params")
            .argName("FILE")
            .help("Repeat the command stored in a resolved-parameter record. "
                  "The file is the only argument.")
            .handler([](std::string_view) {
                std::cerr << "Error: --params FILE is the whole command\n";
                std::exit(1);
            }));
    parser.add(
        Option("--version").help("print version information").handler([&]() {
            std::cout << gpr_build_report();
            std::exit(0);
        }));
    parser.add(
        Option("--no-cite")
            .help("suppress end-of-run citation banner on standard error "
                  "(GPRIDGE_NO_CITE=1 also suppresses it)")
            .handler([&]() { args.no_cite = true; }));

    parser.add(
        Option("--pos")
            .argName("FILE")
            .help("input positions file")
            .handler([&](std::string_view value) { args.pos_file = value; }));
    parser.add(Option("--config")
                   .argName("FILE")
                   .help("config/parameters file (.bin etc)")
                   .handler([&](std::string_view value) {
                       args.config_file = value;
                   }));
    parser.add(Option("--preset")
                   .argName("NAME")
                   .help("named dimer method; otgpd follows the published "
                         "OTGPD method with its GP fit, trust region and "
                         "campaign settings. Rotation, translation and the "
                         "SCG fit run on rgmin, so trajectories and "
                         "force-call counts can differ from the original "
                         "code. Rejects --config and listed conflicts such "
                         "as --gp-hssvd true. Requires --pos")
                   .handler([&](std::string_view value) {
                       if (value != "otgpd")
                           throw std::invalid_argument(
                               "unknown --preset value: " + std::string(value));
                       args.preset = std::string(value);
                   }));
    parser.add(Option("--orient")
                   .argName("FILE")
                   .help("orientation file")
                   .handler([&](std::string_view value) {
                       args.orient_file = value;
                   }));
    parser.add(Option("--mlflow-store")
                   .argName("DIR")
                   .help("MLflow file store directory (mlruns) written "
                         "directly by this process")
                   .handler([&](std::string_view value) {
                       args.mlflow_store = value;
                   }));
    parser.add(Option("--mlflow-tracking-uri")
                   .argName("URI")
                   .help("running MLflow tracking server (for example "
                         "http://localhost:5000) the run is streamed to")
                   .handler([&](std::string_view value) {
                       args.mlflow_tracking_uri = value;
                   }));
    parser.add(Option("--mlflow-experiment")
                   .argName("NAME")
                   .help("MLflow experiment name")
                   .handler([&](std::string_view value) {
                       args.mlflow_experiment = value;
                   }));
    parser.add(Option("--mlflow-run-name")
                   .argName("NAME")
                   .help("MLflow run name")
                   .handler([&](std::string_view value) {
                       args.mlflow_run_name = value;
                   }));
    parser.add(Option("--mlflow-tag")
                   .argName("KEY=VALUE")
                   .help("MLflow run tag (repeatable)")
                   .handler([&](std::string_view value) {
                       args.mlflow_tags.emplace_back(value);
                   }));
    parser.add(Option("--mlflow-timeout-seconds")
                   .argName("SECONDS")
                   .help("timeout per MLflow REST request")
                   .handler([&](std::string_view value) {
                       args.mlflow_timeout_seconds = parseCliDouble(value);
                       if (!std::isfinite(args.mlflow_timeout_seconds) ||
                           args.mlflow_timeout_seconds < 0.0 ||
                           args.mlflow_timeout_seconds >
                               static_cast<double>(
                                   std::numeric_limits<long>::max() / 4)) {
                           throw std::invalid_argument(
                               "--mlflow-timeout-seconds must be a finite "
                               "nonnegative timeout");
                       }
                   }));
    parser.add(Option("--gp-environment-types")
                   .argName("FILE")
                   .help("fixed environment types from a file (atom index, "
                         "atomic number, and type per row) or an in-process "
                         "C++ descriptor (knn, soap, ace, knn+soap, knn+ace, "
                         "or rgdesc:<spec>)")
                   .handler([&](std::string_view value) {
                       args.gp_environment_types = value;
                   }));
    parser.add(Option("--gp-seed-con-forces")
                   .argName("BOOL")
                   .help("seed training from a finite energy and a complete "
                         "force section already stored in the input CON. "
                         "Default false: the oracle evaluates that geometry, "
                         "which is what a geometry-only CON does.")
                   .handler([&](std::string_view value) {
                       args.gp_seed_con_forces =
                           parseCliBool("--gp-seed-con-forces", value);
                   }));
    parser.add(Option("--gp-nonperiodic")
                   .argName("BOOL")
                   .help("use an isolated molecular GP and exclude rigid "
                         "rotations independently of the CON vacuum box")
                   .handler([&](std::string_view value) {
                       args.gp_nonperiodic =
                           parseCliBool("--gp-nonperiodic", value);
                   }));
    parser.add(Option("--dimer-project-rotations")
                   .argName("BOOL")
                   .help("exclude molecular rigid rotations from measured "
                         "dimer orientation searches; default true")
                   .handler([&](std::string_view value) {
                       args.dimer_project_rotations =
                           parseCliBool("--dimer-project-rotations", value);
                   }));
    parser.add(Option("--dimer-energy-floor")
                   .argName("EV")
                   .help("absolute energy of the higher search endpoint; a "
                         "measured partitioned-RFO refinement that steps "
                         "below it is abandoned for the order-one restart")
                   .handler([&](std::string_view value) {
                       args.dimer_energy_floor = parseCliDouble(value);
                       if (!std::isfinite(args.dimer_energy_floor))
                           throw std::invalid_argument(
                               "--dimer-energy-floor expects a finite energy");
                   }));
    parser.add(Option("--force-stop-certificate")
                   .argName("BOOL")
                   .help("certify the midpoint whose true force is under "
                         "tolerance: measure one Cartesian stencil, accept a "
                         "first-order saddle and leave a higher-order point "
                         "along its extra negative mode; false keeps the "
                         "dimer's own stencil at the force stop, which "
                         "refuses a point without exactly one negative mode "
                         "but does not refine or leave it; default false, "
                         "implied by --oracle-stencil")
                   .handler([&](std::string_view value) {
                       args.force_stop_certificate =
                           parseCliBool("--force-stop-certificate", value);
                   }));
    parser.add(Option("--dimer-index-recovery")
                   .argName("BOOL")
                   .help("measure the Hessian index at a force-converged "
                         "point inside the search and leave a higher-index "
                         "point; false retains force and dimer-mode "
                         "convergence without transverse index checks; "
                         "default true")
                   .handler([&](std::string_view value) {
                       args.dimer_index_recovery =
                           parseCliBool("--dimer-index-recovery", value);
                       args.dimer_index_recovery_provided = true;
                   }));
    parser.add(
        Option("--dimer-index-frequency-resolution")
            .argName("CM-1")
            .help("wavenumber below which the in-search index test "
                  "treats a mode as flat; default 0, the stencil error alone")
            .handler([&](std::string_view value) {
                const double parsed = parseCliDouble(value);
                if (!std::isfinite(parsed) || parsed < 0.0)
                    throw std::invalid_argument(
                        "--dimer-index-frequency-resolution expects a "
                        "nonnegative wavenumber");
                args.dimer_index_frequency_resolution = parsed;
            }));
    parser.add(Option("--gp-active-posterior")
                   .argName("BOOL")
                   .help("fit active corrections to a retained full GP "
                         "when minimum-mode predictions remain trusted")
                   .handler([&](std::string_view value) {
                       args.gp_active_posterior =
                           parseCliBool("--gp-active-posterior", value);
                   }));
    parser.add(
        Option("--gp-atomic-environments")
            .argName("BOOL")
            .help("fit a variational GP using representative atomic SOAP "
                  "environments, retaining all energy and force observations "
                  "(default false)")
            .handler([&](std::string_view value) {
                args.gp_atomic_environments =
                    parseCliBool("--gp-atomic-environments", value);
            }));
    parser.add(Option("--gp-environment-residuals")
                   .argName("BOOL")
                   .help("compare pair, environment (SOAP or ACE) and "
                         "pair+environment active corrections using "
                         "conditional NLML and whole-geometry LOO")
                   .handler([&](std::string_view value) {
                       args.gp_environment_residuals =
                           parseCliBool("--gp-environment-residuals", value);
                   }));
    parser.add(
        Option("--gp-environment-residual-descriptor")
            .argName("DESC")
            .help("atomic environment descriptor used when "
                  "--gp-environment-residuals is enabled (soap or ace; "
                  "ACE requires rgdesc; default soap)")
            .handler([&](std::string_view value) {
                (void)gpr::GaussianProcessRegression::
                    environmentResidualDescriptorFromName(value);
                args.gp_environment_residual_descriptor = std::string(value);
            }));
    parser.add(
        Option("--gp-metric-kernel")
            .argName("CHART")
            .help("add the Matern pullback kernel of a descriptor chart "
                  "(off, soap, ace or morse), whose gradient covariance is "
                  "the ridge pullback metric, alone and on top of the "
                  "selected correction, using conditional NLML and "
                  "whole-geometry LOO (default off)")
            .handler([&](std::string_view value) {
                (void)gpr::GaussianProcessRegression::metricKernelChartFromName(
                    value);
                args.gp_metric_kernel = std::string(value);
            }));
    parser.add(Option("--gp-metric-kernel-only")
                   .argName("BOOL")
                   .help("use the pullback-metric kernel alone as the active "
                         "correction whenever it conditions, without the "
                         "evidence comparison (default false)")
                   .handler([&](std::string_view value) {
                       args.gp_metric_kernel_only =
                           parseCliBool("--gp-metric-kernel-only", value);
                   }));
    parser.add(
        Option("--gp-additive-pair-residuals")
            .argName("BOOL")
            .help("compare an additive two-body correction, one squared "
                  "exponential per pair type on the inverse distance summed "
                  "over pairs, alone and on top of the pair correction "
                  "(default false)")
            .handler([&](std::string_view value) {
                args.gp_additive_pair_residuals =
                    parseCliBool("--gp-additive-pair-residuals", value);
            }));
    parser.add(
        Option("--gp-ls-seed-chemical-floor")
            .argName("BOOL")
            .help("seed each pair-type length scale no shorter than the "
                  "descriptor scale of its covalent radii; a supplied-seed "
                  "cluster of rows spans far less than one length scale and "
                  "its spread seeds a collapsed kernel (default false)")
            .handler([&](std::string_view value) {
                args.gp_ls_seed_chemical_floor =
                    parseCliBool("--gp-ls-seed-chemical-floor", value);
            }));
    parser.add(Option("--gp-prior-mean-statistic")
                   .argName("mean|max")
                   .help("statistic of the residual training energies the "
                         "GP reverts to away from its data (default mean)")
                   .handler([&](std::string_view value) {
                       if (value != "mean" && value != "max")
                           throw std::invalid_argument(
                               "--gp-prior-mean-statistic expects mean or max");
                       args.gp_prior_mean_statistic = std::string(value);
                   }));
    parser.add(Option("--gp-observation-archive")
                   .argName("MODE")
                   .help("off|auto|<dir>: readcon-db archive of every "
                         "accurate observation (auto = <pos dir>/obs-archive)")
                   .handler([&](std::string_view value) {
                       args.gp_observation_archive = std::string(value);
                   }));
    parser.add(Option("--gp-population-prior")
                   .argName("FILE")
                   .help("population prior table of log length scales per "
                         "element pair (gpr/prior/PopulationPrior.h)")
                   .handler([&](std::string_view value) {
                       args.gp_population_prior = std::string(value);
                   }));
    parser.add(Option("--gp-seed-archive")
                   .argName("DIR")
                   .help("readcon-db archive whose rows (raw energies, as a "
                         "band writes them) seed the dimer's training set")
                   .handler([&](std::string_view value) {
                       args.gp_seed_archive = std::string(value);
                   }));
    parser.add(Option("--gp-init")
                   .argName("FILE")
                   .help("load a trained GP from this gp-state.npz before "
                         "the search; its rows are prior data, not oracle "
                         "calls")
                   .handler([&](std::string_view value) {
                       args.gp_init = std::string(value);
                   }));
    parser.add(Option("--restart")
                   .argName("DIR")
                   .help("load gp-state.npz from a previous run directory, "
                         "or the gp-state.npz beside a previous output file")
                   .handler([&](std::string_view value) {
                       args.restart = std::string(value);
                   }));
    parser.add(
        Option("--gp-seed-noise")
            .argName("POLICY")
            .help("destination|archive: likelihood noise for the seeded GP")
            .handler([&](std::string_view value) {
                if (value != "destination" && value != "archive")
                    throw std::invalid_argument(
                        "--gp-seed-noise expects destination or archive");
                args.gp_seed_noise = std::string(value);
            }));
    parser.add(Option("--gp-fit-only")
                   .argName("REPORT")
                   .help("fit seeded observations without oracle calls and "
                         "write a JSON report")
                   .handler([&](std::string_view value) {
                       args.gp_fit_only = std::string(value);
                   }));
    parser.add(Option("--gp-fit-warm-start")
                   .help("fit-only: start from the checked archived kernel")
                   .handler([&]() { args.gp_fit_warm_start = true; }));
    parser.add(Option("--gp-fit-full-data")
                   .help("fit-only: optimize on every archived observation")
                   .handler([&]() { args.gp_fit_full_data = true; }));
    parser.add(Option("--gp-fit-check-gradient")
                   .help("fit-only: audit the fitted MAP gradient with bounded "
                         "finite differences")
                   .handler([&]() { args.gp_fit_check_gradient = true; }));
    parser.add(Option("--gp-dimer-trace")
                   .argName("MODE")
                   .help("off|auto|<dir>: readcon-db dimer trajectory corpus "
                         "(auto = <pos dir>/dimer-trace)")
                   .handler([&](std::string_view value) {
                       args.gp_dimer_trace = std::string(value);
                   }));
    parser.add(
        Option("--oracle-stencil")
            .argName("PATH")
            .help("measure an independent Cartesian saddle stencil "
                  "across MPI ranks and write raw energies and gradients")
            .handler([&](std::string_view value) {
                args.oracle_stencil_output = value;
            }));
    parser.add(Option("--vibrational-stencil")
                   .argName("full|vibrational|lanczos")
                   .help("full (default) displaces every Cartesian coordinate "
                         "of a true-oracle Hessian stencil; vibrational "
                         "displaces only the vibrational directions and can "
                         "call a borderline mode resolved where full calls it "
                         "unresolved; lanczos runs rgsaddle block-Lanczos "
                         "index certification")
                   .handler([&](std::string_view value) {
                       gpr::optim::VibrationalStencil mode;
                       if (!gpr::optim::parseVibrationalStencil(value, mode))
                           throw std::invalid_argument(
                               "--vibrational-stencil requires full, "
                               "vibrational, or lanczos, got " +
                               std::string(value));
                       args.vibrational_stencil =
                           gpr::optim::vibrationalStencilName(mode);
                       args.vibrational_stencil_set = true;
                   }));
    parser.add(
        Option("--oracle-stencil-step")
            .argName("ANGSTROM")
            .help("finite positive Cartesian validation displacement")
            .handler([&](std::string_view value) {
                args.oracle_stencil_step = parseCliDouble(value);
                if (!(args.oracle_stencil_step > 0.0) ||
                    !std::isfinite(args.oracle_stencil_step))
                    throw std::invalid_argument(
                        "--oracle-stencil-step must be finite and positive");
            }));
    parser.add(
        Option("--oracle-stencil-noise")
            .argName("MULTIPLIER")
            .help("noise floor of the validation certificate's refined "
                  "curvatures, in multiples of the coarse-minus-fine spread "
                  "(3.6 is three standard deviations for a noisy oracle); "
                  "0 trusts the oracle as exact")
            .handler([&](std::string_view value) {
                args.oracle_stencil_noise = parseCliDouble(value);
                if (!(args.oracle_stencil_noise >= 0.0) ||
                    !std::isfinite(args.oracle_stencil_noise))
                    throw std::invalid_argument(
                        "--oracle-stencil-noise must be finite and not "
                        "negative");
            }));
    parser.add(
        Option("--weak-mode-continuations")
            .argName("COUNT")
            .help("continuations along the softest weak mode from a midpoint "
                  "whose weak modes the complete stencil cannot certify "
                  "positive; default 3; 0 returns it at once")
            .handler([&](std::string_view value) {
                const double count = parseCliDouble(value);
                if (!(count >= 0.0) || count != std::floor(count) ||
                    count > 1000.0)
                    throw std::invalid_argument(
                        "--weak-mode-continuations must be a nonnegative "
                        "integer");
                args.weak_mode_continuations = static_cast<int>(count);
            }));
    gpr::cli::addPotentialOptions(parser, args, [](std::string_view value) {
        return std::string(value);
    });
    parser.add(Option("--gp-variance-convention")
                   .argName("NAME")
                   .help("reported posterior variance: latent (nugget-free, "
                         "every backend agrees) or predictive (classic, nugget "
                         "included); default latent")
                   .handler([&](std::string_view value) {
                       args.variance_convention = std::string(value);
                   }));
    parser.add(Option("--stable-posterior-variance")
                   .help("use cancellation-free posterior variances and the "
                         "local spectral floor; default off")
                   .handler([&]() { args.stable_posterior_variance = true; }));
    parser.add(Option("--linalg-threads")
                   .argName("N")
                   .help("tile and panel workers per rank, one thread per BLAS "
                         "product (default 1)")
                   .handler([&](std::string_view value) {
                       args.linalg_threads = parseCliInt(value);
                   }));
    parser.add(
        Option("--max-wall-seconds")
            .argName("S")
            .help("absolute wall-clock budget for the search, oracle calls and "
                  "certificates; expiry returns the best measured state with "
                  "stop reason wall-clock limit; 0 disables (default 0)")
            .handler([&](std::string_view value) {
                args.max_wall_seconds = parseCliDouble(value);
                if (!std::isfinite(args.max_wall_seconds) ||
                    args.max_wall_seconds < 0.0)
                    throw std::invalid_argument(
                        "--max-wall-seconds must be finite and nonnegative");
            }));
    parser.add(
        Option("--oracle-batch-chunk")
            .argName("K")
            .help("oracle points per batch chunk shared out over the MPI "
                  "ranks: 0 evaluates every point a rank owns in one call, "
                  "K cuts a step into contiguous chunks of K (default 0)")
            .handler([&](std::string_view value) {
                args.oracle_batch_chunk = parseCliInt(value);
            }));
    parser.add(
        Option("--kernel-threads")
            .argName("N")
            .help("independent kernel-block threads per MPI rank (default 1)")
            .handler([&](std::string_view value) {
                args.kernel_threads = parseCliInt(value);
            }));
    parser.add(
        Option("--environment-gpu-library")
            .argName("PATH")
            .help(
                "stdpar GPU library for environment GP fitting and prediction")
            .handler([&](std::string_view value) {
                args.environment_gpu_library = value;
            }));
    parser.add(Option("--nwchem-basis")
                   .argName("NAME")
                   .help("NWChem Gaussian basis (default sto-3g)")
                   .handler([&](std::string_view value) {
                       args.nwchem_basis = value;
                   }));
    parser.add(Option("--nwchem-theory")
                   .argName("NAME")
                   .help("NWChem theory: scf|dft|b3lyp|blyp|... (default scf)")
                   .handler([&](std::string_view value) {
                       args.nwchem_theory = value;
                   }));
    parser.add(Option("--nwchem-scf-type")
                   .argName("NAME")
                   .help("HF: rhf|uhf|rohf; DFT: XC name e.g. b3lyp "
                         "(not uhf). Default rhf")
                   .handler([&](std::string_view value) {
                       args.nwchem_scf_type = value;
                   }));
    parser.add(Option("--nwchem-dft-xc")
                   .argName("NAME")
                   .help("DFT XC (e.g. b3lyp); promoted into scf-type when "
                         "scf-type is still rhf|uhf|rohf")
                   .handler([&](std::string_view value) {
                       args.nwchem_dft_xc = value;
                   }));
    parser.add(Option("--nwchem-dft-energy-convergence")
                   .argName("TOL")
                   .help("optional DFT energy convergence in Hartree "
                         "(0 = NWChem default)")
                   .handler([&](std::string_view value) {
                       args.nwchem_dft_energy_convergence =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--nwchem-charge")
                   .argName("N")
                   .help("total charge (default 0)")
                   .handler([&](std::string_view value) {
                       args.nwchem_charge = parseCliInt(value);
                   }));
    parser.add(Option("--nwchem-multiplicity")
                   .argName("N")
                   .help("spin multiplicity 2S+1 (default 1; use 2 for "
                         "doublets). Open shell is mult, not scf-type uhf")
                   .handler([&](std::string_view value) {
                       args.nwchem_multiplicity = parseCliInt(value);
                   }));
    parser.add(
        Option("--curvature-mode")
            .argName("MODE")
            .help("curvature-mode exact|finite_difference|nlml_hessian_vector")
            .handler(
                [&](std::string_view value) { args.curvature_mode = value; }));
    parser.add(Option("--actdist-fro")
                   .argName("A")
                   .help("frozen-atom activation radius")
                   .handler([&](std::string_view value) {
                       args.actdist_fro = parseCliDouble(value);
                   }));
    parser.add(Option("--evict-frozen").help("evict-frozen").handler([&]() {
        args.evict_frozen = true;
    }));
    parser.add(Option("--nn-frozen")
                   .argName("N")
                   .help("Keep N frozen atoms nearest to any moving atom, at "
                         "least three "
                         "that do not lie on one line")
                   .handler([&](std::string_view value) {
                       args.nn_frozen = parseCliInt(value);
                       if (args.nn_frozen < 0) {
                           throw std::invalid_argument(
                               "--nn-frozen requires a non-negative integer");
                       }
                   }));
    parser.add(Option("--radius-only")
                   .help("radius-only (disables nn_auto)")
                   .handler([&]() { args.nn_auto = false; }));
    parser.add(Option("--uncertainty-mode")
                   .argName("MODE")
                   .help("uncertainty-mode "
                         "map|bma|laplace|laplace-slice|eb|svgd")
                   .handler([&](std::string_view value) {
                       args.uncertainty_mode = value;
                   }));
    parser.add(
        Option("--hyperparameter-mode")
            .argName("MODE")
            .help("hyperparameter-mode "
                  "scg|inla|map_lbfgs|rgmin_scg|rgmin:<method> "
                  "(lbfgs bfgs sr1 sr2 steepest adam bb fire fire2 dogleg "
                  "polak_ribiere fletcher_reeves hestenes_stiefel dai_yuan "
                  "conjugate_descent hager_zhang liu_storey fr_pr; "
                  "rgmin aliases work and case is ignored)")
            .handler([&](std::string_view value) {
                args.hyperparameter_mode = value;
            }));
    parser.add(Option("--hyperparameter-objective")
                   .argName("OBJ")
                   .help("hyperparameter-objective nlml|loo")
                   .handler([&](std::string_view value) {
                       args.hyperparameter_objective = value;
                   }));

    parser.add(Option("--variance-accept-tau")
                   .argName("TAU")
                   .help("variance-accept-tau")
                   .handler([&](std::string_view value) {
                       args.variance_accept_tau = parseCliDouble(value);
                   }));
    parser.add(Option("--variance-accept-tau-relative")
                   .argName("TAU")
                   .help("variance-accept-tau-relative")
                   .handler([&](std::string_view value) {
                       args.variance_accept_tau_relative =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--theta-shift-skip-tol")
                   .argName("TOL")
                   .help("theta-shift-skip-tol")
                   .handler([&](std::string_view value) {
                       args.theta_shift_skip_tol = parseCliDouble(value);
                   }));
    parser.add(Option("--theta-shift-skip-auto")
                   .argName("[BOOL]")
                   .help("theta-shift-skip-auto [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.theta_shift_skip_auto =
                           !v || parseCliBool("--theta-shift-skip-auto", *v);
                   }));
    parser.add(Option("--scalapack-block-size")
                   .argName("N")
                   .help("ScaLAPACK block size of the distributed kernel "
                         "factorization; 0 uses the backend default")
                   .handler([&](std::string_view value) {
                       args.scalapack_block_size = parseCliInt(value);
                       if (args.scalapack_block_size < 0)
                           throw std::invalid_argument(
                               "--scalapack-block-size requires a "
                               "non-negative integer");
                   }));
    parser.add(Option("--scalapack-nprow")
                   .argName("N")
                   .help("ScaLAPACK process-grid row count; 0 uses the "
                         "backend default")
                   .handler([&](std::string_view value) {
                       args.scalapack_nprow = parseCliInt(value);
                       if (args.scalapack_nprow < 0)
                           throw std::invalid_argument(
                               "--scalapack-nprow requires a non-negative "
                               "integer");
                   }));
    parser.add(Option("--gp-map-warm-start")
                   .argName("[BOOL]")
                   .help("transplant the previous MAP fit's curvature record "
                         "into the next fit (taken when it describes the new "
                         "objective); false opens each fit afresh at the "
                         "previous optimum [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.gp_map_warm_start =
                           !v || parseCliBool("--gp-map-warm-start", *v);
                   }));
    parser.add(Option("--gp-anneal-stage")
                   .argName("[BOOL]")
                   .help("anneal box-ensemble stage before the local "
                         "hyperparameter fit [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.gp_anneal_stage =
                           !v || parseCliBool("--gp-anneal-stage", *v);
                   }));
    parser.add(Option("--gp-anneal-budget")
                   .argName("N")
                   .help("work units of the anneal stage (0 = what the last "
                         "local fit spent)")
                   .handler([&](std::string_view value) {
                       args.gp_anneal_budget = parseCliInt(value);
                   }));
    parser.add(Option("--gp-anneal-replicas")
                   .argName("N")
                   .help("chains of the anneal stage (4)")
                   .handler([&](std::string_view value) {
                       args.gp_anneal_replicas = parseCliInt(value);
                   }));
    parser.add(Option("--gp-anneal-every")
                   .argName("N")
                   .help("run the stage on every N-th full fit (0 = on the "
                         "first and on evidence against the surrogate)")
                   .handler([&](std::string_view value) {
                       args.gp_anneal_every = parseCliInt(value);
                   }));
    parser.add(Option("--gp-variance-subset")
                   .argName("N|auto")
                   .help("posterior variances conditioned on the nearest N "
                         "training configurations only, or on the search "
                         "footprint (auto); 0 = the full solve")
                   .handler([&](std::string_view value) {
                       args.gp_variance_subset =
                           value == "auto" ? -1 : parseCliInt(value);
                   }));
    parser.add(Option("--gp-max-observations")
                   .argName("N")
                   .help("dimer: condition the GP on at most N "
                         "configurations, chosen by FPS-EMD (the latest, then "
                         "the farthest in EMD); 0 = every configuration")
                   .handler([&](std::string_view value) {
                       args.gp_max_observations =
                           std::max(0, parseCliInt(value));
                       args.gp_max_observations_provided = true;
                   }));
    parser.add(Option("--report-level")
                   .argName("N")
                   .help("report-level")
                   .handler([&](std::string_view value) {
                       args.report_level = std::max(0, parseCliInt(value));
                       args.report_level_provided = true;
                   }));

    parser.add(Option("--dimer-imspe-soft-threshold")
                   .argName("TH")
                   .help("dimer-imspe-soft-threshold")
                   .handler([&](std::string_view value) {
                       args.dimer_imspe_soft_threshold = parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-imspe-history-size")
                   .argName("SZ")
                   .help("dimer-imspe-history-size")
                   .handler([&](std::string_view value) {
                       args.dimer_imspe_history_size = parseCliInt(value);
                   }));
    parser.add(
        Option("--dimer-pre-oracle-emd-near-skip")
            .argName("[BOOL]")
            .help("dimer-pre-oracle-emd-near-skip [true|false] (bare=true)")
            .handler([&](std::optional<std::string_view> v) {
                args.dimer_pre_oracle_emd_near_skip =
                    !v || parseCliBool("--dimer-pre-oracle-emd-near-skip", *v);
            }));
    // The in-tree L-BFGS translation was removed; the bounded rgmin session
    // is the only translation step. true is accepted so old command lines
    // still run, and false is an error that says so.
    parser.add(Option("--dimer-rgmin-translation")
                   .argName("BOOL")
                   .help("Deprecated. The dimer translation always takes a "
                         "bounded rgmin step, and false is an error")
                   .handler([&](std::string_view value) {
                       if (!parseCliBool("--dimer-rgmin-translation", value))
                           throw std::invalid_argument(
                               "--dimer-rgmin-translation false selected the "
                               "removed in-tree L-BFGS translation; the rgmin "
                               "translation is the only path, drop the flag");
                   }));
    parser.add(Option("--dimer-hssvd-analytic-curvature")
                   .argName("[BOOL]")
                   .help("dimer-hssvd-analytic-curvature [true|false] (bare=1)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.dimer_hssvd_analytic_curvature =
                           !v ||
                           parseCliBool("--dimer-hssvd-analytic-curvature", *v);
                   }));
    parser.add(
        Option("--use-sella-internal")
            .argName("[BOOL]")
            .help("use automatic redundant-internal Sella partitioned-RFO with "
                  "analytic GP HVP for surrogate relaxation [true|false] "
                  "(bare=true, default false)")
            .handler([&](std::optional<std::string_view> v) {
                args.use_sella_internal =
                    !v || parseCliBool("--use-sella-internal", *v);
                args.use_sella_internal_set = true;
            }));

    parser.add(Option("--eval-image1-each-phase")
                   .argName("BOOL")
                   .help("eval-image1-each-phase {true|false}")
                   .handler([&](std::string_view value) {
                       args.eval_image1_each_phase =
                           parseCliBool("--eval-image1-each-phase", value) ? 1
                                                                           : 0;
                   }));
    parser.add(Option("--convergence-force-norm")
                   .argName("NORM")
                   .help("Force norm compared with the convergence threshold. "
                         "auto keeps the norm of this search; l2, linf and "
                         "max_force_on_atom select one. Default auto.")
                   .handler([&](std::string_view value) {
                       args.convergence_force_norm = value;
                   }));
    parser.add(Option("--converged-force")
                   .argName("EV_PER_A")
                   .help("true-PES force norm that ends the search, in eV/A; "
                         "overrides T_dimer")
                   .handler([&](std::string_view value) {
                       args.converged_force = parseCliDouble(value);
                       if (!(std::isfinite(args.converged_force) &&
                             args.converged_force > 0.0))
                           throw std::invalid_argument(
                               "converged-force must be finite and positive");
                   }));

    parser.add(Option("--secant-hessian-method")
                   .argName("bfgs|sr1|bofill")
                   .help("True-gradient secant update for the dimer and the "
                         "measured P-RFO walk. One of bfgs, sr1, bofill. "
                         "Default bofill. The summary always prints the "
                         "secant counters.")
                   .handler([&](std::string_view value) {
                       args.secant_hessian_method = std::string(value);
                   }));
    parser.add(Option("--secant-hessian-consistency")
                   .argName("[BOOL]")
                   .help("Compare the GP Hessian action with the true-force "
                         "secant and buy one force probe when they disagree. "
                         "Default false.")
                   .handler([&](std::optional<std::string_view> value) {
                       args.secant_hessian_consistency =
                           !value ||
                           parseCliBool("--secant-hessian-consistency", *value);
                   }));
    parser.add(Option("--secant-quadratic-mean")
                   .argName("[BOOL]")
                   .help("Use the accepted secant quadratic as the GP prior "
                         "mean, added to a ZBL or Morse prior when that prior "
                         "is on. Default false.")
                   .handler([&](std::optional<std::string_view> value) {
                       args.secant_quadratic_mean =
                           !value ||
                           parseCliBool("--secant-quadratic-mean", *value);
                   }));
    parser.add(Option("--secant-seed-curvature")
                   .argName("[BOOL]")
                   .help("Seed the dimer orientation, the measured P-RFO "
                         "Hessian and the surrogate index probe from the "
                         "true-force secant. Saddle seeds reject bfgs because "
                         "its positive-only updates can erase the negative "
                         "mode. Default false.")
                   .handler([&](std::optional<std::string_view> value) {
                       args.secant_seed_curvature =
                           !value ||
                           parseCliBool("--secant-seed-curvature", *value);
                   }));
    parser.add(Option("--secant-consistency-tolerance")
                   .argName("FRACTION")
                   .help("Relative directional mismatch that still trusts "
                         "the GP curvature. Default 0.25.")
                   .handler([&](std::string_view value) {
                       args.secant_consistency_tolerance =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--secant-fd-step")
                   .argName("ANGSTROM")
                   .help("One-sided true-force displacement bought when the "
                         "GP curvature is untrusted. Default 0.001.")
                   .handler([&](std::string_view value) {
                       args.secant_fd_step = parseCliDouble(value);
                   }));

    parser.add(
        Option("--gp-hssvd")
            .argName("[BOOL]")
            .help("gp-hssvd (stable-basis GP solver); bare or [true|false]")
            .handler([&](std::optional<std::string_view> v) {
                args.use_hssvd = !v || parseCliBool("--gp-hssvd", *v);
                args.use_hssvd_provided = true;
            }));
    parser.add(Option("--principled-nugget")
                   .argName("[BOOL]")
                   .help("scale-aware kernel diagonal regularization; "
                         "[true|false] (default=true)")
                   .handler([&](std::optional<std::string_view> value) {
                       args.principled_nugget =
                           !value ||
                           parseCliBool("--principled-nugget", *value);
                       args.principled_nugget_provided = true;
                   }));
    parser.add(Option("--gp-subset-failure-escalation")
                   .argName("[BOOL]")
                   .help("refit on every retained row after a hyperparameter "
                         "fit on the farthest-point subset fails to converge; "
                         "false keeps the subset estimator and escalates only "
                         "when its objective is not evaluable "
                         "[true|false] (default=true)")
                   .handler([&](std::optional<std::string_view> value) {
                       args.subset_failure_escalation =
                           !value ||
                           parseCliBool("--gp-subset-failure-escalation",
                                        *value);
                       args.subset_failure_escalation_provided = true;
                   }));
    parser.add(Option("--gp-skip-unchanged-subset-fit")
                   .argName("[BOOL]")
                   .help("skip the hyperparameter fit when an append leaves "
                         "the fit subset and theta as the last converged fit "
                         "left them [true|false] (default=false)")
                   .handler([&](std::optional<std::string_view> value) {
                       args.skip_unchanged_subset_fit =
                           !value ||
                           parseCliBool("--gp-skip-unchanged-subset-fit",
                                        *value);
                   }));
    parser.add(Option("--gp-initial-log-move")
                   .argName("DISTANCE")
                   .help("largest distance, in log-hyperparameter units, the "
                         "first step of a cold rgmin MAP fit may move the "
                         "parameters; 0 leaves the first step to the solver "
                         "(default=1)")
                   .handler([&](std::string_view value) {
                       args.gp_initial_log_move = parseCliDouble(value);
                       if (!std::isfinite(args.gp_initial_log_move) ||
                           args.gp_initial_log_move < 0.0)
                           throw std::invalid_argument(
                               "--gp-initial-log-move requires a finite "
                               "value >= 0");
                   }));
    parser.add(Option("--gp-initial-log-move-scope")
                   .argName("SCOPE")
                   .help("how --gp-initial-log-move is applied: session "
                         "lowers the opening step of each line search in a "
                         "cold session so its first trial moves at most the "
                         "distance; first-step caps the first step of a cold "
                         "fit only (default=session)")
                   .handler([&](std::string_view value) {
                       if (value == "first-step")
                           args.gp_initial_log_move_whole_session = false;
                       else if (value == "session")
                           args.gp_initial_log_move_whole_session = true;
                       else
                           throw std::invalid_argument(
                               "--gp-initial-log-move-scope requires "
                               "first-step or session");
                   }));
    parser.add(Option("--kappa-max")
                   .argName("K")
                   .help("condition-number cap under --principled-nugget; "
                         "<=1 selects the machine precision default")
                   .handler([&](std::string_view value) {
                       args.kappa_max = parseCliDouble(value);
                       if (!std::isfinite(args.kappa_max))
                           throw std::invalid_argument(
                               "--kappa-max requires a finite value");
                   }));
    parser.add(
        Option("--gp-hssvd-objective-contractions")
            .argName("[BOOL]")
            .help("gp-hssvd-objective-contractions [true|false] (bare=true)")
            .handler([&](std::optional<std::string_view> v) {
                args.use_hssvd_objective_contractions =
                    !v || parseCliBool("--gp-hssvd-objective-contractions", *v);
            }));
    parser.add(Option("--gp-hssvd-dual-chop-tol")
                   .argName("TOL")
                   .help("gp-hssvd-dual-chop-tol")
                   .handler([&](std::string_view value) {
                       args.hssvd_dual_chop_tol = parseCliDouble(value);
                   }));
    parser.add(Option("--gp-hssvd-dual-randomized-sketch")
                   .argName("N")
                   .help("gp-hssvd-dual-randomized-sketch")
                   .handler([&](std::string_view value) {
                       args.hssvd_dual_randomized_sketch = parseCliInt(value);
                   }));
    parser.add(Option("--gp-hssvd-dual-lapack-rrr")
                   .argName("[BOOL]")
                   .help("gp-hssvd-dual-lapack-rrr [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.hssvd_dual_lapack_rrr =
                           !v || parseCliBool("--gp-hssvd-dual-lapack-rrr", *v);
                   }));
    parser.add(Option("--gp-hssvd-local-active-set-size")
                   .argName("N")
                   .help("gp-hssvd-local-active-set-size")
                   .handler([&](std::string_view value) {
                       args.hssvd_local_active_set_size = parseCliInt(value);
                   }));
    parser.add(Option("--gp-hssvd-local-posterior-active-set-size")
                   .argName("N")
                   .help("gp-hssvd-local-posterior-active-set-size")
                   .handler([&](std::string_view value) {
                       args.hssvd_local_posterior_active_set_size =
                           parseCliInt(value);
                   }));
    parser.add(Option("--gp-no-output-norm")
                   .argName("[BOOL]")
                   .help("gp-no-output-norm [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.disable_output_norm =
                           !v || parseCliBool("--gp-no-output-norm", *v);
                   }));
    parser.add(Option("--gp-output-scale-floor")
                   .argName("[BOOL]")
                   .help("floor the output standardization scale at the "
                         "energy the gradient data imply "
                         "[true|false] (default=false)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.output_scale_floor =
                           !v || parseCliBool("--gp-output-scale-floor", *v);
                   }));
    parser.add(Option("--gp-zbl-prior-mean")
                   .argName("[BOOL]")
                   .help("gp-zbl-prior-mean [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.use_zbl_prior_mean =
                           !v || parseCliBool("--gp-zbl-prior-mean", *v);
                   }));
    parser.add(
        Option("--gp-rigid-null-deflation")
            .argName("[BOOL]")
            .help("deflate rigid-motion nullspace modes from free-system "
                  "training kernels [true|false] (default=false; requires "
                  "--principled-nugget false; unsupported on ScaLAPACK)")
            .handler([&](std::optional<std::string_view> v) {
                args.use_rigid_null_deflation =
                    !v || parseCliBool("--gp-rigid-null-deflation", *v);
            }));
    parser.add(Option("--gp-ff-prior-mean")
                   .argName("[BOOL]")
                   .help("gp-ff-prior-mean [true|false] (bare=true); Teng "
                         "Morse force-field prior, default off")
                   .handler([&](std::optional<std::string_view> v) {
                       args.use_ff_prior_mean =
                           !v || parseCliBool("--gp-ff-prior-mean", *v);
                   }));
    parser.add(Option("--gp-prior-mean-potential")
                   .argName("NAME[:PARAMETERS]")
                   .help("rgpot potential used as the residual prior mean; "
                         "empty selects none")
                   .handler([&](std::string_view value) {
                       args.gp_prior_mean_potential = std::string(value);
                   }));
    parser.add(Option("--gp-pair-cutoff")
                   .argName("ANGSTROM")
                   .help("Sexpat cutoff radius; zero keeps unbounded pairs")
                   .handler([&](std::string_view value) {
                       args.gp_pair_cutoff = parseCliDouble(value);
                   }));
    parser.add(Option("--gp-pair-cutoff-width")
                   .argName("ANGSTROM")
                   .help("C2 shell width; zero selects min(1 A, cutoff / 5)")
                   .handler([&](std::string_view value) {
                       args.gp_pair_cutoff_width = parseCliDouble(value);
                   }));
    parser.add(Option("--gp-learn-noise")
                   .argName("[BOOL]")
                   .help("gp-learn-noise [true|false] (bare=true); learn the "
                         "likelihood noise under the NLML objective")
                   .handler([&](std::optional<std::string_view> v) {
                       args.learn_noise =
                           !v || parseCliBool("--gp-learn-noise", *v);
                   }));
    parser.add(Option("--gp-robust-nu")
                   .argName("NU")
                   .help("Student-t degrees of freedom of the robust row "
                         "model (one EM sweep per full-data rebuild); 0 "
                         "keeps the Gaussian likelihood")
                   .handler([&](std::string_view value) {
                       args.robust_nu = parseCliDouble(value);
                   }));
    parser.add(Option("--ls-prior")
                   .argName("[BOOL]")
                   .help("ls-prior [true|false] (bare=true, default true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.ls_prior = !v || parseCliBool("--ls-prior", *v);
                       args.ls_prior_provided = true;
                   }));
    parser.add(Option("--gp-lognormal-magn-prior")
                   .argName("[BOOL]")
                   .help("gp-lognormal-magn-prior [true|false] (bare=true, "
                         "default false); log-normal prior on magnSigma2")
                   .handler([&](std::optional<std::string_view> v) {
                       args.lognormal_magn_prior =
                           !v || parseCliBool("--gp-lognormal-magn-prior", *v);
                   }));
    parser.add(Option("--gp-model-profile")
                   .argName("NAME")
                   .help("gp-model-profile {chemgp|gprd_zbl|extended}")
                   .handler([&](std::string_view value) {
                       args.model_profile = std::string(value);
                       args.model_profile_provided = true;
                   }));

    parser.add(Option("--use-psis-laplace")
                   .argName("BOOL")
                   .help("use-psis-laplace {true|false}")
                   .handler([&](std::string_view value) {
                       args.use_psis_laplace =
                           parseCliBool("--use-psis-laplace", value);
                   }));
    parser.add(Option("--use-psis-deterministic")
                   .argName("BOOL")
                   .help("use-psis-deterministic {true|false}")
                   .handler([&](std::string_view value) {
                       args.use_psis_deterministic =
                           parseCliBool("--use-psis-deterministic", value);
                   }));
    parser.add(Option("--use-delta-method")
                   .argName("BOOL")
                   .help("use-delta-method {true|false}")
                   .handler([&](std::string_view value) {
                       args.use_delta_method =
                           parseCliBool("--use-delta-method", value);
                   }));

    parser.add(Option("--rff-features")
                   .argName("D")
                   .help("rff-features <D|auto>")
                   .handler([&](std::string_view value) {
                       if (value == "auto") {
                           args.rff_features = -1;
                       } else {
                           const int parsed = parseCliInt(value);
                           if (parsed < 0) {
                               throw std::invalid_argument(
                                   "--rff-features must be a non-negative "
                                   "integer or auto");
                           }
                           args.rff_features = parsed;
                       }
                   }));
    parser.add(Option("--rff-force-tol-fraction")
                   .argName("FRACTION")
                   .help("rff-force-tol-fraction <fraction in [0, 1)>")
                   .handler([&](std::string_view value) {
                       args.rff_force_tol_fraction = parseCliDouble(value);
                   }));

    parser.add(Option("--profile-dimer-times")
                   .argName("[BOOL]")
                   .help("profile-dimer-times [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.profile_dimer_times =
                           !v || parseCliBool("--profile-dimer-times", *v);
                   }));
    parser.add(Option("--max-outer-iterations")
                   .argName("N")
                   .help("positive cap on the dimer outer loop, on the "
                         "legacy path and on the --pos path. Omit the "
                         "flag to keep the configured cap, which starts "
                         "at 300. A cap of 1 stops after the opening "
                         "outer iteration. The wall time from iteration "
                         "0 to iteration 1 needs a cap of at least 2.")
                   .handler([&](std::string_view value) {
                       int n = 0;
                       const char* end = value.data() + value.size();
                       const auto [ptr, error] =
                           std::from_chars(value.data(), end, n);
                       if (error != std::errc{} || ptr != end || n < 1)
                           throw std::invalid_argument(
                               "--max-outer-iterations expects a positive "
                               "integer");
                       args.max_outer_iterations = n;
                   }));
    parser.add(
        Option("--dimer-kappa-beta")
            .argName("LENGTH")
            .help("Basin constrained kappa dimer switching length (0 disables; "
                  "paper uses 5 A)")
            .handler([&](std::string_view value) {
                args.dimer_kappa_beta = parseCliDouble(value);
                if (!std::isfinite(args.dimer_kappa_beta) ||
                    args.dimer_kappa_beta < 0.0)
                    throw std::invalid_argument(
                        "dimer-kappa-beta must be finite and nonnegative");
            }));
    parser.add(Option("--uncertainty-aware-rotation")
                   .argName("[BOOL]")
                   .help("UA-Dimer: rotate against the surrogate's force"
                         " variance metric [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.uncertainty_aware_rotation =
                           !v ||
                           parseCliBool("--uncertainty-aware-rotation", *v);
                   }));
    parser.add(Option("--profile-energy-split")
                   .argName("[BOOL]")
                   .help("profile-energy-split [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.profile_energy_split =
                           !v || parseCliBool("--profile-energy-split", *v);
                   }));
    parser.add(Option("--profile-gradient-split")
                   .argName("[BOOL]")
                   .help("profile-gradient-split [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.profile_gradient_split =
                           !v || parseCliBool("--profile-gradient-split", *v);
                   }));

    try {
        parser.parse(argc, argv);
    } catch (const ParsingException& ex) {
        std::cerr << colorizer.error(ex.message()) << '\n';
        std::cerr << colorizer.warning(parser.formatUsage(progname)) << '\n';
        std::exit(1);
    }

    if (!args.preset.empty()) {
        if (args.pos_file.empty())
            throw std::invalid_argument("--preset requires --pos");
        if (!args.config_file.empty())
            throw std::invalid_argument(
                "--preset cannot be combined with --config");
        applyOtgpdCliDefaults(args);
    }

#ifdef USE_CAPNP
    // [oracle] of a TOML --config names the oracle as it does for gprn. A
    // flag given on the command line wins over the file. The same file's
    // vibrational stencil is the baseline unless --vibrational-stencil
    // was passed. isTomlConfigPath is the gate: a non-TOML path such as
    // params.bin is left unread.
    if (gpr::io::isTomlConfigPath(args.config_file)) {
        gpr::io::OracleSelection oracle;
        try {
            gpr::io::UnifiedConfigMessage message(
                args.config_file, gpr::io::UnifiedConfigMethod::Dimer);
            oracle = gpr::io::readOracleSelection(message.reader());
            if (!args.vibrational_stencil_set &&
                message.reader().getMethod().isDimer()) {
                const auto mode = message.reader()
                                      .getMethod()
                                      .getDimer()
                                      .getVibrationalStencil();
                switch (mode) {
                    case gpr::schema::VibrationalStencil::VIBRATIONAL:
                        args.vibrational_stencil = "vibrational";
                        break;
                    case gpr::schema::VibrationalStencil::LANCZOS:
                        args.vibrational_stencil = "lanczos";
                        break;
                    case gpr::schema::VibrationalStencil::FULL:
                    default:
                        args.vibrational_stencil = "full";
                        break;
                }
            }
            // [run].gp_init is the same seed gprn copies. A --gp-init flag
            // was already stored and wins over the file.
            if (args.gp_init.empty()) {
                const auto stored = message.reader().getGpInit();
                if (stored.size() > 0) args.gp_init = stored.cStr();
            }
        } catch (const std::exception& error) {
            std::cerr << "--config " << args.config_file << ": " << error.what()
                      << "\n";
            std::exit(1);
        }
        if (!args.potential_set && !oracle.potential.empty()) {
            args.potential = oracle.potential;
            args.potential_set = true;
        }
        if (args.potential_parameters.empty())
            args.potential_parameters = std::move(oracle.potential_config);
        if (args.potential_library.empty())
            args.potential_library = oracle.library_path;
        if (args.potential_params.empty()) {
            args.potential_params = oracle.params_path;
            args.potential_payload = std::move(oracle.opaque_payload);
        }
        if (args.plugin_name.empty()) args.plugin_name = oracle.plugin_name;
    }
#endif

    if (!args.gp_environment_types.empty() && args.pos_file.empty())
        throw std::invalid_argument("--gp-environment-types requires --pos");
    if (!args.oracle_stencil_output.empty() && args.pos_file.empty())
        throw std::invalid_argument("--oracle-stencil requires --pos");
    if (args.gp_seed_noise == "archive" && args.gp_seed_archive.empty())
        throw std::invalid_argument(
            "--gp-seed-noise archive requires --gp-seed-archive");
    if (!args.gp_fit_only.empty() &&
        (args.pos_file.empty() || args.gp_seed_archive.empty()))
        throw std::invalid_argument(
            "--gp-fit-only requires --pos and --gp-seed-archive");
    if ((args.gp_fit_warm_start || args.gp_fit_full_data ||
         args.gp_fit_check_gradient) &&
        args.gp_fit_only.empty())
        throw std::invalid_argument("fit policy flags require --gp-fit-only");
    gpr::detail::validateRigidNullDeflationConfiguration(
        args.use_rigid_null_deflation, args.principled_nugget);
    return args;
}

}  // namespace gprd::driver
