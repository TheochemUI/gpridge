// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <charconv>
#include <cstdlib>
#include <string>
#include <unordered_set>

#include "drivers/gprn/FlagDocs.h"
#include "drivers/gprn/Gprn.h"
#include "gpr/cli/ResolvedParams.h"

namespace gprn::driver {

namespace {

constexpr auto colorScheme = Argum::defaultColorScheme();

BasicColorizer<char> colorizer(colorScheme);

}  // namespace

// Unknown values error out instead of silently mapping to the default: a
// misspelled mode running the wrong arm wastes an entire campaign before
// anyone notices (every strict enum parser below shares this policy).
[[noreturn]] void rejectFlagValue(const char* flag, const std::string& value)
{
    std::cerr << "Unknown value for " << flag << ": '" << value << "'\n";
    std::exit(1);
}

gpr::neb::AcquisitionType parseAcquisitionType(const std::string& s)
{
    if (s == "ucb") return gpr::neb::AcquisitionType::UCB;
    if (s == "imspe") return gpr::neb::AcquisitionType::IMSPE;
    if (s == "ei") return gpr::neb::AcquisitionType::ExpectedImprovement;
    if (s == "max_variance") return gpr::neb::AcquisitionType::MaxVariance;
    if (s == "max_force") return gpr::neb::AcquisitionType::MaxForce;
    if (s == "thompson") return gpr::neb::AcquisitionType::ThompsonSampling;
    if (s == "priorityCascade" || s == "priority_cascade")
        return gpr::neb::AcquisitionType::PriorityCascade;
    if (s == "tpe") return gpr::neb::AcquisitionType::TPE;
    if (s == "psbax") return gpr::neb::AcquisitionType::PSBAX;
    std::cerr << "unknown --acquisition value: " << s << "\n";
    std::exit(1);
}

// magic_enum::case_insensitive matches "raw"/"adaptive"/"always" directly
// against the Raw/Adaptive/Always enumerator names (eOn's
// magic_enum::enum_cast<PotType>(..., magic_enum::case_insensitive) idiom).
MetatomicSO3Policy parseMetatomicSO3Policy(std::string_view value)
{
    if (auto e = magic_enum::enum_cast<MetatomicSO3Policy>(
            value, magic_enum::case_insensitive)) {
        return *e;
    }
    std::cerr << "invalid --metatomic-so3-policy: " << value
              << " (expected raw|adaptive|always)\n";
    std::exit(1);
}

NwchemPotentialConfig makeNwchemPotentialConfig(const CliArgs& cli)
{
    NwchemPotentialConfig config;
    config.basis = cli.nwchem_basis;
    config.theory = cli.nwchem_theory;
    config.scf_type = cli.nwchem_scf_type;
    config.dft_xc = cli.nwchem_dft_xc;
    config.dft_energy_convergence = cli.nwchem_dft_energy_convergence;
    config.charge = cli.nwchem_charge;
    config.multiplicity = cli.nwchem_multiplicity;
    return config;
}

#ifdef GPRN_HAS_RGPOT_NWCHEM
// Mirrors gprd: libnwchemc treats scfType as XC for DFT when it is not
// rhf/uhf/rohf; open shell is multiplicity. Prefer a raw dft inputBlocks
// stanza so XC + iterations 200 + odft actually reach the engine.
void populateNwchemParams(::NWChemParams::Builder params,
                          const NwchemPotentialConfig& config)
{
    std::string theory = config.theory;
    std::string scf_type = config.scf_type;
    std::string xc = config.dft_xc;
    const auto is_dft = [](const std::string& t) {
        return t == "dft" || t == "sodft" || t == "b3lyp" || t == "blyp" ||
               t == "pbe0" || t == "pbe" || t == "hf" || t == "svwn";
    };
    const auto is_hf_scf = [](const std::string& s) {
        return s == "rhf" || s == "uhf" || s == "rohf" || s.empty();
    };
    // A functional named as the theory (b3lyp, pbe, hf, ...) is an XC
    // alias, not an NWChem task. Promote it before the scf/xc swap so
    // the dft block below is actually emitted.
    if (is_dft(theory) && theory != "dft" && theory != "sodft") {
        if (xc.empty() && is_hf_scf(scf_type)) xc = theory;
        theory = "dft";
    }
    if (is_dft(theory) && !xc.empty() && is_hf_scf(scf_type)) {
        scf_type = xc;
    } else if (is_dft(theory) && xc.empty() && !is_hf_scf(scf_type)) {
        xc = scf_type;
    } else if (!is_dft(theory) && theory == "scf" && !xc.empty()) {
        theory = "dft";
        if (is_hf_scf(scf_type)) scf_type = xc;
    }

    params.setBasis(config.basis);
    params.setTheory(theory);
    params.setScfType(scf_type);
    params.setCharge(config.charge);
    params.setMultiplicity(config.multiplicity);

    if (theory == "dft" || theory == "sodft" || !xc.empty()) {
        const std::string xc_out =
            !xc.empty()
                ? xc
                : (!is_hf_scf(scf_type) ? scf_type : std::string("b3lyp"));
        std::string block = "dft\n  xc " + xc_out + "\n  iterations 200\n";
        if (config.multiplicity > 1) block += "  odft\n";
        if (config.dft_energy_convergence != 0.0) {
            if (!std::isfinite(config.dft_energy_convergence) ||
                !(config.dft_energy_convergence > 0.0)) {
                throw std::invalid_argument(
                    "--nwchem-dft-energy-convergence must be finite and "
                    "positive");
            }
            char formatted[64];
            const auto written = std::to_chars(
                formatted, formatted + sizeof formatted,
                config.dft_energy_convergence, std::chars_format::general);
            if (written.ec != std::errc{}) {
                throw std::invalid_argument(
                    "--nwchem-dft-energy-convergence must be finite and "
                    "positive");
            }
            block += "  convergence energy " +
                     std::string(formatted, written.ptr) + "\n";
        }
        block += "end\n";
        auto blocks = params.initInputBlocks(1);
        blocks.set(0, block);
    }
}

#endif

void printGroupedHelp(const char* progname)
{
    std::cout << colorizer.heading("gprn -- GP-accelerated NEB chain driver")
              << "\n\n";
    std::cout << "Usage: " << progname
              << " --reactant <r.con> --product <p.con> [options]\n";

    std::size_t width = 0;
    for (const auto& e: kFlagDocs)
        width = std::max(width, std::strlen(e.spec));

    // One heading per group, in the order groups first appear, so a row
    // listed away from the rest of its group still prints under it.
    std::vector<const char*> groups;
    for (const auto& e: kFlagDocs) {
        const bool seen = std::any_of(
            groups.begin(), groups.end(),
            [&](const char* g) { return std::strcmp(g, e.group) == 0; });
        if (!seen) groups.push_back(e.group);
    }
    for (const char* group: groups) {
        std::cout << "\n" << colorizer.heading(group) << "\n";
        for (const auto& e: kFlagDocs) {
            if (std::strcmp(e.group, group) != 0) continue;
            std::cout << "  " << std::left << std::setw(static_cast<int>(width))
                      << e.spec << "  " << e.desc << "\n";
        }
    }
    std::cout << "\n--help, -h" << std::string(width - 8, ' ')
              << "  Show this help message and exit.\n";
}

gpr::neb::MmfHandoffPolicy parseMmfHandoffPolicy(std::string_view value)
{
    using gpr::neb::MmfHandoffPolicy;
    if (value == "auto") return MmfHandoffPolicy::Auto;
    if (value == "adaptive") return MmfHandoffPolicy::ClassicalAdaptive;
    if (value == "gp-band-fallback") return MmfHandoffPolicy::GpBandFallback;
    rejectFlagValue("--mmf-handoff-policy", std::string(value));
}

const char* mmfHandoffPolicyName(gpr::neb::MmfHandoffPolicy policy)
{
    using gpr::neb::MmfHandoffPolicy;
    switch (policy) {
        case MmfHandoffPolicy::Auto:
            return "auto";
        case MmfHandoffPolicy::ClassicalAdaptive:
            return "adaptive";
        case MmfHandoffPolicy::GpBandFallback:
            return "gp-band-fallback";
    }
    return "invalid";
}

// ---- parseCli ----------------------------------------------------------
//
// Declarative argum::Parser registration, mirroring the style used by
// eOn's client/CommandLine.cpp: one Option per flag, a small lambda
// handler, real validation stays in the strict enum parsers below.
// Every value-taking boolean flag accepts the same true/false vocabulary and
// rejects all other values. The --no-* negation flags are separate
// zero-argument Options that force false.
namespace {

std::unordered_set<std::string>& touchedCliFlags()
{
    static std::unordered_set<std::string> flags;
    return flags;
}

}  // namespace

void resetCliFlagTouches()
{
    touchedCliFlags().clear();
}

void noteCliFlag(const char* name)
{
    if (name != nullptr) touchedCliFlags().insert(name);
}

bool cliFlagTouched(const std::string& flag)
{
    return touchedCliFlags().count(flag) != 0;
}

CliArgs parseCli(int argc, char** argv)
{
    using Argum::Option;
    using Argum::Parser;

    resetCliFlagTouches();
    CliArgs a;
    // Backing storage for CliArgs's raw `const char*` fields. A deque
    // never invalidates existing element addresses on further
    // insertion (unlike vector, which can move/reallocate), so pointers
    // handed out mid-parse stay valid for the life of the process --
    // required because the compiled-in GprnCliTest calls parseCli()
    // more than once per process.
    static std::deque<std::string> str_storage;

#ifdef USE_CAPNP
    std::string config_path;
    bool has_config = false;
    bool help_requested = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument(argv[i]);
        if (argument == "--") break;
        if (argument == "--help" || argument == "-h") help_requested = true;
        if (argument == "--config" && i + 1 < argc) {
            config_path = argv[++i];
            has_config = true;
        } else if (argument.starts_with("--config=")) {
            config_path = argument.substr(std::string_view("--config=").size());
            has_config = true;
        }
    }
    if (has_config && !help_requested) {
        a.config_is_toml = gpr::io::isTomlConfigPath(config_path);
        {
            try {
                gpr::io::UnifiedConfigMessage message(config_path);
                if (a.config_is_toml) {
                    applyConfigFileToCliArgs(message, a, str_storage);
                } else if (message.reader().hasPotentialConfig()) {
                    capnp::MallocMessageBuilder oracle;
                    oracle.setRoot(message.reader().getPotentialConfig());
                    const auto words = capnp::messageToFlatArray(oracle);
                    const auto bytes = words.asBytes();
                    a.potential_parameters.assign(bytes.begin(), bytes.end());
                }
            } catch (const std::exception& error) {
                std::cerr << "--config " << config_path << ": " << error.what()
                          << "\n";
                std::exit(1);
            }
        }
    }
#endif

    auto bopt = [](std::string_view name, std::string_view v) {
        if (v == "true" || v == "1" || v == "yes" || v == "on") return true;
        if (v == "false" || v == "0" || v == "no" || v == "off") return false;
        throw std::invalid_argument(std::string(name) +
                                    " expects true or false, got '" +
                                    std::string(v) + "'");
    };
    auto toStr = [](std::string_view v) { return std::string(v); };

    Parser parser;

    auto boolOpt = [&](const char* name, bool& field) {
        parser.add(Option(name).argName("BOOL").handler(
            [&field, bopt, name](std::string_view v) {
                noteCliFlag(name);
                field = bopt(name, v);
            }));
    };
    auto triOpt = [&](const char* name, int& field) {
        parser.add(Option(name).argName("BOOL").handler(
            [&field, bopt, name](std::string_view v) {
                noteCliFlag(name);
                field = bopt(name, v) ? 1 : 0;
            }));
    };
    auto intOpt = [&](const char* name, int& field) {
        parser.add(Option(name).argName("N").handler(
            [&field, name](std::string_view v) {
                noteCliFlag(name);
                field = gpr::cli::requireCliInt(name, v);
            }));
    };
    auto longOpt = [&](const char* name, long& field) {
        parser.add(Option(name).argName("N").handler(
            [&field, name](std::string_view v) {
                noteCliFlag(name);
                field = gpr::cli::requireCliLong(name, v);
            }));
    };
    auto u64Opt = [&](const char* name, uint64_t& field) {
        parser.add(Option(name).argName("N").handler(
            [&field, name](std::string_view v) {
                noteCliFlag(name);
                field = gpr::cli::requireCliUint64(name, v);
            }));
    };
    auto uintOpt = [&](const char* name, unsigned int& field) {
        parser.add(Option(name).argName("N").handler(
            [&field, name](std::string_view v) {
                noteCliFlag(name);
                field = gpr::cli::requireCliUnsigned(name, v);
            }));
    };
    auto doubleOpt = [&](const char* name, double& field) {
        parser.add(Option(name).argName("VALUE").handler(
            [&field, name](std::string_view v) {
                noteCliFlag(name);
                field = gpr::cli::requireCliDouble(name, v);
            }));
    };
    auto strOpt = [&](const char* name, std::string& field) {
        parser.add(Option(name).argName("VALUE").handler(
            [&field, toStr, name](std::string_view v) {
                noteCliFlag(name);
                field = toStr(v);
            }));
    };
    auto cstrOpt = [&](const char* name, const char*& field) {
        parser.add(Option(name).argName("VALUE").handler(
            [&field, name](std::string_view v) {
                noteCliFlag(name);
                str_storage.emplace_back(v);
                field = str_storage.back().c_str();
            }));
    };
    auto flagFalse = [&](const char* name, bool& field) {
        parser.add(Option(name).handler([&field, name] {
            noteCliFlag(name);
            field = false;
        }));
    };

    parser.add(Option("--help", "-h").handler([&] {
        printGroupedHelp(argc > 0 ? argv[0] : "gprn");
        std::exit(0);
    }));
    parser.add(Option("--predict-sum")
                   .argName("compensated|scheme1|scheme2|kernel_float")
                   .handler([](std::string_view value) {
                       const std::string text(value);
                       if (!gpr::linalg::selectPredictProduct(text.c_str())) {
                           std::cerr << "unknown --predict-sum " << text
                                     << "\n";
                           std::exit(2);
                       }
                   }));
    parser.add(Option("--quiet").handler([&] {
        noteCliFlag("--quiet");
        a.quiet = true;
        a.verbose = false;
    }));
    parser.add(Option("--verbose").handler([&] {
        noteCliFlag("--verbose");
        a.verbose = true;
        a.quiet = false;
    }));
    parser.add(Option("--dump-cli-args").handler([&] {
        noteCliFlag("--dump-cli-args");
        a.dump_cli_args = true;
    }));
    // The run reads the record before parseCli. Reaching this handler means
    // the file was not the whole command.
    parser.add(Option("--params").argName("FILE").handler([](std::string_view) {
        std::cerr << "Error: --params FILE is the whole command\n";
        std::exit(1);
    }));
    parser.add(Option("--no-cite").handler([&] {
        noteCliFlag("--no-cite");
        a.no_cite = true;
    }));

    // -- NEB core --
    cstrOpt("--gp-environment-types", a.gp_environment_types);
    cstrOpt("--gp-population-prior", a.gp_population_prior);
    cstrOpt("--reactant", a.reactant_file);
    cstrOpt("--product", a.product_file);
    cstrOpt("--config", a.config_file);
    intOpt("--nimages", a.n_images);
    strOpt("--nebmode", a.nebmode);
    boolOpt("--climbing-image", a.climbing_image);
    boolOpt("--ci-index-certificate", a.ci_index_certificate);
    boolOpt("--force-stop-certificate", a.force_stop_certificate);
    boolOpt("--band-midpoint-certificate", a.band_midpoint_certificate);
    boolOpt("--neb-hold-refined-spacing", a.hold_refined_spacing);
    boolOpt("--band-leak-bound", a.band_leak_bound);
    boolOpt("--irc-certificate", a.irc_certificate);
    parser.add(Option("--irc-saddle-hessian")
                   .argName("measured|model")
                   .handler([&](std::string_view value) {
                       const std::string text(value);
                       if (text != "measured" && text != "model")
                           throw std::invalid_argument(
                               "--irc-saddle-hessian requires measured or "
                               "model, got " +
                               text);
                       a.irc_saddle_hessian = text;
                   }));
    parser.add(Option("--vibrational-stencil")
                   .argName("full|vibrational")
                   .handler([&](std::string_view value) {
                       gpr::optim::VibrationalStencil mode;
                       if (!gpr::optim::parseVibrationalStencil(value, mode))
                           throw std::invalid_argument(
                               "--vibrational-stencil requires full or "
                               "vibrational, got " +
                               std::string(value));
                       a.vibrational_stencil =
                           gpr::optim::vibrationalStencilName(mode);
                   }));
    boolOpt("--gp-reactive-types", a.gp_reactive_types);
    boolOpt("--climbing-image-converged-only", a.climbing_image_converged_only);
    boolOpt("--kernel-support-freezes-band", a.kernel_support_freezes_band);
    doubleOpt("--ci-activation-tol", a.ci_activation_tol);
    doubleOpt("--ci-activation-factor", a.ci_activation_factor);
    doubleOpt("--converged-force", a.converged_force);
    parser.add(Option("--convergence-force-norm")
                   .argName("auto|l2|linf|max_force_on_atom")
                   .handler([&](std::string_view value) {
                       a.convergence_force_norm =
                           gpr::forceNormName(gpr::parseForceNorm(value));
                   }));
    intOpt("--max-iterations", a.max_iterations);
    intOpt("--linalg-threads", a.linalg_threads);
    parser.add(Option("--linalg-mode")
                   .argName("NAME")
                   .handler([&a, toStr](std::string_view v) {
                       const auto mode =
                           gpr::linalg::parseDistributedFactorization(v);
                       if (!mode)
                           throw std::invalid_argument(
                               "--linalg-mode requires reproducible or "
                               "library, got " +
                               toStr(v));
                       a.linalg_mode = *mode;
                   }));
    longOpt("--oracle-batch-chunk", a.oracle_batch_chunk);
    intOpt("--kernel-threads", a.kernel_threads);
    strOpt("--environment-gpu-library", a.environment_gpu_library);
    strOpt("--training-product-library", a.training_product_library);
    doubleOpt("--spring-constant", a.spring_constant);
    doubleOpt("--spring-constant-min", a.spring_constant_min);
    intOpt("--neb-max-inner-iter", a.neb_max_inner_iter);
    intOpt("--neb-reparam-period", a.reparam_period);
    doubleOpt("--neb-reparam-tol", a.reparam_tol);
    boolOpt("--neb-eon-inner-mode", a.eon_inner_mode);
    boolOpt("--geometric-spring", a.use_geometric_spring);
    boolOpt("--uncertainty-aware-projection", a.uncertainty_aware_projection);
    boolOpt("--oie-fixed-point-measured-step", a.oie_fixed_point_measured_step);
    boolOpt("--oie-fixed-point-reparam", a.oie_fixed_point_reparam);
    boolOpt("--oie-hook-reparam", a.oie_hook_reparam);

    // -- Path initialization --
    boolOpt("--idpp", a.use_idpp);
    parser.add(Option("--sidpp").argName("BOOL").handler(
        [&a, bopt](std::string_view v) {
            a.use_sidpp = bopt("--sidpp", v);
            a.sidpp_requested = a.use_sidpp;
        }));
    doubleOpt("--sidpp-alpha", a.sidpp_alpha);
    boolOpt("--sidpp-geodesic", a.sidpp_geodesic);
    boolOpt("--geodesic-retraction", a.geodesic_retraction);
    boolOpt("--relative-neighborhood-graph", a.use_relative_neighborhood_graph);
    boolOpt("--gp-geodesic-image-prior", a.use_geodesic_image_prior);
    boolOpt("--endpoint-assign", a.endpoint_assign);
    doubleOpt("--endpoint-assign-kmax", a.endpoint_assign_kmax);
    boolOpt("--midrun-realign", a.midrun_realign);
    uintOpt("--seed", a.seed);

    // -- L-BFGS inner relaxation --
    strOpt("--neb-band-engine", a.band_engine);
    doubleOpt("--neb-lbfgs-max-move", a.lbfgs_max_move);
    intOpt("--neb-lbfgs-memory", a.lbfgs_memory);
    doubleOpt("--gp-local-fraction", a.gp_local_fraction);
    doubleOpt("--gp-local-radius", a.gp_local_radius);
    intOpt("--gp-local-window", a.gp_local_window);
    doubleOpt("--gp-local-trust", a.gp_local_trust);
    intOpt("--gp-local-inner-max", a.gp_local_inner_max);
    intOpt("--gp-local-refit-iters", a.gp_local_refit_iters);
    boolOpt("--gp-local-sweep", a.gp_local_sweep);
    intOpt("--gp-local-refit-every", a.gp_local_refit_every);
    doubleOpt("--gp-local-noise", a.gp_local_noise);
    doubleOpt("--gp-local-pair-cutoff", a.gp_local_pair_cutoff);
    doubleOpt("--gp-local-pair-spacing", a.gp_local_pair_spacing);
    intOpt("--gp-local-cycles", a.gp_local_cycles);
    doubleOpt("--gp-local-pair-split", a.gp_local_pair_split);
    doubleOpt("--gp-local-pair-tail-refresh", a.gp_local_pair_tail_refresh);
    doubleOpt("--gp-local-far-trust", a.gp_local_far_trust);
    boolOpt("--gp-local-residual", a.gp_local_residual);
    boolOpt("--gp-local-keep-memory", a.gp_local_keep_memory);
    boolOpt("--gp-local-phase", a.gp_local_phase);
    boolOpt("--gp-local-safeguard", a.gp_local_safeguard);
    doubleOpt("--gp-local-grow-radius", a.gp_local_grow_radius);
    boolOpt("--gp-local-jacobi", a.gp_local_jacobi);
    intOpt("--gp-local-batch", a.gp_local_batch);
    intOpt("--gp-local-batch-growth", a.gp_local_batch_growth);
    intOpt("--gp-local-batch-max", a.gp_local_batch_max);
    intOpt("--gp-local-sweep-images", a.gp_local_sweep_images);
    boolOpt("--gp-local-initial-sweep", a.gp_local_initial_sweep);
    doubleOpt("--gp-local-inner-tol", a.gp_local_inner_tol);
    doubleOpt("--gp-local-far-refresh", a.gp_local_far_refresh);
    doubleOpt("--neb-lbfgs-inverse-curvature", a.lbfgs_inverse_curvature);
    doubleOpt("--neb-lbfgs-finite-difference", a.lbfgs_finite_difference);
    boolOpt("--neb-lbfgs-auto-scale", a.lbfgs_auto_scale);
    boolOpt("--neb-lbfgs-angle-reset", a.lbfgs_angle_reset);
    boolOpt("--neb-lbfgs-distance-reset", a.lbfgs_distance_reset);
    intOpt("--neb-lbfgs-sketch-history", a.lbfgs_sketch_history);
    u64Opt("--neb-lbfgs-sketch-seed", a.lbfgs_sketch_seed);
    intOpt("--neb-lbfgs-sketch-h0-rank", a.lbfgs_sketch_h0_rank);
    doubleOpt("--neb-lbfgs-sketch-h0-eps", a.lbfgs_sketch_h0_eps);
    doubleOpt("--neb-lbfgs-newton-agreement", a.lbfgs_newton_agreement);

    // -- OCINEB / MMF burst --
    boolOpt("--use-mmf", a.use_mmf);
    parser.add(Option("--mmf-handoff-policy")
                   .argName("POLICY")
                   .handler([&a](std::string_view value) {
                       a.mmf_handoff_policy = parseMmfHandoffPolicy(value);
                   }));
    boolOpt("--rg-minmode-dimer", a.rg_minmode_dimer);
    doubleOpt("--mmf-trigger-force", a.mmf_trigger_force);
    doubleOpt("--mmf-trigger-factor", a.mmf_trigger_factor);
    longOpt("--mmf-max-steps", a.mmf_max_steps);
    doubleOpt("--mmf-angle-tol", a.mmf_angle_tol);
    intOpt("--mmf-max-phases", a.mmf_max_phases);
    intOpt("--mmf-max-inner-iter", a.mmf_max_inner_iter);
    doubleOpt("--dimer-kappa-beta", a.dimer_kappa_beta);
    intOpt("--mmf-max-rot-iter", a.mmf_max_rot_iter);
    boolOpt("--mmf-eval-image1", a.mmf_eval_image1);
    doubleOpt("--mmf-perturb", a.mmf_perturb);
    boolOpt("--mmf-keep-improving", a.mmf_keep_improving);
    doubleOpt("--mmf-imspe-soft-threshold", a.mmf_imspe_soft_threshold);

    // -- Acquisition / OIE (--acquisition itself lives in "GP model") --
    boolOpt("--three-phase-picker", a.use_three_phase_picker);
    flagFalse("--no-three-phase-picker", a.use_three_phase_picker);
    intOpt("--oie-evals", a.evals_per_iter);
    boolOpt("--use-psis-laplace", a.use_psis_laplace);
    boolOpt("--use-psis-deterministic", a.use_psis_deterministic);
    boolOpt("--use-delta-method", a.use_delta_method);
    parser.add(Option("--rff-features")
                   .argName("N")
                   .handler([&a](std::string_view value) {
                       if (value == "auto") {
                           a.rff_features = -1;
                           return;
                       }
                       const std::string text(value);
                       std::size_t pos = 0;
                       int parsed = 0;
                       try {
                           parsed = std::stoi(text, &pos);
                       } catch (const std::exception&) {
                           throw std::invalid_argument(
                               "--rff-features requires a non-negative "
                               "integer or auto, got " +
                               text);
                       }
                       if (pos != text.size() || parsed < 0) {
                           throw std::invalid_argument(
                               "--rff-features requires a non-negative "
                               "integer or auto, got " +
                               text);
                       }
                       a.rff_features = parsed;
                   }));
    parser.add(Option("--rff-force-tol-fraction")
                   .argName("FRACTION")
                   .handler([&a](std::string_view value) {
                       const std::string text(value);
                       std::size_t pos = 0;
                       double parsed = 0.0;
                       try {
                           parsed = std::stod(text, &pos);
                       } catch (const std::exception&) {
                           throw std::invalid_argument(
                               "--rff-force-tol-fraction requires a number "
                               "in [0, 1), got " +
                               text);
                       }
                       if (pos != text.size()) {
                           throw std::invalid_argument(
                               "--rff-force-tol-fraction requires a number "
                               "in [0, 1), got " +
                               text);
                       }
                       a.rff_force_tol_fraction = parsed;
                   }));
    boolOpt("--gp-local-tier", a.gp_local_tier);

    // -- GP model (unified section; see printGroupedHelp) --
    parser.add(Option("--acquisition")
                   .argName("VALUE")
                   .handler([&a, toStr](std::string_view v) {
                       a.acquisition = parseAcquisitionType(toStr(v));
                   }));
    cstrOpt("--uncertainty-mode", a.uncertainty_mode);
    strOpt("--gp-variance-convention", a.variance_convention);
    parser.add(Option("--stable-posterior-variance").handler([&a]() {
        a.stable_posterior_variance = true;
    }));
    cstrOpt("--hyperparameter-mode", a.hyperparameter_mode);
    cstrOpt("--rgsaddle-library", a.rgsaddle_library);
    cstrOpt("--index-test", a.index_test);
    boolOpt("--rgsaddle-refine", a.rgsaddle_refine);
    boolOpt("--sella-min", a.sella_min);
    cstrOpt("--hyperparameter-objective", a.hyperparameter_objective);
    strOpt("--trust-metric", a.trust_metric);
    boolOpt("--seed-full-chain", a.seed_full_chain);
    flagFalse("--no-seed-full-chain", a.seed_full_chain);
    strOpt("--secant-hessian-method", a.secant_hessian_method);
    boolOpt("--secant-hessian-consistency", a.secant_hessian_consistency);
    boolOpt("--secant-quadratic-mean", a.secant_quadratic_mean);
    boolOpt("--secant-seed-curvature", a.secant_seed_curvature);
    doubleOpt("--secant-consistency-tolerance", a.secant_consistency_tolerance);
    doubleOpt("--secant-fd-step", a.secant_fd_step);
    strOpt("--gp-model-profile", a.model_profile);
    boolOpt("--gp-nonperiodic", a.gp_nonperiodic);
    boolOpt("--gp-seed-con-forces", a.gp_seed_con_forces);
    boolOpt("--molecular-rigid-motion", a.remove_molecular_rigid_motion);
    doubleOpt("--gp-frozen-activation-distance",
              a.gp_frozen_activation_distance);
    parser.add(Option("--nn-frozen")
                   .argName("N")
                   .handler([&a](std::string_view value) {
                       std::size_t consumed = 0;
                       a.nn_frozen = std::stoi(std::string(value), &consumed);
                       if (a.nn_frozen < 0 || consumed != value.size())
                           throw std::invalid_argument(
                               "--nn-frozen must be nonnegative");
                   }));
    flagFalse("--radius-only", a.nn_auto);
    parser.add(
        Option("--evict-frozen").handler([&a]() { a.evict_frozen = true; }));
    boolOpt("--gp-active-posterior", a.gp_active_posterior);
    boolOpt("--gp-environment-residuals", a.gp_environment_residuals);
    strOpt("--gp-metric-kernel", a.gp_metric_kernel);
    boolOpt("--gp-metric-kernel-only", a.gp_metric_kernel_only);
    boolOpt("--gp-atomic-environments", a.gp_atomic_environments);
    boolOpt("--gp-additive-pair-residuals", a.gp_additive_pair_residuals);
    strOpt("--gp-prior-mean-statistic", a.gp_prior_mean_statistic);
    doubleOpt("--gp-pair-cutoff", a.gp_pair_cutoff);
    doubleOpt("--gp-pair-cutoff-width", a.gp_pair_cutoff_width);
    boolOpt("--gp-zbl-prior-mean", a.use_zbl_prior_mean);
    boolOpt("--gp-rigid-null-deflation", a.use_rigid_null_deflation);
    boolOpt("--gp-ff-prior-mean", a.use_ff_prior_mean);
    strOpt("--gp-prior-mean-potential", a.gp_prior_mean_potential);
    boolOpt("--gp-learn-noise", a.gp_learn_noise);
    doubleOpt("--gp-robust-nu", a.gp_robust_nu);
    boolOpt("--gp-fit-step-stop", a.gp_fit_step_stop);
    boolOpt("--gp-no-output-norm", a.disable_output_norm);
    boolOpt("--gp-output-scale-floor", a.output_scale_floor);
    boolOpt("--gp-virtual-obs", a.gp_virtual_obs);
    doubleOpt("--gp-virtual-obs-noise", a.gp_virtual_obs_noise);
    boolOpt("--gp-drift-budget", a.gp_drift_budget);
    boolOpt("--gp-channel-survey", a.gp_channel_survey);
    boolOpt("--gp-geodesic-prior", a.gp_geodesic_prior);
    boolOpt("--gp-chem-hyper", a.gp_chem_hyper);
    boolOpt("--gp-adaptive-prune", a.gp_adaptive_prune);
    strOpt("--gp-observation-archive", a.gp_observation_archive);
    strOpt("--gp-init", a.gp_init);
    strOpt("--restart", a.restart);
    intOpt("--gp-adaptive-prune-growth", a.gp_adaptive_prune_growth);
    intOpt("--gp-adaptive-prune-max", a.gp_adaptive_prune_max);
    boolOpt("--gp-resolution-dedup", a.gp_resolution_dedup);
    boolOpt("--gp-endpoint-symmetry", a.gp_endpoint_symmetry);
    intOpt("--gp-refit-cadence", a.gp_refit_cadence);
    boolOpt("--gp-outer-budget-per-image", a.gp_outer_budget_per_image);
    doubleOpt("--gp-variance-spread-factor", a.gp_variance_spread_factor);
    boolOpt("--gp-hssvd", a.use_hssvd_solver);
    boolOpt("--gp-hssvd-objective-contractions",
            a.use_hssvd_objective_contractions);
    doubleOpt("--gp-hssvd-dual-chop-tol", a.hssvd_dual_chop_tol);
    intOpt("--gp-hssvd-dual-randomized-sketch", a.hssvd_dual_randomized_sketch);
    boolOpt("--gp-hssvd-dual-lapack-rrr", a.hssvd_dual_lapack_rrr);
    intOpt("--gp-hssvd-local-active-set-size", a.hssvd_local_active_set_size);
    intOpt("--gp-hssvd-local-posterior-active-set-size",
           a.hssvd_local_posterior_active_set_size);
    intOpt("--neb-per-image-min-train", a.per_image_min_train);
    intOpt("--neb-per-image-knn", a.per_image_knn);
    intOpt("--gp-fps-history", a.gp_fps_history);
    boolOpt("--gp-map-warm-start", a.gp_map_warm_start);
    boolOpt("--gp-anneal-stage", a.gp_anneal_stage);
    intOpt("--gp-anneal-budget", a.gp_anneal_budget);
    intOpt("--gp-anneal-replicas", a.gp_anneal_replicas);
    intOpt("--gp-anneal-every", a.gp_anneal_every);
    intOpt("--gp-variance-subset", a.gp_variance_subset);
    doubleOpt("--ci-stencil-step", a.ci_stencil_step);
    parser.add(Option("--gp-opt-tol")
                   .argName("VALUE")
                   .handler([&](std::string_view value) {
                       a.gp_opt_tol =
                           gpr::cli::requireCliDouble("--gp-opt-tol", value);
#ifdef USE_CAPNP
                       a.gp_initialization.tolerance_func = a.gp_opt_tol;
                       a.gp_initialization.tolerance_sol = a.gp_opt_tol;
#endif
                   }));
    doubleOpt("--theta-shift-skip-tol", a.theta_shift_skip_tol);
    boolOpt("--theta-shift-skip-auto", a.theta_shift_skip_auto);
    boolOpt("--scalefree-trust", a.scalefree_trust);
    doubleOpt("--scalefree-tau", a.scalefree_tau);
    boolOpt("--ls-prior", a.ls_prior);
    boolOpt("--gp-lognormal-magn-prior", a.lognormal_magn_prior);
    boolOpt("--gp-ls-seed-chemical-floor", a.ls_seed_chemical_floor);
    boolOpt("--principled-nugget", a.principled_nugget);
    boolOpt("--gp-subset-failure-escalation", a.subset_failure_escalation);
    boolOpt("--gp-skip-unchanged-subset-fit", a.skip_unchanged_subset_fit);
    boolOpt("--gp-evidence-refit-trigger", a.evidence_refit_trigger);
    doubleOpt("--kappa-max", a.kappa_max);
    doubleOpt("--gp-initial-log-move", a.gp_initial_log_move);
    parser.add(Option("--gp-initial-log-move-scope")
                   .argName("SCOPE")
                   .handler([&a](std::string_view v) {
                       if (v == "first-step")
                           a.gp_initial_log_move_session = false;
                       else if (v == "session")
                           a.gp_initial_log_move_session = true;
                       else
                           throw std::invalid_argument(
                               "--gp-initial-log-move-scope requires "
                               "first-step or session");
                   }));
    intOpt("--scalapack-block-size", a.scalapack_block_size);
    intOpt("--scalapack-nprow", a.scalapack_nprow);

    // -- Trust / certificates --
    boolOpt("--use-adaptive-trust", a.use_adaptive_trust);
    boolOpt("--rho-trust", a.rho_trust);
    doubleOpt("--trust-radius", a.trust_radius);
    doubleOpt("--trust-adaptive-A", a.trust_adaptive_A);
    doubleOpt("--trust-adaptive-floor", a.trust_adaptive_floor);
    doubleOpt("--trust-t-min", a.trust_t_min);
    doubleOpt("--inner-unc-relative", a.inner_unc_relative);
    doubleOpt("--unc-convergence", a.unc_convergence);
    boolOpt("--restricted-variance-acquisition",
            a.restricted_variance_acquisition);
    doubleOpt("--ucb-kappa", a.ucb_kappa);
    triOpt("--use-triplet", a.use_triplet);
    triOpt("--dimer-use-global-gp", a.dimer_use_global_gp);
    triOpt("--dimer-analytic-curvature", a.dimer_analytic_curvature);
    intOpt("--gp-hutch-probes", a.hutch_num_probes);
    doubleOpt("--inner-conv-tol", a.inner_conv_tol);
    doubleOpt("--gp-tol-divisor", a.gp_tol_divisor);
    intOpt("--num-bigiter-initparam", a.num_bigiter_initparam);
    doubleOpt("--trust-delta-explore", a.trust_delta_explore);
    intOpt("--trust-half-life", a.trust_half_life);
    doubleOpt("--trust-ratio-at-limit", a.trust_ratio_at_limit);
    parser.add(
        Option("--use-prune")
            .argName("BOOL")
            .handler(
                [&a, bopt](std::string_view value) {
                    (void)bopt("--use-prune", value);
                    a.use_prune = false;
                    std::cerr
                        << "warning: --use-prune is deprecated and ignored; "
                           "use --gp-adaptive-prune for bounded active sets\n";
                }));
    parser.add(Option("--no-prune").handler([&a] {
        a.use_prune = false;
        std::cerr << "warning: --no-prune is deprecated and ignored\n";
    }));
    doubleOpt("--variance-accept-tau", a.variance_accept_tau);
    doubleOpt("--variance-accept-tau-relative", a.variance_accept_tau_relative);
    doubleOpt("--imspe-refit-skip-relative-tol",
              a.imspe_refit_skip_relative_tol);

    // -- Oracle / potential --
    gpr::cli::addPotentialOptions(parser, a, [](std::string_view value) {
        str_storage.emplace_back(value);
        return str_storage.back().c_str();
    });
    parser.add(Option("--metatomic-rotations")
                   .argName("N")
                   .handler([&a](std::string_view value) {
                       a.metatomic_rotations =
                           Argum::parseIntegral<long>(value);
                       if (a.metatomic_rotations < 0)
                           throw std::invalid_argument(
                               "--metatomic-rotations must be nonnegative");
                       a.potential_overrides.insert("n_symmetry_rotations");
                   }));
    parser.add(
        Option("--metatomic-lebedev")
            .argName("N")
            .handler([&a](std::string_view v) {
                a.metatomic_lebedev =
                    gpr::cli::requireCliInt("--metatomic-lebedev", v);
                if (a.metatomic_lebedev != 0 && a.metatomic_lebedev != 6 &&
                    a.metatomic_lebedev != 14 && a.metatomic_lebedev != 26) {
                    std::cerr << "invalid --metatomic-lebedev: " << v
                              << " (expected 0, 6, 14, or 26)\n";
                    std::exit(1);
                }
            }));
    boolOpt("--oracle-ira-align", a.oracle_ira_align);
    parser.add(Option("--metatomic-so3-probe")
                   .argName("BOOL")
                   .handler([&a, bopt](std::string_view value) {
                       a.metatomic_so3_probe =
                           bopt("--metatomic-so3-probe", value);
                       a.potential_overrides.insert("so3_probe_scatter");
                   }));
    parser.add(Option("--metatomic-deterministic")
                   .argName("BOOL")
                   .handler([&a, bopt](std::string_view value) {
                       a.metatomic_deterministic =
                           bopt("--metatomic-deterministic", value);
                       a.potential_overrides.insert("torch_determinism");
                   }));
    parser.add(Option("--metatomic-so3-policy")
                   .argName("VALUE")
                   .handler([&a](std::string_view v) {
                       a.metatomic_so3_policy = parseMetatomicSO3Policy(v);
                   }));
    doubleOpt("--max-wall-seconds", a.max_wall_seconds);
    intOpt("--band-refinements", a.band_refinements);
    doubleOpt("--band-certificate-force-scale", a.band_certificate_force_scale);
    doubleOpt("--first-attempt-wall-seconds", a.first_attempt_wall_seconds);
    boolOpt("--gp-manifold-chart", a.gp_manifold_chart);
    doubleOpt("--saddle-polish-force", a.saddle_polish_force);
    intOpt("--saddle-polish-max-steps", a.saddle_polish_max_steps);
    parser.add(Option("--metatomic-uncertainty")
                   .argName("RMS")
                   .handler([&a](std::string_view value) {
                       a.metatomic_uncertainty =
                           Argum::parseFloatingPoint<double>(value);
                       a.potential_overrides.insert("uncertainty_threshold");
                   }));
    strOpt("--nwchem-basis", a.nwchem_basis);
    strOpt("--nwchem-theory", a.nwchem_theory);
    strOpt("--nwchem-scf-type", a.nwchem_scf_type);
    strOpt("--nwchem-dft-xc", a.nwchem_dft_xc);
    doubleOpt("--nwchem-dft-energy-convergence",
              a.nwchem_dft_energy_convergence);
    intOpt("--nwchem-charge", a.nwchem_charge);
    intOpt("--nwchem-multiplicity", a.nwchem_multiplicity);

    // -- Output / report --
    cstrOpt("--output", a.output);
    strOpt("--mlflow-store", a.mlflow_store);
    strOpt("--mlflow-tracking-uri", a.mlflow_tracking_uri);
    strOpt("--mlflow-experiment", a.mlflow_experiment);
    strOpt("--mlflow-run-name", a.mlflow_run_name);
    parser.add(Option("--mlflow-tag")
                   .argName("KEY=VALUE")
                   .handler([&](std::string_view v) {
                       a.mlflow_tags.emplace_back(v);
                   }));
    doubleOpt("--mlflow-timeout-seconds", a.mlflow_timeout_seconds);
    cstrOpt("--write-con", a.con_output);
    cstrOpt("--con-output", a.con_output);
    cstrOpt("--oracle-stencil", a.oracle_stencil_output);
    doubleOpt("--oracle-stencil-step", a.oracle_stencil_step);
    boolOpt("--trace-band-history", a.trace_band_history);
    flagFalse("--no-trace-band-history", a.trace_band_history);
    boolOpt("--gp-trace", a.gp_trace);
    boolOpt("--full-h5", a.full_h5);
    cstrOpt("--trace-con", a.trace_con_output);
    intOpt("--gp-report-level", a.gp_report_level);
    boolOpt("--profile-predict-mean", a.profile_predict_mean);
    boolOpt("--profile-energy-split", a.profile_energy_split);
    boolOpt("--profile-gradient-split", a.profile_gradient_split);

    try {
        parser.parse(argc, argv);
    } catch (const Argum::ParsingException& ex) {
        std::cerr << colorizer.error(ex.message()) << '\n';
        std::exit(1);
    }
    // Each seeding flag selects its initializer on its own. The band
    // builder gates every IDPP variant on use_idpp and reads use_sidpp
    // and sidpp_geodesic as the variant, so a request for SIDPP or for the
    // geodesic SIDPP turns the gate on. Without this, --sidpp-geodesic true
    // alone left the band at the linear interpolation.
    if (a.sidpp_geodesic) {
        a.use_sidpp = true;
        a.use_idpp = true;
    } else if (a.sidpp_requested) {
        a.use_idpp = true;
    }

#ifndef USE_CAPNP
    if (a.config_file != nullptr) {
        std::cerr << "--config requires a build with use_capnp=true\n";
        std::exit(1);
    }
#endif

    if (!(a.oracle_stencil_step > 0.0) ||
        !std::isfinite(a.oracle_stencil_step)) {
        std::cerr << "--oracle-stencil-step must be finite and positive\n";
        std::exit(1);
    }
    if (!std::isfinite(a.max_wall_seconds) || a.max_wall_seconds < 0.0) {
        std::cerr << "--max-wall-seconds must be finite and nonnegative\n";
        std::exit(1);
    }
    if (a.max_iterations < 0) {
        std::cerr << "--max-iterations must be nonnegative\n";
        std::exit(1);
    }
    gpr::neb::GPNEBConfig::requireLbfgsNewtonAgreement(
        a.lbfgs_newton_agreement);
    gpr::detail::validateRigidNullDeflationConfiguration(
        a.use_rigid_null_deflation, a.principled_nugget);
    if (!a.dump_cli_args && (!a.reactant_file || !a.product_file)) {
        std::cerr
            << "Usage: gprn --reactant <r.con> --product <p.con> "
               "[--nimages N] --potential <name> [--model path.pt2] "
               "[--nebmode standard|aie|oie|gp_aie|gp_oie|gp_local] "
               "[--converged-force eV/A] "
               "[--max-iterations N] [--neb-max-inner-iter N] "
               "[--oie-fixed-point-measured-step true|false] "
               "[--oie-fixed-point-reparam true|false] "
               "[--oie-hook-reparam true|false] "
               "[--output gpr_neb_out.h5] [--write-con neb.con] "
               "[--acquisition priorityCascade|tpe|psbax|ucb|imspe|ei|"
               "max_variance|max_force|thompson] [--trace-band-history true] "
               "[--trace-con neb_trace.con] "
               "[--scalefree-trust true|false] [--scalefree-tau <double>] "
               "[--ls-prior true|false] "
               "[--gp-lognormal-magn-prior true|false] "
               "[--principled-nugget true|false] "
               "[--gp-subset-failure-escalation true|false] "
               "[--gp-skip-unchanged-subset-fit true|false] "
               "[--gp-evidence-refit-trigger true|false] "
               "[--kappa-max <double>] [--gp-initial-log-move <double>] "
               "[--gp-initial-log-move-scope first-step|session] "
               "[--nwchem-basis <basis>] [--nwchem-theory scf|dft|b3lyp|...] "
               "[--nwchem-scf-type <rhf|uhf|rohf|xc>] "
               "[--nwchem-dft-xc <xc>] "
               "[--nwchem-dft-energy-convergence <hartree>] "
               "[--nwchem-charge <integer>] "
               "[--nwchem-multiplicity <2S+1>] "
               "[--config run.toml|params.bin]\n";
        std::exit(1);
    }
    return a;
}

// Prints every CliArgs field as a sorted "key=value" line, then the
// caller exits. Equivalence harness for the argum CLI port: this
// listing is captured before and after the parser rewrite, and the two
// captures must be byte-identical for the same argv.
std::vector<std::string> cliArgLines(const CliArgs& a)
{
    auto cstr = [](const char* s) {
        return s ? std::string(s) : std::string();
    };
    auto bstr = [](bool b) { return std::string(b ? "true" : "false"); };
    auto dstr = [](double v) {
        std::ostringstream oss;
        oss << std::setprecision(17) << v;
        return oss.str();
    };

    std::vector<std::string> lines;
    lines.reserve(160);
    auto add = [&](const std::string& key, const std::string& value) {
        lines.push_back(key + "=" + value);
    };

    add("gp_environment_types", cstr(a.gp_environment_types));
    add("gp_population_prior", cstr(a.gp_population_prior));
    add("gp_nonperiodic", bstr(a.gp_nonperiodic));
    add("molecular_rigid_motion", bstr(a.remove_molecular_rigid_motion));
    add("gp_frozen_activation_distance", dstr(a.gp_frozen_activation_distance));
    add("nn_frozen", std::to_string(a.nn_frozen));
    add("nn_auto", bstr(a.nn_auto));
    add("evict_frozen", bstr(a.evict_frozen));
    add("gp_manifold_chart", bstr(a.gp_manifold_chart));
    add("reactant_file", cstr(a.reactant_file));
    add("product_file", cstr(a.product_file));
    add("config_file", cstr(a.config_file));
    add("n_images", std::to_string(a.n_images));
    add("potential", a.potential);
    add("model_path", cstr(a.model_path));
    add("potential_config", a.potential_config);
    add("nebmode", a.nebmode);
    add("climbing_image", bstr(a.climbing_image));
    add("climbing_image_converged_only", bstr(a.climbing_image_converged_only));
    add("kernel_support_freezes_band", bstr(a.kernel_support_freezes_band));
    add("ci_activation_tol", dstr(a.ci_activation_tol));
    add("ci_activation_factor", dstr(a.ci_activation_factor));
    add("converged_force", dstr(a.converged_force));
    add("convergence_force_norm", a.convergence_force_norm);
    add("max_iterations", std::to_string(a.max_iterations));
    add("spring_constant", dstr(a.spring_constant));
    add("spring_constant_min", dstr(a.spring_constant_min));
    add("neb_max_inner_iter", std::to_string(a.neb_max_inner_iter));
    add("oie_fixed_point_measured_step", bstr(a.oie_fixed_point_measured_step));
    add("oie_fixed_point_reparam", bstr(a.oie_fixed_point_reparam));
    add("oie_hook_reparam", bstr(a.oie_hook_reparam));
    add("lbfgs_max_move", dstr(a.lbfgs_max_move));
    add("lbfgs_memory", std::to_string(a.lbfgs_memory));
    add("band_engine", a.band_engine);
    add("lbfgs_inverse_curvature", dstr(a.lbfgs_inverse_curvature));
    add("lbfgs_finite_difference", dstr(a.lbfgs_finite_difference));
    add("lbfgs_auto_scale", bstr(a.lbfgs_auto_scale));
    add("lbfgs_angle_reset", bstr(a.lbfgs_angle_reset));
    add("lbfgs_distance_reset", bstr(a.lbfgs_distance_reset));
    add("lbfgs_sketch_history", std::to_string(a.lbfgs_sketch_history));
    add("lbfgs_sketch_seed", std::to_string(a.lbfgs_sketch_seed));
    add("lbfgs_sketch_h0_rank", std::to_string(a.lbfgs_sketch_h0_rank));
    add("lbfgs_sketch_h0_eps", dstr(a.lbfgs_sketch_h0_eps));
    add("lbfgs_newton_agreement", dstr(a.lbfgs_newton_agreement));
    add("reparam_period", std::to_string(a.reparam_period));
    add("reparam_tol", dstr(a.reparam_tol));
    add("eon_inner_mode", bstr(a.eon_inner_mode));
    add("use_mmf", bstr(a.use_mmf));
    add("mmf_handoff_policy", mmfHandoffPolicyName(a.mmf_handoff_policy));
    add("rg_minmode_dimer", bstr(a.rg_minmode_dimer));
    add("mmf_trigger_force", dstr(a.mmf_trigger_force));
    add("mmf_trigger_factor", dstr(a.mmf_trigger_factor));
    add("mmf_max_steps", std::to_string(a.mmf_max_steps));
    add("mmf_angle_tol", dstr(a.mmf_angle_tol));
    add("mmf_max_phases", std::to_string(a.mmf_max_phases));
    add("mmf_max_inner_iter", std::to_string(a.mmf_max_inner_iter));
    add("dimer_kappa_beta", std::to_string(a.dimer_kappa_beta));
    add("mmf_max_rot_iter", std::to_string(a.mmf_max_rot_iter));
    add("mmf_eval_image1", bstr(a.mmf_eval_image1));
    add("mmf_perturb", dstr(a.mmf_perturb));
    add("mmf_keep_improving", bstr(a.mmf_keep_improving));
    add("endpoint_assign", bstr(a.endpoint_assign));
    add("endpoint_assign_kmax", dstr(a.endpoint_assign_kmax));
    add("midrun_realign", bstr(a.midrun_realign));
    add("use_idpp", bstr(a.use_idpp));
    add("use_sidpp", bstr(a.use_sidpp));
    add("sidpp_alpha", dstr(a.sidpp_alpha));
    add("sidpp_geodesic", bstr(a.sidpp_geodesic));
    add("geodesic_retraction", bstr(a.geodesic_retraction));
    add("use_relative_neighborhood_graph",
        bstr(a.use_relative_neighborhood_graph));
    add("use_geodesic_image_prior", bstr(a.use_geodesic_image_prior));
    add("use_geometric_spring", bstr(a.use_geometric_spring));
    add("uncertainty_aware_projection", bstr(a.uncertainty_aware_projection));
    add("acquisition", std::string(magic_enum::enum_name(a.acquisition)));
    add("use_three_phase_picker", bstr(a.use_three_phase_picker));
    add("seed_full_chain", bstr(a.seed_full_chain));
    add("secant_hessian_method", a.secant_hessian_method);
    add("secant_hessian_consistency", bstr(a.secant_hessian_consistency));
    add("secant_quadratic_mean", bstr(a.secant_quadratic_mean));
    add("secant_seed_curvature", bstr(a.secant_seed_curvature));
    add("secant_consistency_tolerance", dstr(a.secant_consistency_tolerance));
    add("secant_fd_step", dstr(a.secant_fd_step));
    add("evals_per_iter", std::to_string(a.evals_per_iter));
    add("seed", std::to_string(a.seed));
    add("linalg_threads", std::to_string(a.linalg_threads));
    add("linalg_mode",
        gpr::linalg::distributedFactorizationName(a.linalg_mode));
    add("kernel_threads", std::to_string(a.kernel_threads));
    add("environment_gpu_library", a.environment_gpu_library);
    add("training_product_library", a.training_product_library);
    add("output", cstr(a.output));
    add("con_output", cstr(a.con_output));
    add("oracle_stencil_output", cstr(a.oracle_stencil_output));
    add("oracle_stencil_step", dstr(a.oracle_stencil_step));
    add("trace_band_history", bstr(a.trace_band_history));
    add("trace_con_output", cstr(a.trace_con_output));
    add("full_h5", bstr(a.full_h5));
    add("gp_trace", bstr(a.gp_trace));
    add("oracle_path", a.oracle_path);
    add("potential_library", a.potential_library);
    add("potential_params", a.potential_params);
    add("engine_dir", a.engine_dir);
    add("device", a.device);
    add("task_name", a.task_name);
    add("uma_charge", std::to_string(a.uma_charge));
    add("uma_spin", std::to_string(a.uma_spin));
    add("lammps_params", a.lammps_params);
    add("cpmd_scf_max_iter", std::to_string(a.cpmd_scf_max_iter));
    add("cpmd_scf_convergence", std::to_string(a.cpmd_scf_convergence));
    add("cp2k_max_scf", std::to_string(a.cp2k_max_scf));
    add("cp2k_eps_scf", std::to_string(a.cp2k_eps_scf));
    add("metatomic_rotations", std::to_string(a.metatomic_rotations));
    add("metatomic_lebedev", std::to_string(a.metatomic_lebedev));
    add("oracle_ira_align", bstr(a.oracle_ira_align));
    add("metatomic_so3_probe", bstr(a.metatomic_so3_probe));
    add("metatomic_deterministic", bstr(a.metatomic_deterministic));
    add("metatomic_so3_policy",
        std::string(magic_enum::enum_name(a.metatomic_so3_policy)));
    add("max_wall_seconds", dstr(a.max_wall_seconds));
    add("band_refinements", std::to_string(a.band_refinements));
    add("band_certificate_force_scale", dstr(a.band_certificate_force_scale));
    add("band_midpoint_certificate", bstr(a.band_midpoint_certificate));
    add("ci_index_certificate", bstr(a.ci_index_certificate));
    add("force_stop_certificate",
        bstr(a.force_stop_certificate || a.oracle_stencil_output != nullptr));
    add("band_leak_bound", bstr(a.band_leak_bound));
    add("irc_certificate", bstr(a.irc_certificate));
    add("irc_saddle_hessian", a.irc_saddle_hessian);
    add("vibrational_stencil", a.vibrational_stencil);
    add("first_attempt_wall_seconds", dstr(a.first_attempt_wall_seconds));
    add("metatomic_uncertainty", dstr(a.metatomic_uncertainty));
    add("uncertainty_mode", cstr(a.uncertainty_mode));
    add("variance_convention", a.variance_convention);
    add("stable_posterior_variance", bstr(a.stable_posterior_variance));
    add("hyperparameter_mode", cstr(a.hyperparameter_mode));
    add("rgsaddle_library", cstr(a.rgsaddle_library));
    add("index_test", cstr(a.index_test));
    add("sella_min", bstr(a.sella_min));
    add("hyperparameter_objective", cstr(a.hyperparameter_objective));
    add("use_psis_laplace", bstr(a.use_psis_laplace));
    add("use_psis_deterministic", bstr(a.use_psis_deterministic));
    add("use_delta_method", bstr(a.use_delta_method));
    add("rff_features", a.rff_features == -1 ? std::string("auto")
                                             : std::to_string(a.rff_features));
    add("rff_force_tol_fraction", dstr(a.rff_force_tol_fraction));
    add("gp_local_tier", bstr(a.gp_local_tier));
    add("use_hssvd_solver", bstr(a.use_hssvd_solver));
    add("use_hssvd_objective_contractions",
        bstr(a.use_hssvd_objective_contractions));
    add("hssvd_dual_chop_tol", dstr(a.hssvd_dual_chop_tol));
    add("hssvd_dual_randomized_sketch",
        std::to_string(a.hssvd_dual_randomized_sketch));
    add("hssvd_dual_lapack_rrr", bstr(a.hssvd_dual_lapack_rrr));
    add("hssvd_local_active_set_size",
        std::to_string(a.hssvd_local_active_set_size));
    add("hssvd_local_posterior_active_set_size",
        std::to_string(a.hssvd_local_posterior_active_set_size));
    add("per_image_min_train", std::to_string(a.per_image_min_train));
    add("per_image_knn", std::to_string(a.per_image_knn));
    add("disable_output_norm", bstr(a.disable_output_norm));
    add("output_scale_floor", bstr(a.output_scale_floor));
    add("use_zbl_prior_mean", bstr(a.use_zbl_prior_mean));
    add("use_rigid_null_deflation", bstr(a.use_rigid_null_deflation));
    add("use_ff_prior_mean", bstr(a.use_ff_prior_mean));
    add("gp_prior_mean_potential", a.gp_prior_mean_potential);
    add("gp_learn_noise", bstr(a.gp_learn_noise));
    add("gp_robust_nu", dstr(a.gp_robust_nu));
    add("gp_fit_step_stop", bstr(a.gp_fit_step_stop));
    add("gp_virtual_obs", bstr(a.gp_virtual_obs));
    add("gp_virtual_obs_noise", dstr(a.gp_virtual_obs_noise));
    add("model_profile", a.model_profile);
    add("gp_active_posterior", bstr(a.gp_active_posterior));
    add("gp_environment_residuals", bstr(a.gp_environment_residuals));
    add("gp_metric_kernel", a.gp_metric_kernel);
    add("gp_metric_kernel_only", bstr(a.gp_metric_kernel_only));
    add("gp_atomic_environments", bstr(a.gp_atomic_environments));
    add("gp_additive_pair_residuals", bstr(a.gp_additive_pair_residuals));
    add("gp_prior_mean_statistic", a.gp_prior_mean_statistic);
    add("gp_pair_cutoff", dstr(a.gp_pair_cutoff));
    add("gp_pair_cutoff_width", dstr(a.gp_pair_cutoff_width));
    add("scalapack_block_size", std::to_string(a.scalapack_block_size));
    add("scalapack_nprow", std::to_string(a.scalapack_nprow));
    add("profile_predict_mean", bstr(a.profile_predict_mean));
    add("profile_energy_split", bstr(a.profile_energy_split));
    add("profile_gradient_split", bstr(a.profile_gradient_split));
    add("theta_shift_skip_tol", dstr(a.theta_shift_skip_tol));
    add("theta_shift_skip_auto", bstr(a.theta_shift_skip_auto));
    add("gp_fps_history", std::to_string(a.gp_fps_history));
    add("gp_map_warm_start", bstr(a.gp_map_warm_start));
    add("gp_anneal_stage", bstr(a.gp_anneal_stage));
    add("gp_anneal_budget", std::to_string(a.gp_anneal_budget));
    add("gp_anneal_replicas", std::to_string(a.gp_anneal_replicas));
    add("gp_anneal_every", std::to_string(a.gp_anneal_every));
    add("gp_variance_subset", std::to_string(a.gp_variance_subset));
    add("gp_opt_tol", dstr(a.gp_opt_tol));
    add("gp_report_level", std::to_string(a.gp_report_level));
    add("trust_metric", a.trust_metric);
    add("use_adaptive_trust", bstr(a.use_adaptive_trust));
    add("rho_trust", bstr(a.rho_trust));
    add("trust_radius", dstr(a.trust_radius));
    add("trust_adaptive_A", dstr(a.trust_adaptive_A));
    add("trust_adaptive_floor", dstr(a.trust_adaptive_floor));
    add("trust_t_min", dstr(a.trust_t_min));
    add("inner_unc_relative", dstr(a.inner_unc_relative));
    add("unc_convergence", dstr(a.unc_convergence));
    add("restricted_variance_acquisition",
        bstr(a.restricted_variance_acquisition));
    add("ucb_kappa", dstr(a.ucb_kappa));
    add("use_triplet", std::to_string(a.use_triplet));
    add("dimer_use_global_gp", std::to_string(a.dimer_use_global_gp));
    add("hutch_num_probes", std::to_string(a.hutch_num_probes));
    add("inner_conv_tol", dstr(a.inner_conv_tol));
    add("gp_tol_divisor", dstr(a.gp_tol_divisor));
    add("num_bigiter_initparam", std::to_string(a.num_bigiter_initparam));
    add("trust_delta_explore", dstr(a.trust_delta_explore));
    add("trust_half_life", std::to_string(a.trust_half_life));
    add("trust_ratio_at_limit", dstr(a.trust_ratio_at_limit));
    add("use_prune", bstr(a.use_prune));
    add("variance_accept_tau", dstr(a.variance_accept_tau));
    add("variance_accept_tau_relative", dstr(a.variance_accept_tau_relative));
    add("mmf_imspe_soft_threshold", dstr(a.mmf_imspe_soft_threshold));
    add("imspe_refit_skip_relative_tol", dstr(a.imspe_refit_skip_relative_tol));
    add("scalefree_trust", bstr(a.scalefree_trust));
    add("scalefree_tau", dstr(a.scalefree_tau));
    add("ls_prior", bstr(a.ls_prior));
    add("lognormal_magn_prior", bstr(a.lognormal_magn_prior));
    add("gp_ls_seed_chemical_floor", bstr(a.ls_seed_chemical_floor));
    add("principled_nugget", bstr(a.principled_nugget));
    add("gp_subset_failure_escalation", bstr(a.subset_failure_escalation));
    add("gp_skip_unchanged_subset_fit", bstr(a.skip_unchanged_subset_fit));
    add("gp_evidence_refit_trigger", bstr(a.evidence_refit_trigger));
    add("kappa_max", dstr(a.kappa_max));
    add("gp_initial_log_move", dstr(a.gp_initial_log_move));
    add("gp_initial_log_move_scope",
        a.gp_initial_log_move_session ? "session" : "first-step");
    add("nwchem_basis", a.nwchem_basis);
    add("nwchem_theory", a.nwchem_theory);
    add("nwchem_scf_type", a.nwchem_scf_type);
    add("nwchem_dft_xc", a.nwchem_dft_xc);
    add("nwchem_dft_energy_convergence", dstr(a.nwchem_dft_energy_convergence));
    add("nwchem_charge", std::to_string(a.nwchem_charge));
    add("nwchem_multiplicity", std::to_string(a.nwchem_multiplicity));
    add("dump_cli_args", bstr(a.dump_cli_args));
    add("no_cite", bstr(a.no_cite));
    add("quiet", bstr(a.quiet));
    add("verbose", bstr(a.verbose));
    add("mlflow_store", a.mlflow_store);
    add("mlflow_tracking_uri", a.mlflow_tracking_uri);
    add("mlflow_experiment", a.mlflow_experiment);
    add("mlflow_run_name", a.mlflow_run_name);

    std::sort(lines.begin(), lines.end());
    return lines;
}

void dumpCliArgs(const CliArgs& a)
{
    for (const auto& line: cliArgLines(a))
        std::cout << line << "\n";
    for (const auto& line: gpr::abi::reportLines())
        std::cout << line << "\n";
    std::cout << gpr::startup::annealLine(a.gp_anneal_stage) << "\n";
    std::cout << gpr::startup::linalgLine(
                     gpr::linalg::distributedFactorizationName(a.linalg_mode),
                     a.linalg_threads)
              << "\n";
}

namespace {

std::map<std::string, std::string> splitArgLines(
    const std::vector<std::string>& lines)
{
    std::map<std::string, std::string> fields;
    for (const std::string& line: lines) {
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        fields.emplace(line.substr(0, eq), line.substr(eq + 1));
    }
    return fields;
}

}  // namespace

std::vector<gpr::cli::ResolvedField> resolvedCliFields(const CliArgs& cli,
                                                       bool from_params)
{
    static constexpr std::pair<const char*, const char*> kFlagKeys[] = {
#include "FlagKeyMap.inc"
    };
    const CliArgs defaults;
    const auto values = splitArgLines(cliArgLines(cli));
    const auto baseline = splitArgLines(cliArgLines(defaults));
    std::vector<gpr::cli::ResolvedField> fields;
    fields.reserve(values.size());
    for (const auto& entry: values) {
        gpr::cli::ResolvedField field;
        field.key = entry.first;
        field.value = entry.second;
        const auto base = baseline.find(entry.first);
        const bool differs =
            base != baseline.end() && base->second != entry.second;
        bool touched = false;
        for (const auto& binding: kFlagKeys) {
            if (binding.second == entry.first && cliFlagTouched(binding.first))
                touched = true;
        }
        if (from_params)
            field.origin = "params";
        else if (touched && entry.first == "model_profile")
            field.origin = "profile";
        else if (touched)
            field.origin = "cli";
        else if (differs && cliFlagTouched("--config"))
            field.origin = "config";
        else if (differs)
            field.origin = "cli";
        else
            field.origin = "default";
        fields.push_back(std::move(field));
    }
    return fields;
}

}  // namespace gprn::driver
