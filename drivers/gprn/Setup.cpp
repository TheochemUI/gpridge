// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>
#include <optional>

#include "drivers/gprn/Gprn.h"
#include "managers/io/ConLatticeVectors.inl"

namespace gprn::driver {

/// Start the tracking run on the writer rank: every CLI value is a
/// parameter, the identity is written next to the output so a later stage
/// (validation) can attach its own metrics to the same run.
std::unique_ptr<gpr::track::MlflowRun> startTrackingRun(const CliArgs& cli,
                                                        int rank)
{
    if (rank != 0) return nullptr;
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
    options.tags["binary"] = "gprn";
    auto run = gpr::track::MlflowRun::start(options);
    if (!run) return nullptr;
    for (const auto& line: cliArgLines(cli)) {
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        run->logParam(line.substr(0, eq), line.substr(eq + 1));
    }
    run->flush();
    const std::filesystem::path output = cli.output ? cli.output : "";
    const std::filesystem::path identity =
        (output.has_parent_path() ? output.parent_path()
                                  : std::filesystem::path(".")) /
        "mlflow.run.json";
    std::ofstream(identity) << run->identityJson() << "\n";
    gpr::track::setActiveRun(run.get());
    return run;
}

std::string formatLatticeNumber(double value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument(
            "lattice_vectors value is not a finite decimal");
    char buf[64];
    const auto written = std::to_chars(buf, buf + sizeof buf, value,
                                       std::chars_format::general, 17);
    if (written.ec != std::errc{})
        throw std::invalid_argument(
            "lattice_vectors value is not a finite decimal");
    return std::string(buf, written.ptr);
}

// Leading comma and a lattice_vectors member, or empty when the key is
// absent. Band and trace writers splice this into metadata they already
// emit, and only when the reactant template carries the key.
std::string latticeVectorsJsonMember(const char* metadata_json)
{
    std::array<double, 9> lattice{};
    if (!gpr::io::readConLatticeVectors(metadata_json, lattice)) return {};
    std::string out = ", \"lattice_vectors\": [";
    for (int row = 0; row < 3; ++row) {
        if (row > 0) out += ',';
        out += '[';
        for (int col = 0; col < 3; ++col) {
            if (col > 0) out += ',';
            out += formatLatticeNumber(
                lattice[static_cast<std::size_t>(3 * row + col)]);
        }
        out += ']';
    }
    out += ']';
    return out;
}

LoadedFrame loadCon(const char* path)
{
    ::gpr::readcon_abi::requireCompatibleLibrary();
    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(path);
    if (!frame) {
        std::cerr << "could not read .con: " << path << "\n";
        std::exit(1);
    }
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    if (!cf) {
        readcon::free_rkr_frame(frame);
        std::cerr << "could not parse frame: " << path << "\n";
        std::exit(1);
    }

    gpr::AtomsConfiguration atoms_config;
    gpr::Coord R_init;
    gpr::InputParameters
        params;  // defaulted; only the geometry path
                 // touches it via loadAtomsConfigurationFromFrame.
    const FrameMetadata metadata(params, frame);
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init, params);

    LoadedFrame out;
    const Eigen::Index n_cols = R_init.cols();
    const Eigen::Index n_atoms = n_cols / 3;
    if (n_cols < 0 || n_cols != 3 * n_atoms ||
        static_cast<Eigen::Index>(cf->num_atoms) != n_atoms) {
        readcon::free_c_frame(cf);
        readcon::free_rkr_frame(frame);
        std::cerr << "inconsistent atom count in .con: " << path << "\n";
        std::exit(1);
    }
    out.positions.resize(n_cols);
    for (Eigen::Index k = 0; k < n_cols; ++k) {
        out.positions[k] = R_init(0, k);
        if (!std::isfinite(out.positions[k])) {
            readcon::free_c_frame(cf);
            readcon::free_rkr_frame(frame);
            std::cerr << "non-finite coordinate in .con: " << path << "\n";
            std::exit(1);
        }
    }

    out.atomic_numbers.resize(static_cast<size_t>(n_atoms));
    for (Eigen::Index i = 0; i < n_atoms; ++i)
        out.atomic_numbers[static_cast<size_t>(i)] =
            static_cast<int>(atoms_config.atomicNrs(0, i));

    const auto stored = gpr::io::frameEnergyForces(frame, *cf);
    if (stored.complete &&
        static_cast<Eigen::Index>(stored.forces.size()) == n_cols &&
        std::isfinite(stored.energy)) {
        bool finite_forces = true;
        for (std::size_t k = 0; k < stored.forces.size(); ++k) {
            if (!std::isfinite(stored.forces.data()[k])) {
                finite_forces = false;
                break;
            }
        }
        if (finite_forces) {
            out.energy = stored.energy;
            out.forces = Eigen::Map<const Eigen::VectorXd>(
                stored.forces.data(),
                static_cast<Eigen::Index>(stored.forces.size()));
            out.has_energy_forces = true;
        }
    }

    out.atom_ids.resize(static_cast<size_t>(n_atoms));
    out.moving_atoms.resize(static_cast<size_t>(n_atoms), 1);
    for (Eigen::Index i = 0; i < n_atoms; ++i) {
        const auto& atom = cf->atoms[static_cast<size_t>(i)];
        out.atom_ids[static_cast<size_t>(i)] = atom.atom_id;
        if (atom.is_fixed) {
            out.any_fixed = true;
            out.moving_atoms[static_cast<size_t>(i)] = 0;
        }
    }

    // A finite lattice_vectors basis in the metadata is the cell the
    // oracle was given (readcon CON-cell.1). Lengths and angles are the
    // fallback: exactly-90-degree cells keep the bit-exact diagonal box,
    // and anything else expands to the lower-triangular triclinic 3x3.
    // Fall back to the 25 A^3 box (Hermes ZBL eOn gh-188 workaround)
    // when the .con omits the cell.
    bool lengths_finite = true;
    bool any_length = false;
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(cf->cell[d])) lengths_finite = false;
        if (cf->cell[d] != 0.0) any_length = true;
    }
    bool angles_finite = true;
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(cf->angles[d])) angles_finite = false;
    }
    if (!lengths_finite || (any_length && !angles_finite)) {
        readcon::free_c_frame(cf);
        readcon::free_rkr_frame(frame);
        std::cerr << "non-finite cell in .con: " << path << "\n";
        std::exit(1);
    }
    bool got_cell =
        (cf->cell[0] > 0.0) && (cf->cell[1] > 0.0) && (cf->cell[2] > 0.0);
    const bool orthogonal = (cf->angles[0] == 90.0) &&
                            (cf->angles[1] == 90.0) && (cf->angles[2] == 90.0);
    std::array<double, 9> lattice{};
    if (gpr::io::readConLatticeVectors(metadata.get(), lattice)) {
        for (double component: lattice) {
            if (!std::isfinite(component)) {
                readcon::free_c_frame(cf);
                readcon::free_rkr_frame(frame);
                std::cerr << "non-finite cell in .con: " << path << "\n";
                std::exit(1);
            }
        }
        out.box = lattice;
        got_cell = gpr::geometry::cellIsMicLattice(out.box);
    } else if (got_cell && !orthogonal) {
        out.box = gpr::io::cellMatrixFromLengthsAndAngles(
            {cf->cell[0], cf->cell[1], cf->cell[2]},
            {cf->angles[0], cf->angles[1], cf->angles[2]});
    } else {
        for (int d = 0; d < 3; ++d) {
            out.box[3 * d + d] = got_cell ? cf->cell[d] : 25.0;
        }
    }
    for (double component: out.box) {
        if (!std::isfinite(component)) {
            readcon::free_c_frame(cf);
            readcon::free_rkr_frame(frame);
            std::cerr << "non-finite cell in .con: " << path << "\n";
            std::exit(1);
        }
    }
    // 25 A cubic vacuum (Baker endpoints, omitted-cell fallback) is
    // the oracle box, not a MIC lattice. A stored basis uses the same
    // rule on the matrix itself.
    out.has_cell = got_cell && gpr::geometry::cellIsMicLattice(out.box);

    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);
    return out;
}

// Total wall-clock seconds spent inside the true-potential oracle
// (pot.force), summed across every GP-NEB outer pick and CI-dimer burst.
// Compared against the end-to-end Elapsed time, this splits the run into
// oracle vs GP/host work so the actual wall bottleneck is measured, not
// assumed. Printed at the end of a writer-rank-0 run.
// Only the gprn driver reads this, and that driver is compiled only with
// readcon; without the guard the definition is dead in every other build.
double g_oracle_seconds = 0.0;

gpr::neb::NEBMode parseNebMode(const std::string& s)
{
    if (s == "standard") return gpr::neb::NEBMode::Standard;
    if (s == "oie") return gpr::neb::NEBMode::OIE;
    if (s == "aie") return gpr::neb::NEBMode::AIE;
    if (s == "gp_aie") return gpr::neb::NEBMode::GP_AIE;
    if (s == "gp_oie") return gpr::neb::NEBMode::GP_OIE;
    if (s == "gp_local") return gpr::neb::NEBMode::GP_LOCAL;
    rejectFlagValue("--nebmode", s);
}

// Mirror of main.cpp's --uncertainty-mode dispatch (lines 387-441).
// Returns the resolved enum so the caller can wire it onto the
// GPNEBConfig + the GP. nullptr -> MAP (legacy default).
gpr::UncertaintyMode parseUncertaintyMode(const char* s)
{
    if (s == nullptr) return gpr::UncertaintyMode::MAP;
    if (std::strcmp(s, "map") == 0) return gpr::UncertaintyMode::MAP;
    if (std::strcmp(s, "laplace") == 0) return gpr::UncertaintyMode::LAPLACE;
    if (std::strcmp(s, "laplace-slice") == 0 ||
        std::strcmp(s, "laplace_slice") == 0)
        return gpr::UncertaintyMode::LAPLACE_SLICE;
    if (std::strcmp(s, "eb") == 0) return gpr::UncertaintyMode::EB;
    if (std::strcmp(s, "svgd") == 0) return gpr::UncertaintyMode::SVGD;
    if (std::strcmp(s, "bma") == 0) return gpr::UncertaintyMode::BMA;
    rejectFlagValue("--uncertainty-mode", s);
}

gpr::HyperparameterOptimizationMode parseHyperparameterMode(const char* s)
{
    if (s == nullptr) return gpr::HyperparameterOptimizationMode::INLA;
    if (std::strcmp(s, "map_lbfgs") == 0 || std::strcmp(s, "lbfgs") == 0 ||
        std::strcmp(s, "bb") == 0) {
        return gpr::HyperparameterOptimizationMode::MAP_LBFGS;
    }
    if (std::strcmp(s, "scg") == 0) {
        return gpr::HyperparameterOptimizationMode::SCG;
    }
    if (std::strcmp(s, "rgmin_scg") == 0) {
        return gpr::HyperparameterOptimizationMode::RGMIN_SCG;
    }
    // rgmin:<method> selects the solver axis; the method itself is
    // applied by the caller through setRgminMethod.
    if (std::strncmp(s, "rgmin:", 6) == 0) {
        return gpr::HyperparameterOptimizationMode::RGMIN_OPT;
    }
    if (std::strcmp(s, "inla") == 0) {
        return gpr::HyperparameterOptimizationMode::INLA;
    }
    rejectFlagValue("--hyperparameter-mode", s);
}

gpr::HyperparameterObjectiveMode parseHyperparameterObjectiveMode(const char* s)
{
    if (s == nullptr) return gpr::HyperparameterObjectiveMode::NLML;
    if (std::strcmp(s, "loo") == 0 || std::strcmp(s, "loocv") == 0 ||
        std::strcmp(s, "loo_cv") == 0) {
        return gpr::HyperparameterObjectiveMode::LOO;
    }
    if (std::strcmp(s, "local-loo") == 0 || std::strcmp(s, "local_loo") == 0) {
        return gpr::HyperparameterObjectiveMode::LOCAL_LOO;
    }
    if (std::strcmp(s, "nlml") == 0) {
        return gpr::HyperparameterObjectiveMode::NLML;
    }
    rejectFlagValue("--hyperparameter-objective", s);
}

DistanceMetricType parseTrustMetric(const std::string& s)
{
    if (s == "max1dlog" || s == "max_1d_log") {
        return DistanceMetricType::MAX_1D_LOG;
    }
    if (s == "rmsd") return DistanceMetricType::RMSD;
    if (s == "emd") return DistanceMetricType::EMD;
    rejectFlagValue("--trust-metric", s);
}

gpr::GPModelProfile parseModelProfile(const std::string& s)
{
    if (s == "chemgp" || s == "chem_gp" || s == "CHEMGP") {
        return gpr::GPModelProfile::CHEMGP;
    }
    if (s == "gprd_zbl" || s == "gprd-zbl" || s == "GPRD_ZBL" || s == "zbl") {
        return gpr::GPModelProfile::GPRD_ZBL;
    }
    if (s == "extended" || s == "EXTENDED")
        return gpr::GPModelProfile::EXTENDED;
    rejectFlagValue("--gp-model-profile", s);
}

// Build the gp_setup callback that GPNEB will invoke once on entry to
// the GP-OIE branch. Reloads the reactant .con frame to populate
// (parameters, atoms_config) -- the same pair gprd builds via
// loadAtomsConfigurationFromFrame + the canonical GP-default block.
// Defaults mirror main.cpp lines 487-549.
std::function<void(gpr::InputParameters&, gpr::AtomsConfiguration&)>
makeGpSetup(const char* reactant_path, const char* environment_types_path,
            bool use_prune, int scalapack_block_size, int scalapack_nprow,
            bool profile_predict_mean, bool profile_energy_split,
            bool profile_gradient_split, double gp_opt_tol, int gp_report_level,
            const char* product_path, bool reactive_types, bool gp_nonperiodic,
            std::function<void(gpr::InputParameters&)> configure_parameters,
            double frozen_activation_distance, int nn_frozen, bool nn_auto,
            bool evict_frozen, bool use_rigid_null_deflation)
{
    return [reactant_path, environment_types_path, use_prune,
            scalapack_block_size, scalapack_nprow, profile_predict_mean,
            profile_energy_split, profile_gradient_split, gp_opt_tol,
            gp_report_level, product_path, reactive_types, gp_nonperiodic,
            configure_parameters = std::move(configure_parameters),
            frozen_activation_distance, nn_frozen, nn_auto, evict_frozen,
            use_rigid_null_deflation](gpr::InputParameters& params,
                                      gpr::AtomsConfiguration& atoms) {
        ::gpr::readcon_abi::requireCompatibleLibrary();
        readcon::RKRConFrame* frame =
            readcon::rkr_read_first_frame(reactant_path);
        if (!frame) {
            std::cerr << "gp_setup: could not read .con: " << reactant_path
                      << "\n";
            std::exit(1);
        }
        readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
        if (!cf) {
            readcon::free_rkr_frame(frame);
            std::cerr << "gp_setup: could not parse frame from: "
                      << reactant_path << "\n";
            std::exit(1);
        }
        readcon::RKRConFrame* product_frame = nullptr;
        readcon::CFrame* product_cf = nullptr;
        const bool inprocess_env_types =
            environment_types_path != nullptr &&
            gpr::geometry::isInProcessEnvironmentTypesSpec(
                environment_types_path);
        if ((reactive_types || inprocess_env_types) && product_path) {
            product_frame = readcon::rkr_read_first_frame(product_path);
            if (product_frame)
                product_cf = readcon::rkr_frame_to_c_frame(product_frame);
            if (!product_cf) {
                std::cerr << "gp_setup: could not read product .con for "
                             "endpoint atom types: "
                          << product_path << "\n";
                if (product_frame) readcon::free_rkr_frame(product_frame);
                readcon::free_c_frame(cf);
                readcon::free_rkr_frame(frame);
                std::exit(1);
            }
        }
        gpr::Coord R_init;
        std::vector<int> reactive_atoms;
        params.gp_nonperiodic.value = gp_nonperiodic ? 1 : 0;
        // The loader activates the frozen atoms, so the radius is set first.
        if (frozen_activation_distance > 0.0)
            params.actdist_fro.value = frozen_activation_distance;
        params.nn_frozen.value = nn_frozen;
        params.nn_auto.value = nn_auto;
        params.evict_frozen.value = evict_frozen;
        const FrameMetadata metadata(params, frame);
        gpr::io::loadAtomsConfigurationFromFrame(
            *cf, atoms, R_init, params, reactive_types ? product_cf : nullptr,
            &reactive_atoms);
        if (reactive_types && product_cf) {
            std::cout << "GP atom types: " << reactive_atoms.size()
                      << " reactive atom(s)";
            for (int a: reactive_atoms)
                std::cout << " " << a;
            std::cout << "; pair types=" << atoms.n_pt << "\n";
        }
        std::optional<gpr::geometry::EnvironmentFrame> product_env_frame;
        if (inprocess_env_types && product_cf) {
            const Eigen::Index n_atoms = atoms.atomicNrs.size();
            if (static_cast<Eigen::Index>(product_cf->num_atoms) != n_atoms) {
                if (product_cf) readcon::free_c_frame(product_cf);
                if (product_frame) readcon::free_rkr_frame(product_frame);
                readcon::free_c_frame(cf);
                readcon::free_rkr_frame(frame);
                throw std::invalid_argument(
                    "gp_setup: product atom count differs from reactant for "
                    "in-process environment types");
            }
            gpr::geometry::EnvironmentFrame pf;
            pf.positions.resize(3 * n_atoms);
            pf.atomic_numbers.resize(static_cast<std::size_t>(n_atoms));
            for (Eigen::Index i = 0; i < n_atoms; ++i) {
                const auto& a = product_cf->atoms[static_cast<std::size_t>(i)];
                pf.positions(3 * i) = a.x;
                pf.positions(3 * i + 1) = a.y;
                pf.positions(3 * i + 2) = a.z;
                pf.atomic_numbers[static_cast<std::size_t>(i)] =
                    static_cast<int>(a.atomic_number);
            }
            if (!params.gp_nonperiodic.value) {
                gpr::InputParameters prod_params = params;
                const FrameMetadata prod_meta(prod_params, product_frame);
                std::array<double, 9> prod_cell{};
                if (!gpr::io::readConLatticeVectors(prod_meta.get(),
                                                    prod_cell)) {
                    prod_cell = gpr::io::cellMatrixFromLengthsAndAngles(
                        {product_cf->cell[0], product_cf->cell[1],
                         product_cf->cell[2]},
                        {product_cf->angles[0], product_cf->angles[1],
                         product_cf->angles[2]});
                }
                if (gpr::geometry::cellIsMicLattice(prod_cell)) {
                    pf.cell = prod_cell;
                    for (int axis = 0; axis < 3; ++axis) {
                        const Eigen::Vector3d row(pf.cell[3 * axis],
                                                  pf.cell[3 * axis + 1],
                                                  pf.cell[3 * axis + 2]);
                        pf.periodic[static_cast<std::size_t>(axis)] =
                            params.cell_periodic.value[axis] != 0 &&
                            row.squaredNorm() > 0.0;
                    }
                }
            }
            product_env_frame = std::move(pf);
        }
        bool finite_reactant = true;
        for (Eigen::Index c = 0; c < R_init.cols(); ++c) {
            if (!std::isfinite(R_init(0, c))) finite_reactant = false;
        }
        if (product_cf) readcon::free_c_frame(product_cf);
        if (product_frame) readcon::free_rkr_frame(product_frame);
        readcon::free_c_frame(cf);
        readcon::free_rkr_frame(frame);
        if (!finite_reactant) {
            std::cerr << "gp_setup: non-finite coordinates in " << reactant_path
                      << "\n";
            std::exit(1);
        }

        if (environment_types_path) {
            gpr::io::loadEnvironmentAtomTypesOrDescriptor(
                environment_types_path, atoms, params,
                product_env_frame ? &*product_env_frame : nullptr);
            std::cout << "GP environment pair types: " << atoms.n_pt
                      << " tied to " << atoms.n_base_pt << " base pair types\n";
        }

        gpr::CanonicalDimerDefaultOptions dimer_defaults;
        dimer_defaults.report_level = gp_report_level;
        dimer_defaults.use_prune = use_prune;
        dimer_defaults.actdist_fro = params.actdist_fro.value;
        dimer_defaults.nn_frozen = nn_frozen;
        dimer_defaults.nn_auto = nn_auto;
        dimer_defaults.evict_frozen = evict_frozen;
        gpr::applyCanonicalReadconDimerDefaults(params, dimer_defaults);

        // Canonical GP defaults. These are the same hyperparameter
        // priors / SCG settings the dimer uses; the gprn binary
        // re-uses them so the layered chain has the same numerical
        // baseline as gprd.
        //
        // Likelihood noise is fixed (LikGaussian::combineParameters is empty,
        // so SCG never optimizes sigma2). The historical gprd dimer value
        // 1e-5 collapses posterior max_var to ~1e-7 once NEB training grows
        // past ~50 rows under deterministic PET-MAD (force_noise=0), trapping
        // GP-OIE in posterior_unresolved thrash on Baker cells (campaign
        // 1517: 22/24 SIGTERM with plateaued max_oracle_F). Floor at 1e-4
        // (RMS ~0.01 eV/Angstrom) so the noise scale matches the force-pass
        // resolution band without loosening the 0.05 contract criterion.
        params.gp_sigma2.value = 1e-4;
        // Principled nugget (was 0.0 + data-dependent rescue ladder, which let
        // cond(K) float to wherever the minimal PD shift landed -> max|alpha|
        // swinging 1e5-1e8). A fixed relative nugget (outputs are standardized
        // to unit signal variance, so this is ~eps*signal) bounds cond ~ 1/eps
        // deterministically. Testing eps=1e-4 (cond ~1e4). See
        // project_kernel_conditioning_diagnosis.
        params.jitter_sigma2.value = 1e-4;
        // Keep the LikGaussian diagonal in the same physical units as
        // gp_sigma2 (no-output-norm classic path: y_scale=1).
        params.sigma2.value = 1e-4;
        params.magnSigma2.value = 0.0;
        params.constSigma2.value = 0.0;
        params.prior_mu.value = 0;
        params.prior_nu.value = 20;
        params.prior_s2.value = 1;
        params.optimization_alg.value = "SCG_opt";
        params.max_iter.value = 400;
        params.tolerance_func.value = gp_opt_tol;
        params.tolerance_sol.value = gp_opt_tol;
        params.lambda_limit.value = 1e16;
        params.lambda.value = 100.0;
        params.curvature_mode.value = "exact";
        params.check_derivative.value = "false";
        params.scalapack_block_size.value = scalapack_block_size;
        params.scalapack_nprow.value = scalapack_nprow;
        params.profile_predict_mean.value = profile_predict_mean;
        params.profile_energy_split.value = profile_energy_split;
        params.profile_gradient_split.value = profile_gradient_split;
        params.use_rigid_null_deflation.value = use_rigid_null_deflation;
        if (configure_parameters) configure_parameters(params);
    };
}

}  // namespace gprn::driver
