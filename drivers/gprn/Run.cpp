// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>

#include "drivers/gprn/Gprn.h"
#include "gpr/prior/PotentialPriorMean.h"

namespace gprn::driver {

namespace {

/// True-surface adapter for a lowest-mode session.
///
/// activeGpRgsaddleSurface answers from the surrogate, which is the
/// wrong reference for an index test: the question is whether the
/// geometry is a first-order saddle of the potential, not of the model
/// fitted to it. This one answers from the oracle.
/// Rotation budget for the index test, and the tolerance that ends it.
/// The library default of 16 rotations did not converge the lowest mode
/// at a known index-1 saddle, and an unconverged rotation reports the
/// seed's curvature rather than the geometry's. Lanczos uses this
/// budget. rgsaddle dimer (Jónsson/Heyden) uses rgsaddle's default 16.
constexpr int kIndexTestRotations = 400;

constexpr int kIndexTestDimerRotations = 16;

/// P-RFO refinement budget after the band has converged.
constexpr int kRefineMaxSteps = 200;

constexpr double kIndexTestRotationTol = 1e-5;

struct OracleSurfaceUser {
    const gpr::neb::NEBOracle* oracle = nullptr;
    std::shared_ptr<const gpr::WallClockLimit> wall_clock_limit;
    bool wall_stopped = false;
    long calls = 0;
};

rgsaddle_status_t oracleRgsaddleSurface(void* user,
                                        gpr_rgsaddle_surface_request_t* req)
{
    if (user == nullptr || req == nullptr || req->positions == nullptr ||
        req->energies == nullptr || req->gradients == nullptr ||
        req->n_images <= 0 || req->n_atoms <= 0) {
        return RGSADDLE_NULL_SESSION;
    }
    if (req->version.major != GPR_RGSADDLE_ABI_MAJOR)
        return RGSADDLE_NULL_SESSION;
    auto* ctx = static_cast<OracleSurfaceUser*>(user);
    if (ctx->oracle == nullptr || !*ctx->oracle) return RGSADDLE_NULL_SESSION;
    if (ctx->wall_clock_limit && ctx->wall_clock_limit->reached()) {
        ctx->wall_stopped = true;
        return RGSADDLE_NULL_SESSION;
    }
    const long n_atoms = static_cast<long>(req->n_atoms);
    const long dof = 3 * n_atoms;
    for (long im = 0; im < static_cast<long>(req->n_images); ++im) {
        Eigen::VectorXd x(dof);
        std::memcpy(x.data(), req->positions + im * dof,
                    static_cast<std::size_t>(dof) * sizeof(double));
        std::pair<double, Eigen::VectorXd> sample;
        try {
            sample = (*ctx->oracle)(x);
        } catch (const gpr::WallClockLimitReached&) {
            ctx->wall_stopped = true;
            return RGSADDLE_NULL_SESSION;
        }
        const auto& [energy, gradient] = sample;
        if (gradient.size() != dof) return RGSADDLE_NULL_SESSION;
        req->energies[im] = energy;
        std::memcpy(req->gradients + im * dof, gradient.data(),
                    static_cast<std::size_t>(dof) * sizeof(double));
        ++ctx->calls;
    }
    return RGSADDLE_OK;
}

}  // namespace

int runGprn(int argc, char** argv)
{
    // Parallelism policy (Baker 16 layer isolation, 2026-06-26):
    //
    //   * OMP on OUR disjoint-write loops (Distance rows, Sexpat blocks) is
    //     deterministic: each thread owns distinct outputs; OMP count did NOT
    //     flip the 0.99 vs 0.17 basin (A=OMP4/BLAS1 wrong, B=OMP1/BLAS4 good
    //     -- BLAS alone decided). Keep OMP_NUM_THREADS as a performance knob.
    //   * OpenBLAS/MKL GEMM association trees ARE parameterized by the BLAS
    //     thread count (chunk partition = f(T)); that is a structural input,
    //     not a race. We do NOT solve that by nuking all parallelism.
    //   * Default BLAS to 1 thread so the host GP path uses the serial
    //     left-fold association (reproducible, matches MPI-across-ranks
    //     scaling). An explicit OPENBLAS_NUM_THREADS / MKL_NUM_THREADS in
    //     the environment still wins for throughput experiments. Correctness
    //     under T>1 is the algorithm's job (conditioning, geodesic SIDPP,
    //     trust region) -- see scripts/derive_blas_thread_reduction_tree.py
    //     and the partition-invariant binned-sum identity there. MPI supplies
    //     the real multi-core scaling across ranks / images / systems.
    setenv("OPENBLAS_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("MKL_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("OMP_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("RAYON_NUM_THREADS", "1", /*overwrite=*/0);
    // Passive OpenMP wait policy prevents libgomp busy-spinning from starving
    // engine BLAS worker threads on pinned CPU allocations when libgomp loads
    // dynamically later.
    gpr::linalg::preferPassiveOpenMPWait();

    gpr::MpiLifetime mpi_lifetime(argc, argv);
    pot::resetOracleEvaluations();

    gpr::cli::DriverRecord record("gprn", argc, argv);
    auto cli = parseCli(argc, argv);
    gpr::linalg::configureStablePosteriorVariance(
        cli.stable_posterior_variance);
    gpr::linalg::configureLinalgThreads(cli.linalg_threads);
    if (cli.kernel_threads > 1 && cli.linalg_threads > 1)
        throw std::invalid_argument(
            "parallel kernel blocks require --linalg-threads 1");
    gpr::linalg::configureKernelThreads(cli.kernel_threads);
    gpr::linalg::configureEnvironmentGpu(cli.environment_gpu_library);
    gpr::linalg::configureTrainingProductLibrary(cli.training_product_library);
    // The host eigensolver is Eigen's self-adjoint solver. This oracle still
    // clears the historical dual-RRR flag.
    if (cli.potential == "nwchem") {
        cli.hssvd_dual_lapack_rrr = false;
    }

    const int log_rank = gpr::MpiLifetime::worldRank();
    if (cli.dump_cli_args) {
        if (log_rank == 0) dumpCliArgs(cli);
        mpi_lifetime.finalize();
        return 0;
    }

    gpr::abi::requireAllOrExit();
    if (log_rank == 0)
        gpr::abi::writeStartup(std::cout, cli.gp_anneal_stage,
                               cli.linalg_threads);

    prepareRecord(record, cli, log_rank == 0);
    auto reactant = loadCon(cli.reactant_file);
    auto product = loadCon(cli.product_file);
    if (cli.gp_nonperiodic) {
        reactant.has_cell = false;
        product.has_cell = false;
    }
    if (reactant.positions.size() != product.positions.size()) {
        std::cerr << "reactant and product have different atom counts ("
                  << reactant.positions.size() / 3 << " vs "
                  << product.positions.size() / 3 << ")\n";
        return 1;
    }

    auto tracking_run = startTrackingRun(cli, log_rank);

    // Endpoint pre-assignment (default ON): an IRA shape match maps the
    // product onto the reactant frame (permutation + rotation +
    // translation) before any interpolation, so a product .con with a
    // different atom ordering or a rotated / translated frame still
    // yields a physical initial chain. Consistently ordered endpoints
    // produce the identity assignment and pass through bit-equal. This is
    // the eOn-reference behaviour and the validated baker baseline; a bare
    // identity-correspondence Kabsch rotation over-rotates distinct
    // reaction endpoints, while skipping the alignment leaves genuinely
    // mis-framed endpoints (03_h2co, HCN) to interpolate through a
    // collision -- so the IRA match (with its permutation) is applied as
    // given.
    if (cli.endpoint_assign && log_rank == 0) {
        // Endpoint correspondence by minimum total displacement, computed
        // consistently: a Kabsch rotation anchored to the IDENTITY pairing
        // fixes a mis-framed endpoint, then a type-constrained Hungarian
        // assignment in that fixed frame minimises the total atom-atom
        // distance. Decoupling the rotation from the permutation keeps a
        // reaction's equivalent atoms in their authoritative input order
        // (the failure mode of a free-rotation RMSD/Hausdorff search, which
        // shuffles them into a lower-score but chemically wrong reordering).
        const auto assign =
            reactant.has_cell
                ? aux::alignProductPeriodicMinImage(
                      reactant.positions, product.positions,
                      reactant.atomic_numbers, product.atomic_numbers,
                      reactant.box)
                : aux::alignProductToReactantMinDist(
                      reactant.positions, product.positions,
                      reactant.atomic_numbers, product.atomic_numbers);
        bool perm_identity = assign.applied;
        for (size_t i = 0; perm_identity && i < assign.permutation.size(); ++i)
            if (assign.permutation[i] != static_cast<int>(i))
                perm_identity = false;

        if (!assign.applied) {
            std::cerr << "endpoint-assign: assignment failed (error="
                      << assign.error
                      << "); continuing with the endpoints as given\n";
        } else if (assign.identity) {
            std::cout << "Endpoint assignment: identity (endpoints "
                         "consistently ordered; no-op)\n";
        } else if (reactant.any_fixed || product.any_fixed) {
            // A rigid rotation or re-pairing would move atoms the .con
            // declared immobile. A periodic cell still unwraps each atom
            // onto the reactant minimum image, which leaves a fixed atom
            // that differs by a lattice vector on its site.
            if (reactant.has_cell) {
                product.positions = aux::unwrapEndpointsMinimumImage(
                    reactant.positions, product.positions, reactant.box);
                std::cout << "Endpoint assignment: periodic cell with fixed "
                             "atoms; unwrapped onto the minimum image without "
                             "reordering\n";
            } else {
                std::cerr
                    << "endpoint-assign: frame has fixed atoms; keeping the "
                       "endpoints as given to leave them immobile\n";
            }
        } else if (perm_identity) {
            // Identity correspondence with a non-trivial rigid frame: apply
            // the Kabsch rotation + translation; atom identity is preserved.
            // A periodic cell only translates each atom onto the reactant
            // minimum image. Those forces still belong to the atoms, so a
            // CON force seed stays attached. A Kabsch rotation moves each
            // atom off the frame its force was stored in.
            product.positions = assign.aligned;
            if (!reactant.has_cell) product.forces_follow_positions = false;
            if (reactant.has_cell) {
                std::cout << "Endpoint assignment: product unwrapped onto the "
                             "reactant minimum image (identity atom "
                             "correspondence, Hausdorff distance "
                          << assign.hausdorff << " A)\n";
            } else {
                std::cout
                    << "Endpoint assignment: product rigidly aligned onto "
                       "the reactant frame (identity atom correspondence, "
                       "Hausdorff distance "
                    << assign.hausdorff << " A";
                if (assign.bond_graph_kept_identity)
                    std::cout << "; min-distance re-pairing rejected: "
                              << assign.bond_changes_assigned
                              << " bond changes against "
                              << assign.bond_changes_identity
                              << " for the input ordering";
                std::cout << ")\n";
            }
        } else {
            // Genuine re-pairing: the minimum-total-distance assignment moved
            // atoms onto different partners (a scrambled input ordering).
            product.positions = assign.aligned;
            product.forces_follow_positions = false;
            product.atomic_numbers = reactant.atomic_numbers;
            std::vector<uint64_t> permuted_ids(product.atom_ids.size());
            for (size_t i = 0; i < assign.permutation.size(); ++i)
                permuted_ids[i] =
                    product
                        .atom_ids[static_cast<size_t>(assign.permutation[i])];
            product.atom_ids = std::move(permuted_ids);
            std::vector<char> permuted_moving(product.moving_atoms.size());
            for (size_t i = 0; i < assign.permutation.size(); ++i)
                permuted_moving[i] = product.moving_atoms[static_cast<size_t>(
                    assign.permutation[i])];
            product.moving_atoms = std::move(permuted_moving);
            int n_permuted = 0;
            for (size_t i = 0; i < assign.permutation.size(); ++i)
                if (assign.permutation[i] != static_cast<int>(i)) ++n_permuted;
            std::cout << "Endpoint assignment: minimum-total-distance "
                         "re-pairing ("
                      << n_permuted << "/" << assign.permutation.size()
                      << " atoms re-indexed, Hausdorff distance "
                      << assign.hausdorff << " A, bond changes "
                      << assign.bond_changes_assigned << " against "
                      << assign.bond_changes_identity
                      << " for the input ordering)\n";
        }
    }
    gpr::neb::detail::broadcastEndpointAssignmentState(
        product.positions, product.atomic_numbers, product.atom_ids,
        product.moving_atoms, &product.forces_follow_positions);

    // The kernel's row is the moving atoms only. Atoms the .con marks
    // fixed stay in the frozen lists (and the oracle still evaluates
    // them); they are not coordinates of the band.
    const Eigen::VectorXd full_reactant_positions = reactant.positions;
    const std::vector<int> full_atomic_numbers = reactant.atomic_numbers;
    std::vector<int> moving_file_index;
    moving_file_index.reserve(reactant.moving_atoms.size());
    for (std::size_t i = 0; i < reactant.moving_atoms.size(); ++i) {
        const bool reactant_moves = reactant.moving_atoms[i] != 0;
        const bool product_moves =
            i < product.moving_atoms.size() && product.moving_atoms[i] != 0;
        if (reactant_moves || product_moves)
            moving_file_index.push_back(static_cast<int>(i));
    }
    if (!moving_file_index.empty() &&
        moving_file_index.size() < reactant.moving_atoms.size()) {
        auto pack_positions = [&](const Eigen::VectorXd& full) {
            Eigen::VectorXd packed(
                static_cast<Eigen::Index>(3 * moving_file_index.size()));
            for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                packed.segment<3>(3 * static_cast<Eigen::Index>(k)) =
                    full.segment<3>(3 * moving_file_index[k]);
            }
            return packed;
        };
        auto pack_frame = [&](LoadedFrame& frame) {
            std::vector<int> numbers;
            std::vector<uint64_t> ids;
            numbers.reserve(moving_file_index.size());
            ids.reserve(moving_file_index.size());
            for (int index: moving_file_index) {
                numbers.push_back(
                    frame.atomic_numbers[static_cast<std::size_t>(index)]);
                ids.push_back(frame.atom_ids[static_cast<std::size_t>(index)]);
            }
            if (frame.has_energy_forces)
                frame.forces = pack_positions(frame.forces);
            frame.positions = pack_positions(frame.positions);
            frame.atomic_numbers = std::move(numbers);
            frame.atom_ids = std::move(ids);
            frame.moving_atoms.assign(moving_file_index.size(), 1);
            frame.any_fixed = false;
        };
        pack_frame(reactant);
        pack_frame(product);
        if (log_rank == 0) {
            std::cout << "Band coordinates: " << moving_file_index.size()
                      << " moving atoms, "
                      << full_atomic_numbers.size() - moving_file_index.size()
                      << " listed as frozen\n";
        }
    } else {
        moving_file_index.clear();
    }

    auto native_request = gpr::cli::potentialRequest(cli);
    bool potential_available = pot::rgpotBackendAvailable(cli.potential);
    const bool oracle_plugin =
        !cli.potential_params.empty() || !cli.potential_payload.empty();
    const pot::OraclePathChoice oracle_choice =
        pot::selectOraclePath(cli.oracle_path, cli.potential, oracle_plugin);
    if (log_rank == 0) {
        std::cout << pot::formatOraclePath(oracle_choice, cli.potential)
                  << "\n";
    }
    pot::recordOraclePath(oracle_choice);
    if (oracle_choice.engine) {
        potential_available =
            oracle_plugin || pot::engineRegistryKnows(cli.potential);
    }
    if (!potential_available) {
        std::cerr << "Potential unavailable: " << cli.potential << "\n"
                  << pot::formatPotentialCatalog();
        std::exit(1);
    }

    int oracle_calls = 0;
    const std::string potential_name = cli.potential;
    const std::string model_path = native_request.model_path;
    const std::string device = native_request.device;
    const std::string task_name = cli.task_name;
    const int uma_charge = cli.uma_charge;
    const int uma_spin = cli.uma_spin;
    const int mopac_charge = cli.mopac_charge;
    const int mopac_spin = cli.mopac_spin;
    const int mopac_model = cli.mopac_model;
    long metatomic_rotations = cli.metatomic_rotations;
    double metatomic_uncertainty = cli.metatomic_uncertainty;
    bool metatomic_so3_probe = cli.metatomic_so3_probe;
    bool metatomic_deterministic = cli.metatomic_deterministic;
    bool metatomic_random_rotation = false;
#ifdef RGPOT_HAS_METATOMIC
    if (cli.potential == "metatomic" && !native_request.config.empty()) {
        const auto settings = pot::makeRgpotMetatomicConfig(native_request);
        if (!cli.potential_overrides.contains("n_symmetry_rotations"))
            metatomic_rotations = settings.n_symmetry_rotations;
        if (!cli.potential_overrides.contains("so3_probe_scatter"))
            metatomic_so3_probe = settings.so3_probe_scatter;
        if (!cli.potential_overrides.contains("uncertainty_threshold"))
            metatomic_uncertainty = settings.uncertainty_threshold;
        if (!cli.potential_overrides.contains("torch_determinism"))
            metatomic_deterministic = settings.torch_determinism ==
                                      rgpot::TorchDeterminismPolicy::Strict;
        metatomic_random_rotation = settings.random_rotation;
    }
#endif
    const MetatomicSO3Policy metatomic_so3_policy = cli.metatomic_so3_policy;
    const NwchemPotentialConfig nwchem_config = makeNwchemPotentialConfig(cli);
    const bool oracle_engine = oracle_choice.engine;
    pot::EngineRequest engine_request;
    engine_request.potential = cli.potential;
    engine_request.model_path = native_request.model_path;
    engine_request.potential_config = native_request.config;
    engine_request.device = native_request.device;
    engine_request.task_name = native_request.task_name;
    engine_request.charge = native_request.charge;
    engine_request.spin = native_request.spin;
    engine_request.library = cli.potential_library;
    engine_request.engine_dir = cli.engine_dir;
    engine_request.params_path = cli.potential_params;
    engine_request.params_payload = cli.potential_payload;
    engine_request.plugin_name = cli.plugin_name;
    engine_request.cpmd_scf_max_iter = cli.cpmd_scf_max_iter;
    engine_request.cpmd_scf_convergence = cli.cpmd_scf_convergence;
    engine_request.cp2k_max_scf = cli.cp2k_max_scf;
    engine_request.cp2k_eps_scf = cli.cp2k_eps_scf;
    engine_request.lammps_params_path = cli.lammps_params;
    // The report prints once per run however many handles the factory opens.
    auto engine_reported = std::make_shared<std::atomic<bool>>(false);
    // Only the reporting rank states the model digest. Its worker thread
    // reads the file while this rank prepares the band and loads the
    // engine, so the digest costs no wall time the search waits on.
    std::shared_future<std::string> model_digest;
    if (oracle_engine && log_rank == 0)
        model_digest = pot::startModelDigest(engine_request.model_path);
    const gpr::neb::NEBMode neb_mode = parseNebMode(cli.nebmode);
    const bool metatomic_so3_geometry_sensitive =
        gpr::neb::AdaptiveSo3Policy::endpointPathHasNearLinearBondedTriplet(
            reactant.positions, product.positions, reactant.atomic_numbers);
    const bool atomic_neb_convergence =
        !cli.use_mmf && (neb_mode == gpr::neb::NEBMode::GP_OIE ||
                         neb_mode == gpr::neb::NEBMode::GP_AIE);
    const auto selected_force_norm =
        gpr::parseForceNorm(cli.convergence_force_norm);
    const ConvergenceNormType adaptive_so3_force_norm =
        selected_force_norm.value_or(
            atomic_neb_convergence ? ConvergenceNormType::MAX_FORCE_ON_ATOM
                                   : ConvergenceNormType::L2_NORM);
    auto adaptive_so3_session =
        std::make_shared<gpr::neb::AdaptiveSo3SessionPolicy>(
            metatomic_so3_geometry_sensitive, cli.converged_force,
            reactant.positions.size(), adaptive_so3_force_norm);
    const bool adaptive_so3_transition_enabled =
        potential_name == "metatomic" && metatomic_rotations > 0 &&
        metatomic_so3_policy == MetatomicSO3Policy::Adaptive &&
        !metatomic_so3_probe;
    auto base_potential_factory = [native_request, potential_name, model_path,
                                   device, task_name, uma_charge, uma_spin,
                                   mopac_charge, mopac_spin, mopac_model,
                                   metatomic_rotations, metatomic_so3_policy,
                                   metatomic_so3_probe, metatomic_uncertainty,
                                   metatomic_deterministic,
                                   metatomic_random_rotation,
                                   adaptive_so3_session,
                                   adaptive_so3_transition_enabled,
                                   nwchem_config, oracle_engine, engine_request,
                                   engine_reported, model_digest, log_rank,
                                   oracle_threads = cli.linalg_threads] {
        ::gpr::rgpot_abi::requireCompatibleLibrary();
        if (oracle_engine) {
            // One handle per factory call: the engine ABI makes no
            // thread-safety statement, so each rank and thread opens its own.
            if (potential_name == "metatomic" &&
                (metatomic_rotations > 0 || metatomic_so3_probe ||
                 metatomic_uncertainty > 0.0 || metatomic_deterministic ||
                 metatomic_random_rotation)) {
                std::cerr << "oracle path engine: metatomic rotation "
                             "averaging, probes, uncertainty and the "
                             "determinism policy need --oracle-path direct\n";
                std::exit(1);
            }
            pot::configureRgpotRuntime(native_request);
            std::string engine_error;
            pot::EngineBinding binding;
            std::shared_ptr<pot::EnginePotential> engine = pot::openEngine(
                engine_request, engine_error, &binding, oracle_threads);
            if (!engine) {
                std::cerr << "oracle path engine: " << engine_error << "\n";
                std::exit(1);
            }
            if (log_rank == 0 && !engine_reported->exchange(true)) {
                const pot::EngineReport report =
                    model_digest.valid() ? pot::reportEngine(*engine, binding,
                                                             model_digest.get())
                                         : pot::reportEngine(*engine, binding);
                std::cout << pot::formatEngineReport(report) << "\n";
                pot::recordEngineProvenance(report);
            }
            return pot::EnginePotential::wrap(std::move(engine));
        }
#ifdef RGPOT_HAS_METATOMIC
        if (potential_name == "metatomic") {
            pot::configureRgpotRuntime(native_request);
            rgpot::MetatomicConfig raw_cfg =
                pot::makeRgpotMetatomicConfig(native_request);
            if (native_request.config.empty() ||
                native_request.overrides.contains("uncertainty_threshold"))
                raw_cfg.uncertainty_threshold = metatomic_uncertainty;
            if (native_request.config.empty() ||
                native_request.overrides.contains("torch_determinism"))
                raw_cfg.torch_determinism =
                    metatomic_deterministic
                        ? rgpot::TorchDeterminismPolicy::Strict
                        : rgpot::TorchDeterminismPolicy::Fast;

            rgpot::MetatomicConfig averaged_cfg = raw_cfg;
            raw_cfg.n_symmetry_rotations = 0;
            raw_cfg.random_rotation =
                metatomic_rotations == 0 && metatomic_random_rotation;
            raw_cfg.so3_probe_scatter = false;
            averaged_cfg.n_symmetry_rotations = metatomic_rotations;
            averaged_cfg.random_rotation = metatomic_rotations > 0;
            averaged_cfg.so3_probe_scatter = false;
            averaged_cfg.uncertainty_threshold = -1.0;

            rgpot::MetatomicConfig probe_cfg = averaged_cfg;
            probe_cfg.so3_probe_scatter = true;

            const auto make_metatomic = [](const rgpot::MetatomicConfig& cfg) {
                std::shared_ptr<rgpot::PotentialBase> backend =
                    pot::makeRgpotMetatomicPotential(cfg);
                return std::make_shared<pot::PotentialWrapper>(
                    pot::PotentialWrapper::from_rgpot(std::move(backend)));
            };

            return pot::PotentialWrapper::from_force_with_uncertainty(
                [raw_cfg, averaged_cfg, probe_cfg, make_metatomic,
                 metatomic_rotations, metatomic_so3_policy, metatomic_so3_probe,
                 adaptive_so3_session, adaptive_so3_transition_enabled,
                 raw_potential = std::shared_ptr<pot::PotentialWrapper>{},
                 probe_potential = std::shared_ptr<pot::PotentialWrapper>{},
                 averaged_potential = std::shared_ptr<pot::PotentialWrapper>{}](
                    long N, const double* R, const int* atomicNrs, double* F,
                    double* U, double* energy_noise_rms,
                    double* force_noise_rms, const double* box) mutable {
                    if (energy_noise_rms) *energy_noise_rms = 0.0;
                    if (force_noise_rms) *force_noise_rms = 0.0;
                    // Do NOT floor force_noise_rms for deterministic PET-MAD.
                    // Likelihood regularization is already carried by
                    // gp_sigma2=1e-4 in setModelProfile(GPRD_ZBL). Flooring
                    // the oracle report to 0.01 made joint force certificates
                    // resolve early (joint_ready=1 at max_gp_F~7) and stopped
                    // current_chain acquisition; classic force_noise=0 keeps
                    // joint_ready=0 until F is actually small.
                    const bool rotations_available = metatomic_rotations > 0;
                    const auto adaptive_mode =
                        adaptive_so3_session->evaluationMode();
                    const bool use_probe =
                        rotations_available &&
                        ((metatomic_so3_policy == MetatomicSO3Policy::Always &&
                          metatomic_so3_probe) ||
                         (metatomic_so3_policy ==
                              MetatomicSO3Policy::Adaptive &&
                          adaptive_mode == gpr::neb::AdaptiveSo3EvaluationMode::
                                               ScatterProbe));
                    const bool use_average =
                        rotations_available &&
                        ((metatomic_so3_policy == MetatomicSO3Policy::Always &&
                          !metatomic_so3_probe) ||
                         (metatomic_so3_policy ==
                              MetatomicSO3Policy::Adaptive &&
                          adaptive_mode ==
                              gpr::neb::AdaptiveSo3EvaluationMode::Averaged));
                    auto ensure_so3_potential =
                        [&](const rgpot::MetatomicConfig& cfg,
                            std::shared_ptr<pot::PotentialWrapper>& cached) {
                            if (cached) return;
                            auto geometry = pot::PotentialWrapper::
                                routeEnergyUncertaintyToForceChannel(
                                    *make_metatomic(cfg));
                            if (raw_cfg.uncertainty_threshold > 0.0) {
                                if (!raw_potential) {
                                    raw_potential = make_metatomic(raw_cfg);
                                }
                                geometry = pot::PotentialWrapper::
                                    composeGeometryAndEnergyUncertainty(
                                        std::move(geometry), *raw_potential);
                            }
                            cached = std::make_shared<pot::PotentialWrapper>(
                                std::move(geometry));
                        };
                    if (use_probe) {
                        ensure_so3_potential(probe_cfg, probe_potential);
                        double local_force_noise = 0.0;
                        double* force_noise_out = force_noise_rms
                                                      ? force_noise_rms
                                                      : &local_force_noise;
                        probe_potential->forceWithUncertainty(
                            N, R, atomicNrs, F, U, energy_noise_rms,
                            force_noise_out, box);
                        if (adaptive_so3_transition_enabled) {
                            adaptive_so3_session->observeForceComponentRms(
                                *force_noise_out);
                        }
                        return;
                    }
                    if (use_average) {
                        ensure_so3_potential(averaged_cfg, averaged_potential);
                        averaged_potential->forceWithUncertainty(
                            N, R, atomicNrs, F, U, energy_noise_rms,
                            force_noise_rms, box);
                        return;
                    }
                    if (!raw_potential) {
                        raw_potential = make_metatomic(raw_cfg);
                    }
                    raw_potential->forceWithUncertainty(N, R, atomicNrs, F, U,
                                                        energy_noise_rms,
                                                        force_noise_rms, box);
                });
        }
#endif
        auto selected = native_request;
#ifdef GPRN_HAS_RGPOT_NWCHEM
        if (potential_name == "nwchem" && selected.config.empty()) {
            ::capnp::MallocMessageBuilder message;
            populateNwchemParams(
                message.initRoot<::PotentialConfig>().initNwchem(),
                nwchem_config);
            const auto words = capnp::messageToFlatArray(message);
            const auto bytes = words.asBytes();
            selected.config.assign(bytes.begin(), bytes.end());
        }
#endif
#if defined(RGPOT_HAS_METATOMIC) || defined(RGPOT_HAS_UMA)
        if (potential_name == "uma" || potential_name == "omol")
            pot::configureRgpotRuntime(native_request);
#endif
        std::shared_ptr<rgpot::PotentialBase> backend =
            pot::makeRgpotPotential(selected);
        return pot::PotentialWrapper::from_rgpot(std::move(backend));
    };

    // Both switches default off. The unwrapped factory keeps the batch
    // surface and the metatomic rotation-count path bit-for-bit.
    bool oracle_ira_align = cli.oracle_ira_align;
    if (oracle_ira_align && (reactant.any_fixed || product.any_fixed)) {
        std::cerr << "oracle-ira-align: frame has fixed atoms; rigid "
                     "alignment skipped\n";
        oracle_ira_align = false;
    }
    const int metatomic_lebedev = cli.metatomic_lebedev;
    const double oracle_align_kmax = cli.endpoint_assign_kmax;
    const Eigen::VectorXd oracle_align_reference = reactant.positions;
    const std::vector<int> oracle_align_types = reactant.atomic_numbers;
    auto potential_factory = [base_potential_factory, oracle_ira_align,
                              metatomic_lebedev, oracle_align_kmax,
                              oracle_align_reference, oracle_align_types] {
        pot::PotentialWrapper inner = base_potential_factory();
        if (!oracle_ira_align && metatomic_lebedev == 0) return inner;
        return pot::PotentialWrapper::from_force_with_uncertainty(
            [inner = std::move(inner), oracle_ira_align, metatomic_lebedev,
             oracle_align_kmax, oracle_align_reference, oracle_align_types](
                long N, const double* R, const int* atomicNrs, double* F,
                double* U, double* energy_noise_rms, double* force_noise_rms,
                const double* box) mutable {
                Eigen::Map<const Eigen::VectorXd> given(R, 3 * N);
                aux::OracleOrientation oriented = aux::orientGeometryForOracle(
                    given, oracle_align_reference, oracle_align_types,
                    oracle_ira_align, oracle_align_kmax);
                const double* eval =
                    oriented.passthrough ? R : oriented.positions.data();
                auto evaluate = [&](const double* pos, double* forces,
                                    double* energy, double* energy_noise,
                                    double* force_noise) {
                    inner.forceWithUncertainty(N, pos, atomicNrs, forces,
                                               energy, energy_noise,
                                               force_noise, box);
                };
                if (metatomic_lebedev == 0) {
                    evaluate(eval, F, U, energy_noise_rms, force_noise_rms);
                } else {
                    aux::averageOverLebedev(N, eval, metatomic_lebedev,
                                            evaluate, U, F, energy_noise_rms,
                                            force_noise_rms);
                }
                if (!oriented.passthrough) {
                    aux::pullForcesToCallerFrame(F, N, oriented.rotation);
                }
            });
    };

    gpr::cli::checkResidualMean(cli.gp_prior_mean_potential, cli.potential, [&] {
        gpr::AtomsConfiguration frame;
        const auto n = static_cast<Eigen::Index>(full_atomic_numbers.size());
        frame.atomicNrs.resize(1, n);
        for (Eigen::Index i = 0; i < n; ++i)
            frame.atomicNrs(0, i) = full_atomic_numbers[static_cast<std::size_t>(i)];
        frame.positions = full_reactant_positions.transpose();
        if (reactant.has_cell)
            std::copy(reactant.box.begin(), reactant.box.end(), frame.cell);
        if (!moving_file_index.empty()) {
            frame.is_frozen.setConstant(1, n, FROZEN_ATOM);
            for (const auto i: moving_file_index)
                frame.is_frozen(0, i) = MOVING_ATOM;
        }
        auto evaluator = potential_factory();
        return gpr::priors::priorMeanRepeatsOracle(
            frame, cli.gp_prior_mean_potential, cli.potential, evaluator);
    });

    // Reactant and product share the same atomic-number list (NEB
    // assumption); the oracle bakes that in.
    double oracle_energy_noise_rms = 0.0;
    double oracle_force_noise_rms = 0.0;
    bool oracle_noise_updates_enabled = true;
    const auto t_start = std::chrono::steady_clock::now();
    const std::shared_ptr<const gpr::WallClockLimit> wall_clock_limit =
        cli.max_wall_seconds > 0.0
            ? std::make_shared<gpr::WallClockLimit>(cli.max_wall_seconds)
            : nullptr;
    std::shared_ptr<gpr::neb::detail::LazyPotentialOracleState> oracle_state;
    auto make_oracle = [&] {
        return gpr::neb::makeLazyPotentialOracle(
            potential_factory, full_atomic_numbers, reactant.box, oracle_calls,
            &g_oracle_seconds, &oracle_energy_noise_rms,
            &oracle_noise_updates_enabled, &oracle_force_noise_rms,
            &oracle_state, wall_clock_limit);
    };
    auto oracle = make_oracle();
    if (!moving_file_index.empty()) {
        const auto full_oracle = oracle;
        oracle = [full_oracle, full_reactant_positions,
                  moving_file_index](const Eigen::VectorXd& moving)
            -> std::pair<double, Eigen::VectorXd> {
            Eigen::VectorXd full = full_reactant_positions;
            for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                full.segment<3>(3 * moving_file_index[k]) =
                    moving.segment<3>(3 * static_cast<Eigen::Index>(k));
            }
            const auto evaluated = full_oracle(full);
            Eigen::VectorXd gradient(moving.size());
            for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                gradient.segment<3>(3 * static_cast<Eigen::Index>(k)) =
                    evaluated.second.segment<3>(3 * moving_file_index[k]);
            }
            return {evaluated.first, gradient};
        };
    }
    const bool band_is_packed = !moving_file_index.empty();

    gpr::neb::GPNEBConfig config;
    config.wall_clock_limit = wall_clock_limit;
    // Whole-band evaluations batch through the shared potential when
    // it has a batch surface (a UMA band package runs one graph call
    // per chunk); otherwise the batch oracle loops internally.
    config.batch_oracle = gpr::neb::makeLazyPotentialBatchOracle(oracle_state);
    config.has_hvp_oracle = gpr::neb::makeLazyPotentialHasHvp(oracle_state);
    config.hvp_oracle = gpr::neb::makeLazyPotentialHvpOracle(oracle_state);
    if (band_is_packed) {
        const auto full_batch = config.batch_oracle;
        config.batch_oracle =
            [full_batch, full_reactant_positions, moving_file_index](
                const std::vector<Eigen::VectorXd>& positions)
            -> std::vector<std::pair<double, Eigen::VectorXd>> {
            std::vector<Eigen::VectorXd> full_positions;
            full_positions.reserve(positions.size());
            for (const Eigen::VectorXd& moving: positions) {
                Eigen::VectorXd full = full_reactant_positions;
                for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                    full.segment<3>(3 * moving_file_index[k]) =
                        moving.segment<3>(3 * static_cast<Eigen::Index>(k));
                }
                full_positions.push_back(std::move(full));
            }
            const auto evaluated = full_batch(full_positions);
            std::vector<std::pair<double, Eigen::VectorXd>> out;
            out.reserve(evaluated.size());
            const Eigen::Index moving_dof =
                static_cast<Eigen::Index>(3 * moving_file_index.size());
            for (const auto& [energy, full_grad]: evaluated) {
                Eigen::VectorXd gradient(moving_dof);
                for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                    gradient.segment<3>(3 * static_cast<Eigen::Index>(k)) =
                        full_grad.segment<3>(3 * moving_file_index[k]);
                }
                out.emplace_back(energy, std::move(gradient));
            }
            return out;
        };
        const auto full_hvp = config.hvp_oracle;
        config.hvp_oracle = [full_hvp, full_reactant_positions,
                             moving_file_index](
                                const Eigen::VectorXd& moving_pos,
                                const Eigen::VectorXd& moving_dir)
            -> Eigen::VectorXd {
            Eigen::VectorXd full_pos = full_reactant_positions;
            Eigen::VectorXd full_dir =
                Eigen::VectorXd::Zero(full_reactant_positions.size());
            for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                full_pos.segment<3>(3 * moving_file_index[k]) =
                    moving_pos.segment<3>(3 * static_cast<Eigen::Index>(k));
                full_dir.segment<3>(3 * moving_file_index[k]) =
                    moving_dir.segment<3>(3 * static_cast<Eigen::Index>(k));
            }
            const Eigen::VectorXd full_hv = full_hvp(full_pos, full_dir);
            if (full_hv.size() != full_reactant_positions.size()) return {};
            Eigen::VectorXd moving_hv(moving_pos.size());
            for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                moving_hv.segment<3>(3 * static_cast<Eigen::Index>(k)) =
                    full_hv.segment<3>(3 * moving_file_index[k]);
            }
            return moving_hv;
        };
    }
    config.verbose = cli.verbose && !cli.quiet;
    config.mode = neb_mode;
    config.conv_tol = cli.converged_force;
    config.convergence_force_norm = selected_force_norm;
    config.oracle_energy_noise_rms = &oracle_energy_noise_rms;
    config.oracle_force_noise_rms = &oracle_force_noise_rms;
    config.oracle_noise_rms = &oracle_energy_noise_rms;
    config.oracle_noise_updates_enabled = &oracle_noise_updates_enabled;
    config.oracle_noise_sync =
        gpr::neb::makeLazyPotentialNoiseSync(oracle_state);
    // The per-point context hook is installed only while adaptive SO(3)
    // averaging reads it; an installed hook keeps every oracle step on
    // the per-point path, so a run that never reads the context batches.
    if (metatomic_rotations > 0 &&
        metatomic_so3_policy == MetatomicSO3Policy::Adaptive) {
        config.oracle_evaluation_context =
            [adaptive_so3_session](
                const gpr::neb::NEBOracleEvaluationContext& context) {
                adaptive_so3_session->setEvaluationContext(context);
            };
    }
    config.oracle_batch_chunk = cli.oracle_batch_chunk;
    config.oracle_optimization_outcome =
        [adaptive_so3_session](
            const gpr::neb::NEBOracleOptimizationOutcome& outcome) {
            adaptive_so3_session->observeOptimizationOutcome(outcome);
        };
    auto oracle_surface_transition_path =
        std::make_shared<OracleSurfaceTransitionPath>();
    config.oracle_session_path_checkpoint =
        [oracle_surface_transition_path](
            const gpr::neb::NEBOracleSessionCheckpoint& checkpoint) {
            (void)oracle_surface_transition_path->observe(checkpoint);
        };
    if (adaptive_so3_transition_enabled) {
        config.oracle_session_restart_requested = [adaptive_so3_session] {
            return adaptive_so3_session->restartRequested();
        };
    }
    applyCliToNebConfig(cli, reactant, product, config);
    configureFrozenBandContacts(config, full_reactant_positions,
                                full_atomic_numbers, moving_file_index);

    // Binary config override: the NebParams
    // block (driver knobs, L-BFGS, trust, reparam), the GP-conditioning
    // blocks (HsSvd, length-scale prior), and the NebMmf block (applied
    // below, after the OCINEB CLI wiring) are authoritative -- covered
    // fields overwrite CLI flags. Run-setup paths (endpoints, potential,
    // model, device, nimages) and the GP profile/uncertainty selections
    // stay on the CLI. Guarded by USE_CAPNP; without the capnp build the
    // flag reports that the build does not support config files.
#ifdef USE_CAPNP
    if (cli.config_file != nullptr && !cli.config_is_toml) {
        gpr::io::loadNebConfigFromCapnp(cli.config_file, config);
    }
#else
    if (cli.config_file != nullptr) {
        std::cerr << "--config requires a build with use_capnp=true\n";
        std::exit(1);
    }
#endif

    // Build the GP-setup callback only when a GP-OIE spelling is requested.
    // Standard / AIE / OIE legacy branches don't touch the GP and
    // shouldn't pay the .con re-load cost.
    if (config.mode == gpr::neb::NEBMode::GP_AIE ||
        config.mode == gpr::neb::NEBMode::GP_OIE) {
        std::function<void(gpr::InputParameters&)> configure_parameters;
#ifdef USE_CAPNP
        configure_parameters = [overrides = cli.gp_initialization](
                                   auto& params) { overrides.apply(params); };
#endif
        config.gp_setup = makeGpSetup(
            cli.reactant_file, cli.gp_environment_types, cli.use_prune,
            cli.scalapack_block_size, cli.scalapack_nprow,
            cli.profile_predict_mean, cli.profile_energy_split,
            cli.profile_gradient_split, cli.gp_opt_tol, cli.gp_report_level,
            cli.product_file, cli.gp_reactive_types, cli.gp_nonperiodic,
            std::move(configure_parameters), cli.gp_frozen_activation_distance,
            cli.nn_frozen, cli.nn_auto, cli.evict_frozen,
            cli.use_rigid_null_deflation);
    }

    // Per-image atom-id tracking (readcon spec-v3 column 5). Every
    // image starts in reactant slot order (the interpolation runs
    // between the assigned endpoints); the product row carries its own
    // ids as permuted by the endpoint assignment. Mid-run realignment
    // permutes rows alongside the atoms it moves.
    auto image_ids = std::make_shared<std::vector<std::vector<uint64_t>>>();
    auto ensure_image_ids = [image_ids, &reactant, &product](int n) {
        if (static_cast<int>(image_ids->size()) == n) return;
        image_ids->assign(static_cast<size_t>(n), reactant.atom_ids);
        if (n > 0) image_ids->back() = product.atom_ids;
    };

    // Mid-run chain re-alignment (--midrun-realign, default off):
    // IRA-align each interior image onto its predecessor from the
    // per-outer-iteration hook GPNEB exposes (the same extension point
    // the OCINEB MMF controller chains onto). The identity gate inside
    // IRAAlign makes a drift-free sweep a bit-equal no-op, and the
    // operation is GP-transparent by construction: see
    // gpr/auxiliary/ChainRealign.h for the invariance argument.
    bool midrun_realign = cli.midrun_realign;
    if (midrun_realign && (reactant.any_fixed || product.any_fixed)) {
        if (log_rank == 0)
            std::cerr << "midrun-realign: frame has fixed atoms; rigid "
                         "re-alignment would move them, disabled\n";
        midrun_realign = false;
    }
    if (midrun_realign && reactant.has_cell) {
        if (log_rank == 0)
            std::cerr << "midrun-realign: periodic cell; rigid re-alignment "
                         "is not a symmetry, disabled\n";
        midrun_realign = false;
    }
    if (midrun_realign) {
        const double kmax = cli.endpoint_assign_kmax;
        const std::vector<int> atom_z = reactant.atomic_numbers;
        config.outer_iter_hook =
            [ensure_image_ids, image_ids, atom_z, kmax, log_rank](
                gpr::neb::NEBPath& path, int /*ci_image_idx*/, int outer_iter,
                gpr::neb::ActiveLearningSession& /*sess*/, bool& /*converged*/,
                bool /*trap_detected*/) {
                ensure_image_ids(path.numImages());
                const auto stats = aux::realignChainToPredecessors(
                    path, atom_z, image_ids.get(), kmax);
                if (log_rank == 0 &&
                    (stats.images_realigned > 0 || stats.images_failed > 0))
                    std::cout << "Mid-run realign (outer " << outer_iter
                              << "): " << stats.images_realigned
                              << " images re-aligned, " << stats.images_failed
                              << " failed\n";
            };
    }

    if (cli.gp_endpoint_symmetry) {
        if (config.mode != gpr::neb::NEBMode::GP_OIE &&
            config.mode != gpr::neb::NEBMode::GP_AIE) {
            std::cerr << "--gp-endpoint-symmetry needs the OIE or AIE mode\n";
            return 2;
        }
        if (reactant.any_fixed || product.any_fixed || reactant.has_cell) {
            std::cerr << "--gp-endpoint-symmetry needs an isolated molecule "
                         "with every atom moving (a .con box is a periodic "
                         "cell unless --gp-nonperiodic true)\n";
            return 2;
        }
        // IRA matches the reactant onto the product: product slot a holds
        // the image of reactant atom permutation[a].
        const auto match = aux::alignProductToReactant(
            product.positions, reactant.positions, product.atomic_numbers,
            reactant.atomic_numbers, cli.endpoint_assign_kmax);
        if (!match.available || !match.applied) {
            std::cerr << "--gp-endpoint-symmetry: IRA "
                      << (match.available ? "found no match" : "is not built")
                      << " (error " << match.error << ")\n";
            return 2;
        }
        try {
            const auto symmetry = gpr::neb::requireEndpointSymmetry(
                match.permutation, reactant.positions, product.positions,
                reactant.atomic_numbers, cli.trust_radius);
            int exchanged = 0;
            for (std::size_t a = 0; a < symmetry.permutation.size(); ++a)
                exchanged += symmetry.permutation[a] != static_cast<int>(a);
            if (log_rank == 0)
                std::cout << "Endpoint symmetry: " << exchanged << "/"
                          << symmetry.permutation.size()
                          << " atoms exchanged, det "
                          << symmetry.orthogonal.determinant() << ", residuals "
                          << symmetry.forward_residual << " A and "
                          << symmetry.reverse_residual << " A\n";
        } catch (const std::invalid_argument& error) {
            std::cerr << "--gp-endpoint-symmetry: " << error.what() << "\n";
            return 2;
        }
        config.symmetry_permutation = match.permutation;
    }

    // Every rank loads its potential here, all at once. Built on first use,
    // a rank that owns no endpoint loads it in the next oracle step while
    // the ranks that do wait for it in that step's collective.
    if (oracle_state) oracle_state->wrapped();

    // OCINEB controller: NEB + optional dimer refinement on the
    // climbing image, sharing a single ActiveLearningSession so the
    // dimer phase warm-starts on the NEB's accumulated training_obs.
    auto make_session = [&config] {
        auto session = std::make_unique<gpr::neb::ActiveLearningSession>();
        session->gp_setup = config.gp_setup;
        return session;
    };
    auto session_owner = make_session();
    std::string archive_dir;
#ifndef USE_READCON_DB
    // Without readcon-db there is no archive, so a pruned row is gone
    // rather than re-selectable and --gp-observation-archive is a
    // no-op. Silently accepting it lets a campaign report an archived,
    // non-destructively pruned search that it did not run.
    if (cli.gp_observation_archive != "off") {
        std::cerr << "--gp-observation-archive requested but this build "
                     "has no readcon-db: the archive would be a no-op and "
                     "adaptive pruning would be destructive. Rebuild with "
                     "-Duse_readcon_db=enabled, or pass "
                     "--gp-observation-archive off to accept that.\n";
        return 2;
    }
    if (cli.gp_adaptive_prune) {
        std::cerr << "--gp-adaptive-prune requested without readcon-db: "
                     "pruned rows cannot be re-selected in this build.\n";
        return 2;
    }
#endif
#ifdef USE_READCON_DB
    // Every sampled configuration outlives the active training sets:
    // the archive records each oracle acquisition so pruning stays
    // non-destructive and image models can re-select archived rows.
    std::unique_ptr<gpr::neb::ObservationArchive> observation_archive;
    if (cli.gp_observation_archive != "off") {
        archive_dir = cli.gp_observation_archive;
        if (archive_dir == "auto") {
            const std::string out = cli.output ? cli.output : "";
            const auto slash = out.find_last_of('/');
            archive_dir = (slash == std::string::npos ? std::string(".")
                                                      : out.substr(0, slash)) +
                          "/obs-archive";
        }
        // A mismatched library is an error, not a disabled archive.
        ::gpr::readcon_db_abi::requireCompatibleLibrary();
        try {
            observation_archive =
                std::make_unique<gpr::neb::ObservationArchive>(
                    archive_dir, reactant.atomic_numbers, reactant.box,
                    session_owner->gp.mpiContext());
            session_owner->setObservationArchive(observation_archive.get());
        } catch (const std::exception& e) {
            std::cerr << "observation archive disabled: " << e.what()
                      << std::endl;
        }
    }
#endif

    gpr::neb::OCINEBConfig oci_config;
    oci_config.use_mmf = cli.use_mmf;
    oci_config.handoff_policy = cli.mmf_handoff_policy;
    oci_config.rg_minmode_dimer = cli.rg_minmode_dimer;
    oci_config.trigger_force = cli.mmf_trigger_force;
    oci_config.trigger_factor = cli.mmf_trigger_factor;
    oci_config.max_steps = cli.mmf_max_steps;
    oci_config.alignment_cos_tol = cli.mmf_angle_tol;
    // Surrogate-appropriate MMF alignment. The OCI-NEB alignment criterion
    // (|v_min . tau| >= cos_tol; paper value 0.85-0.9) is tuned for the TRUE
    // PES, where the band tangent tau is reliable. On the GP surrogate the band
    // tangent is GP-derived and can oscillate, so requiring the dimer min-mode
    // to stay tightly aligned with it rejects valid negative-curvature saddle
    // modes and strands the CI at an off-path saddle: the larger Baker systems
    // (06/09/10/12/13/17/18) plateau at ~2x conv_tol on a wrong, higher saddle
    // at 0.85, but converge to the correct PET-MAD saddle at 0.3 (06 -> 2.266
    // matching classical OCINEB; 01-05 barriers unchanged). The GP min-mode
    // (reliable) is the signal; loosen the tangent-alignment gate for surrogate
    // modes. True-PES OCINEB (--nebmode standard) keeps the paper value; an
    // explicit --mmf-angle-tol always wins.
    if (config.mode != gpr::neb::NEBMode::Standard &&
        cli.mmf_angle_tol == 0.85) {
        oci_config.alignment_cos_tol = 0.3;
    }
    oci_config.force_tolerance = config.conv_tol;
    oci_config.dimer_max_phases = cli.mmf_max_phases;
    oci_config.dimer_max_inner_iter = cli.mmf_max_inner_iter;
    oci_config.dimer_kappa_beta = cli.dimer_kappa_beta;
    oci_config.dimer_max_rot_iter = cli.mmf_max_rot_iter;
    oci_config.dimer_eval_image1 = cli.mmf_eval_image1;
    oci_config.perturb_along_tangent = cli.mmf_perturb;
    oci_config.keep_force_improving_burst = cli.mmf_keep_improving;
    // Dimer posterior-variance gate. The OCINEBConfig default leaves
    // the gate disabled; CLI flags opt into absolute or relative
    // thresholds. An absolute tau > 0 takes precedence, and a relative
    // tau is applied only when the sentinel (< 0) is overridden.
    if (cli.variance_accept_tau > 0.0)
        oci_config.dimer_variance_tau_abs = cli.variance_accept_tau;
    if (cli.variance_accept_tau_relative >= 0.0)
        oci_config.dimer_variance_tau_rel = cli.variance_accept_tau_relative;
    oci_config.dimer_imspe_soft_threshold = cli.mmf_imspe_soft_threshold;

#ifdef USE_CAPNP
    // The binary config's NebMmf block is authoritative over the CLI wiring
    // above, mirroring loadNebConfigFromCapnp's precedence for NEB knobs.
    if (cli.config_file != nullptr && !cli.config_is_toml) {
        gpr::io::loadOciMmfConfigFromCapnp(cli.config_file, oci_config);
    }
#endif

    // Same-surface wall retries are Bayesian continuations: controller state
    // is rebuilt while the session retains every oracle row. An adaptive
    // oracle-surface transition follows a different invariant in the catch
    // below: observations are discarded, and the initialized path geometry
    // seeds the replacement surface without carrying raw-surface basin state.
    if (cli.max_wall_seconds > 0.0) {
        config.attempt_wall_seconds = cli.max_wall_seconds;
    }
    std::string seed_file;
    std::string seed_hash;
    int prior_observations = 0;
    bool seeded = false;
    int seed_status = 0;
    try {
        std::string from_init;
        std::string from_restart;
        if (!cli.gp_init.empty())
            from_init = gpr::io::resolveGpStatePath(cli.gp_init, false);
        if (!cli.restart.empty())
            from_restart = gpr::io::resolveGpStatePath(cli.restart, true);
        if (!from_init.empty() && !from_restart.empty() &&
            std::filesystem::canonical(from_init) !=
                std::filesystem::canonical(from_restart)) {
            std::cerr << "--gp-init and --restart name different GP files\n";
            seed_status = 2;
        } else {
            seed_file = !from_init.empty() ? from_init : from_restart;
            if (!seed_file.empty()) {
                const auto state = gpr::io::loadTrainedGpState(seed_file);
                prior_observations = gpr::io::seedSession(
                    *session_owner, state, true, reactant.positions.size());
                seed_hash = gpr::sha256File(seed_file);
                seeded = true;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        seed_status = 2;
    }
#ifdef GPR_LINALG_SCALAPACK
    {
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            int reduced = 0;
            MPI_Allreduce(&seed_status, &reduced, 1, MPI_INT, MPI_MAX,
                          MPI_COMM_WORLD);
            seed_status = reduced;
        }
    }
#endif
    if (seed_status != 0) return seed_status;

    auto seed_con_endpoint = [&](const LoadedFrame& frame,
                                 const Eigen::VectorXd& positions) {
        if (!cli.gp_seed_con_forces) return;
        if (!frame.has_energy_forces || !frame.forces_follow_positions) return;
        if (frame.forces.size() != positions.size() ||
            !frame.forces.allFinite() || !positions.allFinite() ||
            !std::isfinite(frame.energy))
            return;
        // CON stores forces. appendObservation takes the gradient.
        session_owner->appendObservation(
            positions, frame.energy,
            gpr::io::energyGradientFromConForces(frame.forces));
    };
    seed_con_endpoint(reactant, reactant.positions);
    // The band stores a periodic product on the reactant minimum image,
    // including the orthorhombic half-cell tie. Seed that image. The file
    // coordinate is a lattice translate, and a Cartesian match misses it,
    // so both endpoints are purchased again. Assignment already unwraps
    // when it is on; this call is then idempotent, and it covers
    // --endpoint-assign false.
    Eigen::VectorXd product_seed = product.positions;
    if (reactant.has_cell && product.forces_follow_positions &&
        product.positions.size() == reactant.positions.size())
        product_seed = aux::unwrapEndpointsMinimumImage(
            reactant.positions, product.positions, reactant.box);
    seed_con_endpoint(product, product_seed);

    int oracle_session_transition_calls = 0;
    auto run_oci_session = [&]() -> gpr::neb::OCINEBResult {
        for (;;) {
            try {
                // Certificate-driven band refinement lives in the library so
                // the gprn CLI and the Python bindings share it. Config carries
                // band_refinement_max / band_certificate_force_scale /
                // first_attempt_wall_seconds, set from the CLI below.
                return gpr::neb::runOCINEBRefined(
                    oracle, reactant.positions, product.positions, cli.n_images,
                    config, oci_config, *session_owner);
            } catch (const gpr::neb::OracleSessionRestartRequested&) {
                if (!adaptive_so3_transition_enabled) throw;

                oracle_session_transition_calls = oracle_calls;
                const double trigger_force_noise =
                    adaptive_so3_session->triggerForceNoise();
                const auto* transition_checkpoint =
                    oracle_surface_transition_path->checkpoint();
                const bool path_checkpoint_installed =
                    transition_checkpoint &&
                    installOracleSessionPathCheckpoint(config,
                                                       *transition_checkpoint);
                adaptive_so3_session->beginAveragedSession();
                oracle_energy_noise_rms = 0.0;
                oracle_force_noise_rms = 0.0;
                oracle_noise_updates_enabled = true;
                oracle = make_oracle();
                session_owner = make_session();
#ifdef USE_READCON_DB
                if (observation_archive) {
                    // The previous surface's rows stay in the ledger and
                    // must not train the replacement session.
                    session_owner->setObservationArchive(
                        observation_archive.get(), /*adopt_existing=*/false);
                }
#endif
                const int bootstrap_oracle_calls =
                    path_checkpoint_installed
                        ? gpr::neb::detail::
                              bootstrapOracleSessionFromCheckpoint(
                                  *transition_checkpoint, oracle,
                                  config.oracle_evaluation_context,
                                  *session_owner,
                                  gpr::neb::detail::
                                      OracleSessionBootstrapScope::FullPath)
                        : 0;
                if (log_rank == 0) {
                    std::cout
                        << "[gprn] adaptive SO3 selected one averaged oracle "
                        << "surface: force_noise=" << trigger_force_noise
                        << " exceeded force_tolerance=" << cli.converged_force
                        << "; restarted with a clean GP session"
                        << (path_checkpoint_installed
                                ? " from the initialized path checkpoint"
                                : " from the endpoint interpolation")
                        << " (prior_oracle_calls="
                        << oracle_session_transition_calls
                        << ", transition_bootstrap_oracle_calls="
                        << bootstrap_oracle_calls << ")\n";
                }
            }
        }
    };
    gpr::neb::OCINEBOracleCallLedger oracle_call_ledger;
    auto oci = run_oci_session();
    oracle_call_ledger.record(oci);
    // gpNEB and runOCINEBRefined already applied the shared index gate.
    // A wall that is still open retries an unconverged band, including an
    // index refusal, inside the same cap.
    bool index_gate_evaluated = false;
    bool index_gate_passed = false;
    bool index_blocks_claim = false;
    int index_gate_calls = 0;
    int index_gate_negative = 0;
    int index_gate_unresolved = 0;
    double index_gate_resolution = 0.0;
    if (cli.max_wall_seconds > 0.0 && cli.max_iterations > 0) {
        int restart_attempt = 0;
        // A band that stopped on a climbing image whose measured index
        // certificate refuted it has not found the saddle. While the wall
        // remains, restart; the measured rows stay in the session.
        const auto settled = [](const gpr::neb::OCINEBResult& r) {
            return gpr::neb::ocinebReportsConverged(r);
        };
        while (!settled(oci)) {
            const double elapsed_now =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              t_start)
                    .count();
            if (elapsed_now >= cli.max_wall_seconds) break;
            ++restart_attempt;
            std::cout << "[gprn] restart " << restart_attempt
                      << ": unconverged with wall remaining (elapsed="
                      << elapsed_now << "s of " << cli.max_wall_seconds << "s)"
                      << std::endl;
            config.acquisition_seed_offset =
                restart_attempt * (config.max_outer_iter + 1);
            config.attempt_wall_seconds = cli.max_wall_seconds - elapsed_now;
            oci = run_oci_session();
            oracle_call_ledger.record(oci);
        }
    }
    index_gate_evaluated = oci.neb_result.index_checked;
    index_gate_calls = oci.neb_result.index_gate_true_calls;
    index_gate_negative = oci.neb_result.index_negative;
    index_gate_unresolved = oci.neb_result.index_unresolved;
    index_gate_resolution = oci.neb_result.index_resolution;
    index_blocks_claim = oci.neb_result.index_refused;
    index_gate_passed =
        index_gate_evaluated && !index_blocks_claim &&
        (oci.dimer_ran ? oci.dimer_converged : oci.neb_result.converged);
    // Recorded after the gate's own pass/fail, so that line stays the
    // vibrational verdict. A refuted CI certificate still withdraws the
    // converged flags before polish, the exit status, and the written path.
    const bool index_certificate_refuted =
        gpr::neb::ciIndexCertificateRefuted(oci);
    if (index_certificate_refuted) {
        oci.neb_result.withdrawConvergence();
        oci.dimer_converged = false;
    }
    auto& result = oci.neb_result;
    const bool wall_clock_stopped =
        result.stop_reason == gpr::neb::GPNEBStopReason::WallClockLimit;
    if (wall_clock_stopped && log_rank == 0)
        std::cout << "wall-clock limit reached\n";
    if (cli.gp_endpoint_symmetry && log_rank == 0)
        std::cout << "Endpoint symmetry rows: "
                  << session_owner->symmetryRowsAdmitted() << " admitted, "
                  << session_owner->symmetryRowsRejected() << " refused, "
                  << session_owner->training_obs.R.rows() << " training rows\n";

    const int writer_rank = log_rank;
    [[maybe_unused]] bool mpi_active = false;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    mpi_active = (mpi_up != 0);
#endif

    // Algorithmic cost-to-convergence: endpoints + initial design +
    // outer-iter acquisitions + dimer bursts. Excludes the post-
    // convergence PES validation pass, which only exists so the
    // reported barrier matches a classical-NEB number on the same
    // fixture (GP-predicted barriers drift by O(GP fit error)).
    //
    // parallelEvaluate shards the PES across ranks. The ledger stores
    // the global batch sizes; the provider counter is rank-local until
    // this reduction.
    // Saddle polish: the climbing image is converged to the band tolerance
    // only; refine it to the requested force on the surrogate with true-
    // force verification. Runs on the converged geometry, spends one oracle
    // call per accepted step, and rewrites the reported saddle.
    if (oci.band_certificate_evaluated) {
        std::cout << "Band discretization certificate: "
                  << (oci.band_certificate_holds ? "holds" : "FAILS")
                  << " leak=" << oci.band_certificate_leak
                  << " residual=" << oci.band_certificate_residual
                  << " tol=" << config.conv_tol << " eV/A"
                  << (config.band_leak_bound ? " (leak bound on)" : "") << "\n";
    }
    if (oci.band_midpoint_evaluated) {
        std::cout << "Band midpoint certificate: "
                  << (oci.band_midpoint_holds ? "holds" : "FAILS")
                  << " max(E_mid - E_ci)=" << oci.band_midpoint_excess
                  << " eV segment=" << oci.band_midpoint_segment << "\n";
    }
    if (oci.ci_index_evaluated) {
        std::cout << "Climbing-image index certificate: "
                  << (oci.ci_index_certified
                          ? "index-1"
                          : (oci.ci_index_verified ? "NOT index-1"
                                                   : "unverified"))
                  << " c1=" << oci.ci_index_curvature1
                  << " c2=" << oci.ci_index_curvature2
                  << " eV/A^2 residuals=" << oci.ci_index_residual1 << ","
                  << oci.ci_index_residual2
                  << " eV/A attempts=" << oci.ci_index_attempts
                  << " calls=" << oci.ci_index_oracle_calls << "\n";
    }
    oracle_call_ledger.recordCertificate(oci.ci_index_oracle_calls);
    gpr::neb::SaddlePolishResult polish;
    if (cli.saddle_polish_force > 0.0 && oci.neb_result.path &&
        oci.neb_result.converged && !oci.dimer_ran &&
        oci.neb_result.max_energy_image > 0 &&
        oci.neb_result.max_energy_image <
            oci.neb_result.path->numImages() - 1) {
        auto& ci = oci.neb_result.path->image(oci.neb_result.max_energy_image);
        if (ci.evaluated && ci.gradient.size() == ci.positions.size()) {
            polish = gpr::neb::polishSaddleOnSurrogate(
                oracle, *session_owner, ci.positions, ci.energy, ci.gradient,
                cli.saddle_polish_force, cli.saddle_polish_max_steps,
                cli.lbfgs_max_move,
                cli.lbfgs_sketch_h0_eps > 0.0 ? cli.lbfgs_sketch_h0_eps : 1e-3);
            if (polish.steps > 0) {
                ci.positions = polish.positions;
                ci.energy = polish.energy;
                ci.gradient = polish.gradient;
                ci.evaluated = true;
                const double e_reactant = oci.neb_result.path->image(0).energy;
                const double e_product =
                    oci.neb_result.path
                        ->image(oci.neb_result.path->numImages() - 1)
                        .energy;
                oci.neb_result.barrier_energy = polish.energy - e_reactant;
                oci.neb_result.reverse_barrier_energy =
                    polish.energy - e_product;
                oci.barrier_energy = oci.neb_result.barrier_energy;
                oci.ci_final_position = polish.positions;
            }
            std::cout << "Saddle polish: steps=" << polish.steps
                      << " calls=" << polish.oracle_calls << " max_atom |F| "
                      << polish.initial_max_atom_force << " -> "
                      << polish.final_max_atom_force << " eV/A"
                      << " quadratic_correction=" << polish.quadratic_correction
                      << " eV converged=" << (polish.converged ? "yes" : "no")
                      << "\n";
            oracle_call_ledger.recordPolish(polish.oracle_calls);
        }
    }
    // Polish rewrites the reported geometry. The same gate has to hold
    // there, or the run would claim a saddle it did not measure.
    if (config.force_stop_certificate && polish.steps > 0 &&
        oci.neb_result.path &&
        (oci.dimer_ran ? oci.dimer_converged : oci.neb_result.converged)) {
        const int image = oci.neb_result.max_energy_image;
        auto& path = *oci.neb_result.path;
        if (image > 0 && image < path.numImages() - 1 && session_owner) {
            const gpr::neb::NEBHvpOracle* hvp_ptr = nullptr;
            const gpr::neb::NEBHvpBatchOracle* hvp_batch_ptr = nullptr;
            if (config.hvp_oracle || config.hvp_batch_oracle) {
                bool hvp_ready = true;
                if (config.has_hvp_oracle) {
                    Eigen::VectorXd flag(1);
                    flag(0) =
                        (writer_rank == 0 && config.has_hvp_oracle()) ? 1.0
                                                                      : 0.0;
                    hvp_ready =
                        gpr::neb::detail::broadcastRootVector(flag)(0) == 1.0;
                }
                if (hvp_ready) {
                    if (config.hvp_oracle) hvp_ptr = &config.hvp_oracle;
                    if (config.hvp_batch_oracle)
                        hvp_batch_ptr = &config.hvp_batch_oracle;
                }
            }
            const auto decision = gpr::neb::decideVibrationalIndex(
                path.image(image).positions, path.image(image).gradient,
                &session_owner->atoms_config, &session_owner->gp,
                path.image(image).posterior_variance,
                10.0 * std::max(session_owner->gp.getSigma2(), 1e-12),
                cli.lbfgs_max_move > 0.0 ? cli.lbfgs_max_move
                                         : cli.oracle_stencil_step,
                cli.oracle_stencil_step, &oracle, &config.batch_oracle,
                config.oracle_batch_chunk, config.vibrational_stencil, hvp_ptr,
                hvp_batch_ptr);
            gpr::neb::applyVibrationalIndexDecision(oci.neb_result, decision,
                                                    /*outer_budget=*/0);
            oracle_call_ledger.recordCertificate(decision.true_calls);
            index_gate_evaluated = true;
            index_gate_calls += decision.true_calls;
            index_gate_negative = decision.negative;
            index_gate_unresolved = decision.unresolved;
            index_gate_resolution = decision.resolution;
            if (oci.neb_result.index_refused || !decision.accept) {
                index_gate_passed = false;
                index_blocks_claim = true;
                oci.dimer_converged = false;
                oci.neb_result.withdrawConvergence();
            } else {
                index_gate_passed = true;
                index_blocks_claim = false;
            }
        }
    }
    const double elapsed_s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_start)
                                 .count();
    const double search_oracle_seconds = g_oracle_seconds;
    const bool force_stop_stencil = result.force_stop_certificate_calls > 0 &&
                                    result.force_stop_positions.cols() > 0;
    // A measured force-stop stencil is written even when --oracle-stencil
    // was omitted, beside the HDF5 output. An explicit path is kept, and
    // only an explicit path asks for a stencil that was not already measured.
    std::string stencil_path_storage;
    const char* stencil_path = cli.oracle_stencil_output;
    if ((stencil_path == nullptr || stencil_path[0] == '\0') &&
        force_stop_stencil) {
        stencil_path_storage = gpr::neb::oracleStencilDestination(
            "", cli.output != nullptr ? cli.output : "");
        stencil_path = stencil_path_storage.c_str();
    }
    bool oracle_stencil_ok = stencil_path == nullptr || stencil_path[0] == '\0';
    if (stencil_path != nullptr && force_stop_stencil) {
        gpr::neb::CartesianOracleStencil stencil;
        int written = 1;
        try {
            stencil.positions = result.force_stop_positions;
            stencil.directions = result.force_stop_directions;
            stencil.displacement = result.force_stop_displacement;
            stencil.wall_seconds = result.force_stop_wall_s;
            stencil.center_reused = result.force_stop_center_reused;
            stencil.observations.gradient = result.force_stop_gradients;
            stencil.observations.energy.assign(
                result.force_stop_energies.data(),
                result.force_stop_energies.data() +
                    result.force_stop_energies.size());
            stencil.observations.valid.assign(
                static_cast<std::size_t>(stencil.positions.cols()), 1);
            if (writer_rank == 0) {
                // oracle_calls in the file is the central stencil. Refinement
                // probes are schema 2 and stay in the validation total.
                const int central_calls =
                    static_cast<int>(stencil.positions.cols()) -
                    (stencil.center_reused ? 1 : 0);
                try {
                    gpr::neb::CartesianStencilRefinement refinement;
                    const gpr::neb::CartesianStencilRefinement* recorded =
                        nullptr;
                    if (result.force_stop_refinement_recorded &&
                        result.force_stop_refinement_positions.rows() > 0 &&
                        result.force_stop_refinement_positions.rows() ==
                            result.force_stop_refinement_gradients.rows()) {
                        refinement.positions =
                            result.force_stop_refinement_positions;
                        refinement.gradients =
                            result.force_stop_refinement_gradients;
                        refinement.negative_upper =
                            result.force_stop_negative_upper;
                        refinement.positive_lower =
                            result.force_stop_positive_lower;
                        refinement.negative_pair_upper =
                            result.force_stop_negative_pair_upper;
                        refinement.first_order = result.force_stop_certified;
                        refinement.higher_order =
                            result.force_stop_refinement_higher_order;
                        recorded = &refinement;
                    }
                    gpr::neb::writeCartesianOracleStencil(
                        stencil_path, stencil, reactant.atomic_numbers,
                        reactant.box, central_calls, recorded);
                } catch (const std::exception& error) {
                    std::cerr << error.what() << '\n';
                    written = 0;
                }
                std::cout << "Cartesian validation stencil: calls="
                          << central_calls << " wall_s=" << stencil.wall_seconds
                          << " complete=" << stencil.complete() << '\n';
            }
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            written = 0;
        }
#ifdef GPR_LINALG_SCALAPACK
        if (mpi_active) MPI_Bcast(&written, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
        // A higher-order stencil still fails the run. An unresolved
        // stencil is written and does not, once the file is complete:
        // the index gate above is what certifies that search.
        oracle_stencil_ok =
            written && stencil.complete() &&
            !result.force_stop_refinement_higher_order &&
            (result.force_stop_certified || result.force_stop_inconclusive);
#ifdef GPR_LINALG_SCALAPACK
        if (mpi_active) {
            int ok_bit = oracle_stencil_ok ? 1 : 0;
            int ok_all = 0;
            MPI_Allreduce(&ok_bit, &ok_all, 1, MPI_INT, MPI_MIN,
                          MPI_COMM_WORLD);
            oracle_stencil_ok = ok_all != 0;
        }
#endif
    } else if (cli.oracle_stencil_output != nullptr &&
               cli.oracle_stencil_output[0] != '\0' && result.path &&
               (oci.dimer_ran ? oci.dimer_converged : result.converged) &&
               result.max_energy_image > 0 &&
               result.max_energy_image < result.path->numImages() - 1 &&
               !force_stop_stencil) {
        const int calls_before = gpr::neb::reduceOracleProviderCalls(
            static_cast<int>(pot::oracleEvaluations()));
        const Eigen::VectorXd& saddle_positions =
            result.path->image(result.max_energy_image).positions;
        const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
            saddle_positions, cli.oracle_stencil_step,
            gpr::neb::oracleStencilDirections(
                saddle_positions,
                session_owner ? &session_owner->atoms_config : nullptr,
                config.vibrational_stencil),
            oracle, &config.batch_oracle, config.oracle_batch_chunk);
        const int validation_calls =
            gpr::neb::reduceOracleProviderCalls(
                static_cast<int>(pot::oracleEvaluations())) -
            calls_before;
        oracle_call_ledger.recordValidation(validation_calls);
        int written = 1;
        if (writer_rank == 0) {
            try {
                gpr::neb::writeCartesianOracleStencil(
                    cli.oracle_stencil_output, stencil, reactant.atomic_numbers,
                    reactant.box, validation_calls);
            } catch (const std::exception& error) {
                std::cerr << error.what() << '\n';
                written = 0;
            }
            std::cout << "Cartesian validation stencil: calls="
                      << validation_calls << " wall_s=" << stencil.wall_seconds
                      << " complete=" << stencil.complete() << '\n';
        }
#ifdef GPR_LINALG_SCALAPACK
        if (mpi_active) MPI_Bcast(&written, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
        oracle_stencil_ok = written && stencil.complete();
#ifdef GPR_LINALG_SCALAPACK
        if (mpi_active) {
            int ok_bit = oracle_stencil_ok ? 1 : 0;
            int ok_all = 0;
            MPI_Allreduce(&ok_bit, &ok_all, 1, MPI_INT, MPI_MIN,
                          MPI_COMM_WORLD);
            oracle_stencil_ok = ok_all != 0;
        }
#endif
    }
    const long local_search_calls = pot::oracleEvaluations();
    const auto oracle_summary =
        oracle_call_ledger.reconcile(gpr::neb::reduceOracleProviderCalls(
            static_cast<int>(local_search_calls)));
    const int oracle_to_conv = oracle_summary.to_convergence;
    const int total_oracle = oracle_summary.total;
    long driver_calls = total_oracle;
    // A run is only converged if the transition state it REPORTS was
    // evaluated on the true PES. Without this a band can stop on a
    // climbing image whose energy is the surrogate's guess, and the
    // barrier printed below is then a GP number wearing a converged
    // label. A dimer-refined run passes by construction, since
    // applyDimerSaddleSummary refuses an unevaluated saddle.
    //
    // The per-image evaluated flag is bookkeeping the surrogate
    // controller keeps; a band with no surrogate never sets it because
    // it has no reason to distinguish, every image having come from the
    // oracle. Reading the flag alone therefore calls a classical run
    // unconverged for want of a record it never needed to write.
    const bool surrogate_in_play = neb_mode != gpr::neb::NEBMode::Standard;
    const bool saddle_oracled =
        result.path != nullptr && result.max_energy_image > 0 &&
        result.max_energy_image < result.path->numImages() &&
        (!surrogate_in_play ||
         result.path->image(result.max_energy_image).evaluated);
    const bool overall_converged = gpr::neb::ocinebReportsConverged(oci) &&
                                   saddle_oracled && !index_blocks_claim &&
                                   !index_certificate_refuted;
    const bool setup_only = cli.max_iterations == 0 && result.path != nullptr &&
                            !wall_clock_stopped;
    const bool neb_model_noise_converged =
        !oci.dimer_ran && result.converged &&
        result.convergence_status ==
            gpr::neb::GPNEBConvergenceStatus::ModelNoiseFloor;

    if (writer_rank == 0) {
        std::cout << "Elapsed time: " << elapsed_s << "s\n";
        std::cout << "Geometry-rebuild time: " << gpr::g_geom_build_seconds
                  << "s ("
                  << (elapsed_s > 0.0
                          ? 100.0 * gpr::g_geom_build_seconds / elapsed_s
                          : 0.0)
                  << "% of wall)\n";
        std::cout << "Oracle time: " << search_oracle_seconds << "s ("
                  << (elapsed_s > 0.0
                          ? 100.0 * search_oracle_seconds / elapsed_s
                          : 0.0)
                  << "% of wall, " << oracle_to_conv
                  << " calls); GP/host time: "
                  << (elapsed_s - search_oracle_seconds) << "s\n";
        if (!cli.gp_prior_mean_potential.empty() && session_owner) {
            const double prior_seconds = session_owner->gp.priorMeanSeconds();
            std::cout << "Prior mean time: " << prior_seconds << "s ("
                      << (elapsed_s > 0.0 ? 100.0 * prior_seconds / elapsed_s
                                          : 0.0)
                      << "% of wall, "
                      << session_owner->gp.priorMeanEvaluations()
                      << " evaluations)\n";
        }
        // Where the host time went, from the model's phase timers: the
        // hyperparameter objective (one covariance assembly and factor
        // per evaluation), the factorizations of the conditioned model,
        // the mean and variance predictions, and the residual model.
        const auto phase_totals = gpr::PhaseTimers::runTotals();
        std::cout << "communication_seconds="
                  << phase_totals.communication_seconds << "\n";
        std::cout << "GP kernel times: factor "
                  << gpr::linalg::teamFactorWallSeconds() << "s, solve "
                  << gpr::linalg::teamSolveWallSeconds() << "s, eigenpairs "
                  << phase_totals.eigensolve_seconds << "s\n";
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
                  << phase_totals.subset_seconds << "s\n";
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
        std::cout << "GP work sizes: objective rows "
                  << phase_totals.objective_rows << " across "
                  << phase_totals.objective_channels
                  << " target channels; factor rows "
                  << phase_totals.factorization_rows << "; gradients "
                  << phase_totals.gradient_count << "; geometry builds "
                  << phase_totals.geometry_builds << "\n";
        std::cout << "Band phase times: inner "
                  << phase_totals.band_inner_seconds << "s, refit "
                  << phase_totals.band_refit_seconds << "s, path "
                  << phase_totals.band_path_seconds << "s, predict "
                  << phase_totals.band_predict_seconds << "s across "
                  << phase_totals.band_predict_count << " image predictions"
                  << ", certificate " << phase_totals.band_certificate_seconds
                  << "s, drift " << phase_totals.band_drift_seconds << "s\n";
        std::cout << "Hyperparameter fits: " << gpr::PhaseTimers::fit_count
                  << " (" << gpr::PhaseTimers::fit_evaluations
                  << " objective evaluations); ending within the step "
                     "tolerance of their start: "
                  << gpr::PhaseTimers::unmoved_fit_count << " ("
                  << gpr::PhaseTimers::unmoved_fit_evaluations
                  << " evaluations)\n";
        std::cout << "Hyperparameter fit retries: "
                  << gpr::PhaseTimers::fit_restarts << "\n";
        std::cout << "Conditioning: max cond(K)=" << gpr::g_max_cond_k
                  << ", max|alpha|=" << gpr::g_max_abs_alpha << "\n";
        std::cout << "Outer relaxation iterations: "
                  << oracle_summary.outer_iterations << " across "
                  << oracle_summary.attempts << " attempt(s)\n";
        std::cout << "Oracle calls (to convergence): " << oracle_to_conv
                  << "  (endpoints=" << oracle_summary.endpoints
                  << ", initial=" << oracle_summary.initial
                  << ", outer=" << oracle_summary.outer
                  << ", dimer=" << oracle_summary.dimer
                  << ", certificate=" << oracle_summary.certificate
                  << ", transition=" << oracle_summary.transition << ")\n";
        std::cout << "Oracle calls (with validation): " << total_oracle
                  << "  (validation=" << oracle_summary.validation << ")\n";
        std::cout << "GP hyperparameter refits: "
                  << oracle_summary.hyperparameter_refits
                  << "  (fixed-theta posterior refreshes="
                  << oracle_summary.fixed_theta_refreshes << ")\n";
        // Back-compat one-liner for downstream parsers.
        std::cout << "Oracle calls: " << total_oracle << "  (neb="
                  << oracle_summary.endpoints + oracle_summary.initial +
                         oracle_summary.outer + oracle_summary.validation
                  << ", dimer=" << oracle_summary.dimer
                  << ", certificate=" << oracle_summary.certificate
                  << ", transition=" << oracle_summary.transition << ")\n";
        std::cout << "Seeded: " << (seeded ? "yes" : "no") << "\n";
        if (seeded) {
            std::cout << "Seed file: " << seed_file << "\n";
            std::cout << "Seed sha256: " << seed_hash << "\n";
        }
        std::cout << "Prior observations: " << prior_observations << "\n";
        gpr::optim::writeSecantCurvatureCounts(
            std::cout, session_owner ? session_owner->secantCounts()
                                     : gpr::optim::SecantCurvatureCounts{});
        // Both stages, both directions. Dimer refinement moves the saddle
        // and overwrites the band's pair, so the band's own is reported
        // from the copy taken before that. Each stage's forward minus
        // reverse is E_product - E_reactant, which the endpoints fix, so
        // the two spans agree even when the saddles differ.
        if (oci.dimer_ran && std::isfinite(result.ci_barrier_energy)) {
            std::cout << "NEB-CI barrier (eV): " << result.ci_barrier_energy
                      << "  (forward: E_saddle - E_reactant)\n";
            std::cout << "NEB-CI reverse barrier (eV): "
                      << result.ci_reverse_barrier_energy
                      << "  (E_saddle - E_product)\n";
            std::cout << "Dimer-refined barrier (eV): " << result.barrier_energy
                      << "  (forward: E_saddle - E_reactant)\n";
            std::cout << "Dimer-refined reverse barrier (eV): "
                      << result.reverse_barrier_energy
                      << "  (E_saddle - E_product)\n";
        }
        const bool barrier_unevaluated = !saddle_oracled;
        const char* unevaluated_note =
            setup_only ? "  (setup only; saddle image not evaluated)"
                       : "  (saddle image not evaluated on the true PES)";
        std::cout << "Barrier energy (eV): " << oci.barrier_energy
                  << (barrier_unevaluated
                          ? unevaluated_note
                          : "  (forward: E_saddle - E_reactant)")
                  << "\n";
        std::cout << "Reverse barrier (eV): " << result.reverse_barrier_energy
                  << (barrier_unevaluated ? unevaluated_note
                                          : "  (E_saddle - E_product)")
                  << "\n";
        std::cout << "Max-energy image index: " << result.max_energy_image
                  << "\n";
        // The stopping point is that the FINAL TS estimate is oracled: the
        // reported barrier is only a true-PES number if the image it comes
        // from was evaluated. A dimer-refined run satisfies this by
        // construction (applyDimerSaddleSummary refuses an unevaluated
        // saddle); a band that ended on its climbing image does not
        // necessarily. ci_energy_cert does not answer this on its own
        // because it also demands a strict local maximum, so it reads 0 on
        // cells whose saddle IS evaluated.
        std::cout << "Saddle oracled: " << (saddle_oracled ? "yes" : "no")
                  << "  (final TS estimate evaluated on the true PES)\n";

        // Index test. A converged search reports a stationary point;
        // whether that point is a first-order saddle is a separate
        // question, and the answer is the sign of the lowest
        // curvature. The session runs on the oracle, and its cost is
        // reported apart from the search: rolling it into the oracle
        // count would charge the search for a measurement made after
        // it finished.
        if (!config.rgsaddle_library.empty() && !setup_only) {
            gpr::neb::RgsaddleClient rgsaddle;
            if (!rgsaddle.load()) {
                std::cout << "Index test: rgsaddle ABI stamp rejected ("
                          << rgsaddle.lastMessage() << ")\n";
            } else if (result.path == nullptr || result.max_energy_image <= 0 ||
                       result.max_energy_image >=
                           result.path->numImages() - 1) {
                std::cout << "Index test: no interior maximum to test\n";
            } else {
                const int k = result.max_energy_image;
                const Eigen::VectorXd& x = result.path->image(k).positions;
                // The discrete tangent seeds the mode: at a saddle of
                // the path it is the direction the barrier runs along.
                Eigen::VectorXd mode = result.path->image(k + 1).positions -
                                       result.path->image(k - 1).positions;
                const double mode_norm = mode.norm();
                const int64_t n_atoms = static_cast<int64_t>(x.size() / 3);
                gpr::neb::RgMinMode minmode;
                OracleSurfaceUser surface_user;
                surface_user.oracle = &oracle;
                surface_user.wall_clock_limit = wall_clock_limit;
                gpr_rgsaddle_report_t report{};
                const auto force_gate =
                    gpr::neb::rgsaddleForceGate(selected_force_norm.value_or(
                        gpr::defaultForceNorm(x.size())));
                const auto index_kind =
                    gpr::neb::RgMinMode::indexTestKind(cli.index_test);
                const int index_rotations =
                    index_kind == gpr::neb::RgMinMode::Kind::Dimer
                        ? kIndexTestDimerRotations
                        : kIndexTestRotations;
                if (!(mode_norm > 0.0) || !std::isfinite(mode_norm)) {
                    std::cout << "Index test: tangent undefined\n";
                } else if ((mode /= mode_norm).size() == 0 ||
                           !minmode.bind(
                               rgsaddle, n_atoms, x.data(), mode.data(),
                               cli.converged_force, index_kind, force_gate,
                               index_rotations, kIndexTestRotationTol)) {
                    std::cout << "Index test: lowest-mode session refused\n";
                } else if (!minmode.step(&oracleRgsaddleSurface, &surface_user,
                                         report)) {
                    if (surface_user.wall_stopped)
                        std::cout << "wall-clock limit reached\n";
                    else
                        std::cout << "Index test: lowest-mode step failed\n";
                } else {
                    // One step is the whole test: the session rotates
                    // at the current geometry and then translates, so a
                    // second step reports the curvature of a different
                    // point rather than a better estimate of this one.
                    std::cout << "Index test kind: "
                              << (index_kind == gpr::neb::RgMinMode::Kind::Dimer
                                      ? "dimer"
                                      : "lanczos")
                              << "\n";
                    std::cout
                        << "Saddle curvature (eV/AA^2): " << report.curvature
                        << "  (rotations " << report.rotations << " of "
                        << index_rotations << ")\n";
                    // The verdict is withheld rather than guessed when
                    // the rotation used its whole budget: a curvature
                    // read from an unconverged rotation carries the
                    // seed's sign, not the geometry's. Compare against
                    // the selected budget so rgsaddle dimer unresolved at
                    // 16 and Lanczos unresolved at 400.
                    if (report.rotations >= index_rotations) {
                        std::cout << "Index-1: unresolved  (rotation did "
                                     "not converge within its budget)\n";
                    } else {
                        std::cout << "Index-1: "
                                  << (report.curvature < 0.0 ? "yes" : "no")
                                  << "  (lowest mode "
                                  << (report.curvature < 0.0 ? "negative"
                                                             : "non-negative")
                                  << " on the true surface)\n";
                    }
                    std::cout
                        << "Index test oracle calls: " << surface_user.calls
                        << "  (not counted in the search)\n";

                    // Partitioned rational function optimisation from
                    // the same geometry, on the same surface. The band
                    // stops at its own force criterion; P-RFO follows
                    // the mode the index test just certified and can
                    // tighten a saddle the band left loose.
                    //
                    // Unit masses: this is a saddle search in the
                    // Cartesian metric the band and dimer already use,
                    // not a mass-weighted rate calculation, and the
                    // library carries no mass table to make it one.
                    if (config.rgsaddle_refine) {
                        gpr::neb::RgSellaSaddle prfo;
                        const std::vector<double> masses(
                            static_cast<std::size_t>(n_atoms), 1.0);
                        OracleSurfaceUser refine_user;
                        refine_user.oracle = &oracle;
                        refine_user.wall_clock_limit = wall_clock_limit;
                        gpr_rgsaddle_report_t prfo_report{};
                        if (!prfo.bind(rgsaddle, n_atoms, x.data(),
                                       masses.data(), cli.converged_force,
                                       force_gate)) {
                            std::cout << "P-RFO refine: session refused\n";
                        } else {
                            int taken = 0;
                            for (; taken < kRefineMaxSteps; ++taken) {
                                if (!prfo.step(&oracleRgsaddleSurface,
                                               &refine_user, prfo_report)) {
                                    break;
                                }
                                if (prfo_report.max_force <=
                                    cli.converged_force) {
                                    break;
                                }
                            }
                            Eigen::VectorXd refined(x.size());
                            const bool have_pos = prfo.position(refined.data());
                            std::cout << "P-RFO refined max force: "
                                      << prfo_report.max_force << "\n";
                            std::cout << "P-RFO steps: " << taken << " of "
                                      << kRefineMaxSteps << "\n";
                            if (have_pos && refined.allFinite()) {
                                std::cout << "P-RFO displacement (AA): "
                                          << (refined - x).norm() << "\n";
                            }
                            std::cout
                                << "P-RFO oracle calls: " << refine_user.calls
                                << "  (not counted in the search)\n";
                            if (refine_user.wall_stopped)
                                std::cout << "wall-clock limit reached\n";
                        }
                    }
                    if (cli.sella_min) {
                        gpr::neb::RgSellaMin settle;
                        const std::vector<double> masses(
                            static_cast<std::size_t>(n_atoms), 1.0);
                        OracleSurfaceUser min_user;
                        min_user.oracle = &oracle;
                        min_user.wall_clock_limit = wall_clock_limit;
                        gpr_rgsaddle_report_t min_report{};
                        if (!settle.bind(rgsaddle, n_atoms, x.data(),
                                         masses.data(), cli.converged_force,
                                         force_gate)) {
                            std::cout << "SellaMin: session refused\n";
                        } else {
                            int taken = 0;
                            for (; taken < kRefineMaxSteps; ++taken) {
                                if (!settle.step(&oracleRgsaddleSurface,
                                                 &min_user, min_report)) {
                                    break;
                                }
                                if (min_report.max_force <=
                                    cli.converged_force) {
                                    break;
                                }
                            }
                            std::cout << "SellaMin max force: "
                                      << min_report.max_force << "\n";
                            std::cout << "SellaMin steps: " << taken << " of "
                                      << kRefineMaxSteps << "\n";
                            std::cout
                                << "SellaMin oracle calls: " << min_user.calls
                                << "  (not counted in the search)\n";
                            if (min_user.wall_stopped)
                                std::cout << "wall-clock limit reached\n";
                        }
                    }
                }
            }
        }
        if (index_gate_evaluated) {
            std::cout << "Vibrational index gate: negative="
                      << index_gate_negative
                      << " unresolved=" << index_gate_unresolved
                      << " resolution=" << index_gate_resolution
                      << " force_calls=" << index_gate_calls
                      << " pass=" << (index_gate_passed ? "yes" : "no") << "\n";
        }
        if (setup_only) {
            std::cout
                << "setup only (max-iterations 0): band built, not relaxed\n";
        } else {
            std::cout << "Converged: "
                      << (overall_converged
                              ? (neb_model_noise_converged
                                     ? "yes (model-noise floor)"
                                     : "yes")
                              : (index_blocks_claim || index_certificate_refuted
                                     ? "no (index)"
                                 : wall_clock_stopped ? "no (wall-clock limit)"
                                                      : "no"))
                      << (oci.dimer_ran ? "  (dimer-refined)" : "") << "\n";
        }
        if (std::isfinite(result.returned_true_force)) {
            std::cout << "True force (eV/A): " << result.returned_true_force
                      << "\n";
        }
        // The selected force criterion and explicitly requested certificates
        // determine the verdict. Path diagnostics do not alter CI-only
        // stopping.
        const bool discretization_required =
            cli.band_leak_bound || config.band_certificate_force_scale > 0.0;
        const bool discretization_ok =
            !discretization_required ||
            (oci.band_certificate_evaluated && oci.band_certificate_holds);
        std::cout << "Search time: " << elapsed_s << "s\n" << std::flush;
        gpr::optim::EndpointConnectivityReport endpoint_report;
        double irc_seconds = 0.0;
        if (!cli.irc_certificate || wall_clock_stopped || setup_only ||
            !overall_converged) {
            // The walk starts from a converged saddle. An unconverged band
            // has no saddle to certify, and the measured Hessian the walk
            // opens with costs 6N oracle calls.
            if (cli.irc_certificate && !wall_clock_stopped && !setup_only) {
                std::cout << "IRC certificate skipped: the search did not "
                             "converge\n";
            }
            endpoint_report.skipped = true;
            std::cout << gpr::optim::formatEndpointConnectivity(endpoint_report)
                      << "\n";
            std::cout << "IRC time: 0s\n" << std::flush;
        } else {
            const auto irc_start = std::chrono::steady_clock::now();
            std::function<bool()> irc_budget;
            const std::function<bool()>* irc_stop = nullptr;
            if (wall_clock_limit) {
                // Search, post-search certificates, and their oracle calls
                // share the one absolute CLI deadline.
                irc_budget = [wall_clock_limit]() {
                    return wall_clock_limit->reached();
                };
                irc_stop = &irc_budget;
            }
            if (result.path && result.max_energy_image > 0 &&
                result.max_energy_image < result.path->numImages() - 1) {
                const Eigen::VectorXd& saddle =
                    result.path->image(result.max_energy_image).positions;
                const Eigen::VectorXd& end_reactant =
                    result.path->image(0).positions;
                const Eigen::VectorXd& end_product =
                    result.path->image(result.path->numImages() - 1).positions;
                const std::vector<int>& numbers =
                    saddle.size() == 3 * static_cast<Eigen::Index>(
                                             reactant.atomic_numbers.size())
                        ? reactant.atomic_numbers
                        : config.atomic_numbers;
                if (saddle.allFinite() &&
                    end_reactant.size() == saddle.size() &&
                    end_product.size() == saddle.size() &&
                    static_cast<Eigen::Index>(numbers.size()) * 3 ==
                        saddle.size()) {
                    // Rows the search already evaluated. The certificate asks
                    // for the saddle stencil again, and for the deposited
                    // endpoints. Same bits, so the stored oracle answer is the
                    // value a new call would return.
                    std::vector<gpr::optim::KnownOracleRow> known_rows;
                    const auto remember = [&](const Eigen::VectorXd& position,
                                              double energy,
                                              const Eigen::VectorXd& gradient) {
                        if (position.size() != saddle.size() ||
                            gradient.size() != saddle.size() ||
                            !position.allFinite() || !gradient.allFinite() ||
                            !std::isfinite(energy))
                            return;
                        // An unset stencil slot is stored as energy 0 and
                        // a zero gradient. Skipping it recomputes the row.
                        if (energy == 0.0 && (gradient.array() == 0.0).all())
                            return;
                        gpr::optim::KnownOracleRow row;
                        row.position = position;
                        row.energy = energy;
                        row.gradient = gradient;
                        known_rows.push_back(std::move(row));
                    };
                    if (result.force_stop_positions.rows() == saddle.size() &&
                        result.force_stop_gradients.rows() ==
                            result.force_stop_positions.cols() &&
                        result.force_stop_gradients.cols() == saddle.size() &&
                        result.force_stop_energies.size() ==
                            result.force_stop_positions.cols()) {
                        for (Eigen::Index col = 0;
                             col < result.force_stop_positions.cols(); ++col) {
                            remember(result.force_stop_positions.col(col),
                                     result.force_stop_energies(col),
                                     result.force_stop_gradients.row(col)
                                         .transpose());
                        }
                    }
                    for (int image = 0; image < result.path->numImages();
                         ++image) {
                        const auto& bead = result.path->image(image);
                        if (!bead.evaluated) continue;
                        remember(bead.positions, bead.energy, bead.gradient);
                    }
                    // The search may already have accepted a model Hessian in
                    // place of a measured stencil. The certificate uses it for
                    // the initial direction only when the true force agrees
                    // the direction is imaginary; the minima and the bond
                    // graph are still read from the true surface. A complete
                    // measured stencil is already the answer, so the model is
                    // not built.
                    Eigen::MatrixXd model_hessian;
                    const Eigen::MatrixXd* model_hessian_ptr = nullptr;
                    const double hessian_step =
                        gpr::optim::defaultStencilStep();
                    const auto row_held = [&](const Eigen::VectorXd& position) {
                        for (const gpr::optim::KnownOracleRow& row:
                             known_rows) {
                            if (wall_clock_limit && wall_clock_limit->reached())
                                return false;
                            if (row.position.size() != position.size())
                                continue;
                            if (std::memcmp(
                                    row.position.data(), position.data(),
                                    sizeof(double) * static_cast<std::size_t>(
                                                         position.size())) == 0)
                                return true;
                        }
                        return false;
                    };
                    const Eigen::MatrixXd* held_directions =
                        result.force_stop_directions.rows() == saddle.size()
                            ? &result.force_stop_directions
                            : nullptr;
                    const Eigen::MatrixXd saddle_points =
                        gpr::optim::centralDifferencePoints(
                            saddle, hessian_step,
                            gpr::optim::ircStencilDirections(
                                saddle,
                                gpr::optim::massesFromAtomicNumbers(numbers),
                                held_directions, config.vibrational_stencil));
                    bool stencil_held = saddle_points.cols() > 0;
                    for (Eigen::Index j = 0;
                         j < saddle_points.cols() && stencil_held; ++j)
                        stencil_held = row_held(saddle_points.col(j));
                    const bool model_saddle = cli.irc_saddle_hessian == "model";
                    if (model_saddle && !stencil_held && session_owner &&
                        !(wall_clock_limit && wall_clock_limit->reached())) {
                        try {
                            auto apply = session_owner->gp.prepareMeanHessian(
                                saddle.transpose());
                            if (apply) {
                                model_hessian.resize(saddle.size(),
                                                     saddle.size());
                                Eigen::VectorXd column;
                                bool ok = true;
                                for (Eigen::Index j = 0; j < saddle.size();
                                     ++j) {
                                    if ((wall_clock_limit &&
                                         wall_clock_limit->reached()) ||
                                        !apply(Eigen::VectorXd::Unit(
                                                   saddle.size(), j),
                                               column) ||
                                        column.size() != saddle.size() ||
                                        !column.allFinite()) {
                                        ok = false;
                                        break;
                                    }
                                    model_hessian.col(j) = column;
                                }
                                if (ok) model_hessian_ptr = &model_hessian;
                            }
                        } catch (const std::exception&) {
                            model_hessian_ptr = nullptr;
                        }
                    }
                    gpr::optim::RelaxedEndpointCache endpoint_cache;
                    endpoint_report = gpr::optim::reportEndpointConnectivity(
                        saddle, gpr::optim::massesFromAtomicNumbers(numbers),
                        config.conv_tol, end_reactant, end_product, numbers,
                        [&](const Eigen::VectorXd& position) {
                            return oracle(position);
                        },
                        &endpoint_cache, gpr::optim::defaultStencilStep(),
                        irc_stop, &known_rows, model_hessian_ptr,
                        held_directions, config.vibrational_stencil);
                    std::cout << gpr::optim::formatEndpointConnectivity(
                                     endpoint_report)
                              << "\n";
                    if (endpoint_report.unresolved && wall_clock_limit &&
                        wall_clock_limit->reached())
                        std::cout << "wall-clock limit reached\n";
                    if (endpoint_report.measured_index) {
                        std::cout
                            << "[irc] measured saddle hessian: negative="
                            << endpoint_report.index_negative << " unresolved="
                            << endpoint_report.index_unresolved
                            << " calls=" << endpoint_report.index_calls
                            << " first_order="
                            << (endpoint_report.index_first_order ? 1 : 0)
                            << " higher_order="
                            << (endpoint_report.index_higher_order ? 1 : 0)
                            << "\n";
                        std::cout
                            << "Vibrational index gate: negative="
                            << endpoint_report.index_negative << " unresolved="
                            << endpoint_report.index_unresolved
                            << " resolution="
                            << endpoint_report.index_resolution
                            << " force_calls=" << endpoint_report.index_calls
                            << " pass="
                            << (endpoint_report.index_first_order ? "yes"
                                                                  : "no")
                            << "\n";
                    }
                    if (endpoint_report.reported && writer_rank == 0) {
                        const std::string irc_dir = archive_dir.empty()
                                                        ? std::string(".")
                                                        : archive_dir;
                        const std::string irc_path =
                            irc_dir + "/irc_certificate.txt";
                        if (!gpr::optim::writeIrcCertificate(
                                irc_path, endpoint_report, numbers)) {
                            std::cout
                                << "IRC certificate record failed: " << irc_path
                                << "\n";
                        } else {
                            std::cout << "IRC certificate record: " << irc_path
                                      << "\n";
                        }
                    }
                }
            }
            irc_seconds = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - irc_start)
                              .count();
            std::cout << "IRC time: " << irc_seconds << "s\n" << std::flush;
        }
        // A walk that did not converge does not withdraw a saddle the
        // force and index certificates already accepted. A finished walk
        // that is not one of the relaxed endpoints does. A skipped
        // certificate does not either. Neither does an inapplicable
        // test: identical bond graphs leave the balls to decide, and
        // endpoints the labelled distance cannot separate leave the
        // graph to decide. When neither test applies, the saddle stays.
        const bool endpoint_test_applies =
            endpoint_report.graph_applicable || endpoint_report.ball_applicable;
        const bool endpoints_reject =
            !endpoint_report.skipped && endpoint_report.reported &&
            !endpoint_report.unresolved && !endpoint_report.ambiguous &&
            endpoint_test_applies && !endpoint_report.connected;
        const bool otherwise_certified =
            overall_converged && discretization_ok && !endpoints_reject &&
            (!config.band_midpoint_certificate ||
             (oci.band_midpoint_evaluated && oci.band_midpoint_holds)) &&
            (!config.ci_index_certificate || !config.climbing_image ||
             (oci.ci_index_evaluated && oci.ci_index_verified &&
              oci.ci_index_certified)) &&
            (!endpoint_report.measured_index ||
             endpoint_report.index_first_order) &&
            (!cli.irc_certificate ||
             (result.path && result.max_energy_image > 0 &&
              result.max_energy_image < result.path->numImages() - 1)) &&
            !(result.force_stop_certificate_calls > 0 &&
              result.force_stop_positions.cols() > 0 &&
              result.force_stop_refinement_higher_order);
        const bool stencil_measured = result.force_stop_certificate_calls > 0 &&
                                      result.force_stop_positions.cols() > 0;
        const bool force_stop_accept =
            result.force_stop_certified &&
            !result.force_stop_refinement_higher_order;
        const bool force_stop_open = result.force_stop_inconclusive &&
                                     !result.force_stop_refinement_higher_order;
        const auto certificate = gpr::neb::saddleCertificateReport(
            otherwise_certified, stencil_measured, force_stop_accept,
            force_stop_open);
        const bool certified = certificate.certified;
        // Only the writer runs the index and connectivity diagnostics.
        // Add its provider delta once to the communicator-wide count.
        const long post_search_calls =
            pot::oracleEvaluations() - local_search_calls;
        driver_calls += post_search_calls;
        std::cout << "Oracle calls (driver total): " << driver_calls
                  << "  (post_search=" << post_search_calls << ")\n";
        if (tracking_run) {
            // The oracle-call breakdown the summary prints, as metrics the
            // campaign compares across cells: search calls by phase, the
            // validation pass apart, wall time, and the verdicts.
            const double wall = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - t_start)
                                    .count();
            auto& t = *tracking_run;
            t.logMetric("search.oracle_total", oracle_summary.total);
            t.logMetric("driver.oracle_post_search", post_search_calls);
            t.logMetric("driver.oracle_total", driver_calls);
            t.logMetric("search.oracle_to_convergence",
                        oracle_summary.to_convergence);
            t.logMetric("search.oracle_endpoints", oracle_summary.endpoints);
            t.logMetric("search.oracle_initial", oracle_summary.initial);
            t.logMetric("search.oracle_outer", oracle_summary.outer);
            t.logMetric("search.oracle_dimer", oracle_summary.dimer);
            t.logMetric("search.oracle_certificate",
                        oracle_summary.certificate);
            t.logMetric("search.oracle_transition", oracle_summary.transition);
            t.logMetric("search.oracle_validation", oracle_summary.validation);
            t.logMetric("search.hyperparameter_refits",
                        oracle_summary.hyperparameter_refits);
            t.logMetric("search.fixed_theta_refreshes",
                        oracle_summary.fixed_theta_refreshes);
            t.logMetric("search.outer_iterations",
                        oracle_summary.outer_iterations);
            t.logMetric("search.attempts", oracle_summary.attempts);
            t.logMetric("search.wall_seconds", wall);
            t.logMetric("search.converged", overall_converged ? 1.0 : 0.0);
            t.logMetric("search.certified", certified ? 1.0 : 0.0);
            t.logMetric("search.dimer_ran", oci.dimer_ran ? 1.0 : 0.0);
            t.logMetric("search.dimer_converged",
                        oci.dimer_converged ? 1.0 : 0.0);
            t.logMetric("search.barrier_ev", oci.barrier_energy);
            t.logMetric("search.reverse_barrier_ev",
                        result.reverse_barrier_energy);
            t.logMetric("search.max_energy_image", result.max_energy_image);
            t.logMetric("search.ci_index_curvature1", oci.ci_index_curvature1);
            t.logMetric("search.ci_index_curvature2", oci.ci_index_curvature2);
            t.logMetric("search.ci_index_certified",
                        oci.ci_index_certified ? 1.0 : 0.0);
            t.logMetric("search.ci_index_oracle_calls",
                        oci.ci_index_oracle_calls);
            t.setTag("search.converged", overall_converged ? "yes" : "no");
            t.setTag("search.certified", certificate.label);
            t.flush();
        }
        std::cout << "Certified: " << certificate.label;
        if (setup_only) {
            std::cout << "  (setup only; band not relaxed)";
        } else if (!certified &&
                   std::strcmp(certificate.label, "unresolved") != 0) {
            std::cout << "  (";
            if (!overall_converged)
                std::cout << "not converged";
            else if (discretization_required && !oci.band_certificate_evaluated)
                std::cout
                    << "band discretization certificate was not evaluated";
            else if (!discretization_ok)
                std::cout << "band under-resolved at the ridge";
            else if (endpoints_reject)
                std::cout
                    << "endpoint walks are not the reactant and the product";
            else if (config.band_midpoint_certificate &&
                     oci.band_midpoint_evaluated && !oci.band_midpoint_holds)
                std::cout << "a segment midpoint tops the climbing image";
            else if (endpoint_report.measured_index &&
                     !endpoint_report.index_first_order)
                std::cout << "climbing image not index-1";
            else if (stencil_measured &&
                     result.force_stop_refinement_higher_order)
                std::cout << "force-stop stencil is higher order";
            else if (stencil_measured && !result.force_stop_certified &&
                     !result.force_stop_inconclusive)
                std::cout << "force-stop stencil rejected the saddle";
            else if (cli.irc_certificate &&
                     !(result.path && result.max_energy_image > 0 &&
                       result.max_energy_image < result.path->numImages() - 1))
                std::cout << "no interior saddle to certify";
            else
                std::cout << "climbing image not index-1";
            std::cout << ")";
        }
        std::cout << "\n";
    }

    bool gp_state_write_failed = false;
    bool output_write_failed = false;
    if (writer_rank == 0 && session_owner && session_owner->initialised) {
        try {
            const std::string dir =
                gpr::io::outputDirectory(cli.output ? cli.output : "");
            gpr::io::saveTrainedGpState(
                dir + "/gp-state.npz", session_owner->gp,
                session_owner->training_obs, session_owner->atoms_config);
            std::ofstream provenance(dir + "/seed-provenance.txt");
            provenance << "seeded: " << (seeded ? "yes" : "no") << "\n";
            if (seeded) {
                provenance << "seed_file: " << seed_file << "\n";
                provenance << "seed_sha256: " << seed_hash << "\n";
            }
            provenance << "prior_observations: " << prior_observations << "\n";
        } catch (const std::exception& error) {
            gp_state_write_failed = true;
            std::cerr << "could not write gp-state.npz: " << error.what()
                      << '\n';
        }
    }

    // Hand-off for a single-ended search seeded from this band: the final
    // training set (the rows the influence prune kept) as a sub-archive,
    // and the fitted kernel, so the dimer starts from the band's model
    // instead of re-ingesting every archived oracle call and refitting
    // from the profile seed.
#ifdef USE_READCON_DB
    if (writer_rank == 0 && result.force_stop_hand_off &&
        !archive_dir.empty()) {
        try {
            gpr::neb::writeForceStopHandoff(archive_dir, result);
        } catch (const std::exception& error) {
            output_write_failed = true;
            std::cerr << "could not write force-stop handoff: " << error.what()
                      << '\n';
        }
    }
    if (writer_rank == 0 && observation_archive && session_owner &&
        !archive_dir.empty()) {
        try {
            const std::string training_dir = archive_dir + "/training";
            std::filesystem::remove_all(training_dir);
            gpr::neb::ObservationArchive training_archive(
                training_dir, reactant.atomic_numbers, reactant.box);
            const gpr::Observation& obs = session_owner->training_obs;
            std::size_t written = 0;
            for (Eigen::Index i = 0; i < obs.R.rows(); ++i) {
                if (obs.G.rows() <= i) {
                    output_write_failed = true;
                    break;
                }
                const Eigen::VectorXd pos = obs.R.row(i).transpose();
                const Eigen::VectorXd grad = obs.G.row(i).transpose();
                if (grad.size() != pos.size() || !pos.allFinite() ||
                    !grad.allFinite()) {
                    output_write_failed = true;
                    continue;
                }
                if (!((obs.E.cols() > i && obs.E.rows() > 0) ||
                      obs.E.rows() > i)) {
                    output_write_failed = true;
                    continue;
                }
                const double energy = obs.E.cols() > i && obs.E.rows() > 0
                                          ? obs.E(0, i)
                                          : obs.E(i, 0);
                if (!std::isfinite(energy)) {
                    output_write_failed = true;
                    continue;
                }
                if (training_archive.append(pos, energy, grad)) ++written;
            }
            std::ofstream kernel(archive_dir + "/kernel.txt");
            gpr::io::writeSeedKernel(kernel, session_owner->gp,
                                     session_owner->atoms_config);
            std::cout << "Training set written to: " << training_dir << " ("
                      << written << " of " << obs.R.rows()
                      << " rows), kernel to " << archive_dir << "/kernel.txt\n";
        } catch (const std::exception& e) {
            output_write_failed = true;
            std::cerr << "training hand-off skipped: " << e.what() << "\n";
        }
    }
#endif /* USE_READCON_DB */

    // HDF5 single-writer: only rank 0 performs the filesystem side effect.
    // Other MPI ranks wait below before finalizing MPI.
#ifdef WITH_HDF5
    if (writer_rank == 0) {
        const bool h5_path = cli.output != nullptr && cli.output[0] != '\0';
        try {
            if (cli.full_h5) {
                if (!h5_path) {
                    std::cerr << "full h5 requested without an output path\n";
                    output_write_failed = true;
                } else {
                    FullAtomLayout layout;
                    layout.atomic_numbers = full_atomic_numbers;
                    layout.positions = full_reactant_positions;
                    layout.moving_index = moving_file_index;
                    layout.box = reactant.box;
                    layout.has_cell = reactant.has_cell;
                    writeFullBandH5(
                        cli.output, result, oracle_summary,
                        session_owner ? &session_owner->training_obs : nullptr,
                        layout);
                    std::cout << "Band written to: " << cli.output
                              << " (full, neb-band/1)\n";
                }
            } else if (!result.band_trace.empty()) {
                if (!h5_path) {
                    std::cerr << "GP trace requested without an output path\n";
                    output_write_failed = true;
                } else {
                    writeGpTraceH5(cli.output, result);
                    std::cout << "GP trace written to: " << cli.output << " ("
                              << result.band_trace.size()
                              << " outer records)\n";
                }
            } else {
                // Nothing to write: the band is in the readcon output.
                std::cout
                    << "No HDF5 output: --gp-trace true writes the GP trace "
                       "to "
                    << (cli.output != nullptr ? cli.output : "")
                    << ", --full-h5 true the whole band\n";
            }
        } catch (const std::exception& error) {
            output_write_failed = true;
            std::cerr << "could not write HDF5 output: " << error.what()
                      << '\n';
        }
    }
#else
    (void)cli.output;
    if (writer_rank == 0) std::cout << "(WITH_HDF5 not set; no .h5 output)\n";
#endif
    if (writer_rank == 0 && cli.con_output != nullptr) {
        try {
            if (!image_ids) {
                output_write_failed = true;
                std::cerr
                    << "could not write con path: image ids are missing\n";
            } else {
                if (result.path) ensure_image_ids(result.path->numImages());
                writePathCon(cli.con_output, result, cli.reactant_file,
                             *image_ids, moving_file_index,
                             bandSummaryJson(result, oracle_summary));
                std::cout << "Con path written to: " << cli.con_output << "\n";
            }
        } catch (const std::exception& error) {
            output_write_failed = true;
            std::cerr << "could not write con path: " << error.what() << '\n';
        }
    }
    if (writer_rank == 0 && cli.trace_con_output != nullptr) {
        try {
            writeTraceCon(cli.trace_con_output, result, cli.reactant_file,
                          moving_file_index);
            std::cout << "Band-trace con written to: " << cli.trace_con_output
                      << " (" << result.band_trace.size()
                      << " outer records)\n";
        } catch (const std::exception& error) {
            output_write_failed = true;
            std::cerr << "could not write band-trace con: " << error.what()
                      << '\n';
        }
    }
    if (!record.write(driver_calls)) output_write_failed = true;
#ifdef GPR_LINALG_SCALAPACK
    // Every rank retains its process group until the output writer finishes.
    if (mpi_active) MPI_Barrier(MPI_COMM_WORLD);
    if (mpi_active) {
        int io_failed =
            (writer_rank == 0 && (gp_state_write_failed || output_write_failed))
                ? 1
                : 0;
        MPI_Bcast(&io_failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (io_failed != 0) {
            gp_state_write_failed = true;
            output_write_failed = true;
        }
    }
#endif

    (void)oracle_calls;

    if (tracking_run) {
        if (cli.output) tracking_run->logArtifact(cli.output);
        tracking_run->finish(gpr::track::MlflowRun::Status::Finished);
        gpr::track::setActiveRun(nullptr);
    }
    if (writer_rank == 0 && !cli.no_cite) {
        if (!setup_only && config.climbing_image) {
            gpr::cite::please_cite(gpr::cite::CiteKey::CiNeb);
        }
        if (!setup_only && config.use_adaptive_prune) {
            gpr::cite::please_cite(gpr::cite::CiteKey::GprPruning);
        }
        gpr::cite::emit_citations(std::cerr, {}, cli.no_cite);
    }
    // The search and its communicators leave scope before MpiLifetime
    // finalizes the owned world. Normal process shutdown also releases
    // oracle resources and flushes profiler buffers registered at exit.
    const int status =
        (overall_converged || setup_only) && oracle_stencil_ok ? 0 : 2;
    if ((gp_state_write_failed || output_write_failed) && status == 0) return 1;
    return status;
}

int driverMain(int argc, char** argv)
{
    // An exception that escapes the driver ends the run with its message
    // and exit status 1, not std::terminate's abort and core dump.
    try {
        return runGprn(argc, argv);
    } catch (const std::exception& error) {
        return gpr::reportFatal("gprn", error.what());
    } catch (...) {
        return gpr::reportFatal("gprn", "unknown exception");
    }
}

}  // namespace gprn::driver
