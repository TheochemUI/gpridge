// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "GPNEB.h"

#include "IDPP.h"
#include "TrustGuard.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>

#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/TrustRadius.h"
#include "structures/Structures.h"

namespace gpr {
namespace neb {

namespace {

// Helper: evaluate a set of images in parallel across MPI ranks to avoid
// rank replication. Returns a vector of results (E, G) for all requested
// images on all ranks.
struct EvalResult {
    double energy;
    Eigen::VectorXd gradient;
};

std::vector<EvalResult> parallelEvaluate(
    const std::vector<Eigen::VectorXd>& points, NEBOracle& oracle)
{
    const int n_pts = static_cast<int>(points.size());
    std::vector<EvalResult> results(n_pts);
    if (n_pts == 0) return results;

    int rank = 0, nprocs = 1;
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    }
#endif

    const int D = static_cast<int>(points[0].size());

    // 1. Local evaluations
    for (int i = 0; i < n_pts; ++i) {
        if (i % nprocs == rank) {
            auto [e, g] = oracle(points[i]);
            results[i].energy = e;
            results[i].gradient = g;
        } else {
            results[i].energy = 0.0;
            results[i].gradient = Eigen::VectorXd::Zero(D);
        }
    }

#ifdef GPR_HAVE_MPI
    if (mpi_up && nprocs > 1) {
        // 2. Synchronize energies
        std::vector<double> energies(n_pts);
        for (int i = 0; i < n_pts; ++i)
            energies[i] = results[i].energy;
        std::vector<double> all_energies(n_pts);
        MPI_Allreduce(energies.data(), all_energies.data(), n_pts, MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);
        for (int i = 0; i < n_pts; ++i)
            results[i].energy = all_energies[i];

        // 3. Synchronize gradients
        Eigen::VectorXd grads = Eigen::VectorXd::Zero(n_pts * D);
        for (int i = 0; i < n_pts; ++i) {
            grads.segment(i * D, D) = results[i].gradient;
        }
        Eigen::VectorXd all_grads = Eigen::VectorXd::Zero(n_pts * D);
        MPI_Allreduce(grads.data(), all_grads.data(), n_pts * D, MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);
        for (int i = 0; i < n_pts; ++i) {
            results[i].gradient = all_grads.segment(i * D, D);
        }
    }
#endif
    return results;
}

// Append one (positions, energy, gradient) triple to a growing
// Observation. Each row of obs.R holds positions for one image; obs.E
// is shaped (n_obs, 1) and obs.G is shaped (n_obs, D). Layout matches
// AtomicDimer's all_obs accumulation pattern (gpr::field::appendRows).
void appendObservation(gpr::Observation& obs, const Eigen::VectorXd& positions,
                       double energy, const Eigen::VectorXd& gradient)
{
    const Eigen::Index D = positions.size();
    const Eigen::Index n0 = obs.R.rows();
    if (n0 == 0) {
        obs.R.resize(1, D);
        obs.E.resize(1, 1);
        obs.G.resize(1, D);
    } else {
        // Append one row in place. Mirror of gpr::field::appendRows
        // semantics for the (R, E, G) triple; row-major storage keeps
        // the existing rows contiguous after the resize.
        obs.R.conservativeResize(n0 + 1, D);
        obs.E.conservativeResize(n0 + 1, 1);
        obs.G.conservativeResize(n0 + 1, D);
    }
    const Eigen::Index k = obs.R.rows() - 1;
    for (Eigen::Index j = 0; j < D; ++j)
        obs.R(k, j) = positions(j);
    obs.E(k, 0) = energy;
    for (Eigen::Index j = 0; j < D; ++j)
        obs.G(k, j) = gradient(j);
}

// Drop high-force training points so the active-learning loop does not
// poison the GP fit with crashed geometries. Mirror of
// AtomicDimer.cpp::pruneObservedData: once the training set exceeds
// start_prune_at, attempt to drop up to nprune_vals points whose max
// gradient component exceeds prune_threshold, picking the worst first.
// The threshold halves (geometrically) each time the set doubles past
// start_prune_at, so the prune gets tighter as the active set grows.
// Mutates training_obs in place.
void pruneTrainingObservations(gpr::Observation& training_obs,
                               const gpr::neb::GPNEBConfig& config,
                               int& start_prune_at, double& prune_threshold)
{
    if (!config.use_prune) return;
    const Eigen::Index n = training_obs.E.size();
    if (n <= start_prune_at) return;

    if (n > start_prune_at * 2) {
        prune_threshold /= 10.0;
        start_prune_at *= 2;
    }

    // Compute per-row max |gradient|, find the largest, drop if above
    // threshold. Repeat up to nprune_vals times (typically 1 per call).
    for (int k = 0; k < config.nprune_vals; ++k) {
        const Eigen::Index sz = training_obs.E.size();
        if (sz <= 1) break;
        Eigen::Index worst_row = -1;
        double worst_val = prune_threshold;
        for (Eigen::Index r = 0; r < sz - 1; ++r) {
            const double v = training_obs.G.row(r).cwiseAbs().maxCoeff();
            if (v > worst_val) {
                worst_val = v;
                worst_row = r;
            }
        }
        if (worst_row < 0) break;  // nothing exceeds threshold

        // Remove worst_row from E ((n,1) matrix), R + G ((n,D) matrices).
        // obs.R/E/G are gpr::Coord/FieldMatrixd (RowMajor); use the same
        // type for the temporaries so assignment is a memcpy not a
        // storage-order conversion.
        const Eigen::Index new_sz = sz - 1;
        gpr::FieldMatrixd new_E(new_sz, 1);
        gpr::FieldMatrixd new_R(new_sz, training_obs.R.cols());
        gpr::FieldMatrixd new_G(new_sz, training_obs.G.cols());
        Eigen::Index w = 0;
        for (Eigen::Index r = 0; r < sz; ++r) {
            if (r == worst_row) continue;
            new_E(w, 0) = training_obs.E(r, 0);
            new_R.row(w) = training_obs.R.row(r);
            new_G.row(w) = training_obs.G.row(r);
            ++w;
        }
        training_obs.E = new_E;
        training_obs.R = new_R;
        training_obs.G = new_G;
    }
}

// Wire the layered-chain knobs from a GPNEBConfig onto a constructed
// GaussianProcessRegression. Mirrors main.cpp's applyHyperparameterMode +
// the uncertainty-mode dispatch in main() lines 387-441 exactly so the
// gprn binary exposes the same layered semantics as gprd.
void applyConfigToGP(const GPNEBConfig& config,
                     gpr::GaussianProcessRegression& gp)
{
    gp.setHyperparameterOptimizationMode(config.hyperparameter_mode);
    gp.setUncertaintyMode(config.uncertainty_mode);
    if (config.uncertainty_mode == gpr::UncertaintyMode::LAPLACE_SLICE) {
        gp.setUsePsisLaplace(config.use_psis_laplace);
        gp.setUsePsisDeterministicGrid(config.use_psis_deterministic);
        gp.setUseDeltaMethod(config.use_delta_method);
        gp.setRFFFeaturesRequested(config.rff_features);
    }
}

// QuickMin inner step (Sheppard, Terrell, Henkelman 2008; standard
// optimizer for NEB inner loops in eOn / VTST / ASE). Per image:
//
//   F . v > 0  ->  v <- (F . v / |F|^2) * F + dt * F   (keep aligned
//                  component, accelerate)
//   F . v <= 0 ->  v <- dt * F                          (zero out
//                  velocity, restart from rest)
//   x <- x + dt * v   (clipped at max_step)
//
// Per-image velocities are caller-managed so a GP surrogate update can
// reset invalid momentum with one `velocities[i].setZero()` call. The
// QuickMin step damps narrow-valley oscillations while preserving the
// max_step displacement bound.
void applyQuickMinStep(NEBPath& path, std::vector<Eigen::VectorXd>& velocities,
                       double dt, double max_step)
{
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const Eigen::VectorXd& F = path.nebForce(i);
        const double F_norm_sq = F.squaredNorm();
        if (F_norm_sq < 1e-20) {
            velocities[i].setZero();
            continue;
        }
        const double F_dot_v = F.dot(velocities[i]);
        if (F_dot_v > 0.0) {
            velocities[i] = (F_dot_v / F_norm_sq) * F + dt * F;
        } else {
            velocities[i] = dt * F;
        }
        Eigen::VectorXd step = dt * velocities[i];
        const double sn = step.norm();
        if (sn > max_step) {
            // Clip the actual displacement and scale velocity by the
            // same factor so max_step bounds the realized update and the
            // momentum state.
            const double scale = max_step / sn;
            step *= scale;
            velocities[i] *= scale;
        }
        path.image(i).positions += step;
    }
}

// Pick the oracle-eval target. With a calibrated variance estimator
// (LAPLACE / LAPLACE_SLICE / EB / SVGD with non-MAP variance) probe
// each intermediate image's GP-relaxed position. Phase-aware
// (Acq. 2 strategy):
//   * Phase 1 (max chain variance > unc_convergence): pick the
//     image with highest GP posterior variance. Each oracle call
//     reduces variance across the chain.
//   * Phase 2 (max chain variance <= unc_convergence): pick the
//     current max-energy image. The oracle's job in this phase
//     is to drive the force at that single image (which is
//     climbing) below conv_tol. Each oracle on the climbed
//     image refines the saddle estimate; max NEB force at that
//     image lowers monotonically.
// Returns the chosen image index in [1, n-2] and writes the max
// chain variance back through `max_var_out`.
[[maybe_unused]] int pickWorstImage(NEBPath& path, const GPNEBConfig& config,
                                    gpr::GaussianProcessRegression& gp,
                                    double& max_var_out)
{
    const int n_im = path.numImages();
    const bool use_variance =
        (config.uncertainty_mode != gpr::UncertaintyMode::MAP);

    double max_var = 0.0;
    int max_var_idx = 1;
    if (use_variance) {
        for (int i = 1; i < n_im - 1; ++i) {
            gpr::Observation probe;
            probe.R.resize(1, path.image(i).positions.size());
            for (Eigen::Index j = 0; j < path.image(i).positions.size();
                 ++j) {
                probe.R(0, j) = path.image(i).positions(j);
            }
            gp.calculateVarianceDispatched(probe);
            const double v =
                (probe.E.size() > 0) ? std::abs(probe.E(0, 0)) : 0.0;
            if (std::isfinite(v) && v > max_var) {
                max_var = v;
                max_var_idx = i;
            }
        }
    }
    max_var_out = max_var;

    const bool unc_phase = !use_variance || max_var > config.unc_convergence;
    if (unc_phase) {
        // Explore: oracle the image with highest posterior
        // variance. Fall back to max NEB-force if no variance
        // estimator (MAP mode) -- the chain max-force image is the
        // best proxy for "least relaxed".
        if (use_variance) return max_var_idx;
        int best = 1;
        double best_score = -std::numeric_limits<double>::infinity();
        for (int i = 1; i < n_im - 1; ++i) {
            const double f = path.nebForce(i).norm();
            if (f > best_score) {
                best_score = f;
                best = i;
            }
        }
        return best;
    }
    // Exploit: oracle the highest-energy image (climbing target).
    int best = 1;
    double best_E = -std::numeric_limits<double>::infinity();
    for (int i = 1; i < n_im - 1; ++i) {
        const double E = path.image(i).energy;
        if (E > best_E) {
            best_E = E;
            best = i;
        }
    }
    return best;
}

bool isGpOieMode(NEBMode mode)
{
    return mode == NEBMode::GP_AIE || mode == NEBMode::GP_OIE;
}

double gpOieTrustThreshold(const GPNEBConfig& config, int n_training,
                           int n_atoms)
{
    if (config.trust_metric == DistanceMetricType::MAX_1D_LOG) {
        return std::abs(std::log(config.trust_ratio_at_limit));
    }
    if (!config.use_adaptive_trust) return config.trust_radius;

    const double half_life =
        std::max(1.0, static_cast<double>(config.trust_half_life));
    const double n = std::max(0, n_training);
    const double adaptive =
        config.trust_t_min +
        config.trust_delta_explore *
            (1.0 - std::exp(-std::log(2.0) * n / half_life));
    const double physical_limit =
        std::max(config.trust_adaptive_floor,
                 config.trust_adaptive_A /
                     std::sqrt(std::max(1.0, static_cast<double>(n_atoms))));
    return std::min(adaptive, physical_limit);
}

}  // namespace

GPNEBResult gpNEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                  const Eigen::VectorXd& final_state, int n_images,
                  const GPNEBConfig& config,
                  ActiveLearningSession* session)
{
    GPNEBResult result;

    // Initialize path
    std::unique_ptr<NEBPath> path_ptr;
    if (config.has_initial_path) {
        path_ptr = std::make_unique<NEBPath>(config.initial_path,
                                             config.spring_constant);
        path_ptr->setSpringBounds(config.spring_constant,
                                  config.spring_constant_min);
    } else {
        path_ptr = std::make_unique<NEBPath>(initial, final_state, n_images,
                                             config.spring_constant);
        path_ptr->setSpringBounds(config.spring_constant,
                                  config.spring_constant_min);
    }
    NEBPath& path = *path_ptr;
    if (!config.has_initial_path && config.use_idpp && config.n_atoms > 0) {
        if (config.use_sidpp) {
            path.initializeSIDPP(config.n_atoms, config.sidpp_alpha);
        } else {
            path.initializeIDPP(config.n_atoms, false);
        }
    }
    path.setGeometricSpring(config.use_geometric_spring);

    result.oracle_calls = 0;
    std::mt19937 rng(config.seed);
    bool ci_active = false;
    int ci_image_idx = -1;  // latched at Phase 1->2 transition

    // Evaluate endpoints (always needed) - parallelized to avoid replication
    {
        std::vector<Eigen::VectorXd> endpoints = {initial, final_state};
        auto res = parallelEvaluate(endpoints, oracle);

        path.image(0).energy = res[0].energy;
        path.image(0).gradient = res[0].gradient;
        path.image(0).evaluated = true;

        path.image(path.numImages() - 1).energy = res[1].energy;
        path.image(path.numImages() - 1).gradient = res[1].gradient;
        path.image(path.numImages() - 1).evaluated = true;

        // Oracle calls are distributed; we increment by the number of points
        // evaluated across all ranks.
        result.oracle_calls += 2;
        result.oracle_calls_endpoints += 2;
    }

    const bool uses_one_image_eval =
        config.mode == NEBMode::OIE || isGpOieMode(config.mode);

    if (!uses_one_image_eval) {
        std::vector<Eigen::VectorXd> intermediates;
        for (int i = 1; i < path.numImages() - 1; ++i) {
            intermediates.push_back(path.image(i).positions);
        }
        auto res = parallelEvaluate(intermediates, oracle);
        for (int i = 0; i < static_cast<int>(intermediates.size()); ++i) {
            path.image(i + 1).energy = res[i].energy;
            path.image(i + 1).gradient = res[i].gradient;
            path.image(i + 1).evaluated = true;
        }
        result.oracle_calls += static_cast<int>(intermediates.size());
        result.oracle_calls_initial +=
            static_cast<int>(intermediates.size());
    }

    // Compute initial NEB forces
    path.computeNEBForces();

    // ------------------------------------------------------------------
    // GP-OIE branch: GP inner relaxation with one oracle acquisition.
    //
    // Outer iter:
    //   1. Build a GP with no across-iteration cache state; apply
    //      layered-chain knobs;
    //      train on accumulated obs.
    //   2. Inner GP-relaxation loop: predict (E, G) at each
    //      intermediate image's current position from the GP, recompute
    //      NEB forces, take a clipped steepest-descent step. Break on
    //      max_inner_iter_gp or when max GP NEB force < inner_conv_tol.
    //   3. Pick the worst image (max variance with non-MAP modes, max
    //      GP force otherwise), oracle-eval it, append to the training
    //      set, then check the oracle-force convergence condition.
    //
    // Callers without gp_setup use the acquisition branch below.
    // ------------------------------------------------------------------
    if (isGpOieMode(config.mode) && config.gp_setup) {
        // Routing: if the caller supplied an ActiveLearningSession,
        // use its gp / training_obs / atoms_config (shared across NEB
        // + Dimer phases). Otherwise allocate local stack copies and
        // keep today's behaviour.
        gpr::InputParameters parameters;
        gpr::AtomsConfiguration local_atoms_config;
        gpr::AtomsConfiguration& atoms_config =
            session ? session->atoms_config : local_atoms_config;

        gpr::GaussianProcessRegression local_gp;
        gpr::GaussianProcessRegression& gp = session ? session->gp : local_gp;

        gpr::Observation local_training_obs;
        gpr::Observation& training_obs =
            session ? session->training_obs : local_training_obs;

        if (session) {
            // Session owns gp_setup; ensure it has run once. If the
            // caller's session.gp_setup is empty, fall back to the
            // config's gp_setup so a freshly-constructed session can
            // still bootstrap.
            if (!session->gp_setup) session->gp_setup = config.gp_setup;
            session->initialise();
            applyConfigToGP(config, gp);
            // Allocate per-image local GPs aligned with the NEB chain
            // length. The session bookkeeping is idempotent across
            // calls -- only the first hit allocates -- so callers that
            // re-enter ~gpNEB~ on the same path size hit the no-op
            // branch.
            session->initializePerImage(path.numImages());
            for (auto& g: session->image_gps) {
                if (g) applyConfigToGP(config, *g);
            }
        } else {
            config.gp_setup(parameters, local_atoms_config);
            gp.initialize(parameters, atoms_config);
            applyConfigToGP(config, gp);
            local_training_obs.clear();
        }

        // Inner-loop predict + variance probes route through the
        // GLOBAL GP. The per-image GPs in ~session~ are scoped to
        // OCINEB dimer attachment (the legitimate value of per-image
        // surrogates: the dimer's burst stays inside one image's
        // local set and doesn't contaminate the global theta). Using
        // per-image GPs at the picker / inner-relax level inflated the
        // variance signal (hierarchical prior on per-image theta adds
        // hyperparameter-uncertainty spread even at well-sampled
        // points), kept Phase 1 chasing noise, and blew oracle counts
        // past the 50-call baker_02_hcch baseline. Keep the global
        // GP as the chain's single predictive model; route through
        // the session only to make sure the ScalapackState singleton
        // holds the global L before any ~gp.calculate*~ call (no-op
        // when active_singleton_owner is already -1).
        // Partial-pooling predict/variance: combine the global GP
        // posterior (fit on the full training set) with the image i's
        // local GP posterior (fit on its K-nearest-EMD training
        // subset) using precision-weighted Bayesian mixing. No tuning
        // knob: sparse local data -> high local variance -> the
        // global posterior dominates the pool. Rich local data ->
        // low local variance -> local dominates. Reduces to the
        // global GP when no per-image GP exists for i, and to the
        // local GP when global variance is huge (degenerate cold
        // start). Energy and gradient pool with the same scalar
        // precision weights.
        auto useLocal = [&](int i) {
            return session && i >= 0 &&
                   i < static_cast<int>(session->image_gps.size()) &&
                   session->image_gps[i] &&
                   static_cast<int>(session->image_training_obs[i].E.rows())
                       >= session->min_per_image_n_train;
        };

        auto predictAt = [&](int i, gpr::Observation& pt) {
            if (!session || !useLocal(i)) {
                if (session) session->ensureSingletonForGlobal();
                gp.calculatePotentialDispatched(pt);
                return;
            }
            // Global potential + variance.
            gpr::Observation pg = pt;
            session->ensureSingletonForGlobal();
            gp.calculatePotentialDispatched(pg);
            gpr::Observation vg = pt;
            gp.calculateVarianceDispatched(vg);
            // Local potential + variance.
            gpr::Observation pl = pt;
            session->ensureSingletonForImage(i);
            session->image_gps[i]->calculatePotentialDispatched(pl);
            gpr::Observation vl = pt;
            session->image_gps[i]->calculateVarianceDispatched(vl);

            const double sg2 = (vg.E.size() > 0 && std::isfinite(vg.E(0, 0)))
                                   ? std::max(std::abs(vg.E(0, 0)), 1e-12)
                                   : std::numeric_limits<double>::infinity();
            const double sl2 = (vl.E.size() > 0 && std::isfinite(vl.E(0, 0)))
                                   ? std::max(std::abs(vl.E(0, 0)), 1e-12)
                                   : std::numeric_limits<double>::infinity();
            const double wg = 1.0 / sg2;
            const double wl = 1.0 / sl2;
            const double wsum = wg + wl;
            if (!(wsum > 0.0) || !std::isfinite(wsum)) {
                pt = pg;
                return;
            }
            pt.E.resize(1, 1);
            pt.E(0, 0) = (wg * pg.E(0, 0) + wl * pl.E(0, 0)) / wsum;
            if (pg.G.size() > 0 && pl.G.size() > 0 &&
                pg.G.cols() == pl.G.cols()) {
                pt.G.resize(1, pg.G.cols());
                for (Eigen::Index j = 0; j < pg.G.cols(); ++j) {
                    pt.G(0, j) =
                        (wg * pg.G(0, j) + wl * pl.G(0, j)) / wsum;
                }
            } else if (pg.G.size() > 0) {
                pt.G = pg.G;
            }
        };
        auto varianceAt = [&](int i, gpr::Observation& pt) {
            if (!session || !useLocal(i)) {
                if (session) session->ensureSingletonForGlobal();
                gp.calculateVarianceDispatched(pt);
                return;
            }
            gpr::Observation vg = pt;
            session->ensureSingletonForGlobal();
            gp.calculateVarianceDispatched(vg);
            gpr::Observation vl = pt;
            session->ensureSingletonForImage(i);
            session->image_gps[i]->calculateVarianceDispatched(vl);
            // Pooled variance under precision-weighted mixing:
            // 1/sigma_pooled^2 = 1/sigma_g^2 + 1/sigma_l^2.
            const double sg2 = (vg.E.size() > 0 && std::isfinite(vg.E(0, 0)))
                                   ? std::max(std::abs(vg.E(0, 0)), 1e-12)
                                   : std::numeric_limits<double>::infinity();
            const double sl2 = (vl.E.size() > 0 && std::isfinite(vl.E(0, 0)))
                                   ? std::max(std::abs(vl.E(0, 0)), 1e-12)
                                   : std::numeric_limits<double>::infinity();
            const double inv_sum = 1.0 / sg2 + 1.0 / sl2;
            pt.E.resize(1, 1);
            pt.E(0, 0) = (inv_sum > 0.0 && std::isfinite(inv_sum))
                             ? 1.0 / inv_sum
                             : sg2;
        };

        // Initial training set: include the just-evaluated endpoints
        // (and any pre-existing intermediates marked evaluated).
        // With a session that already carries observations from a
        // previous phase, skip if those positions are already in the
        // training set. Simplest correct check: if training_obs is
        // already non-empty, leave it; the outer loop will add new
        // oracle observations as they come in. Cold-start sessions
        // (empty training_obs) get seeded here.
        if (training_obs.R.rows() == 0) {
            for (int i = 0; i < path.numImages(); ++i) {
                if (path.image(i).evaluated) {
                    // Seed both the global ~training_obs~ and the
                    // image's local set so each per-image GP starts
                    // with the observation at its own position.
                    if (session) {
                        session->appendObservation(i, path.image(i).positions,
                                                   path.image(i).energy,
                                                   path.image(i).gradient);
                    } else {
                        appendObservation(training_obs,
                                          path.image(i).positions,
                                          path.image(i).energy,
                                          path.image(i).gradient);
                    }
                }
            }
        }

        // Initial training fit: cold start re-derives hyperparam
        // seeds from data statistics. With a session that already
        // has fitted hyperparams from a previous phase, warm-start
        // instead.
        const bool cold_start = (training_obs.R.rows() <= path.numImages());
        gp.setHyperparameters(training_obs, atoms_config, cold_start,
                              cold_start, cold_start);
        gp.optimize(training_obs);

        // Prune state mirrors AtomicDimer's; tightens as the training
        // set grows past start_prune_at_state (doubles each tightening).
        int start_prune_at_state = config.start_prune_at;
        double prune_threshold_state = config.prune_threshold;

        // Per-image QuickMin velocity buffer. Reset to zero at the start
        // of every outer iter because each surrogate has its own fixed
        // point and momentum state. Allocated once outside the outer loop
        // to avoid per-iter heap traffic.
        std::vector<Eigen::VectorXd> velocities(path.numImages());
        for (auto& v: velocities) {
            v = Eigen::VectorXd::Zero(initial.size());
        }
        const double quickmin_dt = 0.02;
        const double quickmin_max_step = 0.04;

        TrustRadius trust;
        trust.setAtomsConfiguration(atoms_config);
        trust.setDistanceMetric(config.trust_metric);

        // Index of the image the convergence gate last oracled. When
        // the run converges this is the saddle (in Phase 2 it is the
        // latched climbing image), and path.image(converged_worst_idx)
        // already carries that image's TRUE oracle energy + gradient
        // from the gate evaluation -- no separate validation pass is
        // needed to get a true-PES barrier.
        int converged_worst_idx = -1;

        for (int outer = 0; outer < config.max_outer_iter; ++outer) {
            for (auto& v: velocities)
                v.setZero();
            trust.setTrainingData(training_obs.R);
            const double trust_threshold = gpOieTrustThreshold(
                config, static_cast<int>(training_obs.R.rows()),
                config.n_atoms);

            // ---- Inner GP relaxation ------------------------------------
            // Relaxes every intermediate image on the GP mean surface
            // until the max GP NEB-force across the path drops below
            // inner_conv_tol or the inner cap is hit. Reaching the tol
            // means the path is a GP fixed point at this iteration.
            // Optimizer: QuickMin (per-image velocity, projected onto
            // force direction every step, zeroed when force-velocity
            // dot becomes negative). Pure clipped-SD never converges
            // here within the 50-iter cap because the GP surface has
            // narrow valleys around the saddle.
            int inner;
            int trust_stop_idx = -1;
            double max_inner = std::numeric_limits<double>::infinity();
            for (inner = 0; inner < config.max_inner_iter_gp; ++inner) {
                bool gp_failed = false;
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    gpr::Observation single_pt;
                    single_pt.R.resize(1, path.image(i).positions.size());
                    for (Eigen::Index j = 0; j < path.image(i).positions.size();
                         ++j) {
                        single_pt.R(0, j) = path.image(i).positions(j);
                    }
                    predictAt(i, single_pt);
                    if (single_pt.E.size() == 0 ||
                        !std::isfinite(single_pt.E(0, 0))) {
                        // GP returned a NaN (e.g. Cholesky failure on
                        // first-iter cold start). Bail out of inner;
                        // outer loop will oracle-eval and retrain.
                        gp_failed = true;
                        break;
                    }
                    path.image(i).energy = single_pt.E(0, 0);
                    path.image(i).gradient = single_pt.G.row(0).transpose();
                }
                if (gp_failed) {
                    inner = config.max_inner_iter_gp;
                    break;
                }
                path.computeNEBForces();
                max_inner = 0.0;
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    max_inner = std::max(max_inner, path.nebForce(i).norm());
                }
                if (max_inner < config.inner_conv_tol) {
                    break;
                }
                std::vector<Eigen::VectorXd> pre_step_positions(
                    path.numImages());
                for (int i = 0; i < path.numImages(); ++i) {
                    pre_step_positions[i] = path.image(i).positions;
                }
                applyQuickMinStep(path, velocities, quickmin_dt,
                                  quickmin_max_step);
                trust_stop_idx = rejectUntrustedStep(path, pre_step_positions,
                                                     trust, trust_threshold);
                if (trust_stop_idx > 0) break;

                // Uncertainty-based inner abort gate. ACTIVE in
                // Phase 1 only: the explore picker may chase
                // variance into unphysical regions, this gate
                // aborts when any image's variance crosses
                // unc_inner_abort. DISABLED in Phase 2 because the
                // climbed CI image is naturally in a high-variance
                // region (the saddle ridge is where the GP is
                // least certain) and aborting there leaves the
                // chain frozen; the conservative max_inner_iter_gp
                // cap (20 steps * 0.04 max step = 0.8 A) bounds
                // the per-outer drift.
                if (!ci_active && config.unc_inner_abort > 0.0) {
                    double max_var = 0.0;
                    int max_var_idx = -1;
                    for (int i = 1; i < path.numImages() - 1; ++i) {
                        gpr::Observation probe;
                        probe.R.resize(1, path.image(i).positions.size());
                        for (Eigen::Index j = 0;
                             j < path.image(i).positions.size(); ++j) {
                            probe.R(0, j) = path.image(i).positions(j);
                        }
                        varianceAt(i, probe);
                        const double v =
                            (probe.E.size() > 0)
                                ? std::abs(probe.E(0, 0))
                                : 0.0;
                        if (std::isfinite(v) && v > max_var) {
                            max_var = v;
                            max_var_idx = i;
                        }
                    }
                    if (max_var_idx > 0 &&
                        max_var > config.unc_inner_abort) {
                        trust_stop_idx = max_var_idx;
                        break;
                    }
                }
            }

            // ---- Pick worst image, oracle-eval, retrain -----------------
            //
            // Compute per-image GP posterior variance, then derive
            // triplet-aggregated variance for the acquisition:
            //   var_triplet(i) = var(i-1) + var(i) + var(i+1)
            //   (endpoints contribute 0 since they are evaluated)
            // The Phase-1 picker chooses argmax var_triplet, which
            // sends the oracle to the image whose neighbourhood is
            // most uncertain rather than the single most-uncertain
            // point. Reduces "lonely spike" oracle waste: a tall
            // single-point variance with low-variance neighbours
            // is usually a numerical artefact; a triplet-wide
            // variance plateau is a genuine GP weakness.
            // max_chain_var (= max single-point variance) is still
            // used as the Phase-1/2 transition signal and unc-
            // convergence gate -- those criteria are about absolute
            // confidence, not relative.
            // SKIPPED in Phase 2: picker is latched on ci_image_idx,
            // transition fired, and the per-iter variance probe is
            // O(n_images * n_train) Cholesky work that would
            // dominate wall time for no algorithmic effect.
            double max_chain_var = 0.0;
            int max_var_idx = 1;
            const bool use_variance =
                (config.uncertainty_mode != gpr::UncertaintyMode::MAP);
            // Variance probe runs in BOTH phases now. Phase 1 still
            // drives the worst-image picker by triplet variance below;
            // Phase 2 needs the signal too because the MMF gate fires
            // when ~max_chain_var < unc_convergence~ (chain is
            // confident -> no informative passive samples available
            // -> only the dimer can move sample locations off the
            // GP-min trap). Without this probe in Phase 2 the gate
            // reduces to ~true~ degenerately and OCINEB has no
            // information-gain criterion to engage on.
            if (use_variance) {
                const int n_im = path.numImages();
                std::vector<double> per_image_var(n_im, 0.0);
                for (int i = 1; i < n_im - 1; ++i) {
                    gpr::Observation probe;
                    probe.R.resize(1, path.image(i).positions.size());
                    for (Eigen::Index j = 0;
                         j < path.image(i).positions.size(); ++j) {
                        probe.R(0, j) = path.image(i).positions(j);
                    }
                    varianceAt(i, probe);
                    const double v =
                        (probe.E.size() > 0)
                            ? std::abs(probe.E(0, 0))
                            : 0.0;
                    per_image_var[i] = std::isfinite(v) ? v : 0.0;
                    if (per_image_var[i] > max_chain_var) {
                        max_chain_var = per_image_var[i];
                    }
                }
                // Phase 1 acquisition dispatch. config.acquisition
                // selects one of (UCB / IMSPE-approx / EI / MaxVar /
                // ThompsonSampling). The UCB default mirrors the
                // CatLearn BOCalculator with our triplet aggregation
                // for spatial coherence. IMSPE-approx is Sacks 1989
                // /R&W \S 5.4.2 expected-variance-reduction using
                // the prior kernel as a cheap proxy for posterior
                // cross-covariance (exact posterior cross-cov needs
                // L^{-1} k(X, x_*) which is not yet exposed by the
                // GP class). EI is the saddle-finding analytic
                // acquisition (mu - mu_best) Phi(z) + sigma phi(z).
                double best_score = -std::numeric_limits<double>::infinity();
                const double kappa = config.ucb_kappa;
                const double sigma_n_sq = 1e-6;
                if (config.acquisition == AcquisitionType::IMSPE) {
                    // Exact IMSPE acquisition (Sacks 1989 / R&W \S 5.4.2).
                    // Pick the chain image i that maximally reduces summed
                    // chain posterior variance when oracled:
                    //   Score(i) = Sum_j K_post(i, j)^2
                    //              / (K_post(i, i) + sigma_n^2)
                    // where K_post(i, j) = k(x_i, x_j) - k(x_i, X)^T K^{-1}
                    // k(X, x_j) is the full posterior cross-covariance,
                    // computed analytically (no MC, no kernel-cross-cov
                    // proxy) via calculateChainPosteriorCovariance. The
                    // method shares the cached distributed Cholesky factor
                    // with the variance path so no extra factorisation
                    // happens.
                    EigenMatrix chain_pos(n_im - 2,
                                          path.image(0).positions.size());
                    for (int i = 1; i < n_im - 1; ++i) {
                        chain_pos.row(i - 1) =
                            path.image(i).positions.transpose();
                    }
                    EigenMatrix K_post;
                    gp.calculateChainPosteriorCovariance(chain_pos, K_post);
                    for (int i = 1; i < n_im - 1; ++i) {
                        const Eigen::Index ki = i - 1;
                        const double denom =
                            K_post(ki, ki) + sigma_n_sq;
                        double s = 0.0;
                        for (int j = 1; j < n_im - 1; ++j) {
                            const Eigen::Index kj = j - 1;
                            const double k_post_ij = K_post(ki, kj);
                            s += k_post_ij * k_post_ij;
                        }
                        const double score =
                            (denom > 0.0) ? s / denom : 0.0;
                        if (std::isfinite(score) && score > best_score) {
                            best_score = score;
                            max_var_idx = i;
                        }
                    }
                } else if (config.acquisition ==
                           AcquisitionType::ExpectedImprovement) {
                    // EI(i) = (mu_i - mu_best) * Phi(z_i)
                    //         + sigma_i * phi(z_i)
                    // z_i = (mu_i - mu_best) / sigma_i.
                    // mu_i = path.image(i).energy (post-inner-relax GP
                    // posterior mean); mu_best = max over chain.
                    double mu_best = -std::numeric_limits<double>::infinity();
                    for (int i = 1; i < n_im - 1; ++i) {
                        if (path.image(i).energy > mu_best)
                            mu_best = path.image(i).energy;
                    }
                    for (int i = 1; i < n_im - 1; ++i) {
                        const double mu = path.image(i).energy;
                        const double sigma =
                            std::sqrt(std::max(0.0, per_image_var[i]));
                        if (!(sigma > 0.0)) continue;
                        const double z = (mu - mu_best) / sigma;
                        // Standard-normal cdf via erfc; pdf via the
                        // exp(-z^2/2)/sqrt(2 pi) closed form.
                        const double Phi =
                            0.5 * std::erfc(-z / std::sqrt(2.0));
                        const double phi =
                            std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI);
                        const double score =
                            (mu - mu_best) * Phi + sigma * phi;
                        if (std::isfinite(score) && score > best_score) {
                            best_score = score;
                            max_var_idx = i;
                        }
                    }
                } else {
                    // Default UCB: F_NEB(i) + kappa * sigma_triplet(i).
                    for (int i = 1; i < n_im - 1; ++i) {
                        const double v_minus =
                            (i - 1 >= 1) ? per_image_var[i - 1] : 0.0;
                        const double v_plus =
                            (i + 1 <= n_im - 2) ? per_image_var[i + 1] : 0.0;
                        const double v_triplet =
                            per_image_var[i] + v_minus + v_plus;
                        const double f_neb = path.nebForce(i).norm();
                        const double score =
                            f_neb + kappa
                                        * std::sqrt(std::max(0.0, v_triplet));
                        if (std::isfinite(score) && score > best_score) {
                            best_score = score;
                            max_var_idx = i;
                        }
                    }
                }
            }
            // Phase 1 -> Phase 2 (CI activation): GP-relaxed chain
            // max NEB force has fallen below the activation
            // threshold. Mirrors the MATLAB reference
            // (atomic_GP_NEB_OIE2.m:425, `max(maxF_R) < T_CIon_gp`)
            // and CatLearn / gprd_zbl, all of which gate on the
            // chain force, not the predictive variance.
            // The variance gate (max_chain_var <= unc_convergence)
            // earlier here was strictly stronger and unsatisfiable
            // when magnSigma2 pinned at its barrier ceiling: CI
            // never activated, the climbing image never refined,
            // and runs walked off their outer-iter budget.
            // phase1_min_iter is kept as a lower bound so degenerate
            // sparse-data force estimates at iter 0 do not fire the
            // gate spuriously.
            if (config.climbing_image && !ci_active &&
                outer >= config.phase1_min_iter &&
                max_inner > 0.0 &&
                max_inner < config.ci_activation_tol) {
                ci_active = true;
                // Latch the CI image at activation. After Phase 1 the
                // chain is GP-relaxed; the current highest-energy
                // intermediate is the right climb target. Latching
                // (instead of dynamically reassigning each iter)
                // means oracle samples accumulate at one image and
                // the force at that image lowers monotonically.
                // Dynamic reassignment in Phase 2 moves the oracle
                // pivot around the saddle ridge and prevents any
                // single image's force from converging.
                ci_image_idx = path.highestEnergyImageIndex();
                // Set the is_climbing marker once at the transition.
                // enableClimbingImage clears all flags then sets
                // is_climbing=true on the current max-E image, which
                // is ci_image_idx at this point. The marker stays on
                // ci_image_idx for the rest of the run.
                path.enableClimbingImage();
            }

            // worst_idx by phase.
            //   Phase 2 (ci_active): latched ci_image_idx ONLY. The
            //     trust/unc inner-loop abort does NOT override the
            //     CI image -- in Phase 2 the oracle pivot must stay
            //     on the climbing image so its force can lower
            //     monotonically; redirecting the oracle to whatever
            //     trust-rejected image scatters samples across the
            //     saddle ridge and prevents convergence.
            //   Phase 1 (explore): trust rejection takes priority
            //     (the inner loop reached a region the GP cannot
            //     resolve, sample there). Otherwise max-variance
            //     image (use_variance) or max-NEB-force (MAP).
            int worst_idx;
            if (ci_active) {
                // Phase 2 acquisition: full-chain IMSPE (Sacks 1989 /
                //   R&W \S 5.4.2 expected-variance-reduction)
                //     Score(i) = Sum_j K_post(i, j)^2
                //                / (K_post(i, i) + sigma_n^2)
                // with K_post computed from the cached distributed
                // Cholesky (calculateChainPosteriorCovariance). The
                // previous CI-triplet picker restricted the oracle
                // to {CI-1, CI, CI+1}; on systems where the chain
                // had a second-highest-variance image outside the
                // triplet that image stayed sampled never, so the
                // GP fit kept dragging CI back to a GP-min trap.
                // Full-chain IMSPE lets the acquisition reach those
                // long-range correlated images, which collapses
                // posterior variance across the whole chain (not
                // just the saddle pocket) and unblocks Phase 2
                // convergence. The CI marker itself is reassigned
                // every outer iter by the climb logic so the
                // climb-image force gating is unaffected.
                const int n_im = path.numImages();
                worst_idx = (ci_image_idx > 0 &&
                             ci_image_idx < n_im - 1)
                                ? ci_image_idx
                                : path.highestEnergyImageIndex();
                if (use_variance) {
                    EigenMatrix chain_pos(n_im - 2,
                                          path.image(0).positions.size());
                    for (int i = 1; i < n_im - 1; ++i) {
                        chain_pos.row(i - 1) =
                            path.image(i).positions.transpose();
                    }
                    EigenMatrix K_post;
                    gp.calculateChainPosteriorCovariance(chain_pos, K_post);
                    const double sigma_n_sq = 1e-6;
                    double best_score =
                        -std::numeric_limits<double>::infinity();
                    for (int i = 1; i < n_im - 1; ++i) {
                        const Eigen::Index ki = i - 1;
                        const double denom =
                            K_post(ki, ki) + sigma_n_sq;
                        double s = 0.0;
                        for (int j = 1; j < n_im - 1; ++j) {
                            const Eigen::Index kj = j - 1;
                            const double k_post_ij = K_post(ki, kj);
                            s += k_post_ij * k_post_ij;
                        }
                        const double score =
                            (denom > 0.0) ? s / denom : 0.0;
                        if (std::isfinite(score) && score > best_score) {
                            best_score = score;
                            worst_idx = i;
                        }
                    }
                }
            } else if (trust_stop_idx > 0) {
                worst_idx = trust_stop_idx;
            } else if (use_variance) {
                // Phase 1: max-variance image
                worst_idx = max_var_idx;
            } else {
                // MAP mode: fall back to max-NEB-force
                worst_idx = 1;
                double best_F = -std::numeric_limits<double>::infinity();
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    const double f = path.nebForce(i).norm();
                    if (f > best_F) {
                        best_F = f;
                        worst_idx = i;
                    }
                }
            }
            // OIE: one image evaluated per outer iter (no triplet at
            // the eval stage; the triplet shape lives in the
            // acquisition function above, where we pick the image
            // whose neighborhood has the highest summed variance).
            // The energy-weighted variable-spring chain propagates
            // the new oracle data to neighbours over subsequent
            // inner relaxations.
            const Eigen::VectorXd worst_positions =
                path.image(worst_idx).positions;
            auto [e_oracle, g_oracle] = oracle(worst_positions);
            result.oracle_calls++;
            result.oracle_calls_outer++;
            path.image(worst_idx).energy = e_oracle;
            path.image(worst_idx).gradient = g_oracle;
            path.image(worst_idx).evaluated = true;
            // Per-image dual-update: the session overload writes to
            // both the global ~training_obs~ and to image
            // ~worst_idx~'s local set, so the per-image GP at
            // ~worst_idx~ accumulates evidence of its own
            // neighbourhood across outer iters. Without a session
            // there is no per-image storage; fall back to a
            // global-only append.
            if (session) {
                session->appendObservation(worst_idx, worst_positions,
                                           e_oracle, g_oracle);
            } else {
                appendObservation(training_obs, worst_positions, e_oracle,
                                  g_oracle);
            }

            // Drop high-gradient training points before retraining.
            // Without this the variance-driven worst-image picker can
            // pile crashed geometries onto the training set, poisoning
            // the GP fit. Mirrors AtomicDimer::pruneObservedData (the
            // dimer applies prune before every retrain).
            pruneTrainingObservations(training_obs, config,
                                      start_prune_at_state,
                                      prune_threshold_state);

            // Warm-start the hyperparam optimizer after the first
            // num_bigiter_initparam outer iters. Re-seeding from data
            // every iter blows away the previous fit and lets SCG land
            // in a different local minimum, producing wildly different
            // GP gradients across iters. AtomicDimer.cpp:1218-1233
            // does this for the dimer; without it the gprn NEB chain
            // oscillates between unrelated configurations even when
            // climbing-image marker reassignment is correct.
            const bool reinit_hyperparams =
                (outer < config.num_bigiter_initparam);
            gp.setHyperparameters(training_obs, atoms_config,
                                  reinit_hyperparams, reinit_hyperparams,
                                  reinit_hyperparams);
            gp.optimize(training_obs);

            // ---- Convergence check (Acq. 2: variance + force) -----------
            //
            // Two simultaneous gates:
            //   1. max chain GP posterior variance < unc_convergence
            //      (the surrogate is everywhere-confident on the
            //      relaxed chain),
            //   2. max oracle NEB-force at the just-evaluated image
            //      < conv_tol (in Phase 2 this image is the CI
            //      target so the gate is the saddle-point force
            //      criterion).
            path.computeNEBForces();
            double max_oracle_force = path.nebForce(worst_idx).norm();
            result.max_force_history.push_back(max_oracle_force);
            result.outer_iterations = outer + 1;

            const bool oracle_force_ok = max_oracle_force < config.conv_tol;
            // Variance-gate has a force-convergence override: the
            // oracle force at the worst image dropping below
            // conv_tol is the physics-grounded saddle criterion. If
            // the oracle says we're at the saddle, the GP's posterior
            // variance at the chain (which is an information-theoretic
            // proxy for "GP would benefit from more data") is no
            // longer the gating signal -- we're done. Without this
            // override, the absolute unc_convergence default
            // (0.05 eV^2 ~ 0.22 eV posterior std) blocks Phase 2 on
            // systems where the GP posterior variance plateaus above
            // that floor even with force-converged paths (observed
            // on Baker baker_01_hcn, baker_23_hcn_h2, baker_24_h2cnh
            // 2026-05-17).
            const bool unc_ok =
                oracle_force_ok ||
                (config.uncertainty_mode == gpr::UncertaintyMode::MAP) ||
                (config.unc_convergence <= 0.0) ||
                (max_chain_var > 0.0 && max_chain_var <= config.unc_convergence);
            if (unc_ok && oracle_force_ok) {
                result.converged = true;
                // worst_idx was just oracled this iter (see the
                // oracle() call above), so path.image(worst_idx)
                // holds true-PES energy + gradient at its converged
                // position. Record the index so the post-loop
                // barrier reads that stored oracle data directly.
                converged_worst_idx = worst_idx;
                break;
            }
            // Climb marker latched at Phase-1->2 transition (see
            // ci_active activation block above). Do NOT reassign
            // per outer iter: in Phase 2 the oracle pivot must stay
            // on a single image so its force can monotonically
            // lower; reassigning each iter moves the target image
            // around the saddle ridge and prevents convergence.

            // Per-outer-iter hook (e.g. OCINEB MMF burst). The hook
            // gets the latched CI image when Phase 2 is active,
            // otherwise the current highest-energy intermediate.
            // OCINEB's own ci_stability_count + ciStabilityCounter
            // suppress spurious bursts when the high-E image is
            // moving around; the hook also no-ops silently when
            // the target image's gradient has not been oracle'd
            // (conv_force = infinity in that path).
            //
            // Information-gain MMF gate. The dimer's job is to MOVE
            // the CI image off the GP-min trap (a GP fixed point that
            // is not the true saddle), so the gate should fire when
            // *passive oracling has nothing left to learn* -- not on
            // an absolute force threshold. The principled signal is
            // ~max_chain_var < unc_convergence~: with per-image GPs
            // carrying meaningful hyperparameter-uncertainty variance
            // (hierarchical-Bayes prior on per-image theta), a chain-
            // wide low variance means every image's predictive
            // posterior is tight, so the next oracle at any picked
            // image carries near-zero expected information gain. At
            // that point the dimer is the only mechanism that gives
            // genuinely new training data (it moves sample locations
            // to a refined saddle estimate). The prior absolute-force
            // gate left this signal unread: oracle force could pin
            // just above ~mmf_force_threshold~ for many iters with
            // ~max_chain_var = 0~ and the dimer never fired
            // (observed on baker_02_hcch outer=88, max_oracle_F
            // pinned at 0.108 with the chain stuck at a wrong saddle).
            const int hook_ci_idx =
                (ci_active && ci_image_idx > 0)
                    ? ci_image_idx
                    : path.highestEnergyImageIndex();
            const bool mmf_unc_low =
                !use_variance || max_chain_var < config.unc_convergence;
            const bool mmf_force_low =
                max_oracle_force < config.mmf_force_threshold;
            // Stuck-chain escalation. In Phase 2 the GP inner relaxation
            // can be trust-rejected on its very first step: the non-CI
            // per-image GPs extrapolate (only the CI image is oracled
            // in Phase 2), the chain GP force explodes, the QuickMin
            // step leaves the trust region, and the inner loop breaks
            // at inner == 0. The chain is then frozen and the outer
            // loop re-oracles the same CI position every iteration with
            // zero progress. The dimer is the only mechanism that can
            // move the CI image off a frozen GP fixed point, so fire it
            // regardless of the variance / force pre-gate once the
            // chain has stopped relaxing.
            const bool chain_stuck =
                ci_active && !inner_converged && inner == 0;
            const bool mmf_gate =
                (mmf_unc_low && mmf_force_low) || chain_stuck;
            if (config.outer_iter_hook && session &&
                hook_ci_idx > 0 && hook_ci_idx < path.numImages() - 1 &&
                mmf_gate) {
                bool hook_converged = false;
                config.outer_iter_hook(path, hook_ci_idx, outer,
                                       *session, hook_converged);
                if (hook_converged) {
                    result.converged = true;
                    break;
                }
            }

            int log_rank = 0;
#ifdef GPR_HAVE_MPI
            int log_mpi_up = 0;
            MPI_Initialized(&log_mpi_up);
            if (log_mpi_up)
                MPI_Comm_rank(MPI_COMM_WORLD, &log_rank);
#endif
            if (config.verbose && log_rank == 0) {
                int hi = path.highestEnergyImageIndex();
                double bar = path.image(hi).energy -
                             std::min(path.image(0).energy,
                                      path.image(path.numImages() - 1).energy);
                std::cout << "[gp_oie] outer=" << outer
                          << " inner=" << inner
                          << " max_gp_F=" << max_inner
                          << " max_oracle_F=" << max_oracle_force
                          << " max_var=" << max_chain_var
                          << " worst=" << worst_idx
                          << " ci=" << (ci_active ? 1 : 0)
                          << " hi=" << hi
                          << " bar=" << bar
                          << " ntrain=" << training_obs.R.rows()
                          << std::endl;
            }
        }

        // Barrier from the convergence-gate's stored oracle data,
        // plus a single saddle-image oracle when needed.
        //
        // The convergence gate oracle-evaluates worst_idx every outer
        // iter (the oracle() call above stores true E + G into
        // path.image(worst_idx)). In Phase 2 worst_idx is the latched
        // climbing image = the highest-energy image, so the converged
        // worst_idx already carries the saddle's true-PES energy and
        // the barrier needs no recompute.
        //
        // In a Phase-1 convergence (the chain force fell everywhere
        // below tol before the climbing image ever activated),
        // worst_idx is the IMSPE / max-variance acquisition pick --
        // NOT the highest-energy image. Reading the barrier off that
        // image gives a value unrelated to the saddle (observed
        // baker_04_ch3o: 0.006 eV vs the true ~2 eV). So when the
        // GP-predicted highest-energy image differs from the oracled
        // worst_idx, evaluate that one image on the true PES -- a
        // single oracle call, not the full n_im re-evaluation of the
        // old validation pass.
        //
        // Non-converged runs (hit max_outer_iter) have no oracled
        // saddle; fall back to the GP-predicted highest-energy image
        // for a best-effort advisory barrier.
        path.computeNEBForces();
        if (result.converged) {
            const int gp_max_idx = path.highestEnergyImageIndex();
            if (converged_worst_idx >= 0 &&
                gp_max_idx == converged_worst_idx) {
                // Saddle already carries true-PES energy from the gate.
                result.max_energy_image = converged_worst_idx;
            } else if (gp_max_idx > 0 &&
                       gp_max_idx < path.numImages() - 1) {
                // Phase-1 case: oracle the highest-energy image once so
                // the reported barrier is true-PES.
                const Eigen::VectorXd saddle_pos =
                    path.image(gp_max_idx).positions;
                auto [e_saddle, g_saddle] = oracle(saddle_pos);
                result.oracle_calls++;
                result.oracle_calls_validation++;
                path.image(gp_max_idx).energy = e_saddle;
                path.image(gp_max_idx).gradient = g_saddle;
                path.image(gp_max_idx).evaluated = true;
                result.max_energy_image = gp_max_idx;
            } else {
                result.max_energy_image =
                    (converged_worst_idx >= 0) ? converged_worst_idx
                                               : gp_max_idx;
            }
        } else {
            result.max_energy_image = path.highestEnergyImageIndex();
        }
        result.barrier_energy =
            path.image(result.max_energy_image).energy -
            std::min(path.image(0).energy,
                     path.image(path.numImages() - 1).energy);
        result.path = std::move(path_ptr);
        return result;
    }
    // ------------------------------------------------------------------
    // Standard / AIE / OIE branches.
    // ------------------------------------------------------------------

    // Main outer loop
    for (int outer = 0; outer < config.max_outer_iter; ++outer) {
        // Check convergence
        double max_force = 0.0;
        for (int i = 1; i < path.numImages() - 1; ++i) {
            double f = path.nebForce(i).norm();
            max_force = std::max(max_force, f);
        }
        result.max_force_history.push_back(max_force);

        if (config.verbose && outer % 5 == 0) {
            // Log progress (would use log_man in production)
        }

        if (max_force < config.conv_tol) {
            result.converged = true;
            break;
        }

        // Climbing image activation. Once activated, the marker is
        // reassigned each outer iter to the current highest-energy
        // intermediate. A fixed marker locks the climb force onto an
        // image that may no longer be near the saddle as the path
        // relaxes.
        if (config.climbing_image && !ci_active &&
            max_force < config.ci_activation_tol) {
            ci_active = true;
        }
        if (config.climbing_image && ci_active) {
            path.enableClimbingImage();
        }

        // Step on the surface (steepest descent along NEB forces)
        for (int i = 1; i < path.numImages() - 1; ++i) {
            Eigen::VectorXd step = config.inner_step_size * path.nebForce(i);
            double step_norm = step.norm();
            if (step_norm > 0.1) {  // max_move clip
                step *= 0.1 / step_norm;
            }
            path.image(i).positions += step;
        }

        // Re-evaluate based on mode
        switch (config.mode) {
            case NEBMode::Standard:
            case NEBMode::AIE: {
                std::vector<Eigen::VectorXd> pts;
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    pts.push_back(path.image(i).positions);
                }
                auto res = parallelEvaluate(pts, oracle);
                for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
                    path.image(i + 1).energy = res[i].energy;
                    path.image(i + 1).gradient = res[i].gradient;
                }
                result.oracle_calls += static_cast<int>(pts.size());
                result.oracle_calls_outer +=
                    static_cast<int>(pts.size());
                break;
            }

            case NEBMode::GP_AIE:
            case NEBMode::GP_OIE:
            case NEBMode::OIE: {
                // Select image(s) to evaluate via acquisition strategy.
                int n_int = path.numIntermediate();
                std::vector<Eigen::VectorXd> forces(n_int);
                // Pull posterior variance from the caller's estimator when
                // supplied (wired to
                // GaussianProcessRegression::calculateVarianceDispatched by
                // gprd/GPR consumers). Fall back to 1.0 to preserve
                // MaxForce-equivalent behaviour for acquisition
                // strategies that don't otherwise know about the GP.
                std::vector<double> variances(n_int, 1.0);
                const bool have_variance_estimator =
                    static_cast<bool>(config.variance_estimator);
                std::vector<Eigen::VectorXd> tangents(n_int);
                std::vector<bool> evaluated(n_int, false);

                for (int i = 0; i < n_int; ++i) {
                    forces[i] = path.nebForce(i + 1);
                    // Tangent at image i+1
                    Eigen::VectorXd tau =
                        path.image(i + 2).positions - path.image(i).positions;
                    double tn = tau.norm();
                    if (tn > 1e-10) tau /= tn;
                    tangents[i] = tau;

                    if (have_variance_estimator) {
                        const double v = config.variance_estimator(
                            path.image(i + 1).positions);
                        variances[i] = std::isfinite(v) && v >= 0.0 ? v : 0.0;
                    }
                }

                // Select images to evaluate
                std::vector<int> to_eval;
                for (int ev = 0; ev < config.evals_per_iter; ++ev) {
                    int sel = selectNextImage(forces, variances, tangents,
                                              evaluated, config.acquisition,
                                              config.ucb_kappa, &rng);
                    if (sel >= 0) {
                        if (config.use_triplet) {
                            auto triplet =
                                expandToTriplet(sel + 1, path.numImages());
                            for (int idx: triplet) {
                                if (idx > 0 && idx < path.numImages() - 1) {
                                    to_eval.push_back(idx);
                                    evaluated[idx - 1] = true;
                                }
                            }
                        } else {
                            to_eval.push_back(sel + 1);
                            evaluated[sel] = true;
                        }
                    }
                }

                // Evaluate selected images
                std::vector<Eigen::VectorXd> pts_to_eval;
                for (int idx: to_eval) {
                    pts_to_eval.push_back(path.image(idx).positions);
                }
                auto res = parallelEvaluate(pts_to_eval, oracle);
                for (int i = 0; i < static_cast<int>(to_eval.size()); ++i) {
                    int idx = to_eval[i];
                    path.image(idx).energy = res[i].energy;
                    path.image(idx).gradient = res[i].gradient;
                }
                result.oracle_calls += static_cast<int>(to_eval.size());
                result.oracle_calls_outer +=
                    static_cast<int>(to_eval.size());
                break;
            }
        }

        // Recompute NEB forces with updated energies/gradients
        path.computeNEBForces();
        result.outer_iterations = outer + 1;
    }

    // Find barrier
    result.max_energy_image = path.highestEnergyImageIndex();
    result.barrier_energy =
        path.image(result.max_energy_image).energy -
        std::min(path.image(0).energy, path.image(path.numImages() - 1).energy);
    result.path = std::move(path_ptr);

    return result;
}

}  // namespace neb
}  // namespace gpr
