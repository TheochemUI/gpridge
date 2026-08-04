// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * GPR.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include <fstream>
#include <random>

#include "AtomicDimer.h"
#include "ml/ScaleFreeTrustRegion.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif
#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>

#include "../managers/io/FileManager.h"
#include "gpr/Enums.h"
#include "auxiliary/Distance.h"
#include "dimer/Dimer.h"
#include "linalg/RayleighRitz.h"
#include "ml/GaussianProcessRegression.h"
#include "ml/ObservationAcquisition.h"
#include "ml/TrustRadius.h"
#include "potentials/PotentialWrapper.h"
#include "structures/Structures.h"

#ifdef WITH_HDF5

#define H5_USE_EIGEN
#include "../managers/io/H5Dump.h"

#ifdef H5_USE_EIGEN
#include <Eigen/Eigen>
#endif

#endif

namespace atmd {

namespace {

double finiteAbsOrInf(const double value)
{
    if (!std::isfinite(value)) return std::numeric_limits<double>::infinity();
    return std::abs(value);
}

double maxPredictiveForceVariance(const gpr::Coord& gradient_variance,
                                  const ConvergenceNormType norm_type)
{
    if (gradient_variance.size() == 0)
        return std::numeric_limits<double>::infinity();

    double max_variance = 0.0;
    switch (norm_type) {
        case ConvergenceNormType::LINF_NORM:
            for (Eigen::Index i = 0; i < gradient_variance.size(); ++i) {
                max_variance =
                    std::max(max_variance,
                             finiteAbsOrInf(*(gradient_variance.data() + i)));
            }
            return max_variance;
        case ConvergenceNormType::MAX_FORCE_ON_ATOM: {
            if (gradient_variance.cols() % 3 != 0)
                return std::numeric_limits<double>::infinity();
            const Eigen::Index num_atoms = gradient_variance.cols() / 3;
            for (Eigen::Index row = 0; row < gradient_variance.rows(); ++row) {
                for (Eigen::Index atom = 0; atom < num_atoms; ++atom) {
                    double atom_trace = 0.0;
                    for (Eigen::Index axis = 0; axis < 3; ++axis) {
                        atom_trace += finiteAbsOrInf(
                            gradient_variance(row, 3 * atom + axis));
                    }
                    max_variance = std::max(max_variance, atom_trace);
                }
            }
            return max_variance;
        }
        case ConvergenceNormType::L2_NORM:
        default:
            for (Eigen::Index row = 0; row < gradient_variance.rows(); ++row) {
                double trace = 0.0;
                for (Eigen::Index col = 0; col < gradient_variance.cols();
                     ++col) {
                    trace += finiteAbsOrInf(gradient_variance(row, col));
                }
                max_variance = std::max(max_variance, trace);
            }
            return max_variance;
    }
}

bool mpiWorld(int& rank, int& nprocs)
{
    rank = 0;
    nprocs = 1;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (!mpi_up) return false;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    return nprocs > 1;
#else
    return false;
#endif
}

template <typename Matrix>
void broadcastDenseMatrix(Matrix& matrix, int root_rank = 0)
{
    int rank = 0;
    int nprocs = 1;
    if (!mpiWorld(rank, nprocs)) return;

#ifdef GPR_LINALG_SCALAPACK
    int shape[2] = {0, 0};
    if (rank == root_rank) {
        shape[0] = static_cast<int>(matrix.rows());
        shape[1] = static_cast<int>(matrix.cols());
    }
    MPI_Bcast(shape, 2, MPI_INT, root_rank, MPI_COMM_WORLD);
    if (rank != root_rank) {
        matrix.resize(shape[0], shape[1]);
    }
    const int count = shape[0] * shape[1];
    if (count > 0) {
        MPI_Bcast(matrix.data(), count, MPI_DOUBLE, root_rank, MPI_COMM_WORLD);
    }
#endif
}

void broadcastObservation(gpr::Observation& obs, int root_rank = 0)
{
    broadcastDenseMatrix(obs.R, root_rank);
    broadcastDenseMatrix(obs.E, root_rank);
    broadcastDenseMatrix(obs.G, root_rank);
}

bool broadcastBool(bool value, int root_rank = 0)
{
    int rank = 0;
    int nprocs = 1;
    if (!mpiWorld(rank, nprocs)) return value;

#ifdef GPR_LINALG_SCALAPACK
    int flag = value ? 1 : 0;
    MPI_Bcast(&flag, 1, MPI_INT, root_rank, MPI_COMM_WORLD);
    return flag != 0;
#else
    return value;
#endif
}

double broadcastDouble(double value, int root_rank = 0)
{
    int rank = 0;
    int nprocs = 1;
    if (!mpiWorld(rank, nprocs)) return value;

#ifdef GPR_LINALG_SCALAPACK
    MPI_Bcast(&value, 1, MPI_DOUBLE, root_rank, MPI_COMM_WORLD);
#endif
    return value;
}

void broadcastIndex(gpr::Index_t& value, int root_rank = 0)
{
    int rank = 0;
    int nprocs = 1;
    if (!mpiWorld(rank, nprocs)) return;

#ifdef GPR_LINALG_SCALAPACK
    long long wire = static_cast<long long>(value);
    MPI_Bcast(&wire, 1, MPI_LONG_LONG, root_rank, MPI_COMM_WORLD);
    value = static_cast<gpr::Index_t>(wire);
#endif
}

Eigen::MatrixXd projectedCartesianBasis(const gpr::Coord& R, Eigen::Index dof)
{
    std::vector<Eigen::VectorXd> basis;
    basis.reserve(static_cast<std::size_t>(dof));
    const double threshold =
        std::sqrt(std::numeric_limits<double>::epsilon()) *
        std::sqrt(static_cast<double>(std::max<Eigen::Index>(dof, 1)));

    for (Eigen::Index c = 0; c < dof; ++c) {
        Eigen::VectorXd v = Eigen::VectorXd::Zero(dof);
        v(c) = 1.0;
        if (R.size() > 0 && R.rows() == 1 && R.cols() == dof && dof % 3 == 0)
            dimer::project_out_rot_trans_with_feedback(R, v);
        for (const Eigen::VectorXd& q: basis)
            v -= q.dot(v) * q;
        const double norm = v.norm();
        if (norm > threshold) basis.push_back(v / norm);
    }

    Eigen::MatrixXd Q(dof, static_cast<Eigen::Index>(basis.size()));
    for (Eigen::Index c = 0; c < Q.cols(); ++c)
        Q.col(c) = basis[static_cast<std::size_t>(c)];
    return Q;
}

gpr::Coord rowModeFromVector(const Eigen::VectorXd& mode)
{
    if (mode.size() == 0 || mode.norm() == 0.0) return {};
    Eigen::VectorXd normalized = mode / mode.norm();
    Eigen::Index pivot = 0;
    normalized.cwiseAbs().maxCoeff(&pivot);
    if (normalized(pivot) < 0.0) normalized *= -1.0;
    gpr::Coord out(1, normalized.size());
    out.row(0) = normalized.transpose();
    return out;
}

}  // namespace

bool shouldLogDimerFinalState(const gpr::Index_t debug_level) noexcept
{
    return debug_level == DEBUG_L1 || debug_level == DEBUG_L2 ||
           debug_level == DEBUG_L3;
}

Eigen::Index selectHssvdModeIndex(
    const Eigen::VectorXd& eigenvalues, const Eigen::MatrixXd& eigenvectors,
    const Eigen::VectorXd& reference,
    HssvdModeSelectionPolicy policy) noexcept
{
    if (eigenvalues.size() == 0) return 0;

    Eigen::Index lowest_index = 0;
    eigenvalues.minCoeff(&lowest_index);
    if (policy == HssvdModeSelectionPolicy::LowestCurvature ||
        eigenvectors.cols() != eigenvalues.size() ||
        eigenvectors.rows() != reference.size() || !reference.allFinite() ||
        reference.norm() == 0.0) {
        return lowest_index;
    }

    Eigen::Index selected_index = -1;
    double selected_overlap = -1.0;
    for (Eigen::Index i = 0; i < eigenvalues.size(); ++i) {
        if (!std::isfinite(eigenvalues(i)) || !(eigenvalues(i) < 0.0) ||
            !eigenvectors.col(i).allFinite()) {
            continue;
        }
        const double overlap =
            std::abs(eigenvectors.col(i).dot(reference));
        if (selected_index < 0 || overlap > selected_overlap ||
            (overlap == selected_overlap &&
             eigenvalues(i) < eigenvalues(selected_index))) {
            selected_index = i;
            selected_overlap = overlap;
        }
    }
    return selected_index >= 0 ? selected_index : lowest_index;
}

const gpr::Coord& selectHssvdModeReference(
    const gpr::Coord& initial_reference,
    const gpr::Coord& current_orientation,
    HssvdModeSelectionPolicy policy,
    bool preserve_initial_reference) noexcept
{
    if (policy == HssvdModeSelectionPolicy::ReferenceConnectedNegative &&
        preserve_initial_reference) {
        return initial_reference;
    }
    return current_orientation;
}

DimerOracleProgressAction selectDimerOracleProgressAction(
    bool path_leashed_recovery, bool oracle_certified,
    double best_oracle_force, double trial_oracle_force) noexcept
{
    if (!path_leashed_recovery || !oracle_certified ||
        !std::isfinite(best_oracle_force)) {
        return DimerOracleProgressAction::ContinueBurst;
    }
    return std::isfinite(trial_oracle_force) &&
                   trial_oracle_force < best_oracle_force
               ? DimerOracleProgressAction::ContinueBurst
               : DimerOracleProgressAction::RestoreBestAndHandBack;
}

bool is_subsystem(const gpr::AtomsConfiguration& atoms_config)
{
    return atoms_config.atoms_froz_active.positions.size() > 0 ||
           atoms_config.atoms_froz_inactive.positions.size() > 0;
}

AtomicDimer::AtomicDimer()
{
    clear();

    // Assume cubic cell
    cell_dimensions[0] = {15.3455999999999992, 0., 0.};
    cell_dimensions[1] = {0., 21.7020000000000017, 0.};
    cell_dimensions[2] = {0., 0., 100.0000000000000000};

    // Self-owned path. ~attachExternalGP~ repoints ~gpr_model~ at a
    // caller-owned GP and releases this allocation. Eager allocation
    // keeps default construction usable without a separate attach step.
    owned_gpr_model_ = std::make_unique<gpr::GaussianProcessRegression>();
    gpr_model = owned_gpr_model_.get();
    uses_external_gp_ = false;

    num_of_gen_potential_calls = 0;
    profile_phase_timing_ = false;
    early_params._threshold = 0.4;
    early_params._use_adaptive_threshold = adaptive_es_threshold_;
    early_params._adaptive_A = 1.3;
    early_params._adaptive_floor = 0.25;
    early_params._adaptive_t_min = 0.15;
    early_params._adaptive_delta_explore = 0.35;
    early_params._adaptive_half_life = 50;
    early_params._dist_metric = DistanceMetricType::EMD;
}

AtomicDimer::~AtomicDimer()
{
    // ~clear~ drops the borrowed pointer; the unique_ptr destructor
    // releases the owned GP (if any). External GPs are not touched.
    clear();
}

void AtomicDimer::attachExternalGP(
    gpr::GaussianProcessRegression* external_gp) noexcept
{
    if (external_gp != nullptr) {
        // Borrow: release any self-owned GP and point the access alias at
        // the caller's instance. ~initialize~ uses the borrowed GP when
        // ~owned_gpr_model_~ is empty.
        owned_gpr_model_.reset();
        gpr_model = external_gp;
        uses_external_gp_ = true;
    } else {
        // Self-owned path. ~initialize~ allocates and configures the GP.
        owned_gpr_model_ = std::make_unique<gpr::GaussianProcessRegression>();
        gpr_model = owned_gpr_model_.get();
        uses_external_gp_ = false;
    }
}

void AtomicDimer::clear()
{
    atoms_config.clear();
    cell_dimensions[0].setZero();
    cell_dimensions[1].setZero();
    cell_dimensions[2].setZero();
    orient_init.resize(0, 0);

    middle_point_init.clear();
    image1.clear();
    all_obs.clear();

    E_zero_level.resize(0, 0);
    phase_history_.clear();
    first_surrogate_action_ = {};
    relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::Unspecified;
    stop_citeria_dimer.clear();
    stop_citeria_gpr.clear();

    dimer_sep = 0.;

    max_iter_init_rot.setZero();
    max_iter_new_pairs.setZero();
    max_iter_relax_rot.setZero();

    evaluate_image1_each_phase_ = false;
    ratio_at_limit = 0;
    actdist_fro = 0.;
    num_bigiter_initparam = 0;
    num_bigiter_initloc = 0;

    curvature_final = 0.;
    latest_mode_curvature_ = 0.;
    final_converged_ = false;
    totalIterations = 0;

    // Release the owned GP, if any; drop the borrowed pointer either way.
    // Construction and ~attachExternalGP~ establish the alias used by
    // ~initialize~.
    owned_gpr_model_.reset();
    gpr_model = nullptr;
    uses_external_gp_ = false;
    accurate_potential_seconds_ = 0.0;
    gp_optimize_seconds_ = 0.0;
    gp_predict_seconds_ = 0.0;
    gp_predict_mean_seconds_ = 0.0;
    gp_predict_variance_seconds_ = 0.0;
    gp_fixed_theta_refresh_seconds_ = 0.0;
    use_hssvd_analytic_curvature_ = false;
    accurate_potential_calls_ = 0;
    gp_optimize_calls_ = 0;
    gp_predict_calls_ = 0;
    gp_predict_mean_calls_ = 0;
    gp_predict_variance_calls_ = 0;
    dedup_rejected_observations_ = 0;
    consecutive_degenerate_probes_ = 0;
    consecutive_replayed_phases_ = 0;
    best_midpoint_force_ = std::numeric_limits<double>::infinity();
    last_frozen_stamp_ = DimerModelStamp{};
    consecutive_uninformative_rotations_ = 0;
    fixed_theta_refresh_calls_ = 0;
    imspe_admitted_near_duplicate_observations_ = 0;
    all_obs_revision_ = 0;
    optimized_all_obs_revision_ = kUnoptimizedObservationRevision;
}

void AtomicDimer::applyLikelihoodNoiseFloorAfterRefit()
{
    if (!std::isfinite(likelihood_noise_floor_sigma2_) ||
        !(likelihood_noise_floor_sigma2_ > 0.0)) {
        return;
    }
    (void)gpr_model->applyLikelihoodNoiseVarianceFloor(
        likelihood_noise_floor_sigma2_, all_obs);
}

void AtomicDimer::optimizeGPRModel()
{
    if (gpr_model->getSexpAtCovarianceFunction().usesManifoldChart()) {
        refreshGPRModelFixedTheta();
        markGPRModelOptimizedForObservedData();
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    gpr_model->optimize(all_obs);
    markGPRModelOptimizedForObservedData();
    if (!profile_phase_timing_) return;

    gp_optimize_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    ++gp_optimize_calls_;
}

void AtomicDimer::refreshGPRModelFixedTheta()
{
    if (gpr_model == nullptr || all_obs.R.rows() == 0) return;
    const auto start = std::chrono::steady_clock::now();
    gpr_model->updateModelWithFullData(all_obs);
    ++fixed_theta_refresh_calls_;
    if (!profile_phase_timing_) return;

    gp_fixed_theta_refresh_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
}

bool AtomicDimer::refreshGPRModelFixedThetaIfObjectiveStationary()
{
    if (gpr_model == nullptr || all_obs.R.rows() == 0) return false;
    if (!gpr_model->objectiveStationaritySkipMayBeActive()) return false;
    if (!gpr_model->usesFullObservationForHyperparameterOptimization(all_obs))
        return false;

    const auto start = std::chrono::steady_clock::now();
    double shift_norm = std::numeric_limits<double>::infinity();
    const bool refreshed =
        gpr_model->refreshFullDataPosteriorIfObjectiveStationary(all_obs,
                                                                 &shift_norm);
    if (!refreshed) return false;

    markGPRModelOptimizedForObservedData();
    ++fixed_theta_refresh_calls_;
    if (!profile_phase_timing_) return true;

    gp_fixed_theta_refresh_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    return true;
}

void AtomicDimer::calculateApproximatePotential(gpr::Observation& obs)
{
    const auto start = std::chrono::steady_clock::now();
    gpr_model->calculatePotentialDispatched(obs);
    if (!profile_phase_timing_) return;

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    gp_predict_seconds_ += seconds;
    gp_predict_mean_seconds_ += seconds;
    ++gp_predict_calls_;
    ++gp_predict_mean_calls_;
}

void AtomicDimer::calculateApproximateVariance(gpr::Observation& obs)
{
    const auto start = std::chrono::steady_clock::now();
    gpr_model->calculateVarianceDispatched(obs);
    if (!profile_phase_timing_) return;

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    gp_predict_seconds_ += seconds;
    gp_predict_variance_seconds_ += seconds;
    ++gp_predict_calls_;
    ++gp_predict_variance_calls_;
}

void AtomicDimer::logPhaseTimingSummary(double elapsed_seconds)
{
    if (!profile_phase_timing_) return;

    const double other_seconds = std::max(
        0.0, elapsed_seconds - accurate_potential_seconds_ -
                 gp_optimize_seconds_ - gp_fixed_theta_refresh_seconds_ -
                 gp_predict_seconds_);

    log_man << "Phase timing summary:\n";
    log_man << " Accurate potential: " << accurate_potential_seconds_ << "s"
            << " across " << accurate_potential_calls_ << " calls\n";
    log_man << " GP optimize: " << gp_optimize_seconds_ << "s"
            << " across " << gp_optimize_calls_ << " calls\n";
    log_man << " GP fixed-theta refresh: " << gp_fixed_theta_refresh_seconds_
            << "s across " << fixed_theta_refresh_calls_ << " calls\n";
    log_man << " GP predict: " << gp_predict_seconds_ << "s"
            << " across " << gp_predict_calls_ << " calls\n";
    log_man << "   mean: " << gp_predict_mean_seconds_ << "s across "
            << gp_predict_mean_calls_ << " calls\n";
    log_man << "   variance: " << gp_predict_variance_seconds_ << "s across "
            << gp_predict_variance_calls_ << " calls\n";
    if (gpr_model != nullptr) gpr_model->logProfileSplitSummary();
    log_man << " Variance-gated skips: " << variance_skipped_accurate_calls_
            << "\n";
    log_man << " IMSPE soft skips: " << imspe_soft_skipped_calls_ << "\n";
    log_man << " IMSPE EMD-gray admissions: "
            << imspe_admitted_near_duplicate_observations_ << "\n";
    log_man << " Active-frozen-set changes: " << active_set_change_count_
            << " (final active frozen atoms: " << active_frozen_count_ << ")\n";
    log_man << " Other/control: " << other_seconds << "s\n";
}

void AtomicDimer::recordSurrogateCandidate(const gpr::Coord& positions,
                                           const gpr::Coord& orientation,
                                           double force_variance,
                                           double residual, double excursion)
{
    const int cap = variance_gate_.imspe_history_size > 0
                        ? variance_gate_.imspe_history_size
                        : 16;
    if (positions.size() == 0 || !std::isfinite(force_variance)) return;
    SurrogateCandidate c;
    c.positions = positions;
    c.orientation = orientation;
    c.force_variance = force_variance;
    c.residual = residual;
    c.excursion = excursion;
    c.valid = true;
    if (static_cast<int>(surrogate_candidates_.size()) < cap) {
        surrogate_candidates_.push_back(std::move(c));
        return;
    }
    // Overwrite the oldest so a long excursion cannot grow the buffer.
    std::rotate(surrogate_candidates_.begin(),
                surrogate_candidates_.begin() + 1,
                surrogate_candidates_.end());
    surrogate_candidates_.back() = std::move(c);
}

void AtomicDimer::probeForwardCandidates(const gpr::Coord& from,
                                         const gpr::Coord& step,
                                         const gpr::Coord& orientation,
                                         double radius,
                                         double endpoint_residual)
{
    if (from.size() == 0 || step.size() != from.size()) return;
    if (!(std::isfinite(radius) && radius > 0.0)) return;

    double step_norm_sq = 0.0;
    for (Eigen::Index i = 0; i < step.size(); ++i) {
        const double d = *(step.data() + i);
        step_norm_sq += d * d;
    }
    const double step_norm = std::sqrt(step_norm_sq);
    if (!(std::isfinite(step_norm) && step_norm > 0.0)) return;

    // Continue along the direction the walk was already travelling, at
    // fractions of the remaining trust radius. These geometries are ahead of
    // the endpoint, so a lower-residual, higher-variance one is a strictly
    // better place to spend the call than the endpoint itself.
    static constexpr std::array<double, 2> kFractions{0.5, 1.0};
    for (const double frac: kFractions) {
        const double reach = frac * radius;
        if (!(reach > 0.0)) continue;
        const double scale = reach / step_norm;
        gpr::Coord probe = from;
        for (Eigen::Index i = 0; i < probe.size(); ++i) {
            *(probe.data() + i) =
                *(from.data() + i) + scale * *(step.data() + i);
        }
        // No interatomic clamp here on purpose. isInterAtomicDistanceTooBig
        // clamps in place and also clears the caller's live L-BFGS translation
        // history, so probing through it corrupted the optimizer it exists to
        // inform (measured: 4-34 extra oracle calls per cell). The probe needs
        // no clamp anyway: its reach is already bounded by the trust radius,
        // and a geometry bad enough to matter fails the residual test below.

        gpr::Observation mean_probe;
        mean_probe.R = probe;
        calculateApproximatePotential(mean_probe);
        if (mean_probe.G.rows() == 0 ||
            mean_probe.G.cols() != probe.cols() ||
            !mean_probe.G.row(0).allFinite()) {
            continue;
        }
        gpr::Coord probe_force(1, mean_probe.G.cols());
        probe_force.row(0) = -mean_probe.G.row(0);
        gpr::Coord probe_translated;
        dimer::Dimer probe_dimer(dimer_sep, is_subsystem(atoms_config));
        probe_dimer.translateForce(probe_force, orientation, probe_translated);
        const double probe_residual = probe_translated.norm();
        // Only a forward point the surrogate believes is an improvement is
        // worth a true evaluation; otherwise the endpoint remains the pick.
        if (!std::isfinite(probe_residual) ||
            (std::isfinite(endpoint_residual) &&
             probe_residual > endpoint_residual)) {
            continue;
        }

        variance_probe_scratch_.R = probe;
        calculateApproximateVariance(variance_probe_scratch_);
        const double probe_variance = maxPredictiveForceVariance(
            variance_probe_scratch_.G, ConvergenceNormType::LINF_NORM);
        recordSurrogateCandidate(probe, orientation, probe_variance,
                                 probe_residual, reach);
    }
}

double AtomicDimer::medianInteratomicScale(
    const Eigen::Ref<const Eigen::RowVectorXd>& geometry)
{
    if (geometry.size() % 3 != 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::Index n_atoms = geometry.size() / 3;
    if (n_atoms < 2) return std::numeric_limits<double>::quiet_NaN();
    std::vector<double> pair_d;
    pair_d.reserve(static_cast<std::size_t>(n_atoms * (n_atoms - 1) / 2));
    for (Eigen::Index a = 0; a < n_atoms; ++a) {
        for (Eigen::Index b = a + 1; b < n_atoms; ++b) {
            const double dx = geometry(3 * a) - geometry(3 * b);
            const double dy = geometry(3 * a + 1) - geometry(3 * b + 1);
            const double dz = geometry(3 * a + 2) - geometry(3 * b + 2);
            pair_d.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
        }
    }
    std::nth_element(pair_d.begin(), pair_d.begin() + pair_d.size() / 2,
                     pair_d.end());
    return pair_d[pair_d.size() / 2];
}

int AtomicDimer::selectSurrogateCandidate(double radius,
                                          double endpoint_residual) const
{
    // Max-progress selection: place the oracle call at the FARTHEST point
    // along the walk that the posterior still certifies. Each measurement
    // then maximally extends the data cloud, the data-distance rail advances
    // with it, and the next phase is licensed to travel further: coverage of
    // the reaction path per oracle call is maximised. Requires a calibrated
    // posterior (the classic-profile magnitude prior); with the certification
    // bar the failure mode of pure max-variance selection (buying information
    // at the cost of position) cannot occur, because admissibility already
    // demands both progress and resolution.
    if (surrogate_acquisition_progress_) {
        const bool bounded_p = std::isfinite(radius) && radius > 0.0;
        const bool have_endpoint_p = std::isfinite(endpoint_residual);
        int best_p = -1;
        double best_excursion = -std::numeric_limits<double>::infinity();
        double best_residual = std::numeric_limits<double>::infinity();
        // A pick must promise strictly lower residual than the endpoint,
        // not merely equal: max-excursion among residual-matching candidates
        // is a linear extrapolation along the last step, and the surrogate's
        // far-field residual is optimistic there (measured: picks fired on
        // 27-28 handbacks and evals ROSE 28->35 / 23->35 with two cells
        // timing out). Distance is only the tie-break between candidates
        // that promise the same progress.
        const double progress_margin = 0.9;
        const double force_scale = dimerPosteriorActionForceScale(
            have_endpoint_p ? endpoint_residual : stop_citeria_dimer.force,
            stop_citeria_dimer.force);
        // Certification is data proximity AND resolution. Far from data the
        // posterior variance collapses to the (small) prior variance, so a
        // variance test alone licenses exactly the extrapolated garbage it is
        // meant to exclude (measured: a forward probe at 5e4 excursion passed
        // the variance bar and the search "converged" on a torn-apart
        // geometry in 5 calls). The data-distance rail is the license.
        // Two rails: the walk TRUSTS the surrogate only to the data-distance
        // bound, but a MEASUREMENT anywhere is ground truth, so its license
        // may be wider. Placing the call ahead of the walk extends the data
        // cloud faster than endpoint placement ever can (at the same rail
        // the endpoint IS the farthest admissible point and placement gains
        // nothing, measured: 22 picks, calls unchanged). The measure rail
        // defaults to the walk rail; widening it is the algorithm.
        double dd_max = std::numeric_limits<double>::infinity();
        const double measure_frac = measure_distance_fraction_ > 0.0
                                        ? measure_distance_fraction_
                                        : data_distance_fraction_;
        // The measure rail is anchored on the INTERATOMIC scale of the last
        // measured geometry, not the between-observation spread: the latter
        // starts at the initial displacement (~0.05) and throttles placement
        // exactly in the early phases where reach pays (measured: every pick
        // degenerated to the endpoint). Median pair distance within one
        // geometry is O(bond length) from the first observation.
        if (measure_frac > 0.0 && all_obs.R.rows() >= 1) {
            const double scale =
                medianInteratomicScale(all_obs.R.row(all_obs.R.rows() - 1));
            if (std::isfinite(scale) && scale > 0.0) {
                dd_max = measure_frac * scale;
            }
        }
        for (std::size_t i = 0; i < surrogate_candidates_.size(); ++i) {
            const auto& c = surrogate_candidates_[i];
            if (!c.valid || !std::isfinite(c.excursion)) continue;
            if (bounded_p && c.excursion > radius) continue;
            if (have_endpoint_p &&
                (!std::isfinite(c.residual) ||
                 c.residual > progress_margin * endpoint_residual)) {
                continue;
            }
            if (std::isfinite(c.force_variance) &&
                std::isfinite(force_scale) && force_scale > 0.0 &&
                std::sqrt(std::max(c.force_variance, 0.0)) > force_scale) {
                continue;
            }
            if (std::isfinite(dd_max) &&
                c.positions.size() == all_obs.R.cols()) {
                double min_d_sq = std::numeric_limits<double>::infinity();
                for (Eigen::Index r = 0; r < all_obs.R.rows(); ++r) {
                    double d_sq = 0.0;
                    for (Eigen::Index k = 0; k < c.positions.size(); ++k) {
                        const double d =
                            *(c.positions.data() + k) - all_obs.R(r, k);
                        d_sq += d * d;
                    }
                    min_d_sq = std::min(min_d_sq, d_sq);
                }
                if (std::sqrt(min_d_sq) > dd_max) continue;
            }
            if (c.residual < best_residual ||
                (c.residual == best_residual &&
                 c.excursion > best_excursion)) {
                best_residual = c.residual;
                best_excursion = c.excursion;
                best_p = static_cast<int>(i);
            }
        }
        std::fprintf(stderr,
                     "[ACQ_PROG] candidates=%zu pick=%d excursion=%.4g "
                     "pick_res=%.4g radius=%.4g endpoint_res=%.4g "
                     "scale=%.4g dd_max=%.4g\n",
                     surrogate_candidates_.size(), best_p, best_excursion,
                     best_residual, radius, endpoint_residual, force_scale,
                     dd_max);
        for (std::size_t i = 0; i < surrogate_candidates_.size(); ++i) {
            const auto& c = surrogate_candidates_[i];
            std::fprintf(stderr,
                         "[ACQ_CAND] i=%zu exc=%.4g res=%.4g var=%.4g\n", i,
                         c.excursion, c.residual, c.force_variance);
        }
        return best_p;
    }
    // Max-variance among candidates that do NOT give up progress.
    //
    // Variance alone is the wrong score here, and measurably so: scoring on
    // uncertainty only picked geometries the walk had already moved past,
    // which buys information at the cost of position, and the search then has
    // to re-traverse. Measured on the Hermes fixtures that cost 5 oracle calls
    // across five cells against not acquiring at all. The chain analogue does
    // not have this failure mode because every band image lies on the path;
    // a dimer excursion leaves candidates behind it.
    //
    // The admissible set is therefore candidates whose residual is no worse
    // than the endpoint the walk reached: among those, spend the call where
    // the posterior is least certain. Progress is preserved and the call is
    // still placed informatively. Candidates beyond the trust radius are
    // extrapolation and are excluded first.
    const bool bounded = std::isfinite(radius) && radius > 0.0;
    const bool have_endpoint = std::isfinite(endpoint_residual);
    int best = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < surrogate_candidates_.size(); ++i) {
        const auto& c = surrogate_candidates_[i];
        if (!c.valid || !std::isfinite(c.force_variance)) continue;
        if (bounded && std::isfinite(c.excursion) && c.excursion > radius) {
            continue;
        }
        if (have_endpoint &&
            (!std::isfinite(c.residual) || c.residual > endpoint_residual)) {
            continue;
        }
        if (c.force_variance > best_score) {
            best_score = c.force_variance;
            best = static_cast<int>(i);
        }
    }
    return best;
}

double AtomicDimer::surrogateExcursionRadius() const
{
    // Reuses the band module's scale-free construction: the median pairwise
    // row distance is positively homogeneous of degree 1, so tau * spread
    // rescales with the system and tau stays an O(1) dimensionless constant.
    // Once the region has been anchored its own self-tuned radius is
    // authoritative: it carries the record of how predictive the surrogate has
    // actually been, which a fresh tau * spread would discard every phase.
    if (surrogate_trust_initialized_) {
        const double r = surrogate_trust_.radius();
        if (std::isfinite(r) && r > 0.0) return r;
    }
    if (all_obs.R.rows() < 2) return std::numeric_limits<double>::quiet_NaN();
    const double spread = gpr::medianPairwiseDistance(all_obs.R);
    if (!(std::isfinite(spread) && spread > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return surrogate_excursion_tau_ * spread;
}

int AtomicDimer::pruneObservationsAdaptive(
    const gpr::Observation& query_point)
{
    // Exact block-downdate influence of each observation on the posterior at
    // the current dimer location (the published ChemPhysChem construction,
    // with the search point in place of the NEB band). One minimum-influence
    // row per oracle event: the single-row downdate is exact for one deletion,
    // and batch deletion against a stale influence vector collapses
    // correlated groups (a near-duplicate of a deleted row becomes
    // essential).
    if (!use_adaptive_prune_ || gpr_model == nullptr) return 0;
    const Eigen::Index min_rows = 4;
    if (all_obs.R.rows() <= min_rows) return 0;

    if (query_point.R.rows() < 1) return 0;
    // The query set is the recent trajectory, not one geometry: influence
    // against a single point declares almost every older row disposable, and
    // measured that way the pruner emptied the training set to its floor
    // (298 prunes on hermes_singlet_079, posterior collapse, no
    // convergence). The observation tail IS the recent trajectory, so the
    // current location plus the last few measured rows form the query.
    const Eigen::Index tail =
        std::min<Eigen::Index>(8, all_obs.R.rows());
    gpr::Coord query;
    query.resize(1 + tail, query_point.R.cols());
    query.row(0) = query_point.R.row(0);
    for (Eigen::Index t = 0; t < tail; ++t) {
        query.row(1 + t) = all_obs.R.row(all_obs.R.rows() - 1 - t);
    }

    Eigen::VectorXd influence;
    if (!gpr_model->observationBandInfluence(all_obs, query, influence)) {
        return 0;
    }
    if (influence.size() != all_obs.R.rows()) return 0;
    const double noise_sigma =
        std::sqrt(std::max(gpr_model->getLikGaussian().getSigma2(), 0.0));
    if (!(noise_sigma > 0.0) || !std::isfinite(noise_sigma)) return 0;

    Eigen::Index r_min = -1;
    double v_min = std::numeric_limits<double>::infinity();
    for (Eigen::Index r = 0; r < influence.size(); ++r) {
        if (influence(r) < v_min) {
            v_min = influence(r);
            r_min = r;
        }
    }
    if (r_min < 0 || !(v_min < noise_sigma)) return 0;

    const Eigen::Index last = all_obs.R.rows() - 1;
    for (Eigen::Index r = r_min; r < last; ++r) {
        all_obs.R.row(r) = all_obs.R.row(r + 1);
        all_obs.G.row(r) = all_obs.G.row(r + 1);
        all_obs.E(r, 0) = all_obs.E(r + 1, 0);
    }
    all_obs.R.conservativeResize(last, all_obs.R.cols());
    all_obs.G.conservativeResize(last, all_obs.G.cols());
    all_obs.E.conservativeResize(last, 1);
    markObservedDataChanged();
    log_man << "Pruned observation row " << r_min << " (influence " << v_min
            << " under noise sigma " << noise_sigma << "); " << last
            << " rows remain.\n";
    return 1;
}

void AtomicDimer::updateSurrogateTrustFromPhase(double measured_residual)
{
    // Anchor once on the training spread, then let the TREGO ratio drive it.
    if (!surrogate_trust_initialized_ && all_obs.R.rows() >= 2) {
        const double spread = gpr::medianPairwiseDistance(all_obs.R);
        if (std::isfinite(spread) && spread > 0.0) {
            gpr::ScaleFreeTrustConfig cfg;
            cfg.tau = surrogate_excursion_tau_;
            // The radius may never shrink below the geometry's own step scale.
            // The module default floor is 1e-6, which is an absolute length and
            // so no floor at all for a molecule: repeated shrinks drove the
            // radius under the per-step displacement and every proposal then
            // exceeded it, clamping the walk to one inner iteration. Anchoring
            // the floor on the same median spread keeps it scale-free.
            cfg.radius_floor = surrogate_excursion_radius_fraction_ * spread;
            surrogate_trust_ = gpr::ScaleFreeTrustRegion(cfg);
            surrogate_trust_.initFromTrainingSpread(spread);
            surrogate_trust_initialized_ = true;
        }
    }
    if (!surrogate_trust_initialized_) return;
    // The anchor spread is degenerate (a handful of rows around the initial
    // displacement); as observations accumulate the true training spread grows
    // by orders of magnitude, and the radius floor rises with it.
    if (all_obs.R.rows() >= 2) {
        const double spread_now = gpr::medianPairwiseDistance(all_obs.R);
        surrogate_trust_.refreshTrainingSpread(
            spread_now, surrogate_excursion_radius_fraction_);
    }
    if (!std::isfinite(phase_entry_residual_) ||
        !std::isfinite(phase_predicted_residual_) ||
        !std::isfinite(measured_residual)) {
        return;
    }
    // Improvements, not residuals: rho compares how much the true potential
    // actually dropped against how much the surrogate said it would.
    const double predicted_change =
        phase_entry_residual_ - phase_predicted_residual_;
    const double actual_change = phase_entry_residual_ - measured_residual;

    // A prediction of no improvement carries no information about how
    // predictive the surrogate is, and rho is undefined against it. The band
    // module's convention is to treat that as rho = 0 and shrink, which is
    // wrong here: near convergence the predicted improvement is small by
    // construction (the residual already is), so shrinking on it collapses the
    // radius exactly where the walk needs room. Measured: the radius halved
    // every phase until every step exceeded it, and three cells that converge
    // without adaptation stopped converging, with 61-71 single-inner-iteration
    // outers. Below the convergence tolerance the phase is uninformative and
    // the radius is left alone.
    if (!(std::abs(predicted_change) > stop_citeria_dimer.force)) {
        log_man << "Surrogate trust radius held at "
                << surrogate_trust_.radius()
                << ": predicted improvement " << predicted_change
                << " is under the convergence tolerance "
                << stop_citeria_dimer.force << ", so rho is undefined.\n";
        phase_entry_residual_ = std::numeric_limits<double>::quiet_NaN();
        phase_predicted_residual_ = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    const double radius =
        surrogate_trust_.updateRadiusFromRho(actual_change, predicted_change);
    log_man << "Surrogate trust radius -> " << radius
            << " (predicted improvement " << predicted_change
            << ", realized " << actual_change << ").\n";
    phase_entry_residual_ = std::numeric_limits<double>::quiet_NaN();
    phase_predicted_residual_ = std::numeric_limits<double>::quiet_NaN();
}

bool AtomicDimer::isAtomsConfigurationCorrect()
{
    bool res = true;

    if (atoms_config.atoms_froz_active.type.size() == 0) {
        res = false;
    }
    if (atoms_config.atoms_mov.positions.size() ==
        atoms_config.positions.size()) {
        res = true;
    }

    return res;
}

void AtomicDimer::updateLocation(const gpr::Coord orient,
                                 const gpr::Coord& middle_point,
                                 gpr::Coord& new_point)
{
    new_point = middle_point + orient * dimer_sep;
}

bool AtomicDimer::isFinalConvergenceReached(
    const gpr::Observation& middle_point, const double stop_criteria)
{
    const double max_value = forceNormForConvergence(middle_point);

    if (max_value < stop_criteria) return true;
    log_man << "Current Max is " << max_value;
    if (project_rigid_modes_for_convergence_ && middle_point.G.rows() > 0) {
        const double raw_value =
            forceNormForConvergence(middle_point.G.row(0));
        if (std::isfinite(raw_value) && raw_value != max_value) {
            log_man << " (raw including rigid gauge modes " << raw_value
                    << ")";
        }
    }
    log_man << "\n";

    return false;
}

double AtomicDimer::forceNormForConvergence(
    const Eigen::Ref<const Eigen::RowVectorXd>& gradient) const
{
    if (gradient.size() == 0 || !gradient.allFinite())
        return std::numeric_limits<double>::infinity();

    switch (convergence_force_norm) {
        case ConvergenceNormType::LINF_NORM:
            return gradient.cwiseAbs().maxCoeff();
        case ConvergenceNormType::MAX_FORCE_ON_ATOM: {
            if (gradient.size() % 3 != 0)
                return std::numeric_limits<double>::infinity();
            const Eigen::Index num_atoms = gradient.size() / 3;
            Eigen::Map<
                const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>
                forces(gradient.data(), num_atoms, 3);
            return forces.rowwise().norm().maxCoeff();
        }
        case ConvergenceNormType::L2_NORM:
        default:
            return gradient.norm();
    }
}

double AtomicDimer::forceNormForConvergence(
    const Eigen::Ref<const Eigen::RowVectorXd>& positions,
    const Eigen::Ref<const Eigen::RowVectorXd>& gradient) const
{
    if (!project_rigid_modes_for_convergence_ ||
        is_subsystem(atoms_config) || positions.size() != gradient.size() ||
        positions.size() == 0 || positions.size() % 3 != 0 ||
        !positions.allFinite()) {
        return forceNormForConvergence(gradient);
    }
    gpr::Coord geometry(1, positions.size());
    geometry.row(0) = positions;
    Eigen::VectorXd projected = gradient.transpose();
    dimer::project_out_rot_trans_with_feedback(geometry, projected);
    const Eigen::RowVectorXd projected_row = projected.transpose();
    return forceNormForConvergence(projected_row);
}

double AtomicDimer::forceNormForConvergence(const gpr::Observation& obs) const
{
    if (obs.R.rows() < 1 || obs.G.rows() < 1 ||
        obs.R.cols() != obs.G.cols()) {
        return std::numeric_limits<double>::infinity();
    }
    return forceNormForConvergence(obs.R.row(0), obs.G.row(0));
}

bool AtomicDimer::surrogateClaimIsSupported(
    const gpr::Observation& middle_point, const gpr::Coord& orient,
    double claimed_force)
{
    if (!surrogate_claim_gate_) return true;
    if (gpr_model == nullptr || !std::isfinite(claimed_force)) return true;
    gpr::Observation probe;
    probe.R = middle_point.R;
    gpr::Coord image1;
    updateLocation(orient, middle_point.R, image1);
    gpr::field::appendRows(probe.R, image1);
    calculateApproximateVariance(probe);
    if (probe.G.rows() < 1 || probe.G.cols() != middle_point.R.cols())
        return true;
    // calculateApproximateVariance leaves per-component gradient variance in
    // probe.G; the spread on the force is its largest standard deviation.
    double max_var = 0.0;
    for (Eigen::Index j = 0; j < probe.G.cols(); ++j) {
        const double v = probe.G(0, j);
        if (std::isfinite(v)) max_var = std::max(max_var, v);
    }
    if (!(max_var > 0.0)) return true;
    const double spread = std::sqrt(max_var);
    return claimed_force >= spread;
}

double AtomicDimer::surrogateForceTolerance(
    const gpr::Observation& oracle_middle_point) const
{
    const double floor = stop_citeria_dimer.force * 0.1;
    double divisor = divisor_stop_criteria_gpr;
    // Depth is earned, not granted: a lie shrinks the depth immediately,
    // but a calibrated handback only doubles it back toward the configured
    // maximum. A memoryless throttle two-cycles -- lie, shallow honest
    // phase, instant reset to full depth, overshoot, lie -- and the
    // alternating anchors (2 -> 8 -> 1.8 -> 9 on the tail cell) burn a
    // phase pair per sawtooth for the whole approach.
    if (adaptive_depth_ && std::isfinite(effective_divisor_)) {
        divisor = std::max(10.0, std::min(divisor, effective_divisor_));
    }
    if (!(std::isfinite(divisor) && divisor > 0.0)) {
        return floor;
    }
    // The classic walk uses the published documented threshold: 1/divisor of
    // the SMALLEST accurate force obtained so far, which is monotone. The
    // current-anchor form loosens after a bad handback (anchor 20 licenses
    // a threshold of 2), so shallow spike measurements feed themselves --
    // measured as the alternating spike/recover anchors worth ~6 calls per
    // cell. Under the monotone threshold a spike cannot loosen anything:
    // the next walk must relax the surrogate at least as deep as the best
    // point ever seen before it may measure.
    if (classic_surrogate_walk_ && monotone_surrogate_threshold_) {
        const double best = bestMidpointForceNorm();
        if (std::isfinite(best) && best > 0.0) {
            // The surrogate cannot certify a force below its own noise
            // scale, so the monotone threshold is floored there as well:
            // best/10 alone drops below sqrt(sigma_n^2) once the search
            // nears convergence, the inner walk then exhausts its full
            // iteration budget unable to meet it, and every handback is a
            // noise-level point (measured: 47 of 69 phases ended on
            // max-iterations with the anchor oscillating in the
            // 0.01-0.09 band for 30+ phases on the reference straggler).
            double noise_floor = 0.0;
            if (gpr_model != nullptr) {
                const double sigma2 = gpr_model->getLikGaussian().getSigma2();
                if (std::isfinite(sigma2) && sigma2 > 0.0) {
                    noise_floor = std::sqrt(sigma2);
                }
            }
            return std::max({best / divisor, noise_floor, floor});
        }
    }
    const double force = surrogateForceMetric(oracle_middle_point);
    if (!std::isfinite(force)) return floor;
    return std::max(force / divisor, floor);
}

double AtomicDimer::surrogateForceMetric(
    const Eigen::Ref<const Eigen::RowVectorXd>& positions,
    const Eigen::Ref<const Eigen::RowVectorXd>& gradient) const
{
    // The published loop measures the relaxation phase on the largest force
    // component and reserves the vector norm for the final criterion on the
    // true surface. Both sides of the inner comparison have to use the same
    // metric, so the anchor that sets the tolerance is measured here too.
    if (!published_surrogate_force_metric_)
        return forceNormForConvergence(positions, gradient);
    if (gradient.size() == 0 || !gradient.allFinite())
        return std::numeric_limits<double>::infinity();
    return gradient.cwiseAbs().maxCoeff();
}

double AtomicDimer::surrogateForceMetric(const gpr::Observation& obs) const
{
    if (obs.R.rows() < 1 || obs.G.rows() < 1 ||
        obs.R.cols() != obs.G.cols()) {
        return std::numeric_limits<double>::infinity();
    }
    return surrogateForceMetric(obs.R.row(0), obs.G.row(0));
}

void AtomicDimer::noteMidpointOracleForce(const gpr::Observation& midpoint)
{
    const double force = forceNormForConvergence(midpoint);
    if (std::isfinite(force) && force > 0.0)
        best_midpoint_force_ = std::min(best_midpoint_force_, force);
}

double AtomicDimer::bestObservedForceNorm() const
{
    // Every row, including the structural image-1 companions: the EMD-near
    // oracle skip asks whether any observation already sits at a lower force
    // than the probe, and a companion row answers that question as well as a
    // midpoint does.
    double best = std::numeric_limits<double>::infinity();
    for (Eigen::Index row = 0; row < all_obs.G.rows(); ++row) {
        if (row < all_obs.R.rows()) {
            best = std::min(best, forceNormForConvergence(
                                      all_obs.R.row(row), all_obs.G.row(row)));
        }
    }
    return best;
}

double AtomicDimer::bestMidpointForceNorm() const
{
    // Midpoints alone. The monotone surrogate threshold is a fraction of the
    // best force the search has actually achieved at a candidate, and the
    // convergence criterion applies to midpoints only. A companion row sits
    // one dimer separation off a midpoint; one landing at a low force pins
    // the threshold at a tenth of a value no midpoint will reach, and every
    // later phase then exhausts its inner budget and hands back an unrelaxed
    // geometry. Measured on doublet/093: 34 accurate calls under the
    // published threshold form against 98 under the monotone form.
    return best_midpoint_force_;
}

bool AtomicDimer::isRotationalConvergenceReached(const gpr::Coord& orient,
                                                 gpr::Observation& middle_point)
{
    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    gpr::Coord F_rot;
    gpr::Coord G01_loc;
    bool is_convergence_rached = false;

    G01_loc = middle_point.G;
    gpr::field::appendRows(G01_loc, image1.G);

    dimer.rotateForce(G01_loc, orient, F_rot);

    double omega = dimer.estimateRotationalAngle(orient, G01_loc, F_rot);

    if (omega <= stop_citeria_dimer.angle_rotation)
        is_convergence_rached = true;
    else
        is_convergence_rached = false;

    return is_convergence_rached;
}

bool AtomicDimer::isApproximateRotationalConvergenceReached(
    const gpr::Coord& orient, const gpr::Observation& approx_obs,
    const double stop_criteria)
{
    if (stop_criteria <= 0.0 || !std::isfinite(stop_criteria)) return false;
    if (orient.rows() != 1 || orient.cols() == 0) return false;
    if (approx_obs.G.rows() < 2 || approx_obs.G.cols() != orient.cols())
        return false;
    if (!orient.allFinite() || !approx_obs.G.allFinite()) return false;

    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    gpr::Coord F_rot;
    dimer.rotateForce(approx_obs.G, orient, F_rot);
    const double omega =
        dimer.estimateRotationalAngle(orient, approx_obs.G, F_rot);

    return std::isfinite(omega) && omega <= stop_criteria;
}

bool AtomicDimer::rotateDimer(const double stop_criteria, gpr::Coord& orient,
                              gpr::LBFGSInfo& rot_info,
                              gpr::Observation& middle_point,
                              gpr::Observation& approx_obs)
{
    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    gpr::Observation observed{
        middle_point};  // observed coordinates, energy and gradient of
                        // the middle point and the image 1
                        // For starters it can just be the approx_obs
    gpr::Observation reduced_obs;
    gpr::Coord orient_old;
    double curv_dummy = 0;  // dummy variable
    bool terminate_loop = false;

    // if necessary, rotate the dimer and re-calculate approximated energy and
    // gradient at image 1
    orient_old = orient;

    bool used_hssvd_trial_evaluator = false;
    // The classic walk evaluates the GP at the actual rotated image, the
    // published way; the HVP secant shortcut approximates that evaluation
    // with a quadratic model whose error at small N steers the rotation.
    const bool can_use_hssvd_trial_evaluator =
        !classic_surrogate_walk_ &&
        gpr_model != nullptr && gpr_model->hasReusableHssvdPosterior() &&
        middle_point.R.rows() == 1 && middle_point.R.cols() > 0 &&
        approx_obs.G.rows() >= 1 &&
        approx_obs.G.cols() == middle_point.R.cols() &&
        approx_obs.E.rows() >= 1 && approx_obs.E.cols() >= 1 &&
        approx_obs.G.row(0).allFinite() && approx_obs.E.allFinite();
    if (can_use_hssvd_trial_evaluator) {
        gpr::GaussianProcessRegression::PreparedHssvdHessianVector
            prepared_hssvd;
        const bool have_prepared_hssvd =
            gpr_model->prepareMeanHessianVectorHssvd(middle_point.R,
                                                     prepared_hssvd);
        auto apply_hssvd_hvp = [&](const Eigen::VectorXd& dx,
                                   Eigen::VectorXd& hv) -> bool {
            if (have_prepared_hssvd)
                return gpr_model->applyMeanHessianVectorHssvd(prepared_hssvd,
                                                              dx, hv);
            return gpr_model->calculateMeanHessianVectorHssvd(middle_point.R,
                                                              dx, hv);
        };
        auto image1_evaluator = [&](gpr::Observation& candidate) -> bool {
            if (candidate.R.rows() != 1 ||
                candidate.R.cols() != middle_point.R.cols() ||
                !candidate.R.allFinite())
                return false;
            const Eigen::VectorXd dx =
                (candidate.R.row(0) - middle_point.R.row(0)).transpose();
            if (dx.size() != middle_point.R.cols() || !dx.allFinite())
                return false;

            Eigen::VectorXd hv_midpoint;
            if (!apply_hssvd_hvp(dx, hv_midpoint) ||
                hv_midpoint.size() != middle_point.R.cols() ||
                !hv_midpoint.allFinite())
                return false;
            Eigen::VectorXd hv_candidate;
            if (!gpr_model->calculateMeanHessianVectorHssvd(candidate.R, dx,
                                                            hv_candidate) ||
                hv_candidate.size() != middle_point.R.cols() ||
                !hv_candidate.allFinite())
                return false;

            const Eigen::VectorXd g0 = approx_obs.G.row(0).transpose();
            const Eigen::VectorXd secant_hv =
                0.5 * (hv_midpoint + hv_candidate);
            candidate.G.resize(1, middle_point.R.cols());
            candidate.G.row(0) = (g0 + secant_hv).transpose();
            candidate.E.resize(1, 1);
            candidate.E(0, 0) =
                approx_obs.E(0, 0) + g0.dot(dx) + 0.5 * dx.dot(secant_hv);
            return candidate.G.allFinite() && candidate.E.allFinite();
        };

        gpr::Observation trial_observed{middle_point};
        gpr::Coord trial_orient = orient;
        double trial_curv = 0.0;
        gpr::LBFGSInfo trial_rot_info = rot_info;
        const dimer::Dimer::RotationStepResult result =
            dimer.rotateWithImage1Evaluator(
                middle_point.R, orient_old, approx_obs.G, stop_criteria, false,
                image1_evaluator, trial_rot_info, trial_orient, trial_curv,
                trial_observed);
        if (result != dimer::Dimer::RotationStepResult::EvaluationFailed) {
            observed = trial_observed;
            orient = trial_orient;
            curv_dummy = trial_curv;
            rot_info = trial_rot_info;
            used_hssvd_trial_evaluator = true;
        }
    }

    if (!used_hssvd_trial_evaluator) {
        dimer.rotate(middle_point.R, orient_old, approx_obs.G, POTENTIAL_GP,
                     stop_criteria, false, all_obs, gpr_model, rot_info, orient,
                     curv_dummy, observed);
    }

    if (observed.R.size() != 0) {
        // NOTE: inline updateLocation for image 1
        for (gpr::Index_t n = 0; n < approx_obs.R.cols(); ++n) {
            approx_obs.R(1, n) =
                middle_point.R(0, n) + orient(0, n) * dimer_sep;
        }

        // PERF: This copy is unnecessary — we extract a single row into
        // reduced_obs only because calculatePotential() requires a full
        // Observation. Could be avoided by adding a row-index overload.
        gpr::field::appendRow(reduced_obs.R, approx_obs.R, 1);

        // G and E are also copied for the Observation interface
        gpr::field::appendRow(reduced_obs.G, approx_obs.G, 1);
        reduced_obs.E.resize(1, 1);
        reduced_obs.E(0, 0) = approx_obs.E(0, 1);

        calculateApproximatePotential(reduced_obs);

        for (gpr::Index_t j = 0; j < approx_obs.R.cols(); ++j) {
            approx_obs.R(1, j) = reduced_obs.R(0, j);
            approx_obs.G(1, j) = reduced_obs.G(0, j);
        }
        approx_obs.E(0, 1) = reduced_obs.E(0, 0);

        terminate_loop =
            checkRotationalConvergence(orient, orient_old, stop_criteria);
    } else {
        terminate_loop = true;
        log_man << "Dimer rotation converged (omega < T_anglerot); "
                   "skipping image-1 update\n";
    }

    return terminate_loop;
}

bool AtomicDimer::checkRotationalConvergence(const gpr::Coord& orient,
                                             const gpr::Coord& orient_old,
                                             const double stop_criteria)
{
    if (acos(Eigen::Map<const Eigen::VectorXd>(orient.data(), orient.size())
                 .dot(Eigen::Map<const Eigen::VectorXd>(
                     orient_old.data(), orient_old.size()))) < stop_criteria) {
        return true;
    }
    return false;
}

bool AtomicDimer::isRotationCurvatureInformative(
    const double curvature) const noexcept
{
    return std::isfinite(curvature) && curvature < 0.0;
}

double AtomicDimer::exactEmdDuplicateThreshold(
    const gpr::Coord& query) const noexcept
{
    if (query.size() == 0 || !query.allFinite())
        return std::sqrt(std::numeric_limits<double>::epsilon());
    return std::sqrt(std::numeric_limits<double>::epsilon()) *
           std::max(1.0, query.norm());
}

void AtomicDimer::translateDimer(const gpr::Observation& middle_point,
                                 const gpr::Coord& orient,
                                 const gpr::Observation& approx_obs,
                                 const double curvature,
                                 gpr::LBFGSInfo& trans_info, gpr::Coord& R_new)
{
    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    gpr::Coord G01_approx_negative;

    gpr::field::appendRow(G01_approx_negative, approx_obs.G, 0);
    G01_approx_negative *= -1.;

    dimer.translate(middle_point.R, orient, G01_approx_negative, curvature,
                    transition_param, trans_info, R_new);
}

bool AtomicDimer::updateActiveFrozenAtoms(const gpr::Coord& R_new,
                                          gpr::LBFGSInfo& rot_info,
                                          gpr::LBFGSInfo& trans_info)
{
    aux::ProblemSetUp setup;
    bool atoms_were_updated = false;

    if (debug_level == DEBUG_L1 || debug_level == DEBUG_L2 ||
        debug_level == DEBUG_L3) {
        log_man << "Frozen:: "
                << atoms_config.atoms_froz_active.positions.size()
                << " active, "
                << atoms_config.atoms_froz_inactive.positions.size()
                << " inactive\n"
                << "Moving:: " << atoms_config.atoms_mov.positions.size()
                << " Total:: " << atoms_config.positions.size() << "\n";
    }

    if (std::isfinite(actdist_fro)) {
        atoms_were_updated =
            setup.activateFrozenAtoms(R_new, actdist_fro, atoms_config);
        active_frozen_count_ = static_cast<gpr::Index_t>(
            atoms_config.atoms_froz_active.positions.cols() / 3);
        if (atoms_were_updated) {
            ++active_set_change_count_;
            if (profile_phase_timing_) {
                log_man << "Active-frozen-set change #"
                        << active_set_change_count_ << ": now "
                        << active_frozen_count_ << " active frozen atoms.\n";
            }
            log_man << "More frozen atoms activated. Syncing GPR.\n";

            // Keep the GPR model descriptor tables aligned with the
            // active/frozen atom partition used by the dimer.
            gpr_model->updateConfiguration(atoms_config);

            // The optimizer histories depend on the active coordinate
            // subspace and are reset when that subspace changes.
            rot_info.clear();
            trans_info.clear();

            // Hyperparameters are re-optimized after the configuration is
            // synchronized in performRotationAndTranslationWithGPR.
        }
    }
    return atoms_were_updated;
}

bool AtomicDimer::limitTranslation(const gpr::Coord& R,
                                   gpr::LBFGSInfo& trans_info,
                                   gpr::Coord& R_new)
{
    aux::Distance distance;
    gpr::FieldMatrixd R_diff;
    gpr::FieldMatrixd dist;
    gpr::FieldMatrixd step_length_atomwise;
    double tmp = 0.;
    double step_coeff = 0.;
    gpr::FieldMatrixd steplength_atomwise_limit;
    bool step_length_is_larger_than_limit = false;

    R_diff = R_new - R;

    // atom-wise step lengths
    step_length_atomwise.resize(R.rows(), R.cols() / 3);
    step_length_atomwise.setZero();
    for (gpr::Index_t i = 0; i < R_new.rows(); ++i) {
        for (gpr::Index_t j = 0; j < R_new.cols(); j += 3) {
            double x = R_new(i, j) - R(i, j);
            double y = R_new(i, j + 1) - R(i, j + 1);
            double z = R_new(i, j + 2) - R(i, j + 2);
            *(step_length_atomwise.data() + j / 3) +=
                sqrt(x * x + y * y + z * z);
        }
    }

    distance.mindist_interatomic(R, atoms_config, dist);
    steplength_atomwise_limit.resize(1, dist.size());
    tmp = 0.5 * (1. - ratio_at_limit);
    for (gpr::Index_t n = 0; n < steplength_atomwise_limit.size(); ++n) {
        *(steplength_atomwise_limit.data() + n) = tmp * *(dist.data() + n);
    }

    for (gpr::Index_t n = 0; n < steplength_atomwise_limit.size(); ++n) {
        if (*(step_length_atomwise.data() + n) >
            0.99 * *(steplength_atomwise_limit.data() + n)) {
            step_length_is_larger_than_limit = true;
            break;
        }
    }

    if (step_length_is_larger_than_limit) {
        step_coeff = std::numeric_limits<double>::max();
        for (gpr::Index_t n = 0; n < steplength_atomwise_limit.size(); ++n) {
            tmp = *(steplength_atomwise_limit.data() + n) /
                  *(step_length_atomwise.data() + n);
            if (tmp < step_coeff) {
                step_coeff = tmp;
            }
        }
        step_coeff *= 0.99;

        R_new = R + (R_new - R) * step_coeff;

        trans_info.clear();
    }

    return step_length_is_larger_than_limit;
}

AtomicDimer::InterAtomicTrustDistance
AtomicDimer::evaluateInterAtomicTrustDistance(const gpr::Coord& R_new,
                                              const gpr::Coord& R_all) const
{
    InterAtomicTrustDistance trust;
    aux::Distance distance;
    gpr::FieldMatrixd dist;
    if (early_params._use_adaptive_threshold) {
        const int num_data_points = static_cast<int>(all_obs.E.size());

        const double t_min = early_params._adaptive_t_min;
        const double delta_t_explore = early_params._adaptive_delta_explore;
        const int n_half = std::max(1, early_params._adaptive_half_life);

        const double k = std::log(2.0) / n_half;
        const double earned_thresh =
            t_min + delta_t_explore * (1.0 - std::exp(-k * num_data_points));

        const double num_atoms = std::max(
            1.0, static_cast<double>(atoms_config.atoms_mov.type.size()));
        const double adaptive_A = early_params._adaptive_A;
        const double adaptive_floor = early_params._adaptive_floor;
        const double physical_limit =
            std::max(adaptive_floor, adaptive_A / std::sqrt(num_atoms));

        trust.threshold = std::min(earned_thresh, physical_limit);

    } else {
        trust.threshold = early_params._threshold;
    }
    // Narrowed while the outer acceptance test is rejecting phases.
    trust.threshold *= outer_trust_scale_;
    // Now get the actual distance
    switch (early_params._dist_metric) {
        case DistanceMetricType::MAX_1D_LOG: {
            distance.dist_max1Dlog(R_new, R_all, atoms_config, dist);
            trust.threshold = fabs(log(ratio_at_limit));
            break;
        }
        case DistanceMetricType::EMD: {
            distance.dist_emd(R_new, R_all, atoms_config, dist);
            break;
        }
        case DistanceMetricType::RMSD: {
            distance.dist_rmsd(R_new, R_all, atoms_config, dist);
            break;
        }
        default:
            throw("Shouldn't be here");
    }
    trust.distance = dist.minCoeff();
    return trust;
}

bool AtomicDimer::isInterAtomicDistanceTooBig(const gpr::Coord& R_new,
                                              const gpr::Coord& R_all,
                                              gpr::Index_t& num_es1)
{
    const InterAtomicTrustDistance trust =
        evaluateInterAtomicTrustDistance(R_new, R_all);
    const bool res = trust.distance > trust.threshold;

    if (res) {
        ++num_es1;
    }

    log_man << "NOTE: got " << trust.distance << " compared to "
            << trust.threshold << ".\n";
    return res;
}

bool AtomicDimer::projectInterAtomicTrustBoundary(const gpr::Coord& R_current,
                                                  const gpr::Coord& R_trial,
                                                  const gpr::Coord& R_all,
                                                  gpr::Coord& R_projected) const
{
    const InterAtomicTrustDistance trial_trust =
        evaluateInterAtomicTrustDistance(R_trial, R_all);
    if (!std::isfinite(trial_trust.distance) ||
        !(trial_trust.distance > trial_trust.threshold)) {
        R_projected = R_trial;
        return false;
    }

    const InterAtomicTrustDistance current_trust =
        evaluateInterAtomicTrustDistance(R_current, R_all);
    if (!std::isfinite(current_trust.distance) ||
        current_trust.distance > current_trust.threshold) {
        R_projected = R_current;
        return false;
    }

    gpr::TrustRadius trust_policy;
    trust_policy.setTrainingData(R_all);
    trust_policy.setAtomsConfiguration(atoms_config);
    trust_policy.setDistanceMetric(early_params._dist_metric);
    const Eigen::VectorXd current = R_current.row(0).transpose();
    const Eigen::VectorXd trial = R_trial.row(0).transpose();
    Eigen::VectorXd projected;
    if (!trust_policy.projectLineToTrustBoundary(
            current, trial, trial_trust.threshold, projected)) {
        R_projected = R_current;
        return false;
    }
    R_projected.resize(1, projected.size());
    R_projected.row(0) = projected.transpose();
    return true;
}

gpr::Index_t AtomicDimer::getNumEvaluations()
{
    // size(E_all,1) - N_obs_init
    return (gpr::Index_t)(all_obs.E.rows() - N_obs_init);
}

void AtomicDimer::checkIfMaxIterReachedAndPrintWarning(
    const gpr::Index_t iter_counter, const gpr::Index_t iter_limit,
    const std::string& message)
{
    // Call sites pass the post-loop counter of a `for (i = 0; i < limit;
    // ++i)` loop: exhaustion leaves it AT the limit, a final-iteration
    // convergence break leaves it at limit - 1.
    if (iter_counter == iter_limit) {
        log_man << "WARNING: Maximum number of iterations " << iter_counter
                << " is reached during the " << message << ".\n";
    }
}

void AtomicDimer::defineStartPath(
    const gpr::Coord& R_latest_conv, const gpr::Coord& orient_latest_conv,
    const gpr::Coord& orient_init_gpr, const gpr::Index_t outer_iter_idx,
    gpr::Coord& R_previous, gpr::Coord& orient_previous,
    gpr::Observation& middle_point, gpr::Coord& orient)
{
    if (outer_iter_idx < num_bigiter_initloc) {
        middle_point.R = middle_point_init.R;
        orient = orient_init_gpr;
        log_man << "Started relaxation phase from the initial location.\n";
        return;
    }

    const bool has_latest_converged_dimer = R_latest_conv.size() != 0;
    // Only a RELAXED phase records a stop point: the iteration-budget,
    // non-finite-curvature, geometry-cycle and interatomic-rail stops leave
    // it untouched, so a failed phase never restarts at its own failure
    // geometry with an unchanged model (that chaining is a deterministic
    // fixed point -- measured as an anchor repeating verbatim for eight
    // phases to the wall cap).
    const bool has_stored_stop_point = R_previous.size() != 0;

    // Under assume_many_iterations the reference implementation never
    // continues from a stored stop point: every phase re-enters at the
    // latest converged dimer. Chaining from wherever the previous phase
    // happened to stop lets a bad excursion seed the next phase, and the
    // measured anchor force then climbs across early phases instead of
    // descending. The stored stop point governs only when the caller has
    // not declared many iterations.
    // The published implementation records the surrogate-relaxed midpoint in
    // R_latest_conv and re-enters from it. This tree reserves R_latest_conv
    // for oracle-confirmed convergence (asserted by
    // SurrogateConvergenceDoesNotAcceptDimerBeforeOracleForce) and stores the
    // relaxed midpoint in R_previous instead, so the published continuation
    // is the oracle-confirmed dimer when one exists and the last supported
    // relaxed midpoint otherwise. Without the second case the many-iteration
    // path had nothing to chain until the first true convergence.
    if (assume_many_iterations && !has_latest_converged_dimer &&
        has_stored_stop_point) {
        middle_point.R = R_previous;
        orient = orient_previous;
        R_previous.resize(0, 0);
        orient_previous.resize(0, 0);
        log_man << "Started relaxation phase from the last relaxed midpoint.\n";
    } else if (assume_many_iterations && has_latest_converged_dimer) {
        middle_point.R = R_latest_conv;
        orient = orient_latest_conv;
        R_previous.resize(0, 0);
        orient_previous.resize(0, 0);
        log_man << "Started relaxation phase from the latest converged "
                   "dimer.\n";
    } else if (has_stored_stop_point && !assume_many_iterations) {
        middle_point.R = R_previous;
        orient = orient_previous;
        log_man << "Started relaxation phase from the stored stop point.\n";
        R_previous.resize(0, 0);
        orient_previous.resize(0, 0);
    } else if (has_latest_converged_dimer) {
        middle_point.R = R_latest_conv;
        orient = orient_latest_conv;
        log_man << "Started relaxation phase from the latest converged "
                   "dimer.\n";
    } else {
        middle_point.R = middle_point_init.R;
        orient = orient_init_gpr;
        log_man << "Started relaxation phase from the initial location.\n";
    }
}

double AtomicDimer::performRotationAndTranslationWithGPR(
    const double stop_dimer_gp, gpr::Observation& middle_point,
    gpr::Coord& orient, gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
    gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
    gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
    const size_t& outer_iter_idx, bool& require_midpoint_oracle,
    DimerSurrogateActionCertificate* first_action,
    bool stop_after_first_action)
{
    (void)outer_iter_idx;
    (void)R_latest_conv;
    (void)orient_latest_conv;
    //    gpr::LBFGSInfo rot_info;               // Information on rotation
    //    gpr::LBFGSInfo trans_info;           // Information on translation
    gpr::LBFGSInfo rot_info;
    gpr::LBFGSInfo trans_info;
    gpr::Observation approx_obs;
    gpr::Coord temp;
    gpr::Index_t inner_iter;
    double curvature = 0.;
    // The published loop measures every phase endpoint. Without this the
    // variance skip can decline the call at a re-visited geometry (low
    // posterior variance near data), and the outer loop spins on the
    // surrogate without ever consulting the oracle.
    // The classic walk measures every phase end unconditionally. With the
    // pre-oracle EMD-near skip selected, a handback the training set already
    // holds at EMD resolution is filled from the posterior instead: the
    // admission gate would reject the measured row anyway, so the call buys
    // nothing, and final convergence still demands an oracle certificate.
    require_midpoint_oracle =
        classic_surrogate_walk_ && !variance_gate_.pre_oracle_emd_near_skip &&
        !(variance_gate_.accept_tau > 0.0 ||
          variance_gate_.accept_tau_relative > 0.0);
    DimerSurrogateActionCertificate* action_sink = first_action;
    if (action_sink == nullptr && outer_iter_idx == 0)
        action_sink = &first_surrogate_action_;
    if (action_sink != nullptr) *action_sink = {};
    const auto record_first_action =
        [&](DimerSurrogateActionTermination termination, double action_curvature,
            DimerProposalGlobalizationAction proposal_action,
            DimerResidualGlobalizationAction residual_action) {
            if (action_sink == nullptr || action_sink->valid) return;
            action_sink->termination = termination;
            action_sink->proposal_action = proposal_action;
            action_sink->residual_action = residual_action;
            action_sink->mode = orient;
            action_sink->curvature = action_curvature;
            action_sink->rotation_tolerance =
                stop_citeria_gpr.angle_rotation;
            action_sink->force_norm = convergence_force_norm;
            action_sink->valid =
                termination != DimerSurrogateActionTermination::Uncertifiable;
        };

    rot_info.clear();
    rot_info.num_cg_iter = middle_point.R.cols();
    rot_info.num_lbfgs_iter = middle_point.R.cols();

    trans_info.clear();
    trans_info.num_cg_iter = middle_point.R.cols();
    trans_info.num_lbfgs_iter = middle_point.R.cols();

    // Preceding accepted geometry for the period-two cycle certificate.
    // Empty until the first step is accepted; force scale uses the configured
    // dimer convergence norm, matching the surrogate force stop criterion.
    gpr::Coord R_cycle_preceding;
    gpr::Coord orient_cycle_preceding;
    double force_cycle_preceding = std::numeric_limits<double>::infinity();

    // Scale-free excursion bound for this relaxation phase. The resolution
    // gate below asks whether the posterior resolves the force it is chasing;
    // it says nothing about how far the walk has travelled from the data that
    // justified it. The radius is anchored at a fraction of the training set's
    // own median pairwise spread, so it is degree-1 homogeneous in the
    // geometry and carries no absolute length: a walk is trusted while it
    // stays inside the region the data covers, whatever the system's size.
    const gpr::Coord R_phase_anchor = middle_point.R;
    const double phase_trust_radius = surrogateExcursionRadius();
    surrogate_candidates_.clear();
    // Residual the phase starts from, measured on the true potential at the
    // anchor. The rho ratio at the end of the phase is taken against this.
    if (middle_point.G.rows() > 0 &&
        middle_point.G.cols() == middle_point.R.cols() &&
        middle_point.G.row(0).allFinite()) {
        gpr::Coord entry_force(1, middle_point.G.cols());
        entry_force.row(0) = -middle_point.G.row(0);
        gpr::Coord entry_translated;
        dimer::Dimer entry_dimer(dimer_sep, is_subsystem(atoms_config));
        entry_dimer.translateForce(entry_force, orient, entry_translated);
        phase_entry_residual_ = entry_translated.norm();
    }

    double previous_inner_force = std::numeric_limits<double>::quiet_NaN();
    gpr::Index_t stagnant_inner_steps = 0;
    // Best geometry the surrogate certified during this walk. A phase cut
    // by its iteration budget hands this back instead of whatever point the
    // truncation lands on: a stalled walk oscillates, and its stopping
    // point carries anchor forces several times the best it visited.
    double best_visited_force = std::numeric_limits<double>::infinity();
    gpr::Coord R_best_visited;
    gpr::Coord orient_best_visited;
    for (inner_iter = 0;
         gpr::iterationAllowedByLimit(inner_iter, max_iter_new_pairs.inner);
         ++inner_iter) {
        log_man << " Inner relaxation iteration: " << inner_iter << "\n";

        // Calculate approximated energy and gradient at the middle point
        // and image 1 of the dimer
        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        gpr::field::appendRows(approx_obs.R, temp);
        calculateApproximatePotential(approx_obs);

        const double force_now = surrogateForceMetric(
            middle_point.R.row(0), approx_obs.G.row(0));
        // Diminishing-returns stop. A fixed fraction of the anchor force is
        // the wrong depth to ask for: the same target costs a handful of
        // iterations while the model is small and grinds on the hard cells
        // where every prediction is expensive, which is where the wall is
        // lost. Stop instead when the walk stops earning its iterations. The
        // phase is treated as relaxed, because the surrogate has taken it as
        // far as it usefully goes.
        if (inner_stagnation_tol_ > 0.0 && inner_iter > 0 &&
            std::isfinite(force_now) && std::isfinite(previous_inner_force) &&
            previous_inner_force > 0.0) {
            const double relative_gain =
                (previous_inner_force - force_now) / previous_inner_force;
            if (relative_gain < inner_stagnation_tol_) {
                ++stagnant_inner_steps;
            } else {
                stagnant_inner_steps = 0;
            }
        }
        previous_inner_force = force_now;
        if (std::isfinite(force_now) && force_now > kPurePriorForceTol &&
            force_now < best_visited_force) {
            best_visited_force = force_now;
            R_best_visited = middle_point.R;
            orient_best_visited = orient;
        }
        const bool inner_walk_stagnated =
            inner_stagnation_tol_ > 0.0 &&
            stagnant_inner_steps >= kInnerStagnationPatience;
        if (profile_phase_timing_) {
            double travelled = 0.0;
            if (R_phase_anchor.size() == middle_point.R.size()) {
                travelled =
                    (middle_point.R.array() - R_phase_anchor.array())
                        .matrix()
                        .norm();
            }
            const InterAtomicTrustDistance rail =
                evaluateInterAtomicTrustDistance(middle_point.R, all_obs.R);
            log_man << "  surrogate force at inner iteration " << inner_iter
                    << ": " << force_now << " against threshold "
                    << stop_dimer_gp << ", travelled " << travelled
                    << ", rail " << rail.distance << " of " << rail.threshold
                    << ".\n";
        }

        // Stop the relaxation phase if converged
        // IMPROVE: move this convergence check to a method like
        // isFinalConvergenceReached to avoid duplicated logic
        // A prediction with an exactly vanishing force is the pure prior:
        // the geometry is so far outside the data in kernel terms that the
        // cross-covariance underflows, and the posterior carries no
        // information at all. Zero force passes any tolerance, so the walk
        // would declare convergence at a garbage geometry and hand it to
        // the oracle -- measured as anchors with true forces of 1e11 and a
        // surrogate claiming 1e-14 at the same point. A pure-prior point is
        // never a convergence claim; the phase ends where it stands and the
        // oracle measures a geometry the data actually supports.
        last_claimed_force_ = force_now;
        const bool pure_prior_claim =
            classic_surrogate_walk_ && force_now < kPurePriorForceTol;
        if (pure_prior_claim) {
            log_man << "Stopped relaxation phase: surrogate force "
                    << force_now
                    << " is the pure prior (no kernel support); rejecting "
                       "the geometry and ending the phase.\n";
            if (inner_iter > 0) {
                // Fall back to the last accepted interior geometry rather
                // than measuring the unsupported one.
                middle_point.R = R_phase_anchor;
            }
            break;
        }
        if (force_now < stop_dimer_gp || inner_walk_stagnated) {
            if (inner_walk_stagnated && profile_phase_timing_) {
                log_man << "  inner walk stopped earning its iterations at "
                        << inner_iter << " (force " << force_now << ").\n";
            }
            record_first_action(
                DimerSurrogateActionTermination::ForceConverged,
                std::numeric_limits<double>::quiet_NaN(),
                DimerProposalGlobalizationAction::AcceptTrustedTrial,
                DimerResidualGlobalizationAction::AcceptTrial);
            // A relaxed phase is the continuation anchor: the next phase
            // resumes from here, so the walk advances down the path instead
            // of re-walking it. Phases that end on the iteration budget, a
            // non-finite curvature, a geometry cycle or the interatomic
            // rail deliberately do NOT update it under
            // assume_many_iterations, so a failed phase never chains --
            // that asymmetry is what keeps the continuation from wedging.
            // The oracle-confirmed R_latest_conv stays reserved for true
            // force convergence.
            // A convergence claim is only worth chaining if the posterior
            // can see the force it claims to have reached. Measured on
            // singlet/017: at phase five the walk reported a surrogate force
            // of 0.335 against a threshold of 0.377 and the true force there
            // was 60.1, a factor of 180, with magnSigma2 still at the 1.9 the
            // reference reaches -- so the model was not yet inflated, it was
            // simply extrapolating. Every geometric guard passed: the
            // interatomic distance to the nearest observation was inside 0.4
            // and the step limiter never fired. Posterior spread is the only
            // quantity that separates a relaxed geometry from an invented
            // one, so a claim it cannot support does not become the
            // continuation anchor. The phase still ends and still measures
            // here; what changes is that the next phase re-enters from the
            // last supported anchor rather than from this one.
            const bool claim_supported = surrogateClaimIsSupported(
                middle_point, orient, force_now);
            if (claim_supported) {
                R_previous = middle_point.R;
                orient_previous = orient;
            } else {
                log_man << "Surrogate convergence claim unsupported: force "
                        << force_now
                        << " is under the posterior spread at this geometry; "
                           "not chaining it as the continuation anchor.\n";
            }
            log_man << "Stopped relaxation phase: GP surrogate force "
                       "criterion met after "
                    << inner_iter + 1
                    << " inner iterations (surrogate force " << force_now
                    << " < " << stop_dimer_gp << ").\n";
            break;
        }

        //        E_R_gp.appendScalarAsSlice(approx_obs.E(0, 0));
        //        maxF_R_gp.push_back(middle_point.G.getMaxAbsElt());

        // Stop the relaxation phase if maximum number of inner iterations
        // reached
        if (max_iter_new_pairs.inner > 0 &&
            inner_iter == max_iter_new_pairs.inner - 1) {
            record_first_action(
                DimerSurrogateActionTermination::IterationBudget,
                std::numeric_limits<double>::quiet_NaN(),
                DimerProposalGlobalizationAction::OracleTrustedTrial,
                DimerResidualGlobalizationAction::OracleTrustedTrial);
            if (std::isfinite(best_visited_force) &&
                R_best_visited.size() == middle_point.R.size()) {
                middle_point.R = R_best_visited;
                orient = orient_best_visited;
                log_man << "Iteration budget cut the walk; handing back the "
                           "best visited geometry (surrogate force "
                        << best_visited_force << ").\n";
            }
            if (!assume_many_iterations) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            log_man << "Stopped relaxation phase: maximum number of inner "
                       "iterations "
                    << inner_iter + 1 << " reached.\n";
            ++num_esmax;
            break;
        }

        // Use LBFGS to rotate and translate the dimer
        curvature = performRotationAndTranslationPure(
            middle_point, approx_obs, orient, R_new, rot_info, trans_info);
        if (profile_phase_timing_) {
            // The translation rule switches on the sign: a negative curvature
            // walks the reversed-parallel force, a positive one walks the mode
            // itself at a different step. A sign that flips between phases
            // switches rule under the walk.
            log_man << "  curvature " << curvature << " ("
                    << (curvature < 0.0 ? "negative" : "positive")
                    << ") at inner iteration " << inner_iter << ".\n";
        }

        // Bail out cleanly on degenerate GP states. A non-finite curvature
        // (e.g. harmonic-no-saddle test fixtures, or a near-singular GP
        // Hessian on tiny training sets) cascades into NaN R_new via the
        // LBFGS rotor/translator, which then hangs the Hungarian-algorithm
        // EMD solve in isInterAtomicDistanceTooBig (std::abs(NaN) < 1e-9
        // is false, so the Kuhn-Munkres `match` lambda never returns true
        // and `delta = min(delta, NaN)` stays NaN forever). Treat as if
        // the relaxation phase reached its iteration cap.
        if (!std::isfinite(curvature) || !R_new.allFinite()) {
            log_man << "Stopped relaxation phase: non-finite curvature ("
                    << curvature
                    << ") or non-finite step from the GP "
                       "surrogate after "
                    << inner_iter + 1 << " inner iterations.\n";
            if (!assume_many_iterations) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            ++num_esmax;
            break;
        }

        // Check if new active frozen atoms and update 'atoms_config' and
        // 'atoms_config'
        if (updateActiveFrozenAtoms(R_new, rot_info, trans_info)) {
            log_man << "updateActiveFrozenAtoms\n";
            optimized_all_obs_revision_ = kUnoptimizedObservationRevision;
            optimizeGPRModel();
        }

        // Limit the move if any atom-wise step length is larger than
        // 99 % of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic
        // distance
        if (limitTranslation(middle_point.R, trans_info, R_new)) {
            log_man << "Warning: the step length of inner iteration "
                    << inner_iter + 1 << " limited.\n";
        }

        // Condition-driven cycle terminality: if the deterministic
        // relaxation map returns to the current geometry (period-one) or
        // the preceding geometry (period-two) at coordinate resolution,
        // stop and hand the lower-force cycle member to the outer oracle.
        {
            const gpr::Coord* preceding_ptr =
                (R_cycle_preceding.size() != 0) ? &R_cycle_preceding
                                                : nullptr;
            const DimerRelaxationCycleCertificate cycle =
                certifyDimerRelaxationCycle(middle_point.R, R_new,
                                            preceding_ptr, force_now,
                                            force_cycle_preceding);
            if (cycle.terminate) {
                record_first_action(
                    DimerSurrogateActionTermination::GeometryCycle, curvature,
                    DimerProposalGlobalizationAction::AcceptTrustedTrial,
                    DimerResidualGlobalizationAction::AcceptTrial);
                if (!cycle.retain_current) {
                    middle_point.R = R_cycle_preceding;
                    orient = orient_cycle_preceding;
                }
                if (!classic_surrogate_walk_ && !hybrid_resolved_walk_) {
                    R_previous = middle_point.R;
                    orient_previous = orient;
                }
                log_man
                    << "Stopped the relaxation phase after " << inner_iter + 1
                    << " inner iterations: condition-driven dimer map "
                       "returned to a "
                    << (cycle.kind == DimerRelaxationCycleKind::PeriodOne
                            ? "period-one"
                            : "period-two")
                    << " geometry cycle; retained lower-force member for "
                       "oracle acquisition.\n";
                break;
            }
        }

        // STOPPING CRITERION FOR INTER-ATOMIC DISTANCES
        // reject the step and stop the relaxation phase if the following
        // does not hold:
        // there is an observed data point so that all inter-atomic distances
        // of the current image are more than 'ratio_at_limit' (by default 2/3)
        // but less than 1/'ratio_at_limit' (3/2) times the corresponding
        // inter-atomic distance of the observed data point, i.e.,
        // |log(r_im/r_nearobs)| < |log(ratio_at_limit)| ( = |log(2/3)| = 0.4055
        // )
        // Measure the early-stop EMD distance against the observations
        // that existed when the burst started, not the growing all_obs.
        // The dimer appends every probe to all_obs, so checking against
        // the full set lets a run-away ratchet outward -- each probe is
        // ~es_threshold from the dimer's own previous probe and never
        // from a fixed reference. Slicing to the first N_obs_init rows
        // pins the bound to the pre-burst data so a dephased burst that
        // walks off the reaction path is caught.
        // The classic walk uses the published reference: every observation,
        // so the licensed corridor grows with the data and follows the walk
        // toward the saddle (the published reference run stops one phase on
        // this rail and descends monotonically). The certified walks keep
        // the pre-burst pinning that catches a dephased ratchet.
        const Eigen::Index n_init_ref =
            std::min<Eigen::Index>(N_obs_init, all_obs.R.rows());
        const gpr::Coord es_reference =
            (classic_surrogate_walk_ || n_init_ref <= 0)
                ? all_obs.R
                : gpr::Coord(all_obs.R.topRows(n_init_ref));
        if (isInterAtomicDistanceTooBig(R_new, es_reference, num_es1)) {
            gpr::Coord R_projected;
            // The published walk rejects the step outright: it breaks with
            // middle_point where it already was, so the phase hands back the
            // last geometry inside the licensed corridor. Advancing to the
            // boundary instead accepts the furthest point the rail still
            // tolerates, and the oracle is then spent there. Repeated over a
            // search that keeps proposing outward, those boundary points walk
            // the training set into geometries the reference never samples --
            // singlet/015 reaches an energy spread of 237 eV, and the fitted
            // signal variance follows it.
            const bool project_to_boundary =
                !classic_surrogate_walk_ &&
                projectInterAtomicTrustBoundary(middle_point.R, R_new,
                                                es_reference, R_projected);
            if (project_to_boundary) {
                middle_point.R = R_projected;
                const InterAtomicTrustDistance projected_trust =
                    evaluateInterAtomicTrustDistance(middle_point.R,
                                                     es_reference);
                log_man << "Projected relaxation step to inter-atomic trust "
                           "boundary: got "
                        << projected_trust.distance << " compared to "
                        << projected_trust.threshold << ".\n";
            }
            // The reference walk stores no resume point here: a phase cut
            // by the rail resumes from the last RELAXED anchor, not from
            // its own cut geometry. Chaining the cut point instead costs
            // 19 calls across the five reference systems, all of them on
            // the straggler. The certified walks keep the projected
            // resume point, which is their own design and is asserted as
            // such.
            if (!classic_surrogate_walk_ && !hybrid_resolved_walk_) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            record_first_action(
                DimerSurrogateActionTermination::InteratomicTrustBoundary,
                curvature,
                DimerProposalGlobalizationAction::OracleTrustedTrial,
                DimerResidualGlobalizationAction::OracleTrustedTrial);
            log_man << "Stopped the relaxation phase after " << inner_iter + 1
                    << " inner iterations: inter-atomic distance changes too"
                       " much compared to 'nearest' observed data point.\n";
            break;
        }

        // Posterior force resolution globalizes the saddle search away from
        // the local root basin. Inside the live convergence tolerance,
        // residual descent supplies the stronger local certificate. An
        // under-resolved endpoint becomes the next oracle target.
        const auto translated_force_vector = [&](const auto& gradient_row) {
            gpr::Coord force(1, gradient_row.size());
            force.row(0) = -gradient_row;
            gpr::Coord translated_force;
            dimer::Dimer progress_dimer(dimer_sep,
                                         is_subsystem(atoms_config));
            progress_dimer.translateForce(force, orient, translated_force);
            return translated_force;
        };
        const auto translated_force_residual = [&](const auto& gradient_row) {
            return translated_force_vector(gradient_row).norm();
        };
        // Component-norm residual, paired with the component-norm posterior
        // variance below. The L2 residual above still drives the descent and
        // convergence logic; only the posterior-resolution test uses this,
        // because that test compares the two against each other and an L2
        // residual against a 3N-summed variance is not a like-for-like ratio.
        const auto translated_force_max_component =
            [&](const auto& gradient_row) {
                const gpr::Coord translated =
                    translated_force_vector(gradient_row);
                return translated.array().abs().maxCoeff();
            };
        const double current_residual =
            approx_obs.G.rows() > 0 &&
                    approx_obs.G.cols() == middle_point.R.cols() &&
                    approx_obs.G.row(0).allFinite()
                ? translated_force_residual(approx_obs.G.row(0))
                : std::numeric_limits<double>::infinity();
        const double current_residual_max_component =
            approx_obs.G.rows() > 0 &&
                    approx_obs.G.cols() == middle_point.R.cols() &&
                    approx_obs.G.row(0).allFinite()
                ? translated_force_max_component(approx_obs.G.row(0))
                : std::numeric_limits<double>::infinity();
        variance_probe_scratch_.R = R_new;
        calculateApproximateVariance(variance_probe_scratch_);
        const double proposed_force_variance =
            maxPredictiveForceVariance(variance_probe_scratch_.G,
                                       convergence_force_norm);
        // Per-component posterior spread, for the resolution test only.
        const double proposed_force_variance_max_component =
            maxPredictiveForceVariance(variance_probe_scratch_.G,
                                       ConvergenceNormType::LINF_NORM);
        const double reported_variance_calibration =
            gpr_model->reportedVarianceCalibrationFactor();
        const double latent_force_variance =
            std::isfinite(reported_variance_calibration) &&
                    reported_variance_calibration > 1.0
                ? proposed_force_variance / reported_variance_calibration
                : proposed_force_variance;
        const double posterior_action_force_scale =
            dimerPosteriorActionForceScale(current_residual_max_component,
                                           stop_citeria_dimer.force);
        DimerProposalGlobalizationAction proposal_action =
            hybrid_resolved_walk_
                ? selectDimerProposalGlobalizationActionResolvedWalk(
                      curvature, current_residual, stop_citeria_dimer.force,
                      proposed_force_variance_max_component,
                      posterior_action_force_scale)
                : selectDimerProposalGlobalizationAction(
                      curvature, current_residual, stop_citeria_dimer.force,
                      proposed_force_variance_max_component,
                      posterior_action_force_scale);
        if (classic_surrogate_walk_) {
            // The published loop: the walk runs to surrogate convergence, the
            // inner-iteration cap, or the interatomic log-distance guard, with
            // no posterior gating in between. Each relaxation phase then fully
            // relaxes on the surrogate before an oracle call is spent.
            proposal_action =
                DimerProposalGlobalizationAction::AcceptTrustedTrial;
        }
        // Distance from this phase's anchor, used both to retain the visited
        // geometry as an acquisition candidate and to bound the excursion.
        double phase_excursion = 0.0;
        if (R_phase_anchor.size() == R_new.size()) {
            double excursion_sq = 0.0;
            for (Eigen::Index i = 0; i < R_new.size(); ++i) {
                const double d =
                    *(R_new.data() + i) - *(R_phase_anchor.data() + i);
                excursion_sq += d * d;
            }
            phase_excursion = std::sqrt(excursion_sq);
        }
        // The walk already paid for this geometry's posterior; keep it as a
        // candidate so the eventual oracle call can be spent on the most
        // informative point visited rather than on wherever the walk stopped.
        recordSurrogateCandidate(R_new, orient,
                                 proposed_force_variance_max_component,
                                 current_residual, phase_excursion);

        // Excursion bound. The resolution gate asks whether the posterior can
        // see the force it is chasing; it does not ask how far the walk has
        // wandered from the geometries that justify the posterior. A proposal
        // beyond tau * (median training spread) from this phase's anchor is
        // extrapolation regardless of how confident the model reports itself
        // to be, so it is measured rather than trusted.
        // Measured on singlet/046 the interatomic rail does not see this:
        // phases that travel 0.53 and 0.75 A from their anchor register 0.13
        // and 0.17 against a bound of 0.22, so they are licensed, and both
        // hand back a geometry whose true force is four times the one they
        // started from. The phases that behave travel 0.12 to 0.24 A. What
        // separates them is the distance walked, which is what this bounds.
        if ((!classic_surrogate_walk_ || classic_excursion_bound_) &&
            proposal_action != DimerProposalGlobalizationAction::
                                   OracleTrustedTrial &&
            std::isfinite(phase_trust_radius) && phase_trust_radius > 0.0 &&
            std::isfinite(phase_excursion) &&
            phase_excursion > phase_trust_radius) {
            proposal_action =
                DimerProposalGlobalizationAction::OracleTrustedTrial;
            log_man << "Surrogate excursion " << phase_excursion
                    << " exceeds the scale-free trust radius "
                    << phase_trust_radius
                    << "; measuring rather than extrapolating.\n";
        }
        // Data-distance bound. The anchor-distance radius above has the wrong
        // geometry for a saddle walk: a late phase traversing the sampled
        // corridor is cut at radius-from-anchor without ever leaving the data,
        // while an early phase leaving the data right at the anchor is
        // licensed up to the radius. Trust is a property of proximity to
        // observations, not of the phase anchor: the walk continues wherever
        // an observation is near and measures wherever none is.
        if ((data_distance_fraction_ > 0.0 ||
             max_displacement_from_data_ > 0.0) &&
            proposal_action != DimerProposalGlobalizationAction::
                                   OracleTrustedTrial &&
            all_obs.R.rows() >= 2 && R_new.size() == all_obs.R.cols()) {
            double min_dist_sq = std::numeric_limits<double>::infinity();
            for (Eigen::Index r = 0; r < all_obs.R.rows(); ++r) {
                double d_sq = 0.0;
                for (Eigen::Index i = 0; i < R_new.size(); ++i) {
                    const double d =
                        *(R_new.data() + i) - all_obs.R(r, i);
                    d_sq += d * d;
                }
                min_dist_sq = std::min(min_dist_sq, d_sq);
            }
            const double spread_now =
                data_distance_interatomic_
                    ? medianInteratomicScale(
                          all_obs.R.row(all_obs.R.rows() - 1))
                    : gpr::medianPairwiseDistance(all_obs.R);
            // The published documented rail is ABSOLUTE: disp_max from the
            // nearest observation. The fractional spread-anchored rail
            // remains an independent knob; whichever is configured and
            // tighter governs.
            double d_max = std::numeric_limits<double>::infinity();
            if (data_distance_fraction_ > 0.0)
                d_max = data_distance_fraction_ * spread_now;
            if (max_displacement_from_data_ > 0.0)
                d_max = std::min(d_max, max_displacement_from_data_);
            if (std::isfinite(d_max) && d_max > 0.0 &&
                std::sqrt(min_dist_sq) > d_max) {
                proposal_action =
                    DimerProposalGlobalizationAction::OracleTrustedTrial;
                log_man << "Proposal is " << std::sqrt(min_dist_sq)
                        << " from the nearest observation, beyond the data "
                           "distance bound "
                        << d_max << "; measuring rather than extrapolating.\n";
            }
        }
        DimerRelaxationBacktrackResult backtrack;
        if (proposal_action == DimerProposalGlobalizationAction::
                                   SearchLocalResidualDescent &&
            shouldBacktrackDimerRelaxationForResidualDecrease(
                curvature, current_residual)) {
            const auto evaluate_residual = [&](const gpr::Coord& positions) {
                gpr::Observation candidate;
                candidate.R = positions;
                calculateApproximatePotential(candidate);
                if (candidate.G.rows() == 0 ||
                    candidate.G.cols() != middle_point.R.cols() ||
                    !candidate.G.row(0).allFinite()) {
                    return std::numeric_limits<double>::infinity();
                }
                return translated_force_residual(candidate.G.row(0));
            };
            backtrack = backtrackDimerRelaxationForResidualDecrease(
                middle_point.R, R_new, current_residual, evaluate_residual);
        }
        const DimerResidualGlobalizationAction residual_action =
            selectDimerPosteriorResidualGlobalizationAction(
                proposal_action, curvature, current_residual,
                backtrack.accepted);
        record_first_action(DimerSurrogateActionTermination::Continue, curvature,
                            proposal_action, residual_action);
        if (residual_action ==
            DimerResidualGlobalizationAction::AcceptBacktrackedTrial) {
            const bool shortened =
                !dimerGeometriesCoincide(R_new, backtrack.positions);
            R_new = std::move(backtrack.positions);
            if (shortened) {
                trans_info.clear();
                trans_info.num_cg_iter = middle_point.R.cols();
                trans_info.num_lbfgs_iter = middle_point.R.cols();
                log_man << "Backtracked trusted GP MMF proposal to strict "
                           "residual descent after "
                        << backtrack.evaluations
                        << " evaluations (current=" << current_residual
                        << ", accepted=" << backtrack.residual << ").\n";
            }
        } else if (residual_action ==
                   DimerResidualGlobalizationAction::OracleTrustedTrial) {
            // Spend the oracle call on the most informative geometry the
            // walk visited inside the trust radius, not on wherever it
            // happened to stop. The candidates cost nothing extra: their
            // posteriors were already computed during the excursion.
            if (use_surrogate_acquisition_ &&
                R_new.size() == middle_point.R.cols()) {
                // Direction the walk was travelling on its last accepted
                // step; probe ahead of the endpoint along it.
                gpr::Coord step(1, R_new.cols());
                for (Eigen::Index i = 0; i < R_new.size(); ++i) {
                    *(step.data() + i) = *(R_new.data() + i) -
                                        *(R_phase_anchor.data() + i);
                }
                // Probe reach at the MEASURE-rail scale, not the trust
                // radius: with the excursion rail released the old
                // trust-radius arithmetic placed probes 5e4 units out, where
                // the surrogate returns the prior (residual 0, variance 0)
                // and the proximity filter rightly rejects them, so the
                // candidate pool degenerated to the endpoint. The interatomic
                // median of the newest observation is the physical unit of
                // useful reach.
                double probe_reach =
                    std::isfinite(phase_trust_radius)
                        ? std::max(0.0, phase_trust_radius - phase_excursion)
                        : 0.0;
                const double measure_frac_probe =
                    measure_distance_fraction_ > 0.0
                        ? measure_distance_fraction_
                        : data_distance_fraction_;
                if (measure_frac_probe > 0.0 && all_obs.R.rows() >= 1) {
                    const double ia_scale =
                        medianInteratomicScale(all_obs.R.row(
                            all_obs.R.rows() - 1));
                    if (std::isfinite(ia_scale) && ia_scale > 0.0) {
                        probe_reach = std::min(
                            probe_reach, measure_frac_probe * ia_scale);
                    }
                }
                probeForwardCandidates(R_new, step, orient, probe_reach,
                                       current_residual);
            }
            const int pick =
                use_surrogate_acquisition_
                    ? selectSurrogateCandidate(phase_trust_radius,
                                               current_residual)
                    : -1;
            if (pick >= 0 &&
                surrogate_candidates_[static_cast<std::size_t>(pick)]
                        .positions.size() == R_new.size()) {
                const auto& chosen =
                    surrogate_candidates_[static_cast<std::size_t>(pick)];
                // The variance-dominance test belongs to max-variance
                // acquisition only: progress mode certifies candidates on
                // resolution and position, and the farthest certified point
                // usually carries LESS variance than the endpoint.
                const bool acquisition_admissible =
                    chosen.positions.size() == R_new.size() &&
                    (surrogate_acquisition_progress_ ||
                     chosen.force_variance >=
                         proposed_force_variance_max_component);
                if (!acquisition_admissible) {
                    middle_point.R = R_new;
                    orient_previous = orient;
                } else {
                    middle_point.R = chosen.positions;
                    if (chosen.orientation.size() == orient.size()) {
                        orient = chosen.orientation;
                    }
                    orient_previous = orient;
                    ++surrogate_acquisition_picks_;
                    log_man << "Acquisition picked visited candidate " << pick
                            << " of " << surrogate_candidates_.size()
                            << " (force variance " << chosen.force_variance
                            << " vs endpoint "
                            << proposed_force_variance_max_component
                            << ", excursion " << chosen.excursion << ").\n";
                }
                R_previous = middle_point.R;
            } else {
                middle_point.R = R_new;
                R_previous = R_new;
                orient_previous = orient;
            }
            // What the surrogate claims the residual is at the geometry it
            // hands back. Compared against the oracle's answer next phase.
            phase_predicted_residual_ =
                (pick >= 0 &&
                 std::isfinite(
                     surrogate_candidates_[static_cast<std::size_t>(pick)]
                         .residual))
                    ? surrogate_candidates_[static_cast<std::size_t>(pick)]
                          .residual
                    : current_residual;
            require_midpoint_oracle = true;
            log_man
                << "Stopped the relaxation phase after " << inner_iter + 1
                << " inner iterations: handing the trust-bounded GP MMF "
                   "trial to the true oracle after posterior/residual "
                   "globalization requested measurement (current="
                << current_residual << ", last=" << backtrack.residual
                << ", curvature=" << curvature
                << ", force_variance=" << proposed_force_variance
                << ", force_variance_component="
                << proposed_force_variance_max_component
                << ", residual_component=" << current_residual_max_component
                << ", latent_force_variance=" << latent_force_variance
                << ", variance_calibration="
                << reported_variance_calibration
                << ", force_variance_tolerance="
                << posterior_action_force_scale *
                       posterior_action_force_scale
                << ", convergence_force_variance_tolerance="
                << stop_citeria_dimer.force * stop_citeria_dimer.force
                << ", evaluations=" << backtrack.evaluations << ").\n";
            break;
        }

        // Otherwise accept the step and continue the relaxation
        R_cycle_preceding = middle_point.R;
        orient_cycle_preceding = orient;
        force_cycle_preceding = force_now;
        middle_point.R = R_new;

        if (stop_after_first_action) break;

        if (debug_level == DEBUG_L3) writeLatticeData(middle_point);
#ifdef WITH_HDF5
        writeHDF5(
            middle_point,
            "outer_loop/" + std::to_string(outer_iter_idx) + "/inner_loop",
            inner_iter);
#endif
    }
    if (debug_level == DEBUG_L2) writeLatticeData(middle_point);
#ifdef WITH_HDF5
    // HDF5 output follows the tracing sink rather than debug-level filters.
    writeHDF5(middle_point, "outer_loop", outer_iter_idx);
#endif

    if (std::isfinite(curvature)) latest_mode_curvature_ = curvature;
    return curvature;
}

DimerSurrogateActionCertificate AtomicDimer::previewFirstSurrogateAction(
    const gpr::Observation& oracle_middle_point,
    const gpr::Coord& initial_orientation)
{
    DimerSurrogateActionCertificate action;
    if (gpr_model == nullptr || oracle_middle_point.R.rows() != 1 ||
        oracle_middle_point.R.cols() == 0 ||
        oracle_middle_point.G.rows() != 1 ||
        oracle_middle_point.G.cols() != oracle_middle_point.R.cols() ||
        initial_orientation.rows() != 1 ||
        initial_orientation.cols() != oracle_middle_point.R.cols() ||
        !oracle_middle_point.R.allFinite() ||
        !oracle_middle_point.G.allFinite() ||
        !initial_orientation.allFinite() ||
        !(initial_orientation.norm() > 0.0)) {
        return action;
    }

    gpr::Observation middle_point = oracle_middle_point;
    gpr::Coord orient = initial_orientation / initial_orientation.norm();
    gpr::Coord R_latest_conv;
    gpr::Coord R_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord R_new;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;
    bool require_midpoint_oracle = false;
    const double stop_dimer_gp =
        surrogateForceTolerance(oracle_middle_point);
    (void)performRotationAndTranslationWithGPR(
        stop_dimer_gp, middle_point, orient, R_latest_conv, R_previous,
        orient_latest_conv, orient_previous, R_new, num_esmax, num_es1,
        /*outer_iter_idx=*/0, require_midpoint_oracle, &action,
        /*stop_after_first_action=*/true);
    return action;
}

#ifdef WITH_HDF5
// Dimer traces append to an existing file or create it when absent.
void AtomicDimer::writeHDF5(const gpr::Observation& middle_point,
                            const std::string& addl_group, const size_t& idx)
{
    if (!hdf5_trace_enabled_) return;
#ifdef GPR_LINALG_SCALAPACK
    // Rank-gate so concurrent ranks do not race on the shared H5 file.
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank != 0) return;
    }
#endif
    // The dimer trace is a debug artifact. An I/O failure on it -- a stale
    // truncated gpr_optim_out.h5 left by an earlier crashed run, a locked
    // file, a full disk -- must never abort the optimization: the burst
    // result is valid whether or not the trace was recorded. (Baker 02 at
    // np16 aborted on 'H5Dump: failed to open/create gpr_optim_out.h5,
    // File has been truncated'.)
    try {
        gpr::io::H5Dumper file(hdf5_trace_path_,
                               gpr::io::H5Dumper::Mode::OpenOrCreate);
        const std::string base = "/" + addl_group + "/" + std::to_string(idx);
        file.dump(base + "/positions", middle_point.R.data(),
                  middle_point.R.size());
        file.dump(base + "/gradients", middle_point.G.data(),
                  middle_point.G.size());
        file.dump(base + "/energy", middle_point.E.data(),
                  middle_point.E.size());
    } catch (const std::exception& e) {
        std::cerr << "[dimer] HDF5 trace write skipped: " << e.what() << "\n";
    }
}
#endif

void AtomicDimer::writeLatticeData(gpr::Observation& middle_point)
{
    // Print the lattice (forget about the last point if they are falling
    // beyond the cell)
    gpr::Observation tmp_obs;
    gpr::io::FileManager file_man;
    std::string full_file_name_E;
    std::string full_file_name_R;
    std::string full_file_name_G;
    gpr::vector3_reg orig_coord = gpr::coord::at(middle_point.R, 0);
    gpr::vector3_reg current_coord;
    gpr::Index_t Jmax;
    gpr::Index_t Kmax;

    orig_coord = gpr::coord::at(middle_point.R, 0);
    orig_coord(1) -= debug_output_info.offset;
    orig_coord(2) -= debug_output_info.offset;
    current_coord = orig_coord;

    // NOTE: Debug output assumes a 2D grid around a single moving atom
    Jmax = debug_output_info.offset * 2. / debug_output_info.dy + 1;
    Kmax = debug_output_info.offset * 2. / debug_output_info.dz + 1;

    // Make sure the output folder exists (portable, no shell dependency)
    std::filesystem::create_directories(debug_output_info.out_dir);

    log_man << "...Writing output files: " << file_counter << "\n";

    gpr::FieldMatrixd loc_E;
    gpr::Coord loc_R, loc_G;
    gpr::Coord loc_grid;

    loc_grid.resize(Jmax, 3 * Kmax);
    loc_E.resize(Jmax, Kmax);
    loc_R.resize(Jmax * Kmax, middle_point.R.cols());
    loc_G.resize(Jmax * Kmax, middle_point.G.cols());

    // Assuming only 1 moving atom!
    gpr::Index_t counter = 0;
    for (gpr::Index_t j = 0; j < Jmax; ++j) {
        current_coord(1) = orig_coord(1) + j * debug_output_info.dy;
        current_coord(2) = orig_coord(2);
        for (gpr::Index_t k = 0; k < Kmax; ++k) {
            tmp_obs = middle_point;
            current_coord(2) = orig_coord(2) + k * debug_output_info.dz;
            gpr::coord::set(tmp_obs.R, 0, 0, current_coord);

            calculateApproximatePotential(tmp_obs);

            loc_R.row(counter) = Eigen::Map<Eigen::RowVectorXd>(
                tmp_obs.R.data(), tmp_obs.R.size());
            loc_G.row(counter) = Eigen::Map<Eigen::RowVectorXd>(
                tmp_obs.G.data(), tmp_obs.G.size());
            *(loc_E.data() + counter) = *(tmp_obs.E.data());
            gpr::coord::set(loc_grid, j, k, current_coord);
            ++counter;
        }
    }

    full_file_name_E =
        debug_output_info.out_dir + "/" + debug_output_info.file_name_E +
        std::to_string(file_counter) + "." + debug_output_info.file_extension;

    full_file_name_R =
        debug_output_info.out_dir + "/" + debug_output_info.file_name_R +
        std::to_string(file_counter) + "." + debug_output_info.file_extension;

    full_file_name_G =
        debug_output_info.out_dir + "/" + debug_output_info.file_name_G +
        std::to_string(file_counter) + "." + debug_output_info.file_extension;

    file_man.writeXYZFile(full_file_name_R, loc_grid, std::ios::app);
    //    file_man.writeXYZFile(full_file_name_R, loc_R, std::ios::app);
    file_man.writeXYZFile(full_file_name_G, loc_G, std::ios::app);
    file_man.writePlainFile(full_file_name_E, loc_E, std::ios::app);

    ++file_counter;
}

double AtomicDimer::performRotationAndTranslationPure(
    gpr::Observation& middle_point, gpr::Observation& approx_obs,
    gpr::Coord& orient, gpr::Coord& R_new, gpr::LBFGSInfo& rot_info,
    gpr::LBFGSInfo& trans_info)
{
    double curvature = 0.;

    rot_info.deltaOrient.resize(0, 0);
    rot_info.deltaF.resize(0, 0);

    bool hssvd_mode_ready = false;
    // Did installing the analytic mode actually turn the dimer? An install
    // that leaves the orientation where it was has nothing to validate.
    bool hssvd_mode_turned_dimer = false;
    gpr::Coord hssvd_orient;
    gpr::Observation hssvd_approx_obs;
    gpr::LBFGSInfo hssvd_rot_info;
    double hssvd_ritz_curvature = std::numeric_limits<double>::quiet_NaN();

    const bool hssvd_analytic_mode_required =
        use_hssvd_analytic_curvature_ && gpr_model != nullptr &&
        gpr_model->hasReusableHssvdPosterior();
    const bool finite_stencil_rotated =
        !hssvd_analytic_mode_required && max_iter_relax_rot.inner <= 0 &&
        isApproximateRotationalConvergenceReached(
            orient, approx_obs, stop_citeria_gpr.angle_rotation);

    const gpr::Coord& hssvd_mode_reference = selectHssvdModeReference(
        orient_init, orient, hssvd_mode_selection_policy_,
        preserve_initial_alignment_reference_);

    // The classic walk rotates the published way: LBFGS iterations on the
    // surrogate rotational force, up to the configured budget. The HS-SVD
    // mode install (one LBFGS try, then replace the orientation with the
    // GP-posterior lowest mode on non-convergence) is noise-driven at small
    // N and walks the dimer along garbage orientations (measured: anchor
    // forces to 111 on the reference cell where the published rotation
    // descends monotonically from the same seeds and rails). That measurement
    // was taken with the mode from a dense projected eigensolve seeded by the
    // continuation orientation, which returns whichever eigenpair that seed
    // resolves rather than a converged minimiser. Solving the same problem on
    // the sphere gives a mode with a vanishing Riemannian gradient, so the
    // classic walk installs it when that solver is selected and the earlier
    // objection no longer applies by construction.
    const std::pair<gpr::Coord, double> hssvd_mode_estimate =
        (finite_stencil_rotated ||
         (classic_surrogate_walk_ && !riemannian_min_mode_))
            ? std::make_pair(gpr::Coord{},
                             std::numeric_limits<double>::quiet_NaN())
            : estimateLowestModeAndCurvatureFromGP(middle_point.R,
                                                   &hssvd_mode_reference);
    const gpr::Coord& hssvd_mode = hssvd_mode_estimate.first;
    if (!finite_stencil_rotated && hssvd_mode.size() == orient.size()) {
        const gpr::Coord aligned_hssvd_mode =
            (gpr::field::flatDot(orient, hssvd_mode) < 0.0) ? -hssvd_mode
                                                            : hssvd_mode;
        const double alignment_norm = orient.norm() * hssvd_mode.norm();
        const double seed_mode_overlap =
            alignment_norm > 0.0
                ? std::abs(gpr::field::flatDot(orient, hssvd_mode)) /
                      alignment_norm
                : 0.0;
        const double reference_alignment_norm =
            hssvd_mode_reference.norm() * hssvd_mode.norm();
        const double reference_mode_overlap =
            hssvd_mode_reference.size() == hssvd_mode.size() &&
                    reference_alignment_norm > 0.0
                ? std::abs(gpr::field::flatDot(hssvd_mode_reference,
                                              hssvd_mode)) /
                      reference_alignment_norm
                : 0.0;
        const bool have_midpoint_prediction =
            approx_obs.R.rows() >= 1 && approx_obs.G.rows() >= 1 &&
            approx_obs.R.cols() == middle_point.R.cols() &&
            approx_obs.G.cols() == middle_point.R.cols() &&
            approx_obs.E.rows() >= 1 && approx_obs.E.cols() >= 1 &&
            approx_obs.R.row(0).isApprox(middle_point.R.row(0));
        Eigen::RowVectorXd midpoint_gradient;
        double midpoint_energy = 0.0;
        if (have_midpoint_prediction) {
            midpoint_gradient = approx_obs.G.row(0);
            midpoint_energy = approx_obs.E(0, 0);
        }

        const gpr::Coord orient_before_install = orient;
        orient = aligned_hssvd_mode;
        hssvd_mode_turned_dimer =
            !(orient.size() == orient_before_install.size() &&
              orient.isApprox(orient_before_install));
        gpr::Coord temp;
        updateLocation(orient, middle_point.R, temp);
        const bool have_image1_prediction =
            have_midpoint_prediction && approx_obs.R.rows() >= 2 &&
            approx_obs.G.rows() >= 2 && approx_obs.E.rows() >= 1 &&
            approx_obs.E.cols() >= 2 &&
            approx_obs.R.row(1).isApprox(temp.row(0));
        Eigen::RowVectorXd image1_gradient;
        double image1_energy = 0.0;
        if (have_image1_prediction) {
            image1_gradient = approx_obs.G.row(1);
            image1_energy = approx_obs.E(0, 1);
        }
        approx_obs.R = middle_point.R;
        gpr::field::appendRows(approx_obs.R, temp);
        if (have_midpoint_prediction) {
            if (have_image1_prediction) {
                approx_obs.G.resize(2, middle_point.R.cols());
                approx_obs.G.row(0) = midpoint_gradient;
                approx_obs.G.row(1) = image1_gradient;
                approx_obs.E.resize(1, 2);
                approx_obs.E(0, 0) = midpoint_energy;
                approx_obs.E(0, 1) = image1_energy;
            } else {
                gpr::Observation image1_only;
                image1_only.R = temp;
                calculateApproximatePotential(image1_only);
                if (image1_only.G.rows() == 1 &&
                    image1_only.G.cols() == middle_point.R.cols() &&
                    image1_only.E.rows() >= 1 && image1_only.E.cols() >= 1) {
                    approx_obs.G.resize(2, middle_point.R.cols());
                    approx_obs.G.row(0) = midpoint_gradient;
                    approx_obs.G.row(1) = image1_only.G.row(0);
                    approx_obs.E.resize(1, 2);
                    approx_obs.E(0, 0) = midpoint_energy;
                    approx_obs.E(0, 1) = image1_only.E(0, 0);
                } else {
                    calculateApproximatePotential(approx_obs);
                }
            }
        } else {
            calculateApproximatePotential(approx_obs);
        }
        hssvd_mode_ready = true;
        hssvd_orient = orient;
        hssvd_ritz_curvature = hssvd_mode_estimate.second;
        hssvd_approx_obs = approx_obs;
        hssvd_rot_info = rot_info;
        if (hssvd_mode_selection_policy_ ==
            HssvdModeSelectionPolicy::ReferenceConnectedNegative) {
            if (std::isfinite(hssvd_ritz_curvature) &&
                hssvd_ritz_curvature < 0.0) {
                log_man
                    << "Installed HS-SVD reference-connected negative mode "
                    << "for dimer rotation";
            } else {
                log_man << "Installed HS-SVD lowest-curvature fallback; no "
                           "negative reference-connected mode";
            }
            log_man << " (reference overlap=" << reference_mode_overlap
                    << ", continuation overlap=" << seed_mode_overlap
                    << ", curvature=" << hssvd_ritz_curvature << ").\n";
        } else {
            log_man << "Installed HS-SVD minimum mode for dimer rotation.\n";
        }
    }

    // Rotate the dimer and re-calculate approximated energy and gradient
    // at image 1 when the finite trial requests a stencil update.
    if (!finite_stencil_rotated && hssvd_mode_ready &&
        (max_iter_relax_rot.inner > 0 || hssvd_mode_turned_dimer)) {
        log_man << "  Inner rotational iteration: 0\n";
        bool terminate_loop =
            rotateDimer(stop_citeria_gpr.angle_rotation, orient, rot_info,
                        middle_point, approx_obs);

        if (!terminate_loop) {
            orient = hssvd_orient;
            approx_obs = hssvd_approx_obs;
            rot_info = hssvd_rot_info;
        }
    } else if (!finite_stencil_rotated) {
        for (gpr::Index_t inner_iter_rot = 0;
             inner_iter_rot < max_iter_relax_rot.inner; ++inner_iter_rot) {
            log_man << "  Inner rotational iteration: " << inner_iter_rot
                    << "\n";
            bool terminate_loop =
                rotateDimer(stop_citeria_gpr.angle_rotation, orient, rot_info,
                            middle_point, approx_obs);

            if (terminate_loop) break;
        }
    }

    // Translate the dimer
    double cached_hssvd_curvature = std::numeric_limits<double>::quiet_NaN();
    if (use_hssvd_analytic_curvature_ && hssvd_mode_ready &&
        std::isfinite(hssvd_ritz_curvature) && orient.size() > 0 &&
        orient.rows() == hssvd_orient.rows() &&
        orient.cols() == hssvd_orient.cols() && orient.allFinite() &&
        hssvd_orient.allFinite()) {
        const double orient_norm = orient.norm();
        const double mode_norm = hssvd_orient.norm();
        const double norm_product = orient_norm * mode_norm;
        const double alignment =
            std::abs(gpr::field::flatDot(orient, hssvd_orient));
        const double orientation_tol =
            std::sqrt(std::numeric_limits<double>::epsilon()) *
            std::max(1.0, norm_product);
        if (norm_product > 0.0 &&
            std::abs(norm_product - alignment) <= orientation_tol)
            cached_hssvd_curvature = hssvd_ritz_curvature;
    }
    curvature = calculateCurvature(
        orient, approx_obs, use_hssvd_analytic_curvature_ && hssvd_mode_ready,
        cached_hssvd_curvature);
    translateDimer(middle_point, orient, approx_obs, curvature, trans_info,
                   R_new);

    return curvature;
}

gpr::Coord AtomicDimer::lowestModeFromGradientJacobian(
    const gpr::FieldMatrixd& gradient_jacobian, const gpr::Coord& R) const
{
    if (gradient_jacobian.rows() != gradient_jacobian.cols() ||
        gradient_jacobian.rows() == 0)
        return {};

    const Eigen::Index dof = gradient_jacobian.cols();
    const Eigen::MatrixXd Q = projectedCartesianBasis(R, dof);
    if (Q.cols() == 0) return {};

    const Eigen::MatrixXd H =
        0.5 * (Eigen::MatrixXd(gradient_jacobian) +
               Eigen::MatrixXd(gradient_jacobian).transpose());
    Eigen::MatrixXd Hsub = Q.transpose() * H * Q;
    Hsub = 0.5 * (Hsub + Hsub.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hsub);
    if (es.info() != Eigen::Success || es.eigenvectors().cols() == 0) return {};

    return rowModeFromVector(Q * es.eigenvectors().col(0));
}

std::pair<Eigen::VectorXd, double> AtomicDimer::riemannianLowestModeRTR(
    const std::function<bool(const Eigen::VectorXd&, Eigen::VectorXd&)>&
        apply_reduced_hessian,
    const Eigen::VectorXd& seed, gpr::Index_t max_outer, double angle_tol,
    std::size_t& hessian_applications) const
{
    // Riemannian trust-region Newton for the Rayleigh quotient on the unit
    // sphere, after ROPTLIB's SphereTxRQ problem under its RTRNewton solver.
    // The minimum mode is the minimiser of f(q) = q^T A q over ||q|| = 1, so
    // it is a manifold problem rather than a constrained Euclidean one, and
    // the dense projected eigensolve it replaces costs one Hessian-vector
    // product per degree of freedom. The trust-region subproblem is solved by
    // truncated conjugate gradient (Steihaug-Toint), which stops on negative
    // curvature or at the boundary, so each outer step costs a handful of
    // products regardless of dimension.
    const Eigen::Index k = seed.size();
    const double failed = std::numeric_limits<double>::quiet_NaN();
    if (k == 0) return {Eigen::VectorXd{}, failed};

    Eigen::VectorXd q = seed;
    if (!(q.norm() > 0.0)) return {Eigen::VectorXd{}, failed};
    q.normalize();

    Eigen::VectorXd Aq(k);
    if (!apply_reduced_hessian(q, Aq)) return {Eigen::VectorXd{}, failed};
    ++hessian_applications;
    double rayleigh = q.dot(Aq);

    // Tangent projection at q: the sphere's tangent space is q-orthogonal.
    const auto project = [](const Eigen::VectorXd& at,
                            const Eigen::VectorXd& v) {
        return (v - at.dot(v) * at).eval();
    };

    double radius = 1.0;           // in units of the unit sphere's radius
    const double max_radius = 2.0;  // a full quarter turn and then some
    for (gpr::Index_t outer = 0; outer < max_outer; ++outer) {
        const Eigen::VectorXd grad = project(q, Aq) * 2.0;
        const double grad_norm = grad.norm();
        // The Riemannian gradient is 2 P_q(Aq), so its norm carries units of
        // curvature and dividing by the curvature gives the angle still to
        // turn. Stopping at the dimer's configured rotation tolerance makes
        // the solve as cheap as the tolerance allows and, seeded with a mode
        // that already meets it, costs a single Hessian product.
        const double scale = std::max(std::abs(rayleigh),
                                      std::sqrt(std::numeric_limits<
                                                double>::epsilon()));
        if (!(grad_norm > angle_tol * scale)) break;

        // Truncated CG on the tangent space at q.
        Eigen::VectorXd eta = Eigen::VectorXd::Zero(k);
        // Accumulated Hessian action on eta, so the model decrease below
        // needs no extra product.
        Eigen::VectorXd Heta = Eigen::VectorXd::Zero(k);
        Eigen::VectorXd r = grad;
        Eigen::VectorXd delta = -r;
        double r_dot = r.squaredNorm();
        const double stop = std::min(0.1, std::sqrt(grad_norm)) * grad_norm;
        bool boundary = false;
        for (int inner = 0; inner < 2 * static_cast<int>(k) + 4; ++inner) {
            Eigen::VectorXd Adelta(k);
            if (!apply_reduced_hessian(delta, Adelta))
                return {Eigen::VectorXd{}, failed};
            ++hessian_applications;
            // Riemannian Hessian of the Rayleigh quotient on the sphere.
            const Eigen::VectorXd Hdelta =
                2.0 * (project(q, Adelta) - rayleigh * delta);
            const double curv = delta.dot(Hdelta);
            if (!(curv > 0.0)) { boundary = true; }
            else {
                const double alpha = r_dot / curv;
                if ((eta + alpha * delta).norm() >= radius) boundary = true;
                else {
                    eta += alpha * delta;
                    Heta += alpha * Hdelta;
                    r += alpha * Hdelta;
                    const double r_dot_new = r.squaredNorm();
                    if (std::sqrt(r_dot_new) <= stop) break;
                    delta = -r + (r_dot_new / r_dot) * delta;
                    r_dot = r_dot_new;
                    continue;
                }
            }
            // Negative curvature or boundary crossing: step to the boundary
            // along delta, which is the Steihaug-Toint exit.
            const double dd = delta.squaredNorm();
            if (!(dd > 0.0)) break;
            const double ed = eta.dot(delta);
            const double ee = eta.squaredNorm();
            const double disc = ed * ed + dd * (radius * radius - ee);
            if (!(disc >= 0.0)) break;
            const double tau = (-ed + std::sqrt(disc)) / dd;
            eta += tau * delta;
            Heta += tau * Hdelta;
            break;
        }
        if (!eta.allFinite() || !(eta.norm() > 0.0)) break;

        // Retraction: normalise q + eta back onto the sphere.
        Eigen::VectorXd q_trial = q + eta;
        if (!(q_trial.norm() > 0.0)) break;
        q_trial.normalize();
        Eigen::VectorXd Aq_trial(k);
        if (!apply_reduced_hessian(q_trial, Aq_trial))
            return {Eigen::VectorXd{}, failed};
        ++hessian_applications;
        const double rayleigh_trial = q_trial.dot(Aq_trial);

        // Model decrease predicted by the quadratic. Heta came out of the
        // conjugate-gradient recurrence, so this costs no further product.
        const double predicted = -(grad.dot(eta) + 0.5 * eta.dot(Heta));
        const double actual = rayleigh - rayleigh_trial;
        const double rho = (std::abs(predicted) > 0.0)
                               ? actual / predicted
                               : -1.0;
        if (rho < 0.25) radius *= 0.25;
        else if (rho > 0.75 && boundary)
            radius = std::min(2.0 * radius, max_radius);
        if (rho > 0.0) {
            q = q_trial;
            Aq = Aq_trial;
            rayleigh = rayleigh_trial;
        }
        if (radius < 1e-10) break;
    }
    return {q, rayleigh};
}

std::pair<gpr::Coord, double> AtomicDimer::estimateLowestModeAndCurvatureFromGP(
    const gpr::Coord& R, const gpr::Coord* seed_orient)
{
    const double no_curvature = std::numeric_limits<double>::quiet_NaN();
    auto empty_mode = [&]() -> std::pair<gpr::Coord, double> {
        return {gpr::Coord{}, no_curvature};
    };
    if (gpr_model == nullptr || R.rows() != 1 || R.cols() == 0)
        return empty_mode();

    const Eigen::Index dof = R.cols();
    const Eigen::MatrixXd Q = projectedCartesianBasis(R, dof);
    if (Q.cols() == 0) return empty_mode();

    gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared_hssvd;
    bool have_prepared_hssvd =
        gpr_model->getHssvdLocalActiveSetSize() > 0 &&
        gpr_model->prepareMeanHessianVectorHssvd(R, prepared_hssvd);
    auto apply_hssvd_hessian = [&](const Eigen::VectorXd& q_cart,
                                   Eigen::VectorXd& hv_cart) -> bool {
        if (have_prepared_hssvd)
            return gpr_model->applyMeanHessianVectorHssvd(prepared_hssvd,
                                                          q_cart, hv_cart);
        return gpr_model->calculateMeanHessianVectorHssvd(R, q_cart, hv_cart);
    };

    auto projected_seed = [&](const gpr::Coord* seed) -> Eigen::VectorXd {
        if (seed == nullptr || seed->rows() != 1 || seed->cols() != dof ||
            !seed->allFinite())
            return Eigen::VectorXd{};
        Eigen::VectorXd q = Q.transpose() * seed->transpose();
        if (!q.allFinite()) return Eigen::VectorXd{};
        return q;
    };

    Eigen::VectorXd q0 = projected_seed(seed_orient);
    if (q0.size() != Q.cols() || !q0.allFinite() || q0.norm() == 0.0) {
        q0 = projected_seed(&orient_init);
        if (q0.size() != Q.cols() || !q0.allFinite() || q0.norm() == 0.0) {
            q0 = Eigen::VectorXd::Zero(Q.cols());
            q0(0) = 1.0;
        }
    }

    auto full_subspace_solve = [&]() -> std::pair<gpr::Coord, double> {
        Eigen::MatrixXd HQ;
        const bool have_hessian_block =
            have_prepared_hssvd &&
            gpr_model->applyMeanHessianBlockHssvd(prepared_hssvd, Q, HQ) &&
            HQ.rows() == dof && HQ.cols() == Q.cols() && HQ.allFinite();
        if (!have_hessian_block) {
            HQ.resize(dof, Q.cols());
            for (Eigen::Index c = 0; c < Q.cols(); ++c) {
                Eigen::VectorXd hv;
                if (!apply_hssvd_hessian(Q.col(c), hv) || hv.size() != dof ||
                    !hv.allFinite())
                    return empty_mode();
                HQ.col(c) = hv;
            }
        }

        Eigen::MatrixXd Hsub = Q.transpose() * HQ;
        Hsub = 0.5 * (Hsub + Hsub.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hsub);
        if (es.info() != Eigen::Success || es.eigenvectors().cols() == 0)
            return empty_mode();

        const Eigen::Index mode_index = selectHssvdModeIndex(
            es.eigenvalues(), es.eigenvectors(), q0,
            hssvd_mode_selection_policy_);
        const Eigen::Index negative_mode_count =
            (es.eigenvalues().array() < 0.0).count();
        const double first_nonnegative_curvature =
            negative_mode_count < es.eigenvalues().size()
                ? es.eigenvalues()(negative_mode_count)
                : std::numeric_limits<double>::quiet_NaN();
        log_man << "HS-SVD projected Hessian spectrum (dimension="
                << Hsub.rows() << ", negative_modes=" << negative_mode_count
                << ", lowest_curvature=" << es.eigenvalues()(0)
                << ", selected_curvature=" << es.eigenvalues()(mode_index)
                << ", first_nonnegative_curvature="
                << first_nonnegative_curvature << ").\n";
        gpr::Coord mode =
            rowModeFromVector(Q * es.eigenvectors().col(mode_index));
        if (mode.size() != dof) return empty_mode();
        return {mode, es.eigenvalues()(mode_index)};
    };

    const Eigen::Index sub_dim = Q.cols();
    if (hssvd_mode_selection_policy_ ==
        HssvdModeSelectionPolicy::ReferenceConnectedNegative) {
        if (!have_prepared_hssvd) {
            have_prepared_hssvd =
                gpr_model->prepareMeanHessianVectorHssvd(R, prepared_hssvd);
        }
        return full_subspace_solve();
    }
    if (sub_dim <= 2) return full_subspace_solve();

    auto apply_projected_hessian = [&](const Eigen::VectorXd& q_sub,
                                       Eigen::VectorXd& out_sub) -> bool {
        const Eigen::VectorXd q_cart = Q * q_sub;
        Eigen::VectorXd hv_cart;
        if (!apply_hssvd_hessian(q_cart, hv_cart) || hv_cart.size() != dof ||
            !hv_cart.allFinite())
            return false;
        out_sub = Q.transpose() * hv_cart;
        return out_sub.allFinite();
    };


    const double spectral_residual_floor =
        std::sqrt(std::numeric_limits<double>::epsilon());
    double eigenvector_angle_tol = spectral_residual_floor;
    double eigenvalue_relative_residual_tol = 0.0;
    if (std::isfinite(stop_citeria_gpr.angle_rotation) &&
        stop_citeria_gpr.angle_rotation > 0.0) {
        const double right_angle = 0.5 * std::acos(-1.0);
        double mode_angle_budget = stop_citeria_gpr.angle_rotation;
        if (max_iter_relax_rot.inner > 0) {
            const double rotation_iterations =
                static_cast<double>(max_iter_relax_rot.inner);
            // The finite-dimer rotation estimator is omega = atan(ratio) / 2;
            // reserve that half-angle budget across configured rotations.
            mode_angle_budget = std::min(
                stop_citeria_gpr.angle_rotation,
                2.0 * stop_citeria_gpr.angle_rotation / rotation_iterations);
        }
        eigenvector_angle_tol =
            std::sin(std::min(mode_angle_budget, right_angle));
        // The dimer sees F_rot = 2r for Ritz residual r, so its convergence
        // estimator is omega = 0.5 * atan(||r|| / |lambda|).
        const double maximum_dimer_angle = 0.5 * right_angle;
        eigenvalue_relative_residual_tol =
            mode_angle_budget >= maximum_dimer_angle
                ? std::numeric_limits<double>::max()
                : std::tan(2.0 * mode_angle_budget);
    }

    Eigen::Index configured_subspace = 1;
    if (max_iter_new_pairs.inner > 0)
        configured_subspace +=
            static_cast<Eigen::Index>(max_iter_new_pairs.inner);
    if (max_iter_relax_rot.inner > 0)
        configured_subspace +=
            static_cast<Eigen::Index>(max_iter_relax_rot.inner);

    // A physical angle target and a budget spanning the projected space admit
    // an exact mode certificate with one batched HSSVD kernel contraction.
    const bool use_full_budget_block =
        eigenvalue_relative_residual_tol > 0.0 &&
        configured_subspace >= sub_dim;
    if (use_full_budget_block && !have_prepared_hssvd)
        have_prepared_hssvd =
            gpr_model->prepareMeanHessianVectorHssvd(R, prepared_hssvd);
    if (use_full_budget_block && have_prepared_hssvd)
        return full_subspace_solve();

    // Riemannian trust-region Newton on the sphere. The minimum mode is the
    // minimiser of the Rayleigh quotient under a unit-norm constraint, which
    // is a manifold problem; solving it as one costs a handful of
    // Hessian-vector products, where the dense projected eigensolve below
    // costs one per degree of freedom. Off by default until measured.
    if (riemannian_min_mode_) {
        std::size_t applications = 0;
        const auto rtr = riemannianLowestModeRTR(
            apply_projected_hessian, q0, kRiemannianMaxOuter,
            eigenvector_angle_tol, applications);
        if (rtr.first.size() == Q.cols() && rtr.first.allFinite() &&
            std::isfinite(rtr.second)) {
            const Eigen::VectorXd mode_cart = Q * rtr.first;
            if (mode_cart.size() == dof && mode_cart.allFinite() &&
                mode_cart.norm() > 0.0) {
                gpr::Coord mode(1, dof);
                mode.row(0) = mode_cart.normalized().transpose();
                log_man << "Riemannian min-mode: curvature " << rtr.second
                        << " in " << applications
                        << " Hessian applications (dense solve would take "
                        << Q.cols() << ").\n";
                return {mode, rtr.second};
            }
        }
        log_man << "Riemannian min-mode did not converge; falling back to the "
                   "projected eigensolve.\n";
    }

    gpr::linalg::RayleighRitzOptions rr_options;
    rr_options.max_subspace = std::min(sub_dim, configured_subspace);
    rr_options.relative_residual_tolerance = spectral_residual_floor;
    rr_options.eigenvalue_relative_residual_tolerance =
        eigenvalue_relative_residual_tol;
    rr_options.eigenvector_angle_tolerance = eigenvector_angle_tol;
    rr_options.allow_full_subspace_fallback = true;

    const auto result = gpr::linalg::lowestEigenpairRayleighRitz(
        sub_dim, apply_projected_hessian, q0, rr_options);
    if (result.converged && result.eigenvector.size() == sub_dim &&
        result.eigenvector.allFinite() && std::isfinite(result.eigenvalue)) {
        gpr::Coord mode = rowModeFromVector(Q * result.eigenvector);
        if (mode.size() == dof) return {mode, result.eigenvalue};
    }

    return full_subspace_solve();
}

gpr::Coord AtomicDimer::estimateLowestModeFromGP(const gpr::Coord& R,
                                                 const gpr::Coord* seed_orient)
{
    return estimateLowestModeAndCurvatureFromGP(R, seed_orient).first;
}

void AtomicDimer::callGeneralPotentialFromEON(
    const gpr::vector3_reg (&cell_dimensions)[3], gpr::Observation& mid_point,
    pot::PotentialWrapper& potential)
{
    long N;
    const double* R;
    const int* atomicNrs;
    double* F;
    double* U;
    const double box[9] = {
        cell_dimensions[0](0), cell_dimensions[0](1), cell_dimensions[0](2),
        cell_dimensions[1](0), cell_dimensions[1](1), cell_dimensions[1](2),
        cell_dimensions[2](0), cell_dimensions[2](1), cell_dimensions[2](2)};

    // One energy per configuration, gradient same shape as coordinates
    mid_point.E.resize(mid_point.R.rows(), 1);
    mid_point.G.resize(mid_point.R.rows(), mid_point.R.cols());

    // Total number of moving atoms
    N = gpr::coord::numPoints(mid_point.R);

    // Position at middle point
    R = mid_point.R.data();

    // Force at middle point
    F = mid_point.G.data();

    // Energy at middle point
    U = mid_point.E.data();

    // Atom types live in atomicNrs; is_frozen is the mobility mask.
    atomicNrs = atoms_config.atomicNrs.data();

    // Call for the potential calculations
    potential.force(N, R, atomicNrs, F, U, nullptr /*variance*/, box);
}

void AtomicDimer::evaluateAccurateEnergyAndForceAtMidPoint(
    gpr::Observation& middle_point, pot::PotentialWrapper& general_potential)
{
    aux::ProblemSetUp problem_setup;

    // Helper: call potential (MPI distribution handled in
    // calculateGeneralPotential)
    auto callPotential = [&](gpr::Observation& obs) {
        problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions,
                                                obs, general_potential,
                                                num_of_gen_potential_calls);
    };

    if (middle_point_init.E.size() == 0) {
        const auto start = std::chrono::steady_clock::now();
        callPotential(middle_point);
        if (profile_phase_timing_) {
            accurate_potential_seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start)
                    .count();
            ++accurate_potential_calls_;
        }

        // Set zero level of biased potential to the energy of the middle point
        // of the initial dimer
        E_zero_level = middle_point.E;
        middle_point.E.setZero();
        problem_setup.cutOffEnergy(E_zero_level, all_obs.E);

        // Assemble coordinates, energy and gradients of all Observation& points
        all_obs.append(middle_point);
        markObservedDataChanged();
    } else {
        E_zero_level = middle_point_init.E;

        const auto start = std::chrono::steady_clock::now();
        callPotential(middle_point);
        if (profile_phase_timing_) {
            accurate_potential_seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start)
                    .count();
            ++accurate_potential_calls_;
        }

        middle_point.E = middle_point_init.E;
        middle_point.G = middle_point_init.G;
        problem_setup.cutOffEnergy(E_zero_level, middle_point.E);

        all_obs.R = middle_point_init.R;
        all_obs.E = middle_point_init.E;
        all_obs.G = middle_point_init.G;
        markObservedDataChanged();
        problem_setup.cutOffEnergy(E_zero_level, all_obs.E);
    }
}

void AtomicDimer::recordImspeQueryHistory(const gpr::Coord& R_query)
{
    if (variance_gate_.imspe_history_size <= 0 || R_query.rows() != 1) return;
    const int D = static_cast<int>(R_query.cols());
    const int K = variance_gate_.imspe_history_size;
    if (imspe_query_history_.cols() != D || imspe_query_history_.rows() != K) {
        imspe_query_history_ = Eigen::MatrixXd::Zero(K, D);
        imspe_query_history_count_ = 0;
        imspe_query_history_head_ = 0;
    }
    imspe_query_history_.row(imspe_query_history_head_) =
        R_query.row(0).template cast<double>();
    imspe_query_history_head_ = (imspe_query_history_head_ + 1) % K;
    if (imspe_query_history_count_ < K) ++imspe_query_history_count_;
}

bool AtomicDimer::computeImspeAdmissionScore(const gpr::Coord& R_query,
                                             double& score,
                                             double& relative_gain,
                                             const bool allow_hssvd_local)
{
    score = std::numeric_limits<double>::quiet_NaN();
    relative_gain = std::numeric_limits<double>::quiet_NaN();
    if (gpr_model == nullptr || variance_gate_.imspe_history_size <= 0 ||
        R_query.rows() != 1 || R_query.cols() == 0)
        return false;

    const Eigen::Index D = R_query.cols();
    std::vector<Eigen::VectorXd> rows;
    rows.reserve(static_cast<std::size_t>(imspe_query_history_count_ + 5));
    const double duplicate_tol =
        std::sqrt(std::numeric_limits<double>::epsilon()) *
        std::sqrt(static_cast<double>(std::max<Eigen::Index>(D, 1)));

    auto push_row = [&](const gpr::Coord& R) {
        if (R.rows() != 1 || R.cols() != D) return;
        Eigen::VectorXd row = R.row(0).transpose();
        if (!row.allFinite()) return;
        if ((row - R_query.row(0).transpose()).norm() <= duplicate_tol) return;
        for (const auto& existing: rows) {
            if ((row - existing).norm() <= duplicate_tol) return;
        }
        rows.push_back(std::move(row));
    };

    for (int i = 0; i < imspe_query_history_count_; ++i) {
        gpr::Coord hist(1, D);
        hist.row(0) = imspe_query_history_.row(i);
        push_row(hist);
    }
    push_row(middle_point_init.R);
    push_row(image1.R);

    const gpr::Coord mode = estimateLowestModeFromGP(R_query);
    if (mode.rows() == 1 && mode.cols() == D && mode.allFinite()) {
        gpr::Coord plus = R_query + dimer_sep * mode;
        gpr::Coord minus = R_query - dimer_sep * mode;
        push_row(plus);
        push_row(minus);
    }

    if (rows.empty()) return false;

    Eigen::MatrixXd chain_pos(static_cast<Eigen::Index>(rows.size()) + 1, D);
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(rows.size()); ++i)
        chain_pos.row(i) = rows[static_cast<std::size_t>(i)].transpose();
    chain_pos.row(static_cast<Eigen::Index>(rows.size())) =
        R_query.row(0).template cast<double>();

    gpr::EigenMatrix K_post;
    try {
        gpr_model->calculateObservationPosteriorCovariance(
            chain_pos, K_post, allow_hssvd_local);
    } catch (...) {
        return false;
    }
    const Eigen::Index observation_channels =
        chain_pos.rows() * (chain_pos.cols() + 1);
    if (K_post.rows() != observation_channels ||
        K_post.cols() != observation_channels) {
        return false;
    }

    const Eigen::Index query_idx = chain_pos.rows() - 1;
    const double sigma_n2 = gpr_model->getLikGaussian().getSigma2();
    std::vector<Eigen::Index> target_queries(
        static_cast<std::size_t>(query_idx));
    std::iota(target_queries.begin(), target_queries.end(), Eigen::Index{0});
    const auto reduction = gpr::jointObservationForceVarianceReduction(
        K_post, chain_pos.rows(), chain_pos.cols(), query_idx, target_queries,
        sigma_n2);
    if (!reduction || !(reduction->target_variance > 0.0)) return false;
    score = reduction->variance_reduction;
    relative_gain = score / reduction->target_variance;
    return std::isfinite(relative_gain);
}

bool AtomicDimer::maybeSoftSkipViaImspe(const gpr::Coord& R_query)
{
    const bool soft_skip_enabled =
        variance_gate_.imspe_soft_threshold > 0.0 &&
        std::isfinite(variance_gate_.imspe_soft_threshold);
    if (!soft_skip_enabled) return false;

    double score = 0.0;
    double relative_gain = 0.0;
    const bool scored =
        computeImspeAdmissionScore(R_query, score, relative_gain, true);
    recordImspeQueryHistory(R_query);

    if (scored && score < variance_gate_.imspe_soft_threshold) {
        ++imspe_soft_skipped_calls_;
        return true;
    }
    return false;
}

double AtomicDimer::effectiveEmdDedupThreshold() const
{
    // Geometric floor: a midpoint inside the dimer finite-difference
    // stencil re-samples the local region rather than visiting a
    // distinct training location.
    double threshold = emd_dedup_threshold_;
    if (gpr_model == nullptr) return threshold;
    // Information floor: the resolution limit of the gradient GP. The
    // posterior saddle curvature recoverable from observations spaced
    // d apart halves at d = l * sigma_rel / 2 (model-problem law,
    // verified over six decades of noise), so rows closer than that
    // carry no curvature information at the live noise level and only
    // degrade conditioning. Both floors derive from the run's own
    // state; whichever binds, applies.
    const auto& cov = gpr_model->getSexpAtCovarianceFunction();
    const double magn = cov.getMagnSigma2();
    const double noise = gpr_model->getSigma2();
    const auto& ls = cov.getLengthScaleRef();
    double d_min = -1.0;
    if (ls.size() > 0 && std::isfinite(magn) && magn > 0.0 &&
        std::isfinite(noise) && noise > 0.0) {
        const double l_min = ls.minCoeff();
        if (std::isfinite(l_min) && l_min > 0.0) {
            const double d = 0.5 * l_min * std::sqrt(noise / magn);
            if (std::isfinite(d) && d > 0.0) d_min = d;
        }
    }
    // The geometric stencil floor keeps a dense (Cholesky) backend out of the
    // near-duplicate-row regime that wrecks its conditioning, so non-HS-SVD
    // runs keep whichever of {stencil, information floor} binds.
    if (!gpr_model->getHssvdBackend()) {
        if (d_min > 0.0) threshold = std::max(threshold, d_min);
        return threshold;
    }
    // Under the HS-SVD stable basis conditioning is handled directly
    // (cond(Psi)=1), so the stencil controls how finely the saddle is
    // resolved. The binding scale is the saddle-localization length
    // d_loc = tolerance / |mode curvature|: the minimum-mode force changes
    // by the convergence tolerance over d_loc, so spacing coarser than d_loc
    // cannot sample the sub-tolerance force-zero crossing, while spacing
    // finer than d_loc carries no convergence information and overfits the
    // gradient rows. The stencil shrinks toward d_loc, clamped not below the
    // GP information limit. Without a finite curvature estimate, the
    // localization scale is undefined and the geometric stencil stands.
    double eff = threshold;
    const double tol = stop_citeria_dimer.force;
    const double curv = std::abs(latest_mode_curvature_);
    if (std::isfinite(tol) && tol > 0.0 && std::isfinite(curv) && curv > 0.0) {
        const double d_loc = tol / curv;
        if (std::isfinite(d_loc) && d_loc > 0.0) eff = std::min(eff, d_loc);
    }
    if (d_min > 0.0) eff = std::max(eff, d_min);
    return eff;
}

double AtomicDimer::initialRotationStopCriterion() const
{
    const double criterion = stop_citeria_dimer.angle_rotation;
    return (criterion > 0.0 && std::isfinite(criterion)) ? criterion : 0.0;
}

bool AtomicDimer::shouldSkipOracleByImspeAdmission(const gpr::Coord& R_query)
{
    if (gpr_model == nullptr || R_query.rows() != 1 || all_obs.R.rows() == 0)
        return false;

    aux::Distance distance;
    gpr::FieldMatrixd dist;
    distance.dist_emd(R_query, all_obs.R, atoms_config, dist);
    if (dist.size() == 0) return false;
    const double min_emd = dist.minCoeff();
    if (!std::isfinite(min_emd) || min_emd >= effectiveEmdDedupThreshold() ||
        min_emd <= exactEmdDuplicateThreshold(R_query))
        return false;

    double score = 0.0;
    double relative_gain = 0.0;
    if (!computeImspeAdmissionScore(R_query, score, relative_gain, true))
        return false;

    const double sigma_n2 = gpr_model->getLikGaussian().getSigma2();
    double exact_score = score;
    double exact_relative_gain = relative_gain;
    if (score > sigma_n2) {
        const bool needs_exact_confirmation =
            gpr_model->getHssvdLocalPosteriorActiveSetSize() > 0;
        if (!needs_exact_confirmation ||
            !computeImspeAdmissionScore(R_query, exact_score,
                                        exact_relative_gain, false) ||
            exact_score > sigma_n2)
            return false;
    }

    ++imspe_soft_skipped_calls_;
    ++dedup_rejected_observations_;
    ++consecutive_degenerate_probes_;
    recordImspeQueryHistory(R_query);
    log_man << "IMSPE admission: skipped EMD-gray oracle (min EMD " << min_emd
            << " < " << effectiveEmdDedupThreshold() << ", score "
            << exact_score << " <= noise " << sigma_n2 << ", relative gain "
            << exact_relative_gain << ").\n";
    return true;
}

bool AtomicDimer::shouldSkipMidpointOracleByEmdNear(const gpr::Observation& obs)
{
    const gpr::Coord& R_query = obs.R;
    if (R_query.rows() != 1 || all_obs.R.rows() == 0) return false;

    aux::Distance distance;
    gpr::FieldMatrixd dist;
    distance.dist_emd(R_query, all_obs.R, atoms_config, dist);
    if (dist.size() == 0) return false;

    const double min_emd = dist.minCoeff();
    if (!std::isfinite(min_emd) || min_emd >= effectiveEmdDedupThreshold())
        return false;

    const double candidate_force = forceNormForConvergence(obs);
    const double best_force = bestObservedForceNorm();
    if (std::isfinite(candidate_force) && candidate_force < best_force) {
        log_man << "EMD admission: keeping midpoint oracle for new best "
                   "force candidate (force "
                << candidate_force << " < " << best_force << ", min EMD "
                << min_emd << " < " << effectiveEmdDedupThreshold() << ").\n";
        return false;
    }

    gpr::Observation mean_obs;
    mean_obs.R = R_query;
    calculateApproximatePotential(mean_obs);
    const double mean_force = forceNormForConvergence(mean_obs);
    if (std::isfinite(mean_force) && mean_force < stop_citeria_dimer.force) {
        log_man << "EMD admission: keeping midpoint oracle for GP "
                   "convergence candidate (force "
                << mean_force << " < " << stop_citeria_dimer.force
                << ", min EMD " << min_emd << " < "
                << effectiveEmdDedupThreshold() << ").\n";
        return false;
    }

    ++dedup_rejected_observations_;
    ++consecutive_degenerate_probes_;
    recordImspeQueryHistory(R_query);
    log_man << "EMD admission: skipped midpoint oracle (min EMD " << min_emd
            << " < " << effectiveEmdDedupThreshold()
            << "); consecutive degenerate probes "
            << consecutive_degenerate_probes_ << ".\n";
    return true;
}

bool AtomicDimer::maybeSkipAccurateViaVariance(gpr::Observation& obs,
                                               DimerOracleProbeRole role)
{
    // Returns true iff the GPR posterior energy variance at obs.R is
    // below the configured acceptance threshold and the predictive
    // force variance is below the dimer force convergence scale. On
    // skip, the obs is filled with the GPR mean prediction (so the
    // caller sees a valid middle_point / image1 Observation without
    // having invoked the true potential). Non-skip preserves obs
    // unchanged.
    //
    // Threshold resolution order:
    //   1. variance_gate_.accept_tau > 0          -> absolute eV^2 cap
    //   2. variance_gate_.accept_tau_relative > 0 -> tau_rel * magnSigma2
    //   3. neither set                            -> gate disabled
    //
    // Path 2 is system-adaptive: the SCG re-fit updates magnSigma2 each
    // outer iteration, so the effective cap tracks the current GP
    // signal variance without operator intervention.
    if (gpr_model == nullptr) return false;
    const bool emd_near_midpoint_skip_enabled =
        role == DimerOracleProbeRole::Midpoint &&
        variance_gate_.pre_oracle_emd_near_skip;
    if (emd_near_midpoint_skip_enabled &&
        shouldSkipMidpointOracleByEmdNear(obs)) {
        calculateApproximatePotential(obs);
        ++variance_skipped_accurate_calls_;
        return true;
    }
    const bool allow_imspe_soft_skip =
        role == DimerOracleProbeRole::StructuralImage1;
    const bool imspe_soft_skip_enabled =
        allow_imspe_soft_skip && variance_gate_.imspe_soft_threshold > 0.0 &&
        std::isfinite(variance_gate_.imspe_soft_threshold);
    if (imspe_soft_skip_enabled && shouldSkipOracleByImspeAdmission(obs.R)) {
        calculateApproximatePotential(obs);
        return true;
    }
    double tau = variance_gate_.accept_tau;
    if (tau <= 0.0) {
        const double tau_rel = variance_gate_.accept_tau_relative;
        if (tau_rel <= 0.0) {
            if (allow_imspe_soft_skip) (void)maybeSoftSkipViaImspe(obs.R);
            return false;
        }
        const double magn_sigma2 =
            gpr_model->getSexpAtCovarianceFunction().getMagnSigma2();
        if (!(magn_sigma2 > 0.0)) {
            if (allow_imspe_soft_skip) (void)maybeSoftSkipViaImspe(obs.R);
            return false;
        }
        tau = tau_rel * magn_sigma2;
    }

    // Probe variance at the query. calculateVarianceDispatched writes
    // variance (not mean) into the Observation's E / G fields -- MAP
    // writes the point-estimate variance, LAPLACE writes the mixture
    // variance (calibrated posterior including hyperparameter
    // uncertainty). The force-variance certificate uses the same norm
    // family as the final dimer force convergence test.
    //
    // Uses a reusable member scratch buffer (`variance_probe_scratch_`)
    // to avoid per-call heap allocations for .R / .E / .G on the hot
    // dimer path.
    variance_probe_scratch_.R = obs.R;
    calculateApproximateVariance(variance_probe_scratch_);
    if (variance_probe_scratch_.E.size() == 0) return false;
    if (variance_probe_scratch_.G.size() == 0) return false;

    const double var_max = variance_probe_scratch_.E.cwiseAbs().maxCoeff();
    const double force_tau =
        stop_citeria_dimer.force * stop_citeria_dimer.force;
    if (!(force_tau > 0.0)) return false;
    const double force_var_max = maxPredictiveForceVariance(
        variance_probe_scratch_.G, convergence_force_norm);
    if (force_var_max >= force_tau) return false;

    if (var_max >= tau) {
        // Variance gate says "fire oracle". Try the IMSPE soft-skip
        // path: when the candidate is EMD-novel against the training
        // set AND its IMSPE score over the recent-query ring buffer
        // is below imspe_soft_threshold, oracling at this point
        // would not collapse summed variance over the dimer's recent
        // novel exploration neighborhood. Suppress and use the GP
        // mean. Disabled by default (imspe_soft_threshold = 0);
        // identical behaviour to the absolute / relative gate alone
        // when disabled.
        if (allow_imspe_soft_skip && maybeSoftSkipViaImspe(obs.R)) {
            calculateApproximatePotential(obs);
            return true;
        }
        return false;
    }

    // GP is confident; install the GPR mean prediction into obs (in
    // place of the true potential call).
    calculateApproximatePotential(obs);
    ++variance_skipped_accurate_calls_;
    return true;
}

AtomicDimer::DimerModelStamp AtomicDimer::currentDimerModelStamp() const
{
    DimerModelStamp stamp;
    stamp.rows = all_obs.R.rows();
    if (gpr_model != nullptr) {
        const auto& cov = gpr_model->getSexpAtCovarianceFunction();
        stamp.magn_sigma2 = cov.getMagnSigma2();
        stamp.length_scale_norm = cov.getLengthScaleRef().norm();
    }
    return stamp;
}

void AtomicDimer::noteExactDuplicateHandback()
{
    // The handback reproduced a geometry the dictionary already holds, so
    // the oracle call added nothing. That alone proves little: a refit can
    // still move theta and send the next walk elsewhere. It is the pair of
    // facts -- no new row AND an unchanged fit -- that makes the next phase
    // a replay of this one, because the surrogate walk is deterministic in
    // the conditioned model. Counting duplicates without the model check
    // aborts searches that were still moving.
    const DimerModelStamp stamp = currentDimerModelStamp();
    if (stamp.matches(last_frozen_stamp_)) {
        ++consecutive_replayed_phases_;
    } else {
        consecutive_replayed_phases_ = 1;
    }
    last_frozen_stamp_ = stamp;
}

bool AtomicDimer::appendObservationIfInformative(const gpr::Observation& obs)
{
    // First row is always kept: there is nothing to dedup against, and
    // an empty all_obs would leave the GP without conditioning data.
    if (all_obs.R.rows() == 0 || obs.R.rows() == 0) {
        all_obs.append(obs);
        markObservedDataChanged();
        recordImspeQueryHistory(obs.R);
        consecutive_degenerate_probes_ = 0;
        consecutive_replayed_phases_ = 0;
        return true;
    }

    // Minimum EMD distance from the new row to every existing
    // observation. dist_emd returns one distance per existing row
    // (1 x N_obs); the smallest is the distance to the nearest
    // neighbour. Same metric and call shape as the early-stop
    // trust-region check isInterAtomicDistanceTooBig.
    aux::Distance distance;
    gpr::FieldMatrixd dist;
    distance.dist_emd(obs.R, all_obs.R, atoms_config, dist);

    Eigen::Index min_row = 0;
    Eigen::Index min_col = 0;
    const double min_emd = (dist.size() > 0)
                               ? dist.minCoeff(&min_row, &min_col)
                               : std::numeric_limits<double>::infinity();
    if (!std::isfinite(min_emd) || min_emd >= effectiveEmdDedupThreshold()) {
        all_obs.append(obs);
        markObservedDataChanged();
        recordImspeQueryHistory(obs.R);
        consecutive_degenerate_probes_ = 0;
        consecutive_replayed_phases_ = 0;
        return true;
    }

    double score = 0.0;
    double relative_gain = 0.0;
    const double sigma_n2 = gpr_model ? gpr_model->getLikGaussian().getSigma2()
                                      : std::numeric_limits<double>::infinity();
    const bool exact_degenerate = min_emd <= exactEmdDuplicateThreshold(obs.R);
    const Eigen::Index nearest_row =
        (dist.cols() == all_obs.R.rows()) ? min_col : min_row;
    const bool have_nearest_gradient =
        nearest_row >= 0 && nearest_row < all_obs.G.rows() &&
        obs.G.rows() == 1 && obs.G.cols() == all_obs.G.cols();
    const double live_mode_curvature = std::abs(latest_mode_curvature_);
    if (gpr_model != nullptr && gpr_model->getHssvdBackend() &&
        std::isfinite(live_mode_curvature) && live_mode_curvature > 0.0 &&
        !exact_degenerate && have_nearest_gradient &&
        stop_citeria_dimer.force > 0.0) {
        const Eigen::RowVectorXd residual =
            obs.G.row(0) - all_obs.G.row(nearest_row);
        const double residual_norm = forceNormForConvergence(residual);
        if (std::isfinite(residual_norm) &&
            residual_norm > stop_citeria_dimer.force) {
            all_obs.append(obs);
            markObservedDataChanged();
            recordImspeQueryHistory(obs.R);
            consecutive_degenerate_probes_ = 0;
        consecutive_replayed_phases_ = 0;
            log_man << "EMD admission: accepted force-residual observation "
                       "(min EMD "
                    << min_emd << " < " << effectiveEmdDedupThreshold()
                    << ", force residual " << residual_norm << " > "
                    << stop_citeria_dimer.force << ").\n";
            return true;
        }
    }
    const bool imspe_informative =
        !exact_degenerate &&
        computeImspeAdmissionScore(obs.R, score, relative_gain, true) &&
        score > sigma_n2;

    double exact_score = score;
    double exact_relative_gain = relative_gain;
    const bool needs_exact_confirmation =
        gpr_model && gpr_model->getHssvdLocalPosteriorActiveSetSize() > 0;
    // A local active-set posterior conditions on a training subset, so
    // its IMSPE score is a screening value for EMD-gray candidates. The
    // full posterior remains the admission certificate for appending a
    // near-duplicate observation.
    // Relative-gain floor: a near-duplicate (EMD-gray) row is only worth an
    // appended observation if its posterior-variance reduction beats the
    // noise-to-signal ratio in RELATIVE terms. exact_score > sigma_n2 alone is
    // too weak -- sigma_n2 is a tiny absolute floor, so a flat-variance system
    // (e.g. an over-smoothed length-scale on the simplest cases) admits a
    // stream of zero-information near-duplicates (relative_gain ~ 1e-9) and
    // never makes progress. relative_gain = score/chain_trace and the floor
    // sigma_n2/magn are both GP-derived (no magic constant); informative rows
    // clear it by orders.
    const double magn_for_gain =
        (gpr_model != nullptr)
            ? gpr_model->getSexpAtCovarianceFunction().getMagnSigma2()
            : 0.0;
    const double rel_gain_floor =
        (magn_for_gain > 0.0 && std::isfinite(magn_for_gain))
            ? sigma_n2 / magn_for_gain
            : 0.0;
    const bool exact_informative =
        imspe_informative &&
        (!needs_exact_confirmation ||
         computeImspeAdmissionScore(obs.R, exact_score, exact_relative_gain,
                                    false)) &&
        exact_score > sigma_n2 && std::isfinite(exact_relative_gain) &&
        exact_relative_gain > rel_gain_floor;

    if (!exact_informative) {
        // The oracle call is already paid for. A low IMSPE score says the
        // row's *location* adds no posterior-variance reduction, but its
        // observed energy/gradient can still contradict the model -- and
        // a GP that never receives the residual at the point where it is
        // wrong relaxes to the same wrong point every phase. Fold the row
        // into the nearest EMD representative (same mechanism as the
        // nonterminal convergence certificate) so the residual conditions
        // the model without adding a rank-poor row.
        if (coalesceObservationIntoNearestEmdRepresentative(obs)) {
            return true;
        }
        // Coalescing declines only for a row the dictionary already holds
        // exactly. Anything else is a measurement the oracle has been paid
        // for, and a measurement is data: the IMSPE score chooses where to
        // acquire, it does not license discarding a value already in hand.
        // Dropping it leaves the model at its old size, so the next phase
        // relaxes to the same geometry and the search reaches its outer cap
        // having spent one accurate call per phase and kept none.
        if (!(std::isfinite(min_emd) &&
              min_emd <= exactEmdDuplicateThreshold(obs.R))) {
            all_obs.append(obs);
            markObservedDataChanged();
            recordImspeQueryHistory(obs.R);
            consecutive_degenerate_probes_ = 0;
            consecutive_replayed_phases_ = 0;
            log_man << "IMSPE admission: kept uninformative but paid "
                       "observation (min EMD "
                    << min_emd << ", score " << exact_score << ", noise "
                    << sigma_n2 << ", relative gain " << exact_relative_gain
                    << ").\n";
            return true;
        }
        ++dedup_rejected_observations_;
        ++consecutive_degenerate_probes_;
        noteExactDuplicateHandback();
        recordImspeQueryHistory(obs.R);
        log_man << "IMSPE admission: rejected exact duplicate observation "
                   "(min EMD "
                << min_emd << " <= " << exactEmdDuplicateThreshold(obs.R)
                << "); consecutive degenerate probes "
                << consecutive_degenerate_probes_ << ".\n";
        return false;
    }

    all_obs.append(obs);
    markObservedDataChanged();
    recordImspeQueryHistory(obs.R);
    ++imspe_admitted_near_duplicate_observations_;
    consecutive_degenerate_probes_ = 0;
    log_man << "IMSPE admission: accepted EMD-gray observation (min EMD "
            << min_emd << " < " << effectiveEmdDedupThreshold() << ", score "
            << exact_score << " > noise " << sigma_n2 << ", relative gain "
            << exact_relative_gain << ").\n";
    return true;
}

bool AtomicDimer::coalesceObservationIntoNearestEmdRepresentative(
    const gpr::Observation& obs)
{
    if (all_obs.R.rows() == 0 || obs.R.rows() != 1 ||
        obs.R.cols() != all_obs.R.cols() || obs.G.rows() != 1 ||
        obs.G.cols() != all_obs.G.cols() || obs.E.rows() != 1 ||
        obs.E.cols() != all_obs.E.cols())
        return false;

    aux::Distance distance;
    gpr::FieldMatrixd dist;
    distance.dist_emd(obs.R, all_obs.R, atoms_config, dist);
    if (dist.size() == 0) return false;

    Eigen::Index min_row = 0;
    Eigen::Index min_col = 0;
    const double min_emd = dist.minCoeff(&min_row, &min_col);
    if (!std::isfinite(min_emd) || min_emd >= effectiveEmdDedupThreshold() ||
        min_emd <= exactEmdDuplicateThreshold(obs.R))
        return false;

    const Eigen::Index nearest_row =
        (dist.cols() == all_obs.R.rows()) ? min_col : min_row;
    if (nearest_row < 0 || nearest_row >= all_obs.R.rows()) return false;

    all_obs.R.row(nearest_row) = obs.R.row(0);
    all_obs.E.row(nearest_row) = obs.E.row(0);
    all_obs.G.row(nearest_row) = obs.G.row(0);
    markObservedDataChanged();
    recordImspeQueryHistory(obs.R);
    consecutive_degenerate_probes_ = 0;
    log_man << "EMD admission: coalesced near-duplicate observation into "
               "nearest representative (min EMD "
            << min_emd << " < " << effectiveEmdDedupThreshold() << ").\n";
    return true;
}

void AtomicDimer::appendConvergenceCertificateObservation(
    const gpr::Observation& obs)
{
    if (obs.R.rows() == 0) return;
    const double certificate_force = forceNormForConvergence(obs);
    if (!(std::isfinite(certificate_force) &&
          certificate_force < stop_citeria_dimer.force)) {
        if (coalesceObservationIntoNearestEmdRepresentative(obs)) return;
        log_man << "Final convergence certificate: true midpoint witness is "
                   "nonterminal; preserving EMD/IMSPE admission state.\n";
        return;
    }

    bool exact_duplicate = false;
    if (all_obs.R.rows() > 0) {
        aux::Distance distance;
        gpr::FieldMatrixd dist;
        distance.dist_emd(obs.R, all_obs.R, atoms_config, dist);
        if (dist.size() > 0) {
            const double min_emd = dist.minCoeff();
            exact_duplicate = std::isfinite(min_emd) &&
                              min_emd <= exactEmdDuplicateThreshold(obs.R);
        }
    }
    if (exact_duplicate) {
        log_man << "Final convergence certificate: true midpoint witness "
                   "already present in training set.\n";
        return;
    }

    all_obs.append(obs);
    markObservedDataChanged();
    recordImspeQueryHistory(obs.R);
    consecutive_degenerate_probes_ = 0;
    log_man << "Final convergence certificate: appended true midpoint "
               "witness.\n";
}

bool AtomicDimer::evaluateAccurateEnergyAndForce(
    gpr::Observation& obs, pot::PotentialWrapper& general_potential,
    bool apply_emd_dedup)
{
    aux::ProblemSetUp problem_setup;

    // Force eval: MPI image-wise distribution lives inside
    // calculateGeneralPotential. All ranks must enter the call so the
    // collective Allreduce there sees every rank.
    auto callPotential = [&](gpr::Observation& o) {
        problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions,
                                                o, general_potential,
                                                num_of_gen_potential_calls);
    };

    const auto start = std::chrono::steady_clock::now();
    callPotential(obs);
    if (profile_phase_timing_) {
        accurate_potential_seconds_ +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
        ++accurate_potential_calls_;
    }
    problem_setup.cutOffEnergy(E_zero_level, obs.E);
    // The published configuration bounds the search at max_energy above the
    // starting point (eOn [Saddle Search] max_energy, 10 eV in every config
    // the reference driver wrote); this path never had the bound, and a walk
    // that marched up a repulsive wall entered sixteen consecutive oracle
    // rows spanning ten decades of energy into the training set, after which
    // no fit behaves. A row above the bound is out of the model's domain: it
    // is not appended, and the rejection feeds the replay machinery, whose
    // escape restores the best measured midpoint.
    if (obs.E.size() > 0 && std::isfinite(obs.E(0, 0))) {
        if (!std::isfinite(first_oracle_energy_))
            first_oracle_energy_ = obs.E(0, 0);
        const double ceiling_e =
            first_oracle_energy_ + max_energy_above_start_;
        if (max_energy_above_start_ > 0.0 && obs.E(0, 0) > ceiling_e) {
            // The row is far above the search's energy window, but discarding
            // it leaves the surrogate's fiction about the region uncorrected
            // and the walk returns there. Admit it TAMED instead: compress
            // the energy excess logarithmically above the bound and cap the
            // gradient magnitude with its direction preserved, so the model
            // learns the region climbs without one spike washing out the
            // regression -- a row at 3e6 eV otherwise stretches the target
            // range across ten decades and no fit behaves.
            const double excess = obs.E(0, 0) - ceiling_e;
            const double compressed =
                ceiling_e + max_energy_above_start_ *
                                std::log1p(excess / max_energy_above_start_);
            log_man << "Oracle energy " << obs.E(0, 0)
                    << " is above the search window; admitting the row "
                       "with the energy compressed to "
                    << compressed << ".\n";
            obs.E(0, 0) = compressed;
            if (obs.G.rows() > 0 && obs.G.row(0).allFinite()) {
                // Cap on the same scale the compression sets: the gradient
                // of the compressed energy shrinks by the compression slope,
                // and the direction is the physical content.
                const double gmax = obs.G.row(0).cwiseAbs().maxCoeff();
                const double gcap =
                    10.0 * std::max(1.0, max_energy_above_start_);
                if (gmax > gcap) obs.G.row(0) *= gcap / gmax;
            }
            last_row_rejected_energy_ = true;
        }
    }
    // Sheet-consistency guard: a true PES is gradient-integrable, so a new
    // row landing near an existing one must satisfy the midpoint rule
    // |dE - (g_avg . dR)| up to curvature. A violation far beyond that
    // bound means the two rows sit on different SCF solutions (measured on
    // the seam cell: rows 0.005 A apart, 0.1 eV apart, gradients ~1 eV/A).
    // Feeding both sheets to one GP poisons every prediction. Keep the
    // lower sheet: replace the stored row when the new one is lower, and
    // when the new one is higher, hand the walk back the retained trusted
    // row as its recovery anchor instead of admitting the seam row.
    if (obs.R.rows() > 0 && obs.E.size() > 0 && obs.G.rows() > 0 &&
        all_obs.R.rows() > 0 && obs.R.cols() == all_obs.R.cols()) {
        const gpr::Index_t natoms3 = obs.R.cols();
        gpr::Index_t nearest = -1;
        double nearest_maxd = std::numeric_limits<double>::infinity();
        for (gpr::Index_t i = 0; i < all_obs.R.rows(); ++i) {
            double maxd2 = 0.0;
            for (gpr::Index_t j = 0; j + 2 < natoms3; j += 3) {
                const double dx = obs.R(0, j) - all_obs.R(i, j);
                const double dy = obs.R(0, j + 1) - all_obs.R(i, j + 1);
                const double dz = obs.R(0, j + 2) - all_obs.R(i, j + 2);
                maxd2 = std::max(maxd2, dx * dx + dy * dy + dz * dz);
            }
            const double maxd = std::sqrt(maxd2);
            if (maxd < nearest_maxd) {
                nearest_maxd = maxd;
                nearest = i;
            }
        }
        constexpr double kSeamCheckRadius = 0.05;   // A, max-atom
        constexpr double kSeamDefectFloor = 0.05;   // eV
        if (nearest >= 0 && nearest_maxd < kSeamCheckRadius) {
            double predicted = 0.0;
            for (gpr::Index_t j = 0; j < natoms3; ++j) {
                predicted += 0.5 *
                             (obs.G(0, j) + all_obs.G(nearest, j)) *
                             (obs.R(0, j) - all_obs.R(nearest, j));
            }
            const double de = obs.E(0, 0) - all_obs.E(nearest, 0);
            const double defect = std::abs(de - predicted);
            if (defect > kSeamDefectFloor &&
                defect > std::abs(predicted)) {
                ++seam_events_;
                if (obs.E(0, 0) < all_obs.E(nearest, 0)) {
                    log_man << "SCF seam at max-atom distance "
                            << nearest_maxd << " (defect " << defect
                            << " eV): new row is the lower sheet; "
                               "replacing stored row "
                            << nearest << ".\n";
                    all_obs.R.row(nearest) = obs.R.row(0);
                    all_obs.E(nearest, 0) = obs.E(0, 0);
                    all_obs.G.row(nearest) = obs.G.row(0);
                    markObservedDataChanged();
                    recordImspeQueryHistory(obs.R);
                    consecutive_degenerate_probes_ = 0;
                    consecutive_replayed_phases_ = 0;
                    return true;
                }
                log_man << "SCF seam at max-atom distance " << nearest_maxd
                        << " (defect " << defect
                        << " eV): rejecting the upper-sheet row and "
                           "re-anchoring on the retained observation.\n";
                obs.R.row(0) = all_obs.R.row(nearest);
                obs.E(0, 0) = all_obs.E(nearest, 0);
                obs.G.row(0) = all_obs.G.row(nearest);
                return false;
            }
        }
    }
    if (!apply_emd_dedup || !oracle_admission_gate_) {
        // The accurate call is paid for, so the row it produced joins the
        // training set. This is what the published implementation does for
        // every accurate evaluation, and what the structural companion
        // probe (image 1) has always done here.
        all_obs.append(obs);
        markObservedDataChanged();
        recordImspeQueryHistory(obs.R);
        consecutive_degenerate_probes_ = 0;
        consecutive_replayed_phases_ = 0;
        return true;
    }
    // EMD dedup at the all_obs entry point: a near-duplicate row makes
    // the GP covariance singular and per-burst SCG diverge. Reject it
    // here so the dimer's own hyperparameter optimisation always runs
    // on an EMD-distinct training set.
    return appendObservationIfInformative(obs);
}

void AtomicDimer::performInitialRotations(gpr::Observation& middle_point,
                                          gpr::Coord& orient,
                                          pot::PotentialWrapper& potential)
{
    gpr::Coord temp;
    gpr::Index_t outer_iter;
    gpr::Coord orient_old;
    gpr::LBFGSInfo rot_info;  // Information on rotation
    gpr::Observation approx_obs;
    const double stop_citeria_gpr_init = initialRotationStopCriterion();

#ifdef WITH_HDF5
    // Rank-gate the H5 trace: only rank 0 writes; other ranks keep `file`
    // null and skip the dump calls below. Avoids concurrent ranks racing
    // on H5Fcreate / H5Gopen2 against the same on-disk file. The trace is
    // also OFF unless explicitly enabled -- benchmark/production runs never
    // want the debug dump and its shared-path collisions.
    bool h5_writer = hdf5_trace_enabled_;
#ifdef GPR_LINALG_SCALAPACK
    {
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            int rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            h5_writer = (rank == 0);
        }
    }
#endif
    std::unique_ptr<gpr::io::H5Dumper> file;
    if (h5_writer) {
        // A trace-file open failure must not abort the dimer search.
        try {
            file = std::make_unique<gpr::io::H5Dumper>(
                hdf5_trace_path_, gpr::io::H5Dumper::Mode::Overwrite);
        } catch (const std::exception& e) {
            std::cerr << "[dimer] HDF5 trace open skipped: " << e.what()
                      << "\n";
            file.reset();
        }
    }
#endif
    for (outer_iter = 0; outer_iter < max_iter_init_rot.outer; ++outer_iter) {
        log_man << "Outer rotational iteration: " << outer_iter << "\n";

        if (isRotationalConvergenceReached(orient, middle_point)) {
            log_man << "Rotated the initial dimer in " << outer_iter + 1
                    << " outer"
                       " iterations (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            break;
        }

        // Every outer iteration may pay for a full hyperparameter refit and
        // per-call posterior update. The wall-time win for non-MAP modes
        // comes from variance-gated acquisition skipping accurate force
        // evaluations, while unchanged observations reuse the current
        // optimized state.
        if (!hasOptimizedCurrentObservedData()) {
            gpr_model->setHyperparameters(all_obs, atoms_config);
            if (!refreshGPRModelFixedThetaIfObjectiveStationary())
                optimizeGPRModel();
            applyLikelihoodNoiseFloorAfterRefit();
        } else if (profile_phase_timing_) {
            log_man << "GP optimize skipped: observation data unchanged.\n";
        }

        orient_old = orient;
        orient = orient_init;

        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        gpr::field::appendRows(approx_obs.R, temp);
        calculateApproximatePotential(approx_obs);
#ifdef WITH_HDF5
        if (file) {
            const std::string base =
                "/initial_rotations/" + std::to_string(outer_iter);
            file->dump(base + "/positions", approx_obs.R.data(),
                       approx_obs.R.size());
            file->dump(base + "/gradients", approx_obs.G.data(),
                       approx_obs.G.size());
            file->dump(base + "/energy", approx_obs.E.data(),
                       approx_obs.E.size());
        }
#endif

        rot_info.clear();
        rot_info.num_cg_iter = middle_point.R.cols();
        rot_info.num_lbfgs_iter = middle_point.R.cols();

        gpr::Index_t inner_iter;
        for (inner_iter = 0; inner_iter < max_iter_init_rot.inner;
             ++inner_iter) {
            log_man << " Inner rotational iteration: " << inner_iter << "\n";
            bool terminate_loop =
                rotateDimer(stop_citeria_gpr_init, orient, rot_info,
                            middle_point, approx_obs);
            if (terminate_loop) break;
        }
        checkIfMaxIterReachedAndPrintWarning(
            inner_iter, max_iter_init_rot.inner, "dimer rotation");

        if (inner_iter == 0) {
            log_man << "Rotated the initial dimer in " << outer_iter + 1
                    << " outer iterations (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            log_man << "WARNING: Dimer orientation converged on the GP surface "
                       "(stop criteria = "
                    << stop_citeria_gpr_init
                    << "), but not on the true PES (stop criteria = "
                    << stop_citeria_dimer.angle_rotation << ").\n";
            break;
        } else {
            if (outer_iter > 0) {
                if (checkRotationalConvergence(
                        orient, orient_old,
                        stop_citeria_dimer.angle_rotation)) {
                    log_man << "Rotated the initial dimer in " << outer_iter + 1
                            << " outer iterations (total number of image "
                               "evaluations: "
                            << getNumEvaluations() << ".\n";
                    break;
                }
            }
            updateLocation(orient, middle_point.R, image1.R);
            if (!maybeSkipAccurateViaVariance(
                    image1, DimerOracleProbeRole::StructuralImage1)) {
                // Structural image-1 companion: never EMD-deduped.
                evaluateAccurateEnergyAndForce(image1, potential,
                                               /*apply_emd_dedup=*/false);
            }
        }
    }
    checkIfMaxIterReachedAndPrintWarning(outer_iter, max_iter_init_rot.outer,
                                         "initial rotations");
}

std::pair<double, gpr::Coord> AtomicDimer::performGPRIterations(
    gpr::Observation& middle_point, gpr::Coord& orient,
    pot::PotentialWrapper& potential)
{
    gpr::Coord orient_init_gpr;
    gpr::Coord R_previous;
    gpr::Coord R_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord R_new;
    gpr::Observation approx_obs;
    double stop_dimer_gp = 0.;
    gpr::Index_t outer_iter;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;
    double curvature = 0.;

    orient_init_gpr = orient;
    gpr::Coord alignment_reference = orient_init_gpr;
    const bool path_leashed_recovery =
        hssvd_mode_selection_policy_ ==
            HssvdModeSelectionPolicy::ReferenceConnectedNegative &&
        preserve_initial_alignment_reference_;
    double best_oracle_force = forceNormForConvergence(middle_point);
    // Burst-level progress contract: the leashed-recovery handback fires
    // when a measured trial is worse than the SEED, not worse than the
    // running best. Per-phase best-monotonicity is stricter than the
    // controller's own recovery acceptance (recovery_force < pre_force)
    // and a saddle approach routinely passes through non-monotone
    // measured forces; demanding descent on every measured phase capped
    // real bursts at one or two phases and no burst ever converged.
    const double seed_oracle_force = best_oracle_force;
    gpr::Observation best_oracle_midpoint = middle_point;
    gpr::Coord best_oracle_orientation = orient;
    bool use_first_hssvd_mode_as_alignment_reference =
        use_hssvd_analytic_curvature_ &&
        !preserve_initial_alignment_reference_;
    relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::Unspecified;
    first_surrogate_action_ = {};

    for (outer_iter = 0;
         dimerPhaseBudgetAllows(outer_iter, max_iter_new_pairs.outer);
         ++outer_iter) {
        log_man << "Outer relaxation iteration: " << outer_iter << "\n";

        // Controlled-refit audit hook: write the exact observation set this
        // phase's refit sees, so an external tool can fit the same rows with
        // a different implementation and diff the posteriors.
        if (const char* dump_dir = std::getenv("GPRD_DUMP_DIR")) {
            std::ofstream dump(std::string(dump_dir) + "/obs_p" +
                               std::to_string(outer_iter) + ".txt");
            dump.precision(17);
            dump << all_obs.R.rows() << " " << all_obs.R.cols() << "\n";
            for (Eigen::Index r = 0; r < all_obs.R.rows(); ++r) {
                for (Eigen::Index c = 0; c < all_obs.R.cols(); ++c)
                    dump << all_obs.R(r, c) << " ";
                dump << all_obs.E(r, 0) << " ";
                for (Eigen::Index c = 0; c < all_obs.G.cols(); ++c)
                    dump << all_obs.G(r, c) << " ";
                dump << "\n";
            }
        }
        const bool reinitialize_hyperparameters =
            outer_iter < num_bigiter_initparam ||
            atoms_config.n_pt > gpr_model->getSexpAtCovarianceFunction()
                                    .getLengthScaleRef()
                                    .cols();
        if (!hasOptimizedCurrentObservedData()) {
            // The published loop passes only the sexpat flag and lets the
            // constant-kernel and sqrt-t prior arguments take their default,
            // so the scale of the prior on magnSigma2 is refreshed from the
            // current energy range on every relaxation phase. Freezing it at
            // the phase-zero range leaves the signal variance fitted against
            // a stale prior as the observed range grows.
            gpr_model->setHyperparameters(
                all_obs, atoms_config, reinitialize_hyperparameters,
                reinitialize_hyperparameters,
                refresh_signal_prior_each_phase_
                    ? true
                    : reinitialize_hyperparameters);
            if (!refreshGPRModelFixedThetaIfObjectiveStationary())
                optimizeGPRModel();
            applyLikelihoodNoiseFloorAfterRefit();
        } else if (profile_phase_timing_) {
            log_man << "GP optimize skipped: observation data unchanged.\n";
        }

        stop_dimer_gp = surrogateForceTolerance(middle_point);
        const double phase_entry_force = forceNormForConvergence(middle_point);
        log_man << "Phase anchor true force " << phase_entry_force
                << ", inner surrogate threshold " << stop_dimer_gp << ".\n";

        middle_point.R = middle_point_init.R;
        orient = orient_init_gpr;

        defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr,
                        outer_iter, R_previous, orient_previous, middle_point,
                        orient);
        // Where this phase walks from. If the measurement at the geometry it
        // hands back turns out worse than the force it started with, the walk
        // was a step in the wrong direction and this is the point the next
        // phase should re-enter at.
        const gpr::Coord phase_entry_R = middle_point.R;
        const gpr::Coord phase_entry_orient = orient;

        // Replay breaker of last resort. A phase whose anchor repeats the
        // previous phase's anchor at coordinate resolution is a
        // deterministic fixed point: the oracle re-measures the same
        // geometry, the appended row duplicates an existing one, the model
        // is unchanged, and the same walk repeats to the phase cap
        // (measured: an anchor pinned bit-identical for 266 of 300 phases).
        // Nothing in the deterministic loop can break the cycle, so the
        // start orientation is re-seeded, which changes the rotation's
        // basin without touching the model or the data.
        if (replay_kick_ && phase_replay_anchor_.size() == middle_point.R.size() &&
            phase_replay_anchor_.isApprox(middle_point.R, 1e-12)) {
            ++replay_anchor_repeats_;
        } else {
            replay_anchor_repeats_ = 0;
        }
        phase_replay_anchor_ = middle_point.R;
        if (replay_kick_ && replay_anchor_repeats_ >= 2) {
            std::mt19937 rng(static_cast<unsigned>(1995 + outer_iter));
            std::normal_distribution<double> normal(0.0, 1.0);
            for (Eigen::Index i = 0; i < orient.size(); ++i)
                *(orient.data() + i) = normal(rng);
            const double onorm = orient.norm();
            if (onorm > 1e-15) orient /= onorm;
            log_man << "Replayed anchor detected ("
                    << replay_anchor_repeats_
                    << " repeats); re-seeded the start orientation.\n";
            replay_anchor_repeats_ = 0;
        }

        bool require_midpoint_oracle = false;
        const gpr::Index_t esmax_before_phase = num_esmax;
        curvature = performRotationAndTranslationWithGPR(
            stop_dimer_gp, middle_point, orient, R_latest_conv, R_previous,
            orient_latest_conv, orient_previous, R_new, num_esmax, num_es1,
            outer_iter, require_midpoint_oracle,
            outer_iter == 0 ? &first_surrogate_action_ : nullptr);
        broadcastObservation(middle_point);
        broadcastDenseMatrix(orient);
        broadcastDenseMatrix(R_latest_conv);
        broadcastDenseMatrix(R_previous);
        broadcastDenseMatrix(orient_latest_conv);
        broadcastDenseMatrix(orient_previous);
        broadcastDenseMatrix(R_new);
        curvature = broadcastDouble(curvature);
        broadcastIndex(num_esmax);
        broadcastIndex(num_es1);
        require_midpoint_oracle = broadcastBool(require_midpoint_oracle);
        if (num_esmax > esmax_before_phase) {
            ++consecutive_budget_cut_phases_;
        } else {
            consecutive_budget_cut_phases_ = 0;
        }
        // Two independent triggers, one per stall signature: consecutive
        // budget-cut walks (truncation churn), and a best-force plateau far
        // from tolerance (converging walks that make no progress -- the
        // holdout cell sat at best 9.78 for thirty-six phases; a fixed
        // phase-count trigger fired there too late to finish in budget).
        {
            const double best_now = bestMidpointForceNorm();
            if (std::isfinite(best_now) &&
                best_now < rescue_best_force_seen_ * (1.0 - 1e-3)) {
                rescue_best_force_seen_ = best_now;
                phases_since_best_improved_ = 0;
            } else {
                ++phases_since_best_improved_;
            }
        }
        const bool plateau_far_from_tolerance =
            phases_since_best_improved_ >= kDeepRescuePlateauPatience &&
            std::isfinite(rescue_best_force_seen_) &&
            rescue_best_force_seen_ > 10.0 * stop_citeria_dimer.force;
        if (!deep_rescue_engaged_ &&
            (consecutive_budget_cut_phases_ >= kDeepRescuePatience ||
             plateau_far_from_tolerance)) {
            deep_rescue_engaged_ = true;
            divisor_stop_criteria_gpr =
                std::max(divisor_stop_criteria_gpr, kDeepRescueDivisor);
            adaptive_es_threshold_ = false;
            // The rescue owns the depth unconditionally. The first deep
            // walks from a shallow-trained model overshoot, the calibration
            // throttle punishes them straight back to the shallow tenth,
            // and the cell stays trapped (post-rescue thresholds 0.4-1.0
            // where the deep surface asks 0.03). Deep-walk data teaches
            // the model out of the plateau only if the walks stay deep.
            adaptive_depth_ = false;
            effective_divisor_ = kDeepRescueDivisor;
            log_man << "Deep-walk rescue engaged (budget-cut streak "
                    << consecutive_budget_cut_phases_ << ", best force "
                    << rescue_best_force_seen_ << " flat for "
                    << phases_since_best_improved_ << " phases, phase "
                    << outer_iter << "): divisor "
                    << divisor_stop_criteria_gpr
                    << ", adaptive early stop off.\n";
            phases_since_best_improved_ = 0;
        } else if (deep_rescue_engaged_ && plateau_far_from_tolerance &&
                   replay_kick_ &&
                   replay_escapes_used_ < kMaxReplayEscapes) {
            // A plateau that survives the deep surface is the walk
            // re-entering the same mispredicted basin (44 phases flat at
            // 4.74 on the holdout AFTER depth was owned). Same remedy as
            // a replay cycle: re-enter from the best measured midpoint
            // with a re-seeded orientation, on the same bounded budget.
            ++replay_escapes_used_;
            phases_since_best_improved_ = 0;
            if (best_oracle_midpoint.R.size() == middle_point.R.size())
                middle_point = best_oracle_midpoint;
            std::mt19937 rng(static_cast<unsigned>(
                1729 + outer_iter + 997 * replay_escapes_used_));
            std::normal_distribution<double> normal(0.0, 1.0);
            for (Eigen::Index i = 0; i < orient.size(); ++i)
                *(orient.data() + i) = normal(rng);
            const double onorm = orient.norm();
            if (onorm > 1e-15) orient /= onorm;
            R_previous = middle_point.R;
            orient_previous = orient;
            log_man << "Post-rescue plateau escape " << replay_escapes_used_
                    << ": restored the best oracle midpoint and re-seeded "
                       "the orientation.\n";
        }
        if (use_first_hssvd_mode_as_alignment_reference && orient.size() > 0 &&
            orient.allFinite()) {
            alignment_reference = orient;
            use_first_hssvd_mode_as_alignment_reference = false;
        }

        // Oracle the midpoint of this phase. A variance-gated skip is
        // not a degenerate probe (no oracle call was made), so it does
        // not advance the handback counter; only an actual EMD-rejected
        // oracle row does.
        bool midpoint_appended = false;
        last_row_rejected_energy_ = false;
        bool midpoint_from_surrogate =
            !require_midpoint_oracle &&
            maybeSkipAccurateViaVariance(middle_point);
        midpoint_from_surrogate = broadcastBool(midpoint_from_surrogate);
        bool midpoint_oracle_certified = !midpoint_from_surrogate;
        if (const char* dump_dir = std::getenv("GPRD_DUMP_DIR")) {
            std::ofstream dump(std::string(dump_dir) + "/query_p" +
                               std::to_string(outer_iter) + ".txt");
            dump.precision(17);
            for (Eigen::Index c = 0; c < middle_point.R.cols(); ++c)
                dump << middle_point.R(0, c) << " ";
            dump << "\n";
        }
        if (!midpoint_from_surrogate) {
            midpoint_appended =
                evaluateAccurateEnergyAndForce(middle_point, potential);
            noteMidpointOracleForce(middle_point);
        }
        midpoint_appended = broadcastBool(midpoint_appended);
        broadcastObservation(middle_point);
        broadcastObservation(all_obs);
        markObservedDataChanged();

        // Calibration of the last claim: the ratio of the measured force at
        // the handback to what the surrogate claimed there. Feeds the
        // adaptive relaxation depth for the next phase.
        if (!midpoint_from_surrogate && !last_row_rejected_energy_ &&
            std::isfinite(last_claimed_force_) &&
            last_claimed_force_ > 0.0) {
            const double measured = surrogateForceMetric(middle_point);
            if (std::isfinite(measured) && measured > 0.0)
                force_miscalibration_ = measured / last_claimed_force_;
        } else if (last_row_rejected_energy_) {
            force_miscalibration_ = 20.0;
        }
        // Earned depth: a calibrated handback at most doubles the effective
        // divisor toward the configured maximum, a lie caps it at
        // tolerance over the miscalibration immediately. Recovery over
        // several phases is what breaks the deep-overshoot two-cycle.
        if (adaptive_depth_) {
            double next = effective_divisor_ * 2.0;
            if (std::isfinite(force_miscalibration_) &&
                force_miscalibration_ > 1.0) {
                next = std::min(next, miscalibration_tolerance_ /
                                          force_miscalibration_);
            }
            effective_divisor_ = std::max(
                10.0, std::min(next, divisor_stop_criteria_gpr));
        }

        // Consecutive out-of-domain handbacks: the walk keeps proposing
        // geometries above the energy bound, the rows never enter the model,
        // and nothing changes between phases. Escape directly: restore the
        // best measured midpoint and re-seed the orientation.
        if (last_row_rejected_energy_) {
            ++energy_rejected_handbacks_;
        } else {
            energy_rejected_handbacks_ = 0;
        }
        if (energy_rejected_handbacks_ >= 3 &&
            best_oracle_midpoint.R.size() == middle_point.R.size()) {
            middle_point = best_oracle_midpoint;
            std::mt19937 rng(static_cast<unsigned>(4099 + outer_iter));
            std::normal_distribution<double> normal(0.0, 1.0);
            for (Eigen::Index i = 0; i < orient.size(); ++i)
                *(orient.data() + i) = normal(rng);
            const double onorm = orient.norm();
            if (onorm > 1e-15) orient /= onorm;
            R_previous = middle_point.R;
            orient_previous = orient;
            energy_rejected_handbacks_ = 0;
            log_man << "Out-of-domain handback escape: restored the best "
                       "oracle midpoint and re-seeded the orientation.\n";
        }

        // One oracle event, at most one pruned row: drop the observation the
        // posterior at the current location provably no longer needs, so the
        // refit below already sees the smaller set.
        if (midpoint_appended && use_adaptive_prune_) {
            pruneObservationsAdaptive(middle_point);
            broadcastObservation(all_obs);
        }

        // The oracle has now answered for the geometry the last phase handed
        // back, so the surrogate's predicted improvement can be scored against
        // the realized one and the excursion radius updated. Only meaningful
        // when a true evaluation actually happened.
        if (!midpoint_from_surrogate && middle_point.G.rows() > 0 &&
            middle_point.G.cols() == middle_point.R.cols() &&
            middle_point.G.row(0).allFinite()) {
            gpr::Coord measured_force(1, middle_point.G.cols());
            measured_force.row(0) = -middle_point.G.row(0);
            gpr::Coord measured_translated;
            dimer::Dimer measure_dimer(dimer_sep, is_subsystem(atoms_config));
            measure_dimer.translateForce(measured_force, orient,
                                         measured_translated);
            updateSurrogateTrustFromPhase(measured_translated.norm());
        }

        const bool rotation_uninformative =
            alignment_abort_tol_ > 0.0 &&
            !isRotationCurvatureInformative(curvature);
        const bool degenerate_midpoint_probe =
            shouldProbeImage1ForDegenerateMidpoint();

        bool final_force_converged =
            isFinalConvergenceReached(middle_point, stop_citeria_dimer.force);
        if (midpoint_from_surrogate && final_force_converged) {
            log_man << "Final convergence certificate: confirming GP-filled "
                       "midpoint with accurate force.\n";
            const bool certificate_appended =
                evaluateAccurateEnergyAndForce(middle_point, potential);
            noteMidpointOracleForce(middle_point);
            midpoint_oracle_certified = true;
            final_force_converged = isFinalConvergenceReached(
                middle_point, stop_citeria_dimer.force);
            if (!final_force_converged && !certificate_appended) {
                appendConvergenceCertificateObservation(middle_point);
            }
        }
        final_force_converged = broadcastBool(final_force_converged);
        broadcastObservation(middle_point);
        broadcastObservation(all_obs);
        markObservedDataChanged();

        // Outer trust-region acceptance. A phase that hands back a geometry
        // whose measured force is worse than the force it started from was a
        // step in the wrong direction: the surrogate promised a relaxation the
        // true surface does not have there. The observation it bought still
        // joins the training set, but it must not become the point the next
        // phase walks from, and the corridor that licensed the excursion is
        // narrowed so the next walk cannot repeat it. Measured on the anchor
        // traces, roughly every third phase is such a step and each costs two
        // more to undo.
        const double phase_exit_force = forceNormForConvergence(middle_point);
        if (outer_trust_rejection_ && !final_force_converged &&
            std::isfinite(phase_exit_force) &&
            std::isfinite(phase_entry_force) &&
            phase_exit_force > phase_entry_force &&
            phase_entry_R.size() == middle_point.R.size()) {
            R_previous = phase_entry_R;
            orient_previous = phase_entry_orient;
            outer_trust_scale_ =
                std::max(outer_trust_min_scale_, outer_trust_scale_ * 0.5);
            log_man << "Rejected relaxation phase: measured force "
                    << phase_exit_force << " is worse than the "
                    << phase_entry_force
                    << " it started from; re-entering from the anchor and "
                       "narrowing the corridor to "
                    << outer_trust_scale_ << ".\n";
        } else if (outer_trust_rejection_) {
            outer_trust_scale_ = std::min(1.0, outer_trust_scale_ * 2.0);
        }

        const double trial_oracle_force =
            forceNormForConvergence(middle_point);
        const bool measured_descent_certified =
            midpoint_oracle_certified &&
            std::isfinite(trial_oracle_force) &&
            trial_oracle_force < best_oracle_force;

        double phase_reference_alignment =
            std::numeric_limits<double>::quiet_NaN();
        if (orient.cols() > 0 &&
            orient.cols() == alignment_reference.cols()) {
            const double dot =
                gpr::field::flatDot(orient, alignment_reference);
            const double norm_product =
                orient.norm() * alignment_reference.norm();
            if (std::isfinite(dot) && std::isfinite(norm_product) &&
                norm_product > 0.0) {
                phase_reference_alignment = std::abs(dot) / norm_product;
            }
        }

        // The history contains every measured phase, including a rejected
        // non-descent trial. Recovery consumers need its curvature and oracle
        // certificate even when the live midpoint is restored below.
        {
            DimerPhaseRecord rec;
            rec.position = middle_point.R;
            rec.gradient = middle_point.G;
            rec.energy =
                (middle_point.E.size() > 0) ? middle_point.E(0, 0) : 0.0;
            rec.curvature = curvature;
            rec.reference_alignment = phase_reference_alignment;
            rec.oracle_certified = midpoint_oracle_certified;
            rec.measured_descent_certified = measured_descent_certified;
            phase_history_.push_back(rec);
        }

        const DimerOracleProgressAction oracle_progress_action =
            selectDimerOracleProgressAction(
                path_leashed_recovery, midpoint_oracle_certified,
                seed_oracle_force, trial_oracle_force);
        if (!final_force_converged &&
            oracle_progress_action ==
                DimerOracleProgressAction::RestoreBestAndHandBack) {
            log_man << "True-PES trust handback: measured force "
                    << trial_oracle_force << " regressed past seed force "
                    << seed_oracle_force << " after " << outer_iter + 1
                    << " phases; restored best oracle midpoint for outer "
                       "path refresh.\n";
            middle_point = best_oracle_midpoint;
            orient = best_oracle_orientation;
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::MeasuredNonDescent;
            break;
        }
        if (measured_descent_certified) {
            best_oracle_force = trial_oracle_force;
            best_oracle_midpoint = middle_point;
            best_oracle_orientation = orient;
        }

        if (final_force_converged) {
            R_latest_conv = middle_point.R;
            orient_latest_conv = orient;
            final_converged_ = true;
            // Record the min-mode rotational angle at the converged midpoint so
            // a caller (the OCI/MMF hook) can certify the saddle on the dimer
            // axis alignment + negative curvature, not on force alone. omega is
            // the rotation angle of the current orient under the true-PES
            // rotation force (same estimator as
            // isRotationalConvergenceReached).
            //
            // The rotation residual is only a valid TS test on a stencil whose
            // image 1 sits at midpoint + dimer_sep * orient with the SAME
            // orient as the converged midpoint. The per-phase image-1
            // evaluation runs AFTER this convergence check, so image1.G here
            // still belongs to the previous phase's orientation: computing
            // omega against it reports the residual of a mismatched dimer and
            // can read large (omega ~ 0.65 rad) even when the installed mode is
            // aligned, or small when it is not. Refresh image 1 at the
            // converged midpoint and current orient on the true potential
            // first, so the recorded omega is the genuine true-PES rotation
            // residual at the accepted geometry. One oracle call, paid once per
            // converged burst; it is what makes isMinModeAngleCertified() a
            // real saddle test rather than a stale-stencil artefact.
            // The min-mode angle certificate is for the OCI/MMF caller, and
            // it costs one accurate call at the converged midpoint. The
            // published search stops on the force criterion alone, so the
            // classic walk does not buy a certificate no one reads.
            if (!classic_surrogate_walk_) {
            updateLocation(orient, middle_point.R, image1.R);
            evaluateAccurateEnergyAndForce(image1, potential,
                                           /*apply_emd_dedup=*/false);
            broadcastObservation(image1);
            broadcastObservation(all_obs);
            markObservedDataChanged();
            {
                dimer::Dimer omega_dimer(dimer_sep, is_subsystem(atoms_config));
                gpr::Coord G01_loc = middle_point.G;
                gpr::field::appendRows(G01_loc, image1.G);
                gpr::Coord F_rot_omega;
                omega_dimer.rotateForce(G01_loc, orient, F_rot_omega);
                const double omega = omega_dimer.estimateRotationalAngle(
                    orient, G01_loc, F_rot_omega);
                final_rotation_omega_ =
                    std::isfinite(omega)
                        ? omega
                        : std::numeric_limits<double>::infinity();
            }
            }
            latest_mode_curvature_ = curvature;
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::ForceConverged;
            log_man << "Final convergence obtained after " << outer_iter + 1
                    << " relaxation phases (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            break;
        }

        // AtomicGPDimer interleave. A GP-surrogate rotation that ends
        // with a non-negative (or non-finite) curvature carries no
        // usable rotational information: the rotation force is a finite
        // difference of the GP gradient across the dimer separation and
        // vanishes on a flat / over-smoothed surrogate, so the rotation
        // "converges" (omega < T_anglerot) onto its starting axis
        // without ever rotating. Spend one true evaluation at image 1 so
        // the next phase's rotation has a real curvature sample. The
        // image-1 row goes through the same EMD/IMSPE admission as every
        // steady-state oracle row: an EMD-distinct companion appends, an
        // EMD-near one folds its residual into the nearest
        // representative. An unconditional append here re-samples the
        // stuck region, grows the training set with rank-poor rows, and
        // resets the degenerate-probe counter that the burst handback
        // needs to fire.
        // The published relaxation loop spends exactly one accurate call per
        // phase, on the midpoint. The image-1 interleave and the degenerate
        // -midpoint probe are additions for the NEB burst, whose rotation
        // shares the band's GP; each fires an extra accurate call, and the
        // classic walk measures 1.32 calls per phase against the published 1.
        if (!classic_surrogate_walk_ &&
            (evaluate_image1_each_phase_ || rotation_uninformative ||
             degenerate_midpoint_probe)) {
            if (degenerate_midpoint_probe) {
                log_man << "Degenerate-midpoint recovery: acquiring "
                           "structural image-1 probe.\n";
            }
            updateLocation(orient, middle_point.R, image1.R);
            const bool must_oracle_structural_image1 = !midpoint_appended;
            bool image1_from_surrogate =
                !must_oracle_structural_image1 &&
                maybeSkipAccurateViaVariance(
                    image1, DimerOracleProbeRole::StructuralImage1);
            image1_from_surrogate = broadcastBool(image1_from_surrogate);
            if (!image1_from_surrogate) {
                evaluateAccurateEnergyAndForce(image1, potential);
            }
            broadcastObservation(image1);
            broadcastObservation(all_obs);
            markObservedDataChanged();
        }
        if (rotation_uninformative) {
            ++consecutive_uninformative_rotations_;
        } else {
            consecutive_uninformative_rotations_ = 0;
        }

        // OCI-NEB degenerate-probe handback. When successive burst
        // phases keep oracling EMD near-duplicate geometries, the dimer
        // is re-probing one region without gathering distinct data: the
        // GP has nothing new to condition on and SCG cannot move theta
        // usefully. Rather than thrash, abort the burst early and hand
        // control back to the NEB (the dimer can re-trigger later). This
        // is a Skipped-equivalent termination, alongside the alignment
        // and positive-curvature handback criteria; the OCI-NEB
        // controller restores the pre-burst CI position.
        // Replay termination. The phase handed back a geometry the model
        // already holds AND the fit did not move, so the next phase runs the
        // same deterministic walk from the same state and hands back the same
        // point. Continuing spends one accurate call per phase to the outer
        // cap without changing anything: measured on singlet/015, where the
        // anchor force froze at 1115 eV/A and the model at 21 observations
        // for all 300 phases while 571 handbacks were rejected as duplicates.
        if (consecutive_replayed_phases_ >= kMaxReplayedPhases) {
            // Escape before terminating: the cycle is a property of the
            // walk's entry state, not of the data. Re-enter from the best
            // oracle-measured midpoint with a re-seeded orientation, which
            // changes both the translation start and the rotation basin.
            // Only a bounded number of escapes is spent; a search that
            // replays through them genuinely cannot leave.
            if (replay_kick_ && replay_escapes_used_ < kMaxReplayEscapes) {
                ++replay_escapes_used_;
                consecutive_replayed_phases_ = 0;
                if (best_oracle_midpoint.R.size() == middle_point.R.size())
                    middle_point = best_oracle_midpoint;
                std::mt19937 rng(
                    static_cast<unsigned>(2026 + outer_iter +
                                          997 * replay_escapes_used_));
                std::normal_distribution<double> normal(0.0, 1.0);
                for (Eigen::Index i = 0; i < orient.size(); ++i)
                    *(orient.data() + i) = normal(rng);
                const double onorm = orient.norm();
                if (onorm > 1e-15) orient /= onorm;
                R_previous = middle_point.R;
                orient_previous = orient;
                log_man << "Replayed-phase escape " << replay_escapes_used_
                        << ": restored the best oracle midpoint and "
                           "re-seeded the orientation.\n";
                continue;
            }
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::DegenerateProbe;
            log_man << "Replayed-phase stop: " << consecutive_replayed_phases_
                    << " consecutive phases reproduced a held geometry with an"
                       " unchanged fit after "
                    << outer_iter + 1
                    << " phases; the search cannot leave this state.\n";
            break;
        }
        if (shouldAbortDegenerateProbeBurst()) {
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::DegenerateProbe;
            log_man << "Degenerate-probe handback: "
                    << consecutive_degenerate_probes_
                    << " consecutive EMD near-duplicate probes after "
                    << outer_iter + 1
                    << " phases; aborting burst, handing back to NEB.\n";
            break;
        }

        // OCI-NEB uninformative-rotation handback. Successive phases
        // ending with a non-negative GP curvature -- each having already
        // spent a true image-1 evaluation -- mean those true samples
        // failed to expose a saddle mode: the dimer cannot resolve an
        // unstable direction at this geometry. Translating further would
        // follow a curvature-free surrogate off the reaction path (the
        // messy-PES failure mode). Abort the burst and hand control back
        // to the NEB, alongside the degenerate-probe and alignment
        // criteria.
        if (consecutive_uninformative_rotations_ >=
            kMaxUninformativeRotations) {
            relaxation_termination_reason_ =
                DimerRelaxationTerminationReason::UninformativeRotation;
            log_man << "Uninformative-rotation handback: "
                    << consecutive_uninformative_rotations_
                    << " phases with no negative-curvature GP mode after "
                    << outer_iter + 1
                    << " phases; aborting burst, handing back to NEB.\n";
            break;
        }

        // OCI-NEB alignment-governed termination. The dimer axis stays
        // aligned with the active alignment reference; a low alignment
        // means the burst is following a different mode.
        if (alignment_abort_tol_ > 0.0 &&
            std::isfinite(phase_reference_alignment)) {
            // The controller suspends the band-tangent leash for this burst
            // only where the chain tangent is an unreliable saddle-mode seed:
            // the GP is over-confident-but-inaccurate at the CI, or the CI has
            // reached the adaptive acceptance threshold (it is close to
            // convergence). In that regime the true unstable mode legitimately
            // diverges from the coarse chain tangent, so aborting on alignment
            // discards a converging burst on a high-DOF system. Outside that
            // regime the leash holds, so a burst cannot wander onto a wrong
            // saddle.
            if (phase_reference_alignment < alignment_abort_tol_ &&
                !leash_relax_when_close_) {
                relaxation_termination_reason_ =
                    DimerRelaxationTerminationReason::AlignmentLoss;
                log_man << "Alignment-governed termination: |d.tau| = "
                        << phase_reference_alignment
                        << " < " << alignment_abort_tol_ << " after "
                        << outer_iter + 1 << " phases.\n";
                break;
            }
        }
    }

    if (max_iter_new_pairs.outer > 0 &&
        outer_iter == max_iter_new_pairs.outer) {
        relaxation_termination_reason_ =
            DimerRelaxationTerminationReason::PhaseBudget;
        log_man << "Maximum number of outer iterations ("
                << max_iter_new_pairs.outer << ") reached.\n";
    }
    totalIterations = outer_iter + 1;

    return {curvature, orient};
}

void AtomicDimer::execute(pot::PotentialWrapper& general_potential)
{
    gpr::Observation middle_point;

    gpr::FieldMatrixd E_gp;
    gpr::Coord orient;
    gpr::Coord orient_old;
    std::chrono::duration<double> elp_time;
    auto start = std::chrono::steady_clock::now();
    std::pair<double, gpr::Coord> eigen_data;

    if (!isAtomsConfigurationCorrect()) {
        log_man
            << "Error! The structure of atoms configuration is incorrect!\n";
        return;
    }
    final_converged_ = false;
    latest_mode_curvature_ = 0.0;
    phase_history_.clear();
    dedup_rejected_observations_ = 0;
    consecutive_degenerate_probes_ = 0;
    consecutive_replayed_phases_ = 0;
    last_frozen_stamp_ = DimerModelStamp{};
    consecutive_uninformative_rotations_ = 0;

    gpr::coord::normalizeRow(orient_init, 0);
    middle_point.R = middle_point_init.R;
    orient = orient_init;

    // 1) Evaluate accurate energy E0 and force F0 at the middle point R0
    evaluateAccurateEnergyAndForceAtMidPoint(middle_point, general_potential);

    // 2) Check final convergence using accurate force F0
    if (isFinalConvergenceReached(middle_point, stop_citeria_dimer.force)) {
        final_converged_ = true;
        log_man << "Final convergence obtained in the beginning ("
                << getNumEvaluations() << " image evaluations).\n";
        eigen_data.first = 0;
        eigen_data.second = orient_init;
        assignFinalResults(middle_point, eigen_data);
        const double elapsed_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
        logPhaseTimingSummary(elapsed_seconds);
        return;
    }

    if (max_iter_init_rot.outer > 0) {
        // 3) Evaluate energy E1 and force F1 at R1
        updateLocation(orient, middle_point.R, image1.R);
        // Structural image-1 companion for the initial GP model: never
        // EMD-deduped.
        evaluateAccurateEnergyAndForce(image1, general_potential,
                                       /*apply_emd_dedup=*/false);

        // 5) Repeat initial rotations until rotational convergence
        performInitialRotations(middle_point, orient, general_potential);
    }

    if (max_iter_init_rot.outer == 0 &&
        (evaluate_image1_each_phase_ || all_obs.R.rows() < 2)) {
        updateLocation(orient, middle_point.R, image1.R);
        // Structural image-1 companion for the initial GP model: never
        // EMD-deduped.
        evaluateAccurateEnergyAndForce(image1, general_potential,
                                       /*apply_emd_dedup=*/false);
        log_man << "Evaluated image 1 of the dimer for the initial GP model.\n";
    }

    // 6) Repeat GPR iterations until final convergence
    eigen_data = performGPRIterations(middle_point, orient, general_potential);

    assignFinalResults(middle_point, eigen_data);

    if (debug_level == DEBUG_L1) {
        log_man << "\n";
        log_man << "Call statistics:\n";
        log_man << " General potential: " << getTotalForceCalls() << "\n";
        log_man << " GPR     potential: " << getTotalGPRForceCalls() << "\n";
        log_man << "\n";
    }

    elp_time = std::chrono::steady_clock::now() - start;
    log_man << "Elapsed time: " << elp_time.count() << "s\n";
    logPhaseTimingSummary(elp_time.count());

    if (shouldLogDimerFinalState(debug_level)) {
        log_man << "Final midpoint positions:\n" << middle_point.R << '\n';
        log_man << "Final midpoint energy:\n" << middle_point.E << '\n';
        log_man << "Final midpoint gradient:\n" << middle_point.G << '\n';
    }
}

} /* namespace atmd */
