// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

// TU-private definitions of the four Laplace cache types nested under
// GaussianProcessRegression. Forward-declared in the public header; the
// out-of-class definitions live here so the .cpp split (Predict.cpp,
// Variance.cpp, Laplace.cpp) can share them without re-pasting the
// 200-line struct bodies.

#include <Eigen/Core>
#include <cstdint>
#include <vector>

#include "../../../backend/Macros.h"
#include "../../auxiliary/MatrixComparison.h"
#include "../GaussianProcessRegression.h"
#include "../LaplaceINLA.h"
#include "../MapObjective.h"

namespace gpr {

struct GaussianProcessRegression::LaplacePosteriorStamp {
    std::uint64_t model_revision = 0;
    int mpi_rank = 0;
    int mpi_size = 1;
    bool theta_includes_likelihood_noise = false;
    GPModelProfile model_profile = GPModelProfile::EXTENDED;
    bool zbl_mean = false;
    bool ff_mean = false;
    std::shared_ptr<const priors::SurfacePriorMean> surface_mean;
    std::shared_ptr<const geometry::InternalCoordinateChart> chart;
    std::shared_ptr<const GeodesicHeatEnergyForceKernel> heat;
    std::shared_ptr<const KernelOperator> additive_kernel;
    double sigma2_value = 0.0;
    double likelihood_sigma2 = 0.0;
    double jitter_sigma2_value = 0.0;
    double sexpat_pair_cutoff = 0.0;
    double sexpat_pair_cutoff_width = 0.0;
    Index_t atom_n_pt = 0;
    Eigen::Index R_rows = 0;
    Eigen::Index R_cols = 0;
    Eigen::Index R_indices_size = 0;
    Eigen::Index y_train_size = 0;
    Eigen::VectorXd theta_star;
    Eigen::VectorXd const_parameters;
    Eigen::VectorXd lik_parameters;
    Eigen::Vector3d sexpat_gaussian_prior = Eigen::Vector3d::Zero();
    Eigen::Vector3d sexpat_sqrtt_prior = Eigen::Vector3d::Zero();

    [[nodiscard]] bool validForPosterior() const noexcept
    {
        return theta_star.size() > 0 && R_rows > 0 && R_cols > 0 &&
               R_indices_size > 0 && y_train_size > 0;
    }

    [[nodiscard]] bool matches(const LaplacePosteriorStamp& other) const
    {
        using detail::matrixExactlyEqual;
        return model_revision == other.model_revision &&
               mpi_rank == other.mpi_rank && mpi_size == other.mpi_size &&
               theta_includes_likelihood_noise ==
                   other.theta_includes_likelihood_noise &&
               model_profile == other.model_profile &&
               zbl_mean == other.zbl_mean && ff_mean == other.ff_mean &&
               surface_mean == other.surface_mean && chart == other.chart &&
               heat == other.heat && additive_kernel == other.additive_kernel &&
               sigma2_value == other.sigma2_value &&
               likelihood_sigma2 == other.likelihood_sigma2 &&
               jitter_sigma2_value == other.jitter_sigma2_value &&
               sexpat_pair_cutoff == other.sexpat_pair_cutoff &&
               sexpat_pair_cutoff_width == other.sexpat_pair_cutoff_width &&
               atom_n_pt == other.atom_n_pt && R_rows == other.R_rows &&
               R_cols == other.R_cols &&
               R_indices_size == other.R_indices_size &&
               y_train_size == other.y_train_size &&
               matrixExactlyEqual(theta_star, other.theta_star) &&
               matrixExactlyEqual(const_parameters, other.const_parameters) &&
               matrixExactlyEqual(lik_parameters, other.lik_parameters) &&
               matrixExactlyEqual(sexpat_gaussian_prior,
                                  other.sexpat_gaussian_prior) &&
               matrixExactlyEqual(sexpat_sqrtt_prior, other.sexpat_sqrtt_prior);
    }
};

struct GaussianProcessRegression::LaplacePosteriorSignature {
    LaplacePosteriorStamp stamp;
    int mpi_rank = 0;
    int mpi_size = 1;
    bool theta_includes_likelihood_noise = false;
    double sigma2_value = 0.0;
    double likelihood_sigma2 = 0.0;
    double jitter_sigma2_value = 0.0;
    Index_t atom_n_pt = 0;
    Eigen::VectorXd theta_star;
    Eigen::VectorXd const_parameters;
    Eigen::VectorXd lik_parameters;
    Eigen::Vector3d sexpat_gaussian_prior = Eigen::Vector3d::Zero();
    Eigen::Vector3d sexpat_sqrtt_prior = Eigen::Vector3d::Zero();
    EigenMatrix R_matrix_snapshot;
    Eigen::VectorXd R_indices_snapshot;
    Eigen::VectorXd y_train;
    Coord atom_positions;
    FieldMatrixU8 atom_is_frozen;
    FieldMatrixIdx atom_id;
    FieldMatrixi atom_atomic_nrs;
    FieldMatrixIdx atom_type;
    FieldMatrixi atom_pairtype;
    Coord atoms_froz_active_positions;
    FieldMatrixIdx atoms_froz_active_type;
    Coord atoms_froz_inactive_positions;
    FieldMatrixIdx atoms_froz_inactive_type;
    Coord atoms_mov_positions;
    FieldMatrixIdx atoms_mov_type;

    [[nodiscard]] bool matches(const LaplacePosteriorSignature& other) const
    {
        using detail::matrixExactlyEqual;
        return stamp.matches(other.stamp) && mpi_rank == other.mpi_rank &&
               mpi_size == other.mpi_size &&
               theta_includes_likelihood_noise ==
                   other.theta_includes_likelihood_noise &&
               sigma2_value == other.sigma2_value &&
               likelihood_sigma2 == other.likelihood_sigma2 &&
               jitter_sigma2_value == other.jitter_sigma2_value &&
               atom_n_pt == other.atom_n_pt &&
               matrixExactlyEqual(theta_star, other.theta_star) &&
               matrixExactlyEqual(const_parameters, other.const_parameters) &&
               matrixExactlyEqual(lik_parameters, other.lik_parameters) &&
               matrixExactlyEqual(sexpat_gaussian_prior,
                                  other.sexpat_gaussian_prior) &&
               matrixExactlyEqual(sexpat_sqrtt_prior,
                                  other.sexpat_sqrtt_prior) &&
               matrixExactlyEqual(R_matrix_snapshot, other.R_matrix_snapshot) &&
               matrixExactlyEqual(R_indices_snapshot,
                                  other.R_indices_snapshot) &&
               matrixExactlyEqual(y_train, other.y_train) &&
               matrixExactlyEqual(atom_positions, other.atom_positions) &&
               matrixExactlyEqual(atom_is_frozen, other.atom_is_frozen) &&
               matrixExactlyEqual(atom_id, other.atom_id) &&
               matrixExactlyEqual(atom_atomic_nrs, other.atom_atomic_nrs) &&
               matrixExactlyEqual(atom_type, other.atom_type) &&
               matrixExactlyEqual(atom_pairtype, other.atom_pairtype) &&
               matrixExactlyEqual(atoms_froz_active_positions,
                                  other.atoms_froz_active_positions) &&
               matrixExactlyEqual(atoms_froz_active_type,
                                  other.atoms_froz_active_type) &&
               matrixExactlyEqual(atoms_froz_inactive_positions,
                                  other.atoms_froz_inactive_positions) &&
               matrixExactlyEqual(atoms_froz_inactive_type,
                                  other.atoms_froz_inactive_type) &&
               matrixExactlyEqual(atoms_mov_positions,
                                  other.atoms_mov_positions) &&
               matrixExactlyEqual(atoms_mov_type, other.atoms_mov_type);
    }
};

struct GaussianProcessRegression::LaplacePosteriorState {
    LaplacePosteriorSignature signature;
    LaplaceINLA laplace;
    std::vector<LaplacePosteriorFactor> factors;
    bool valid = false;
};

/// Compact description of the actual fitted density. Covariance factors and
/// hyperparameter derivative matrices are built only when information is
/// requested.
struct GaussianProcessRegression::FittedHyperparameterDensity {
    Coord positions;
    Eigen::VectorXd targets;
    Eigen::VectorXd theta;
    Eigen::VectorXd posterior_theta;
    std::vector<Eigen::Index> parameter_group;
    Eigen::Index free_count = 0;
    funcmin::MapObjectiveConfig penalty;
    AtomsConfiguration configuration;
    std::unique_ptr<SexpatCF> kernel;
    double likelihood_sigma2 = 0.0;
    double constant_sigma2 = 0.0;
    double jitter_sigma2 = 0.0;
    double target_scale = 1.0;
    double kappa_max = 0.0;
    bool principled_nugget = false;
    bool learn_likelihood_noise = false;
    GPModelProfile model_profile = GPModelProfile::EXTENDED;
};

struct GaussianProcessRegression::SliceLaplaceState {
    LaplacePosteriorStamp stamp;
    std::vector<Eigen::VectorXd> theta_samples;
    std::vector<Eigen::VectorXd> alpha_samples;
    // Lower-triangular Cholesky factor of K(theta_k) + jitter, cached
    // per accepted sample. Used by the proper law-of-total-variance
    // estimator in calculateVarianceLaplaceSlice.
    std::vector<EigenMatrix> L_samples;
    // Per-sample posterior weights, summing to 1. Empty for the uniform
    // slice arm; populated by the PSIS arm with self-normalised
    // importance weights.
    std::vector<double> sample_weights;
    // Pareto k_hat diagnostic from the PSIS arm (Vehtari 2024).
    double k_hat = 0.0;
    bool psis_reliable = true;
    // Delta-method INLA cache (Rue 2009 sec 3.2). Replaces the LOTV
    // sampling loop with the analytical formula
    //   Var[mu(x*) | y] = Var_MAP(x*) + g(x*)^T H^{-1} g(x*)
    // when delta_method is set.
    bool delta_method = false;
    EigenMatrix hessian_chol_U;
    std::vector<Eigen::VectorXd> dalpha_dtheta;
    int n_target_evals = 0;
    int n_accepted = 0;
    int n_stuck = 0;
    int n_steps = 0;
    bool valid = false;
};

}  // namespace gpr
