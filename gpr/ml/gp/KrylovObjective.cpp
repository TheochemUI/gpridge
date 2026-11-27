// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The hyperparameter objective and gradient through the operator layer's
// Krylov backend. The plan compares operation counts: the dense factor and
// explicit inverse against pivoted-Cholesky preconditioned batched CG with
// stochastic Lanczos quadrature and Hutchinson traces, whose iteration count
// follows from the pivot residual of the last dense factor, the noise floor
// and the tolerance the fit asks of the objective.

#include <cmath>
#include <limits>
#include <memory>

#include "../../linalg/linop/CostModel.h"
#include "../../linalg/linop/CovarianceSolver.h"
#include "../../linalg/linop/Preconditioner.h"
#include "../../numerics/PortableMath.h"
#include "../GaussianProcessRegression.h"
#include "../PermutationUtils.h"
#include "Helpers.h"

namespace gpr {

namespace {

// One probe stream for every evaluation keeps the objective a deterministic
// function of the hyperparameters, as the optimizer's line search assumes.
constexpr std::uint64_t kProbeSeed = 0x9E3779B9u;

}  // namespace

Eigen::VectorXd GaussianProcessRegression::objectiveParameterStamp() const
{
    const Eigen::VectorXd kernel = sexpat_cov_func != nullptr
                                       ? sexpat_cov_func->combineParameters()
                                       : Eigen::VectorXd();
    Eigen::VectorXd stamp(kernel.size() + 3);
    stamp.head(kernel.size()) = kernel;
    stamp(kernel.size()) =
        const_cov_fun != nullptr ? const_cov_fun->getConstSigma2() : 0.0;
    stamp(kernel.size() + 1) =
        lik_gaussian != nullptr ? lik_gaussian->getSigma2() : 0.0;
    stamp(kernel.size() + 2) = jitter_sigma2;
    return stamp;
}

std::optional<Eigen::VectorXd> GaussianProcessRegression::krylovAddedDiagonal(
    const EigenMatrix& x)
{
    if (lik_gaussian == nullptr || sexpat_cov_func == nullptr ||
        const_cov_fun == nullptr || use_correction_ || use_hssvd_backend_ ||
        hutch_num_probes_ > 0 || principled_nugget_ ||
        kernelNuggetCoefficient(x.rows()) != 0.0 ||
        sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel())
        return std::nullopt;
    Eigen::VectorXd added =
        permuteTrainingVector(lik_gaussian->evaluateTrainingVariance(x));
    if (jitter_sigma2 > 0.0) added.array() += jitter_sigma2;
    if (added.size() != x.rows() || !(added.array() > 0.0).all() ||
        !added.allFinite())
        return std::nullopt;
    return added;
}

void GaussianProcessRegression::planObjectiveBackend(const EigenMatrix& x,
                                                     const Eigen::VectorXd& y)
{
    const Eigen::Index n = L.rows();
    if (n == 0 || n != y.size()) return;
    ObjectivePlan plan;
    plan.order = n;
    const Eigen::Index hyperparameters =
        sexpat_cov_func->combineParameters().size() +
        (theta_includes_likelihood_noise_ ? 1 : 0);
    plan.dense_flops = linalg::linop::denseObjectiveFlops(n, hyperparameters);
    plan.krylov_flops = std::numeric_limits<double>::infinity();
    krylov_objective_.plan = plan;
    const auto added = krylovAddedDiagonal(x);
    const double objective_tolerance = scg_opt_settings.common.tolerance_func;
    if (!added || !(objective_tolerance > 0.0)) return;
    linalg::linop::KrylovObjectiveInputs in;
    in.order = n;
    in.hyperparameters = hyperparameters;
    in.matvec_flops = 2.0 * static_cast<double>(n) * static_cast<double>(n);
    in.column_flops = static_cast<double>(n);
    in.noise_floor = added->minCoeff();
    in.relative_tolerance =
        linalg::linop::KrylovCovarianceSolver::residualTolerance(
            objective_tolerance, in.noise_floor) /
        y.norm();
    // The fewest probes from which the variance target can be read; more
    // only raise the Krylov count.
    in.probes = 2;
    in.residual_trace = linalg::linop::schurResidualTraces(L);
    const auto krylov = linalg::linop::planKrylovObjective(in);
    plan.krylov_flops = krylov.flops;
    plan.rank = krylov.rank;
    plan.krylov = krylov.flops < plan.dense_flops;
    krylov_objective_.plan = plan;
}

std::optional<double> GaussianProcessRegression::evaluateKrylovObjective(
    const Eigen::VectorXd& constant_update, const EigenMatrix& x,
    const Eigen::VectorXd& y)
{
    const bool forced = objective_backend_override_ == ObjectiveBackend::Krylov;
    if (objective_backend_override_ == ObjectiveBackend::Dense) return {};
    const Eigen::Index n = C.rows();
    auto& plan = krylov_objective_.plan;
    if (!forced && !(plan.order == n && plan.krylov)) return {};
    if (n == 0 || C.cols() != n || y.size() != n) return {};
    const auto added = krylovAddedDiagonal(x);
    if (!added) return {};

    auto covariance = std::make_shared<EigenMatrix>(C);
    if (constant_update.size() == n)
        covariance->noalias() += constant_update * constant_update.transpose();
    auto op = std::make_shared<linalg::linop::DenseOperator>(*covariance);
    auto solver =
        std::make_shared<linalg::linop::KrylovCovarianceSolver>(op, *added);
    linalg::linop::KrylovTolerances tolerances;
    tolerances.objective = scg_opt_settings.common.tolerance_func;
    tolerances.gradient = std::min(scg_opt_settings.common.tolerance_func,
                                   scg_opt_settings.common.tolerance_sol);
    tolerances.inverse_trace_weight = theta_includes_likelihood_noise_
                                          ? 0.5 * likelihoodNoiseVariance()
                                          : 0.0;
    if (!(tolerances.objective > 0.0)) return {};
    const Eigen::VectorXd y_factor = permuteTrainingVector(y);
    const Eigen::Index rank =
        forced ? krylov_objective_.forced_rank : plan.rank;
    const double budget =
        forced ? std::numeric_limits<double>::infinity() : plan.dense_flops;
    if (!solver->prepare(y_factor, rank, tolerances, budget, kProbeSeed)) {
        if (!forced) plan.krylov = false;
        return {};
    }
    C = *covariance;
    clearTrainingCholeskyFactor();
    b.resize(0);
    is_decomposed_succesfully = true;
    krylov_objective_.covariance = covariance;
    krylov_objective_.solver = solver;
    krylov_objective_.theta = objectiveParameterStamp();
    krylov_objective_.y = y;
    const double quadratic = solver->inverseQuadratic(y_factor);
    recordHyperparameterDataTerm(static_cast<double>(n), quadratic);
    return 0.5 * static_cast<double>(n) * numerics::log(2.0 * M_PI) +
           0.5 * solver->logDeterminant() + 0.5 * quadratic;
}

void GaussianProcessRegression::evaluateKrylovGradient(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    Eigen::VectorXd& gradient, const TrainingKernelGeometry* training_geom)
{
    const auto& solver = *krylov_objective_.solver;
    Eigen::VectorXd alpha = unpermuteTrainingVector(solver.weights());
    if (const double data_term_scale = hyperparameterDataTermScale();
        data_term_scale != 1.0)
        alpha *= std::sqrt(data_term_scale);
    EigenMatrix W = solver.probeSolutions();
    EigenMatrix Z = solver.probePreconditioned();
    if (hasTrainingPermutation()) {
        W = gpr::unpermuteMatrixRows(W, training_permutation_);
        Z = gpr::unpermuteMatrixRows(Z, training_permutation_);
    }
    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);
    FieldMatrixd gdata;
    FieldMatrixd gprior;
    const EigenMatrix no_inverse;
    struct RestoreTrace {
        const EigenMatrix*& weights;
        const EigenMatrix*& probes;
        const EigenMatrix* saved_weights;
        const EigenMatrix* saved_probes;
        ~RestoreTrace()
        {
            weights = saved_weights;
            probes = saved_probes;
        }
    } restore{hutch_trace_W_, hutch_trace_Z_, hutch_trace_W_, hutch_trace_Z_};
    hutch_trace_W_ = &W;
    hutch_trace_Z_ = &Z;
    calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, no_inverse,
                                 *const_cov_fun, gdata, gprior,
                                 /*serial_per_rank=*/false, training_geom);
    calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, no_inverse,
                                 *sexpat_cov_func, gdata, gprior,
                                 /*serial_per_rank=*/false, training_geom);
    FieldMatrixd gprior_lik;
    lik_gaussian->evaluateLogPriorGradient(gprior_lik);
    if (gprior_lik.size() != 0) {
        gprior_lik *= -1.;
        gpr::field::appendRows(gprior, gprior_lik);
    }
    appendLikelihoodNoiseGradient(alpha, no_inverse, no_inverse,
                                  /*use_solve_based_trace=*/false, gdata,
                                  gprior);
    if (gprior.size() != 0) {
        if (gradient.rows() != gprior.size()) gradient.resize(gprior.size());
        gradient =
            Eigen::Map<const Eigen::VectorXd>(gdata.data(), gdata.size()) +
            Eigen::Map<const Eigen::VectorXd>(gprior.data(), gprior.size());
    }
}

}  // namespace gpr
