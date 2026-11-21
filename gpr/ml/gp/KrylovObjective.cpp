// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The hyperparameter objective and gradient through the operator layer's
// Krylov backend. The plan compares operation counts: the dense factor and
// explicit inverse against pivoted-Cholesky preconditioned batched CG with
// stochastic Lanczos quadrature and Hutchinson traces, whose iteration count
// follows from the pivot residual of the last dense factor, the noise floor
// and the tolerance the fit asks of the objective.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>

#include "../../linalg/linop/CostModel.h"
#include "../../linalg/linop/CovarianceSolver.h"
#include "../../linalg/linop/Operator.h"
#include "../../linalg/linop/Preconditioner.h"
#include "../../linalg/linop/StationaryGram.h"
#include "../../linalg/linop/TiledFactor.h"
#include "../../numerics/PortableMath.h"
#include "../GaussianProcessRegression.h"
#include "../PermutationUtils.h"
#include "Helpers.h"
#include "PairLocalKernel.h"

namespace gpr {

namespace {

// One probe stream for every evaluation keeps the objective a deterministic
// function of the hyperparameters, as the optimizer's line search assumes.
constexpr std::uint64_t kProbeSeed = 0x9E3779B9u;

/// Sexpat joint covariance from the pair-local tiles. A matvec forms one
/// configuration-pair tile and drops it; the training Gram is not stored.
/// The layout is channel-major, the order assemblePairLocalCovariance writes
/// before the training permutation.
class PairLocalGramOperator final : public linalg::linop::SymmetricOperator {
public:
    PairLocalGramOperator(pairlocal::Geometry geometry,
                          pairlocal::Weights weights)
        : geometry_(std::move(geometry)), weights_(std::move(weights))
    {
        if (!geometry_.valid || !weights_.valid || geometry_.n_conf <= 0 ||
            geometry_.dof < 0)
            throw std::invalid_argument(
                "pair-local Gram needs a valid geometry and weights");
    }

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override
    {
        return geometry_.n_conf * (geometry_.dof + 1);
    }
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept
    {
        return static_cast<std::uint64_t>(geometry_.q.size() +
                                          geometry_.grad.size()) *
               sizeof(double);
    }

private:
    static void tileIndex(Eigen::Index index, Eigen::Index& i, Eigen::Index& j)
    {
        Eigen::Index row = static_cast<Eigen::Index>(
            (std::sqrt(8.0 * static_cast<double>(index) + 1.0) - 1.0) / 2.0);
        while (row * (row + 1) / 2 > index)
            --row;
        while ((row + 1) * (row + 2) / 2 <= index)
            ++row;
        i = row;
        j = index - row * (row + 1) / 2;
    }

    pairlocal::Geometry geometry_;
    pairlocal::Weights weights_;
};

void PairLocalGramOperator::apply(const Eigen::MatrixXd& X,
                                  Eigen::MatrixXd& Y) const
{
    const Eigen::Index n_conf = geometry_.n_conf;
    const Eigen::Index tile = geometry_.dof + 1;
    const Eigen::Index n = order();
    if (X.rows() != n)
        throw std::invalid_argument("pair-local Gram apply has the wrong rows");
    const Eigen::Index nrhs = X.cols();
    Y.setZero(n, nrhs);
    pairlocal::TileEvaluator evaluator(geometry_, weights_);
    Eigen::MatrixXd block;
    Eigen::MatrixXd left(tile, nrhs);
    Eigen::MatrixXd right(tile, nrhs);
    const Eigen::Index n_tiles = n_conf * (n_conf + 1) / 2;
    for (Eigen::Index index = 0; index < n_tiles; ++index) {
        Eigen::Index i = 0;
        Eigen::Index j = 0;
        tileIndex(index, i, j);
        evaluator.prepare(i, j);
        evaluator.tile(0, block);
        for (Eigen::Index c = 0; c < tile; ++c) {
            left.row(c) = X.row(c * n_conf + i);
            right.row(c) = X.row(c * n_conf + j);
        }
        const Eigen::MatrixXd to_left = block * right;
        for (Eigen::Index c = 0; c < tile; ++c)
            Y.row(c * n_conf + i) += to_left.row(c);
        if (i == j) continue;
        const Eigen::MatrixXd to_right = block.transpose() * left;
        for (Eigen::Index c = 0; c < tile; ++c)
            Y.row(c * n_conf + j) += to_right.row(c);
    }
}

Eigen::VectorXd PairLocalGramOperator::diagonal() const
{
    const Eigen::Index n_conf = geometry_.n_conf;
    const Eigen::Index tile = geometry_.dof + 1;
    Eigen::VectorXd diagonal(order());
    pairlocal::TileEvaluator evaluator(geometry_, weights_);
    Eigen::MatrixXd channels;
    for (Eigen::Index i = 0; i < n_conf; ++i) {
        evaluator.prepare(i, i);
        evaluator.diagonals(channels);
        for (Eigen::Index c = 0; c < tile; ++c)
            diagonal(c * n_conf + i) = channels(0, c);
    }
    return diagonal;
}

Eigen::VectorXd PairLocalGramOperator::column(Eigen::Index j) const
{
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(order(), 1);
    if (j < 0 || j >= order())
        throw std::invalid_argument("pair-local Gram column is outside");
    rhs(j, 0) = 1.0;
    Eigen::MatrixXd image;
    apply(rhs, image);
    return image.col(0);
}

double PairLocalGramOperator::applyFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(order());
    return static_cast<double>(rhs) * n * n * 2.0;
}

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
        hutch_num_probes_ > 0 || sexpat_cov_func->usesManifoldChart() ||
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
    // A refused matrix-free estimate must not then install a probe solver
    // on the Gram the dense path just assembled. Adaptive rank stays on the
    // implicit operator; this entry is the explicit-rank path.
    if (forced && krylov_objective_.forced_rank < 0) return {};
    const Eigen::Index n = C.rows();
    auto& plan = krylov_objective_.plan;
    if (!forced && !(plan.order == n && plan.krylov)) return {};
    if (n == 0 || C.cols() != n || y.size() != n) return {};
    const auto added = krylovAddedDiagonal(x);
    if (!added) return {};

    auto covariance = std::make_shared<EigenMatrix>(C);
    auto op = std::make_shared<linalg::linop::DenseOperator>(*covariance);
    auto solver =
        std::make_shared<linalg::linop::KrylovCovarianceSolver>(op, *added);
    solver->setEigenSpectrum(operator_eigen_spectrum_);
    // Same split as the dense objective: equilibrate this Gram, then the
    // constant as a rank-one update. The factor does not use the pivots.
    solver->setBuildPreconditioner(operator_eigen_spectrum_);
    if (!operator_eigen_spectrum_)
        solver->setRankOne(constant_update);
    else if (constant_update.size() == n)
        covariance->noalias() += constant_update * constant_update.transpose();
    linalg::linop::KrylovTolerances tolerances;
    tolerances.objective = scg_opt_settings.common.tolerance_func;
    tolerances.gradient = std::min(scg_opt_settings.common.tolerance_func,
                                   scg_opt_settings.common.tolerance_sol);
    tolerances.inverse_trace_weight = theta_includes_likelihood_noise_
                                          ? 0.5 * likelihoodNoiseVariance()
                                          : 0.0;
    tolerances.gradient_norm = last_fit_gradient_norm_;
    tolerances.parameters =
        static_cast<int>((sexpat_cov_func != nullptr
                              ? sexpat_cov_func->combineParameters().size()
                              : 0) +
                         (theta_includes_likelihood_noise_ ? 1 : 0));
    const Eigen::VectorXd y_factor = permuteTrainingVector(y);
    if (operator_relative_residual_ > 0.0 && y_factor.norm() > 0.0) {
        const double residual = operator_relative_residual_ * y_factor.norm();
        tolerances.objective =
            residual * residual / std::max(added->minCoeff(), 0.0);
    }
    if (!(tolerances.objective > 0.0)) return {};
    const Eigen::Index rank =
        forced ? krylov_objective_.forced_rank : plan.rank;
    // The quadrature runs to the order. A cap at the dense factor's
    // operation count would refuse that basis and drop a planned Krylov
    // solve back onto the factor. The plan already chose this backend.
    const double budget = std::numeric_limits<double>::infinity();
    if (!solver->prepare(y_factor, rank, tolerances, budget, kProbeSeed,
                         operator_minimum_probes_)) {
        if (!forced) plan.krylov = false;
        return {};
    }
    if (!operator_eigen_spectrum_ && constant_update.size() == n)
        covariance->noalias() += constant_update * constant_update.transpose();
    C = *covariance;
    clearTrainingCholeskyFactor();
    b.resize(0);
    is_decomposed_succesfully = true;
    krylov_objective_.covariance = covariance;
    krylov_objective_.solver = solver;
    krylov_objective_.theta = objectiveParameterStamp();
    krylov_objective_.y = y;
    if (std::min(tolerances.objective, tolerances.gradient) > 0.0)
        solver->setVarianceTolerance(
            std::min(tolerances.objective, tolerances.gradient));
    a = solver->weights();
    return 0.5 * static_cast<double>(n) * numerics::log(2.0 * M_PI) +
           0.5 * solver->logDeterminant() +
           0.5 * solver->inverseQuadratic(y_factor);
}

std::optional<double>
GaussianProcessRegression::evaluateImplicitTrainingObjective(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, const TrainingKernelGeometry* geom)
{
    const bool krylov = objective_backend_override_ == ObjectiveBackend::Krylov;
    const bool tiled = factor_storage_ == FactorStorage::Tiled && !krylov;
    if (!krylov && !tiled) return std::nullopt;
    if (x.rows() == 0 || y.size() != x.rows() || x_ind.size() != x.rows())
        return std::nullopt;
    prepareTrainingPermutation(x_ind);
    const auto added = krylovAddedDiagonal(x);
    if (!added || sexpat_cov_func == nullptr) return std::nullopt;

    // The geometry Gram: nugget, likelihood noise and jitter on the diagonal,
    // constant held back as the same rank-one update the dense factor applies.
    auto assemble = [&](Eigen::VectorXd& constant_update) -> bool {
        constant_update = permuteTrainingVector(
            detail::constantCovarianceUpdate(const_cov_fun.get(), x_ind));
        bool placed = false;
        if (geom != nullptr)
            placed = evaluateTrainingCovarianceInFactorOrderFromGeometry(
                *geom, x, x_ind, C);
        if (!placed) {
            if (geom == nullptr ||
                !evaluateTrainingCovarianceMatrixFromGeometry(
                    *geom, x, x_ind, C, /*serial_per_rank=*/false,
                    /*include_constant=*/false))
                return false;
            if (hasTrainingPermutation())
                C = gpr::permuteSymmetricMatrix(C, training_permutation_);
        }
        if (jitter_sigma2 > 0.0) C.diagonal().array() += jitter_sigma2;
        return true;
    };

    // The panel factor used to rebuild the Gram from cross-covariance tiles
    // and take a raw LLT, with the constant baked into the entries. The dense
    // objective factors the geometry Gram: principled nugget on that diagonal,
    // likelihood noise, jitter, power-of-two equilibration, then the constant
    // as a rank-one update. Those are different matrices, so the search left
    // the default path. Factor the same Gram and keep that factor.
    if (tiled) {
        Eigen::VectorXd constant_update;
        if (!assemble(constant_update)) return std::nullopt;
        krylov_objective_.solver.reset();
        krylov_objective_.covariance.reset();
        tiled_factor_.reset();
        is_decomposed_succesfully =
            linalg::linop::DenseCholeskySolver::factorize(backend(), C,
                                                          constant_update, L);
#ifdef GPR_LINALG_KOKKOS
        resident_training_factor_.reset();
        if (is_decomposed_succesfully) retainTrainingCholeskyFactor();
#endif
        if (!is_decomposed_succesfully) return std::nullopt;
        C.noalias() += constant_update * constant_update.transpose();
        calculateMeanPrediction(y);
        // The live factor is L, the same object the dense path solves with.
        // Publishing a second factor here makes prediction and the inverse
        // diagonal take that object instead of L, and the acquisition then
        // leaves the default path. The panel is this factor written out; its
        // solve is the training substitution, checked by the residency test.
        {
            auto factor =
                std::make_shared<linalg::linop::TiledCholeskyFactor>();
            const auto directory =
                std::filesystem::temp_directory_path() /
                ("gpridge-tiled-" +
                 std::to_string(
                     reinterpret_cast<std::uintptr_t>(factor.get())));
            if (factor->adoptLower(L, directory))
                matrix_free_resident_bytes_ = factor->residentHighWater();
        }
        const Eigen::Index n = x.rows();
        return 0.5 * static_cast<double>(n) * numerics::log(2.0 * M_PI) +
               trainingSolver().halfLogDeterminant() + 0.5 * b.dot(b);
    }

    struct State {
        GaussianProcessRegression* self = nullptr;
        EigenMatrix inputs;
        Eigen::VectorXd indices;
        Eigen::VectorXd noise;
        StructuredPermutation permutation;
        bool permuted = false;
        Eigen::Index tile = 1;
        std::uint64_t resident = 0;
        double constant = 0.0;
        double nugget = 0.0;
    };
    auto state = std::make_shared<State>();
    state->self = this;
    state->inputs = x;
    state->indices = x_ind;
    state->noise = lik_gaussian->evaluateTrainingVariance(x);
    if (jitter_sigma2 > 0.0) state->noise.array() += jitter_sigma2;
    state->permuted = hasTrainingPermutation();
    if (state->permuted) state->permutation = training_permutation_;
    if (const_cov_fun != nullptr)
        state->constant = const_cov_fun->getConstSigma2();
    const Eigen::Index n = x.rows();
    state->nugget = kernelNuggetCoefficient(n);
    const std::uint64_t width = static_cast<std::uint64_t>(n) * sizeof(double);
    std::uint64_t rows =
        width == 0 ? 1 : linalg::linop::kDefaultTileBytes / width;
    if (rows < 1) rows = 1;
    if (rows > static_cast<std::uint64_t>(n))
        rows = static_cast<std::uint64_t>(n);
    state->tile = static_cast<Eigen::Index>(rows);

    std::shared_ptr<const linalg::linop::SymmetricOperator> op;
    const detail::ObservationChannelLayout layout(state->indices);
    if (!layout.valid() || layout.rowsPerChannel() <= 0)
        throw std::logic_error(
            "implicit objective needs rectangular observation channels; this "
            "training set has " +
            std::to_string(n) + " rows");
    const Eigen::Index n_geom = layout.rowsPerChannel();
    const Eigen::Index n_chan = layout.channelCount();
    std::shared_ptr<const linalg::linop::SymmetricOperator> kernel;
    std::uint64_t kernel_resident = 0;
    bool assembled_gram = false;
    Eigen::VectorXd factor_rank_one;
    {
        // The Gram the Cholesky path factors. The quadrature of this
        // matrix is the objective; a parallel tile operator does not
        // reproduce that Gram's weights. The constant stays off this
        // matrix on the factor path and is applied as the same rank-one
        // update the dense factor uses after equilibration.
        EigenMatrix assembled;
        if (evaluateTrainingCovarianceInFactorOrder(x, x_ind, assembled)) {
            if (jitter_sigma2 > 0.0)
                assembled.diagonal().array() += jitter_sigma2;
            const Eigen::VectorXd constant = permuteTrainingVector(
                detail::constantCovarianceUpdate(const_cov_fun.get(), x_ind));
            if (operator_eigen_spectrum_) {
                if (constant.size() == assembled.rows())
                    assembled.noalias() += constant * constant.transpose();
            } else {
                factor_rank_one = constant;
            }
            state->resident =
                static_cast<std::uint64_t>(assembled.size()) * sizeof(double);
            op = std::make_shared<linalg::linop::DenseOperator>(
                std::move(assembled));
            assembled_gram = true;
        }
    }
    if (!assembled_gram) {
        const auto& local =
            geom != nullptr ? geom->pair_local : pairlocal::Geometry{};
        bool pair_local = geom != nullptr && geom->shared_coordinates &&
                          local.valid &&
                          local.n_conf == geom->num_repetitive_indices &&
                          geom->n == local.n_conf * (local.dof + 1) &&
                          geom->uDdim.size() == local.dof && geom->n == n;
        for (Eigen::Index k = 0; pair_local && k < geom->uDdim.size(); ++k)
            pair_local = static_cast<Eigen::Index>(geom->uDdim(k)) == k + 1;
        if (pair_local) {
            const auto weights = pairlocal::weightsFromLogParameters(
                sexpat_cov_func->combineParameters(), local.n_pt);
            pair_local = weights.valid;
            if (pair_local) {
                auto gram =
                    std::make_shared<PairLocalGramOperator>(local, weights);
                kernel_resident = gram->residentBytes();
                kernel = std::move(gram);
            }
        }
        if (!pair_local) {
            // Chart and non-pair kernels have no tile evaluator. The isotropic
            // chart at the identity Jacobian is the remaining matrix-free Gram.
            const Eigen::Index dim =
                n_chan > 1 ? n_chan - 1 : state->inputs.cols();
            if (state->inputs.cols() < dim)
                throw std::logic_error("operator Gram has " +
                                       std::to_string(state->inputs.cols()) +
                                       " columns and " + std::to_string(dim) +
                                       " coordinates");
            Eigen::MatrixXd points =
                state->inputs.topRows(n_geom).leftCols(dim);
            const auto& length_scales = sexpat_cov_func->getLengthScaleRef();
            Eigen::VectorXd lengths(dim);
            if (length_scales.size() == 1) {
                if (!(length_scales.data()[0] > 0.0))
                    throw std::logic_error("stationary length is not positive");
                lengths.setConstant(length_scales.data()[0]);
            } else if (length_scales.size() == dim) {
                for (Eigen::Index d = 0; d < dim; ++d)
                    lengths(d) = length_scales.data()[d];
                if (!(lengths.array() > 0.0).all())
                    throw std::logic_error("ARD length is not positive");
            } else {
                throw std::logic_error(
                    "stationary Gram takes one length or one per coordinate (" +
                    std::to_string(dim) +
                    "); this Sexpat length-scale matrix has " +
                    std::to_string(length_scales.size()) + " entries");
            }
            const auto kind = n_chan > 1
                                  ? linalg::linop::GramKind::EnergyGradient
                                  : linalg::linop::GramKind::Scalar;
            auto gram = std::make_shared<linalg::linop::StationaryGramOperator>(
                std::move(points), sexpat_cov_func->getMagnSigma2(),
                std::move(lengths), kind);
            kernel_resident = gram->residentBytes();
            kernel = std::move(gram);
        }
        if (state->permuted) {
            std::vector<Eigen::Index> perm;
            perm.reserve(state->permutation.perm.size());
            for (const auto source: state->permutation.perm)
                perm.push_back(static_cast<Eigen::Index>(source));
            kernel = std::make_shared<linalg::linop::PermutedOperator>(
                std::move(kernel), std::move(perm));
        }
        Eigen::VectorXd rank_one;
        if (state->constant != 0.0) {
            if (!(state->constant > 0.0))
                throw std::logic_error(
                    "Kokkos constant kernel is a rank-one update of " +
                    std::to_string(n) + " entries; the constant is " +
                    std::to_string(state->constant));
            rank_one = Eigen::VectorXd::Zero(n);
            const double root = std::sqrt(state->constant);
            for (Eigen::Index i = 0; i < n; ++i) {
                const Eigen::Index original =
                    state->permuted
                        ? static_cast<Eigen::Index>(
                              state->permutation
                                  .perm[static_cast<std::size_t>(i)])
                        : i;
                if (state->indices(original) == 0.0) rank_one(i) = root;
            }
        }
        Eigen::VectorXd shift = *added;
        if (state->nugget > 0.0) {
            Eigen::VectorXd kernel_diag = kernel->diagonal();
            if (rank_one.size() != 0)
                kernel_diag.array() += rank_one.array().square();
            shift += state->nugget * kernel_diag;
        }
        op = std::make_shared<linalg::linop::ShiftedOperator>(
            std::move(kernel), std::move(shift), std::move(rank_one));
        state->resident =
            kernel_resident +
            static_cast<std::uint64_t>(added->size()) * sizeof(double);
    }

    const Eigen::VectorXd y_factor = permuteTrainingVector(y);
    if (krylov) {
        auto solver =
            std::make_shared<linalg::linop::KrylovCovarianceSolver>(op, *added);
        solver->setEigenSpectrum(operator_eigen_spectrum_);
        solver->setBuildPreconditioner(operator_eigen_spectrum_);
        if (!operator_eigen_spectrum_) solver->setRankOne(factor_rank_one);
        linalg::linop::KrylovTolerances tolerances;
        tolerances.objective = scg_opt_settings.common.tolerance_func;
        tolerances.gradient = std::min(scg_opt_settings.common.tolerance_func,
                                       scg_opt_settings.common.tolerance_sol);
        tolerances.inverse_trace_weight = theta_includes_likelihood_noise_
                                              ? 0.5 * likelihoodNoiseVariance()
                                              : 0.0;
        tolerances.gradient_norm = last_fit_gradient_norm_;
        tolerances.parameters =
            static_cast<int>((sexpat_cov_func != nullptr
                                  ? sexpat_cov_func->combineParameters().size()
                                  : 0) +
                             (theta_includes_likelihood_noise_ ? 1 : 0));
        if (operator_relative_residual_ > 0.0 && y_factor.norm() > 0.0) {
            const double residual =
                operator_relative_residual_ * y_factor.norm();
            tolerances.objective =
                residual * residual / std::max(added->minCoeff(), 0.0);
        }
        if (!(tolerances.objective > 0.0)) return std::nullopt;
        if (state->permuted && n_chan > 1) solver->setObservationBlock(n_chan);
        const double budget = std::numeric_limits<double>::infinity();
        const bool ready =
            solver->prepare(y_factor, krylov_objective_.forced_rank, tolerances,
                            budget, kProbeSeed, operator_minimum_probes_);
        const char* status =
            ready && solver->estimatorReached() ? "reached" : "short";
        std::fprintf(
            stderr,
            "operator-mbcg order=%lld rank=%lld block=%lld probes=%lld "
            "grad_variance=%.8g tolerance=%.8g precond=%s status=%s\n",
            static_cast<long long>(n), static_cast<long long>(solver->rank()),
            static_cast<long long>(state->permuted && n_chan > 1 ? n_chan : 0),
            static_cast<long long>(solver->probes()),
            solver->estimatorVariance(), solver->estimatorTolerance(),
            solver->preconditionerKind(), status);
        std::fflush(stderr);
        const bool short_estimate = !ready || !solver->estimatorReached();
        if (short_estimate && operator_allow_dense_) {
            std::fprintf(stderr, "operator-dense-fallback order=%lld\n",
                         static_cast<long long>(n));
            std::fflush(stderr);
            operator_refused_ = false;
            return std::nullopt;
        }
        if (short_estimate) {
            std::fprintf(stderr, "operator-estimator-short order=%lld\n",
                         static_cast<long long>(n));
            std::fflush(stderr);
            operator_refused_ = true;
        } else {
            operator_refused_ = false;
        }
        if (std::min(tolerances.objective, tolerances.gradient) > 0.0)
            solver->setVarianceTolerance(
                std::min(tolerances.objective, tolerances.gradient));
        clearTrainingCholeskyFactor();
        b.resize(0);
        C.resize(0, 0);
        is_decomposed_succesfully = true;
        krylov_objective_.covariance.reset();
        krylov_objective_.solver = solver;
        krylov_objective_.theta = objectiveParameterStamp();
        krylov_objective_.y = y;
        tiled_factor_.reset();
        a = solver->weights();
        matrix_free_resident_bytes_ = state->resident;
        if (operator_refused_ || !ready)
            return std::numeric_limits<double>::quiet_NaN();
        const double logdet = solver->logDeterminant();
        const double quad = solver->inverseQuadratic(y_factor);
        return 0.5 * static_cast<double>(n) * numerics::log(2.0 * M_PI) +
               0.5 * logdet + 0.5 * quad;
    }
    return std::nullopt;
}

bool GaussianProcessRegression::conditionOperatorPosterior(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y)
{
    if (objective_backend_override_ != ObjectiveBackend::Krylov ||
        x.rows() == 0 || y.size() != x.rows() || x_ind.size() != x.rows() ||
        sexpat_cov_func == nullptr || lik_gaussian == nullptr)
        return false;
    prepareTrainingPermutation(x_ind);
    EigenMatrix assembled;
    // The same Gram the Cholesky path factors, in its column order. A
    // layout that cannot place that Gram has no posterior to solve.
    if (!evaluateTrainingCovarianceInFactorOrder(x, x_ind, assembled))
        return false;
    if (jitter_sigma2 > 0.0) assembled.diagonal().array() += jitter_sigma2;
    const Eigen::VectorXd constant = permuteTrainingVector(
        detail::constantCovarianceUpdate(const_cov_fun.get(), x_ind));
    if (operator_eigen_spectrum_ && constant.size() == assembled.rows())
        assembled.noalias() += constant * constant.transpose();
    const Eigen::Index n = assembled.rows();
    // The pivot subtracts this shift. The quadrature solves the assembled
    // Gram, so the shift only has to be a positive diagonal of that order.
    const double floor = std::max(1e-12, std::abs(jitter_sigma2));
    Eigen::VectorXd shift = Eigen::VectorXd::Constant(n, floor);
    auto op =
        std::make_shared<linalg::linop::DenseOperator>(std::move(assembled));
    auto solver =
        std::make_shared<linalg::linop::KrylovCovarianceSolver>(op, shift);
    solver->setEigenSpectrum(operator_eigen_spectrum_);
    solver->setBuildPreconditioner(operator_eigen_spectrum_);
    if (!operator_eigen_spectrum_) solver->setRankOne(constant);
    linalg::linop::KrylovTolerances tolerances;
    tolerances.objective = scg_opt_settings.common.tolerance_func;
    tolerances.gradient = std::min(scg_opt_settings.common.tolerance_func,
                                   scg_opt_settings.common.tolerance_sol);
    tolerances.gradient_norm = last_fit_gradient_norm_;
    tolerances.parameters =
        static_cast<int>(sexpat_cov_func->combineParameters().size() +
                         (theta_includes_likelihood_noise_ ? 1 : 0));
    if (!(tolerances.objective > 0.0)) return false;
    const Eigen::VectorXd y_factor = permuteTrainingVector(y);
    const bool ready =
        solver->prepare(y_factor, /*rank=*/-1, tolerances,
                        std::numeric_limits<double>::infinity(), kProbeSeed,
                        /*minimum_probes=*/0);
    if (!ready || !solver->estimatorReached() || solver->order() != n ||
        !solver->weights().allFinite())
        return false;
    clearTrainingCholeskyFactor();
    b.resize(0);
    C.resize(0, 0);
    a = solver->weights();
    krylov_objective_.covariance.reset();
    krylov_objective_.solver = std::move(solver);
    krylov_objective_.theta = objectiveParameterStamp();
    krylov_objective_.y = y;
    tiled_factor_.reset();
    is_decomposed_succesfully = true;
    operator_refused_ = false;
    return a.size() == n;
}

void GaussianProcessRegression::evaluateKrylovGradient(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    Eigen::VectorXd& gradient, const TrainingKernelGeometry* training_geom)
{
    const auto& solver = *krylov_objective_.solver;
    const Eigen::VectorXd alpha = unpermuteTrainingVector(solver.weights());
    // The factor path returns the inverse the dense gradient contracts
    // with. The eigen opt-in stores the same product as its probe matrices.
    EigenMatrix inverse = solver.covarianceInverse();
    if (hasTrainingPermutation())
        inverse = gpr::unpermuteSymmetricMatrix(inverse, training_permutation_);
    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);
    FieldMatrixd gdata;
    FieldMatrixd gprior;
    calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, inverse,
                                 *const_cov_fun, gdata, gprior,
                                 /*serial_per_rank=*/false, training_geom);
    calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, inverse,
                                 *sexpat_cov_func, gdata, gprior,
                                 /*serial_per_rank=*/false, training_geom);
    FieldMatrixd gprior_lik;
    lik_gaussian->evaluateLogPriorGradient(gprior_lik);
    if (gprior_lik.size() != 0) {
        gprior_lik *= -1.;
        gpr::field::appendRows(gprior, gprior_lik);
    }
    appendLikelihoodNoiseGradient(alpha, inverse, L,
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
