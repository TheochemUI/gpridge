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
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../../linalg/linop/CostModel.h"
#include "../../linalg/linop/CovarianceSolver.h"
#include "../../linalg/linop/Operator.h"
#include "../../linalg/linop/Preconditioner.h"
#include "../../linalg/linop/StationaryGram.h"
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
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override
    {
        return static_cast<std::uint64_t>(geometry_.q.size() +
                                          geometry_.grad.size() +
                                          weights_.inverse_square.size()) *
                   sizeof(double) +
               static_cast<std::uint64_t>(geometry_.pairs.size()) *
                   sizeof(pairlocal::Pair);
    }
    /// The tile, its two gathered row blocks and their two images, and the
    /// evaluator's per-pair scratch.
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override
    {
        const auto tile = static_cast<std::uint64_t>(geometry_.dof + 1);
        const auto columns = static_cast<std::uint64_t>(rhs);
        return (tile * tile + 4 * tile * columns) * sizeof(double) +
               evaluatorBytes(geometry_, weights_);
    }
    [[nodiscard]] const pairlocal::Geometry& geometry() const noexcept
    {
        return geometry_;
    }
    [[nodiscard]] const pairlocal::Weights& weights() const noexcept
    {
        return weights_;
    }
    /// TileEvaluator scratch: per-group sums, per-pair coefficients, two
    /// dof vectors and two groups x dof matrices.
    [[nodiscard]] static std::uint64_t evaluatorBytes(
        const pairlocal::Geometry& geometry,
        const pairlocal::Weights& weights) noexcept
    {
        const auto groups =
            static_cast<std::uint64_t>(weights.inverse_square.size());
        const auto dof = static_cast<std::uint64_t>(geometry.dof);
        const auto pairs = static_cast<std::uint64_t>(geometry.q.cols());
        return (groups + pairs + 2 * dof + 2 * groups * dof) * sizeof(double);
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
        const_cov_fun == nullptr || use_correction_ || hutch_num_probes_ > 0 ||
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
    // The explicit operator solver runs on the implicit Gram; this entry is
    // the planned Krylov solve of a Gram the dense path already assembled.
    if (objective_backend_override_ != ObjectiveBackend::Auto) return {};
    const Eigen::Index n = C.rows();
    auto& plan = krylov_objective_.plan;
    if (!(plan.order == n && plan.krylov)) return {};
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
    if (!solver->prepare(y_factor, plan.rank, tolerances, plan.dense_flops,
                         kProbeSeed)) {
        plan.krylov = false;
        return {};
    }
    C = *covariance;
    clearTrainingCholeskyFactor();
    b.resize(0);
    is_decomposed_succesfully = true;
    krylov_objective_.covariance = covariance;
    krylov_objective_.kernel.reset();
    krylov_objective_.solver = solver;
    krylov_objective_.theta = objectiveParameterStamp();
    krylov_objective_.y = y;
    return 0.5 * static_cast<double>(n) * numerics::log(2.0 * M_PI) +
           0.5 * solver->logDeterminant() +
           0.5 * solver->inverseQuadratic(y_factor);
}

std::optional<double>
GaussianProcessRegression::evaluateImplicitTrainingObjective(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y)
{
    if (objective_backend_override_ != ObjectiveBackend::Krylov)
        return std::nullopt;
    const Eigen::Index n = x.rows();
    krylov_objective_.solver.reset();
    krylov_objective_.covariance.reset();
    krylov_objective_.kernel.reset();
    const auto refuse = [&](const char* reason) -> std::optional<double> {
        if (report_level >= 1) {
            std::fprintf(stderr, "operator-unsupported order=%lld reason=%s\n",
                         static_cast<long long>(n), reason);
            std::fflush(stderr);
        }
        operator_refused_ = true;
        return std::numeric_limits<double>::quiet_NaN();
    };
    if (n == 0 || y.size() != n || x_ind.size() != n) return refuse("shape");
    prepareTrainingPermutation(x_ind);
    const auto added = krylovAddedDiagonal(x);
    if (!added) return refuse("kernel");

    // The pair-local tiles are the only matrix-free form of the Sexpat
    // joint Gram. Their geometry is O(configurations x pairs); the cached
    // training geometry, O(configurations^2) per block, is not built.
    const detail::ObservationChannelLayout layout(x_ind);
    if (!layout.valid() || layout.rowsPerChannel() <= 0)
        return refuse("layout");
    const Eigen::Index n_conf = layout.rowsPerChannel();
    const Eigen::Index n_chan = layout.channelCount();
    const Eigen::Index coordinates =
        3 * static_cast<Eigen::Index>(
                sexpat_cov_func->getConfInfo().atoms_mov.type.size());
    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);
    bool channels = coordinates > 0 && x.cols() >= coordinates &&
                    n_chan == coordinates + 1 && n == n_conf * n_chan &&
                    uDdim.size() == coordinates &&
                    layout.repeatsCoordinates(x, coordinates);
    for (Eigen::Index k = 0; channels && k < uDdim.size(); ++k)
        channels = static_cast<Eigen::Index>(uDdim(k)) == k + 1;
    if (!channels) return refuse("channels");
    FieldMatrixd x_loc_0(n_conf, static_cast<Index_t>(x.cols()) + 1);
    x_loc_0.setZero();
    extractCoordinatesByIndex(x, x_ind, 0, x_loc_0);
    pairlocal::Geometry local;
    if (!pairlocal::buildGeometry(sexpat_cov_func->getConfInfo(),
                                  Eigen::MatrixXd(x_loc_0), local,
                                  sexpat_cov_func->farFieldRadius()) ||
        !local.valid || local.n_conf != n_conf || local.dof != coordinates)
        return refuse("geometry");
    x_loc_0.resize(0, 0);
    const auto weights = pairlocal::weightsFromLogParameters(
        sexpat_cov_func->combineParameters(), local.n_pt);
    if (!weights.valid) return refuse("parameters");
    auto gram =
        std::make_shared<PairLocalGramOperator>(std::move(local), weights);
    std::shared_ptr<const linalg::linop::SymmetricOperator> kernel = gram;
    const bool permuted = hasTrainingPermutation();
    if (permuted) {
        std::vector<Eigen::Index> perm;
        perm.reserve(training_permutation_.perm.size());
        for (const auto source: training_permutation_.perm)
            perm.push_back(static_cast<Eigen::Index>(source));
        kernel = std::make_shared<linalg::linop::PermutedOperator>(
            std::move(kernel), std::move(perm));
    }
    Eigen::VectorXd rank_one;
    const double constant =
        const_cov_fun != nullptr ? const_cov_fun->getConstSigma2() : 0.0;
    if (constant != 0.0) {
        if (!(constant > 0.0)) return refuse("constant");
        rank_one = Eigen::VectorXd::Zero(n);
        const double root = std::sqrt(constant);
        for (Eigen::Index i = 0; i < n; ++i) {
            const Eigen::Index original =
                permuted ? static_cast<Eigen::Index>(
                               training_permutation_
                                   .perm[static_cast<std::size_t>(i)])
                         : i;
            if (x_ind(original) == 0.0) rank_one(i) = root;
        }
    }
    Eigen::VectorXd shift = *added;
    const double nugget = kernelNuggetCoefficient(n);
    if (nugget > 0.0) {
        Eigen::VectorXd kernel_diag = kernel->diagonal();
        if (rank_one.size() != 0)
            kernel_diag.array() += rank_one.array().square();
        shift += nugget * kernel_diag;
    }
    auto op = std::make_shared<linalg::linop::ShiftedOperator>(
        kernel, std::move(shift), std::move(rank_one));

    const Eigen::VectorXd y_factor = permuteTrainingVector(y);
    auto solver =
        std::make_shared<linalg::linop::KrylovCovarianceSolver>(op, *added);
    linalg::linop::KrylovTolerances tolerances;
    tolerances.objective = scg_opt_settings.common.tolerance_func;
    tolerances.gradient = std::min(scg_opt_settings.common.tolerance_func,
                                   scg_opt_settings.common.tolerance_sol);
    tolerances.inverse_trace_weight = theta_includes_likelihood_noise_
                                          ? 0.5 * likelihoodNoiseVariance()
                                          : 0.0;
    if (operator_relative_residual_ > 0.0 && y_factor.norm() > 0.0) {
        const double residual = operator_relative_residual_ * y_factor.norm();
        tolerances.objective = residual * residual / added->minCoeff();
    }
    if (!(tolerances.objective > 0.0)) return refuse("tolerance");
    if (permuted) solver->setObservationBlock(n_chan);
    const bool ready =
        solver->prepare(y_factor, krylov_objective_.forced_rank, tolerances,
                        std::numeric_limits<double>::infinity(), kProbeSeed,
                        operator_minimum_probes_);
    const bool reached = ready && solver->estimatorReached();
    if (report_level >= 1) {
        std::fprintf(stderr,
                     "operator-mbcg order=%lld rank=%lld block=%lld "
                     "probes=%lld residual_probes=%lld "
                     "logdet_variance=%.8g tolerance=%.8g precond=%s "
                     "peak_bytes=%llu status=%s\n",
                     static_cast<long long>(n),
                     static_cast<long long>(solver->rank()),
                     static_cast<long long>(permuted ? n_chan : 0),
                     static_cast<long long>(solver->probes()),
                     static_cast<long long>(solver->residualProbes()),
                     solver->estimatorVariance(), solver->estimatorTolerance(),
                     solver->preconditionerKind(),
                     static_cast<unsigned long long>(solver->peakBytes()),
                     reached ? "reached" : "short");
        std::fflush(stderr);
    }
    matrix_free_resident_bytes_ = solver->peakBytes();
    if (!reached && operator_allow_dense_) {
        if (report_level >= 1) {
            std::fprintf(stderr, "operator-dense-fallback order=%lld\n",
                         static_cast<long long>(n));
            std::fflush(stderr);
        }
        operator_refused_ = false;
        return std::nullopt;
    }
    if (!reached) {
        if (report_level >= 1) {
            std::fprintf(stderr, "operator-estimator-short order=%lld\n",
                         static_cast<long long>(n));
            std::fflush(stderr);
        }
        operator_refused_ = true;
        return std::numeric_limits<double>::quiet_NaN();
    }
    operator_refused_ = false;
    solver->setVarianceTolerance(
        std::min(tolerances.objective, tolerances.gradient));
    clearTrainingCholeskyFactor();
    b.resize(0);
    C.resize(0, 0);
    is_decomposed_succesfully = true;
    krylov_objective_.kernel = gram;
    krylov_objective_.solver = solver;
    krylov_objective_.theta = objectiveParameterStamp();
    krylov_objective_.y = y;
    a = solver->weights();
    return 0.5 * static_cast<double>(n) * numerics::log(2.0 * M_PI) +
           0.5 * solver->logDeterminant() +
           0.5 * solver->inverseQuadratic(y_factor);
}

bool GaussianProcessRegression::evaluatePairLocalProbeGradient(
    FieldMatrixd& gdata)
{
    const auto* gram = dynamic_cast<const PairLocalGramOperator*>(
        krylov_objective_.kernel.get());
    const auto& solver = *krylov_objective_.solver;
    if (gram == nullptr) return false;
    const auto& geometry = gram->geometry();
    const auto& weights = gram->weights();
    const Eigen::Index n_conf = geometry.n_conf;
    const Eigen::Index tile = geometry.dof + 1;
    const Eigen::Index n = n_conf * tile;
    const Eigen::MatrixXd& W = solver.probeSolutions();
    const Eigen::MatrixXd& Z = solver.probePreconditioned();
    const Eigen::VectorXd& alpha = solver.weights();
    const Eigen::Index m = W.cols();
    if (solver.order() != n || W.rows() != n || Z.rows() != n ||
        Z.cols() != m || m == 0 || alpha.size() != n)
        return false;
    // Factor row of each channel-major row.
    std::vector<Eigen::Index> row_of(static_cast<std::size_t>(n));
    for (Eigen::Index r = 0; r < n; ++r)
        row_of[static_cast<std::size_t>(r)] = r;
    if (hasTrainingPermutation())
        for (std::size_t i = 0; i < training_permutation_.perm.size(); ++i)
            row_of[static_cast<std::size_t>(training_permutation_.perm[i])] =
                static_cast<Eigen::Index>(i);
    pairlocal::TileEvaluator evaluator(geometry, weights);
    const Eigen::Index parameters = evaluator.parameterCount();
    const double nugget = kernelNuggetCoefficient(n);
    std::vector<linalg::CompensatedSum> trace(
        static_cast<std::size_t>(parameters));
    std::vector<linalg::CompensatedSum> quad(
        static_cast<std::size_t>(parameters));
    Eigen::MatrixXd w_i(tile, m), z_i(tile, m), w_j(tile, m), z_j(tile, m);
    Eigen::MatrixXd weight(tile, tile);
    Eigen::VectorXd alpha_i(tile), alpha_j(tile), part, quad_part;
    Eigen::MatrixXd diag;
    const auto gather = [&](Eigen::Index conf, Eigen::MatrixXd& w,
                            Eigen::MatrixXd& z, Eigen::VectorXd& a_tile) {
        for (Eigen::Index c = 0; c < tile; ++c) {
            const Eigen::Index row =
                row_of[static_cast<std::size_t>(c * n_conf + conf)];
            w.row(c) = W.row(row);
            z.row(c) = Z.row(row);
            a_tile(c) = alpha(row);
        }
    };
    for (Eigen::Index i = 0; i < n_conf; ++i) {
        gather(i, w_i, z_i, alpha_i);
        for (Eigen::Index j = 0; j <= i; ++j) {
            gather(j, w_j, z_j, alpha_j);
            evaluator.prepare(i, j);
            // sum_k w_k^T dK z_k over tile (i, j) and its transpose (j, i).
            weight.noalias() = w_i * z_j.transpose();
            if (i != j) weight.noalias() += z_i * w_j.transpose();
            evaluator.contract(weight.data(), 1, tile, /*lower_only=*/false,
                               part);
            evaluator.quadratic(alpha_i.data(), alpha_j.data(), quad_part);
            const double twice = i == j ? 1.0 : 2.0;
            for (Eigen::Index p = 0; p < parameters; ++p) {
                trace[static_cast<std::size_t>(p)].add(part(p));
                quad[static_cast<std::size_t>(p)].addProduct(twice,
                                                             quad_part(p));
            }
            if (i != j || !(nugget > 0.0)) continue;
            evaluator.diagonals(diag);
            for (Eigen::Index c = 0; c < tile; ++c) {
                const double probe = w_i.row(c).dot(z_i.row(c));
                for (Eigen::Index p = 0; p < parameters; ++p) {
                    const double value = nugget * diag(p, c);
                    trace[static_cast<std::size_t>(p)].addProduct(probe, value);
                    quad[static_cast<std::size_t>(p)].addProduct(
                        alpha_i(c) * value, alpha_i(c));
                }
            }
        }
    }
    const std::uint64_t tile_bytes =
        (static_cast<std::uint64_t>(4 * tile * m + tile * tile + 2 * tile) +
         static_cast<std::uint64_t>((parameters + 1) * tile + 2 * parameters)) *
            sizeof(double) +
        PairLocalGramOperator::evaluatorBytes(geometry, weights) +
        static_cast<std::uint64_t>(n) * sizeof(Eigen::Index) +
        static_cast<std::uint64_t>(2 * parameters) *
            sizeof(linalg::CompensatedSum);
    matrix_free_resident_bytes_ = std::max(matrix_free_resident_bytes_,
                                           solver.residentBytes() + tile_bytes);
    gdata.resize(1, static_cast<Index_t>(parameters));
    const double inv_m = 1.0 / static_cast<double>(m);
    for (Eigen::Index p = 0; p < parameters; ++p)
        gdata.data()[p] =
            0.5 * (trace[static_cast<std::size_t>(p)].value() * inv_m -
                   quad[static_cast<std::size_t>(p)].value());
    return gdata.allFinite();
}

void GaussianProcessRegression::evaluateKrylovGradient(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    Eigen::VectorXd& gradient, const TrainingKernelGeometry* training_geom)
{
    const auto& solver = *krylov_objective_.solver;
    FieldMatrixd gdata;
    FieldMatrixd gprior;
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
    const EigenMatrix no_inverse;
    Eigen::VectorXd alpha;
    if (krylov_objective_.kernel) {
        // Operator path: the tiles are contracted with the probes as they
        // are formed; no derivative block and no unpermuted probe copy. The
        // constant kernel has no derivative block, only its prior.
        FieldMatrixd gprior_constant =
            const_cov_fun->calculateLogPriorGradient();
        gprior_constant *= -1.;
        gpr::field::appendRows(gprior, gprior_constant);
        if (!evaluatePairLocalProbeGradient(gdata)) {
            gradient.setConstant(std::numeric_limits<double>::quiet_NaN());
            return;
        }
        const auto& mask = scg_opt_settings.active_parameters;
        if (mask.size() >= static_cast<std::size_t>(gdata.size()))
            for (Eigen::Index p = 0; p < gdata.size(); ++p)
                if (!mask[static_cast<std::size_t>(p)]) gdata.data()[p] = 0.0;
        FieldMatrixd gprior_cf = sexpat_cov_func->calculateLogPriorGradient();
        gprior_cf *= -1.;
        gpr::field::appendRows(gprior, gprior_cf);
        // tr(K^{-1}) and ||alpha||^2 do not depend on the row order.
        hutch_trace_W_ = &solver.probeSolutions();
        hutch_trace_Z_ = &solver.probePreconditioned();
        alpha = solver.weights();
    } else {
        alpha = unpermuteTrainingVector(solver.weights());
        auto W = std::make_shared<EigenMatrix>(solver.probeSolutions());
        auto Z = std::make_shared<EigenMatrix>(solver.probePreconditioned());
        if (hasTrainingPermutation()) {
            *W = gpr::unpermuteMatrixRows(*W, training_permutation_);
            *Z = gpr::unpermuteMatrixRows(*Z, training_permutation_);
        }
        Eigen::VectorXd uDdim;
        extractUniqueIndices(x_ind, uDdim);
        hutch_trace_W_ = W.get();
        hutch_trace_Z_ = Z.get();
        calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, no_inverse,
                                     *const_cov_fun, gdata, gprior,
                                     /*serial_per_rank=*/false, training_geom);
        calculateGradientWithCovFunc(x, x_ind, uDdim, alpha, no_inverse,
                                     *sexpat_cov_func, gdata, gprior,
                                     /*serial_per_rank=*/false, training_geom);
    }
    FieldMatrixd gprior_lik;
    lik_gaussian->evaluateLogPriorGradient(gprior_lik);
    if (gprior_lik.size() != 0) {
        gprior_lik *= -1.;
        gpr::field::appendRows(gprior, gprior_lik);
    }
    appendLikelihoodNoiseGradient(alpha, no_inverse, L,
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
