// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "PosteriorDerivatives.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../auxiliary/AdditionalFunctionality.h"
#include "../linalg/ExactSchur.h"
#include "../optimization/PhysicalCurvatureBasis.h"
#include "../optimization/StencilIndex.h"

namespace gpr::posterior {
namespace {

DerivativeReport refuse(DerivativeStatus status, std::string message)
{
    DerivativeReport report;
    report.status = status;
    report.message = std::move(message);
    return report;
}

std::string negativeMessage(const char* what, double value, int point)
{
    return std::string(what) + " " + std::to_string(value) + " at point " +
           std::to_string(point) +
           " is negative beyond round-off of its prior scale";
}

/// Background-kernel prior variance of every channel at each row of
/// `positions`, in physical units and the joint channel order: every energy,
/// then gradient column c of every row.
Eigen::VectorXd priorMarginals(GaussianProcessRegression& gp,
                               const Eigen::MatrixXd& positions)
{
    const Eigen::Index n = positions.rows();
    const Eigen::Index channels = positions.cols() + 1;
    Eigen::VectorXd out(n * channels);
    const double scale = gp.outputScale();
    const double scale2 = scale * scale;
    aux::AuxiliaryFunctionality aux_func;
    for (Eigen::Index p = 0; p < n; ++p) {
        const Coord row = positions.row(p);
        EigenMatrix rows;
        Eigen::VectorXd indices;
        aux_func.assembleMatrixOfRepetitiveCoordinates(row, rows, indices);
        EigenMatrix prior;
        gp.evaluateCovarianceMatrix(rows, rows, indices, indices, prior,
                                    /*serial_per_rank=*/true);
        for (Eigen::Index c = 0; c < channels; ++c)
            out(c * n + p) = prior(c, c) * scale2;
    }
    return out;
}

bool knownUnits(const DerivativeOptions& options)
{
    const int energy = static_cast<int>(options.energy_unit);
    const int length = static_cast<int>(options.length_unit);
    return energy >= 0 && energy <= 4 && length >= 0 && length <= 3;
}

double varianceStep(const DerivativeOptions& options)
{
    return options.variance_step > 0.0 ? options.variance_step
                                       : defaultVarianceStep();
}

/// Shape, training and support checks every primitive shares. On success
/// the report carries the units and the largest posterior energy std.
DerivativeReport admit(GaussianProcessRegression& gp,
                       const Eigen::MatrixXd& points,
                       const DerivativeOptions& options)
{
    if (!knownUnits(options))
        return refuse(DerivativeStatus::InvalidArgument, "unknown unit tag");
    if (!std::isfinite(options.max_energy_std) ||
        !std::isfinite(options.variance_step))
        return refuse(DerivativeStatus::InvalidArgument,
                      "non-finite option value");
    // A discarded factor clears the decomposed flag and leaves the fitted
    // rows in place. The variance read below rebuilds through
    // reconcilePredictiveFactorWithHyperparameters. An empty training set
    // has nothing to rebuild.
    if (gp.fittedObservations().R.rows() == 0)
        return refuse(DerivativeStatus::NotTrained, "model not trained");
    const Eigen::Index dof = gp.fittedObservations().R.cols();
    if (points.rows() == 0 || points.cols() != dof || !points.allFinite())
        return refuse(DerivativeStatus::InvalidArgument,
                      "points must be finite rows of the training dimension");
    if (options.project_rigid && dof % 3 != 0)
        return refuse(DerivativeStatus::InvalidArgument,
                      "rigid projection needs 3N coordinates");
    DerivativeReport report;
    report.energy_unit = options.energy_unit;
    report.length_unit = options.length_unit;
    report.n_points = static_cast<int>(points.rows());
    report.projected = options.project_rigid;
    for (Eigen::Index b = 0; b < points.rows(); ++b) {
        Observation query;
        query.R = points.row(b);
        try {
            gp.calculateVarianceDispatched(query);
        } catch (const linalg::StableVarianceError& e) {
            return refuse(DerivativeStatus::Unsupported, e.what());
        }
        if (query.E.size() < 1 || !std::isfinite(query.E(0, 0)))
            return refuse(DerivativeStatus::Unsupported,
                          "posterior energy variance is not finite");
        const double raw = query.E(0, 0);
        const auto variance =
            raw < 0.0
                ? roundoffVariance(raw, priorMarginals(gp, points.row(b))(0))
                : std::optional<double>(raw);
        if (!variance)
            return refuse(DerivativeStatus::Unsupported,
                          negativeMessage("posterior energy variance", raw,
                                          static_cast<int>(b)));
        const double std_dev = std::sqrt(*variance);
        if (report.max_energy_std_point < 0 ||
            std_dev > report.max_energy_std) {
            report.max_energy_std = std_dev;
            report.max_energy_std_point = static_cast<int>(b);
        }
    }
    if (options.max_energy_std > 0.0 &&
        report.max_energy_std > options.max_energy_std) {
        report.status = DerivativeStatus::OutOfSupport;
        report.message = "posterior energy standard deviation " +
                         std::to_string(report.max_energy_std) + " at point " +
                         std::to_string(report.max_energy_std_point) +
                         " exceeds max_energy_std " +
                         std::to_string(options.max_energy_std);
    }
    return report;
}

/// Hessian action at one point. Columns of `directions` in, columns out.
bool applyAt(GaussianProcessRegression::MeanHessianAction& action,
             const Eigen::MatrixXd& directions, Eigen::MatrixXd& out)
{
    out.resize(directions.rows(), directions.cols());
    Eigen::VectorXd product;
    for (Eigen::Index j = 0; j < directions.cols(); ++j) {
        if (!action(directions.col(j), product) ||
            product.size() != directions.rows() || !product.allFinite())
            return false;
        out.col(j) = product;
    }
    return true;
}

GaussianProcessRegression::MeanHessianAction prepare(
    GaussianProcessRegression& gp, const Eigen::MatrixXd& points,
    Eigen::Index b)
{
    Coord R = points.row(b);
    return gp.prepareAnalyticMeanHessian(R);
}

constexpr Eigen::Index kMaxStencilJointDim = 32768;

/// A long double result as a double, or a range_error when the double
/// overflows, is NaN, or flushes a nonzero value below the normal range.
double representable(long double value, const char* what)
{
    const double out = static_cast<double>(value);
    if (!std::isfinite(out))
        throw std::range_error(std::string(what) +
                               " is not finite in double precision");
    if (value != 0.0L && std::abs(out) < std::numeric_limits<double>::min())
        throw std::range_error(std::string(what) +
                               " underflows the normal double range");
    return out;
}

using LongMatrix = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;

/// Stencil functionals sum_c L(r, c) dG_c along each right vector: row
/// i * kr + j of `weights` over the joint channels at `positions`.
struct Stencil {
    EigenMatrix positions;
    LongMatrix weights;
};

/// Rows of `left` are the v_i. Positions are x +/- h w_j.
Stencil stencilFunctionals(const Eigen::VectorXd& x,
                           const Eigen::MatrixXd& left,
                           const Eigen::MatrixXd& right, double step)
{
    const Eigen::Index dof = x.size();
    const Eigen::Index kl = left.rows();
    const Eigen::Index kr = right.rows();
    const Eigen::Index n = 2 * kr;
    if (n > kMaxStencilJointDim / (dof + 1))
        throw std::length_error(
            "Hessian stencil covariance dimension exceeds memory guard");
    EigenMatrix positions(n, dof);
    Eigen::VectorXd norms(kr);
    Eigen::VectorXd signs = Eigen::VectorXd::Ones(kr);
    for (Eigen::Index j = 0; j < kr; ++j) {
        const Eigen::Matrix<long double, 1, Eigen::Dynamic> row =
            right.row(j).cast<long double>();
        const long double norm = row.norm();
        norms(j) = static_cast<double>(norm);
        Eigen::RowVectorXd unit = Eigen::RowVectorXd::Zero(dof);
        if (norm > 0.0L) {
            Eigen::Index pivot = 0;
            row.cwiseAbs().maxCoeff(&pivot);
            if (row(pivot) < 0.0L) signs(j) = -1.0;
            unit = (static_cast<long double>(signs(j)) * (row / norm))
                       .cast<double>();
        }
        positions.row(2 * j) = x.transpose() + step * unit;
        positions.row(2 * j + 1) = x.transpose() - step * unit;
    }
    // Channel order: every energy, then gradient column c of every point.
    // Formed in long double: norm(v) * norm(w) can leave the double range even
    // when the covariance itself does not.
    LongMatrix w = LongMatrix::Zero(kl * kr, n * (dof + 1));
    for (Eigen::Index i = 0; i < kl; ++i)
        for (Eigen::Index j = 0; j < kr; ++j) {
            const long double scale = static_cast<long double>(signs(j)) *
                                      static_cast<long double>(norms(j)) /
                                      (2.0L * step);
            for (Eigen::Index c = 0; c < dof; ++c) {
                const Eigen::Index base = n + c * n;
                const long double term =
                    scale * static_cast<long double>(left(i, c));
                w(i * kr + j, base + 2 * j) += term;
                w(i * kr + j, base + 2 * j + 1) -= term;
            }
        }
    return {std::move(positions), std::move(w)};
}

/// sum_c abs(w(r, c)) sqrt(K_cc) over the prior marginals for each functional
/// r: the square root of its prior scale in kNegativeVarianceTolerance.
Eigen::Matrix<long double, Eigen::Dynamic, 1> stencilPriorRoots(
    GaussianProcessRegression& gp, const Stencil& stencil)
{
    const Eigen::VectorXd marginals = priorMarginals(gp, stencil.positions);
    Eigen::Matrix<long double, Eigen::Dynamic, 1> roots(marginals.size());
    for (Eigen::Index c = 0; c < marginals.size(); ++c)
        roots(c) =
            std::sqrt(static_cast<long double>(std::max(marginals(c), 0.0)));
    return stencil.weights.cwiseAbs() * roots;
}

double stencilPriorScale(GaussianProcessRegression& gp, const Stencil& stencil,
                         Eigen::Index r)
{
    const long double root = stencilPriorRoots(gp, stencil)(r);
    return static_cast<double>(root * root);
}

Eigen::MatrixXd stencilCovariance(GaussianProcessRegression& gp,
                                  const Stencil& stencil)
{
    const Eigen::Index joint_dim = stencil.weights.cols();
    EigenMatrix joint;
    gp.calculateObservationPosteriorCovariance(stencil.positions, joint);
    if (joint.rows() != joint_dim || joint.cols() != joint_dim)
        throw std::runtime_error("posterior covariance has the wrong shape");
    const LongMatrix& w = stencil.weights;
    // w J w^T. A blocked product folds sibling rows into one panel. Scalar
    // Eigen's summation order replaces packet order, so that panel sum
    // depends on how many rows share it and a one-row stencil no longer
    // matches the same row inside a taller product. One matrix-vector
    // product per row has a single summation tree: the entry follows that
    // row alone, and negating the row negates the entry.
    const LongMatrix joint_ld = joint.cast<long double>();
    const Eigen::Index rows = w.rows();
    LongMatrix product(rows, rows);
    for (Eigen::Index col = 0; col < rows; ++col) {
        const Eigen::Matrix<long double, Eigen::Dynamic, 1> weighted =
            joint_ld * w.row(col).transpose();
        for (Eigen::Index row = 0; row < rows; ++row)
            product(row, col) = w.row(row).dot(weighted);
    }
    Eigen::MatrixXd covariance(product.rows(), product.cols());
    for (Eigen::Index i = 0; i < product.rows(); ++i)
        for (Eigen::Index j = 0; j < product.cols(); ++j)
            covariance(i, j) =
                representable(product(i, j), "Hessian stencil covariance");
    return 0.5 * (covariance + covariance.transpose());
}

/// Restores the posterior to the training rows when conditionFixed leaves
/// early, whether by a refusal or by an exception.
class TrainingRollback {
public:
    TrainingRollback(GaussianProcessRegression& gp, const Observation& training)
        : gp_(gp), training_(training)
    {
    }
    TrainingRollback(const TrainingRollback&) = delete;
    TrainingRollback& operator=(const TrainingRollback&) = delete;
    ~TrainingRollback()
    {
        if (!armed_) return;
        try {
            gp_.updateModelWithFullData(training_);
        } catch (...) {
        }
    }
    void release() noexcept
    {
        armed_ = false;
    }

private:
    GaussianProcessRegression& gp_;
    const Observation& training_;
    bool armed_ = true;
};

}  // namespace

std::optional<double> roundoffVariance(double variance,
                                       double prior_scale) noexcept
{
    if (!std::isfinite(variance)) return std::nullopt;
    if (variance >= 0.0) return variance;
    if (std::isfinite(prior_scale) && prior_scale > 0.0 &&
        -variance <= kNegativeVarianceTolerance * prior_scale)
        return 0.0;
    return std::nullopt;
}

Eigen::MatrixXd rigidGenerators(const Eigen::VectorXd& positions)
{
    const Eigen::Index dof = positions.size();
    if (dof == 0 || dof % 3 != 0) return Eigen::MatrixXd::Zero(dof, 6);
    const Eigen::Index atoms = dof / 3;
    Eigen::MatrixXd generators = optim::massWeightedRigidMotions(
        positions, Eigen::VectorXd::Ones(atoms));
    generators.rightCols<3>() = -generators.rightCols<3>();
    const double tiny = 64.0 * std::numeric_limits<double>::epsilon() *
                        std::max(generators.rightCols<3>().norm(), 1.0) *
                        std::sqrt(static_cast<double>(atoms));
    for (Eigen::Index k = 0; k < 6; ++k) {
        const double norm = generators.col(k).norm();
        if (norm > tiny)
            generators.col(k) /= norm;
        else
            generators.col(k).setZero();
    }
    return generators;
}

Eigen::MatrixXd rigidProjector(const Eigen::VectorXd& positions,
                               const AtomsConfiguration& config)
{
    const Eigen::Index dof = positions.size();
    if (dof == 0 || dof % 3 != 0) return Eigen::MatrixXd::Identity(dof, dof);
    Coord coord(1, dof);
    coord.row(0) = positions.transpose();
    const Eigen::MatrixXd basis =
        optim::physicalCurvatureBasis(coord, config, /*exclude_rotations=*/true,
                                      optim::RigidMotionMetric::Cartesian);
    if (basis.cols() == 0) return Eigen::MatrixXd::Zero(dof, dof);
    if (basis.cols() == dof) return Eigen::MatrixXd::Identity(dof, dof);
    return basis * basis.transpose();
}

Eigen::MatrixXd rigidProjector(const Eigen::VectorXd& positions)
{
    return rigidProjector(positions, AtomsConfiguration{});
}

DerivativeReport meanHessians(GaussianProcessRegression& gp,
                              const Eigen::MatrixXd& points,
                              const DerivativeOptions& options,
                              std::vector<Eigen::MatrixXd>& hessians,
                              Eigen::MatrixXd* residuals)
{
    DerivativeReport report = admit(gp, points, options);
    if (!report.ok()) return report;
    if (residuals != nullptr && points.cols() % 3 != 0)
        return refuse(DerivativeStatus::InvalidArgument,
                      "rigid residuals need 3N coordinates");
    const Eigen::Index dof = points.cols();
    std::vector<Eigen::MatrixXd> out(static_cast<std::size_t>(points.rows()));
    Eigen::MatrixXd residual_rows;
    if (residuals != nullptr) residual_rows.resize(points.rows(), 6);
    const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(dof, dof);
    for (Eigen::Index b = 0; b < points.rows(); ++b) {
        auto action = prepare(gp, points, b);
        Eigen::MatrixXd columns;
        if (!action || !applyAt(action, identity, columns))
            return refuse(DerivativeStatus::Unsupported,
                          "no analytic mean Hessian for this model");
        Eigen::MatrixXd hessian = 0.5 * (columns + columns.transpose());
        if (residuals != nullptr) {
            const Eigen::MatrixXd generators =
                rigidGenerators(points.row(b).transpose());
            for (Eigen::Index k = 0; k < 6; ++k) {
                const double value = generators.col(k).squaredNorm() > 0.0
                                         ? (hessian * generators.col(k)).norm()
                                         : -1.0;
                residual_rows(b, k) = value;
                double& peak = k < 3 ? report.max_translation_residual
                                     : report.max_rotation_residual;
                peak = std::max(peak, value);
            }
        }
        if (options.project_rigid) {
            const Eigen::MatrixXd P =
                rigidProjector(points.row(b).transpose(), gp.getAtomsConfig());
            hessian = P * hessian * P;
            hessian = 0.5 * (hessian + hessian.transpose()).eval();
        }
        out[static_cast<std::size_t>(b)] = std::move(hessian);
    }
    hessians = std::move(out);
    if (residuals != nullptr) *residuals = std::move(residual_rows);
    return report;
}

DerivativeReport meanHessianActions(
    GaussianProcessRegression& gp, const Eigen::MatrixXd& points,
    const std::vector<Eigen::MatrixXd>& directions,
    const DerivativeOptions& options, std::vector<Eigen::MatrixXd>& actions)
{
    if (directions.size() != static_cast<std::size_t>(points.rows()))
        return refuse(DerivativeStatus::InvalidArgument,
                      "one direction block per point");
    for (const auto& block: directions)
        if (block.rows() == 0 || block.cols() != points.cols() ||
            !block.allFinite())
            return refuse(DerivativeStatus::InvalidArgument,
                          "direction blocks must be finite k x d");
    DerivativeReport report = admit(gp, points, options);
    if (!report.ok()) return report;
    std::vector<Eigen::MatrixXd> out(directions.size());
    for (Eigen::Index b = 0; b < points.rows(); ++b) {
        auto action = prepare(gp, points, b);
        Eigen::MatrixXd vectors =
            directions[static_cast<std::size_t>(b)].transpose();
        Eigen::MatrixXd P;
        if (options.project_rigid) {
            P = rigidProjector(points.row(b).transpose(), gp.getAtomsConfig());
            vectors = (P * vectors).eval();
        }
        Eigen::MatrixXd products;
        if (!action || !applyAt(action, vectors, products))
            return refuse(DerivativeStatus::Unsupported,
                          "no analytic mean Hessian for this model");
        if (options.project_rigid) products = (P * products).eval();
        out[static_cast<std::size_t>(b)] = products.transpose();
    }
    actions = std::move(out);
    return report;
}

DerivativeReport hessianBilinearCovariance(
    GaussianProcessRegression& gp, const Eigen::MatrixXd& points,
    const std::vector<Eigen::MatrixXd>& left,
    const std::vector<Eigen::MatrixXd>& right, const DerivativeOptions& options,
    std::vector<Eigen::MatrixXd>& covariance)
{
    const std::size_t count = static_cast<std::size_t>(points.rows());
    if (left.size() != count || right.size() != count)
        return refuse(DerivativeStatus::InvalidArgument,
                      "one left and one right block per point");
    for (std::size_t b = 0; b < count; ++b)
        if (left[b].rows() == 0 || right[b].rows() == 0 ||
            left[b].cols() != points.cols() ||
            right[b].cols() != points.cols() || !left[b].allFinite() ||
            !right[b].allFinite())
            return refuse(DerivativeStatus::InvalidArgument,
                          "vector blocks must be finite k x d");
    DerivativeReport report = admit(gp, points, options);
    if (!report.ok()) return report;
    const double step = varianceStep(options);
    std::vector<Eigen::MatrixXd> out(count);
    for (std::size_t b = 0; b < count; ++b) {
        const Eigen::VectorXd x = points.row(static_cast<Eigen::Index>(b));
        Eigen::MatrixXd v = left[b];
        Eigen::MatrixXd w = right[b];
        if (options.project_rigid) {
            const Eigen::MatrixXd P = rigidProjector(x, gp.getAtomsConfig());
            v = (v * P).eval();
            w = (w * P).eval();
        }
        try {
            const Stencil stencil = stencilFunctionals(x, v, w, step);
            Eigen::MatrixXd covariance = stencilCovariance(gp, stencil);
            for (Eigen::Index r = 0; r < covariance.rows(); ++r) {
                const double raw = covariance(r, r);
                if (!(raw < 0.0)) continue;
                const auto variance =
                    roundoffVariance(raw, stencilPriorScale(gp, stencil, r));
                if (!variance)
                    return refuse(DerivativeStatus::Unsupported,
                                  negativeMessage("Hessian bilinear variance",
                                                  raw, static_cast<int>(b)));
                covariance(r, r) = *variance;
            }
            out[b] = std::move(covariance);
        } catch (const linalg::StableVarianceError& e) {
            return refuse(DerivativeStatus::Unsupported, e.what());
        } catch (const std::length_error& e) {
            return refuse(DerivativeStatus::Unsupported, e.what());
        } catch (const std::range_error& e) {
            return refuse(DerivativeStatus::Unsupported, e.what());
        }
    }
    covariance = std::move(out);
    return report;
}

DerivativeReport hessianBilinearVariances(
    GaussianProcessRegression& gp, const Eigen::MatrixXd& points,
    const std::vector<Eigen::MatrixXd>& directions,
    const DerivativeOptions& options, std::vector<Eigen::VectorXd>& variances)
{
    const std::size_t count = static_cast<std::size_t>(points.rows());
    if (directions.size() != count)
        return refuse(DerivativeStatus::InvalidArgument,
                      "one direction block per point");
    for (const auto& block: directions)
        if (block.rows() == 0 || block.cols() != points.cols() ||
            !block.allFinite())
            return refuse(DerivativeStatus::InvalidArgument,
                          "direction blocks must be finite k x d");
    DerivativeReport report = admit(gp, points, options);
    if (!report.ok()) return report;
    const double step = varianceStep(options);
    std::vector<Eigen::VectorXd> out(count);
    for (std::size_t b = 0; b < count; ++b) {
        const Eigen::VectorXd x = points.row(static_cast<Eigen::Index>(b));
        Eigen::MatrixXd vectors = directions[b];
        if (options.project_rigid) {
            const Eigen::MatrixXd P = rigidProjector(x, gp.getAtomsConfig());
            vectors = (vectors * P).eval();
        }
        out[b].resize(vectors.rows());
        for (Eigen::Index k = 0; k < vectors.rows(); ++k) {
            try {
                const Stencil stencil =
                    stencilFunctionals(x, vectors.row(k), vectors.row(k), step);
                const double raw = stencilCovariance(gp, stencil)(0, 0);
                const auto variance =
                    raw < 0.0 ? roundoffVariance(
                                    raw, stencilPriorScale(gp, stencil, 0))
                              : std::optional<double>(raw);
                if (!variance)
                    return refuse(DerivativeStatus::Unsupported,
                                  negativeMessage("Hessian bilinear variance",
                                                  raw, static_cast<int>(b)));
                out[b](k) = *variance;
            } catch (const linalg::StableVarianceError& e) {
                return refuse(DerivativeStatus::Unsupported, e.what());
            } catch (const std::length_error& e) {
                return refuse(DerivativeStatus::Unsupported, e.what());
            } catch (const std::range_error& e) {
                return refuse(DerivativeStatus::Unsupported, e.what());
            }
        }
    }
    variances = std::move(out);
    return report;
}

DerivativeReport hessianTraceVariance(
    GaussianProcessRegression& gp, const Eigen::MatrixXd& points,
    const std::vector<Eigen::MatrixXd>& weights,
    const DerivativeOptions& options, Eigen::VectorXd& variances)
{
    const std::size_t count = static_cast<std::size_t>(points.rows());
    if (weights.size() != count)
        return refuse(DerivativeStatus::InvalidArgument,
                      "one weight matrix per point");
    for (const auto& A: weights)
        if (A.rows() != points.cols() || A.cols() != points.cols() ||
            !A.allFinite() ||
            (A - A.transpose()).cwiseAbs().maxCoeff() >
                64.0 * std::numeric_limits<double>::epsilon() *
                    std::max(1.0, A.cwiseAbs().maxCoeff()))
            return refuse(DerivativeStatus::InvalidArgument,
                          "weight matrices must be finite, symmetric d x d");
    DerivativeReport report = admit(gp, points, options);
    if (!report.ok()) return report;
    const double step = varianceStep(options);
    Eigen::VectorXd out(points.rows());
    for (std::size_t b = 0; b < count; ++b) {
        const Eigen::VectorXd x = points.row(static_cast<Eigen::Index>(b));
        Eigen::MatrixXd A = 0.5 * (weights[b] + weights[b].transpose());
        if (options.project_rigid) {
            const Eigen::MatrixXd P = rigidProjector(x, gp.getAtomsConfig());
            A = (P * A * P).eval();
        }
        const LongMatrix Al = A.cast<long double>();
        const Eigen::SelfAdjointEigenSolver<LongMatrix> spectrum(Al);
        if (spectrum.info() != Eigen::Success)
            return refuse(DerivativeStatus::InvalidArgument,
                          "weight matrix has no eigendecomposition");
        const long double cut =
            64.0L *
            static_cast<long double>(std::numeric_limits<double>::epsilon()) *
            spectrum.eigenvalues().cwiseAbs().maxCoeff();
        std::vector<Eigen::Index> kept;
        for (Eigen::Index k = 0; k < A.rows(); ++k)
            if (std::abs(spectrum.eigenvalues()(k)) > cut) kept.push_back(k);
        if (kept.empty()) {
            out(static_cast<Eigen::Index>(b)) = 0.0;
            continue;
        }
        const Eigen::Index r = static_cast<Eigen::Index>(kept.size());
        Eigen::MatrixXd modes(r, A.rows());
        Eigen::Matrix<long double, Eigen::Dynamic, 1> lambda(r);
        for (Eigen::Index k = 0; k < r; ++k) {
            const Eigen::Index idx = kept[static_cast<std::size_t>(k)];
            Eigen::Matrix<long double, Eigen::Dynamic, 1> mode =
                spectrum.eigenvectors().col(idx);
            Eigen::Index pivot = 0;
            mode.cwiseAbs().maxCoeff(&pivot);
            if (mode(pivot) < 0.0L) mode = -mode;
            modes.row(k) = mode.transpose().cast<double>();
            lambda(k) = spectrum.eigenvalues()(idx);
        }
        try {
            const Stencil stencil = stencilFunctionals(x, modes, modes, step);
            const Eigen::MatrixXd pairs = stencilCovariance(gp, stencil);
            // tr(A H) = sum_k lambda_k u_k^T H u_k: the diagonal pairs
            // k * r + k.
            long double total = 0.0L;
            for (Eigen::Index k = 0; k < r; ++k)
                for (Eigen::Index l = 0; l < r; ++l)
                    total +=
                        lambda(k) * lambda(l) *
                        static_cast<long double>(pairs(k * r + k, l * r + l));
            const double raw = representable(total, "Hessian trace variance");
            std::optional<double> variance(raw);
            if (raw < 0.0) {
                // abs(sum_kl lambda_k lambda_l C_kl) <=
                // (sum_k abs(lambda_k) s_k)^2 for each mode's prior root s_k.
                const auto roots = stencilPriorRoots(gp, stencil);
                long double bound = 0.0L;
                for (Eigen::Index k = 0; k < r; ++k)
                    bound += std::abs(lambda(k)) * roots(k * r + k);
                variance =
                    roundoffVariance(raw, static_cast<double>(bound * bound));
            }
            if (!variance)
                return refuse(DerivativeStatus::Unsupported,
                              negativeMessage("Hessian trace variance", raw,
                                              static_cast<int>(b)));
            out(static_cast<Eigen::Index>(b)) = *variance;
        } catch (const linalg::StableVarianceError& e) {
            return refuse(DerivativeStatus::Unsupported, e.what());
        } catch (const std::length_error& e) {
            return refuse(DerivativeStatus::Unsupported, e.what());
        } catch (const std::range_error& e) {
            return refuse(DerivativeStatus::Unsupported, e.what());
        }
    }
    variances = std::move(out);
    return report;
}

DerivativeReport posteriorVariances(GaussianProcessRegression& gp,
                                    const Eigen::MatrixXd& points,
                                    const DerivativeOptions& options,
                                    Eigen::VectorXd& energy_variance,
                                    Eigen::MatrixXd& gradient_variance)
{
    DerivativeReport report = admit(gp, points, options);
    if (!report.ok()) return report;
    Eigen::VectorXd e(points.rows());
    Eigen::MatrixXd g(points.rows(), points.cols());
    for (Eigen::Index b = 0; b < points.rows(); ++b) {
        Observation query;
        query.R = points.row(b);
        try {
            gp.calculateVarianceDispatched(query);
        } catch (const linalg::StableVarianceError& e) {
            return refuse(DerivativeStatus::Unsupported, e.what());
        }
        if (query.E.size() < 1 || query.G.size() != points.cols() ||
            !query.G.allFinite() || !std::isfinite(query.E(0, 0)))
            return refuse(DerivativeStatus::Unsupported,
                          "posterior variance is not finite");
        e(b) = query.E(0, 0);
        g.row(b) = query.G.row(0);
    }
    energy_variance = std::move(e);
    gradient_variance = std::move(g);
    return report;
}

DerivativeReport posteriorJointCovariance(GaussianProcessRegression& gp,
                                          const Eigen::MatrixXd& points,
                                          const DerivativeOptions& options,
                                          Eigen::MatrixXd& covariance)
{
    DerivativeReport report = admit(gp, points, options);
    if (!report.ok()) return report;
    const Eigen::Index order = points.rows() * (points.cols() + 1);
    EigenMatrix joint;
    try {
        gp.calculateObservationPosteriorCovariance(points, joint);
    } catch (const linalg::StableVarianceError& e) {
        return refuse(DerivativeStatus::Unsupported, e.what());
    }
    if (joint.rows() != order || joint.cols() != order)
        return refuse(DerivativeStatus::Unsupported,
                      "posterior covariance has the wrong shape");
    if (!joint.allFinite())
        return refuse(DerivativeStatus::Unsupported,
                      "posterior covariance is not finite");
    covariance = std::move(joint);
    return report;
}

void setConditionedHessian(GaussianProcessRegression& gp,
                           const Eigen::VectorXd& point,
                           const Eigen::MatrixXd& hessian)
{
    gp.setConditionedHessian(point, hessian);
}

void clearConditionedHessians(GaussianProcessRegression& gp) noexcept
{
    gp.clearConditionedHessians();
}

bool findConditionedHessian(const GaussianProcessRegression& gp,
                            const Eigen::VectorXd& point,
                            Eigen::MatrixXd& hessian_out)
{
    return gp.findConditionedHessian(point, hessian_out);
}

DerivativeReport conditionFixed(
    GaussianProcessRegression& gp, Observation& training,
    const Observation& added, const Eigen::MatrixXd* fixed_hessian,
    const HessianAction* hvp, const Eigen::MatrixXd& queries,
    const DerivativeOptions& options, Eigen::VectorXd& energy,
    Eigen::MatrixXd& gradient, Eigen::VectorXd& energy_variance,
    Eigen::MatrixXd& gradient_variance)
{
    if (!gp.isDecomposedSuccessfully() || training.R.rows() == 0)
        return refuse(DerivativeStatus::NotTrained, "model not trained");
    const Eigen::Index dof = training.R.cols();
    if (added.R.rows() == 0 || added.R.cols() != dof ||
        added.G.rows() != added.R.rows() || added.G.cols() != dof ||
        added.E.size() != added.R.rows() || !added.R.allFinite() ||
        !added.G.allFinite() || !added.E.allFinite())
        return refuse(DerivativeStatus::InvalidArgument,
                      "added rows need finite positions, energies and "
                      "gradients of the training dimension");
    if (queries.rows() == 0 || queries.cols() != dof || !queries.allFinite())
        return refuse(DerivativeStatus::InvalidArgument,
                      "queries must be finite rows of the training dimension");
    if (!knownUnits(options))
        return refuse(DerivativeStatus::InvalidArgument, "unknown unit tag");
    if (!std::isfinite(options.max_energy_std) ||
        !std::isfinite(options.variance_step))
        return refuse(DerivativeStatus::InvalidArgument,
                      "non-finite option value");

    const bool has_hvp = hvp != nullptr && static_cast<bool>(*hvp);
    if (hvp != nullptr && !has_hvp)
        return refuse(DerivativeStatus::InvalidArgument,
                      "fixed-point HVP callback is empty");
    if (fixed_hessian != nullptr && has_hvp)
        return refuse(DerivativeStatus::InvalidArgument,
                      "specify at most one of fixed_hessian and hvp");

    Eigen::MatrixXd validated_hessian;
    const bool has_fixed_curvature = (fixed_hessian != nullptr) || has_hvp;
    if (has_fixed_curvature) {
        if (added.R.rows() != 1)
            return refuse(DerivativeStatus::InvalidArgument,
                          "fixed-point Hessian requires a single added point "
                          "(n_new == 1)");
        if (fixed_hessian != nullptr) {
            if (fixed_hessian->rows() != dof || fixed_hessian->cols() != dof)
                return refuse(DerivativeStatus::InvalidArgument,
                              "fixed-point Hessian must have shape d x d");
            if (!fixed_hessian->allFinite())
                return refuse(DerivativeStatus::InvalidArgument,
                              "fixed-point Hessian must be finite");
            validated_hessian = *fixed_hessian;
        } else {
            validated_hessian.resize(dof, dof);
            Eigen::VectorXd col;
            for (Eigen::Index j = 0; j < dof; ++j) {
                col.resize(0);
                if (!(*hvp)(Eigen::VectorXd::Unit(dof, j), col) ||
                    col.size() != dof || !col.allFinite())
                    return refuse(DerivativeStatus::InvalidArgument,
                                  "fixed-point HVP callback returned a "
                                  "non-finite or mis-sized vector");
                validated_hessian.col(j) = col;
            }
        }
        const double scale =
            std::max(1.0, validated_hessian.cwiseAbs().maxCoeff());
        if ((validated_hessian - validated_hessian.transpose())
                .cwiseAbs()
                .maxCoeff() > 1e-10 * scale)
            return refuse(
                DerivativeStatus::InvalidArgument,
                "fixed-point Hessian or HVP operator is not symmetric");
        validated_hessian =
            0.5 * (validated_hessian + validated_hessian.transpose()).eval();
    }

    Observation combined = training;
    combined.append(added);
    TrainingRollback rollback(gp, training);
    const bool appended = gp.appendFixedHyperparameters(combined);
    if (!appended) {
        gp.updateModelWithFullData(combined);
        if (!gp.isDecomposedSuccessfully()) {
            return refuse(DerivativeStatus::Unsupported,
                          "posterior cannot be refactored with the added rows");
        }
    }
    Eigen::VectorXd e(queries.rows());
    Eigen::MatrixXd g(queries.rows(), dof);
    Eigen::VectorXd ve;
    Eigen::MatrixXd vg;
    for (Eigen::Index b = 0; b < queries.rows(); ++b) {
        Observation query;
        query.R = queries.row(b);
        gp.calculatePotentialDispatched(query);
        if (query.E.size() < 1 || query.G.size() != dof) {
            return refuse(DerivativeStatus::Unsupported,
                          "posterior mean is unavailable");
        }
        if (!std::isfinite(query.E(0, 0)) || !query.G.allFinite()) {
            return refuse(DerivativeStatus::Unsupported,
                          "posterior mean is not finite");
        }
        e(b) = query.E(0, 0);
        g.row(b) = query.G.row(0);
    }
    DerivativeOptions unchecked = options;
    unchecked.max_energy_std = 0.0;
    unchecked.project_rigid = false;
    DerivativeReport report =
        posteriorVariances(gp, queries, unchecked, ve, vg);
    if (!report.ok()) return report;
    rollback.release();
    training = std::move(combined);
    if (has_fixed_curvature)
        gp.setConditionedHessian(added.R.row(0).transpose(), validated_hessian);
    report.projected = false;
    report.factor_appended = appended ? 1 : 0;
    if (options.max_energy_std > 0.0 &&
        report.max_energy_std > options.max_energy_std) {
        report.status = DerivativeStatus::OutOfSupport;
        report.message =
            "a query is outside the conditioned posterior's "
            "support; the rows were appended";
        return report;
    }
    energy = std::move(e);
    gradient = std::move(g);
    energy_variance = std::move(ve);
    gradient_variance = std::move(vg);
    return report;
}

DerivativeReport conditionFixed(GaussianProcessRegression& gp,
                                Observation& training, const Observation& added,
                                const Eigen::MatrixXd& queries,
                                const DerivativeOptions& options,
                                Eigen::VectorXd& energy,
                                Eigen::MatrixXd& gradient,
                                Eigen::VectorXd& energy_variance,
                                Eigen::MatrixXd& gradient_variance)
{
    return conditionFixed(
        gp, training, added, static_cast<const Eigen::MatrixXd*>(nullptr),
        static_cast<const HessianAction*>(nullptr), queries, options, energy,
        gradient, energy_variance, gradient_variance);
}

DerivativeReport conditionFixed(
    GaussianProcessRegression& gp, Observation& training,
    const Observation& added, const Eigen::MatrixXd& fixed_hessian,
    const Eigen::MatrixXd& queries, const DerivativeOptions& options,
    Eigen::VectorXd& energy, Eigen::MatrixXd& gradient,
    Eigen::VectorXd& energy_variance, Eigen::MatrixXd& gradient_variance)
{
    return conditionFixed(gp, training, added, &fixed_hessian,
                          static_cast<const HessianAction*>(nullptr), queries,
                          options, energy, gradient, energy_variance,
                          gradient_variance);
}

DerivativeReport conditionFixed(
    GaussianProcessRegression& gp, Observation& training,
    const Observation& added, const HessianAction& hvp,
    const Eigen::MatrixXd& queries, const DerivativeOptions& options,
    Eigen::VectorXd& energy, Eigen::MatrixXd& gradient,
    Eigen::VectorXd& energy_variance, Eigen::MatrixXd& gradient_variance)
{
    return conditionFixed(
        gp, training, added, static_cast<const Eigen::MatrixXd*>(nullptr), &hvp,
        queries, options, energy, gradient, energy_variance, gradient_variance);
}

}  // namespace gpr::posterior
