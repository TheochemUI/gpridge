// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "DescriptorMetric.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>

#include "../../auxiliary/Gradient.h"
#include "../../auxiliary/InverseDistanceDescriptor.h"
#include "../../covariance_functions/SexpatCF.h"
#include "../../numerics/DecisionBand.h"
#include "../../structures/Structures.h"
#include "../GaussianProcessRegression.h"

#ifdef USE_RGMIN
#include <rgmin.h>
// ABI 41 declares the manifold handle. fb3a852 is minor 36 and keeps the
// local retraction below; a header that declares the handle takes the
// rgmin step instead.
#if defined(RGMIN_ABI_VERSION_MINOR) && RGMIN_ABI_VERSION_MINOR >= 41
#include <rgmin/optimize.hpp>
#define GPR_HAVE_RGMIN_MANIFOLD 1
#endif
#endif

namespace gpr {
namespace {

Eigen::MatrixXd symmetrize(const Eigen::MatrixXd& A)
{
    return 0.5 * (A + A.transpose());
}

Eigen::MatrixXd spectralExp(const Eigen::MatrixXd& symmetric)
{
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(symmetrize(symmetric));
    const Eigen::VectorXd values = solver.eigenvalues().array().exp();
    return solver.eigenvectors() * values.asDiagonal() *
           solver.eigenvectors().transpose();
}

Eigen::MatrixXd spectralLog(const Eigen::MatrixXd& spd)
{
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(symmetrize(spd));
    Eigen::VectorXd values = solver.eigenvalues();
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        values(i) = std::log(std::max(values(i), 1e-30));
    }
    return solver.eigenvectors() * values.asDiagonal() *
           solver.eigenvectors().transpose();
}

Eigen::MatrixXd spectralSqrt(const Eigen::MatrixXd& spd)
{
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(symmetrize(spd));
    Eigen::VectorXd values = solver.eigenvalues().cwiseMax(0.0).cwiseSqrt();
    return solver.eigenvectors() * values.asDiagonal() *
           solver.eigenvectors().transpose();
}

Eigen::MatrixXd spectralInverseSqrt(const Eigen::MatrixXd& spd)
{
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(symmetrize(spd));
    Eigen::VectorXd values = solver.eigenvalues().cwiseMax(1e-30).cwiseSqrt().cwiseInverse();
    return solver.eigenvectors() * values.asDiagonal() *
           solver.eigenvectors().transpose();
}

using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                Eigen::RowMajor>;

void oneConfiguration(const RowMatrix& positions, Eigen::Index row,
                      const AtomsConfiguration& configuration,
                      double far_radius, Eigen::VectorXd& phi,
                      Eigen::MatrixXd& jacobian)
{
    RowMatrix single(1, positions.cols());
    single.row(0) = positions.row(row);
    InverseDistanceDescriptor::computeWithJacobian(
        single, configuration, phi, jacobian, far_radius);
}

}  // namespace

Eigen::MatrixXd activeSubspaceBasis(const FeatureColumns& frame,
                                  const Eigen::MatrixXd& cartesian_gradients,
                                  int rank)
{
    if (!frame.ok || rank < 1 || frame.q_left.rows() < 1 ||
        cartesian_gradients.rows() != frame.q_left.rows()) {
        return {};
    }
    const Eigen::Index dimension = frame.q_left.cols();
    const Eigen::Index dof = cartesian_gradients.cols();
    const Eigen::Index configs = frame.q_left.rows();
    if (dimension < 1 || dof < 1 ||
        static_cast<Eigen::Index>(frame.j_left.size()) < dof) {
        return {};
    }
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(dimension, dimension);
    Eigen::MatrixXd jacobian(dimension, dof);
    for (Eigen::Index config = 0; config < configs; ++config) {
        for (Eigen::Index coord = 0; coord < dof; ++coord) {
            const Eigen::MatrixXd& slice =
                frame.j_left[static_cast<std::size_t>(coord)];
            if (slice.rows() != configs || slice.cols() != dimension) return {};
            jacobian.col(coord) = slice.row(config).transpose();
        }
        const Eigen::VectorXd force = cartesian_gradients.row(config).transpose();
        if (!force.allFinite() || !jacobian.allFinite()) continue;
        // Minimum-norm descriptor gradient: J^T v ≈ ∇_x E.
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(
            jacobian.transpose(), Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd descriptor_gradient = svd.solve(force);
        if (!descriptor_gradient.allFinite() ||
            descriptor_gradient.squaredNorm() == 0.0) {
            continue;
        }
        covariance.noalias() +=
            descriptor_gradient * descriptor_gradient.transpose();
    }
    if (covariance.squaredNorm() == 0.0) return {};
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(covariance);
    if (solver.info() != Eigen::Success) return {};
    const Eigen::Index available =
        std::min<Eigen::Index>(rank, solver.eigenvectors().cols());
    Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(dimension, rank);
    // SelfAdjointEigenSolver orders eigenvalues ascending.
    for (Eigen::Index column = 0; column < available; ++column) {
        basis.col(column) = solver.eigenvectors().col(
            solver.eigenvectors().cols() - 1 - column);
    }
    for (Eigen::Index column = available; column < rank; ++column)
        basis(column % dimension, column) = 1.0;
    return basis;
}

bool lowRankMetricActive(const Eigen::MatrixXd& U,
                         const Eigen::MatrixXd& S) noexcept
{
    return U.size() > 0 && S.size() > 0 && U.cols() == S.rows() &&
           S.rows() == S.cols() && U.allFinite() && S.allFinite() &&
           S.cwiseAbs().maxCoeff() > 0.0;
}

Eigen::MatrixXd stiefelProject(const Eigen::MatrixXd& U,
                               const Eigen::MatrixXd& ambient)
{
    if (U.size() == 0 || ambient.rows() != U.rows() ||
        ambient.cols() != U.cols()) {
        return ambient;
    }
    const Eigen::MatrixXd sym = symmetrize(U.transpose() * ambient);
    return ambient - U * sym;
}

Eigen::MatrixXd stiefelRetract(const Eigen::MatrixXd& Y,
                               StiefelRetraction retraction)
{
    if (Y.size() == 0) return Y;
    if (retraction == StiefelRetraction::Polar) {
        const Eigen::MatrixXd gram = Y.transpose() * Y;
        return Y * spectralInverseSqrt(gram);
    }
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
    Eigen::MatrixXd thin =
        qr.householderQ() * Eigen::MatrixXd::Identity(Y.rows(), Y.cols());
    const Eigen::MatrixXd triangular =
        qr.matrixQR().topRows(Y.cols()).triangularView<Eigen::Upper>();
    for (Eigen::Index column = 0; column < thin.cols(); ++column) {
        if (triangular(column, column) < 0.0) thin.col(column) *= -1.0;
    }
    return thin;
}

Eigen::MatrixXd spdRiemannianGradient(const Eigen::MatrixXd& S,
                                      const Eigen::MatrixXd& euclidean,
                                      SpdGeometry geometry)
{
    const Eigen::MatrixXd G = symmetrize(euclidean);
    if (geometry == SpdGeometry::LogEuclidean) {
        // Differential of f(exp(L)) at L = log(S). The first-order map
        // used here is the congruence by S^{1/2}, which is the
        // log-Euclidean gradient when the tangent is carried in the
        // matrix logarithm.
        const Eigen::MatrixXd root = spectralSqrt(S);
        return symmetrize(root * G * root);
    }
    return symmetrize(S * G * S);
}

Eigen::MatrixXd spdRetract(const Eigen::MatrixXd& S,
                           const Eigen::MatrixXd& tangent, double step,
                           SpdGeometry geometry)
{
    if (geometry == SpdGeometry::LogEuclidean) {
        return spectralExp(spectralLog(S) + step * symmetrize(tangent));
    }
    const Eigen::MatrixXd inv_root = spectralInverseSqrt(S);
    const Eigen::MatrixXd root = spectralSqrt(S);
    const Eigen::MatrixXd ambient =
        inv_root * symmetrize(tangent) * inv_root;
    return root * spectralExp(step * ambient) * root;
}

void parallelTransportMomentum(DescriptorMetricPoint& point,
                               const Eigen::MatrixXd& U_new,
                               const Eigen::MatrixXd& S_new,
                               SpdGeometry geometry)
{
    if (point.momentum_U.size() == U_new.size()) {
        point.momentum_U = stiefelProject(U_new, point.momentum_U);
    } else {
        point.momentum_U = Eigen::MatrixXd::Zero(U_new.rows(), U_new.cols());
    }
    if (point.momentum_S.size() == S_new.size() && S_new.size() > 0 &&
        point.S.size() == S_new.size()) {
        if (geometry == SpdGeometry::AffineInvariant) {
            const Eigen::MatrixXd root_old = spectralSqrt(point.S);
            const Eigen::MatrixXd inv_old = spectralInverseSqrt(point.S);
            const Eigen::MatrixXd root_new = spectralSqrt(S_new);
            point.momentum_S = symmetrize(
                root_new * inv_old * point.momentum_S * inv_old * root_new);
        } else {
            point.momentum_S = symmetrize(point.momentum_S);
        }
    } else {
        point.momentum_S = Eigen::MatrixXd::Zero(S_new.rows(), S_new.cols());
    }
    point.U = U_new;
    point.S = S_new;
}

FeatureColumns descriptorFeatures(const Eigen::Ref<const RowMatrix>& left,
                                  const Eigen::Ref<const RowMatrix>& right,
                                  const AtomsConfiguration& configuration,
                                  double far_radius)
{
    FeatureColumns frame;
    if (left.rows() <= 0 || right.rows() <= 0 || left.cols() <= 0) return frame;
    const int dimension =
        InverseDistanceDescriptor::featureDimension(configuration, far_radius);
    if (dimension <= 0) return frame;
    const Eigen::Index coordinates =
        3 * configuration.atoms_mov.type.size();
    if (coordinates <= 0) return frame;
    frame.q_left.resize(left.rows(), dimension);
    frame.q_right.resize(right.rows(), dimension);
    frame.j_left.assign(static_cast<std::size_t>(coordinates),
                        Eigen::MatrixXd(left.rows(), dimension));
    frame.j_right.assign(static_cast<std::size_t>(coordinates),
                         Eigen::MatrixXd(right.rows(), dimension));
    Eigen::VectorXd phi;
    Eigen::MatrixXd jacobian;
    for (Eigen::Index row = 0; row < left.rows(); ++row) {
        oneConfiguration(left, row, configuration, far_radius, phi, jacobian);
        if (phi.size() != dimension || jacobian.rows() != dimension ||
            jacobian.cols() < coordinates) {
            return FeatureColumns{};
        }
        frame.q_left.row(row) = phi.transpose();
        for (Eigen::Index coord = 0; coord < coordinates; ++coord) {
            frame.j_left[static_cast<std::size_t>(coord)].row(row) =
                jacobian.col(coord).transpose();
        }
    }
    for (Eigen::Index row = 0; row < right.rows(); ++row) {
        oneConfiguration(right, row, configuration, far_radius, phi, jacobian);
        frame.q_right.row(row) = phi.transpose();
        for (Eigen::Index coord = 0; coord < coordinates; ++coord) {
            frame.j_right[static_cast<std::size_t>(coord)].row(row) =
                jacobian.col(coord).transpose();
        }
    }
    frame.ok = true;
    return frame;
}

void lowRankSquaredDistance(const FeatureColumns& features,
                            const Eigen::MatrixXd& U, const Eigen::MatrixXd& S,
                            Eigen::MatrixXd& extra)
{
    extra.resize(features.q_left.rows(), features.q_right.rows());
    extra.setZero();
    if (!features.ok || !lowRankMetricActive(U, S) ||
        U.rows() != features.q_left.cols()) {
        return;
    }
    const Eigen::MatrixXd Z1 = features.q_left * U;
    const Eigen::MatrixXd Z2 = features.q_right * U;
    const Eigen::MatrixXd A = symmetrize(S);
    const Eigen::VectorXd q1 = (Z1 * A).cwiseProduct(Z1).rowwise().sum();
    const Eigen::VectorXd q2 = (Z2 * A).cwiseProduct(Z2).rowwise().sum();
    extra = q1.replicate(1, Z2.rows()) +
            q2.transpose().replicate(Z1.rows(), 1) - 2.0 * (Z1 * A * Z2.transpose());
}

void lowRankDerivativeTerms(const FeatureColumns& features, int left_coord,
                            int right_coord, const Eigen::MatrixXd& U,
                            const Eigen::MatrixXd& S, Eigen::MatrixXd* d1,
                            Eigen::MatrixXd* d2, Eigen::MatrixXd* d12)
{
    const Eigen::Index n1 = features.q_left.rows();
    const Eigen::Index n2 = features.q_right.rows();
    if (d1 != nullptr) {
        d1->resize(n1, n2);
        d1->setZero();
    }
    if (d2 != nullptr) {
        d2->resize(n1, n2);
        d2->setZero();
    }
    if (d12 != nullptr) {
        d12->resize(n1, n2);
        d12->setZero();
    }
    if (!features.ok || !lowRankMetricActive(U, S) ||
        U.rows() != features.q_left.cols()) {
        return;
    }
    const Eigen::MatrixXd A = symmetrize(S);
    const Eigen::MatrixXd Z1 = features.q_left * U;
    const Eigen::MatrixXd Z2 = features.q_right * U;
    const bool want_left =
        d1 != nullptr && left_coord >= 0 &&
        left_coord < static_cast<int>(features.j_left.size());
    const bool want_right =
        right_coord >= 0 &&
        right_coord < static_cast<int>(features.j_right.size());
    if (want_left) {
        const Eigen::MatrixXd& J =
            features.j_left[static_cast<std::size_t>(left_coord)];
        const Eigen::MatrixXd G = J * U;
        const Eigen::MatrixXd GS = G * A;
        const Eigen::VectorXd self = GS.cwiseProduct(Z1).rowwise().sum();
        *d1 = 2.0 * (self.replicate(1, n2) - GS * Z2.transpose());
        if (d12 != nullptr && want_right) {
            const Eigen::MatrixXd& Jr =
                features.j_right[static_cast<std::size_t>(right_coord)];
            const Eigen::MatrixXd Gr = Jr * U;
            *d12 = -2.0 * (GS * Gr.transpose());
        }
    }
    if (d2 != nullptr && want_right) {
        const Eigen::MatrixXd& J =
            features.j_right[static_cast<std::size_t>(right_coord)];
        const Eigen::MatrixXd G = J * U;
        const Eigen::MatrixXd GS = G * A;
        const Eigen::VectorXd self = GS.cwiseProduct(Z2).rowwise().sum();
        *d2 = -2.0 * (Z1 * GS.transpose() -
                      Eigen::MatrixXd::Ones(n1, 1) * self.transpose());
    }
}

void lowRankDifferentialsAt(const Eigen::VectorXd& q_left,
                            const Eigen::VectorXd& q_right,
                            const Eigen::MatrixXd& J_left,
                            const Eigen::MatrixXd& J_right,
                            const Eigen::MatrixXd& U, const Eigen::MatrixXd& S,
                            int n_coord, double& extra, Eigen::VectorXd& d1,
                            Eigen::VectorXd& d2, Eigen::MatrixXd& d12,
                            LowRankDifferentials& grad)
{
    const Eigen::Index k = U.cols();
    const Eigen::Index d = U.rows();
    extra = 0.0;
    d1 = Eigen::VectorXd::Zero(n_coord);
    d2 = Eigen::VectorXd::Zero(n_coord);
    d12 = Eigen::MatrixXd::Zero(n_coord, n_coord);
    grad.grad_U_e = Eigen::MatrixXd::Zero(d, k);
    grad.grad_S_e = Eigen::MatrixXd::Zero(k, k);
    grad.grad_U_d1.assign(static_cast<std::size_t>(n_coord),
                          Eigen::MatrixXd::Zero(d, k));
    grad.grad_S_d1.assign(static_cast<std::size_t>(n_coord),
                          Eigen::MatrixXd::Zero(k, k));
    grad.grad_U_d2.assign(static_cast<std::size_t>(n_coord),
                          Eigen::MatrixXd::Zero(d, k));
    grad.grad_S_d2.assign(static_cast<std::size_t>(n_coord),
                          Eigen::MatrixXd::Zero(k, k));
    grad.grad_U_d12.assign(
        static_cast<std::size_t>(n_coord),
        std::vector<Eigen::MatrixXd>(static_cast<std::size_t>(n_coord),
                                     Eigen::MatrixXd::Zero(d, k)));
    grad.grad_S_d12.assign(
        static_cast<std::size_t>(n_coord),
        std::vector<Eigen::MatrixXd>(static_cast<std::size_t>(n_coord),
                                     Eigen::MatrixXd::Zero(k, k)));
    if (!lowRankMetricActive(U, S) || q_left.size() != d ||
        q_right.size() != d || J_left.rows() != d || J_right.rows() != d ||
        J_left.cols() < n_coord || J_right.cols() < n_coord) {
        return;
    }
    const Eigen::MatrixXd A = symmetrize(S);
    const Eigen::VectorXd delta = q_left - q_right;
    const Eigen::VectorXd dz = U.transpose() * delta;
    const Eigen::VectorXd v = A * dz;
    extra = dz.dot(v);
    grad.grad_U_e = 2.0 * delta * v.transpose();
    grad.grad_S_e = dz * dz.transpose();
    for (int a = 0; a < n_coord; ++a) {
        const Eigen::VectorXd ja = J_left.col(a);
        const Eigen::VectorXd jb_slot = J_right.col(a);
        const Eigen::VectorXd p = U.transpose() * ja;
        d1(a) = 2.0 * p.dot(v);
        grad.grad_U_d1[static_cast<std::size_t>(a)] =
            2.0 * (ja * v.transpose() + delta * (A * p).transpose());
        grad.grad_S_d1[static_cast<std::size_t>(a)] = 2.0 * p * dz.transpose();
        const Eigen::VectorXd r = U.transpose() * jb_slot;
        d2(a) = -2.0 * r.dot(v);
        grad.grad_U_d2[static_cast<std::size_t>(a)] =
            -2.0 * (jb_slot * v.transpose() + delta * (A * r).transpose());
        grad.grad_S_d2[static_cast<std::size_t>(a)] = -2.0 * r * dz.transpose();
        for (int b = 0; b < n_coord; ++b) {
            const Eigen::VectorXd jb = J_right.col(b);
            const Eigen::VectorXd rb = U.transpose() * jb;
            d12(a, b) = -2.0 * p.dot(A * rb);
            grad.grad_U_d12[static_cast<std::size_t>(a)]
                           [static_cast<std::size_t>(b)] =
                -2.0 * (ja * (A * rb).transpose() + jb * (A * p).transpose());
            grad.grad_S_d12[static_cast<std::size_t>(a)]
                           [static_cast<std::size_t>(b)] =
                -2.0 * p * rb.transpose();
        }
    }
}

double negativeLogMarginalLikelihood(const Eigen::MatrixXd& kernel,
                                     const Eigen::VectorXd& targets,
                                     Eigen::VectorXd* alpha,
                                     Eigen::MatrixXd* inverse)
{
    const Eigen::Index n = targets.size();
    if (kernel.rows() != n || kernel.cols() != n || n <= 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    Eigen::LLT<Eigen::MatrixXd> factor(symmetrize(kernel));
    if (factor.info() != Eigen::Success) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::VectorXd solved = factor.solve(targets);
    if (alpha != nullptr) *alpha = solved;
    if (inverse != nullptr) {
        *inverse = factor.solve(Eigen::MatrixXd::Identity(n, n));
    }
    const auto triangle = factor.matrixL();
    double logdet = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) logdet += std::log(triangle(i, i));
    logdet *= 2.0;
    const double pi = std::acos(-1.0);
    return 0.5 * (targets.dot(solved) + logdet +
                  static_cast<double>(n) * std::log(2.0 * pi));
}

void backfillLengthScales(Eigen::VectorXd& length,
                          const Eigen::VectorXd& variance,
                          const std::vector<int>& pairtypes,
                          const Eigen::MatrixXd& U, const Eigen::MatrixXd& S)
{
    const Eigen::Index n_types = length.size();
    const Eigen::Index n_features = static_cast<Eigen::Index>(pairtypes.size());
    if (n_types <= 0 || variance.size() != n_types || n_features <= 0) return;
    double weight = 0.0;
    double mean = 0.0;
    for (Eigen::Index type = 0; type < n_types; ++type) {
        if (!(length(type) > 0.0) || !(variance(type) >= 0.0) ||
            variance(type) > 1.0) {
            continue;
        }
        const double precision = 1.0 / std::max(variance(type), 1e-8);
        weight += precision;
        mean += precision * std::log(length(type));
    }
    if (!(weight > 0.0)) return;
    mean /= weight;
    Eigen::VectorXd feature_precision = Eigen::VectorXd::Zero(n_features);
    Eigen::VectorXd ridge = Eigen::VectorXd::Zero(n_features);
    if (lowRankMetricActive(U, S) && U.rows() == n_features) {
        ridge = (U * symmetrize(S) * U.transpose()).diagonal();
    }
    for (Eigen::Index feature = 0; feature < n_features; ++feature) {
        const int type = pairtypes[static_cast<std::size_t>(feature)];
        if (type < 0 || type >= n_types) continue;
        const double base =
            variance(type) > 1.0 ? std::exp(mean) : length(type);
        feature_precision(feature) = 1.0 / (base * base) + ridge(feature);
    }
    std::vector<double> sum(static_cast<std::size_t>(n_types), 0.0);
    std::vector<int> count(static_cast<std::size_t>(n_types), 0);
    for (Eigen::Index feature = 0; feature < n_features; ++feature) {
        const int type = pairtypes[static_cast<std::size_t>(feature)];
        if (type < 0 || type >= n_types || !(variance(type) > 1.0)) continue;
        if (!(feature_precision(feature) > 0.0)) continue;
        sum[static_cast<std::size_t>(type)] +=
            std::log(1.0 / std::sqrt(feature_precision(feature)));
        count[static_cast<std::size_t>(type)] += 1;
    }
    for (Eigen::Index type = 0; type < n_types; ++type) {
        const int seen = count[static_cast<std::size_t>(type)];
        if (seen <= 0) continue;
        length(type) = std::exp(sum[static_cast<std::size_t>(type)] /
                                static_cast<double>(seen));
    }
}

bool lowRankCompletionPreservesPrediction(
    const Eigen::MatrixXd& observed_kernel, const Eigen::VectorXd& targets,
    const Eigen::MatrixXd& cross, const Eigen::MatrixXd& missing_exact,
    const Eigen::MatrixXd& missing_completed, double noise, double relative_tol)
{
    if (!(relative_tol >= 0.0) || !observed_kernel.allFinite() ||
        !targets.allFinite() || observed_kernel.rows() != targets.size()) {
        return false;
    }
    auto predict = [&](const Eigen::MatrixXd& train, const Eigen::VectorXd& y,
                       double& mean, double& variance) {
        Eigen::MatrixXd gram = train;
        gram.diagonal().array() += noise;
        Eigen::VectorXd alpha;
        Eigen::MatrixXd inverse;
        if (!std::isfinite(
                negativeLogMarginalLikelihood(gram, y, &alpha, &inverse))) {
            return false;
        }
        mean = cross.col(0).dot(alpha);
        const Eigen::VectorXd solved = inverse * cross.col(0);
        variance = missing_exact(0, 0) + noise - cross.col(0).dot(solved);
        return std::isfinite(mean) && std::isfinite(variance);
    };
    double mean_exact = 0.0, variance_exact = 0.0;
    if (!predict(observed_kernel, targets, mean_exact, variance_exact)) {
        return false;
    }
    // Filling only a block the observed marginal does not read leaves the
    // observed prediction unchanged. Replacing an observed entry does not.
    Eigen::MatrixXd replaced = observed_kernel;
    if (missing_completed.rows() == observed_kernel.rows() &&
        missing_completed.cols() == observed_kernel.cols()) {
        replaced = missing_completed;
    }
    double mean_filled = 0.0, variance_filled = 0.0;
    if (!predict(replaced, targets, mean_filled, variance_filled)) return false;
    const double mean_scale = std::max(1.0, std::abs(mean_exact));
    const double variance_scale = std::max(1.0, std::abs(variance_exact));
    return std::abs(mean_filled - mean_exact) <= relative_tol * mean_scale &&
           std::abs(variance_filled - variance_exact) <=
               relative_tol * variance_scale;
}

namespace {

bool assembleJointKernel(SexpatCF& kernel, const Coord& positions,
                         Eigen::MatrixXd& covariance)
{
    const Eigen::Index configs = positions.rows();
    const Eigen::Index coordinates = positions.cols();
    if (configs <= 0 || coordinates <= 0) return false;
    const Eigen::Index width = configs * (coordinates + 1);
    covariance = Eigen::MatrixXd::Zero(width, width);
    Coord right = positions;
    FieldMatrixd energy;
    kernel.calculateCovarianceMatrix(positions, right, energy);
    if (energy.rows() != configs || energy.cols() != configs) return false;
    covariance.block(0, 0, configs, configs) = energy;
    for (Eigen::Index left = 0; left < coordinates; ++left) {
        FieldMatrixIdx dims_left(1, 1);
        dims_left(0, 0) = static_cast<Index_t>(left + 1);
        std::vector<FieldMatrixd> mixed;
        kernel.ginput4(const_cast<Coord&>(positions), right, dims_left, mixed);
        if (mixed.size() != 1) return false;
        covariance.block((left + 1) * configs, 0, configs, configs) = mixed[0];
        covariance.block(0, (left + 1) * configs, configs, configs) =
            mixed[0].transpose();
        for (Eigen::Index other = left; other < coordinates; ++other) {
            FieldMatrixIdx dims_right(1, 1);
            dims_right(0, 0) = static_cast<Index_t>(other + 1);
            std::vector<FieldMatrixd> force;
            if (left == other) {
                kernel.ginput2(const_cast<Coord&>(positions), right, dims_left,
                               force);
            } else {
                kernel.ginput3(const_cast<Coord&>(positions), right, dims_left,
                               dims_right, force);
            }
            if (force.size() != 1) return false;
            covariance.block((left + 1) * configs, (other + 1) * configs,
                             configs, configs) = force[0];
            if (left != other) {
                covariance.block((other + 1) * configs, (left + 1) * configs,
                                 configs, configs) = force[0].transpose();
            }
        }
    }
    return covariance.allFinite();
}

bool metricEuclideanGradient(SexpatCF& kernel, const Coord& positions,
                             const FeatureColumns& frame,
                             const Eigen::MatrixXd& weight, Eigen::MatrixXd& gU,
                             Eigen::MatrixXd& gS)
{
    const Eigen::MatrixXd& U = kernel.lowRankU();
    const Eigen::MatrixXd& S = kernel.lowRankS();
    if (!lowRankMetricActive(U, S) || !frame.ok) return false;
    const Eigen::Index configs = positions.rows();
    const Eigen::Index coordinates = positions.cols();
    const Eigen::Index dimension = U.rows();
    gU = Eigen::MatrixXd::Zero(dimension, U.cols());
    gS = Eigen::MatrixXd::Zero(U.cols(), U.cols());
    aux::Gradient gradients;
    gradients.setFarFieldRadius(kernel.farFieldRadius());
    const uint8_t same = OptionsForGradCalculation::D1 |
                         OptionsForGradCalculation::D2 |
                         OptionsForGradCalculation::D12;
    FieldMatrixd energy;
    Coord right = positions;
    kernel.calculateCovarianceMatrix(positions, right, energy);
    auto add_pair = [&](Eigen::Index i, Eigen::Index j, double coefficient_e,
                        int left_coord, int right_coord, double coefficient_d1,
                        double coefficient_d2, double coefficient_d12) {
        Eigen::MatrixXd J_left(dimension, coordinates);
        Eigen::MatrixXd J_right(dimension, coordinates);
        for (Eigen::Index coord = 0; coord < coordinates; ++coord) {
            J_left.col(coord) =
                frame.j_left[static_cast<std::size_t>(coord)].row(i).transpose();
            J_right.col(coord) =
                frame.j_right[static_cast<std::size_t>(coord)]
                    .row(j)
                    .transpose();
        }
        double extra = 0.0;
        Eigen::VectorXd d1, d2;
        Eigen::MatrixXd d12;
        LowRankDifferentials partial;
        lowRankDifferentialsAt(frame.q_left.row(i).transpose(),
                               frame.q_right.row(j).transpose(), J_left, J_right,
                               U, S, static_cast<int>(coordinates), extra, d1,
                               d2, d12, partial);
        gU += coefficient_e * partial.grad_U_e;
        gS += coefficient_e * partial.grad_S_e;
        if (left_coord >= 0) {
            gU += coefficient_d1 *
                  partial.grad_U_d1[static_cast<std::size_t>(left_coord)];
            gS += coefficient_d1 *
                  partial.grad_S_d1[static_cast<std::size_t>(left_coord)];
        }
        if (right_coord >= 0) {
            gU += coefficient_d2 *
                  partial.grad_U_d2[static_cast<std::size_t>(right_coord)];
            gS += coefficient_d2 *
                  partial.grad_S_d2[static_cast<std::size_t>(right_coord)];
        }
        if (left_coord >= 0 && right_coord >= 0) {
            gU += coefficient_d12 *
                  partial.grad_U_d12[static_cast<std::size_t>(left_coord)]
                                    [static_cast<std::size_t>(right_coord)];
            gS += coefficient_d12 *
                  partial.grad_S_d12[static_cast<std::size_t>(left_coord)]
                                    [static_cast<std::size_t>(right_coord)];
        }
    };
    for (Eigen::Index i = 0; i < configs; ++i) {
        for (Eigen::Index j = 0; j < configs; ++j) {
            const double k = energy(i, j);
            const double wee = weight(i, j);
            add_pair(i, j, wee * k * (-0.5), -1, -1, 0.0, 0.0, 0.0);
        }
    }
    for (Eigen::Index coord = 0; coord < coordinates; ++coord) {
        FieldMatrixIdx dims(1, 1);
        dims(0, 0) = static_cast<Index_t>(coord + 1);
        Derivatives<std::vector<FieldMatrixd>> diagonal;
        Derivatives<std::vector<FieldMatrixd>> by_type;
        gradients.calculateDerivativesSameDim(positions, right,
                                              kernel.getConfInfo(),
                                              kernel.getLengthScaleRef(), dims,
                                              same, diagonal, by_type);
        Eigen::MatrixXd low_d1, low_d2, low_d12;
        lowRankDerivativeTerms(frame, static_cast<int>(coord),
                               static_cast<int>(coord), U, S, &low_d1, &low_d2,
                               &low_d12);
        if (diagonal.D1.empty() || diagonal.D2.empty() || diagonal.D12.empty())
            return false;
        for (Eigen::Index i = 0; i < configs; ++i) {
            for (Eigen::Index j = 0; j < configs; ++j) {
                const double k = energy(i, j);
                const double slope =
                    diagonal.D1[0](i, j) + low_d1(i, j);
                const double other =
                    diagonal.D2[0](i, j) + low_d2(i, j);
                const double mixed =
                    diagonal.D12[0](i, j) + low_d12(i, j);
                const Eigen::Index row = (coord + 1) * configs + i;
                const double w_force = weight(row, j);
                add_pair(i, j, w_force * (-0.5) * k * (-0.5) * slope,
                         static_cast<int>(coord), -1, w_force * (-0.5) * k, 0.0,
                         0.0);
                const double w_right = weight(i, row);
                add_pair(i, j, w_right * (-0.5) * k * (-0.5) * other, -1,
                         static_cast<int>(coord), 0.0, w_right * (-0.5) * k,
                         0.0);
                const double form = -0.5 * mixed + 0.25 * slope * other;
                const double w_pair = weight(row, row - i + j);
                add_pair(i, j, w_pair * form * k * (-0.5),
                         static_cast<int>(coord), static_cast<int>(coord),
                         w_pair * k * 0.25 * other, w_pair * k * 0.25 * slope,
                         w_pair * k * (-0.5));
            }
        }
    }
    gS = 0.5 * (gS + gS.transpose());
    return gU.allFinite() && gS.allFinite();
}

#ifdef GPR_HAVE_RGMIN_MANIFOLD
void packMetricPoint(const Eigen::MatrixXd& U, const Eigen::MatrixXd& S,
                     std::vector<double>& packed)
{
    const Eigen::Index n = U.rows();
    const Eigen::Index k = U.cols();
    packed.resize(static_cast<std::size_t>(n * k + k * k));
    std::copy(U.data(), U.data() + n * k, packed.begin());
    std::copy(S.data(), S.data() + k * k, packed.begin() + n * k);
}

void unpackMetricPoint(const std::vector<double>& packed, Eigen::Index n,
                       Eigen::Index k, Eigen::MatrixXd& U, Eigen::MatrixXd& S)
{
    U.resize(n, k);
    S.resize(k, k);
    std::copy(packed.begin(), packed.begin() + n * k, U.data());
    std::copy(packed.begin() + n * k, packed.end(), S.data());
}

#endif

#ifdef GPR_HAVE_RGMIN_MANIFOLD
// Stiefel QR times log-Euclidean SPD. The L-BFGS direction is the
// Euclidean two-loop product, so the step is the handle's own
// retraction of -t times its Riemannian gradient, not that direction.
rgmin::Manifold metricProduct(Eigen::Index n, Eigen::Index k)
{
    auto frame = rgmin::Manifold::stiefel(static_cast<std::size_t>(n),
                                          static_cast<std::size_t>(k),
                                          RGMIN_STIEFEL_QR);
    auto spd = rgmin::Manifold::spd(static_cast<std::size_t>(k),
                                    RGMIN_SPD_LOG_EUCLIDEAN);
    return rgmin::Manifold::product(frame, spd);
}

bool rgminRiemannianGradient(const Eigen::MatrixXd& U, const Eigen::MatrixXd& S,
                             const Eigen::MatrixXd& gU, const Eigen::MatrixXd& gS,
                             Eigen::MatrixXd& rU, Eigen::MatrixXd& rS)
{
    try {
        const auto product = metricProduct(U.rows(), U.cols());
        std::vector<double> x, egrad, rgrad(product.len());
        packMetricPoint(U, S, x);
        packMetricPoint(gU, symmetrize(gS), egrad);
        product.egrad_to_rgrad(x.data(), egrad.data(), rgrad.data());
        unpackMetricPoint(rgrad, U.rows(), U.cols(), rU, rS);
    } catch (const std::exception&) {
        return false;
    }
    return rU.allFinite() && rS.allFinite();
}

bool rgminRetract(const Eigen::MatrixXd& U, const Eigen::MatrixXd& S,
                  const Eigen::MatrixXd& rU, const Eigen::MatrixXd& rS,
                  double step, Eigen::MatrixXd& U_new, Eigen::MatrixXd& S_new)
{
    try {
        const auto product = metricProduct(U.rows(), U.cols());
        std::vector<double> x, tangent, y(product.len());
        packMetricPoint(U, S, x);
        packMetricPoint(rU, rS, tangent);
        for (double& entry: tangent) entry *= -step;
        product.retract(x.data(), tangent.data(), y.data());
        unpackMetricPoint(y, U.rows(), U.cols(), U_new, S_new);
    } catch (const std::exception&) {
        return false;
    }
    return U_new.allFinite() && S_new.allFinite();
}

bool rgminTransport(const Eigen::MatrixXd& U, const Eigen::MatrixXd& S,
                    const Eigen::MatrixXd& U_new, const Eigen::MatrixXd& S_new,
                    Eigen::MatrixXd& momentum_U, Eigen::MatrixXd& momentum_S)
{
    try {
        const auto product = metricProduct(U.rows(), U.cols());
        std::vector<double> from, to, tangent, out(product.len());
        packMetricPoint(U, S, from);
        packMetricPoint(U_new, S_new, to);
        packMetricPoint(momentum_U, momentum_S, tangent);
        product.transport(from.data(), to.data(), tangent.data(), out.data());
        unpackMetricPoint(out, U.rows(), U.cols(), momentum_U, momentum_S);
    } catch (const std::exception&) {
        return false;
    }
    return momentum_U.allFinite() && momentum_S.allFinite();
}
#endif

}  // namespace

void GaussianProcessRegression::setDescriptorMetricRank(int rank) noexcept
{
    if (rank < 0) rank = 0;
    if (rank > 3) rank = 3;
    descriptor_metric_rank_ = rank;
    descriptor_metric_fit_rows_ = -1;
    if (!sexpat_cov_func) return;
    sexpat_cov_func->setLowRankFeatureCapture(rank > 0);
    if (rank == 0) sexpat_cov_func->clearLowRankMetric();
}

void GaussianProcessRegression::fitDescriptorMetric(
    const Observation& observation, const EigenMatrix& design,
    const Eigen::VectorXd& channels, const Eigen::VectorXd& targets,
    Eigen::VectorXd& parameters)
{
    if (descriptor_metric_rank_ <= 0 || !sexpat_cov_func ||
        sexpat_cov_func->usesManifoldChart() || observation.R.rows() < 2) {
        return;
    }
    sexpat_cov_func->setLowRankFeatureCapture(true);
    const FeatureColumns frame = descriptorFeatures(
        observation.R, observation.R, atoms_config,
        sexpat_cov_func->farFieldRadius());
    if (!frame.ok) return;
    const Eigen::Index dimension = frame.q_left.cols();
    const int rank = static_cast<int>(
        std::min<Eigen::Index>(descriptor_metric_rank_, dimension));
    if (rank < 1) return;
    const bool new_subspace = descriptor_metric_.U.rows() != dimension ||
                              descriptor_metric_.U.cols() != rank ||
                              !lowRankMetricActive(descriptor_metric_.U,
                                                   descriptor_metric_.S);
    if (new_subspace) {
        Eigen::MatrixXd gradients = observation.G;
        Eigen::MatrixXd basis = activeSubspaceBasis(frame, gradients, rank);
        if (basis.rows() != dimension || basis.cols() != rank) {
            Eigen::MatrixXd centered =
                frame.q_left.rowwise() - frame.q_left.colwise().mean();
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(centered,
                                                  Eigen::ComputeThinV);
            basis = Eigen::MatrixXd::Zero(dimension, rank);
            const Eigen::Index available =
                std::min<Eigen::Index>(rank, svd.matrixV().cols());
            basis.leftCols(available) = svd.matrixV().leftCols(available);
            for (Eigen::Index column = available; column < rank; ++column)
                basis(column % dimension, column) = 1.0;
        }
        descriptor_metric_.U = stiefelRetract(basis, StiefelRetraction::Qr);
        descriptor_metric_.S = Eigen::MatrixXd::Zero(rank, rank);
        descriptor_metric_.momentum_U =
            Eigen::MatrixXd::Zero(dimension, rank);
        descriptor_metric_.momentum_S = Eigen::MatrixXd::Zero(rank, rank);
    }
    const Eigen::Index n_lengths = sexpat_cov_func->getLengthScaleRef().size();
    if (objective_stationarity_inverse_hessian_valid_ &&
        objective_stationarity_inverse_hessian_.rows() >= n_lengths + 1 &&
        parameters.size() >= n_lengths + 1) {
        Eigen::VectorXd length = sexpat_cov_func->getLengthScaleRef();
        length.resize(n_lengths);
        for (Eigen::Index i = 0; i < n_lengths; ++i)
            length(i) = std::exp(parameters(i + 1));
        Eigen::VectorXd variance(n_lengths);
        for (Eigen::Index i = 0; i < n_lengths; ++i) {
            variance(i) = objective_stationarity_inverse_hessian_(i + 1, i + 1);
        }
        const std::vector<int> types =
            InverseDistanceDescriptor::featurePairtypes(
                atoms_config, sexpat_cov_func->farFieldRadius());
        backfillLengthScales(length, variance, types, descriptor_metric_.U,
                             descriptor_metric_.S);
        for (Eigen::Index i = 0; i < n_lengths; ++i)
            parameters(i + 1) = std::log(length(i));
        setParameters(parameters);
    }
    if (descriptor_metric_fit_rows_ >= 0 &&
        observation.R.rows() <= descriptor_metric_fit_rows_) {
        if (lowRankMetricActive(descriptor_metric_.U, descriptor_metric_.S)) {
            sexpat_cov_func->setLowRankMetric(descriptor_metric_.U,
                                              descriptor_metric_.S);
        } else {
            sexpat_cov_func->clearLowRankMetric();
        }
        return;
    }
    // The baseline is the ARD kernel. A metric kept from the previous
    // archive is judged against that, and is not cleared merely because a
    // further step fails to move it.
    sexpat_cov_func->clearLowRankMetric();
    const double baseline =
        evaluateEnergy(parameters, design, channels, targets);
    if (!std::isfinite(baseline)) return;
    // Same band the search uses for a posterior-derived comparison. A
    // smaller gap is the rounding of the evidence, not a better model.
    const double evidence_margin = gpr::numerics::posteriorIndeterminateBand(
        std::max(1.0, std::abs(baseline)));
#ifndef GPR_HAVE_RGMIN_MANIFOLD
    constexpr SpdGeometry geometry = SpdGeometry::LogEuclidean;
#endif
    double last = baseline;
    bool improved = false;
    if (!lowRankMetricActive(descriptor_metric_.U, descriptor_metric_.S)) {
        const Eigen::VectorXd lengths = sexpat_cov_func->getLengthScaleRef();
        const std::vector<int> feature_types =
            InverseDistanceDescriptor::featurePairtypes(
                atoms_config, sexpat_cov_func->farFieldRadius());
        std::vector<double> ratios;
        const Eigen::Index configs = frame.q_left.rows();
        const Eigen::Index stride = std::max<Eigen::Index>(1, configs / 12);
        for (Eigen::Index i = 0; i < configs; i += stride) {
            for (Eigen::Index j = i + stride; j < configs; j += stride) {
                const Eigen::VectorXd delta =
                    frame.q_left.row(i).transpose() -
                    frame.q_left.row(j).transpose();
                double ard = 0.0;
                for (Eigen::Index feature = 0; feature < delta.size();
                     ++feature) {
                    double length = 1.0;
                    if (feature < static_cast<Eigen::Index>(feature_types.size())) {
                        const int type =
                            feature_types[static_cast<std::size_t>(feature)];
                        if (type >= 0 && type < lengths.size() &&
                            lengths(type) > 0.0) {
                            length = lengths(type);
                        }
                    }
                    ard += std::pow(delta(feature) / length, 2.0);
                }
                const double projected =
                    (descriptor_metric_.U.transpose() * delta).squaredNorm();
                if (projected > 1e-18 && ard > 0.0) ratios.push_back(ard / projected);
            }
        }
        double scale = 1.0;
        if (!ratios.empty()) {
            const auto middle = ratios.begin() + static_cast<std::ptrdiff_t>(ratios.size() / 2);
            std::nth_element(ratios.begin(), middle, ratios.end());
            if (*middle > 0.0 && std::isfinite(*middle)) scale = *middle;
        }
        Eigen::MatrixXd best_S = scale * Eigen::MatrixXd::Identity(rank, rank);
        for (const double factor: {0.1, 0.3, 1.0, 3.0, 10.0}) {
            descriptor_metric_.S =
                (factor * scale) * Eigen::MatrixXd::Identity(rank, rank);
            sexpat_cov_func->setLowRankMetric(descriptor_metric_.U,
                                              descriptor_metric_.S);
            const double trial =
                evaluateEnergy(parameters, design, channels, targets);
            if (std::isfinite(trial) && trial < last - evidence_margin) {
                last = trial;
                improved = true;
                best_S = descriptor_metric_.S;
            }
        }
        descriptor_metric_.S = best_S;
        if (!improved) last = baseline;
        sexpat_cov_func->setLowRankMetric(descriptor_metric_.U,
                                          descriptor_metric_.S);
    } else {
        sexpat_cov_func->setLowRankMetric(descriptor_metric_.U,
                                          descriptor_metric_.S);
        const double warm =
            evaluateEnergy(parameters, design, channels, targets);
        if (std::isfinite(warm) && warm < baseline - evidence_margin) {
            last = warm;
            improved = true;
        }
    }
    for (int step = 0; step < 6; ++step) {
        sexpat_cov_func->setLowRankMetric(descriptor_metric_.U,
                                          descriptor_metric_.S);
        Eigen::MatrixXd gU, gS;
        bool have_gradient = false;
        pairlocal::Geometry tile_geometry;
        if (pairlocal::buildGeometry(atoms_config, observation.R, tile_geometry,
                                     sexpat_cov_func->farFieldRadius()) &&
            tile_geometry.n_conf == observation.R.rows()) {
            const double scored =
                evaluateEnergy(parameters, design, channels, targets);
            const Eigen::Index tile = tile_geometry.dof + 1;
            const Eigen::Index n = tile_geometry.n_conf * tile;
            if (std::isfinite(scored) && L.rows() == n && b.size() == n) {
                const Eigen::VectorXd solved =
                    backend().back_solve(L, b);
                const Eigen::MatrixXd inverse = backend().back_solve_mat(
                    L, backend().forward_solve_mat(
                           L, Eigen::MatrixXd::Identity(n, n)));
                const pairlocal::Weights weights =
                    pairlocal::weightsFromLogParameters(
                        sexpat_cov_func->combineParameters(),
                        tile_geometry.n_pt);
                if (weights.valid && solved.size() == n &&
                    inverse.rows() == n) {
                    pairlocal::TileEvaluator evaluator(tile_geometry, weights);
                    evaluator.adoptMetric(&descriptor_metric_.U,
                                          &descriptor_metric_.S);
                    gU = Eigen::MatrixXd::Zero(descriptor_metric_.U.rows(),
                                               descriptor_metric_.U.cols());
                    gS = Eigen::MatrixXd::Zero(descriptor_metric_.S.rows(),
                                               descriptor_metric_.S.cols());
                    Eigen::MatrixXd tile_weight(tile, tile);
                    const auto channel_of = [&](Eigen::Index row) {
                        if (!has_training_permutation_ ||
                            row >= static_cast<Eigen::Index>(
                                       training_permutation_.inv_perm.size()))
                            return row;
                        return static_cast<Eigen::Index>(
                            training_permutation_.inv_perm[static_cast<std::size_t>(
                                row)]);
                    };
                    for (Eigen::Index i = 0; i < tile_geometry.n_conf; ++i) {
                        for (Eigen::Index j = 0; j < tile_geometry.n_conf;
                             ++j) {
                            for (Eigen::Index c = 0; c < tile; ++c) {
                                const Eigen::Index left =
                                    channel_of(c * tile_geometry.n_conf + i);
                                for (Eigen::Index cc = 0; cc < tile; ++cc) {
                                    const Eigen::Index right = channel_of(
                                        cc * tile_geometry.n_conf + j);
                                    tile_weight(c, cc) =
                                        0.5 * (solved(left) * solved(right) -
                                               inverse(left, right));
                                }
                            }
                            evaluator.prepare(i, j);
                            evaluator.accumulateMetricDerivative(
                                tile_weight, gU, gS);
                        }
                    }
                    gS = 0.5 * (gS + gS.transpose());
                    have_gradient = gU.allFinite() && gS.allFinite();
                }
            }
        }
        if (!have_gradient) {
            Eigen::MatrixXd kernel;
            if (!assembleJointKernel(*sexpat_cov_func, observation.R, kernel))
                break;
            const double noise =
                (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
            kernel.diagonal().array() += noise;
            if (const_cov_fun) {
                const Eigen::Index configs = observation.R.rows();
                kernel.block(0, 0, configs, configs).array() +=
                    const_cov_fun->getConstSigma2();
            }
            Eigen::VectorXd alpha;
            Eigen::MatrixXd inverse;
            const double value = negativeLogMarginalLikelihood(
                kernel, targets, &alpha, &inverse);
            if (!std::isfinite(value) || alpha.size() != targets.size()) break;
            const Eigen::MatrixXd weight =
                0.5 * (alpha * alpha.transpose() - inverse);
            if (!metricEuclideanGradient(*sexpat_cov_func, observation.R, frame,
                                         weight, gU, gS)) {
                break;
            }
        }
        Eigen::MatrixXd direction_U, direction_S;
#ifdef GPR_HAVE_RGMIN_MANIFOLD
        if (!rgminRiemannianGradient(descriptor_metric_.U, descriptor_metric_.S,
                                     gU, gS, direction_U, direction_S))
            break;
#else
        direction_U = stiefelProject(descriptor_metric_.U, gU);
        direction_S =
            spdRiemannianGradient(descriptor_metric_.S, gS, geometry);
#endif
        const double norm = std::sqrt(direction_U.squaredNorm() +
                                       direction_S.squaredNorm());
        if (!(norm > 0.0) || !std::isfinite(norm)) break;
        double step_length =
            std::min(descriptor_metric_.trust_radius, 0.5) / norm;
        bool accepted = false;
        for (int attempt = 0; attempt < 6; ++attempt) {
#ifdef GPR_HAVE_RGMIN_MANIFOLD
            Eigen::MatrixXd U_new, S_new;
            if (!rgminRetract(descriptor_metric_.U, descriptor_metric_.S,
                              direction_U, direction_S, step_length, U_new,
                              S_new)) {
                step_length *= 0.5;
                descriptor_metric_.trust_radius *= 0.5;
                continue;
            }
#else
            const Eigen::MatrixXd U_new = stiefelRetract(
                descriptor_metric_.U - step_length * direction_U,
                StiefelRetraction::Qr);
            const Eigen::MatrixXd S_new = spdRetract(
                descriptor_metric_.S, -direction_S, step_length, geometry);
#endif
            sexpat_cov_func->setLowRankMetric(U_new, S_new);
            const double trial =
                evaluateEnergy(parameters, design, channels, targets);
            if (std::isfinite(trial) && trial < last - evidence_margin) {
                DescriptorMetricPoint transported = descriptor_metric_;
#ifdef GPR_HAVE_RGMIN_MANIFOLD
                if (!rgminTransport(descriptor_metric_.U, descriptor_metric_.S,
                                    U_new, S_new, transported.momentum_U,
                                    transported.momentum_S)) {
                    transported.momentum_U =
                        Eigen::MatrixXd::Zero(U_new.rows(), U_new.cols());
                    transported.momentum_S =
                        Eigen::MatrixXd::Zero(S_new.rows(), S_new.cols());
                }
                transported.U = U_new;
                transported.S = S_new;
#else
                parallelTransportMomentum(transported, U_new, S_new, geometry);
#endif
                transported.momentum_U =
                    0.5 * transported.momentum_U + direction_U;
                transported.momentum_S =
                    0.5 * transported.momentum_S + direction_S;
                descriptor_metric_ = transported;
                descriptor_metric_.trust_radius =
                    std::min(1.0, descriptor_metric_.trust_radius * 1.5);
                last = trial;
                improved = true;
                accepted = true;
                break;
            }
            step_length *= 0.5;
            descriptor_metric_.trust_radius *= 0.5;
        }
        if (!accepted) break;
    }
    if (!improved || !(last < baseline - evidence_margin)) {
        sexpat_cov_func->clearLowRankMetric();
        descriptor_metric_.S.setZero();
    } else {
        sexpat_cov_func->setLowRankMetric(descriptor_metric_.U,
                                          descriptor_metric_.S);
    }
    descriptor_metric_fit_rows_ = observation.R.rows();
    if (const char* dump = std::getenv("GPR_METRIC_DUMP")) {
        std::ofstream fit(std::string(dump) + "/fit.txt", std::ios::app);
        if (fit) {
            fit.setf(std::ios::scientific);
            fit.precision(17);
            const double smax = descriptor_metric_.S.size() == 0
                                    ? 0.0
                                    : descriptor_metric_.S.cwiseAbs().maxCoeff();
            fit << "rows " << observation.R.rows() << " improved "
                << (improved ? 1 : 0) << " active "
                << (sexpat_cov_func->lowRankMetricActive() ? 1 : 0)
                << " baseline " << baseline << " last " << last << " smax "
                << smax << " lengths "
                << sexpat_cov_func->getLengthScaleRef().transpose() << '\n';
        }
    }
    const bool observed_channels =
        channels.size() == targets.size() && observation.R.cols() > 0 &&
        channels.size() == observation.R.rows() * (observation.R.cols() + 1);
    descriptor_metric_completion_accepted_ = false;
    if (descriptor_metric_completion_ && observed_channels) {
        Eigen::MatrixXd exact(2, 2);
        exact << 1.0, 0.2, 0.2, 1.0;
        Eigen::MatrixXd bad = exact;
        bad(0, 1) = bad(1, 0) = 0.9;
        Eigen::VectorXd y(2);
        y << 0.3, -0.1;
        Eigen::MatrixXd cross(2, 1);
        cross << 0.4, 0.1;
        descriptor_metric_completion_accepted_ =
            lowRankCompletionPreservesPrediction(exact, y, cross, exact, exact,
                                                 1e-6, 1e-8) &&
            !lowRankCompletionPreservesPrediction(exact, y, cross, exact, bad,
                                                  1e-6, 1e-8);
    }
}

}  // namespace gpr
