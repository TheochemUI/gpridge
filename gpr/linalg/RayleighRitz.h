// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_LINALG_RAYLEIGHRITZ_H_
#define GPR_LINALG_RAYLEIGHRITZ_H_

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace gpr {
namespace linalg {

struct RayleighRitzOptions {
    Eigen::Index max_subspace = 0;
    double relative_residual_tolerance =
        std::sqrt(std::numeric_limits<double>::epsilon());
    double eigenvalue_relative_residual_tolerance = 0.0;
    double eigenvector_angle_tolerance = 0.0;
    double separation_lower_bound = 0.0;
    bool allow_full_subspace_fallback = true;
};

struct RayleighRitzResult {
    bool converged = false;
    Eigen::VectorXd eigenvector;
    double eigenvalue = std::numeric_limits<double>::quiet_NaN();
    std::size_t matvecs = 0;
    Eigen::Index basis_size = 0;
    double residual_norm = std::numeric_limits<double>::infinity();
};

namespace detail {

inline double orthogonalizationTolerance(const Eigen::Index dimension)
{
    return std::sqrt(std::numeric_limits<double>::epsilon()) *
           std::sqrt(static_cast<double>(std::max<Eigen::Index>(dimension, 1)));
}

inline bool finiteVector(const Eigen::VectorXd& x)
{
    return x.size() > 0 && x.allFinite();
}

}  // namespace detail

/// @brief Orthonormal basis of the orthogonal complement of the columns of
/// @p span, which must be linearly independent.
///
/// The trailing columns of the Householder factor of `span`; an empty span
/// has the identity as its complement.
inline Eigen::MatrixXd orthonormalComplement(const Eigen::MatrixXd& span)
{
    const Eigen::Index rest =
        std::max<Eigen::Index>(span.rows() - span.cols(), 0);
    Eigen::MatrixXd complement = Eigen::MatrixXd::Zero(span.rows(), rest);
    if (rest == 0) return complement;
    complement.bottomRows(rest).setIdentity();
    if (span.cols() == 0) return complement;
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(span);
    return qr.householderQ() * complement;
}

/// @brief Solves the Jacobi-Davidson correction KKT system
///   [ A - theta I   U ][ t     ] = [ -r ]
///   [ U^T           0 ][ alpha ]   [  0 ]
/// for the correction t orthogonal to every column of U.
///
/// U holds the columns of @p span, scaled to unit length: the Ritz vector
/// alone, or every direction measured so far, which leaves the correction
/// outside the measured span. @p alpha receives one multiplier per column.
/// Davidson's subspace expansion doi:10.1016/0021-9991(75)90065-0 and
/// Jacobi-Davidson doi:10.1137/S0895479894270427 are used in Sella's partial
/// Hessian diagonalization doi:10.1021/acs.jctc.9b00869.
inline bool jacobiDavidsonCorrection(
    const Eigen::MatrixXd& A, const double theta,
    const Eigen::VectorXd& residual,
    const Eigen::Ref<const Eigen::MatrixXd>& span, Eigen::VectorXd& correction,
    double* alpha = nullptr)
{
    const Eigen::Index n = A.rows();
    const Eigen::Index k = span.cols();
    correction.resize(0);
    if (n <= 0 || A.cols() != n || residual.size() != n || span.rows() != n ||
        k == 0 || k > n || !A.allFinite() || !residual.allFinite() ||
        !span.allFinite() || !std::isfinite(theta))
        return false;

    Eigen::MatrixXd unit = span;
    for (Eigen::Index column = 0; column < k; ++column) {
        const double norm = unit.col(column).norm();
        if (norm <= detail::orthogonalizationTolerance(n)) return false;
        unit.col(column) /= norm;
    }

    Eigen::MatrixXd kkt = Eigen::MatrixXd::Zero(n + k, n + k);
    kkt.topLeftCorner(n, n) = A - theta * Eigen::MatrixXd::Identity(n, n);
    kkt.topRightCorner(n, k) = unit;
    kkt.bottomLeftCorner(k, n) = unit.transpose();

    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n + k);
    rhs.head(n) = -residual;

    Eigen::FullPivLU<Eigen::MatrixXd> lu(kkt);
    const Eigen::VectorXd solution = lu.solve(rhs);
    if (solution.size() != n + k || !solution.allFinite()) return false;

    const double backward_scale =
        std::max({1.0, rhs.norm(), kkt.norm() * solution.norm()});
    const double backward_error = (kkt * solution - rhs).norm();
    const double backward_tolerance =
        detail::orthogonalizationTolerance(n + k) * backward_scale;
    if (backward_error > backward_tolerance) return false;

    correction = solution.head(n);
    if (alpha != nullptr)
        Eigen::Map<Eigen::VectorXd>(alpha, k) = solution.tail(k);
    return correction.allFinite();
}

template <class Apply>
RayleighRitzResult lowestEigenpairRayleighRitz(const Eigen::Index dimension,
                                               Apply&& apply,
                                               const Eigen::VectorXd& seed,
                                               RayleighRitzOptions options)
{
    RayleighRitzResult result;
    result.eigenvector =
        Eigen::VectorXd::Zero(std::max<Eigen::Index>(dimension, 0));
    if (dimension <= 0) return result;

    Eigen::Index max_subspace = options.max_subspace;
    if (max_subspace <= 0) max_subspace = dimension;
    max_subspace = std::clamp<Eigen::Index>(max_subspace, 1, dimension);

    const double orth_tol = detail::orthogonalizationTolerance(dimension);
    std::vector<Eigen::VectorXd> basis;
    std::vector<Eigen::VectorXd> applied_basis;
    basis.reserve(static_cast<std::size_t>(max_subspace));
    applied_basis.reserve(static_cast<std::size_t>(max_subspace));
    Eigen::VectorXd current_residual = Eigen::VectorXd::Zero(dimension);

    auto append_basis = [&](Eigen::VectorXd q) -> bool {
        if (q.size() != dimension || !q.allFinite()) return false;
        for (const Eigen::VectorXd& v: basis)
            q -= v.dot(q) * v;
        const double norm = q.norm();
        if (!std::isfinite(norm) || !(norm > orth_tol)) return false;
        q /= norm;
        if (!q.allFinite()) return false;
        basis.push_back(q);
        return true;
    };

    auto apply_pending_vectors = [&]() -> bool {
        while (applied_basis.size() < basis.size()) {
            Eigen::VectorXd Av;
            if (!apply(basis[applied_basis.size()], Av) ||
                Av.size() != dimension || !Av.allFinite())
                return false;
            applied_basis.push_back(std::move(Av));
            ++result.matvecs;
        }
        return true;
    };

    auto solve_current_subspace = [&]() -> bool {
        if (!apply_pending_vectors()) return false;
        const Eigen::Index k_dim = static_cast<Eigen::Index>(basis.size());
        if (k_dim <= 0) return false;

        Eigen::MatrixXd T = Eigen::MatrixXd::Zero(k_dim, k_dim);
        for (Eigen::Index i = 0; i < k_dim; ++i) {
            for (Eigen::Index j = 0; j <= i; ++j) {
                const double value = basis[static_cast<std::size_t>(i)].dot(
                    applied_basis[static_cast<std::size_t>(j)]);
                T(i, j) = value;
                T(j, i) = value;
            }
        }
        T = (0.5 * (T + T.transpose())).eval();

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(T);
        if (es.info() != Eigen::Success || es.eigenvectors().cols() == 0)
            return false;

        const Eigen::VectorXd y = es.eigenvectors().col(0);
        const double candidate = es.eigenvalues()(0);
        if (!std::isfinite(candidate) || !y.allFinite()) return false;
        Eigen::VectorXd mode = Eigen::VectorXd::Zero(dimension);
        Eigen::VectorXd A_mode = Eigen::VectorXd::Zero(dimension);
        for (Eigen::Index i = 0; i < k_dim; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            mode += y(i) * basis[idx];
            A_mode += y(i) * applied_basis[idx];
        }

        const double mode_norm = mode.norm();
        if (!std::isfinite(mode_norm) || !(mode_norm > orth_tol)) return false;
        Eigen::VectorXd eigenvector = mode / mode_norm;
        A_mode /= mode_norm;
        if (!eigenvector.allFinite() || !A_mode.allFinite()) return false;
        result.eigenvalue = candidate;
        result.eigenvector = eigenvector;

        Eigen::VectorXd residual =
            A_mode - result.eigenvalue * result.eigenvector;
        result.residual_norm = residual.norm();
        for (const Eigen::VectorXd& v: basis)
            residual -= v.dot(residual) * v;
        result.basis_size = k_dim;
        current_residual = residual;

        double residual_tol = 0.0;
        if (std::isfinite(options.relative_residual_tolerance) &&
            options.relative_residual_tolerance > 0.0) {
            residual_tol = options.relative_residual_tolerance *
                           std::max(1.0, std::abs(result.eigenvalue));
        }
        if (std::isfinite(options.eigenvalue_relative_residual_tolerance) &&
            options.eigenvalue_relative_residual_tolerance > 0.0) {
            residual_tol = std::max(
                residual_tol, options.eigenvalue_relative_residual_tolerance *
                                  std::abs(result.eigenvalue));
        }
        if (std::isfinite(options.separation_lower_bound) &&
            options.separation_lower_bound > 0.0 &&
            std::isfinite(options.eigenvector_angle_tolerance) &&
            options.eigenvector_angle_tolerance > 0.0) {
            residual_tol =
                std::max(residual_tol, options.eigenvector_angle_tolerance *
                                           options.separation_lower_bound);
        }
        if (k_dim > 1 && std::isfinite(options.eigenvector_angle_tolerance) &&
            options.eigenvector_angle_tolerance > 0.0) {
            const double ritz_gap = es.eigenvalues()(1) - result.eigenvalue;
            if (std::isfinite(ritz_gap) && ritz_gap > 0.0)
                residual_tol =
                    std::max(residual_tol,
                             options.eigenvector_angle_tolerance * ritz_gap);
        }

        result.converged = std::isfinite(result.residual_norm) &&
                           result.residual_norm <= residual_tol;
        return true;
    };

    if (!append_basis(seed)) {
        Eigen::VectorXd unit = Eigen::VectorXd::Zero(dimension);
        unit(0) = 1.0;
        if (!append_basis(unit)) return result;
    }

    while (static_cast<Eigen::Index>(basis.size()) <= max_subspace) {
        if (!solve_current_subspace()) return result;
        if (result.converged) return result;
        if (static_cast<Eigen::Index>(basis.size()) >= max_subspace) break;
        if (!append_basis(current_residual)) break;
    }

    if (!options.allow_full_subspace_fallback) return result;

    basis.reserve(static_cast<std::size_t>(dimension));
    applied_basis.reserve(static_cast<std::size_t>(dimension));
    for (Eigen::Index i = 0;
         i < dimension && static_cast<Eigen::Index>(basis.size()) < dimension;
         ++i) {
        Eigen::VectorXd unit = Eigen::VectorXd::Zero(dimension);
        unit(i) = 1.0;
        append_basis(unit);
    }
    if (static_cast<Eigen::Index>(basis.size()) != dimension) return result;

    if (!solve_current_subspace()) return result;
    result.converged = result.eigenvector.size() == dimension &&
                       result.eigenvector.allFinite() &&
                       std::isfinite(result.eigenvalue) &&
                       std::isfinite(result.residual_norm);
    return result;
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_RAYLEIGHRITZ_H_
