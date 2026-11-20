// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Krylov.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "DeviceAlgebra.h"

namespace gpr::linalg::linop {

namespace {

std::uint64_t splitmix64(std::uint64_t& state)
{
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double unitOpen(std::uint64_t bits)
{
    return (static_cast<double>(bits >> 11) + 0.5) * 0x1.0p-53;
}

}  // namespace

#if defined(GPR_LINALG_KOKKOS)
BatchSolve batchConjugateGradientsOnDevice(
    const SymmetricOperator& K, const PivotedCholeskyPreconditioner& P,
    const Eigen::MatrixXd& B, const BatchSolveSettings& settings);
#endif

BatchSolve batchConjugateGradients(const SymmetricOperator& K,
                                   const PivotedCholeskyPreconditioner& P,
                                   const Eigen::MatrixXd& B,
                                   const BatchSolveSettings& settings)
{
#if defined(GPR_LINALG_KOKKOS)
    return batchConjugateGradientsOnDevice(K, P, B, settings);
#else
    const Eigen::Index n = B.rows(), m = B.cols();
    if (K.order() != n || P.order() != n || settings.tolerance.size() != m)
        throw std::invalid_argument("batch CG dimension mismatch");
    BatchSolve out;
    out.X = Eigen::MatrixXd::Zero(n, m);
    out.step.assign(static_cast<std::size_t>(m), {});
    out.update.assign(static_cast<std::size_t>(m), {});
    Eigen::MatrixXd R = B;
    Eigen::MatrixXd Z = P.solve(R);
    Eigen::MatrixXd D = Z;
    Eigen::VectorXd rz = (R.array() * Z.array()).colwise().sum().transpose();
    out.initial_norm = rz;
    out.residual_norm = R.colwise().norm().transpose();
    std::vector<bool> active(static_cast<std::size_t>(m));
    for (Eigen::Index j = 0; j < m; ++j)
        active[static_cast<std::size_t>(j)] =
            out.residual_norm(j) > settings.tolerance(j);
    const double per_iteration = K.applyFlops(m) + P.solveFlops(m) +
                                 10.0 * static_cast<double>(n * m);
    out.flops = P.solveFlops(m);
    Eigen::MatrixXd KD;
    for (;;) {
        bool any = false;
        for (const bool a : active) any = any || a;
        if (!any) {
            out.converged = true;
            break;
        }
        // CG is exact in at most n steps. Past that the step list is no
        // longer a Lanczos basis and the quadrature matrix is the wrong size.
        // A caller can stop sooner: a short basis is the quadrature, and a
        // residual that is still large says the preconditioner needs rank.
        const Eigen::Index step_cap =
            std::min(n, std::max(Eigen::Index{0}, settings.max_iterations));
        if (out.iterations >= step_cap) break;
        if (out.flops + per_iteration > settings.flop_budget) {
            out.budget_exhausted = true;
            break;
        }
        K.apply(D, KD);
        out.flops += per_iteration;
        ++out.iterations;
        for (Eigen::Index j = 0; j < m; ++j) {
            const auto s = static_cast<std::size_t>(j);
            if (!active[s]) continue;
            const double curvature = D.col(j).dot(KD.col(j));
            if (!(curvature > 0.0)) {
                active[s] = false;
                out.residual_norm(j) = std::numeric_limits<double>::infinity();
                continue;
            }
            const double a = rz(j) / curvature;
            out.X.col(j).noalias() += a * D.col(j);
            R.col(j).noalias() -= a * KD.col(j);
            out.step[s].push_back(a);
            out.residual_norm(j) = R.col(j).norm();
            if (out.residual_norm(j) <= settings.tolerance(j)) {
                active[s] = false;
                continue;
            }
        }
        Z = P.solve(R);
        for (Eigen::Index j = 0; j < m; ++j) {
            const auto s = static_cast<std::size_t>(j);
            if (!active[s]) continue;
            const double rz_new = R.col(j).dot(Z.col(j));
            const double b = rz_new / rz(j);
            rz(j) = rz_new;
            out.update[s].push_back(b);
            D.col(j) = Z.col(j) + b * D.col(j);
        }
    }
    for (Eigen::Index j = 0; j < m; ++j)
        if (!(out.residual_norm(j) <= settings.tolerance(j)))
            out.converged = false;
    return out;
#endif
}

namespace {

template <typename F>
double lanczosQuadrature(const BatchSolve& solve, Eigen::Index column, F f)
{
    const auto s = static_cast<std::size_t>(column);
    const auto& a = solve.step[s];
    const auto& b = solve.update[s];
    const Eigen::Index k = static_cast<Eigen::Index>(a.size());
    if (k == 0) return std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd diagonal(k);
    Eigen::VectorXd off(std::max<Eigen::Index>(k - 1, 0));
    for (Eigen::Index i = 0; i < k; ++i) {
        const auto u = static_cast<std::size_t>(i);
        diagonal(i) = 1.0 / a[u];
        if (i > 0) diagonal(i) += b[u - 1] / a[u - 1];
        if (i + 1 < k) off(i) = std::sqrt(b[u]) / a[u];
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen;
    // The quadrature needs the squared first row of the eigenvectors, the
    // Gauss weights. Forming the whole eigenvector matrix is only cheap
    // while the Lanczos basis stays short; past that, eigenvalues and the
    // three-term recurrence give the same weights.
    constexpr Eigen::Index kExplicitEigenvectors = 256;
    Eigen::VectorXd weights(k);
    if (k <= kExplicitEigenvectors) {
        eigen.computeFromTridiagonal(diagonal, off, Eigen::ComputeEigenvectors);
        if (eigen.info() != Eigen::Success ||
            !(eigen.eigenvalues().array() > 0.0).all())
            return std::numeric_limits<double>::quiet_NaN();
        weights = eigen.eigenvectors().row(0).transpose().cwiseAbs2();
    } else {
        eigen.computeFromTridiagonal(diagonal, off, Eigen::EigenvaluesOnly);
        if (eigen.info() != Eigen::Success ||
            !(eigen.eigenvalues().array() > 0.0).all())
            return std::numeric_limits<double>::quiet_NaN();
        for (Eigen::Index i = 0; i < k; ++i) {
            long double prev = 0.0L;
            long double curr = 1.0L;
            long double mass = 1.0L;
            const long double lambda = eigen.eigenvalues()(i);
            bool split = false;
            for (Eigen::Index j = 0; j + 1 < k; ++j) {
                const long double beta = off(j);
                if (!(fabsl(beta) > 0.0L)) {
                    split = true;
                    break;
                }
                const long double left =
                    j == 0 ? 0.0L : static_cast<long double>(off(j - 1)) * prev;
                const long double next =
                    ((lambda - static_cast<long double>(diagonal(j))) * curr -
                     left) /
                    beta;
                prev = curr;
                curr = next;
                mass += curr * curr;
                if (mass > 1.0e300L) {
                    mass *= 1.0e-300L;
                    prev *= 1.0e-150L;
                    curr *= 1.0e-150L;
                }
            }
            if (split || !(mass > 0.0L) ||
                !std::isfinite(static_cast<double>(mass)))
                return std::numeric_limits<double>::quiet_NaN();
            weights(i) = static_cast<double>(1.0L / mass);
        }
    }
    double sum = 0.0;
    for (Eigen::Index i = 0; i < k; ++i)
        sum += weights(i) * f(eigen.eigenvalues()(i));
    return solve.initial_norm(column) * sum;
}

}  // namespace

double lanczosLogQuadrature(const BatchSolve& solve, Eigen::Index column)
{
    const auto s = static_cast<std::size_t>(column);
    if (s < solve.device_log.size() && std::isfinite(solve.device_log[s]))
        return solve.device_log[s];
    return lanczosQuadrature(solve, column,
                             [](double x) { return std::log(x); });
}

double lanczosSquaredLogQuadrature(const BatchSolve& solve, Eigen::Index column)
{
    const auto s = static_cast<std::size_t>(column);
    if (s < solve.device_log_squared.size() &&
        std::isfinite(solve.device_log_squared[s]))
        return solve.device_log_squared[s];
    return lanczosQuadrature(solve, column, [](double x) {
        const double l = std::log(x);
        return l * l;
    });
}

Eigen::MatrixXd standardNormalProbes(Eigen::Index rows, Eigen::Index cols,
                                     std::uint64_t seed)
{
    Eigen::MatrixXd G(rows, cols);
    std::uint64_t state = seed;
    for (Eigen::Index j = 0; j < cols; ++j) {
        for (Eigen::Index i = 0; i < rows; i += 2) {
            const double u1 = unitOpen(splitmix64(state));
            const double u2 = unitOpen(splitmix64(state));
            const double radius = std::sqrt(-2.0 * std::log(u1));
            const double angle = 2.0 * std::numbers::pi * u2;
            G(i, j) = radius * std::cos(angle);
            if (i + 1 < rows) G(i + 1, j) = radius * std::sin(angle);
        }
    }
    return G;
}

Eigen::Index probesForStandardError(double sample_variance, double target,
                                    Eigen::Index taken)
{
    if (!(target > 0.0) || !std::isfinite(sample_variance))
        return std::numeric_limits<Eigen::Index>::max();
    const double needed = std::ceil(sample_variance / (target * target));
    if (needed >= static_cast<double>(std::numeric_limits<Eigen::Index>::max()))
        return std::numeric_limits<Eigen::Index>::max();
    return std::max(taken, static_cast<Eigen::Index>(needed));
}

double sampleVariance(const Eigen::VectorXd& draws)
{
    const Eigen::Index m = draws.size();
    if (m < 2) return std::numeric_limits<double>::infinity();
    const double mean = draws.mean();
    return (draws.array() - mean).square().sum() / static_cast<double>(m - 1);
}

double conjugateGradientIterations(double kappa, double tolerance)
{
    if (!(kappa >= 1.0) || !(tolerance > 0.0) || !std::isfinite(kappa))
        return std::numeric_limits<double>::infinity();
    if (tolerance >= 1.0) return 1.0;
    return std::max(1.0,
                    std::ceil(0.5 * std::sqrt(kappa) * std::log(2.0 / tolerance)));
}

ReorthogonalizedQuadrature reorthogonalizedLanczos(const Eigen::MatrixXd& K,
                                                   const Eigen::MatrixXd& seed,
                                                   const Eigen::VectorXd& y,
                                                   std::uint64_t seed_bits)
{
    ReorthogonalizedQuadrature out;
    const Eigen::Index n = K.rows();
    if (K.cols() != n || y.size() != n || n <= 0 ||
        (seed.size() != 0 && seed.rows() != n))
        throw std::invalid_argument("reorthogonalised Lanczos dimension");
    // The same power-of-two row units the dense factor uses. The Lanczos
    // matrix is S K S with unit diagonal; the probes are scaled back, so
    // the stored factorization is still K^{-1} and no factor is kept.
    Eigen::MatrixXd matrix = K;
    Eigen::VectorXd target = y;
    Eigen::MatrixXd start_seed = seed;
    Eigen::VectorXd row_scale = Eigen::VectorXd::Ones(n);
    double log_row_scale = 0.0;
    bool equilibrated = true;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double value = K(i, i);
        if (!(value > 0.0) || !std::isfinite(value)) {
            equilibrated = false;
            break;
        }
        const int exponent = std::ilogb(value);
        const int half = exponent >= 0 ? exponent / 2 : -((-exponent + 1) / 2);
        row_scale(i) = std::scalbn(1.0, -half);
        log_row_scale += std::log(row_scale(i));
    }
    if (!equilibrated) {
        row_scale.setOnes();
        log_row_scale = 0.0;
    } else {
        for (Eigen::Index j = 0; j < n; ++j) {
            const double column_scale = row_scale(j);
            target(j) *= column_scale;
            if (start_seed.cols() > 0) start_seed.row(j) *= column_scale;
            for (Eigen::Index i = 0; i < n; ++i)
                matrix(i, j) = K(i, j) * row_scale(i) * column_scale;
        }
    }
    Eigen::MatrixXd basis(n, n);
    Eigen::VectorXd alpha(n);
    Eigen::VectorXd beta =
        Eigen::VectorXd::Zero(std::max(n - 1, Eigen::Index{0}));
    Eigen::VectorXd next;
    bool need_start = true;
    Eigen::Index filled = 0;
    const double span_floor = std::sqrt(static_cast<double>(n)) *
                              std::numeric_limits<double>::epsilon();
    auto orthogonalize = [&](Eigen::VectorXd& v) {
        for (int pass = 0; pass < 2; ++pass) {
            if (filled == 0) break;
            v.noalias() -= basis.leftCols(filled) *
                           (basis.leftCols(filled).transpose() * v);
        }
    };
    while (filled < n) {
        if (need_start) {
            Eigen::VectorXd v;
            if (filled == 0) {
                v = target;
                if (start_seed.cols() > 0)
                    v.noalias() += start_seed.rowwise().sum();
                if (!(v.norm() > 0.0)) v = Eigen::VectorXd::Unit(n, 0);
            } else {
                v = standardNormalProbes(
                    n, 1, seed_bits + static_cast<std::uint64_t>(filled));
            }
            orthogonalize(v);
            if (!(v.norm() > span_floor)) {
                bool found = false;
                for (Eigen::Index axis = 0; axis < n; ++axis) {
                    v = Eigen::VectorXd::Unit(n, axis);
                    orthogonalize(v);
                    if (v.norm() > span_floor) {
                        found = true;
                        break;
                    }
                }
                if (!found) break;
            }
            next = v / v.norm();
            need_start = false;
        }
        basis.col(filled) = next;
        Eigen::VectorXd w = matrix * basis.col(filled);
        out.flops += 2.0 * static_cast<double>(n) * static_cast<double>(n);
        const double a = basis.col(filled).dot(w);
        alpha(filled) = a;
        for (int pass = 0; pass < 2; ++pass)
            w.noalias() -= basis.leftCols(filled + 1) *
                           (basis.leftCols(filled + 1).transpose() * w);
        out.flops +=
            8.0 * static_cast<double>(n) * static_cast<double>(filled + 1);
        const double b = w.norm();
        const double scale = std::max(1.0, std::abs(a));
        const bool exhausted =
            filled + 1 == n || !(b > std::numeric_limits<double>::epsilon() *
                                         scale * static_cast<double>(n));
        if (exhausted) {
            if (filled + 1 < n) beta(filled) = 0.0;
            ++filled;
            need_start = true;
            continue;
        }
        beta(filled) = b;
        next = w / b;
        ++filled;
    }
    out.steps = filled;
    if (filled != n) return out;
    // A restart writes a zero on the Lanczos subdiagonal, so that
    // tridiagonal is not the Rayleigh quotient of the whole basis. The
    // basis spans the scaled matrix, and Q^T (S K S) Q is an orthogonal
    // similarity of it. Scaling the probes back gives K^{-1}.
    const Eigen::MatrixXd KQ = matrix * basis;
    Eigen::MatrixXd rayleigh = basis.transpose() * KQ;
    rayleigh = 0.5 * (rayleigh + rayleigh.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(rayleigh);
    if (eigen.info() != Eigen::Success) return out;
    Eigen::VectorXd lambda = eigen.eigenvalues();
    const double lambda_max = lambda.cwiseAbs().maxCoeff();
    const double floor = std::max(lambda_max, 1.0) *
                         std::numeric_limits<double>::epsilon() *
                         static_cast<double>(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (lambda(i) < -floor) return out;
        if (!(lambda(i) > floor)) lambda(i) = floor;
    }
    const Eigen::MatrixXd vectors = basis * eigen.eigenvectors();
    const double rel =
        (KQ * eigen.eigenvectors() - vectors * lambda.asDiagonal()).norm() /
        std::max(1.0, matrix.norm());
    out.flops += 6.0 * static_cast<double>(n) * static_cast<double>(n) *
                 static_cast<double>(n);
    out.residual = rel;
    // logdet(K) = logdet(S K S) - 2 sum log S_ii.
    out.log_determinant = lambda.array().log().sum() - 2.0 * log_row_scale;
    const double scale = std::sqrt(static_cast<double>(n));
    const double inv_n = 1.0 / static_cast<double>(n);
    out.probes = row_scale.asDiagonal() * (vectors * scale);
    out.solutions = row_scale.asDiagonal() *
                    (vectors * (lambda.cwiseInverse().asDiagonal() * scale));
    // K^{-1} = S K_s^{-1} S, which is solutions * probes^T / n.
    out.solution = out.solutions * (out.probes.transpose() * y) * inv_n;
    double previous_residual = std::numeric_limits<double>::infinity();
    for (int correction = 0; correction < 8; ++correction) {
        const Eigen::VectorXd solution_residual = y - K * out.solution;
        const double norm = solution_residual.norm();
        const double scale_now = std::max(1.0, K.norm() * out.solution.norm());
        if (!(norm > 1e-14 * scale_now) || !(norm < 0.5 * previous_residual))
            break;
        previous_residual = norm;
        out.solution.noalias() += out.solutions *
                                  (out.probes.transpose() * solution_residual) *
                                  inv_n;
    }
    out.complete =
        std::isfinite(out.log_determinant) && out.solution.allFinite();
    return out;
}

LanczosVarianceCache::LanczosVarianceCache(const SymmetricOperator& K,
                                           const Eigen::VectorXd& start)
    : K_(K)
{
    if (start.size() != K.order())
        throw std::invalid_argument("Lanczos start vector has the wrong order");
    next_norm_ = start.norm();
    if (!(next_norm_ > 0.0) || !std::isfinite(next_norm_))
        throw std::invalid_argument("Lanczos start vector must be nonzero");
    next_ = start / next_norm_;
    Q_.resize(K.order(), 0);
}

bool LanczosVarianceCache::extend()
{
    const Eigen::Index n = K_.order(), k = steps();
    if (exhausted_ || k >= n) return false;
    Q_.conservativeResize(n, k + 1);
    Q_.col(k) = next_;
    Eigen::MatrixXd w;
    K_.apply(Q_.col(k), w);
    const double a = Q_.col(k).dot(w.col(0));
    alpha_.push_back(a);
    Eigen::VectorXd v = w.col(0);
    for (int pass = 0; pass < 2; ++pass)
        v.noalias() -= Q_ * (Q_.transpose() * v);
    const double b = v.norm();
    beta_.push_back(b);
    flops_ += K_.applyFlops(1) + 8.0 * static_cast<double>(n * (k + 1));
    if (!(b > std::numeric_limits<double>::epsilon() * std::abs(a))) {
        exhausted_ = true;
        next_.setZero();
        next_norm_ = 0.0;
        return true;
    }
    next_ = v / b;
    next_norm_ = b;
    return true;
}

LanczosVarianceCache::Quadratic LanczosVarianceCache::evaluate(
    const Eigen::MatrixXd& C, double lambda_min) const
{
    const Eigen::Index k = steps(), m = C.cols();
    Quadratic out;
    out.value = Eigen::VectorXd::Zero(m);
    out.error_bound = C.colwise().squaredNorm().transpose() / lambda_min;
    if (k == 0) return out;
    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(k, k);
    for (Eigen::Index i = 0; i < k; ++i) {
        T(i, i) = alpha_[static_cast<std::size_t>(i)];
        if (i + 1 < k)
            T(i, i + 1) = T(i + 1, i) = beta_[static_cast<std::size_t>(i)];
    }
    const Eigen::LLT<Eigen::MatrixXd> llt(T);
    if (llt.info() != Eigen::Success) return out;
    const Eigen::MatrixXd G = Q_.transpose() * C;
    const Eigen::MatrixXd Y = llt.solve(G);
    out.value = (G.array() * Y.array()).colwise().sum().transpose();
    Eigen::MatrixXd R = C - Q_ * G;
    const double last = exhausted_ ? 0.0 : beta_.back();
    R.noalias() -= (last * next_) * Y.row(k - 1);
    out.error_bound = R.colwise().squaredNorm().transpose() / lambda_min;
    out.flops = 6.0 * static_cast<double>(C.rows() * k * m) +
                static_cast<double>(k * k * k) / 3.0 +
                4.0 * static_cast<double>(k * k * m);
    return out;
}

LanczosVarianceCache::Quadratic LanczosVarianceCache::quadraticDiagonal(
    const Eigen::MatrixXd& C, double tolerance, double lambda_min,
    double flop_budget)
{
    if (C.rows() != K_.order() || !(lambda_min > 0.0))
        throw std::invalid_argument("invalid Lanczos variance query");
    const double start_flops = flops_;
    double spent_on_queries = 0.0;
    Quadratic out = evaluate(C, lambda_min);
    spent_on_queries += out.flops;
    // Double the basis between checks so evaluation stays a fixed fraction
    // of the Lanczos work.
    Eigen::Index target = std::max<Eigen::Index>(1, steps());
    while (!(out.error_bound.maxCoeff() <= tolerance)) {
        target = std::min<Eigen::Index>(K_.order(), 2 * target);
        const double step_flops =
            K_.applyFlops(1) + 8.0 * static_cast<double>(K_.order() * target);
        bool grew = false;
        while (steps() < target) {
            if (flops_ - start_flops + spent_on_queries + step_flops >
                flop_budget)
                break;
            if (!extend()) break;
            grew = true;
        }
        if (!grew) break;
        out = evaluate(C, lambda_min);
        spent_on_queries += out.flops;
        if (exhausted_ || steps() >= K_.order()) break;
    }
    out.within_tolerance = out.error_bound.maxCoeff() <= tolerance;
    out.flops = flops_ - start_flops + spent_on_queries;
    return out;
}

}  // namespace gpr::linalg::linop
