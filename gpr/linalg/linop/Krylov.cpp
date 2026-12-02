// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Krylov.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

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

BatchSolve batchConjugateGradients(const SymmetricOperator& K,
                                   const PivotedCholeskyPreconditioner& P,
                                   const Eigen::MatrixXd& B,
                                   const BatchSolveSettings& settings)
{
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
    const double per_iteration =
        K.applyFlops(m) + P.solveFlops(m) + 10.0 * static_cast<double>(n * m);
    out.flops = P.solveFlops(m);
    Eigen::MatrixXd KD;
    std::vector<char> record(static_cast<std::size_t>(m), 1);
    Eigen::VectorXd last_explicit =
        Eigen::VectorXd::Constant(m, std::numeric_limits<double>::infinity());
    for (;;) {
        bool any = false;
        for (const bool a: active)
            any = any || a;
        if (!any) {
            out.converged = true;
            break;
        }
        if (out.flops + per_iteration > settings.flop_budget) break;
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
            if (record[s]) out.step[s].push_back(a);
            out.residual_norm(j) = R.col(j).norm();
        }
        bool pending = false;
        for (Eigen::Index j = 0; j < m; ++j)
            if (active[static_cast<std::size_t>(j)] &&
                out.residual_norm(j) <= settings.tolerance(j))
                pending = true;
        std::vector<char> restart(static_cast<std::size_t>(m), 0);
        if (pending) {
            // The recurrence residual drifts off b - K x. Accept a column
            // only when the explicit product meets the tolerance. A miss
            // restarts conjugacy from that product while the budget remains.
            // An infinite budget still stops when a restart does not shrink
            // the explicit residual, so the recurrence cannot spin.
            const double certify = K.applyFlops(m);
            if (out.flops + certify <= settings.flop_budget) {
                Eigen::MatrixXd KX;
                K.apply(out.X, KX);
                out.flops += certify;
                for (Eigen::Index j = 0; j < m; ++j) {
                    const auto s = static_cast<std::size_t>(j);
                    if (!active[s] ||
                        !(out.residual_norm(j) <= settings.tolerance(j)))
                        continue;
                    const double explicit_norm =
                        (B.col(j) - KX.col(j)).stableNorm();
                    if (std::isfinite(explicit_norm) &&
                        explicit_norm <= settings.tolerance(j)) {
                        out.residual_norm(j) = explicit_norm;
                        active[s] = false;
                        continue;
                    }
                    if (!(explicit_norm < last_explicit(j))) {
                        out.residual_norm(j) =
                            std::isfinite(explicit_norm)
                                ? explicit_norm
                                : std::numeric_limits<double>::infinity();
                        active[s] = false;
                        continue;
                    }
                    last_explicit(j) = explicit_norm;
                    R.col(j) = B.col(j) - KX.col(j);
                    out.residual_norm(j) = explicit_norm;
                    // The steps already stored belong to the drifted
                    // recurrence. Later steps are a new process and must
                    // not extend that tridiagonal.
                    out.step[s].clear();
                    out.update[s].clear();
                    record[s] = 0;
                    out.lanczos_intact = false;
                    restart[s] = 1;
                }
            } else {
                // The certifying product does not fit. The recurrence is
                // not the residual, so these columns are not solved.
                for (Eigen::Index j = 0; j < m; ++j) {
                    const auto s = static_cast<std::size_t>(j);
                    if (!active[s] ||
                        !(out.residual_norm(j) <= settings.tolerance(j)))
                        continue;
                    out.residual_norm(j) =
                        std::numeric_limits<double>::infinity();
                    active[s] = false;
                }
            }
        }
        Z = P.solve(R);
        for (Eigen::Index j = 0; j < m; ++j) {
            const auto s = static_cast<std::size_t>(j);
            if (!active[s]) continue;
            const double rz_new = R.col(j).dot(Z.col(j));
            if (restart[s]) {
                if (!(rz_new > 0.0) || !std::isfinite(rz_new)) {
                    active[s] = false;
                    out.residual_norm(j) =
                        std::numeric_limits<double>::infinity();
                    continue;
                }
                rz(j) = rz_new;
                D.col(j) = Z.col(j);
                continue;
            }
            const double b = rz_new / rz(j);
            rz(j) = rz_new;
            if (record[s]) out.update[s].push_back(b);
            D.col(j) = Z.col(j) + b * D.col(j);
        }
    }
    for (Eigen::Index j = 0; j < m; ++j)
        if (!(out.residual_norm(j) <= settings.tolerance(j)))
            out.converged = false;
    return out;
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
    eigen.computeFromTridiagonal(diagonal, off, Eigen::ComputeEigenvectors);
    if (eigen.info() != Eigen::Success ||
        !(eigen.eigenvalues().array() > 0.0).all())
        return std::numeric_limits<double>::quiet_NaN();
    const Eigen::VectorXd first = eigen.eigenvectors().row(0).transpose();
    double sum = 0.0;
    for (Eigen::Index i = 0; i < k; ++i)
        sum += first(i) * first(i) * f(eigen.eigenvalues()(i));
    return solve.initial_norm(column) * sum;
}

}  // namespace

double lanczosLogQuadrature(const BatchSolve& solve, Eigen::Index column)
{
    return lanczosQuadrature(solve, column,
                             [](double x) { return std::log(x); });
}

double lanczosSquaredLogQuadrature(const BatchSolve& solve, Eigen::Index column)
{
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
    return std::max(
        1.0, std::ceil(0.5 * std::sqrt(kappa) * std::log(2.0 / tolerance)));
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
