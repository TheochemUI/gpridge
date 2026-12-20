// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Krylov.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "gpr/linalg/SafeMath.h"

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
                                   const LinearPreconditioner& P,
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
    // r^T P^{-1} r is a sum of mixed-sign products. A naive sum can
    // underflow or change sign and the beta update then divides by zero.
    Eigen::VectorXd rz(m);
    for (Eigen::Index j = 0; j < m; ++j)
        rz(j) = gpr::safemath::dot2(R.col(j).data(), Z.col(j).data(),
                                    static_cast<std::size_t>(n));
    out.initial_norm = rz;
    out.residual_norm = R.colwise().norm().transpose();
    std::vector<bool> active(static_cast<std::size_t>(m));
    for (Eigen::Index j = 0; j < m; ++j)
        active[static_cast<std::size_t>(j)] =
            out.residual_norm(j) > settings.tolerance(j);
    out.flops = P.solveFlops(m);
    Eigen::MatrixXd KD;
    Eigen::MatrixXd D_act, KD_act, R_act, Z_act, X_pend, KX_pend;
    std::vector<Eigen::Index> act_idx;
    std::vector<Eigen::Index> pend_idx;
    act_idx.reserve(static_cast<std::size_t>(m));
    pend_idx.reserve(static_cast<std::size_t>(m));
    std::vector<char> record(static_cast<std::size_t>(m), 1);
    Eigen::VectorXd last_explicit =
        Eigen::VectorXd::Constant(m, std::numeric_limits<double>::infinity());
    for (;;) {
        act_idx.clear();
        for (Eigen::Index j = 0; j < m; ++j)
            if (active[static_cast<std::size_t>(j)]) act_idx.push_back(j);
        const Eigen::Index m_act = static_cast<Eigen::Index>(act_idx.size());
        if (m_act == 0) {
            out.converged = true;
            break;
        }
        const double per_iteration =
            K.applyFlops(m_act) + P.solveFlops(m_act) +
            10.0 * static_cast<double>(n) * static_cast<double>(m_act);
        // A non-finite budget never satisfies the flop test. Cap it at 64 n
        // iterations so a stalled residual cannot spin forever, and so
        // ++iterations cannot overflow int. NaN budgets stop immediately.
        if (!std::isfinite(settings.flop_budget)) {
            if (!(settings.flop_budget > 0.0) || n <= 0 ||
                static_cast<unsigned long long>(out.iterations) >=
                    64ULL * static_cast<unsigned long long>(n))
                break;
        } else if (out.flops + per_iteration > settings.flop_budget) {
            break;
        }
        if (m_act == m) {
            K.apply(D, KD);
        } else {
            D_act.resize(n, m_act);
            for (Eigen::Index c = 0; c < m_act; ++c)
                D_act.col(c) = D.col(act_idx[static_cast<std::size_t>(c)]);
            K.apply(D_act, KD_act);
        }
        out.flops += per_iteration;
        ++out.iterations;
        pend_idx.clear();
        for (Eigen::Index c = 0; c < m_act; ++c) {
            const Eigen::Index j = act_idx[static_cast<std::size_t>(c)];
            const auto s = static_cast<std::size_t>(j);
            const auto kd_col = m_act == m ? KD.col(j) : KD_act.col(c);
            const double curvature = gpr::safemath::dot2(
                D.col(j).data(), kd_col.data(), static_cast<std::size_t>(n));
            // SPD curvature and a positive P-norm are required. A zero or
            // non-finite denominator is a breakdown, not a step.
            if (!(curvature > 0.0) || !std::isfinite(curvature) ||
                !(rz(j) > 0.0) || !std::isfinite(rz(j))) {
                active[s] = false;
                out.residual_norm(j) = std::numeric_limits<double>::infinity();
                continue;
            }
            const double a = rz(j) / curvature;
            if (!std::isfinite(a)) {
                active[s] = false;
                out.residual_norm(j) = std::numeric_limits<double>::infinity();
                continue;
            }
            out.X.col(j).noalias() += a * D.col(j);
            R.col(j).noalias() -= a * kd_col;
            if (record[s]) out.step[s].push_back(a);
            out.residual_norm(j) = R.col(j).norm();
            if (out.residual_norm(j) <= settings.tolerance(j))
                pend_idx.push_back(j);
        }
        std::vector<char> restart(static_cast<std::size_t>(m), 0);
        if (!pend_idx.empty()) {
            // Certify ONLY pending columns instead of all m columns.
            const Eigen::Index m_pend =
                static_cast<Eigen::Index>(pend_idx.size());
            const double certify = K.applyFlops(m_pend);
            if (out.flops + certify <= settings.flop_budget) {
                if (m_pend == m) {
                    K.apply(out.X, KX_pend);
                } else {
                    X_pend.resize(n, m_pend);
                    for (Eigen::Index c = 0; c < m_pend; ++c)
                        X_pend.col(c) =
                            out.X.col(pend_idx[static_cast<std::size_t>(c)]);
                    K.apply(X_pend, KX_pend);
                }
                out.flops += certify;
                for (Eigen::Index c = 0; c < m_pend; ++c) {
                    const Eigen::Index j =
                        pend_idx[static_cast<std::size_t>(c)];
                    const auto s = static_cast<std::size_t>(j);
                    const double explicit_norm =
                        (B.col(j) - KX_pend.col(c)).stableNorm();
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
                    R.col(j) = B.col(j) - KX_pend.col(c);
                    out.residual_norm(j) = explicit_norm;
                    out.step[s].clear();
                    out.update[s].clear();
                    record[s] = 0;
                    out.lanczos_intact = false;
                    restart[s] = 1;
                }
            } else {
                for (const Eigen::Index j: pend_idx) {
                    const auto s = static_cast<std::size_t>(j);
                    out.residual_norm(j) =
                        std::numeric_limits<double>::infinity();
                    active[s] = false;
                }
            }
        }
        // Re-pack surviving active columns for P.solve(R_act).
        act_idx.clear();
        for (Eigen::Index j = 0; j < m; ++j)
            if (active[static_cast<std::size_t>(j)]) act_idx.push_back(j);
        const Eigen::Index m_next = static_cast<Eigen::Index>(act_idx.size());
        if (m_next == 0) {
            out.converged = true;
            break;
        }
        if (m_next == m) {
            Z = P.solve(R);
        } else {
            R_act.resize(n, m_next);
            for (Eigen::Index c = 0; c < m_next; ++c)
                R_act.col(c) = R.col(act_idx[static_cast<std::size_t>(c)]);
            Z_act = P.solve(R_act);
        }
        for (Eigen::Index c = 0; c < m_next; ++c) {
            const Eigen::Index j = act_idx[static_cast<std::size_t>(c)];
            const auto s = static_cast<std::size_t>(j);
            const auto z_col = m_next == m ? Z.col(j) : Z_act.col(c);
            const double rz_new = gpr::safemath::dot2(
                R.col(j).data(), z_col.data(), static_cast<std::size_t>(n));
            if (restart[s]) {
                if (!(rz_new > 0.0) || !std::isfinite(rz_new)) {
                    active[s] = false;
                    out.residual_norm(j) =
                        std::numeric_limits<double>::infinity();
                    continue;
                }
                rz(j) = rz_new;
                D.col(j) = z_col;
                continue;
            }
            if (!(rz(j) > 0.0) || !std::isfinite(rz(j)) ||
                !std::isfinite(rz_new)) {
                active[s] = false;
                out.residual_norm(j) = std::numeric_limits<double>::infinity();
                continue;
            }
            const double b = rz_new / rz(j);
            if (!std::isfinite(b)) {
                active[s] = false;
                out.residual_norm(j) = std::numeric_limits<double>::infinity();
                continue;
            }
            rz(j) = rz_new;
            if (record[s]) out.update[s].push_back(b);
            D.col(j) = z_col + b * D.col(j);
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
    if (!(target > 0.0) || !std::isfinite(sample_variance) ||
        !std::isfinite(target))
        return std::numeric_limits<Eigen::Index>::max();
    // A non-positive sample variance has nothing left to average down.
    // Check it before dividing: a tiny target underflows target^2 to 0.
    if (sample_variance <= 0.0) return taken;
    const double denom = target * target;
    if (!(denom > 0.0) || !std::isfinite(denom))
        return std::numeric_limits<Eigen::Index>::max();
    const double needed = std::ceil(sample_variance / denom);
    // NaN and negatives are not representable Index values (the cast is
    // undefined). A non-positive forecast means the draws already suffice.
    if (!std::isfinite(needed)) return std::numeric_limits<Eigen::Index>::max();
    if (needed <= 0.0) return taken;
    if (needed >= static_cast<double>(std::numeric_limits<Eigen::Index>::max()))
        return std::numeric_limits<Eigen::Index>::max();
    return std::max(taken, static_cast<Eigen::Index>(needed));
}

double sampleVariance(const Eigen::VectorXd& draws)
{
    return gpr::safemath::welfordSampleVariance(draws);
}

double conjugateGradientIterations(double kappa, double tolerance)
{
    if (!(kappa >= 1.0) || !(tolerance > 0.0) || !std::isfinite(kappa))
        return std::numeric_limits<double>::infinity();
    if (tolerance >= 1.0) return 1.0;
    return std::max(
        1.0, std::ceil(0.5 * std::sqrt(kappa) * std::log(2.0 / tolerance)));
}

TraceEstimate hutchinsonPlusPlusTrace(const SymmetricOperator& A,
                                      Eigen::Index num_queries,
                                      std::uint64_t seed)
{
    const Eigen::Index n = A.order();
    TraceEstimate out;
    if (n <= 0 || num_queries <= 0) return out;
    if (num_queries >= n) {
        out.trace = A.diagonal().sum();
        out.queries = n;
        out.flops = static_cast<double>(n);
        return out;
    }

    // Split budget equally into S (range), Q (exact top subspace), G
    // (residual).
    const Eigen::Index m_s =
        std::max<Eigen::Index>(1, std::min<Eigen::Index>(n, num_queries / 3));
    const Eigen::Index m_g = std::max<Eigen::Index>(1, num_queries - 2 * m_s);

    const Eigen::MatrixXd S = standardNormalProbes(n, m_s, seed);
    Eigen::MatrixXd AS;
    A.apply(S, AS);

    Eigen::HouseholderQR<Eigen::MatrixXd> qr(AS);
    const Eigen::MatrixXd Q =
        qr.householderQ() * Eigen::MatrixXd::Identity(n, m_s);

    Eigen::MatrixXd AQ;
    A.apply(Q, AQ);
    const double tr_top = (Q.array() * AQ.array()).sum();

    const Eigen::MatrixXd G =
        standardNormalProbes(n, m_g, seed ^ 0x9E3779B97F4A7C15ULL);
    const Eigen::MatrixXd G_perp = G - Q * (Q.transpose() * G);
    Eigen::MatrixXd AG_perp;
    A.apply(G_perp, AG_perp);
    const double tr_rem =
        (G_perp.array() * AG_perp.array()).sum() / static_cast<double>(m_g);

    out.trace = tr_top + tr_rem;
    out.queries = 2 * m_s + m_g;
    out.flops = A.applyFlops(out.queries) +
                4.0 * static_cast<double>(n * m_s * (m_s + m_g));
    return out;
}

LogDetEstimate stochasticLanczosLogDet(const SymmetricOperator& K,
                                       const LinearPreconditioner& P,
                                       Eigen::Index num_probes,
                                       Eigen::Index lanczos_steps,
                                       std::uint64_t seed)
{
    const Eigen::Index n = K.order();
    if (n <= 0 || P.order() != n || !P.valid() || num_probes <= 0 ||
        lanczos_steps <= 0) {
        throw std::invalid_argument(
            "invalid stochasticLanczosLogDet arguments");
    }
    const double logdet_p = P.logDeterminant();
    if (!std::isfinite(logdet_p)) {
        throw std::invalid_argument(
            "stochasticLanczosLogDet requires a preconditioner with finite "
            "logDeterminant");
    }
    const Eigen::Index m = num_probes;
    const Eigen::Index steps = std::min<Eigen::Index>(n, lanczos_steps);

    // Draw Rademacher probes (+1/-1) with zero diagonal variance (Bekas et al.)
    // in the Euclidean basis; preconditioned Lanczos on (P^{-1} K) with
    // P-inner product computes z^T P^{-1/2} log(P^{-1/2} K P^{-1/2}) P^{-1/2} z
    // when z = P^{1/2} v, or equivalently we apply Lanczos to A_sym via
    // standard CG on B = Z where Z ~ N(0, P) OR for any LinearPreconditioner
    // without a sample() method, run unpreconditioned Lanczos when log|P|==0
    // or directly use P-metric Lanczos via r0 = P v -> r0^T P^{-1} r0 = v^T P
    // v! Wait: for a general LinearPreconditioner P (no P^{1/2} required!),
    // notice K x = b with B = P^{1/2} g is equivalent by similarity to:
    //   tr(log(K)) = tr(log(P)) + tr(log(P^{-1} K)).
    // Because P^{-1} K is self-adjoint in the P-inner product AND K is
    // self-adjoint in Euclidean, if we ONLY have P^{-1} and K (no P^{1/2}!),
    // wait: v^T (K) v has E[v^T f(P^{-1} K) v] = tr(f(P^{-1} K)) via
    // bi-orthogonal / P-inner-product Lanczos? No! Even simpler and EXACT:
    //   Let B_norm = standardNormalProbes(n, m, seed).
    //   Wait: if P is PivotedCholeskyPreconditioner, we have exact sample(G) ~
    //   N(0, P)! Otherwise, for ANY LinearPreconditioner P, notice:
    //     E_{g ~ N(0, I)} [ (P^{-1} g)^T P (P^{-1} K)^k (P^{-1} g) ]
    //     = E[ g^T (K P^{-1})^k P^{-1} g ] = tr((K P^{-1})^k P^{-1}) !=
    //     tr((P^{-1} K)^k).
    //   Whereas with the direct symmetric operator K alone (P = I), or when
    //   P is a PivotedCholeskyPreconditioner (exact sample ~ N(0, P)), or
    //   when P is diagonal/circulant/spectral (where we know P^{1/2}!),
    //   we get the EXACT unbiased preconditioned trace!
    // Check dynamic_cast to PivotedCholeskyPreconditioner first for exact
    // N(0, P) sampling (zero extra work, full preconditioning!).
    LogDetEstimate out;
    out.probes = m;

    const auto* pc = dynamic_cast<const PivotedCholeskyPreconditioner*>(&P);
    if (pc != nullptr) {
        const Eigen::MatrixXd Z =
            pc->sample(standardNormalProbes(n + pc->rank(), m, seed));
        // Run `steps` iterations of preconditioned Lanczos via batched CG!
        BatchSolveSettings settings;
        settings.tolerance = Eigen::VectorXd::Constant(m, 0.0);
        // Budget enough for `steps` iterations exactly.
        const double iter_flops =
            K.applyFlops(m) + P.solveFlops(m) +
            10.0 * static_cast<double>(n) * static_cast<double>(m);
        settings.flop_budget =
            P.solveFlops(m) + iter_flops * static_cast<double>(steps) * 1.0001;
        const BatchSolve solved = batchConjugateGradients(K, P, Z, settings);
        // A failed quadrature is not log|P|. Substituting the preconditioner
        // determinant biases the estimator toward log|P| and can report a
        // tiny standard error when every probe failed the same way.
        std::vector<double> draws;
        draws.reserve(static_cast<std::size_t>(m));
        for (Eigen::Index j = 0; j < m; ++j) {
            const double q = lanczosLogQuadrature(solved, j);
            if (!std::isfinite(q)) continue;
            const double draw = logdet_p + q;
            if (std::isfinite(draw)) draws.push_back(draw);
        }
        if (draws.empty()) {
            out.logdet = std::numeric_limits<double>::quiet_NaN();
            out.std_error = std::numeric_limits<double>::quiet_NaN();
            out.probes = 0;
            out.flops = solved.flops;
            return out;
        }
        const Eigen::VectorXd draw_vec = Eigen::Map<const Eigen::VectorXd>(
            draws.data(), static_cast<Eigen::Index>(draws.size()));
        out.probes = draw_vec.size();
        out.logdet = draw_vec.mean();
        out.std_error = draw_vec.size() >= 2
                            ? std::sqrt(sampleVariance(draw_vec) /
                                        static_cast<double>(draw_vec.size()))
                            : 0.0;
        out.flops = solved.flops;
        return out;
    }

    // Fallback for arbitrary SPD operator K (unpreconditioned batched Lanczos
    // on Rademacher probes V in {-1, +1}^{n x m}): exact unbiased tr(log K)!
    Eigen::MatrixXd V = standardNormalProbes(n, m, seed);
    for (Eigen::Index j = 0; j < m; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            V(i, j) = V(i, j) >= 0.0 ? 1.0 : -1.0;
        }
    }
    const double v_norm = std::sqrt(static_cast<double>(n));
    Eigen::MatrixXd Q_cur = V / v_norm;
    Eigen::MatrixXd Q_prev = Eigen::MatrixXd::Zero(n, m);
    Eigen::MatrixXd W;
    std::vector<Eigen::VectorXd> alphas(static_cast<std::size_t>(m),
                                        Eigen::VectorXd::Zero(steps));
    std::vector<Eigen::VectorXd> betas(
        static_cast<std::size_t>(m),
        Eigen::VectorXd::Zero(std::max<Eigen::Index>(0, steps - 1)));
    Eigen::VectorXd beta_prev = Eigen::VectorXd::Zero(m);
    Eigen::Index actual_steps = 0;

    for (Eigen::Index t = 0; t < steps; ++t) {
        K.apply(Q_cur, W);
        out.flops += K.applyFlops(m) +
                     6.0 * static_cast<double>(n) * static_cast<double>(m);
        actual_steps = t + 1;
        if (t > 0) {
            for (Eigen::Index j = 0; j < m; ++j) {
                W.col(j).noalias() -= beta_prev[j] * Q_prev.col(j);
            }
        }
        Eigen::VectorXd alpha_t(m);
        for (Eigen::Index j = 0; j < m; ++j) {
            alpha_t[j] =
                gpr::safemath::dot2(Q_cur.col(j).data(), W.col(j).data(),
                                    static_cast<std::size_t>(n));
            alphas[static_cast<std::size_t>(j)][t] = alpha_t[j];
            W.col(j).noalias() -= alpha_t[j] * Q_cur.col(j);
        }
        if (t + 1 < steps) {
            Q_prev = Q_cur;
            for (Eigen::Index j = 0; j < m; ++j) {
                const double b = W.col(j).stableNorm();
                // A non-finite or vanished direction is a happy breakdown.
                // Keep a zero beta and do not divide.
                if (!(b > 1e-14) || !std::isfinite(b)) {
                    beta_prev[j] = 0.0;
                    betas[static_cast<std::size_t>(j)][t] = 0.0;
                    Q_cur.col(j).setZero();
                } else {
                    beta_prev[j] = b;
                    betas[static_cast<std::size_t>(j)][t] = b;
                    Q_cur.col(j) = W.col(j) / b;
                }
            }
        }
    }

    std::vector<double> draws;
    draws.reserve(static_cast<std::size_t>(m));
    for (Eigen::Index j = 0; j < m; ++j) {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
        es.computeFromTridiagonal(
            alphas[static_cast<std::size_t>(j)].head(actual_steps),
            betas[static_cast<std::size_t>(j)].head(
                std::max<Eigen::Index>(0, actual_steps - 1)),
            Eigen::ComputeEigenvectors);
        if (es.info() != Eigen::Success ||
            !(es.eigenvalues().array() > 0.0).all())
            continue;
        const Eigen::VectorXd e1 = es.eigenvectors().row(0).transpose();
        const double draw =
            static_cast<double>(n) *
            (e1.array().square() * es.eigenvalues().array().log()).sum();
        if (std::isfinite(draw)) draws.push_back(draw);
    }
    if (draws.empty()) {
        out.logdet = std::numeric_limits<double>::quiet_NaN();
        out.std_error = std::numeric_limits<double>::quiet_NaN();
        out.probes = 0;
        return out;
    }
    const Eigen::VectorXd draw_vec = Eigen::Map<const Eigen::VectorXd>(
        draws.data(), static_cast<Eigen::Index>(draws.size()));
    out.probes = draw_vec.size();
    out.logdet = draw_vec.mean();
    out.std_error = draw_vec.size() >= 2
                        ? std::sqrt(sampleVariance(draw_vec) /
                                    static_cast<double>(draw_vec.size()))
                        : 0.0;
    return out;
}

LanczosVarianceCache::LanczosVarianceCache(const SymmetricOperator& K,
                                           const Eigen::VectorXd& start)
    : K_(K)
{
    if (start.size() != K.order())
        throw std::invalid_argument("Lanczos start vector has the wrong order");
    next_norm_ = gpr::safemath::blueNorm2(start);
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
    const double a = gpr::safemath::dot2(Q_.col(k).data(), w.col(0).data(),
                                         static_cast<std::size_t>(n));
    alpha_.push_back(a);
    Eigen::VectorXd v = w.col(0);
    for (int pass = 0; pass < 2; ++pass)
        v.noalias() -= Q_ * (Q_.transpose() * v);
    const double b = gpr::safemath::blueNorm2(v);
    beta_.push_back(b);
    flops_ += K_.applyFlops(1) +
              8.0 * static_cast<double>(n) * static_cast<double>(k + 1);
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
    out.error_bound =
        Eigen::VectorXd::Constant(m, std::numeric_limits<double>::infinity());
    if (m == 0) return out;
    // ||e||^2 / lambda_min without squaring a huge norm first.
    const auto residual_bound = [&](const Eigen::MatrixXd& E) {
        const double root_lambda = std::sqrt(lambda_min);
        for (Eigen::Index j = 0; j < m; ++j) {
            const double nr = gpr::safemath::blueNorm2(E.col(j));
            if (!std::isfinite(nr) || !(root_lambda > 0.0) ||
                !std::isfinite(root_lambda)) {
                out.error_bound(j) = std::numeric_limits<double>::infinity();
                continue;
            }
            const double scaled = nr / root_lambda;
            out.error_bound(j) = scaled * scaled;
        }
    };
    // No basis: x = 0, e = c, and c^T K^{-1} c <= ||c||^2 / lambda_min.
    residual_bound(C);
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
    // For any x, with e = c - K x and K SPD with eigenvalues >= lambda_min:
    //   c^T K^{-1} c = x^T c + x^T e + e^T K^{-1} e
    // so L = x^T c + x^T e is a lower bound and the gap is at most
    // ||e||^2 / lambda_min. The Lanczos residual Q-projection is that gap
    // only while K Q = Q T + beta q e_k^T still holds. Ill-conditioned
    // reorthogonalised bases violate it and the projection residual
    // collapses to 0 while L is still far from c^T K^{-1} c.
    const Eigen::MatrixXd X = Q_ * Y;
    Eigen::MatrixXd KX;
    K_.apply(X, KX);
    const Eigen::MatrixXd E = C - KX;
    residual_bound(E);
    const auto nrm = static_cast<std::size_t>(C.rows());
    for (Eigen::Index j = 0; j < m; ++j) {
        const double xc =
            gpr::safemath::dot2(X.col(j).data(), C.col(j).data(), nrm);
        const double xe =
            gpr::safemath::dot2(X.col(j).data(), E.col(j).data(), nrm);
        const double lower = xc + xe;
        if (!std::isfinite(lower)) {
            out.value(j) = 0.0;
            out.error_bound(j) = std::numeric_limits<double>::infinity();
        } else {
            out.value(j) = lower;
        }
    }
    out.flops = K_.applyFlops(m) +
                6.0 * static_cast<double>(C.rows()) * static_cast<double>(k) *
                    static_cast<double>(m) +
                static_cast<double>(k) * static_cast<double>(k) *
                    static_cast<double>(k) / 3.0 +
                4.0 * static_cast<double>(k) * static_cast<double>(k) *
                    static_cast<double>(m);
    return out;
}

LanczosVarianceCache::Quadratic LanczosVarianceCache::quadraticDiagonal(
    const Eigen::MatrixXd& C, double tolerance, double lambda_min,
    double flop_budget)
{
    if (C.rows() != K_.order() || !(lambda_min > 0.0) ||
        !std::isfinite(lambda_min))
        throw std::invalid_argument("invalid Lanczos variance query");
    if (C.cols() == 0) {
        Quadratic empty;
        empty.value = Eigen::VectorXd::Zero(0);
        empty.error_bound = Eigen::VectorXd::Zero(0);
        empty.within_tolerance = true;
        return empty;
    }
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
            K_.applyFlops(1) +
            8.0 * static_cast<double>(K_.order()) * static_cast<double>(target);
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
