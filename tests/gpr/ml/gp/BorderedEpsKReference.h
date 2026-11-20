// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The bordered factor's eps_K and the certificate gap built from it, derived
// again in the working type from the stored kernel.
//
// eps_K bounds the departure of the retained factor from the kernel. Its
// eigenvalue and QR residuals are measured in the working type against the
// binary64 eigenpairs, so they differ between the x87 long double and the
// double-double fallback by far more than the final binary64 rounding: the
// residual is a difference of O(1) terms that is itself near 1e-14. A literal
// can therefore be exact for one configuration only. This header repeats the
// derivation with the same working type, so the expected value is exact for
// whichever configuration the test was built for.
//
// Inputs are the stored kernel and its assembly error bound, which the
// factorization produced. The eigenpairs are those of the same Eigen
// self-adjoint solver the factor uses, and every later step runs in
// WorkingReal in the same order.

#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "gpr/ml/gp/ExtendedReal.h"

namespace gpr_test {

using BorderedWork = gpr::extended::WorkingReal;

// The rounded operations behind the directed margin on eps_K, counted by hand.
// eps_K sums six nonnegative terms (five additions). The deepest term decides:
//   eps_pos: max_d^2, 1 + o, a product, a sum and a product, 5 operations.
//   eps_qr:  the norm of B (entries squares, entries - 1 sums, a root), the
//            sum with the residual and the product, entries + 3.
//   eps_bb:  the squared norm of B (entries) and a product, entries + 1.
// plus the four operations of the directed scale, added by the margin itself.
inline int referenceEpsKOps(Eigen::Index entries)
{
    const long long b = static_cast<long long>(entries);
    return static_cast<int>(5 + std::max<long long>(5, b + 3));
}
inline constexpr int kReferenceLambdaCertOps = 4;

template <typename T>
T referenceSqrt(T value)
{
    using std::sqrt;
    return sqrt(value);
}

inline BorderedWork referenceDirectedGamma(int expression_ops)
{
    using Prec = gpr::extended::WorkingPrecision<BorderedWork>;
    const BorderedWork k(
        static_cast<double>(expression_ops + gpr::extended::kDirectedScaleOps));
    const BorderedWork u = Prec::unitRoundoff();
    return (k * u) / (BorderedWork(1) - k * u);
}

inline BorderedWork referenceDirectedUpper(BorderedWork value,
                                           int expression_ops)
{
    using Prec = gpr::extended::WorkingPrecision<BorderedWork>;
    if (!(value > BorderedWork(0))) return BorderedWork(0);
    return Prec::nextUp(
        value * (BorderedWork(1) + referenceDirectedGamma(expression_ops)));
}

inline BorderedWork referenceDirectedLower(BorderedWork value,
                                           int expression_ops)
{
    using Prec = gpr::extended::WorkingPrecision<BorderedWork>;
    if (!(value > BorderedWork(0))) return BorderedWork(0);
    BorderedWork scaled =
        value * (BorderedWork(1) - referenceDirectedGamma(expression_ops));
    if (!(scaled > BorderedWork(0))) return BorderedWork(0);
    scaled = Prec::nextDown(scaled);
    return (scaled > BorderedWork(0)) ? scaled : BorderedWork(0);
}

// The bound on an exact Frobenius residual from the computed one, written
// out again: ||R||_F <= ||M||_F + gamma_m ||A||_F, with A the entrywise sum of
// absolute values of the terms of each entry and m the operation depth of an
// entry. Each norm adds its sum-of-squares depth, entries + 2, the second
// term adds the m operations that rounded the entries of A, and the result is
// pushed one step up.
template <typename Computed, typename AbsTerms>
BorderedWork referenceResidualBound(const Computed& computed,
                                    const AbsTerms& abs_terms, long long m)
{
    using Prec = gpr::extended::WorkingPrecision<BorderedWork>;
    const long long norm_ops = static_cast<long long>(computed.size()) + 2;
    const BorderedWork u = Prec::unitRoundoff();
    const BorderedWork mm(static_cast<double>(m));
    const BorderedWork gamma = (mm * u) / (BorderedWork(1) - mm * u);
    const BorderedWork head =
        referenceDirectedUpper(BorderedWork(computed.norm()), norm_ops);
    const BorderedWork tail = referenceDirectedUpper(
        gamma * BorderedWork(abs_terms.norm()), 3 + norm_ops + m + 1);
    return referenceDirectedUpper(head + tail, 1);
}

struct BorderedEpsKReference {
    BorderedWork eps_k = BorderedWork(0);
    BorderedWork eps_k_without_bb = BorderedWork(0);
    BorderedWork eps_bb = BorderedWork(0);
    int eps_k_ops = 0;
    BorderedWork lambda_min_cert = BorderedWork(0);
    Eigen::Index rank = 0;
};

// A kernel with no positive diagonal entry takes another branch in the factor
// and is not reproduced here.
inline BorderedEpsKReference borderedEpsKReference(
    const Eigen::MatrixXd& kernel, double assembly_error, int eps_k_ops = -1)
{
    using Work = BorderedWork;
    using Matrix = Eigen::Matrix<Work, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Matrix<Work, Eigen::Dynamic, 1>;

    const Eigen::Index n = kernel.rows();
    const Matrix raw = kernel.cast<Work>();
    const Matrix sym = Work(0.5L) * (raw + raw.transpose());
    const Work sym_residual = referenceResidualBound(
        sym - raw,
        Work(0.5L) * (raw.cwiseAbs() + raw.transpose().cwiseAbs()) +
            raw.cwiseAbs(),
        3);

    Vector diag_scale(n);
    Vector inv_scale(n);
    Work min_pos_d = 0.0L;
    Work max_d = 0.0L;
    for (Eigen::Index i = 0; i < n; ++i) {
        const Work v = sym(i, i);
        if (!(v >= Work(0))) {
            throw std::invalid_argument("the reference kernel is not PSD");
        }
        if (v > 0.0L) {
            const Work d = referenceSqrt(v);
            diag_scale(i) = d;
            inv_scale(i) = 1.0L / d;
            if (min_pos_d == 0.0L || d < min_pos_d) min_pos_d = d;
            if (d > max_d) max_d = d;
        } else {
            for (Eigen::Index j = 0; j < n; ++j) {
                if (sym(i, j) != 0.0L || sym(j, i) != 0.0L) {
                    throw std::invalid_argument(
                        "the reference kernel is not PSD");
                }
            }
            diag_scale(i) = 0.0L;
            inv_scale(i) = 0.0L;
        }
    }

    Matrix equilibrated = sym;
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            equilibrated(i, j) *= inv_scale(i) * inv_scale(j);
        }
    }
    equilibrated = Work(0.5L) * (equilibrated + equilibrated.transpose());
    Matrix rescaled = equilibrated;
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            rescaled(i, j) *= diag_scale(i) * diag_scale(j);
        }
    }
    Matrix rescaled_abs = equilibrated.cwiseAbs();
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            const Work dd = diag_scale(i) * diag_scale(j);
            rescaled_abs(i, j) *= dd < Work(0) ? -dd : dd;
        }
    }
    const Work scale_residual = referenceResidualBound(
        sym - rescaled, sym.cwiseAbs() + rescaled_abs, 3);

    Eigen::MatrixXd eq_double = equilibrated.cast<double>();
    eq_double = 0.5 * (eq_double + eq_double.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(eq_double);
    if (es.info() != Eigen::Success) {
        throw std::runtime_error("the reference eigendecomposition failed");
    }
    const Vector evals_asc = es.eigenvalues().cast<Work>();
    const Matrix evecs_asc = es.eigenvectors().cast<Work>();
    const Work lambda_min = evals_asc(0);

    const Work es_residual = referenceResidualBound(
        equilibrated -
            evecs_asc * evals_asc.asDiagonal() * evecs_asc.transpose(),
        equilibrated.cwiseAbs() + evecs_asc.cwiseAbs() *
                                      evals_asc.cwiseAbs().asDiagonal() *
                                      evecs_asc.transpose().cwiseAbs(),
        static_cast<long long>(n) + 2);
    const Work orth_residual = referenceResidualBound(
        Matrix::Identity(n, n) - evecs_asc.transpose() * evecs_asc,
        Matrix::Identity(n, n) +
            evecs_asc.transpose().cwiseAbs() * evecs_asc.cwiseAbs(),
        static_cast<long long>(n) + 1);

    Eigen::Index rk = 0;
    while (rk < n && evals_asc(n - 1 - rk) > 0.0L)
        ++rk;
    if (rk == 0) {
        throw std::runtime_error(
            "the reference kernel has no positive "
            "eigenvalues");
    }

    Matrix B(n, rk);
    for (Eigen::Index j = 0; j < rk; ++j) {
        const Eigen::Index src = n - 1 - j;
        const Work s = referenceSqrt(evals_asc(src));
        for (Eigen::Index i = 0; i < n; ++i) {
            B(i, j) = diag_scale(i) * evecs_asc(i, src) * s;
        }
    }
    Eigen::HouseholderQR<Matrix> qr(B);
    const Matrix Q = qr.householderQ() * Matrix::Identity(n, rk);
    const Matrix R = qr.matrixQR()
                         .topLeftCorner(rk, rk)
                         .template triangularView<Eigen::Upper>();
    const Work qr_residual = referenceResidualBound(
        B - Q * R, B.cwiseAbs() + Q.cwiseAbs() * R.cwiseAbs(),
        static_cast<long long>(rk) + 1);

    const Work max_d2 = max_d * max_d;
    const Work neg_eval = lambda_min < 0.0L ? -lambda_min : 0.0L;
    const Work eps_pos =
        max_d2 * (es_residual + (1.0L + orth_residual) * neg_eval);
    const Work eps_qr = qr_residual * (2.0L * B.norm() + qr_residual);
    // B is formed from three rounded operations per entry, so B B^T departs
    // from the product of the exact factors by t (2 - t)/(1 - t)^2 ||B||_F^2
    // with t = gamma_3 (scale margin included).
    const Work entry_t = referenceDirectedGamma(3);
    const Work bb_factor = referenceDirectedUpper(
        Work(2) * entry_t / ((Work(1) - entry_t) * (Work(1) - entry_t)), 6);
    const Work eps_bb = bb_factor * B.squaredNorm();
    if (eps_k_ops < 0) eps_k_ops = referenceEpsKOps(B.size());

    BorderedEpsKReference out;
    out.rank = rk;
    out.eps_k = referenceDirectedUpper(static_cast<Work>(assembly_error) +
                                           sym_residual + scale_residual +
                                           eps_pos + eps_qr + eps_bb,
                                       eps_k_ops);
    out.eps_bb = eps_bb;
    out.eps_k_ops = eps_k_ops;
    out.eps_k_without_bb = referenceDirectedUpper(
        static_cast<Work>(assembly_error) + sym_residual + scale_residual +
            eps_pos + eps_qr,
        eps_k_ops);
    out.lambda_min_cert = referenceDirectedLower(
        (rk == n && min_pos_d > Work(0) && lambda_min > Work(0))
            ? lambda_min * (Work(1) - orth_residual) * min_pos_d * min_pos_d
            : Work(0),
        kReferenceLambdaCertOps);
    return out;
}

// The certificate gap borderedNoiseReport returns: eps_K less the certified
// lower eigenvalue, one working step up, rounded up to binary64, then scaled
// outward by the enclosure of y_scale^2 * calibration in the working type.
inline double referenceCertificateGap(const BorderedEpsKReference& reference,
                                      double y_scale, double calibration = 1.0)
{
    using Prec = gpr::extended::WorkingPrecision<BorderedWork>;
    const BorderedWork gap_hi =
        Prec::nextUp(reference.eps_k - reference.lambda_min_cert);
    const double gap_training = gpr::extended::roundUpToDouble(gap_hi);
    const auto scale = gpr::extended::varianceScaleEnclosure<BorderedWork>(
        y_scale, calibration);
    return gpr::extended::scaledUpperBound(gap_training, scale);
}

}  // namespace gpr_test
