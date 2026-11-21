// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Cyclic Jacobi eigenvalues of a small dense symmetric matrix, written once
// for the host and for Kokkos kernels. The device quadrature diagonalizes
// the CG tridiagonal with it, and the host tests drive the same code.

#ifndef GPR_LINALG_LINOP_JACOBI_EIGEN_H_
#define GPR_LINALG_LINOP_JACOBI_EIGEN_H_

#ifdef GPR_LINALG_KOKKOS
#include <Kokkos_Core.hpp>
#define GPR_JACOBI_FUNCTION KOKKOS_INLINE_FUNCTION
#else
#include <cmath>
#define GPR_JACOBI_FUNCTION inline
#endif

namespace gpr::linalg::linop {

/// @brief Default sweep limit of cyclicJacobi.
inline constexpr int kJacobiSweepLimit = 128;
/// @brief Default relative off-diagonal tolerance of cyclicJacobi.
inline constexpr double kJacobiTolerance = 1e-14;

namespace jacobi_detail {

GPR_JACOBI_FUNCTION double magnitude(double value)
{
    return value < 0.0 ? -value : value;
}

GPR_JACOBI_FUNCTION double root(double value)
{
#ifdef GPR_LINALG_KOKKOS
    return Kokkos::sqrt(value);
#else
    return std::sqrt(value);
#endif
}

GPR_JACOBI_FUNCTION double logarithm(double value)
{
#ifdef GPR_LINALG_KOKKOS
    return Kokkos::log(value);
#else
    return std::log(value);
#endif
}

GPR_JACOBI_FUNCTION double notANumber()
{
#ifdef GPR_LINALG_KOKKOS
    return Kokkos::nan("");
#else
    return std::nan("");
#endif
}

/// @brief The pair is resolved when its off-diagonal entry is at most
/// `tolerance` times the geometric mean of the two diagonal magnitudes.
/// The criterion is scale-free: a matrix of tiny entries is rotated like
/// any other.
template <class MatrixView>
GPR_JACOBI_FUNCTION bool resolved(const MatrixView& A, int p, int q,
                                  double tolerance)
{
    const double apq = magnitude(A(p, q));
    if (apq == 0.0) return true;
    return apq <= tolerance * root(magnitude(A(p, p)) * magnitude(A(q, q)));
}

}  // namespace jacobi_detail

/// @brief Leaves the eigenvectors alone; cyclicJacobi then returns only
/// the eigenvalues on the diagonal.
struct NoEigenvectors {
    GPR_JACOBI_FUNCTION void rotate(int, int, double, double) const { }
};

/// @brief Accumulates the rotations into the columns of a k x k view.
template <class MatrixView>
struct ColumnEigenvectors {
    mutable MatrixView V;
    int k;
    GPR_JACOBI_FUNCTION void rotate(int p, int q, double c, double s) const
    {
        for (int r = 0; r < k; ++r) {
            const double vp = V(r, p);
            const double vq = V(r, q);
            V(r, p) = c * vp - s * vq;
            V(r, q) = s * vp + c * vq;
        }
    }
};

/// @brief Accumulates the rotations into one row of the eigenvector matrix,
/// the first row Gauss quadrature weights read.
template <class VectorView>
struct RowOfEigenvectors {
    mutable VectorView row;
    GPR_JACOBI_FUNCTION void rotate(int p, int q, double c, double s) const
    {
        const double vp = row(p);
        const double vq = row(q);
        row(p) = c * vp - s * vq;
        row(q) = s * vp + c * vq;
    }
};

/// @brief Diagonalizes the leading k x k block of the symmetric `A` in
/// place by cyclic Jacobi rotations.
///
/// Every sweep first measures the off-diagonal residual: the run stops once
/// every pair (p, q) has |A(p, q)| <= tolerance sqrt(|A(p, p)| |A(q, q)|).
/// Returns the number of sweeps that ran before that held, or -1 when it
/// still fails after `sweep_limit` sweeps; the diagonal is then not a
/// spectrum and must not be read as one.
template <class MatrixView, class Eigenvectors = NoEigenvectors>
GPR_JACOBI_FUNCTION int cyclicJacobi(MatrixView A, int k,
                                     Eigenvectors vectors = Eigenvectors{},
                                     int sweep_limit = kJacobiSweepLimit,
                                     double tolerance = kJacobiTolerance)
{
    using jacobi_detail::resolved;
    using jacobi_detail::root;
    for (int sweep = 0;; ++sweep) {
        bool converged = true;
        for (int p = 0; p < k && converged; ++p)
            for (int q = p + 1; q < k && converged; ++q)
                converged = resolved(A, p, q, tolerance);
        if (converged) return sweep;
        if (sweep == sweep_limit) return -1;
        for (int p = 0; p < k; ++p) {
            for (int q = p + 1; q < k; ++q) {
                if (resolved(A, p, q, tolerance)) continue;
                const double apq = A(p, q);
                const double app = A(p, p);
                const double aqq = A(q, q);
                const double tau = (aqq - app) / (2.0 * apq);
                const double hyp = root(1.0 + tau * tau);
                const double t =
                    tau >= 0.0 ? 1.0 / (tau + hyp) : -1.0 / (-tau + hyp);
                const double c = 1.0 / root(1.0 + t * t);
                const double s = t * c;
                A(p, q) = 0.0;
                A(q, p) = 0.0;
                A(p, p) = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                A(q, q) = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                for (int r = 0; r < k; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A(r, p);
                    const double arq = A(r, q);
                    const double next_p = c * arp - s * arq;
                    const double next_q = s * arp + c * arq;
                    A(r, p) = next_p;
                    A(p, r) = next_p;
                    A(r, q) = next_q;
                    A(q, r) = next_q;
                }
                vectors.rotate(p, q, c, s);
            }
        }
    }
}

/// @brief Log-determinant of the leading k x k block of the symmetric `A`,
/// diagonalized in place by cyclicJacobi.
///
/// Returns NaN when the rotations do not converge within `sweep_limit`
/// sweeps or when an eigenvalue is not positive.
template <class MatrixView>
GPR_JACOBI_FUNCTION double jacobiLogDet(MatrixView A, int k,
                                        int sweep_limit = kJacobiSweepLimit)
{
    if (cyclicJacobi(A, k, NoEigenvectors{}, sweep_limit) < 0)
        return jacobi_detail::notANumber();
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const double eig = A(i, i);
        if (!(eig > 0.0)) return jacobi_detail::notANumber();
        sum += jacobi_detail::logarithm(eig);
    }
    return sum;
}

/// @brief Gauss quadrature of log and log squared from the leading k x k
/// block of the symmetric tridiagonal `A`, diagonalized in place.
///
/// `first` must hold the first unit vector on entry; it returns the first
/// row of the eigenvectors. `log_value` and `log_squared` receive
/// sum_i w_i log(lambda_i) and sum_i w_i log(lambda_i)^2 with
/// w_i = first(i)^2, or NaN when the rotations do not converge within
/// `sweep_limit` sweeps or when an eigenvalue is not positive.
template <class MatrixView, class VectorView>
GPR_JACOBI_FUNCTION void jacobiLogQuadrature(
    MatrixView A, int k, VectorView first, double& log_value,
    double& log_squared, int sweep_limit = kJacobiSweepLimit)
{
    log_value = jacobi_detail::notANumber();
    log_squared = jacobi_detail::notANumber();
    if (cyclicJacobi(A, k, RowOfEigenvectors<VectorView>{first}, sweep_limit) <
        0)
        return;
    double log_sum = 0.0;
    double log2_sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const double eig = A(i, i);
        if (!(eig > 0.0)) return;
        const double l = jacobi_detail::logarithm(eig);
        const double weight = first(i) * first(i);
        log_sum += weight * l;
        log2_sum += weight * l * l;
    }
    log_value = log_sum;
    log_squared = log2_sum;
}

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_JACOBI_EIGEN_H_
