// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file Backend.h
 * @brief Linear algebra abstraction layer for GPR hot-path operations.
 *
 * Declares the free functions in the @c gpr::linalg namespace that wrap every
 * dense linear algebra call on the GPR critical path (Cholesky, triangular
 * solves, inverse, trace-product, log-determinant).  The concrete
 * implementation is selected at compile time via the @c linalg_backend meson
 * option, which sets one of:
 *
 * | Define                  | Backend header      | Runtime           |
 * |-------------------------|---------------------|-------------------|
 * | (none / default)        | EigenBackend.h      | Eigen (+ OpenBLAS)|
 * | @c GPR_LINALG_CHOLMOD   | CholmodBackend.h    | CHOLMOD + Eigen   |
 * | @c GPR_LINALG_STDPAR    | StdParBackend.h     | Host panels + TBB |
 * | @c GPR_LINALG_KOKKOS    | KokkosBackend.h     | KokkosKernels     |
 * | @c GPR_LINALG_CUSOLVER  | CusolverBackend.h   | cuSOLVER/cuBLAS   |
 * | @c GPR_LINALG_SCALAPACK | ScalapackBackend.h  | MPI + ScaLAPACK   |
 * | @c GPR_LINALG_SLATE     | SlateBackend.h      | MPI + SLATE tiles |
 *
 * All backends operate on @c EigenMatrix (ColMajor) and
 * @c Eigen::VectorXd — the data type used throughout the GPR core.
 * Data movement depends on the backend and operation. Kokkos GPU paths copy
 * Eigen buffers to device memory and back. cuSOLVER reuses device-buffer
 * capacity, but its dense factor and solve functions upload the supplied Eigen
 * operands for each call.
 *
 * @see EigenBackend.h, StdParBackend.h, KokkosBackend.h, CusolverBackend.h
 */

#ifndef GPR_LINALG_BACKEND_H_
#define GPR_LINALG_BACKEND_H_

#include <Eigen/Dense>
#include <concepts>

#include "../../backend/Macros.h"
#include "BackendInterface.h"
#include "CovarianceEquilibration.h"

// Distributed overloads declare their explicit process-grid parameter in
// the selected backend header.
#if !defined(GPR_LINALG_SCALAPACK) && !defined(GPR_LINALG_SLATE)
namespace gpr {
namespace linalg {

/**
 * @brief Cholesky decomposition (LAPACK equivalent: dpotrf).
 *
 * Decomposes a symmetric positive-definite matrix @f$ C = L L^T @f$.
 *
 * @param[in]  C  Symmetric positive-definite matrix.
 * @param[out] L  Lower-triangular Cholesky factor.
 * @return @c true if @p C is positive-definite, @c false otherwise.
 */
bool cholesky(const EigenMatrix& C, EigenMatrix& L);

/**
 * @brief Forward triangular solve with vector RHS (BLAS equivalent: dtrsv).
 *
 * Solves @f$ L\,x = b @f$ where @p L is lower-triangular.
 *
 * @param[in] L  Lower-triangular matrix (e.g. from cholesky()).
 * @param[in] b  Right-hand side vector.
 * @return Solution vector @f$ x = L^{-1} b @f$.
 */
Eigen::VectorXd forward_solve(const EigenMatrix& L, const Eigen::VectorXd& b);

/**
 * @brief Back triangular solve with vector RHS (BLAS equivalent: dtrsv).
 *
 * Solves @f$ L^T x = b @f$ where @p L is lower-triangular.
 *
 * @param[in] L  Lower-triangular matrix.
 * @param[in] b  Right-hand side vector.
 * @return Solution vector @f$ x = L^{-T} b @f$.
 */
Eigen::VectorXd back_solve(const EigenMatrix& L, const Eigen::VectorXd& b);

/**
 * @brief Forward triangular solve with matrix RHS (BLAS equivalent: dtrsm).
 *
 * Solves @f$ L\,X = B @f$ where @p L is lower-triangular.
 *
 * @param[in] L  Lower-triangular matrix.
 * @param[in] B  Right-hand side matrix.
 * @return Solution matrix @f$ X = L^{-1} B @f$.
 */
EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B);

/**
 * @brief Back triangular solve with matrix RHS (BLAS equivalent: dtrsm with
 *        side=L, uplo=L, trans=T).
 *
 * Solves @f$ L^T X = B @f$ where @p L is lower-triangular.
 *
 * @param[in] L  Lower-triangular matrix.
 * @param[in] B  Right-hand side matrix.
 * @return Solution matrix @f$ X = L^{-T} B @f$.
 */
EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B);

/**
 * @brief Forward triangular solve followed by columnwise squared norms.
 *
 * Solves @f$ L\,X = B @f$ where @p L is lower-triangular and returns the
 * vector with entries @f$ \sum_i X_{ij}^2 @f$.
 *
 * @param[in] L  Lower-triangular matrix.
 * @param[in] B  Right-hand side matrix.
 * @return Columnwise squared norms of @f$ X = L^{-1} B @f$.
 */
Eigen::VectorXd forward_solve_mat_colwise_squared_norm(const EigenMatrix& L,
                                                       const EigenMatrix& B);

/**
 * @brief Posterior diagonal from bordered Cholesky pivots.
 *
 * Solves @f$L X=B@f$ and returns the correctly rounded Schur-complement
 * diagonal @f$D-\operatorname{diag}(X^T X)@f$. The prior and negative
 * squares are accumulated together, so a small posterior pivot is not formed
 * by subtracting two independently rounded signal-scale values.
 *
 * @param[in] L Lower-triangular training factor.
 * @param[in] B Training-query cross covariance.
 * @param[in] prior Query prior diagonal.
 * @return Squared final pivots of the bordered Cholesky factorizations.
 */
Eigen::VectorXd bordered_cholesky_diagonal(const EigenMatrix& L,
                                           const EigenMatrix& B,
                                           const Eigen::VectorXd& prior);

/**
 * @brief Symmetric inverse from Cholesky factor (LAPACK equivalent: dpotri).
 *
 * Computes @f$ C^{-1} = L^{-T} L^{-1} @f$ given the lower-triangular
 * Cholesky factor @p L.
 *
 * @param[in] L  Lower-triangular Cholesky factor.
 * @return The symmetric positive-definite inverse @f$ C^{-1} @f$.
 */
EigenMatrix cholesky_inverse(const EigenMatrix& L);

/**
 * @brief Frobenius inner product / trace of matrix product.
 *
 * Computes @f$ \operatorname{tr}(A^T B) = \sum_{ij} A_{ij}\,B_{ij} @f$
 * with a single final rounding. For square matrices with one symmetric
 * operand this also equals @f$ \operatorname{tr}(A B) @f$.
 *
 * @param[in] A  First matrix.
 * @param[in] B  Second matrix (same dimensions as @p A).
 * @return The scalar trace-product.
 * @throws std::invalid_argument if the operands have different shapes.
 */
double trace_product(const EigenMatrix& A, const EigenMatrix& B);

/**
 * @brief Half log-determinant from Cholesky factor.
 *
 * Computes @f$ \sum_i \ln L_{ii} = \tfrac{1}{2}\ln|C| @f$.
 *
 * @param[in] L  Lower-triangular Cholesky factor.
 * @return The half log-determinant.
 */
double log_det_cholesky(const EigenMatrix& L);

}  // namespace linalg
}  // namespace gpr
#endif

// Compile-time backend selection
#if defined(GPR_LINALG_CUSOLVER)
#include "CusolverBackend.h"
#elif defined(GPR_LINALG_CHOLMOD)
#include "CholmodBackend.h"
#elif defined(GPR_LINALG_KOKKOS)
#include "KokkosBackend.h"
#elif defined(GPR_LINALG_STDPAR)
#include "StdParBackend.h"
#elif defined(GPR_LINALG_SLATE)
#include "SlateBackend.h"
#elif defined(GPR_LINALG_SCALAPACK)
#include "ScalapackBackend.h"
#else
#include "EigenBackend.h"
#endif

#include "CholeskyUpdate.h"
#include "DenseFactorTrace.h"

namespace gpr {
namespace linalg {

#if defined(GPR_LINALG_CUSOLVER)
using ActiveBackend = backend::CusolverTag;
#elif defined(GPR_LINALG_CHOLMOD)
using ActiveBackend = backend::CholmodTag;
#elif defined(GPR_LINALG_KOKKOS)
using ActiveBackend = backend::KokkosTag;
#elif defined(GPR_LINALG_STDPAR)
using ActiveBackend = backend::StdParTag;
#elif defined(GPR_LINALG_SLATE)
using ActiveBackend = backend::SlateTag;
#elif defined(GPR_LINALG_SCALAPACK)
using ActiveBackend = backend::ScalapackTag;
#else
using ActiveBackend = backend::EigenTag;
#endif

using ActiveBackendTraits = BackendTraits<ActiveBackend>;

#if !defined(GPR_LINALG_SCALAPACK)
/// The operation set of a local dense backend: the free functions above,
/// on the operand types the backend's traits name.
template <class B>
concept LocalDenseBackend =
    requires(const typename BackendTraits<B>::matrix_type& a,
             const typename BackendTraits<B>::matrix_type& b,
             typename BackendTraits<B>::matrix_type& out,
             const typename BackendTraits<B>::vector_type& v) {
        {
            cholesky(a, out)
        } -> std::same_as<bool>;
        {
            cholesky_rank_update(out, v)
        } -> std::same_as<bool>;
        {
            forward_solve(a, v)
        } -> std::same_as<typename BackendTraits<B>::vector_type>;
        {
            back_solve(a, v)
        } -> std::same_as<typename BackendTraits<B>::vector_type>;
        {
            forward_solve_mat(a, b)
        } -> std::same_as<typename BackendTraits<B>::matrix_type>;
        {
            back_solve_mat(a, b)
        } -> std::same_as<typename BackendTraits<B>::matrix_type>;
        {
            forward_solve_mat_colwise_squared_norm(a, b)
        } -> std::same_as<typename BackendTraits<B>::vector_type>;
        {
            cholesky_inverse(a)
        } -> std::same_as<typename BackendTraits<B>::matrix_type>;
        {
            trace_product(a, b)
        } -> std::same_as<double>;
        {
            log_det_cholesky(a)
        } -> std::same_as<double>;
    };

static_assert(LocalDenseBackend<ActiveBackend>,
              "the selected linalg backend must provide the full local "
              "operation set on its declared operand types");
#endif

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_BACKEND_H_
