#ifndef GPR_LINALG_BACKEND_H_
#define GPR_LINALG_BACKEND_H_

#include <Eigen/Dense>

#include "../../backend/Macros.h"

namespace gpr {
namespace linalg {

// 1. Cholesky decomposition (LAPACK: dpotrf)
//    C = L L^T.  Returns true if C is positive-definite.
bool cholesky(const EigenMatrix& C, EigenMatrix& L);

// 2. Forward triangular solve, vector RHS (BLAS: dtrsv L,N)
//    Solves L x = b
Eigen::VectorXd forward_solve(const EigenMatrix& L, const Eigen::VectorXd& b);

// 3. Back triangular solve, vector RHS (BLAS: dtrsv L,T)
//    Solves L^T x = b
Eigen::VectorXd back_solve(const EigenMatrix& L, const Eigen::VectorXd& b);

// 4. Forward triangular solve, matrix RHS (BLAS: dtrsm L,N)
//    Solves L X = B
EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B);

// 5. Symmetric inverse from Cholesky (LAPACK: dpotri)
//    C^{-1} = L^{-T} L^{-1}
EigenMatrix cholesky_inverse(const EigenMatrix& L);

// 6. Trace of matrix product / Frobenius inner product
//    tr(A B) = sum_{ij} A_{ij} B_{ij}
double trace_product(const EigenMatrix& A, const EigenMatrix& B);

// 7. Half log-determinant from Cholesky factor
//    sum(log(diag(L)))  (= 0.5 * log|C|)
double log_det_cholesky(const EigenMatrix& L);

}  // namespace linalg
}  // namespace gpr

// Compile-time backend selection
#if defined(GPR_LINALG_CUSOLVER)
#include "CusolverBackend.h"
#elif defined(GPR_LINALG_KOKKOS)
#include "KokkosBackend.h"
#elif defined(GPR_LINALG_STDPAR)
#include "StdParBackend.h"
#else
#include "EigenBackend.h"
#endif

#endif  // GPR_LINALG_BACKEND_H_
