// SPDX-License-Identifier: MIT
// DBCSR + CHOLMOD backend. No Eigen fallback.

#ifndef GPR_LINALG_DBCSRBACKEND_H_
#define GPR_LINALG_DBCSRBACKEND_H_

#include <cmath>
#include <suitesparse/cholmod.h>
#include "DBCSRState.h"

namespace gpr {
namespace linalg {

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    auto& state = DBCSRState::instance();
    cholmod_common* cc = state.cholmodCommon();

    cholmod_sparse* C_sp = state.eigenToCholmod(C);
    cholmod_factor* factor = cholmod_analyze(C_sp, cc);
    int ok = cholmod_factorize(C_sp, factor, cc);

    if (!ok || cc->status == CHOLMOD_NOT_POSDEF) {
        cholmod_free_factor(&factor, cc);
        state.freeCholmod(C_sp);
        return false;
    }

    // Extract L as dense for interface compatibility
    cholmod_sparse* L_sp = cholmod_factor_to_sparse(factor, cc);
    int n = static_cast<int>(C.rows());
    L = EigenMatrix::Zero(n, n);
    int* Lp = static_cast<int*>(L_sp->p);
    int* Li = static_cast<int*>(L_sp->i);
    double* Lx = static_cast<double*>(L_sp->x);
    for (int j = 0; j < n; ++j)
        for (int idx = Lp[j]; idx < Lp[j + 1]; ++idx)
            L(Li[idx], j) = Lx[idx];

    cholmod_free_sparse(&L_sp, cc);
    state.freeCholmod(C_sp);

    // Cache the factor for subsequent solves
    state.cacheCholmodFactor(factor);
    return true;
}

inline Eigen::VectorXd forward_solve(const EigenMatrix& /*L*/,
                                     const Eigen::VectorXd& b)
{
    // Use cached CHOLMOD factor (ignores the dense L argument)
    auto& state = DBCSRState::instance();
    cholmod_common* cc = state.cholmodCommon();
    cholmod_factor* factor = state.cachedFactor();

    int n = static_cast<int>(b.size());
    cholmod_dense* b_chol = cholmod_allocate_dense(n, 1, n, CHOLMOD_REAL, cc);
    double* bx = static_cast<double*>(b_chol->x);
    for (int i = 0; i < n; ++i) bx[i] = b(i);

    // CHOLMOD_L: solve L*x = b
    cholmod_dense* x_chol = cholmod_solve(CHOLMOD_L, factor, b_chol, cc);
    Eigen::VectorXd result = state.cholmodToEigenVec(x_chol, n);

    cholmod_free_dense(&x_chol, cc);
    cholmod_free_dense(&b_chol, cc);
    return result;
}

inline Eigen::VectorXd back_solve(const EigenMatrix& /*L*/,
                                  const Eigen::VectorXd& b)
{
    auto& state = DBCSRState::instance();
    cholmod_common* cc = state.cholmodCommon();
    cholmod_factor* factor = state.cachedFactor();

    int n = static_cast<int>(b.size());
    cholmod_dense* b_chol = cholmod_allocate_dense(n, 1, n, CHOLMOD_REAL, cc);
    double* bx = static_cast<double*>(b_chol->x);
    for (int i = 0; i < n; ++i) bx[i] = b(i);

    // CHOLMOD_Lt: solve L^T*x = b
    cholmod_dense* x_chol = cholmod_solve(CHOLMOD_Lt, factor, b_chol, cc);
    Eigen::VectorXd result = state.cholmodToEigenVec(x_chol, n);

    cholmod_free_dense(&x_chol, cc);
    cholmod_free_dense(&b_chol, cc);
    return result;
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    int m = static_cast<int>(B.cols());
    EigenMatrix result(B.rows(), m);
    for (int j = 0; j < m; ++j)
        result.col(j) = forward_solve(L, B.col(j));
    return result;
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& /*L*/)
{
    auto& state = DBCSRState::instance();
    cholmod_common* cc = state.cholmodCommon();
    cholmod_factor* factor = state.cachedFactor();

    int n = static_cast<int>(factor->n);
    EigenMatrix P = EigenMatrix::Zero(n, n);

    // Solve K * P_col = e_j for each column j
    for (int j = 0; j < n; ++j) {
        cholmod_dense* ej = cholmod_allocate_dense(n, 1, n, CHOLMOD_REAL, cc);
        double* ejx = static_cast<double*>(ej->x);
        for (int i = 0; i < n; ++i) ejx[i] = 0.0;
        ejx[j] = 1.0;

        // CHOLMOD_A: solve A*x = b (full system, uses cached factor)
        cholmod_dense* xj = cholmod_solve(CHOLMOD_A, factor, ej, cc);
        double* xjx = static_cast<double*>(xj->x);
        for (int i = 0; i < n; ++i) P(i, j) = xjx[i];

        cholmod_free_dense(&xj, cc);
        cholmod_free_dense(&ej, cc);
    }

    // Cache P as block-sparse DBCSR for trace_product
    if (state.numBlocks() > 0) {
        dbcsr_matrix dbcsr_P = state.eigenToDBCSR(P, "P_inv", true);
        state.cachePrecisionDBCSR(dbcsr_P);
    }

    return P;
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    auto& state = DBCSRState::instance();

    if (state.hasCachedPrecision() && state.numBlocks() > 0) {
        // DBCSR dot: trace(A * B) = sum(A_ij * B_ij), O(nnz)
        dbcsr_matrix dbcsr_B = state.eigenToDBCSR(B, "DK", false);
        double result = 0;
        c_dbcsr_dot_d(state.cachedPrecision(), dbcsr_B, &result);
        c_dbcsr_release(&dbcsr_B);
        return result;
    }

    // Fallback for non-cached matrices
    return A.cwiseProduct(B).sum();
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    double result = 0;
    for (Eigen::Index i = 0; i < L.rows(); ++i)
        result += std::log(L(i, i));
    return result;
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_DBCSRBACKEND_H_
