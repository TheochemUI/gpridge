// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Exact NLML Hessian and directional-curvature evaluations. Three
// methods: evaluateDirectionalCurvature, assembleExactHessian (distributed
// full p x p Hessian via the symbolic kernel derivatives), and
// assembleExactHessianLocalDense (rank-local local-oracle helper).

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../linalg/MpiContext.h"
#include "../../linalg/ProbeExecutor.h"
#include "../GaussianProcessRegression.h"
#include "Helpers.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../../linalg/Backend.h"
#include "../../linalg/ScalapackState.h"
#endif

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <limits>

namespace gpr {

namespace {
// Env-gated (GPR_PROFILE_CURVATURE=1) attribution of the directional-curvature
// oracle cost: separates the dense derivative assembly from the trace algebra so
// the fold target can be measured before it is implemented. Disabled (zero cost)
// unless the env var is set; the static accumulators dump on a final summary line
// emitted when the counter crosses a power-of-two boundary so the log stays short.
struct CurvatureProfile {
    bool enabled = false;
    double assemble_s = 0.0;
    double algebra_s = 0.0;
    long calls = 0;
    long max_n = 0;
    CurvatureProfile()
    {
        const char* e = std::getenv("GPR_PROFILE_CURVATURE");
        enabled = (e != nullptr && e[0] == '1');
    }
    ~CurvatureProfile()
    {
        if (enabled && calls > 0) {
            std::fprintf(stderr,
                         "[curv-prof] calls=%ld max_n=%ld assemble=%.4fs "
                         "algebra=%.4fs\n",
                         calls, max_n, assemble_s, algebra_s);
        }
    }
};
CurvatureProfile g_curv_prof;
}  // namespace

using detail::localTraceProduct;
using detail::priorParametersVector;
using detail::symmetrizeObservedInformation;

bool GaussianProcessRegression::evaluateDirectionalCurvature(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, const Eigen::VectorXd& direction,
    double& curvature, const TrainingKernelGeometry* training_geom)
{
    curvature = std::numeric_limits<double>::quiet_NaN();

    if (!is_decomposed_succesfully || direction.size() == 0) return false;
    if (sexpat_cov_func == nullptr) return false;
    // The analytic oracle is valid for single-pair-type systems:
    // the closed-form derivation
    // (Williams-Rasmussen 5.9: -(1/2) tr(ADAD) + (1/2) tr(AE)
    //  + alpha^T DAD alpha - (1/2) alpha^T E alpha) is well-defined for
    // any n_ls >= 0; assembleDirectionalCovarianceDerivatives + the
    // SexpatCF kernels handle n_ls=1 correctly.

    // alpha = back_solve(L, b) = K_perm^{-1} (P y) lives in the same permuted
    // frame as L. The directional derivatives below are assembled in the
    // original (un-permuted) atom order, so we permute them to match L before
    // doing the trace algebra. All traces here are basis-invariant under the
    // symmetric similarity P (·) P^T, so the final scalar curvature is
    // unaffected by which frame we operate in - what matters is that alpha,
    // first, second, and L all agree.
    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    EigenMatrix first, second;
    bool derivatives_ready = false;
    const auto _prof_t0 = g_curv_prof.enabled
                              ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
    if (training_geom != nullptr) {
        derivatives_ready = assembleDirectionalCovarianceDerivativesFromGeometry(
            *training_geom, x, x_ind, uDdim, direction, first, second,
            /*serial_per_rank=*/false);
    }
    if (!derivatives_ready) {
        assembleDirectionalCovarianceDerivatives(
            x, x_ind, uDdim, direction, first, second,
            /*serial_per_rank=*/false);
    }

    if (first.size() == 0 || second.size() == 0) return false;
    if (g_curv_prof.enabled) {
        g_curv_prof.assemble_s +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          _prof_t0)
                .count();
        ++g_curv_prof.calls;
        g_curv_prof.max_n = std::max<long>(g_curv_prof.max_n, first.rows());
    }
    const auto _prof_t1 = g_curv_prof.enabled
                              ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
    struct AlgebraTimer {
        bool on;
        std::chrono::steady_clock::time_point t0;
        ~AlgebraTimer()
        {
            if (on) {
                g_curv_prof.algebra_s +=
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
            }
        }
    } _algebra_timer{g_curv_prof.enabled, _prof_t1};

    const bool use_hssvd_curvature =
        use_hssvd_backend_ && use_hssvd_objective_contractions_ &&
        hssvd_objective_basis_valid_ &&
        hssvd_objective_alpha_.size() == y.size() &&
        hssvd_objective_trace_basis_.rows() == y.size() &&
        hssvd_objective_trace_weighted_basis_.rows() == y.size() &&
        hssvd_objective_trace_basis_.cols() ==
            hssvd_objective_trace_weighted_basis_.cols();

    if (use_hssvd_curvature) {
        const EigenMatrix& Q = hssvd_objective_trace_basis_;
        const EigenMatrix& Qshrink = hssvd_objective_trace_weighted_basis_;
        const Eigen::VectorXd& alpha = hssvd_objective_alpha_;
        const double inv_noise = hssvd_objective_trace_inv_noise_;

        const double prior_curvature =
            -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);
        EigenMatrix solve_first;
        Eigen::VectorXd z;
        double trace_ae = 0.0;
        if (hssvd_objective_trace_direct_inverse_) {
            solve_first = Qshrink * (Q.transpose() * first);
            const Eigen::VectorXd v_direct = first * alpha;
            z = Qshrink * (Q.transpose() * v_direct);
            trace_ae = (Q.array() * (second * Qshrink).array()).sum();
        } else if (inv_noise > 0.0) {
            solve_first =
                inv_noise *
                (first - Qshrink * (Q.transpose() * first));
            const double projected_trace =
                (Q.array() * (second * Qshrink).array()).sum();
            trace_ae =
                inv_noise * (second.trace() - projected_trace);
        } else {
            return false;
        }
        const double trace_adad =
            linalg::trace_product(solve_first, solve_first.transpose());
        const Eigen::VectorXd v = first * alpha;
        if (!hssvd_objective_trace_direct_inverse_) {
            z = inv_noise * (v - Qshrink * (Q.transpose() * v));
        }
        const double quad = v.dot(z);
        const double alpha_e_alpha = alpha.dot(second * alpha);

        curvature =
            0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
            prior_curvature;
        return std::isfinite(curvature);
    }

    if (hasTrainingPermutation()) {
        first = gpr::permuteSymmetricMatrix(first, training_permutation_);
        second = gpr::permuteSymmetricMatrix(second, training_permutation_);
    }

#ifdef GPR_LINALG_SCALAPACK
    const bool use_solve_based_trace =
        linalg::ScalapackState::instance().nprocs() > 1;
#else
    const bool use_solve_based_trace = false;
#endif

    const double prior_curvature =
        -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);

    if (b.rows() != y.rows()) calculateMeanPrediction(y);

    Eigen::VectorXd alpha = linalg::back_solve(L, b);
    EigenMatrix solve_first =
        linalg::back_solve_mat(L, linalg::forward_solve_mat(L, first));
    const double trace_adad =
        linalg::trace_product(solve_first, solve_first.transpose());
    const Eigen::VectorXd v = first * alpha;
    const Eigen::VectorXd z =
        linalg::back_solve(L, linalg::forward_solve(L, v));

    double trace_ae = 0.0;
    if (use_solve_based_trace) {
#ifdef GPR_LINALG_SCALAPACK
        trace_ae = linalg::trace_cholesky_solve_scalapack(L, second);
#endif
    } else {
        EigenMatrix invC = linalg::cholesky_inverse(L);
        trace_ae = linalg::trace_product(invC, second);
    }

    const double quad = v.dot(z);
    const double alpha_e_alpha = alpha.dot(second * alpha);

    curvature = 0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
                prior_curvature;
    return std::isfinite(curvature);
}

bool GaussianProcessRegression::assembleExactHessian(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, int n_hyperparameters, Eigen::MatrixXd& H)
{
    // Polarisation identity, symbolically validated in
    // python/tests/test_sympy_laplace.py::test_polarisation_identity_recovers_off_diagonal.
    // Uses p(p+1)/2 directional probes at theta*: p for the diagonal,
    // p(p-1)/2 for the off-diagonal recovered via
    //   H_ij = ( (e_i+e_j)^T H (e_i+e_j) - H_ii - H_jj ) / 2.
    //
    // alpha = K^{-1} y and (in the Eigen backend) invC = K^{-1} are
    // loop-invariants of the polarisation -- they depend on the
    // training-set Cholesky, not on the probe direction. They are
    // computed once at the top of this function and reused for every
    // probe inside the inner loop. There is no across-call state;
    // the entire Hessian is built from scratch each call.
    //
    // The INLA curvature defines the hyperparameter quadrature geometry.
    // Keep this Hessian on the exact distributed Cholesky path even when
    // prediction uses a structured backend.
    const int p = n_hyperparameters;
    H = Eigen::MatrixXd::Constant(p, p,
                                  std::numeric_limits<double>::quiet_NaN());
    if (p <= 0) return false;
    if (sexpat_cov_func == nullptr) return false;
    if (!is_decomposed_succesfully) return false;
    if (b.rows() != y.rows()) calculateMeanPrediction(y);

#ifdef GPR_LINALG_SCALAPACK
    const int mpi_nprocs = linalg::ScalapackState::instance().nprocs();
    const bool use_solve_based_trace = mpi_nprocs > 1;
#else
    constexpr bool use_solve_based_trace = false;
#endif

    Eigen::VectorXd alpha = linalg::back_solve(L, b);
    EigenMatrix invC;
    if (!use_solve_based_trace) {
        invC = linalg::cholesky_inverse(L);
    }
    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    auto probe = [&](const Eigen::VectorXd& direction) -> double {
        EigenMatrix first, second;
        assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction,
                                                 first, second,
                                                 /*serial_per_rank=*/false);
        if (first.size() == 0 || second.size() == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (hasTrainingPermutation()) {
            first = gpr::permuteSymmetricMatrix(first, training_permutation_);
            second = gpr::permuteSymmetricMatrix(second, training_permutation_);
        }

        const double prior_curvature =
            -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);

        const EigenMatrix solve_first =
            linalg::back_solve_mat(L, linalg::forward_solve_mat(L, first));
        const double trace_adad =
            linalg::trace_product(solve_first, solve_first.transpose());
        const Eigen::VectorXd v = first * alpha;
        const Eigen::VectorXd z =
            linalg::back_solve(L, linalg::forward_solve(L, v));

        double trace_ae = 0.0;
        if (use_solve_based_trace) {
#ifdef GPR_LINALG_SCALAPACK
            trace_ae = linalg::trace_cholesky_solve_scalapack(L, second);
#endif
        } else {
            trace_ae = linalg::trace_product(invC, second);
        }

        const double quad = v.dot(z);
        const double alpha_e_alpha = alpha.dot(second * alpha);

        const double curvature =
            0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
            prior_curvature;
        return std::isfinite(curvature)
                   ? curvature
                   : std::numeric_limits<double>::quiet_NaN();
    };

    // Layout of the flat probe vector (length n_probes = p(p+1)/2):
    //   [0 .. p)               -> H(i, i) diagonal probes (one per i)
    //   [p .. p + p(p-1)/2)    -> H(i, j) off-diagonal sum probes
    //                             ordered (0,1), (0,2), .., (0,p-1),
    //                                     (1,2), .., (p-2, p-1).
    const int n_diag = p;
    const int n_off = p * (p - 1) / 2;
    const int n_probes = n_diag + n_off;

    auto direction_for_probe = [p, n_diag](int probe_idx) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(p);
        if (probe_idx < n_diag) {
            direction(probe_idx) = 1.0;
            return direction;
        }

        int off_idx = probe_idx - n_diag;
        for (int i = 0; i < p; ++i) {
            const int row_count = p - i - 1;
            if (off_idx < row_count) {
                const int j = i + 1 + off_idx;
                direction(i) = 1.0;
                direction(j) = 1.0;
                return direction;
            }
            off_idx -= row_count;
        }

        return direction;
    };

    const std::function<double(int)> probe_by_index = [&](int probe_idx) {
        return probe(direction_for_probe(probe_idx));
    };

    linalg::MpiContext probe_ctx = linalg::MpiContext::local();
    linalg::KernelInverse::Kind probe_kind =
        linalg::KernelInverse::Kind::RankLocal;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        probe_ctx = linalg::MpiContext::world();
        if (use_solve_based_trace) {
            probe_kind = linalg::KernelInverse::Kind::Distributed;
        }
    }
#endif

    const linalg::ProbeExecutor probe_exec;
    const Eigen::VectorXd probe_values =
        probe_exec.run(n_probes, probe_by_index, probe_kind, probe_ctx);
    if (probe_values.size() != n_probes || !probe_values.allFinite()) {
        return false;
    }

    // Assemble the symmetric H from the flat probe vector.
    for (int i = 0; i < p; ++i) {
        H(i, i) = probe_values(i);
    }
    int off_idx = 0;
    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j, ++off_idx) {
            const double h_sum = probe_values(n_diag + off_idx);
            const double h_ij = 0.5 * (h_sum - H(i, i) - H(j, j));
            H(i, j) = h_ij;
            H(j, i) = h_ij;
        }
    }

    return true;
}

bool GaussianProcessRegression::assembleExactHessianLocalDense(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, int n_hyperparameters, Eigen::MatrixXd& H)
{
    const int p = n_hyperparameters;
    H = Eigen::MatrixXd::Constant(p, p,
                                  std::numeric_limits<double>::quiet_NaN());
    if (p <= 0 || sexpat_cov_func == nullptr || y.rows() != x.rows()) {
        return false;
    }

    EigenMatrix C_local;
    evaluateTrainingCovarianceMatrix(x, x_ind, C_local,
                                     /*serial_per_rank=*/true);
    if (jitter_sigma2 > 0.0) C_local.diagonal().array() += jitter_sigma2;

    Eigen::LLT<EigenMatrix> llt(C_local);
    if (llt.info() != Eigen::Success) return false;

    const Eigen::VectorXd alpha = llt.solve(y);
    const EigenMatrix invC =
        llt.solve(EigenMatrix::Identity(C_local.rows(), C_local.cols()));

    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    auto probe = [&](const Eigen::VectorXd& direction) -> double {
        EigenMatrix first, second;
        assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction,
                                                 first, second,
                                                 /*serial_per_rank=*/true);
        if (first.size() == 0 || second.size() == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        const double prior_curvature =
            -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);
        const EigenMatrix solve_first = llt.solve(first);
        const double trace_adad =
            localTraceProduct(solve_first, solve_first.transpose());
        const double trace_ae = localTraceProduct(invC, second);
        const Eigen::VectorXd v = first * alpha;
        const Eigen::VectorXd z = llt.solve(v);
        const double quad = v.dot(z);
        const double alpha_e_alpha = alpha.dot(second * alpha);
        const double curvature =
            0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
            prior_curvature;
        return std::isfinite(curvature)
                   ? curvature
                   : std::numeric_limits<double>::quiet_NaN();
    };

    const int n_diag = p;
    const int n_off = p * (p - 1) / 2;
    const int n_probes = n_diag + n_off;

    auto direction_for_probe = [p, n_diag](int probe_idx) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(p);
        if (probe_idx < n_diag) {
            direction(probe_idx) = 1.0;
            return direction;
        }

        int off_idx = probe_idx - n_diag;
        for (int i = 0; i < p; ++i) {
            const int row_count = p - i - 1;
            if (off_idx < row_count) {
                const int j = i + 1 + off_idx;
                direction(i) = 1.0;
                direction(j) = 1.0;
                return direction;
            }
            off_idx -= row_count;
        }
        return direction;
    };

    const std::function<double(int)> probe_by_index = [&](int probe_idx) {
        return probe(direction_for_probe(probe_idx));
    };

    const linalg::ProbeExecutor probe_exec;
    const Eigen::VectorXd probe_values =
        probe_exec.run(n_probes, probe_by_index,
                       linalg::KernelInverse::Kind::RankLocal,
                       linalg::MpiContext::local());
    if (probe_values.size() != n_probes || !probe_values.allFinite()) {
        return false;
    }

    for (int i = 0; i < p; ++i)
        H(i, i) = probe_values(i);
    int off_idx = 0;
    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j, ++off_idx) {
            const double h_sum = probe_values(n_diag + off_idx);
            const double h_ij = 0.5 * (h_sum - H(i, i) - H(j, j));
            H(i, j) = h_ij;
            H(j, i) = h_ij;
        }
    }

    return true;
}

}  // namespace gpr
