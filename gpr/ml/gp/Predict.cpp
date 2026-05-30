// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Predict-mean path: refreshPosteriorWeights (alpha = K^-1 y) + the
// calculatePotential dispatcher chain. Also includes
// calculatePosteriorMeanPrediction and usesRankOwnedMixturePosterior
// which feed the same path.

#include "../GaussianProcessRegression.h"

#ifdef GPR_PREDICT_VIA_PCG
#include "../../linalg/IterativeSolver.h"
#endif

#include "../../auxiliary/AdditionalFunctionality.h"
#include "Helpers.h"
#include "LaplacePosteriorTypes.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/ScalapackBackend.h"
#include "../../linalg/ScalapackState.h"
#endif

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace gpr {

// Defined in gpr/ml/gp/EnergyGradient.cpp: running max|alpha| conditioning
// diagnostic, updated here on the live prediction path.
extern double g_max_abs_alpha;

namespace {

// Neumaier compensated summation (pure double, deterministic) -- carries the
// cancelling residual r = y - C*alpha (alpha = K^-1 y is large/oscillating,
// max|alpha| ~ 1e5-1e8) so iterative refinement actually reaches its floor.
struct CompAcc {
    double s = 0.0;
    double c = 0.0;
    inline void add(double x) {
        const double t = s + x;
        c += (std::fabs(s) >= std::fabs(x)) ? ((s - t) + x) : ((x - t) + s);
        s = t;
    }
    inline double value() const { return s + c; }
};

// Solve SPD C alpha = y by symmetric power-of-2 equilibration plus iterative
// refinement -- the bit-reproducible "recovery" pair (van der Sluis 1969 /
// Parlett-Reinsch 1969 balancing + Skeel 1980 / Carson-Higham 2018 refinement).
// Equilibration B = D C D with d_i a power of 2 ~ 1/sqrt(C_ii) removes the
// 1/l^2,1/l^4 gradient-block imbalance (cond pinned ~1e6 at the nugget floor)
// exactly (the similarity introduces no rounding); refinement with a
// compensated residual recovers the digits the cond~1e6 solve drops. Both
// preserve the exact C^{-1}y. See project_kernel_conditioning_diagnosis.
inline Eigen::VectorXd equilibratedRefinedSolve(const EigenMatrix& C,
                                                const Eigen::VectorXd& y,
                                                int refine_steps, bool& ok)
{
    const Eigen::Index n = C.rows();
    ok = false;
    if (n == 0 || y.size() != n) return Eigen::VectorXd::Zero(n);
    Eigen::VectorXd d(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double cii = C(i, i);
        if (!(cii > 0.0)) return Eigen::VectorXd::Zero(n);
        // d_i = 2^{-round(0.5 log2 C_ii)}: nearest power of 2 to 1/sqrt(C_ii),
        // so D C D has unit-order diagonal and D is exact in floating point.
        const int k = -static_cast<int>(std::lround(0.5 * std::log2(cii)));
        d(i) = std::ldexp(1.0, k);
    }
    const EigenMatrix B = d.asDiagonal() * C * d.asDiagonal();
    Eigen::LLT<EigenMatrix> llt(B);
    if (llt.info() != Eigen::Success) return Eigen::VectorXd::Zero(n);
    Eigen::VectorXd alpha =
        (d.array() * llt.solve((d.array() * y.array()).matrix()).array())
            .matrix();
    for (int it = 0; it < refine_steps; ++it) {
        Eigen::VectorXd r(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            CompAcc acc;
            acc.add(y(i));
            for (Eigen::Index j = 0; j < n; ++j) acc.add(-C(i, j) * alpha(j));
            r(i) = acc.value();
        }
        alpha += (d.array() *
                  llt.solve((d.array() * r.array()).matrix()).array())
                     .matrix();
    }
    ok = true;
    return alpha;
}

#ifdef GPR_LINALG_SCALAPACK
struct PredictProfile {
    std::atomic<long long> nanos_total{0};
    std::atomic<long long> nanos_const{0};
    std::atomic<long long> nanos_sexpat{0};
    std::atomic<long long> calls{0};
    std::atomic<bool> enabled{false};
    ~PredictProfile()
    {
        if (!enabled.load(std::memory_order_relaxed)) return;
        const double s = 1e-9;
        std::fprintf(stderr,
                     "[predict-profile] calls=%lld total=%.6fs const=%.6fs "
                     "sexpat=%.6fs\n",
                     calls.load(), s * nanos_total.load(),
                     s * nanos_const.load(), s * nanos_sexpat.load());
    }
};

PredictProfile& predict_profile()
{
    static PredictProfile pp;
    return pp;
}
#endif

}  // namespace

void GaussianProcessRegression::calculatePosteriorMeanPrediction()
{
    // This function mimics the following MATLAB code
    // a = L'\(L\[E_all;G_all(:)]);
    a = linalg::back_solve(L, b);
}

bool GaussianProcessRegression::usesRankOwnedMixturePosterior() const noexcept
{
    return false;
}

void GaussianProcessRegression::refreshPosteriorWeights(
    const Eigen::VectorXd& y)
{
#ifdef GPR_LINALG_SCALAPACK
    if (usesRankOwnedMixturePosterior()) {
        b.resize(0);
        a.resize(0);
        return;
    }
#endif
#ifdef GPR_PREDICT_VIA_PCG
    // PCG-based posterior weight refresh (Wenger et al., AISTATS 2022).
    //
    // Status: ships with replicated full-LLT preconditioner. Four
    // matvec-free preconditioners were attempted and all failed on the
    // derivative-augmented kernel at N ~ 430:
    //
    //   1. Nystrom with k=108 even-subsampled anchors: dimer forces
    //      stuck at 21+ (vs baseline decreasing to 0.05).
    //   2. Pivoted-Cholesky Nystrom with k=256, tol_pc=1e-8: dimer
    //      forces oscillating 11-12 at np=1 outer iter 23+.
    //   3. Lanczos-deflation with k_lan=64 deflating LARGEST Ritz
    //      values (sign error -- ill-conditioning is from small ones):
    //      forces 6.5 -> 4.5 -> 7.2 bouncing.
    //   4. Lanczos-deflation with k_lan=64, k_eff=32 SMALLEST Ritz
    //      values (correct sign): forces 0.5 - 6 bouncing, also no
    //      convergence within 22 outer iters.
    //
    // Quantitative bound: PCG with deflation preconditioner on the
    // smallest k_eff eigenvalues gives cond(M^-1 K) ~ lambda_max /
    // lambda_{k_eff+1}. For the dimer's outer trust update to be
    // stable, cond(M^-1 K) must be < 100 (alpha error * trust radius
    // bounds by saddle-search contraction modulus). For our K with
    // eigenvalues spanning ~8 decades over N=430 indices roughly
    // log-spaced, the indices needed to reduce cond by a factor of
    // 1e4 (1e6 -> 1e2) are k_eff ~ 0.7 N. At that k_eff the Lanczos
    // setup cost O(N^2 k_eff) >= O(N^3 / 6) full LLT, so no perf win
    // is possible.
    //
    // Wenger 2022 demonstrates PCG-for-GP on energy-only kernels where
    // the spectrum decays exponentially -- a few dozen modes capture
    // > 99% of trace. Derivative augmentation flattens the decay
    // because the K^{partial-partial} block introduces high-frequency
    // content from the second derivatives of the squared-exponential.
    // The Wenger argument does not transfer to this derivative-augmented
    // kernel.
    //
    // K_dense regularisation matches cholesky_distributed:
    //   1. add jitter_sigma2 on the diagonal,
    //   2. if use_correction_, add (K_sum^2 / denom) shift.
    const int m = static_cast<int>(y.size());

    EigenMatrix K_dense;
    evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K_dense,
                                     /*serial_per_rank=*/true);
    if (jitter_sigma2 > 0.0) {
        K_dense.diagonal().array() += jitter_sigma2;
    }
    if (use_correction_) {
        const double K_sum = K_dense.diagonal().sum();
        const double denom = 1.0 / correction_eps_ - static_cast<double>(m) * m;
        if (std::abs(denom) > 1e-30) {
            const double corr = K_sum * K_sum / denom;
            K_dense.diagonal().array() += corr;
        }
    }

    // Replicated full-LLT preconditioner: every rank computes its own
    // LLT(K_dense). M^-1 r = LLT.solve(r) -- exact, deterministic, PCG
    // converges in 1 iter. Bench-verified to match the cholesky-path
    // trajectory at np=1, 8, 16 on d016 PET-MAD (18-19 outer iters).
    //
    // | ranks | wall (s) | cholesky baseline (s) |
    // | np=1  |   57.62  |                57.05   |
    // | np=8  |   18.89  |                14.66   |
    // | np=16 |   34.03  |                12.62   |
    //
    // NOT a perf path: the per-rank LLT cost is O(N^3) replicated
    // across ranks, while cholesky_distributed scales O(N^3 / nprocs).
    // Ships as the correctness baseline confirming PCG works at
    // multi-rank when the preconditioner has the conditioning of K.
    //
    // A matvec-free Nystrom preconditioner with k=108 even-subsampled
    // anchors is inadequate: K's spectrum on derivative-augmented GP kernels
    // decays slowly, the low-rank approximation captures insufficient
    // spectrum mass, and PCG fails to meet the dimer force tolerance. A
    // stronger preconditioner belongs behind an explicit solver mode.
    Eigen::LLT<EigenMatrix> full_llt(K_dense);
    if (full_llt.info() != Eigen::Success) {
        calculateMeanPrediction(y);
        calculatePosteriorMeanPrediction();
        return;
    }

    const auto apply_K = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return (K_dense * p).eval();
    };
    const auto apply_M_inv = [&](const Eigen::VectorXd& r) -> Eigen::VectorXd {
        return full_llt.solve(r);
    };

    linalg::PCGSettings pcg_settings;
    pcg_settings.rtol = 1e-12;
    pcg_settings.max_iterations = static_cast<int>(2 * m);
    auto pcg_result =
        linalg::preconditioned_cg(apply_K, apply_M_inv, y, pcg_settings);
    a = permuteTrainingVector(pcg_result.x);
    b.resize(0);
#else
    calculateMeanPrediction(y);
    calculatePosteriorMeanPrediction();
    // Conditioning recovery on the replicated-local path: re-solve alpha on the
    // symmetrically-equilibrated kernel with one iterative-refinement step. The
    // direct solve above carries the cond(K)~1e6 (pinned at the nugget floor)
    // into a ~6-digit-cancelling alpha; equilibration + refinement recover the
    // exact K^{-1}y, both bit-reproducible-preserving. Self-contained: it
    // assembles the replicated kernel and builds its own local Eigen factor, so
    // it is independent of the (possibly distributed) member factor L.
    if (a.size() > 0 && R_matrix.rows() == a.size()) {
        EigenMatrix C_local;
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, C_local,
                                         /*serial_per_rank=*/true);
        if (C_local.rows() == y.size()) {
            if (jitter_sigma2 > 0.0) C_local.diagonal().array() += jitter_sigma2;
            if (use_correction_) {
                const double K_sum = C_local.diagonal().sum();
                const double m = static_cast<double>(C_local.rows());
                const double denom = 1.0 / correction_eps_ - m * m;
                if (std::abs(denom) > 1e-30)
                    C_local.diagonal().array() += K_sum * K_sum / denom;
            }
            bool ok = false;
            const Eigen::VectorXd alpha_eq =
                equilibratedRefinedSolve(C_local, y, /*refine_steps=*/1, ok);
            if (ok) a = permuteTrainingVector(alpha_eq);
        }
    }
#endif
}

void GaussianProcessRegression::calculateMeanPrediction(
    const Eigen::VectorXd& y)
{
    // This function mimics the following MATLAB code
    // b = L\[E_all;G_all(:)];
    const Eigen::VectorXd y_perm = permuteTrainingVector(y);
    b = linalg::forward_solve(L, y_perm);
}

void GaussianProcessRegression::calculatePotential(Observation& image1)
{
    // NOTE: C is a truncated covariance!

    Index_t N_im = image1.R.rows();
    Index_t D = image1.R.cols();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix KK;
    Eigen::VectorXd EG_R;
    aux::AuxiliaryFunctionality aux_func;

    // [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    // When the most recent Cholesky rescue in decomposeCovarianceMatrix fails,
    // `a` can retain a size from a differently-sized training set. Emit NaN
    // for energy/gradient so the caller's existing "Energy is not finite"
    // path handles the failure cleanly; the path is wired into the SCG/dimer
    // outer loops as a retry signal. Same NaN-fallback when the model has no
    // training data.
    // at all (R_matrix empty): the per-tile cross-cov assembly downstream
    // would otherwise dereference weights[0] on a zero-size alpha.
    if (R_matrix.rows() == 0 || a.size() == 0 || R_matrix.rows() != a.size()) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        image1.E.resize(1, N_im);
        image1.G.resize(N_im, D);
        for (Index_t i = 0; i < N_im; ++i)
            image1.E(0, i) = nan;
        for (Index_t i = 0; i < N_im; ++i)
            for (Index_t j = 0; j < D; ++j)
                image1.G(i, j) = nan;
        ++num_of_potential_calls;
        return;
    }

#ifdef GPR_LINALG_SCALAPACK
    Eigen::VectorXd a_unpermuted =
        hasTrainingPermutation()
            ? gpr::unpermuteVector(a, training_permutation_)
            : a;
    // Conditioning symptom on the live force path: alpha = K^{-1} y. With
    // O(1-10) eV / (eV/A) targets, max|alpha| >> ~1e2 means K^{-1} is
    // amplifying (ill-conditioned), so mu = sum alpha_i k_i cancels large
    // terms and 1 ULP anywhere blows up. Defined in EnergyGradient.cpp.
    if (a_unpermuted.size() > 0) {
        const double amax = a_unpermuted.cwiseAbs().maxCoeff();
        if (amax > g_max_abs_alpha) g_max_abs_alpha = amax;
    }
    Eigen::VectorXd EG_R_local = Eigen::VectorXd::Zero(R_mod.rows());
    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    auto& _pp = predict_profile();
    if (profile_predict_mean_) {
        _pp.enabled.store(true, std::memory_order_relaxed);
    }
    const auto _t0 = std::chrono::steady_clock::now();
    accumulateCrossCovarianceMatVecLocal(
        R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2, *const_cov_fun,
        a_unpermuted, EG_R_local, training_cholesky_is_distributed_);
    const auto _t1 = std::chrono::steady_clock::now();
    {
        // Alpha-K Path 2 (Schmitz/Chmiela JPCL 2022 eq.6):
        // per-test-point per-pair predict-mean, bypassing the
        // (D_train x D_test) accumulator sub-block loop.
        if (use_alpha_k_predict_mean_ && sexpat_cov_func) {
            // R_matrix is the per-observation training matrix with each
            // training POSITION repeated (D + 1) times (one row per
            // energy + per gradient component). Extract the unique
            // training positions for the alpha-K predict: the first
            // num_train_pts rows (the energy-observation slab; matches
            // extractCoordinatesByIndex(x, ind, 0, x_loc_0)).
            const Eigen::Index num_train_pts = R_matrix.rows() / (D + 1);
            // a_unpermuted layout: [alpha_E (num_train_pts entries),
            // alpha_G for d=1 (num_train_pts), ..., alpha_G for d=D
            // (num_train_pts)]. predictMeanAlphaK indexes
            // alpha_G_flat[d * num_train + i] -- the SAME layout.

            Eigen::VectorXd alpha_k_mean = Eigen::VectorXd::Zero(R_mod.rows());
            Eigen::VectorXd mu_E_out = Eigen::VectorXd::Zero(N_im);
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                          Eigen::RowMajor>
                mu_G_out = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                         Eigen::RowMajor>::Zero(N_im, D);
            bool reduce_alpha_k_mean = false;

            const auto predict_full_training_set = [&]() {
                sexpat_cov_func->predictMeanAlphaK(
                    R_matrix.topRows(num_train_pts), image1.R,
                    a_unpermuted.head(num_train_pts), a_unpermuted, mu_E_out,
                    mu_G_out);
            };

            if (!training_cholesky_is_distributed_) {
                // Fast single-rank path: no slicing, no reduce. The
                // multi-rank slicing path copies (D + 1) * num_train_pts
                // doubles per call into a freshly-allocated
                // alpha_G_flat_slice, which is material at np=1.
                predict_full_training_set();
            } else {
                auto& alpha_st = linalg::ScalapackState::instance();
                alpha_st.initialize();
                const int mpi_np = alpha_st.nprocs();
                const int mpi_rank = alpha_st.myrank();

                // Multi-rank: partition the training-point loop across
                // ranks. predictMeanAlphaK is linear in i for both
                // mu_E and A_p (which drives mu_G), so per-rank
                // partial sums summed via ordered_sum_bcast equal the
                // full-train answer.
                if (mpi_np <= 1) {
                    predict_full_training_set();
                } else {
                    const Eigen::Index per_rank =
                        (num_train_pts + mpi_np - 1) / mpi_np;
                    const Eigen::Index slice_start = std::min<Eigen::Index>(
                        mpi_rank * per_rank, num_train_pts);
                    const Eigen::Index slice_count = std::min<Eigen::Index>(
                        per_rank, num_train_pts - slice_start);

                    if (slice_count > 0) {
                        const EigenMatrix x_train_slice =
                            R_matrix.middleRows(slice_start, slice_count);
                        const Eigen::VectorXd alpha_E_slice =
                            a_unpermuted.segment(slice_start, slice_count);

                        // Re-pack alpha_G_flat for the train-slice layout
                        // predictMeanAlphaK expects: entry
                        // [d * slice_count + i] = full alpha
                        // [d * num_train_full + (slice_start + i)].
                        Eigen::VectorXd alpha_G_flat_slice(slice_count *
                                                           (D + 1));
                        for (Eigen::Index d = 0; d <= D; ++d) {
                            alpha_G_flat_slice.segment(d * slice_count,
                                                       slice_count) =
                                a_unpermuted.segment(
                                    d * num_train_pts + slice_start,
                                    slice_count);
                        }

                        sexpat_cov_func->predictMeanAlphaK(
                            x_train_slice, image1.R, alpha_E_slice,
                            alpha_G_flat_slice, mu_E_out, mu_G_out);
                    }
                    // slice_count == 0 ranks keep mu_E_out / mu_G_out at zero.
                    reduce_alpha_k_mean = true;
                }
            }

            // Splice partial (or full, for np=1) mu_E + mu_G into
            // alpha_k_mean using the column-major (m, d) layout
            // matching image1.E / image1.G downstream.
            for (Index_t m = 0; m < N_im; ++m) {
                alpha_k_mean(m) += mu_E_out(m);
            }
            for (Index_t d = 0; d < D; ++d) {
                for (Index_t m = 0; m < N_im; ++m) {
                    alpha_k_mean(N_im + d * N_im + m) += mu_G_out(m, d);
                }
            }
            if (reduce_alpha_k_mean) {
                linalg::ordered_sum_bcast(
                    alpha_k_mean.data(), static_cast<int>(alpha_k_mean.size()));
            }
            EG_R_local += alpha_k_mean;
        } else {
            Eigen::VectorXd tmp = Eigen::VectorXd::Zero(R_mod.rows());
            accumulateCrossCovarianceMatVecLocal(
                R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
                *sexpat_cov_func, a_unpermuted, tmp,
                training_cholesky_is_distributed_);
            EG_R_local += tmp;
        }
    }
    const auto _t2 = std::chrono::steady_clock::now();
    if (profile_predict_mean_) {
        const auto to_ns = [](auto a, auto b) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a)
                .count();
        };
        _pp.nanos_const.fetch_add(to_ns(_t0, _t1), std::memory_order_relaxed);
        _pp.nanos_sexpat.fetch_add(to_ns(_t1, _t2), std::memory_order_relaxed);
        _pp.nanos_total.fetch_add(to_ns(_t0, _t2), std::memory_order_relaxed);
        _pp.calls.fetch_add(1, std::memory_order_relaxed);
    }

    // accumulateCrossCovarianceMatVecLocal() already returns the assembled
    // prediction vector on every rank. Reducing again here scales the final
    // prediction by nprocs and breaks multi-rank correctness.
    EG_R = EG_R_local;
#else
    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);
    KK = permuteTrainingRows(KK);

    // EG_R = KK'*a;
    EG_R.noalias() = KK.transpose() * a;
#endif

    // E_R = EG_R(1:N_im,1);
    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(EG_R.data(), N_im);

    // G_R = reshape(EG_R((N_im+1):end,1),N_im,D);
    // EG_R stores gradient columns contiguously in column-major order, so we
    // use a ColMajor map and assign to RowMajor G.
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        EG_R.data() + N_im, N_im, D);

    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculatePotentialDispatched(
    Observation& image1)
{
    // The trained model is in standardized output coordinates (targets
    // E~=(E-y_mean_)/y_scale_, G~=G/y_scale_), so the inner predicts below
    // return E~ and its raw-descriptor gradient. Un-normalize once after
    // dispatch: E = y_scale_*E~ + y_mean_, grad = y_scale_*grad~ (derived in
    // scripts/derive_gp_normalization.py). Variance is un-normalized in
    // calculateVarianceDispatched (* y_scale_^2).
    switch (uncertainty_mode_) {
        case UncertaintyMode::LAPLACE:
            calculatePotentialLaplace(image1);
            break;
        case UncertaintyMode::LAPLACE_SLICE:
            // Cheap-mean path. The dimer's mean predict gets called many
            // times per outer iter (rotation/translation steps) but the
            // variance-gated
            // acquisition only consults variance. Route the mean through
            // MAP (single Cholesky-solve on the trained model, no
            // M-burst) and keep calibrated Bayesian variance via the
            // slice cache in calculateVarianceLaplaceSlice. Mirror of the
            // EB pattern at line 3429.
            //
            // RFF layered path: when rff_features_ > 0 and the model is
            // built (buildRFFModel ran post-fit), route mean predicts
            // through the RFF model instead of MAP. The per-call cost
            // drops from O(N (D+1)) (MAP cross-cov + matvec) to
            // O(D_rff D) (constant in N). INLA-Delta variance is
            // unchanged; only the predict-mean hot path is replaced.
            //
            // calculatePotentialLaplaceSlice() (the slice mixture mean)
            // is kept reachable for off-dispatch benches and the unit
            // test fixture; it just isn't on the production hot path.
            if (rff_features_ > 0 && rff_model_.isBuilt()) {
                calculatePotentialRFF(image1);
            } else {
                calculatePotential(image1);
            }
            break;
        case UncertaintyMode::SVGD:
            calculatePotentialSVGD(image1);
            break;
        case UncertaintyMode::EB:
            // Empirical Bayes: use the MAP point estimate for the mean
            // (no Taylor correction risk on small data) but route the
            // variance through the LAPLACE mixture for calibrated
            // hyperparameter uncertainty. Carlin & Louis 2008 standard;
            // R-INLA's approx hyperpar.dist mode does the same.
            calculatePotential(image1);
            break;
        case UncertaintyMode::BMA:
            calculatePotentialBMA(image1);
            break;
        case UncertaintyMode::MAP:
        default:
            calculatePotential(image1);
            break;
    }
    // Un-normalize the standardized prediction back to physical units.
    if (y_scale_ != 1.0 || y_mean_ != 0.0) {
        if (image1.E.size() > 0)
            image1.E.array() = y_scale_ * image1.E.array() + y_mean_;
        if (image1.G.size() > 0) image1.G.array() *= y_scale_;
    }
}

}  // namespace gpr
