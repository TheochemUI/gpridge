// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Hilbert-Schmidt SVD (HS-SVD) stable basis for the squared-exponential /
// Gaussian kernel -- the conditioning fix that makes the working interpolation
// matrix O(1)-conditioned INDEPENDENT of the nugget (the nugget only floors
// cond at 1/eps ~ 1e4; the stable basis removes the ill-conditioning at the
// representation level).
//
// Algorithm (validated numerically in scripts/hssvd_prototype.py: cond(K)
// 1.8e18 -> cond(Psi) 1.000, interpolant identical to 5e-9):
//   K(X,X) = Phi Lambda Phi^T = A A^T,  A = Phi diag(sqrt(lambda))  (M x N)
//   thin SVD  A = U S V^T
//   stable basis  Psi(x) = A(x) V S^{-1}     (= U at the nodes, orthonormal)
//   The nearest orthonormal polar factor of the retained columns is computed
//   only in StableBasisND::factorize. The dual-kernel paths and
//   factorizeGPCartesian keep the SVD factor.
//   drop the Mercer tail  S_i <= sv_rtol * S_0  (else 1/S reinjects cond)
// The eigenfunctions phi_n / eigenvalues lambda_n are the Fasshauer-McCourt
// Gaussian Mercer pair (symbolically verified in scripts/derive_hssvd_gradient
// .py), evaluated via a stably-scaled Hermite recurrence (numpy hermval
// overflows for the large n the flat regime needs).
//
// References:
//   Fasshauer & McCourt, "Stable Evaluation of Gaussian RBF Interpolants",
//     SIAM J. Sci. Comput. 34(2):A737-A762, 2012.  doi:10.1137/110824784
//   Fornberg, Larsson & Flyer, "Stable Computations with Gaussian RBF",
//     SIAM J. Sci. Comput. 33(2):869-892, 2011.    doi:10.1137/09076756X
//   Fasshauer & McCourt, "Kernel-based Approximation Methods using MATLAB",
//     World Scientific, 2015.  doi:10.1142/9335

#ifndef GPR_ML_GP_STABLE_BASIS_H_
#define GPR_ML_GP_STABLE_BASIS_H_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/linalg/MpiContext.h"
#include "gpr/ml/gp/ExtendedReal.h"
#include "gpr/ml/gp/RigidNullDeflation.h"

namespace gpr {
namespace linalg {
class BackendContext;
}

namespace detail {

[[nodiscard]] bool useGpuEigensolverForProcessCount(int process_count) noexcept;
[[nodiscard]] bool useRankBlockKernelAppend(
    bool gpu_full_eigensolver_available) noexcept;
[[nodiscard]] bool gpuFullKernelEigensolverAvailable() noexcept;
[[nodiscard]] bool gpuFullKernelEigensolverAvailable(
    const linalg::MpiContext& process_group) noexcept;

}  // namespace detail

struct StableBasisPosteriorWeights {
    Eigen::VectorXd alpha;
    Eigen::VectorXd reduced;
};

struct BorderedVarianceInterval {
    double lower = 0.0;
    double upper = 0.0;
};

/// ClampNegative treats the inputs as a PSD bordered covariance: a negative
/// lower endpoint becomes 0 when the upper endpoint is nonnegative, and a
/// negative upper endpoint is refused. PreserveSigned reports the signed
/// Schur value, including a negative one.
enum class BorderedSchurSign { ClampNegative, PreserveSigned };

/// The noise a trained stable basis conditions on, and how far the factor's
/// backward error eats into it. `floored` is the condition-floored noise
/// that every mean, log-determinant and LOO route inverts;
/// `certificate_gap` = eps_k - lambda_min_cert, so M = K + floored I is
/// certified positive definite exactly when floored > certificate_gap.
/// `interval` is that same floored noise: both enclosure endpoints are
/// proved there. A platform that cannot form the extended-precision factor
/// reports `certified` false and an infinite gap. All noise values are in
/// the units of the sigma2 passed to the report; the GP converts them to
/// the physical output frame.
struct BorderedNoiseReport {
    double requested = 0.0;
    double floored = 0.0;
    double certificate_gap = 0.0;
    double interval = 0.0;
    bool floor_active = false;
    bool certified = false;
};

// 1D HS-SVD stable basis for K(x,z) = exp(-eps^2 (x-z)^2). The d-dimensional
// separable SE kernel composes these per descriptor dimension via the
// tensor-product eigenfunctions (build-out); this 1D core is the validated
// kernel of the algorithm.
class StableBasis1D {
public:
    // Factorize on training nodes x (length M). eps = shape parameter
    // (eps^2 = inv_l2 / 2 for the SexpatCF per-pairtype length scale); alpha =
    // global scale of the Gaussian weight (a tuning knob, O(1)); n_extra =
    // eigenfunctions beyond M (N = M + n_extra); sv_rtol drops the Mercer tail.
    void factorize(const Eigen::VectorXd& x, double eps, double alpha,
                   int n_extra = 20, double sv_rtol = 1e-13);

    // Solve Psi_X b = y in least-squares sense (Psi_X is M x rank, consistent
    // to Mercer-truncation accuracy). Returns the stable-basis coefficients b.
    Eigen::VectorXd solve(const Eigen::VectorXd& y) const;

    // Evaluate the stable basis at new points: Psi(x*) = A(x*) V S^{-1}.
    Eigen::MatrixXd evalBasis(const Eigen::VectorXd& xstar) const;

    // Predict s(x*) = Psi(x*) b.
    Eigen::VectorXd predict(const Eigen::VectorXd& xstar,
                            const Eigen::VectorXd& b) const;

    double conditionNumber() const;  // cond(Psi_X); ~1 when stable
    int rank() const
    {
        return rank_;
    }

    // Eigenfunctions phi_n(x) and their shape-parameter (hyperparameter)
    // derivative d phi_n/d eps, evaluated together via the normalized
    // recurrence carried in parallel. Closed forms verified in
    // scripts/derive_hssvd_eps_gradient.py. Needed for the tensor dA path:
    // dA = dPhi diag(sqrt_lam) + Phi diag(d sqrt_lam/d eps).
    void eigenfunctionsWithEpsDerivative(const Eigen::VectorXd& x,
                                         Eigen::MatrixXd& Phi,
                                         Eigen::MatrixXd& dPhi_deps) const;
    // d sqrt(lambda_n)/d eps, length N.
    Eigen::VectorXd sqrtLambdaEpsDerivative() const;
    const Eigen::VectorXd& sqrtLambda() const
    {
        return sqrt_lam_;
    }

private:
    // Hermite-Gaussian eigenfunctions phi_n(x), n=0..N-1, at the points x.
    // Stably-scaled three-term recurrence (avoids 2^n n! overflow).
    Eigen::MatrixXd eigenfunctions(const Eigen::VectorXd& x) const;

    double eps_ = 0.0;
    double alpha_ = 1.0;
    double beta_ = 1.0;
    double delta2_ = 0.0;
    int N_ = 0;
    int M_ = 0;
    int rank_ = 0;
    Eigen::VectorXd sqrt_lam_;  // sqrt(lambda_n), length N
    Eigen::MatrixXd W_;         // V S^{-1}, N x rank
    Eigen::MatrixXd Psi_X_;     // A(X) W, M x rank (= U[:, kept])
};

// d-dimensional, GRADIENT-ENHANCED HS-SVD stable basis for the separable SE
// kernel K(x,z) = prod_k exp(-eps_k^2 (x_k - z_k)^2) over d descriptor
// dimensions (per-dimension shape eps_k = the per-pairtype length scale of
// SexpatCF). The Mercer pair is the tensor product of the 1D pairs; gradient
// observations contribute design rows d/dx_j Phi_alpha(x) sqrt(lambda_alpha)
// stacked with the energy rows Phi_alpha(x) sqrt(lambda_alpha), so the SAME
// thin-SVD stable basis conditions the whole [[K_EE,K_Eg],[K_gE,K_gg]] system.
// Validated in scripts/hssvd_gradient_prototype.py (cond 6.4e13 -> 1.0,
// off-node energy 1.5e-6 / gradient 4.4e-6) and symbolically in
// scripts/derive_hssvd_gradient.py (A_full A_full^T == K_full to 2.2e-16).
/// Leave-one-out variance calibration factor from posterior weights alpha
/// and the diagonal of the noisy precision (K + sigma2 I)^-1: the median
/// squared LOO z-score over the chi-square(1) median, floored at 1. Shared
/// by the dense Cholesky and HS-SVD backends.
double looVarianceCalibrationFactor(const Eigen::VectorXd& alpha,
                                    const Eigen::VectorXd& inv_diag);

/// Certify unit LOO calibration using diag(L) without forming diag(K^-1).
/// An inconclusive bound returns false and requires the full LOO statistic.
bool looCalibrationIsUnityFromCholeskyDiagonal(const Eigen::VectorXd& alpha,
                                               const Eigen::VectorXd& diagonal);

/// @brief Project a rounded covariance onto the positive-semidefinite cone
/// while preserving its nonnegative diagonal exactly.
///
/// Returns false for a non-square, non-finite or negative-diagonal input,
/// when a correlation ratio is not finite, when a negative eigenvalue of
/// that correlation exceeds the rounding tolerance, or when the correlation
/// eigensolver fails. A smaller negative eigenvalue is projected away.
[[nodiscard]] bool stabilizePosteriorCovariance(Eigen::MatrixXd& covariance);

class StableBasisND {
public:
    StableBasisND();
    explicit StableBasisND(std::shared_ptr<linalg::BackendContext> context);
    /// Likelihood variance (noise + jitter) the plateau chop must respect:
    /// a component with s^2 > chop_tol * sigma2 is never dropped, because
    /// its removal perturbs (K + sigma2 I)^-1 by s^2/sigma2 relative.
    void setChopNoiseVariance(double sigma2) noexcept
    {
        chop_sigma2_ = sigma2;
    }
    [[nodiscard]] double chopNoiseVariance() const noexcept
    {
        return chop_sigma2_;
    }
    /// Largest eigenvalue discarded by the last truncation (0 when none).
    [[nodiscard]] double droppedEigenvalueMax() const noexcept
    {
        return dropped_s2_max_;
    }
    /// @brief Largest signal eigenvalue represented by the discarded
    /// covariance complement.
    ///
    /// A complement below the eigensolver's backward-error threshold is the
    /// null space of the retained model and therefore has eigenvalue zero.
    [[nodiscard]] double covarianceComplementEigenvalue() const noexcept
    {
        return dropped_s2_max_;
    }
    /// Weight of the complement (I - Psi Psi^T) in (K + sigma2 I)^-1:
    /// 1/(dropped_s2_max + sigma2), the lower end of the exact range.
    [[nodiscard]] double complementWeight(double sigma2) const noexcept
    {
        // A full orthogonal basis has no complement. Its rounded projector
        // residual must not be amplified by the inverse noise variance.
        if (Psi_.cols() == Psi_.rows()) return 0.0;
        // The exact weight of a dropped component in (K + sigma2 I)^-1 lies
        // in [1/(s2_drop_max + sigma2), 1/sigma2]; the lower end never
        // overshoots the explicit posterior and is exact to
        // s2_drop_max/sigma2 relative. It applies to the targets too: the
        // observation noise lives in the null directions of K, and the
        // weights carry y_null/sigma2 exactly as the dense factor does.
        // Callers form the complement from residual vectors, never from a
        // difference of squared norms, so rounding in a null direction
        // enters as norm(r)^2 ~ eps^2 and not as eps/sigma2.
        const double d = dropped_s2_max_ + sigma2;
        return (d > 0.0 && std::isfinite(d)) ? 1.0 / d : 0.0;
    }
    /// Complement weight for posterior covariance:
    /// 1/(max(dropped_s2_max, n eps s2_max) + sigma2).
    ///
    /// A dropped eigenvalue below the resolution n eps s2_max is recorded as
    /// zero, so complementWeight gives it 1/sigma2. That overshoots its exact
    /// weight 1/(s2 + sigma2) by s2/sigma2 relative, which is O(1) once
    /// sigma2 sits at the condition floor (itself ~ n eps s2_max). A joint
    /// covariance K - K* W K* with W above (K + sigma2 I)^-1 in any direction
    /// is indefinite, and the training-row identity sigma2 I - sigma2^2 W
    /// pairs a zero complement variance with a nonzero mixed entry. Bounding
    /// the dropped spectrum by the resolution keeps W <= (K + sigma2 I)^-1:
    /// every covariance block then conditions the prior
    /// Psi S^2 Psi^T + (1/w_c - sigma2)(I - Psi Psi^T) >= K on the same
    /// observations. The bound is fixed by the factorization, not by the
    /// eigensolver's rounding, so it does not move between evaluations.
    [[nodiscard]] double covarianceComplementWeight(
        double sigma2) const noexcept
    {
        if (Psi_.cols() == Psi_.rows()) return 0.0;
        // maxCoeff rather than Sr_(0): the bound must not depend on every
        // factorization path storing the spectrum in descending order.
        const double s_max = Sr_.size() > 0 ? Sr_.cwiseAbs().maxCoeff() : 0.0;
        const double s2_max = std::isfinite(s_max) ? s_max * s_max : 0.0;
        const double resolution =
            static_cast<double>(std::max<Eigen::Index>(1, Psi_.rows())) *
            std::numeric_limits<double>::epsilon() * s2_max;
        const double d = std::max(dropped_s2_max_, resolution) + sigma2;
        return (d > 0.0 && std::isfinite(d)) ? 1.0 / d : 0.0;
    }
    void recordDroppedSpectrum(const Eigen::VectorXd& S);
    /// Process-wide count of kernel eigenfactorizations (full and append),
    /// the O(m^3) operations of this backend; read per outer iteration by
    /// the driver's report line.
    static std::size_t factorizationCount() noexcept;
    // Factorize on training points X (M x d). eps = per-dimension shape (length
    // d); alpha = Gaussian-weight global scale (O(1)); max_degree = graded
    // total-degree truncation of the tensor multi-index set (abs(alpha) <=
    // max_degree); gradient_enhanced stacks the d gradient rows per point;
    // sv_rtol drops the Mercer tail. Observation order: M energy rows, then for
    // each point its d gradient-component rows (matches a [E ; G] target).
    // The nearest orthonormal polar factor of the retained columns is
    // computed only in this function. factorizeGPCartesian and the dual
    // kernel paths keep the SVD factor.
    void factorize(const Eigen::MatrixXd& X, const Eigen::VectorXd& eps,
                   double alpha, int max_degree, bool gradient_enhanced,
                   double sv_rtol = 1e-13);

    // Factorize for the PRODUCTION gradient-enhanced GP, whose gradient
    // observations are CARTESIAN forces, not descriptor-space gradients. The
    // separable SE kernel K = overall_scale * prod_k exp(-eps_k^2 (q_k-q'_k)^2)
    // over the inverse-distance descriptors q matches SexpatCF exactly
    // (eps_k = 1/l_pairtype(k), overall_scale = magnSigma2; proven in
    // scripts/derive_hssvd_sexpat_equiv.py). The energy design row is
    // Phi(q_i) diag(sqrt(lambda)); a Cartesian-force row (config i, component
    // c) is the descriptor-gradient feature contracted with the descriptor
    // Jacobian column:
    //   sum_k (d/dq_k Phi(q_i)) sqrt(lambda) * J_i(k, c),   J_i = dq/dx.
    // X = descriptor matrix (M x d); jacobians[i] = (d x C). Every
    // observation must provide the same positive number C of complete
    // gradient channels.
    //
    // Gradient-row order:
    //   component_major=false (default): M energy rows, then per config its
    //     C_i gradient rows -- [E ; (G_0 of cfg0..), (G_1 of cfg0..), ...].
    //   component_major=true: M energy rows, then per component across all
    //     configs -- [E ; G_{*,0} ; G_{*,1} ; ...], matching the production GP
    //     target (assembleVectorFromEnergyAndGradient ships G column-major) and
    //     the a_unpermuted layout. Requires every jacobians[i] to share the
    //     same column count C.
    // sketch_size > 0 selects the randomized range finder (Halko-Martinsson-
    // Tropp, SIAM Review 2011, Alg 4.4 + 5.1) instead of the dense BDCSVD: it
    // sketches the N-mode design to an nobs x sketch_size range basis (one pass
    // + n_power_iter subspace iterations), giving the same top-rank Psi/Sr/W to
    // the truncation tolerance WITHOUT forming the Gram A A^T (conditioning
    // preserved). Cheaper when the numerical rank << min(nobs, N); the sketched
    // GEMMs (A*Omega, Q^T A) are the distribution surface for the ScaLAPACK
    // path. sketch_size auto-expands (doubling, capped at nobs) if the
    // recovered rank saturates the sketch. sketch_size <= 0 keeps the
    // deterministic SVD. mode_prune_rtol > 0 applies the Mercer /
    // Karhunen-Loeve truncation up front: graded multi-indices whose
    // sqrt(lambda) falls below mode_prune_rtol * max_k sqrt(lambda_k) are
    // dropped before the eigenfunction-tensor build, since their design columns
    // (scaled by sqrt(lambda)) sit below the SVD tail and cannot yield a
    // retained singular vector. This cuts the build (the dominant decompose
    // cost) and the SVD from N modes to the numerically significant few (e.g.
    // 79/2925 on 01_hcn) without changing the retained rank / singular values.
    // 0 disables.
    void factorizeGPCartesian(const Eigen::MatrixXd& X,
                              const Eigen::VectorXd& eps, double alpha,
                              double overall_scale, int max_degree,
                              const std::vector<Eigen::MatrixXd>& jacobians,
                              bool component_major = false,
                              double sv_rtol = 1e-13, int sketch_size = 0,
                              int n_power_iter = 2,
                              double mode_prune_rtol = 0.0,
                              double sv_abs_tol = 0.0);

    // Factorize a high-dimensional descriptor kernel whose training descriptors
    // lie in a low-dimensional affine span. U is the coordinate matrix in that
    // span (M x r). jac_tangent[i] is B^T dq_i/dx and jac_normal[i] is
    // (I-BB^T)dq_i/dx in the original descriptor coordinates. The design uses
    // the r-dimensional Mercer tensor basis for the affine span plus explicit
    // first normal-derivative columns, preserving the full descriptor-space
    // Gaussian energy/force covariance without enumerating a d-dimensional
    // tensor product.
    void factorizeGPCartesianAffine(
        const Eigen::MatrixXd& U, const Eigen::VectorXd& eps, double alpha,
        double overall_scale, int max_degree,
        const std::vector<Eigen::MatrixXd>& jac_tangent,
        const std::vector<Eigen::MatrixXd>& jac_normal,
        bool component_major = false, double sv_rtol = 1e-13,
        int sketch_size = 0, int n_power_iter = 2, double mode_prune_rtol = 0.0,
        double sv_abs_tol = 0.0);

    // Dual-kernel HS-SVD factorization. sv_chop_tol > 0 enables an
    // Aurentz-Trefethen standardChop plateau cutoff (doi:10.1145/2998442) on
    // the singular spectrum as an experimental rank policy; sv_rtol/sv_abs_tol
    // remain the exact-path truncation controls.
    void factorizeKernel(const Eigen::MatrixXd& kernel, double sv_rtol = 1e-13,
                         double sv_abs_tol = 0.0, double sv_chop_tol = 0.0);
    // Exact dual-kernel factorization: the full spectrum (cuSOLVER when a GPU
    // is usable, else the host Eigen eigensolver), with the arrowhead border
    // extension and the value-range cut. The name is the configuration key's;
    // the host path no longer calls LAPACK DSYEVR, whose OpenBLAS kernels
    // changed the eigenvectors with OPENBLAS_CORETYPE. Returns false when the
    // eigensolver fails; callers keep factorizeKernel as the fallback.
    bool factorizeKernelLapackRrr(const Eigen::MatrixXd& kernel,
                                  double sv_rtol = 1e-13,
                                  double sv_abs_tol = 0.0,
                                  double sv_chop_tol = 0.0,
                                  bool allow_value_range = false);
    // Objective factorization from the ALREADY-noisy kernel C = K + sigma2 I.
    // Eigendecomposes C directly and retains the full noisy spectrum
    // mu_i = eig(C)_i (>= sigma2 for a PSD signal kernel). The signal singular
    // values Sr_(i) = sqrt(max(0, mu_i - sigma2)) and Psi columns are stored
    // for the shrink/predict paths, but logDetNoisy / noisyPosteriorWeights /
    // solveNoisy use mu_i directly so the marginal-likelihood logdet and
    // quadratic form never form the cancelling difference mu_i - sigma2. This
    // is the precision-preserving path the hyperparameter objective needs to
    // match the Cholesky reference on ill-conditioned (near-duplicate) C.
    // No mode is dropped: the full orthonormal eigenbasis of C is retained, so
    // the quadratic form and logdet are exact eigen-contractions.
    void factorizeNoisyKernel(const Eigen::MatrixXd& noisy_kernel,
                              double sigma2);
    // Same host eigensolver as factorizeKernelLapackRrr (Eigen's
    // self-adjoint solver, or cuSOLVER at one rank when a GPU is present).
    // The name is historical. Returns false when the eigensolver fails.
    bool factorizeNoisyKernelLapackRrr(const Eigen::MatrixXd& noisy_kernel,
                                       double sigma2);
#ifdef GPR_LINALG_SCALAPACK
    // Distributed exact dual-kernel factorization. The order threshold is
    // kMinDistributedSymmetricEigenOrder (1). At or above that order, with
    // more than one rank and unconstrained library reductions enabled, the
    // eigensolve is PDSYEV, then PDSYEVR or PDSYEVD, or SLATE heev. Otherwise
    // the host path is Eigen's self-adjoint solver.
    bool factorizeKernelDistributed(const Eigen::MatrixXd& kernel,
                                    double sv_rtol = 1e-13,
                                    double sv_abs_tol = 0.0,
                                    double sv_chop_tol = 0.0);
#endif
    // Randomized Rayleigh-Ritz dual-kernel factorization for PSD K
    // (Halko-Martinsson-Tropp randomized range finding, doi:10.1137/090771806):
    // draw an observation-space range Q, diagonalize T=Q^T K Q, and lift the
    // kept Ritz vectors as Psi=QZ. When the range contains the retained
    // eigenspace, K Psi = Psi diag(S^2) and Psi^T Psi = I, so the HS-SVD noisy
    // solve keeps the same cond(Psi)=1 invariant as the exact dual path.
    void factorizeKernelRandomized(const Eigen::MatrixXd& kernel,
                                   int sketch_size, int n_power_iter = 2,
                                   double sv_rtol = 1e-13,
                                   double sv_abs_tol = 0.0,
                                   double sv_chop_tol = 0.0);
    // Lift a deflated dual-kernel factorization back into full N-row
    // observation space while keeping Sr_, rank_, and the deflated N_r x N_r
    // bordered kernel K_r from the deflated solve, along with the orthogonal
    // projector needed to project query cross-covariances for certification.
    void liftFromDeflatedSubspace(Eigen::Index full_rows,
                                  Eigen::MatrixXd lifted_psi,
                                  const detail::RigidDeflationState& deflation,
                                  double extra_assembly_error = 0.0);
    // Rank-block update of a dual-kernel HS-SVD factorization. The appended
    // kernel is K_+ = [[K_old, cross_old_new], [cross_old_new^T, new_kernel]],
    // where K_old is represented by old_basis. The update diagonalizes only the
    // small projected block while preserving an orthonormal observation basis.
    bool factorizeKernelAppend(const StableBasisND& old_basis,
                               const Eigen::MatrixXd& cross_old_new,
                               const Eigen::MatrixXd& new_kernel,
                               double sv_rtol = 1e-13, double sv_abs_tol = 0.0,
                               double sv_chop_tol = 0.0);

#ifdef GPR_LINALG_SCALAPACK
    // Mode-distributed factorizeGPCartesian (#89 strong scaling). Each rank
    // builds ONLY the contiguous block of Mercer mode-columns it owns
    // (DistributedState::col_block_range), so the (~60%) eigenfunction-tensor +
    // Cartesian-force-contraction design build never assembles the full
    // nobs x N design on one rank. The local column block feeds
    // distributed_thin_svd_colblock; the gathered U/S/V set Psi_/Sr_/W_/rank_
    // exactly as the serial path. A_train_ stays empty (the production
    // reduced-coefficient predict uses A_E*W_*p, never A_train_); the explicit
    // alpha-K form and reconstructKernel are unavailable on this path. Bitwise
    // arguments match factorizeGPCartesian. Returns false if the distributed
    // SVD fails (caller falls back to the serial path).
    bool factorizeGPCartesianDistributed(
        const Eigen::MatrixXd& X, const Eigen::VectorXd& eps, double alpha,
        double overall_scale, int max_degree,
        const std::vector<Eigen::MatrixXd>& jacobians,
        bool component_major = false, double sv_rtol = 1e-13,
        double mode_prune_rtol = 0.0);
#endif

    // Least-squares solve Psi b = y (column-pivoted Householder QR; the
    // orthonormality shortcut loses the threshold mode in float64 -- see
    // StableBasis1D::solve). y length matches the complete joint design:
    // M energy rows followed by every gradient row.
    Eigen::VectorXd solve(const Eigen::VectorXd& y) const;

    // Predict energy s(x*) and gradient grad s(x*) at new points Xstar (m x d)
    // for the NOISELESS interpolant (b from solve()).
    Eigen::VectorXd predictEnergy(const Eigen::MatrixXd& Xstar,
                                  const Eigen::VectorXd& b) const;
    Eigen::MatrixXd predictGradient(const Eigen::MatrixXd& Xstar,
                                    const Eigen::VectorXd& b) const;

    // --- Noisy GP API (the integration surface that replaces Cholesky) ---
    // The stable basis gives an exact eigendecomposition of the training kernel
    //   K_obs = A A^T = Psi diag(S^2) Psi^T   (Psi = U[:,kept], orthonormal),
    // so the regularized GP linear algebra is explicit and stable, WITHOUT ever
    // forming or Cholesky-factoring the ill-conditioned K:
    //   (K + sigma2 I)^{-1} y = Psi diag(1/(S^2+sigma2)) Psi^T y
    //                           + (1/sigma2)(y - Psi Psi^T y),
    //   log det(K + sigma2 I) = sum_i log(S_i^2+sigma2) + (n-rank) log(sigma2).
    // sigma2 is the Gaussian likelihood variance + jitter (the nugget).

    // Posterior weights alpha = (K + sigma2 I)^{-1} y (length nobs).
    Eigen::VectorXd solveNoisy(const Eigen::VectorXd& y, double sigma2) const;
    // Diagonal quadratic forms for many right-hand sides:
    //   q_j = y_j^T (Psi diag(S^2) Psi^T + sigma2 I)^-1 y_j.
    // With z = Psi^T Y and orthonormal Psi, the HS-SVD decomposition gives
    //   q_j = sum_i z_ij^2/(S_i^2+sigma2)
    //       + (||y_j||^2 - ||z_j||^2)/sigma2,
    // avoiding one dense solve per query while preserving cond(Psi)=1.
    Eigen::VectorXd noisySelfQuadratic(const Eigen::MatrixXd& rhs,
                                       double sigma2) const;
    // Range-only diagonal quadratic forms:
    //   q_j = z_j^T diag(1/(S^2+sigma2)) z_j, z_j = Psi^T y_j.
    // Cross-covariance columns k(X,x*) are range vectors of the kernel
    // operator represented by Psi diag(S^2) Psi^T; this contraction is the
    // Schur-complement term for posterior covariance. It avoids treating
    // floating-point range residual as an independent noise-space target.
    Eigen::VectorXd noisyRangeSelfQuadratic(const Eigen::MatrixXd& rhs,
                                            double sigma2) const;
    /// @brief Range-only posterior diagonal as a nonnegative eigenmode sum.
    ///
    /// The value is prior_j - z_j^T diag(1/(S^2+sigma2)) z_j with
    /// z_j = Psi^T rhs_j, the contraction noisyRangeSelfQuadratic subtracts,
    /// evaluated as the unresolved tail prior_j - norm(S^-1 z_j)^2 plus the
    /// noise-damped terms sigma2/(S^2+sigma2) (S^-1 z_j)^2 in ExactSum.
    /// signal_j is the variance of the diagonal that entered the sum and
    /// sets the roundoff allowance of linalg::requireStablePosteriorVariance.
    /// sigma2 is floored through varianceFlooredNoise. A shape mismatch or a
    /// non-positive noise floor throws linalg::StableVarianceError. Callers
    /// that replace training-row channels with their latent identity defer
    /// the finite/nonnegative check until after that replacement.
    Eigen::VectorXd stableRangePosteriorDiagonal(
        const Eigen::MatrixXd& rhs, const Eigen::VectorXd& prior,
        const Eigen::VectorXd& signal, double sigma2,
        bool check_variance = true) const;
    /// Two-sided variational Schur variance intervals [lower, upper] for
    ///   s_j = prior_diag(j) - rhs_j^T (K + sigma2 I)^(-1) rhs_j.
    /// Requires a stored kernel and a strictly positive certified minimum
    /// eigenvalue mu_min of M = K + sigma2 I at the condition-floored noise.
    /// The default entry point clamps a negative lower endpoint to zero when
    /// the upper endpoint is nonnegative and throws std::runtime_error when
    /// the upper endpoint is negative or M cannot be certified.
    /// sigma2 is floored through conditionFlooredNoise, the noise the mean,
    /// log-determinant and LOO routes invert, so M is the matrix the trained
    /// factor used. Endpoints are rounded outward to binary64.
    std::vector<BorderedVarianceInterval> noisyBorderedVarianceIntervals(
        const Eigen::MatrixXd& rhs, const Eigen::VectorXd& prior_diag,
        double sigma2) const;
    /// Same enclosure. PreserveSigned keeps a negative Schur value.
    std::vector<BorderedVarianceInterval> noisyBorderedVarianceIntervals(
        const Eigen::MatrixXd& rhs, const Eigen::VectorXd& prior_diag,
        double sigma2, BorderedSchurSign sign) const;
    /// Condition-floored noise for the requested sigma2, the certificate gap
    /// of the stored kernel factor and the noise the interval certifies.
    /// Builds (and caches) the factor, and throws BorderedVarianceError when
    /// it cannot be built.
    BorderedNoiseReport borderedNoiseReport(double sigma2) const;
    /// The same report in the units of an output frame scaled by
    /// `output_variance_scale` (a positive finite factor, y_scale^2). The
    /// certificate is decided after scaling, from the scaled endpoints:
    /// `floored` is rounded down and `certificate_gap` up to binary64, so
    /// `certified` holds exactly when the reported floored exceeds the
    /// reported gap. A unit gap that survives in training units can collapse
    /// under the multiply and is then not certified. `requested` is rounded
    /// down like `floored`, so `floored >= requested` still holds, and
    /// `interval` equals `floored`.
    BorderedNoiseReport borderedNoiseReport(double sigma2,
                                            double output_variance_scale) const;
    /// The same report for the output frame y_scale^2 * calibration, with the
    /// scale kept in the working type: it is the outward-rounded enclosure
    /// [lower, upper] of y_scale^2 * calibration (varianceScaleEnclosure), not
    /// a binary64 y_scale * y_scale. `floored` and `requested` are rounded
    /// down through lower, `certificate_gap` up through upper, so the
    /// certificate is the strict comparison of the reported endpoints and
    /// agrees with the energy variance interval gate. Throws
    /// BorderedVarianceError when the enclosure is not positive and finite.
    BorderedNoiseReport borderedNoiseReport(double sigma2, double y_scale,
                                            double calibration) const;

    /// What floorCertifiedSchurDiagonal did to a diagonal.
    struct SchurFloorReport {
        /// Negative entries set to 0: the enclosure contains zero (lower
        /// endpoint <= 0 <= upper endpoint), so it does not refute a true
        /// value of 0 and the negative computed value is roundoff.
        Eigen::Index floored = 0;
        /// Entries whose enclosure lies entirely below 0. The posterior is
        /// negative, not roundoff. They are set to +inf, never to 0.
        Eigen::Index proven_negative = 0;
        /// Negative or non-finite entries with no enclosure: the factor is
        /// not certifiable or M is not certified positive definite. Set to
        /// +inf.
        Eigen::Index uncertified = 0;
        /// Negative entries whose enclosure lies entirely above 0: the true
        /// value is at least the lower endpoint, and the computed value fell
        /// below it by binary64 cancellation. Set to the lower endpoint.
        Eigen::Index raised = 0;
    };
    /// Process-wide totals of SchurFloorReport over every call.
    [[nodiscard]] static SchurFloorReport schurFloorTotals() noexcept;
    static void resetSchurFloorTotals() noexcept;
    /// `value(j)` is a computed Schur diagonal
    ///   prior(j) - cross_j^T (K + sigma2 I)^(-1) cross_j.
    /// Nonnegative entries are untouched; no entry is left negative or NaN.
    /// A negative entry is replaced by the smallest nonnegative value of the
    /// outward-rounded bordered enclosure of that same quantity: 0 where the
    /// enclosure contains zero (lower <= 0 <= upper, counted as floored), and
    /// the lower endpoint where it is entirely positive (counted as raised).
    /// Where the enclosure is entirely negative the entry becomes +inf and
    /// counts as proven negative. A NaN or -inf entry, and a negative one
    /// without an enclosure, becomes +inf and counts as uncertified.
    /// `skip`, when given, has one flag per entry. A flagged entry has already
    /// been replaced by another certified formula (the latent training-row
    /// variance), so it is neither floored nor counted: the counts describe
    /// the entries that remain in `value`.
    SchurFloorReport floorCertifiedSchurDiagonal(
        const Eigen::MatrixXd& cross, const Eigen::VectorXd& prior,
        double sigma2, Eigen::VectorXd& value,
        const std::vector<char>* skip = nullptr) const;
    /// Upper bound on the binary64 rounding error of the training-row latent
    /// variance eta2 - eta2^2 q(row), q the diagonal of (K_r + eta2 I)^-1
    /// assembled from the retained spectrum. It includes the departure of the
    /// retained row from unit norm, which the nonnegativity of the latent
    /// variance assumes. Infinite when it cannot be bounded.
    [[nodiscard]] double trainingRowLatentErrorBound(Eigen::Index row,
                                                     double sigma2) const;
    /// Floors a computed latent variance. A nonnegative value, +inf included,
    /// is returned as is. A negative value whose error bound reaches 0 is
    /// roundoff and becomes 0. One whose bound stays negative is proven
    /// negative and becomes +inf. A NaN or -inf value, or a negative one whose
    /// bound is NaN, infinite or negative, has no certificate: it becomes +inf
    /// and counts as uncertified.
    static double floorLatentVariance(double latent, double error_bound,
                                      SchurFloorReport* report) noexcept;
    [[nodiscard]] Eigen::Index borderedKernelOrder() const noexcept
    {
        return bordered_deflation_ ? bordered_deflation_->deflated_rows
                                   : Psi_.rows();
    }

    /// Whether this factorization retained the exact assembled kernel needed
    /// by noisyBorderedVarianceIntervals. Design-only factorizations are not
    /// eligible for certification.
    [[nodiscard]] bool supportsBorderedVarianceInterval() const noexcept
    {
        const Eigen::Index expected = borderedKernelOrder();
        return bordered_kernel_.rows() == expected &&
               bordered_kernel_.cols() == expected;
    }
    // Diagonal of (K + sigma2 I)^-1 in the HS-SVD observation basis:
    //   inv_diag_i = sigma2^-1 * (1 - sum_j Psi_ij^2 S_j^2/(S_j^2+sigma2)).
    // This is the exact inverse diagonal for the retained eigenspace plus
    // orthogonal noise solve, and is the primitive needed for Gaussian LOO
    // predictive scoring without a dense inverse.
    Eigen::VectorXd noisyInverseDiagonal(double sigma2) const;
    // Same quantity as noisyInverseDiagonal restricted to selected rows.
    // Each entry costs one pass over the Psi row rather than a pass over
    // the whole basis, so a caller that reads a handful of training
    // channels per query does not form the full observation-length
    // diagonal. Rows outside [0, numObs) yield NaN, which the callers
    // already treat as an unusable channel.
    Eigen::VectorXd noisyInverseDiagonalEntries(const Eigen::VectorXi& rows,
                                                double sigma2) const;
    // Exact Gaussian leave-one-out negative log predictive density for the
    // joint observation model. With alpha=(K+sigma2 I)^-1 y and
    // q_i=((K+sigma2 I)^-1)_ii,
    //   -log p(y_i|y_-i)=0.5*(log(2*pi)-log(q_i)+alpha_i^2/q_i).
    double leaveOneOutNegativeLogPredictiveDensity(const Eigen::VectorXd& y,
                                                   double sigma2) const;
    // Leave-one-out variance calibration factor c >= 1 (Bastos & O'Hagan
    // 2009, "Diagnostics for Gaussian Process Emulators", Technometrics
    // 51(4)): for a calibrated model the standardized LOO residuals
    // z_i = alpha_i/sqrt(q_i) satisfy z_i^2 ~ chi-square(1), so
    // median(z_i^2) should equal the chi-square(1) population median. c is
    // the ratio of the observed median to that reference, floored at 1 (an
    // under-confident or calibrated model is left untouched; only measured
    // overconfidence is corrected). Multiply REPORTED posterior variance by
    // c; never the fitted amplitude or the variance gates compared against
    // it. Returns 1.0 when the basis or inputs cannot support the estimate
    // (fewer than 2 rows, size mismatch, or a non-finite/non-positive q_i).
    double computeVarianceCalibrationFactor(const Eigen::VectorXd& y,
                                            double sigma2) const;
    // Diagonal of A dK A, A=(K+sigma2 I)^-1, using the HS-SVD inverse
    // representation. This is the trace-local term needed for analytic
    // directional derivatives of the Gaussian LOO score.
    Eigen::VectorXd noisyInverseSandwichDiagonal(const Eigen::MatrixXd& dK,
                                                 double sigma2) const;
    double leaveOneOutNegativeLogPredictiveDensityDirectionalDerivative(
        const Eigen::VectorXd& y, double sigma2,
        const Eigen::MatrixXd& dK) const;

    // Full dense noisy inverse (K+sigma2 I)^-1 from the HS-SVD representation.
    Eigen::MatrixXd noisyInverse(double sigma2) const;
    // PER-GEOMETRY-BLOCK Gaussian leave-one-out: each `group` holds the row
    // indices of one geometry's joint observations (its energy AND all its
    // gradient rows). Leaving out a whole geometry (not a single row) is the
    // correct derivative-GP LOO -- a per-row LOO leaves out one gradient
    // component while keeping the same geometry's energy + other components,
    // which trivially predict the held-out row, so the per-row score is blind
    // to a collapsing length scale (the energy fit is fine, the force/curvature
    // is not). The block score penalizes the collapse that blows up 1/ls^4 in
    // the dimer Hessian.  NLPD_B = 0.5[size(B) * log2pi - logdet(Cinv_BB)
    //   + alpha_B^T (Cinv_BB)^-1 alpha_B], alpha=(K+sigma2 I)^-1 y.
    double leaveOneOutNegativeLogPredictiveDensityGrouped(
        const Eigen::VectorXd& y, double sigma2,
        const std::vector<std::vector<Eigen::Index>>& groups) const;
    double leaveOneOutNegativeLogPredictiveDensityGroupedDirectionalDerivative(
        const Eigen::VectorXd& y, double sigma2, const Eigen::MatrixXd& dK,
        const std::vector<std::vector<Eigen::Index>>& groups) const;

    // CANCELLATION-FREE posterior mean. The standard mu(x*) = k*(x*)^T alpha
    // sums ~nobs terms scaled by alpha = (K+sigma2 I)^{-1} y, whose entries
    // reach ~1e5-1e7 for the ill-conditioned gradient-enhanced kernel -> ~6
    // digit cancellation, the source of the 1-ULP force fragility. Collapsing
    //   A_train^T (K+sigma2 I)^{-1} y = V diag(S/(S^2+sigma2)) (Psi^T y)
    // analytically (A_train = U S V^T, Psi=U) removes alpha entirely: the
    // reduced rank-r coefficient
    //   p_i = S_i^2/(S_i^2+sigma2) * (Psi^T y)_i        (O(1), no cancellation)
    // feeds the EXISTING predictEnergy(x*, p) = A_E(x*) W p = A_E(x*) A_train^T
    // (K+sigma2 I)^{-1} y and predictGradient(x*, p) (descriptor-space
    // gradient). Verified vs the direct alpha-form to ~1e-10 (scripts/derive
    // math). This is what lets the HS-SVD path run with NO output normalization
    // (cond=1 solve + cancellation-free predict). y in natural [E ; G] order;
    // length numObs().
    Eigen::VectorXd posteriorMeanReducedCoeffs(const Eigen::VectorXd& y,
                                               double sigma2) const;
    StableBasisPosteriorWeights noisyPosteriorWeights(const Eigen::VectorXd& y,
                                                      double sigma2) const;
    // log det(K + sigma2 I) for the marginal likelihood.
    double logDetNoisy(double sigma2) const;
    // Weights that, applied to a query's cross-covariance, give the posterior
    // mean whose variance posteriorVarianceDiagonal reports. With the stable
    // variance off, or a resolved discarded complement, they are alpha
    // itself; with it on and a null complement they are alpha restricted to
    // the retained basis.
    Eigen::VectorXd posteriorMeanWeights(const Eigen::VectorXd& alpha) const;
    // Posterior mean energy / gradient at Xstar from alpha = solveNoisy(...).
    Eigen::VectorXd posteriorMeanEnergy(const Eigen::MatrixXd& Xstar,
                                        const Eigen::VectorXd& alpha) const;
    Eigen::MatrixXd posteriorMeanGradient(const Eigen::MatrixXd& Xstar,
                                          const Eigen::VectorXd& alpha) const;
    // Posterior predictive variance of the ENERGY at Xstar (length m):
    //   var(x*) = k(x*,x*) - k*(x*)^T (K + sigma2 I)^{-1} k*(x*).
    Eigen::VectorXd posteriorVarianceEnergy(const Eigen::MatrixXd& Xstar,
                                            double sigma2) const;
    /// @brief Cancellation-free posterior diagonal for arbitrary query
    /// channels.
    ///
    /// Each entry is one ExactSum of the nonnegative unresolved tail and the
    /// noise-damped retained and resolved-complement eigenmode terms, at the
    /// noise varianceFlooredNoise(sigma2). A null complement leaves the
    /// query's residual in the unresolved tail. An entry the rounded basis
    /// cannot represent as nonnegative is NaN; callers reject it with
    /// linalg::requireStablePosteriorVariance after any training-row
    /// identity is applied. A shape mismatch or a non-positive noise floor
    /// throws linalg::StableVarianceError.
    Eigen::VectorXd posteriorVarianceDiagonal(const Eigen::MatrixXd& cross,
                                              const Eigen::VectorXd& prior,
                                              double sigma2) const;
    /// @brief Joint posterior covariance from the same exact eigenmode sums.
    ///
    /// Off-diagonal entries share the diagonal's unresolved-tail and
    /// noise-damped mode decomposition, so linear actions and covariance
    /// blocks describe one posterior. The diagonal is posteriorVarianceDiagonal
    /// and is not projected; stabilizePosteriorCovariance makes the matrix
    /// positive semidefinite once the caller has validated it. Throws
    /// linalg::StableVarianceError like posteriorVarianceDiagonal.
    Eigen::MatrixXd posteriorCovariance(const Eigen::MatrixXd& cross,
                                        const Eigen::MatrixXd& prior,
                                        double sigma2) const;
    /// @brief Variance of a linear action on a joint query covariance,
    /// evaluated by the same nonnegative eigenmode decomposition.
    ///
    /// Returns NaN when the rounded basis cannot represent the action as
    /// nonnegative and throws linalg::StableVarianceError on a shape
    /// mismatch or a non-positive noise floor.
    double posteriorVarianceAction(const Eigen::MatrixXd& cross,
                                   const Eigen::MatrixXd& prior,
                                   const Eigen::VectorXd& weights,
                                   double sigma2) const;
    Eigen::VectorXd predictEnergyAffine(const Eigen::MatrixXd& Ustar,
                                        const Eigen::MatrixXd& residuals,
                                        const Eigen::VectorXd& b) const;
    // One row of A_E W. The standardized energy is this row dotted with b.
    Eigen::VectorXd energyAffineDesignRow(
        const Eigen::MatrixXd& Ustar, const Eigen::MatrixXd& residuals) const;
    Eigen::MatrixXd predictGradientAffine(const Eigen::MatrixXd& Ustar,
                                          const Eigen::MatrixXd& residuals,
                                          const Eigen::MatrixXd& basis,
                                          const Eigen::VectorXd& b) const;
    Eigen::MatrixXd predictGradientHessianVectorAffine(
        const Eigen::MatrixXd& Ustar, const Eigen::MatrixXd& residuals,
        const Eigen::MatrixXd& basis, const Eigen::MatrixXd& tangent_directions,
        const Eigen::MatrixXd& residual_directions,
        const Eigen::VectorXd& b) const;
    Eigen::VectorXd posteriorVarianceEnergyAffine(
        const Eigen::MatrixXd& Ustar, const Eigen::MatrixXd& residuals,
        double sigma2) const;

    // Aurentz-Trefethen standardChop ("Chopping a Chebyshev series",
    // doi:10.1145/2998442): given a decaying coefficient magnitude
    // sequence and a target relative tolerance tol in (0,1), return the cutoff
    // index = number of leading entries to retain, by detecting the plateau /
    // noise floor rather than a fixed threshold. Returns coeffs.size() when no
    // plateau is found. Used here to select the Mercer expansion degree
    // adaptively from the eigenvalue decay (autoMaxDegree).
    static Eigen::Index standardChop(const Eigen::VectorXd& coeffs, double tol);
    // Smallest graded total degree whose per-degree Mercer envelope
    // E_D = prod_k sqrt(lambda_0k) * (max_k sqrt(r_k))^D resolves the kernel
    // to target_tol, then applies standardChop (doi:10.1145/2998442).
    static int autoMaxDegree(const Eigen::VectorXd& eps, double alpha, int dim,
                             double target_tol, int max_degree_cap = 40);
    // True when the graded total-degree tensor set
    // C(dim + max_degree, max_degree) exceeds a caller-provided matrix-size
    // limit. This lets callers reject expansions that cannot be represented
    // without enumerating the multi-indices.
    static bool gradedModeCountExceedsLimit(int dim, int max_degree,
                                            Eigen::Index limit);
    static int capMaxDegreeByModeCount(int dim, int requested_degree,
                                       Eigen::Index mode_limit);
    // Orthonormal basis for the column span of already-centred descriptor rows.
    // The numerical-rank tolerance follows the SVD backward-error scale.
    static Eigen::MatrixXd affineSpanBasis(const Eigen::MatrixXd& centered_X);
    static void projectToAffineSpan(const Eigen::MatrixXd& centered_X,
                                    const Eigen::MatrixXd& basis,
                                    Eigen::MatrixXd& coords,
                                    Eigen::MatrixXd& residuals);

    double conditionNumber() const;  // cond(Psi); ~1 when stable
    /// Condition-floored likelihood noise for this basis' retained
    /// spectrum: the same floor every mean/logdet/LOO/variance path
    /// applies, exposed so external covariance assembly inverts the
    /// SAME regularized operator.
    [[nodiscard]] double conditionFlooredNoise(double sigma2) const;
    /// @brief Variance-specific likelihood-noise floor for the retained
    /// spectrum.
    ///
    /// With the stable posterior variance on, the floor resolves one squared
    /// eigenvalue to eps*s2_max and does not grow with the observation count,
    /// because the stable variances are nonnegative eigenmode sums reduced
    /// exactly. Inverse, mean, log-determinant, LOO and the training-row
    /// identity keep conditionFlooredNoise, the n*eps floor of their rounded
    /// observation-space projector. With the option off this equals
    /// conditionFlooredNoise.
    [[nodiscard]] double varianceFlooredNoise(double sigma2) const;
    /// The condition floor of a descending singular spectrum, as
    /// conditionFlooredNoise computes it from the retained one.
    [[nodiscard]] static double conditionFlooredSigma2ForTesting(
        const Eigen::VectorXd& singular_values, double sigma2,
        Eigen::Index nobs);

    int rank() const
    {
        return rank_;
    }
    bool usedLapackRrrValueRange() const noexcept
    {
        return lapack_rrr_value_range_used_;
    }
    [[nodiscard]] const char* lastKernelFactorizeDriver() const noexcept
    {
        return last_kernel_factorize_driver_;
    }
    /// Full DSYEVR calls. A repeated kernel and a bordered extension of a
    /// cached spectrum do not increment this.
    [[nodiscard]] int lapackRrrFullSolvesForTesting() const noexcept
    {
        return lapack_rrr_full_solves_;
    }
    [[nodiscard]] int lapackRrrExtensionsForTesting() const noexcept
    {
        return lapack_rrr_extensions_;
    }
    bool usedLapackRrrValueRangeForTesting() const noexcept
    {
        return usedLapackRrrValueRange();
    }
    bool usedFastKernelEigensolverForTesting() const noexcept
    {
        return fast_kernel_eigensolver_used_;
    }
    [[nodiscard]] int borderedFactorBuildsForTesting() const noexcept
    {
        std::lock_guard<std::mutex> lock(bordered_cache_.mutex);
        return bordered_cache_.builds;
    }
    /// Force the extended-precision certificate off, or back on. On cannot
    /// succeed where the platform has neither an extended long double nor
    /// IEEE binary64 for the double-double fallback. Clears the factor cache.
    void assumeExtendedCertificationForTesting(bool available);
    /// Install a caller-built retained basis and spectrum, so a test can
    /// give the projection a basis whose columns have lost orthogonality.
    /// Only the range variance reductions, which read Psi_ and Sr_, are
    /// meaningful afterwards; every cached factorization is dropped.
    void setRetainedSpectrumForTesting(Eigen::MatrixXd psi,
                                       Eigen::VectorXd singular_values)
    {
        if (psi.cols() != singular_values.size())
            throw std::invalid_argument(
                "retained basis and spectrum must have the same rank");
        Psi_ = std::move(psi);
        Sr_ = std::move(singular_values);
        rank_ = static_cast<int>(Sr_.size());
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        clearBorderedCache();
    }
    // The design matrices that define the represented kernel, so that a test
    // can build a dense reference posterior from the same finite feature map:
    // K = A A^T, k* = A_E A^T, and k** = |A_E row|^2 (energy) or the exact
    // span norm kself (affine).
    Eigen::MatrixXd energyDesignForTesting(const Eigen::MatrixXd& Xstar) const
    {
        Eigen::MatrixXd energy;
        std::vector<Eigen::MatrixXd> gradient;
        designAt(Xstar, energy, gradient);
        return energy;
    }
    Eigen::MatrixXd affineEnergyDesignForTesting(
        const Eigen::MatrixXd& Ustar, const Eigen::MatrixXd& residuals,
        Eigen::VectorXd& kself) const
    {
        Eigen::MatrixXd energy;
        AffinePriorDiagonal exact;
        designAtAffineEnergy(Ustar, residuals, energy, &exact);
        kself.resize(exact.size());
        // The variance path keeps this diagonal unrounded. Callers that
        // rebuild a reference in binary64 get an upper bound on it.
        for (Eigen::Index i = 0; i < exact.size(); ++i)
            kself(i) = gpr::extended::roundUpToDouble(exact(i));
        return energy;
    }
    /// Significand digits of the working type the design-variance
    /// accumulation runs in.
    [[nodiscard]] static int designVarianceWorkingDigitsForTesting() noexcept;
    /// Operations a term of the training-row latent variance passes through,
    /// which trainingRowLatentErrorBound scales the unit roundoff by.
    [[nodiscard]] static long long latentVarianceOperationDepthForTesting(
        Eigen::Index rank) noexcept;
    /// The design variance of the rows of A_E at sigma2, and the retained
    /// training design it contracts against.
    [[nodiscard]] Eigen::VectorXd rangeVarianceFromDesignForTesting(
        const Eigen::MatrixXd& A_E, double sigma2) const;
    [[nodiscard]] const Eigen::MatrixXd& trainingDesignForTesting() const
    {
        return A_train_;
    }
    /// The bordered factor's eps_K as hi + lo binary64 limbs, and the number
    /// of rounded operations the directed margin on it counts.
    void borderedEpsKForTesting(double& hi, double& lo, int& operations) const;
    /// The exact stored kernel and its binary64 assembly error bound, the two
    /// inputs eps_K is derived from.
    [[nodiscard]] const Eigen::MatrixXd& borderedKernelForTesting() const
    {
        return bordered_kernel_;
    }
    [[nodiscard]] double borderedAssemblyErrorForTesting() const
    {
        return bordered_assembly_error_;
    }
    // True when the training cross-covariance A_train is retained (serial
    // factorize). The distributed path leaves it empty, so posteriorVariance*
    // and reconstructKernel are unavailable there; callers must check this.
    bool hasCrossCovariance() const
    {
        return A_train_.size() > 0;
    }
    int numBasis() const
    {
        return static_cast<int>(midx_.rows());
    }
    // Number of observations the basis was factorized for (energy + gradient
    // rows). The caller must pass solveNoisy a y of exactly this length.
    Eigen::Index numObs() const
    {
        return Psi_.rows();
    }
    const Eigen::MatrixXd& leftSingularVectors() const
    {
        return Psi_;
    }
    const Eigen::VectorXd& singularValues() const
    {
        return Sr_;
    }
    // Noisy eigenvalues mu_i = eig(K + sigma2 I) when factorized via
    // factorizeNoisyKernel; empty otherwise. Aligned with Psi_ columns / Sr_.
    const Eigen::VectorXd& noisyEigenvalues() const
    {
        return noisy_eigvals_;
    }
    bool hasNoisyEigenvalues() const
    {
        return noisy_eigvals_.size() == Sr_.size() && noisy_eigvals_.size() > 0;
    }
    // Reorder observation rows after an algebraic update. source_for_target[i]
    // gives the source row copied into target row i.
    bool permuteObservationRows(const Eigen::VectorXi& source_for_target);

    // Reconstruct the training kernel K_obs (nobs x nobs) for diagnostics.
    // truncated=false: the full design Gram A_full A_full^T -- the Mercer
    // kernel at this max_degree, which must match the assembled SexpatCF block.
    // truncated=true: the rank-kept Psi diag(S^2) Psi^T -- the kernel
    // solveNoisy actually inverts. Comparing K_exact vs the production kernel
    // isolates a kernel-form error; K_trunc vs K_exact isolates SVD-truncation
    // loss.
    Eigen::MatrixXd reconstructKernel(bool truncated) const;

    // Energy tensor eigenfunctions Phi (m x N) and their derivative w.r.t. the
    // j-th descriptor dimension's shape parameter, d Phi/d eps_j (tensor-dA
    // step 2): the same product as eigenTensor with dim j's 1D table swapped
    // for its eps-derivative. The building block for dA = dPhi diag(sqrt_lam) +
    // Phi diag(d sqrt_lam/d eps).
    void eigenTensorEpsDerivative(const Eigen::MatrixXd& X, int j,
                                  Eigen::MatrixXd& Phi,
                                  Eigen::MatrixXd& dPhi_eps) const;

private:
    std::shared_ptr<linalg::BackendContext> backend_context_;
    [[nodiscard]] linalg::BackendContext& backend() const
    {
        return *backend_context_;
    }

    // The noise report in training units, before any output scale.
    struct TrainingNoiseReport {
        double requested = 0.0;
        double floored = 0.0;
        double gap = std::numeric_limits<double>::infinity();
        bool floor_active = false;
        bool certifiable = false;
    };
    TrainingNoiseReport borderedTrainingNoiseReport(double sigma2) const;

    // Per-dimension 1D eigenfunction values phi_n(x_k) and derivatives
    // phi_n'(x_k) at a single coordinate, n=0..max_degree, via the stably
    // scaled Hermite recurrence (avoids 2^n n! overflow).
    void eigen1d(double xk, int dim, Eigen::VectorXd& val,
                 Eigen::VectorXd& deriv) const;
    void eigen1dSecond(double xk, int dim, Eigen::VectorXd& val,
                       Eigen::VectorXd& deriv, Eigen::VectorXd& second) const;
    // phi_n(x_k) and its shape-parameter derivative d phi_n/d eps_k (tensor-dA
    // step 2). Same verified closed forms as StableBasis1D (see
    // scripts/derive_hssvd_eps_gradient.py), per descriptor dimension.
    void eigen1dEpsDerivative(double xk, int dim, Eigen::VectorXd& val,
                              Eigen::VectorXd& dval_eps) const;
    // Tensor eigenfunctions Phi (m x N) and, if want_grad, per-dimension
    // gradients dPhi[j] (m x N) for all points X over the multi-index set.
    void eigenTensor(const Eigen::MatrixXd& X, bool want_grad,
                     Eigen::MatrixXd& Phi,
                     std::vector<Eigen::MatrixXd>& dPhi) const;
    // Column-restricted eigenTensor: builds only mode columns [c0, c0+count) of
    // Phi (m x count) and, if want_grad, dPhi[j] (m x count). The per-(point,
    // dim) 1D Hermite tables are shared; only the tensor product over the
    // requested multi-indices is computed -- the per-rank work of the
    // mode-distributed design build.
    void eigenTensorCols(const Eigen::MatrixXd& X, bool want_grad,
                         Eigen::Index c0, Eigen::Index count,
                         Eigen::MatrixXd& Phi,
                         std::vector<Eigen::MatrixXd>& dPhi) const;
    // Fill sqrt_lam_ = scl * prod_k sqrt(lam0_k) sqrt(r_k)^midx for the current
    // midx_, then (if prune_rtol > 0) drop modes with sqrt_lam below
    // prune_rtol * max sqrt_lam, shrinking midx_ and sqrt_lam_ together (the
    // Mercer / Karhunen-Loeve truncation).
    void buildSqrtLamAndPrune(const Eigen::VectorXd& r,
                              const Eigen::VectorXd& lam0, double scl,
                              double prune_rtol);
    // Stacked design rows A(Xstar) for energy + (enhanced) gradient prediction.
    void designAt(const Eigen::MatrixXd& Xstar, Eigen::MatrixXd& A_E,
                  std::vector<Eigen::MatrixXd>& A_g) const;
    // Working-precision span prior and omitted affine residual mass.
    using AffinePriorDiagonal =
        Eigen::Matrix<gpr::extended::WorkingReal, Eigen::Dynamic, 1>;
    void designAtAffineEnergy(const Eigen::MatrixXd& Ustar,
                              const Eigen::MatrixXd& residuals,
                              Eigen::MatrixXd& A_E,
                              AffinePriorDiagonal* kself_exact = nullptr) const;
    // RKHS-range predictive variance from an already-built energy design A_E
    // (shared by posteriorVarianceEnergy / posteriorVarianceEnergyAffine).
    // The affine diagonal holds omitted mass in stable mode and the total
    // prior in legacy mode.
    Eigen::VectorXd rangeVarianceFromDesign(
        const Eigen::MatrixXd& A_E, double sigma2,
        const AffinePriorDiagonal* affine_prior = nullptr) const;
    // Set Psi_/Sr_/W_/rank_/A_train_ from the assembled design A via the
    // randomized range finder (HMT). sketch is the initial range dimension;
    // n_power subspace iterations sharpen the spectrum capture.
    void factorizeFromDesignRandomized(const Eigen::MatrixXd& A, int sketch,
                                       int n_power, double sv_rtol,
                                       double sv_abs_tol);
    void clearBorderedCache() noexcept;

    struct BorderedFactorCache;
    struct BorderedRmCache;

    struct BorderedCacheState {
        mutable std::mutex mutex;
        std::shared_ptr<const BorderedFactorCache> factor;
        std::string error;
        std::shared_ptr<const BorderedRmCache> rm;
        int builds = 0;
        // -1 follows the platform, 0 forces the certificate off, 1 requests
        // it. A request cannot enable a platform that has no working type.
        int extended_override = -1;

        BorderedCacheState() = default;
        BorderedCacheState(const BorderedCacheState& other)
        {
            std::lock_guard<std::mutex> lock(other.mutex);
            factor = other.factor;
            error = other.error;
            rm = other.rm;
            builds = other.builds;
            extended_override = other.extended_override;
        }
        BorderedCacheState& operator=(const BorderedCacheState& other)
        {
            if (this == &other) return *this;
            std::scoped_lock lock(mutex, other.mutex);
            factor = other.factor;
            error = other.error;
            rm = other.rm;
            builds = other.builds;
            extended_override = other.extended_override;
            return *this;
        }
        BorderedCacheState(BorderedCacheState&& other) noexcept
        {
            std::lock_guard<std::mutex> lock(other.mutex);
            factor = std::move(other.factor);
            error = std::move(other.error);
            rm = std::move(other.rm);
            builds = other.builds;
            extended_override = other.extended_override;
        }
        BorderedCacheState& operator=(BorderedCacheState&& other) noexcept
        {
            if (this == &other) return *this;
            std::scoped_lock lock(mutex, other.mutex);
            factor = std::move(other.factor);
            error = std::move(other.error);
            rm = std::move(other.rm);
            builds = other.builds;
            extended_override = other.extended_override;
            return *this;
        }
    };

    bool extendedCertificationEnabledLocked() const;
    void buildBorderedFactorLocked() const;
    std::pair<std::shared_ptr<const BorderedFactorCache>,
              std::shared_ptr<const BorderedRmCache>>
    ensureBorderedFactorAndRm(double sigma2) const;

    int dim_ = 0;
    int M_ = 0;
    int max_degree_ = 0;
    double chop_sigma2_ = 0.0;
    double dropped_s2_max_ = 0.0;
    int rank_ = 0;
    bool gradient_enhanced_ = false;
    double alpha_ = 1.0;
    Eigen::VectorXd eps_;       // per-dim shape, length d
    Eigen::VectorXd beta_;      // per-dim beta_k
    Eigen::VectorXd delta2_;    // per-dim delta_k^2
    Eigen::MatrixXi midx_;      // N x d graded multi-indices
    Eigen::VectorXd sqrt_lam_;  // sqrt(lambda_alpha), length N
    Eigen::MatrixXd W_;         // V S^{-1}, N x rank
    Eigen::MatrixXd Psi_;       // A_full W, nobs x rank (= U[:, kept])
    Eigen::VectorXd Sr_;  // retained singular values of A_full, length rank
    // Noisy eigenvalues mu_i = eig(K + sigma2 I), populated only by
    // factorizeNoisyKernel. When set, logDetNoisy / noisyPosteriorWeights /
    // solveNoisy contract with mu_i directly (no sigma2 re-addition), avoiding
    // the cancelling subtraction mu_i - sigma2 in the objective.
    Eigen::VectorXd noisy_eigvals_;
    Eigen::MatrixXd A_train_;  // training design A_full, nobs x N (for k*)
    Eigen::Index affine_full_dim_ = 0;
    double overall_scale_ = 1.0;
    bool lapack_rrr_value_range_used_ = false;
    bool fast_kernel_eigensolver_used_ = false;
    const char* last_kernel_factorize_driver_ = "unset";
    int lapack_rrr_full_solves_ = 0;
    int lapack_rrr_extensions_ = 0;
    Eigen::MatrixXd cached_spectrum_matrix_;
    Eigen::VectorXd cached_spectrum_evals_;
    Eigen::MatrixXd cached_spectrum_evecs_;
    Eigen::MatrixXd bordered_kernel_;
    double bordered_assembly_error_ = 0.0;
    std::shared_ptr<const detail::RigidDeflationState> bordered_deflation_;
    mutable BorderedCacheState bordered_cache_;
    double condition_number_ = 0.0;
};

/// Posterior cross covariance K(q, q') - k*^T (K + sigma2 I)^{-1} k*'
/// on a stable basis. An in-range query cancels to a diagonal a few ulps
/// of the prior diagonal from zero, the rounding of the basis column norms.
/// For a self-covariance (&Kstar == &Kright and not a contracted mean), a
/// negative diagonal cancellation residue is bounded by 2 * eps * local_scale.
/// local_scale is abs(prior_ii) + abs(projected_ii) +
/// abs(complement_ii): the absolute prior diagonal and the absolute
/// values of the two subtracted terms. A column of n entries has a
/// squared norm that rounds by about n*eps/2, so the raw diagonal can
/// reach about n*eps*abs(prior). When that raw value lies within 3
/// times the bound, the subtraction returns the bound and keeps the
/// sign. Cross-covariances and contracted means are left unclamped.
bool subtractStableBasisProjectedCrossCovariance(
    const StableBasisND& basis, const Eigen::MatrixXd& Kstar,
    const Eigen::MatrixXd& Kright, const Eigen::MatrixXd& prior,
    double total_sigma2, Eigen::MatrixXd& K_post, bool contracted_mean = false,
    Eigen::Index left_queries = 1, Eigen::Index right_queries = 1);

}  // namespace gpr

#endif  // GPR_ML_GP_STABLE_BASIS_H_
