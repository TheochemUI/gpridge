// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// HS-SVD stable basis -- C++ port of the algorithm validated in
// scripts/hssvd_prototype.py (cond(K) 1.8e18 -> cond(Psi) 1.000, identical
// interpolant). See StableBasis.h for the references / DOIs.

#include "StableBasis.h"

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "../../linalg/BackendContext.h"
#include "../../linalg/CanonicalEigen.h"
#include "../../linalg/CusolverEigh.h"
#include "../../linalg/ExactSchur.h"
#include "../../linalg/ExactSum.h"
#include "../../linalg/LinalgThreads.h"
#include "../../linalg/TeamEigen.h"
#include "../../linalg/TrainingProduct.h"
#include "../PhaseTimers.h"
#include "ArrowheadSpectrum.h"
#include "ExtendedReal.h"

// Eigen 3.4's lapacke.h does not declare the Fortran dsyevr_ entry. Keep
// the declaration when EIGEN_USE_LAPACKE selects that header.
extern "C" {
void dsyevr_(char*, char*, char*, int*, double*, int*, double*, double*, int*,
             int*, double*, int*, double*, double*, int*, int*, double*, int*,
             int*, int*, int*);
}

namespace {

Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> timedSymmetricEigen(
    const Eigen::MatrixXd& matrix)
{
    const auto start = std::chrono::steady_clock::now();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(matrix);
    gpr::PhaseTimers::eigensolve_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    return solver;
}

}  // namespace

#ifdef GPR_LINALG_SCALAPACK
#include "../../linalg/DistributedState.h"  // col_block_range
#include "../../linalg/ScalapackBackend.h"  // distributed_symmetric_eigen
#endif

namespace gpr {

namespace detail {

bool useGpuEigensolverForProcessCount(int process_count) noexcept
{
    return process_count == 1;
}

bool useRankBlockKernelAppend(bool gpu_full_eigensolver_available) noexcept
{
    return !gpu_full_eigensolver_available;
}

}  // namespace detail

namespace {

class BorderedVarianceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

template <typename T>
T workingSqrt(T value)
{
    using std::sqrt;
    return sqrt(value);
}

template <typename T>
T workingAbs(T value)
{
    using std::abs;
    return abs(value);
}

template <typename T>
bool workingIsFinite(T value)
{
    using std::isfinite;
    return isfinite(value);
}

// Operation counts for the directed Higham scale. Each constant is the
// number of arithmetic operations in that nonnegative expression; the scale
// itself adds kDirectedScaleOps inside directedGamma.
constexpr int kAssemblyPairOps = 1;
// eps_K is the sum of six nonnegative contributions: the assembly error, the
// symmetry and scale residuals, eps_pos, eps_qr and eps_bb. The sum is five
// additions. Each contribution adds the operations it is formed with, and the
// deepest of them decides the relative error of the whole sum, since all are
// nonnegative:
//   eps_pos  max_d * max_d, 1 + orth, the product with neg_eval, the sum with
//            es_residual and the product by max_d2: 5.
//   eps_qr   the Frobenius norm of B (one square per entry, entries - 1
//            additions, a square root: entries + 1), the sum with qr_residual
//            and the product with qr_residual: entries + 3.
//   eps_bb   the squared norm of B (entries) and the product with the
//            rounding factor of B's own entries: entries + 1.
// When an entry of B is near underflow, formScaledFactor returns eps_bb and
// the norm of B in eps_qr already rounded up, so these counts still cover the
// sum. The doubling of the norm is exact and is not counted. The symmetry,
// scale, eigen and QR residuals are bounds from frobeniusResidualUpperBound,
// which already carries the operation depth of their own sums.
constexpr int kEpsKSumAdditions = 5;
constexpr int kEpsPosOps = 5;
constexpr int kEpsQrExtraOps = 3;
constexpr int kEpsBbExtraOps = 1;
// B_ij = d_i v_ij sqrt(lambda_j): two products and the square root.
constexpr int kFormedFactorEntryOps = 3;
constexpr int kLambdaCertMulOps = 4;
constexpr int kMuMinOps = 3;
constexpr int kESplitQOps = 10;
constexpr int kESolveQOps = 7;
constexpr int kQtVErrOps = 3;
constexpr int kEOrthQOps = 12;
constexpr int kESumOps = 4;
constexpr int kEKernelOps = 1;
constexpr int kEQHiSumOps = 4;
constexpr int kRNormOps = 13;
constexpr int kSquareOps = 1;
constexpr int kResDivOps = 1;
constexpr int kELowerAddOps = 1;

template <typename Extended>
Extended directedGamma(long long expression_ops)
{
    using Prec = gpr::extended::WorkingPrecision<Extended>;
    const long long total = expression_ops + gpr::extended::kDirectedScaleOps;
    // 2^53 is the last integer that is exact in binary64, the leading limb
    // of both working types. Past it the scale is not a faithful integer,
    // and k*u >= 1 makes gamma infinite.
    if (total <= 0 || total > (1LL << 53))
        throw BorderedVarianceError(
            "the directed margin exceeds working-precision resolution");
    const Extended k(static_cast<double>(total));
    const Extended u = Prec::unitRoundoff();
    if (!(k * u < Extended(1)))
        throw BorderedVarianceError(
            "the directed margin exceeds working-precision resolution");
    return (k * u) / (Extended(1) - k * u);
}

// Next working number above value*(1+gamma). An exact zero stays zero:
// nextUp(0) would be a subnormal and is not an error term.
template <typename Extended>
Extended directedUpper(Extended value, long long expression_ops)
{
    using Prec = gpr::extended::WorkingPrecision<Extended>;
    if (!workingIsFinite(value))
        throw BorderedVarianceError(
            "the bordered variance error bound is not finite");
    if (!(value > Extended(0))) return Extended(0);
    const Extended gamma = directedGamma<Extended>(expression_ops);
    return Prec::nextUp(value * (Extended(1) + gamma));
}

// Next working number below value*(1-gamma), clamped at 0 because every
// caller is a quantity already known to be nonnegative.
template <typename Extended>
Extended directedLower(Extended value, long long expression_ops)
{
    using Prec = gpr::extended::WorkingPrecision<Extended>;
    if (!workingIsFinite(value) || !(value > Extended(0))) return Extended(0);
    const Extended gamma = directedGamma<Extended>(expression_ops);
    Extended scaled = value * (Extended(1) - gamma);
    if (!(scaled > Extended(0))) return Extended(0);
    scaled = Prec::nextDown(scaled);
    return (scaled > Extended(0)) ? scaled : Extended(0);
}

// One entry of R R^T + sigma2 I - Rm^T Rm adds 2 rank products and sigma2, in
// whatever order the product kernel uses: one rounded product and at most
// 2 rank additions on any term.
long long gramResidualEntryOps(Eigen::Index rank)
{
    const long long width = static_cast<long long>(rank);
    if (width > (1LL << 26))
        throw BorderedVarianceError(
            "the bordered factor order exceeds the residual operation count");
    return 2 * width + 1;
}

double kernelAssemblyErrorBound(const Eigen::MatrixXd& kernel,
                                const Eigen::MatrixXd& symmetric)
{
    using Extended = gpr::extended::WorkingReal;
    const Extended unit =
        gpr::extended::WorkingPrecision<Extended>::unitRoundoff();
    const Extended order = static_cast<Extended>(kernel.cols());
    if (!(order * unit < Extended(1)))
        throw BorderedVarianceError(
            "the kernel order exceeds assembly-bound resolution");
    const Extended inflation = Extended(1) / (Extended(1) - order * unit);
    Extended bound = 0;
    for (Eigen::Index row = 0; row < kernel.rows(); ++row) {
        Extended row_sum = 0;
        for (Eigen::Index col = 0; col < kernel.cols(); ++col) {
            row_sum += workingAbs(static_cast<Extended>(symmetric(row, col)) -
                                  static_cast<Extended>(kernel(row, col)));
        }
        const Extended row_bound = inflation * row_sum;
        if (row_bound > bound) bound = row_bound;
    }
    return gpr::extended::roundUpToDouble(bound);
}

// Average of a matrix and its transpose. 0.5 * (K + K^T) overflows to
// infinity when an entry and its partner are finite but their sum is not,
// which makes the eigensolver return NaNs. 0.5 * (a + b) is used whenever
// that sum is finite, so ordinary entries stay bit-identical.
Eigen::MatrixXd overflowSafeSymmetricPart(const Eigen::MatrixXd& kernel)
{
    const Eigen::Index n = kernel.rows();
    if (kernel.cols() != n)
        throw std::invalid_argument("symmetric part requires a square kernel");
    Eigen::MatrixXd sym(n, n);
    for (Eigen::Index col = 0; col < n; ++col) {
        for (Eigen::Index row = col; row < n; ++row) {
            const double a = kernel(row, col);
            const double b = kernel(col, row);
            const double sum = a + b;
            const double mean =
                std::isfinite(sum) ? 0.5 * sum : (0.5 * a + 0.5 * b);
            sym(row, col) = mean;
            sym(col, row) = mean;
        }
    }
    return sym;
}

// Bound on the exact Frobenius residual of a matrix identity from the
// residual the working type computed and the entrywise sum of absolute values
// of the terms that formed it; see gpr::extended::frobeniusResidualUpperBound.
// A computed residual that cancels to zero still gets a positive bound.
template <typename Computed, typename AbsTerms>
gpr::extended::WorkingReal certifiedResidual(const Computed& computed,
                                             const AbsTerms& abs_terms,
                                             long long entry_ops)
{
    using Extended = gpr::extended::WorkingReal;
    const Extended bound = gpr::extended::frobeniusResidualUpperBound<Extended>(
        computed, abs_terms, entry_ops);
    if (!workingIsFinite(bound)) {
        throw BorderedVarianceError(
            "the bordered residual bound exceeds working-precision "
            "resolution");
    }
    return bound;
}

void validateJointJacobians(const Eigen::MatrixXd& points,
                            const std::vector<Eigen::MatrixXd>& jacobians)
{
    if (points.rows() <= 0 ||
        jacobians.size() != static_cast<std::size_t>(points.rows())) {
        throw std::invalid_argument(
            "joint factorization requires one Jacobian per observation");
    }
    Eigen::Index gradient_components = -1;
    for (const Eigen::MatrixXd& jacobian: jacobians) {
        if (jacobian.rows() != points.cols() || jacobian.cols() <= 0) {
            throw std::invalid_argument(
                "joint factorization requires complete gradient channels");
        }
        if (gradient_components < 0) {
            gradient_components = jacobian.cols();
        } else if (jacobian.cols() != gradient_components) {
            throw std::invalid_argument(
                "joint observations require a common gradient dimension");
        }
    }
}

void validateJointAffineJacobians(
    const Eigen::MatrixXd& coordinates,
    const std::vector<Eigen::MatrixXd>& tangent_jacobians,
    const std::vector<Eigen::MatrixXd>& normal_jacobians)
{
    validateJointJacobians(coordinates, tangent_jacobians);
    if (normal_jacobians.size() != tangent_jacobians.size()) {
        throw std::invalid_argument(
            "affine joint factorization requires tangent and normal "
            "Jacobians");
    }
    const Eigen::Index gradient_components = tangent_jacobians[0].cols();
    const Eigen::Index normal_dimension = normal_jacobians[0].rows();
    for (const Eigen::MatrixXd& jacobian: normal_jacobians) {
        if (jacobian.rows() != normal_dimension ||
            jacobian.cols() != gradient_components) {
            throw std::invalid_argument(
                "affine joint Jacobians must share observation dimensions");
        }
    }
}

}  // namespace

namespace {

double singularCutoff(const Eigen::VectorXd& S, double sv_rtol,
                      double sv_abs_tol)
{
    if (S.size() == 0) return 0.0;
    return std::max(sv_rtol * S(0), sv_abs_tol);
}

double dualKernelSingularCutoff(const Eigen::VectorXd& S, double sv_rtol,
                                double sv_abs_tol)
{
    double cutoff = singularCutoff(S, sv_rtol, sv_abs_tol);
    if (S.size() == 0) return cutoff;

    const double s0 = std::abs(S(0));
    const double neps =
        static_cast<double>(S.size()) * std::numeric_limits<double>::epsilon();
    if (std::isfinite(s0) && s0 > 0.0 && neps > 0.0 && neps < 1.0) {
        // Symmetric eigensolvers are backward stable: the returned eigensystem
        // is exact for K + E with ||E|| bounded by the Higham gamma_n model
        // (doi:10.1137/1.9780898718027). A PSD-kernel eigenvalue below that
        // perturbation scale is numerical nullspace; retaining sqrt(lambda)
        // from it changes variance projectors without adding resolvable signal.
        const double gamma_n = neps / (1.0 - neps);
        cutoff = std::max(cutoff, std::sqrt(gamma_n) * s0);
    }
    return cutoff;
}

Eigen::Index keptSingularRank(const Eigen::VectorXd& S, double cutoff)
{
    return gpr::linalg::resolvedSingularRank(S, cutoff);
}

Eigen::Index keptSingularRankWithChop(const Eigen::VectorXd& S, double cutoff,
                                      double chop_tol, double sigma2)
{
    Eigen::Index rank = keptSingularRank(S, cutoff);
    if (rank <= 0 || !(chop_tol > 0.0 && chop_tol < 1.0)) return rank;
    const Eigen::Index chopped = StableBasisND::standardChop(S, chop_tol);
    if (chopped <= 0) return rank;
    Eigen::Index kept = std::min(rank, chopped);
    // The chop is a plateau test on the spectrum alone. A dropped component
    // with signal eigenvalue s^2 is treated as s^2 = 0 by every posterior
    // formula (its shrinkage s^2/(s^2 + sigma2) becomes 0), which perturbs
    // (K + sigma2 I)^-1 by s^2 / (sigma2 (s^2 + sigma2)) <= s^2 / sigma2^2,
    // i.e. by a relative s^2 / sigma2 of the noise-dominated inverse. So a
    // component may leave the basis only when s^2 <= chop_tol * sigma2;
    // everything above that stays, whatever the plateau says.
    if (sigma2 > 0.0 && std::isfinite(sigma2)) {
        const double keep_below = chop_tol * sigma2;
        while (kept < rank && S(kept) * S(kept) > keep_below)
            ++kept;
    }
    return kept;
}

Eigen::ArrayXd stablePosteriorShrinkage(const Eigen::ArrayXd& signal_eigvals,
                                        double sigma2, Eigen::Index nobs)
{
    Eigen::ArrayXd shrink = signal_eigvals / (signal_eigvals + sigma2);
    for (Eigen::Index i = 0; i < shrink.size(); ++i) {
        if (!std::isfinite(shrink(i)) && signal_eigvals(i) == 0.0 &&
            sigma2 == 0.0)
            shrink(i) = 0.0;
    }
    if (shrink.size() <= 1 || !(sigma2 > 0.0)) return shrink;

    const double neps = static_cast<double>(std::max<Eigen::Index>(1, nobs)) *
                        std::numeric_limits<double>::epsilon();
    if (!(neps > 0.0 && neps < 1.0)) return shrink;
    const double gamma_n = neps / (1.0 - neps);
    const double eigengap_tol = std::sqrt(gamma_n);

    Eigen::Index first = 0;
    while (first < shrink.size()) {
        Eigen::Index last = first + 1;
        double lo = signal_eigvals(first);
        double hi = signal_eigvals(first);
        while (last < shrink.size()) {
            const double candidate = signal_eigvals(last);
            const double next_lo = std::min(lo, candidate);
            const double next_hi = std::max(hi, candidate);
            const double scale = std::max(std::abs(next_lo), std::abs(next_hi));
            if (scale <= 0.0 || next_hi - next_lo > eigengap_tol * scale) break;
            lo = next_lo;
            hi = next_hi;
            ++last;
        }
        if (last - first > 1) {
            const double block = shrink.segment(first, last - first).mean();
            shrink.segment(first, last - first).setConstant(block);
        }
        first = last;
    }
    return shrink;
}

double symmetricEigenUpperBound(const Eigen::MatrixXd& sym)
{
    if (sym.rows() != sym.cols())
        return std::numeric_limits<double>::quiet_NaN();
    if (sym.rows() == 0) return 0.0;

    double upper = -std::numeric_limits<double>::infinity();
    for (Eigen::Index i = 0; i < sym.rows(); ++i) {
        double radius = 0.0;
        for (Eigen::Index j = 0; j < sym.cols(); ++j) {
            if (i == j) continue;
            radius += std::abs(sym(i, j));
        }
        upper = std::max(upper, sym(i, i) + radius);
    }
    if (!std::isfinite(upper)) return upper;
    return std::nextafter(std::max(0.0, upper),
                          std::numeric_limits<double>::infinity());
}

// Host eigenpairs of the dual kernel: Eigen's tridiagonalization and
// implicit QR, compiled without EIGEN_USE_BLAS. LAPACK dsyevr reduces and
// back-transforms on the OpenBLAS kernel the CPU selects at load, so its
// eigenvectors, and the GP-NEB trajectory that follows them, moved with
// OPENBLAS_CORETYPE. Canonical sign and tie order as for every driver.
bool hostSymmetricEigenpairs(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                             Eigen::MatrixXd& evecs)
{
    if (!gpr::linalg::teamDivideConquerEigen(sym, evals, evecs)) return false;
    if (evals.size() > 0) gpr::linalg::canonicalizeEigenpairs(evals, evecs);
    return true;
}

// Eigenpairs with lambda > min_eval, ascending: the (vl, vu] value range of
// the full spectrum with vu the Gershgorin bound.
bool hostSymmetricEigenpairsAbove(const Eigen::MatrixXd& sym, double min_eval,
                                  Eigen::VectorXd& evals,
                                  Eigen::MatrixXd& evecs)
{
    if (sym.rows() != sym.cols()) return false;
    if (!(min_eval >= 0.0) || !std::isfinite(min_eval)) return false;
    if (sym.rows() == 0) {
        evals.resize(0);
        evecs.resize(0, 0);
        return true;
    }
    const double upper = symmetricEigenUpperBound(sym);
    if (!(std::isfinite(upper) && upper > min_eval)) return false;
    Eigen::VectorXd all_evals;
    Eigen::MatrixXd all_evecs;
    if (!hostSymmetricEigenpairs(sym, all_evals, all_evecs)) return false;
    if (all_evals.size() != all_evecs.cols() || all_evecs.rows() != sym.rows())
        return false;
    Eigen::Index keep = 0;
    for (Eigen::Index i = 0; i < all_evals.size(); ++i)
        if (all_evals(i) > min_eval) ++keep;
    evals.resize(keep);
    evecs.resize(sym.rows(), keep);
    Eigen::Index column = 0;
    for (Eigen::Index i = 0; i < all_evals.size(); ++i) {
        if (!(all_evals(i) > min_eval)) continue;
        evals(column) = all_evals(i);
        evecs.col(column) = all_evecs.col(i);
        ++column;
    }
    return true;
}

// Full ascending eigendecomposition for the rank-N dual-kernel eigensolve --
// the per-outer HS-SVD bottleneck. Tries the dlopen'd cuSOLVER
// syevd first (GPU, present in build-gpu-scalapack on A100 nodes), then the
// host solver. Both return the same ascending all-eigenpairs decomposition.
// The host solver canonicalizes the sign and the near-tie order, so a
// reconstruction and a mode that follows one column do not depend on the
// CPU.

namespace {
// Every rank owns the replicated dual-kernel solve. Sharing one visible GPU
// across ranks adds CUDA-context contention without distributing the work.
/// Reproducible mode stays on the host Eigen solver at every rank count.
/// Library mode uses that same self-adjoint solver on the host. cuSOLVER
/// and pdsyev each round by their own blocking.
bool reproducibleBasis() noexcept
{
    return linalg::distributedFactorization() ==
           linalg::DistributedFactorization::Reproducible;
}

bool gpuEighUsableInProcess(const linalg::MpiContext& process_group) noexcept
{
    return detail::useGpuEigensolverForProcessCount(process_group.nprocs);
}

linalg::CusolverEighLib* availableGpuEigensolver(
    const linalg::MpiContext& process_group)
{
    if (reproducibleBasis() || !gpuEighUsableInProcess(process_group))
        return nullptr;
    auto& cusolver = linalg::CusolverEighLib::instance();
    return cusolver.available() ? &cusolver : nullptr;
}
}  // namespace

/// Below this order the two-stage reduction is not worth its extra stage:
/// with a semibandwidth of 64 it takes four panels before the blocked
/// update has anything to amortise, so the crossover is derived from the
/// band, not tuned. Smaller problems keep the one-stage path.

/// Eigenpairs for a symmetric block, distributed only when ranks exist
/// to distribute across.
///
/// Measured on one node, same matrices, OMP and OpenBLAS pinned to one
/// thread, LAPACK's MRRR driver (dsyevr, which LapackRrrLib already
/// wrapped) against pdsyev on a 1x1 grid and against the two-stage
/// path in TwoStageEigen.h:
///
///   n      dsyevr   pdsyev   two-stage
///   512    0.023    0.026    0.041
///   1240   0.232    0.267    0.420
///   2000   0.861    0.992    1.816
///   3000   2.632    2.963    8.931
///   4400   8.407    9.183   30.682
///   5200  13.193   14.281   51.785
///
/// dsyevr won at every size on one rank. What ranks buy is real though:
/// pdsyev at n=4400 is 8.2 s on one, 5.8 on four and 4.0 on eight, so
/// above a rank it beats the serial 8.4 s. Hence the gate is back on
/// nprocs, which is what it was measuring all along. One rank now takes
/// the host solver, which is slower than dsyevr (about 1.6x at n=200 and
/// 5x at n=2000) and does not follow OPENBLAS_CORETYPE.
bool dispatchAllEigenpairs(linalg::BackendContext& context,
                           const Eigen::MatrixXd& sym,
                           Eigen::VectorXd& evals_asc,
                           Eigen::MatrixXd& evecs_asc, const char** driver_name)
{
#ifdef GPR_LINALG_SCALAPACK
    auto& st = context.distributed();
    st.initialize();
    if (!reproducibleBasis() && linalg::unconstrainedLibraryReductions() &&
        st.nprocs() > 1 &&
        sym.rows() >= gpr::linalg::kMinDistributedSymmetricEigenOrder &&
        context.distributed_symmetric_eigen(sym, evals_asc, evecs_asc,
                                            driver_name)) {
        return true;
    }
#endif
    if (driver_name != nullptr) *driver_name = "serial_floor";
    return false;
}

bool fastAllEigenpairs(const linalg::MpiContext& process_group,
                       const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                       Eigen::MatrixXd& evecs,
                       const char** driver_name = nullptr)
{
    const auto eigen_start = std::chrono::steady_clock::now();
    const auto note_eigen = [&]() {
        gpr::PhaseTimers::eigensolve_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          eigen_start)
                .count();
    };
    if (reproducibleBasis()) {
        const bool solved = hostSymmetricEigenpairs(sym, evals, evecs);
        if (solved && driver_name != nullptr)
            *driver_name = "eigen_selfadjoint";
        note_eigen();
        return solved;
    }
    auto* cusolver = availableGpuEigensolver(process_group);
    if (cusolver && cusolver->allEigenpairs(sym, evals, evecs)) {
        if (driver_name != nullptr) *driver_name = "cusolver_syevd";
        note_eigen();
        return true;
    }
    const bool valid = hostSymmetricEigenpairs(sym, evals, evecs);
    if (valid && driver_name != nullptr) *driver_name = "eigen_selfadjoint";
    note_eigen();
    return valid;
}

// Eigenpairs with eigenvalue > min_eval, ascending. cuSOLVER syevd computes the
// full spectrum, so this matches the LAPACK dsyevr range='V' half-open (vl, vu]
// semantics by filtering the full ascending decomposition with the same strict
// lower bound. The host solver filters its full spectrum the same way.
#if defined(__GNUC__)
__attribute__((used))
#endif
bool fastEigenpairsAbove(const linalg::MpiContext& process_group,
                         const Eigen::MatrixXd& sym, double min_eval,
                         Eigen::VectorXd& evals, Eigen::MatrixXd& evecs,
                         const char** driver_name = nullptr)
{
    if (sym.rows() != sym.cols() || !(min_eval >= 0.0) ||
        !std::isfinite(min_eval))
        return false;
    if (reproducibleBasis()) {
        const bool valid =
            hostSymmetricEigenpairsAbove(sym, min_eval, evals, evecs);
        if (valid && driver_name != nullptr) *driver_name = "eigen_selfadjoint";
        return valid;
    }
    auto* cusolver = availableGpuEigensolver(process_group);
    if (cusolver) {
        Eigen::VectorXd all_evals;
        Eigen::MatrixXd all_evecs;
        if (cusolver->allEigenpairs(sym, all_evals, all_evecs) &&
            all_evecs.rows() == sym.rows() &&
            all_evecs.cols() == all_evals.size()) {
            Eigen::Index keep = 0;
            for (Eigen::Index i = 0; i < all_evals.size(); ++i)
                if (all_evals(i) > min_eval) ++keep;
            evals.resize(keep);
            evecs.resize(all_evecs.rows(), keep);
            Eigen::Index c = 0;
            for (Eigen::Index i = 0; i < all_evals.size(); ++i) {
                if (all_evals(i) > min_eval) {
                    evals(c) = all_evals(i);
                    evecs.col(c) = all_evecs.col(i);
                    ++c;
                }
            }
            if (driver_name != nullptr) *driver_name = "cusolver_syevd";
            return true;
        }
    }
    const bool valid =
        hostSymmetricEigenpairsAbove(sym, min_eval, evals, evecs);
    if (valid && driver_name != nullptr) *driver_name = "eigen_selfadjoint";
    return valid;
}

}  // namespace

namespace linalg {
bool covarianceDsyevr(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                      Eigen::MatrixXd& evecs)
{
    return hostSymmetricEigenpairs(sym, evals, evecs);
}
}  // namespace linalg

bool detail::gpuFullKernelEigensolverAvailable() noexcept
{
    return gpuFullKernelEigensolverAvailable(linalg::BackendContext{}.mpi());
}

bool detail::gpuFullKernelEigensolverAvailable(
    const linalg::MpiContext& process_group) noexcept
{
    return availableGpuEigensolver(process_group) != nullptr;
}

StableBasisND::StableBasisND()
    : backend_context_(std::make_shared<linalg::BackendContext>())
{
}

StableBasisND::StableBasisND(std::shared_ptr<linalg::BackendContext> context)
    : backend_context_(std::move(context))
{
    if (!backend_context_)
        throw std::invalid_argument("stable basis requires a backend context");
}

Eigen::MatrixXd StableBasis1D::eigenfunctions(const Eigen::VectorXd& x) const
{
    // phi_n(x) = sqrt(beta/(2^n n!)) exp(-delta2 x^2) H_n(alpha beta x), H_n
    // the physicists' Hermite polynomial. Evaluated via the NORMALIZED
    // recurrence
    //   psi_n(u) = sqrt(beta/(2^n n!)) H_n(u),
    //   psi_0 = sqrt(beta),  psi_1 = sqrt(2 beta) u,
    //   psi_{n+1} = sqrt(2/(n+1)) u psi_n - sqrt(n/(n+1)) psi_{n-1},
    // whose O(1) coefficients avoid the 2^n n! overflow of the direct form
    // (numpy hermval overflowed for the large n the flat regime needs).
    const Eigen::Index m = x.size();
    if (N_ <= 0) return Eigen::MatrixXd(m, 0);
    Eigen::MatrixXd Phi(m, N_);
    const Eigen::ArrayXd u = (alpha_ * beta_) * x.array();
    const Eigen::ArrayXd env = (-delta2_ * x.array().square()).exp();
    const double sb = std::sqrt(beta_);

    Eigen::ArrayXd psi_prev = Eigen::ArrayXd::Constant(m, sb);  // psi_0
    Phi.col(0) = (env * psi_prev).matrix();
    if (N_ >= 2) {
        Eigen::ArrayXd psi_cur = std::sqrt(2.0) * sb * u;  // psi_1
        Phi.col(1) = (env * psi_cur).matrix();
        for (int n = 1; n + 1 < N_; ++n) {
            const double a = std::sqrt(2.0 / (n + 1));
            const double b = std::sqrt(static_cast<double>(n) / (n + 1));
            Eigen::ArrayXd psi_next = a * (u * psi_cur) - b * psi_prev;
            Phi.col(n + 1) = (env * psi_next).matrix();
            psi_prev = psi_cur;
            psi_cur = psi_next;
        }
    }
    return Phi;
}

void StableBasis1D::eigenfunctionsWithEpsDerivative(
    const Eigen::VectorXd& x, Eigen::MatrixXd& Phi,
    Eigen::MatrixXd& dPhi_deps) const
{
    // Carries the normalized psi recurrence and its d/d(eps) in parallel; the
    // env/u/beta eps-derivatives are the closed forms verified in
    // scripts/derive_hssvd_eps_gradient.py.
    const Eigen::Index m = x.size();
    if (N_ <= 0) {
        Phi.resize(m, 0);
        dPhi_deps.resize(m, 0);
        return;
    }
    Phi.resize(m, N_);
    dPhi_deps.resize(m, N_);
    const double dbeta = 2.0 * eps_ / (alpha_ * alpha_ * beta_ * beta_ * beta_);
    const double ddelta2 = alpha_ * alpha_ * beta_ * dbeta;
    const Eigen::ArrayXd u = (alpha_ * beta_) * x.array();
    const Eigen::ArrayXd du = (alpha_ * dbeta) * x.array();  // d u/d eps
    const Eigen::ArrayXd env = (-delta2_ * x.array().square()).exp();
    const Eigen::ArrayXd denv =
        env * (-x.array().square() * ddelta2);  // d env/d eps
    const double sb = std::sqrt(beta_);
    const double dsb = dbeta / (2.0 * sb);  // d sqrt(beta)/d eps

    Eigen::ArrayXd psi_prev = Eigen::ArrayXd::Constant(m, sb);  // psi_0
    Eigen::ArrayXd dpsi_prev = Eigen::ArrayXd::Constant(m, dsb);
    Phi.col(0) = (env * psi_prev).matrix();
    dPhi_deps.col(0) = (denv * psi_prev + env * dpsi_prev).matrix();
    if (N_ >= 2) {
        Eigen::ArrayXd psi_cur = std::sqrt(2.0) * sb * u;  // psi_1
        Eigen::ArrayXd dpsi_cur = std::sqrt(2.0) * (dsb * u + sb * du);
        Phi.col(1) = (env * psi_cur).matrix();
        dPhi_deps.col(1) = (denv * psi_cur + env * dpsi_cur).matrix();
        for (int n = 1; n + 1 < N_; ++n) {
            const double a = std::sqrt(2.0 / (n + 1));
            const double b = std::sqrt(static_cast<double>(n) / (n + 1));
            Eigen::ArrayXd psi_next = a * (u * psi_cur) - b * psi_prev;
            Eigen::ArrayXd dpsi_next =
                a * (du * psi_cur + u * dpsi_cur) - b * dpsi_prev;
            Phi.col(n + 1) = (env * psi_next).matrix();
            dPhi_deps.col(n + 1) = (denv * psi_next + env * dpsi_next).matrix();
            psi_prev = psi_cur;
            psi_cur = psi_next;
            dpsi_prev = dpsi_cur;
            dpsi_cur = dpsi_next;
        }
    }
}

Eigen::VectorXd StableBasis1D::sqrtLambdaEpsDerivative() const
{
    if (N_ <= 0) return Eigen::VectorXd(0);
    Eigen::VectorXd out(N_);
    const double dbeta = 2.0 * eps_ / (alpha_ * alpha_ * beta_ * beta_ * beta_);
    const double ddelta2 = alpha_ * alpha_ * beta_ * dbeta;
    const double denom = alpha_ * alpha_ + delta2_ + eps_ * eps_;
    const double ddenom = ddelta2 + 2.0 * eps_;
    const double lam0 = std::sqrt(alpha_ * alpha_ / denom);
    const double r = eps_ * eps_ / denom;
    const double dlam0 = -alpha_ * ddenom / (2.0 * std::pow(denom, 1.5));
    const double dr =
        (2.0 * eps_ * denom - eps_ * eps_ * ddenom) / (denom * denom);
    for (int n = 0; n < N_; ++n) {
        const double mode =
            (r == 0.0) ? 0.0 : static_cast<double>(n) * dr / (2.0 * r);
        out(n) = sqrt_lam_(n) * (dlam0 / (2.0 * lam0) + mode);
    }
    return out;
}

void StableBasis1D::factorize(const Eigen::VectorXd& x, double eps,
                              double alpha, int n_extra, double sv_rtol)
{
    const Eigen::Index x_rows = x.size();
    const bool rows_fit =
        x_rows <= static_cast<Eigen::Index>(std::numeric_limits<int>::max());
    const bool extra_fit =
        n_extra >= 0 && rows_fit &&
        static_cast<Eigen::Index>(n_extra) <=
            static_cast<Eigen::Index>(std::numeric_limits<int>::max()) - x_rows;
    if (!extra_fit)
        throw std::invalid_argument(
            "stable basis order exceeds the representable dimension");
    eps_ = eps;
    alpha_ = alpha;
    M_ = static_cast<int>(x_rows);
    N_ = M_ + n_extra;
    // Fasshauer-McCourt Gaussian-eigenpair constants (verified in
    // scripts/derive_hssvd_gradient.py).
    beta_ = std::pow(1.0 + std::pow(2.0 * eps / alpha, 2), 0.25);
    delta2_ = alpha * alpha / 2.0 * (beta_ * beta_ - 1.0);
    const double denom = alpha * alpha + delta2_ + eps * eps;
    const double r = eps * eps / denom;  // eigenvalue ratio < 1
    const double lam0 = std::sqrt(alpha * alpha / denom);
    // sqrt(lambda_n) = sqrt(lam0) * r^{n/2}
    sqrt_lam_.resize(N_);
    const double sqrt_lam0 = std::sqrt(lam0);
    const double sqrt_r = std::sqrt(r);
    double s = sqrt_lam0;
    for (int n = 0; n < N_; ++n) {
        sqrt_lam_(n) = s;
        s *= sqrt_r;
    }

    // A = Phi diag(sqrt(lambda))  (M x N), so K = A A^T.
    const Eigen::MatrixXd Phi = eigenfunctions(x);  // M x N
    Eigen::MatrixXd A = Phi;
    A.array().rowwise() *= sqrt_lam_.transpose().array();

    // Thin SVD: A = U S V^T. Stable basis Psi(x) = A(x) V S^{-1}; at the nodes
    // Psi(X) = U (orthonormal) -> cond 1. Drop the Mercer tail (S <= rtol*S0)
    // so 1/S does not reinject conditioning.
    Eigen::BDCSVD<Eigen::MatrixXd> svd(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& S = svd.singularValues();
    if (S.size() == 0) {
        rank_ = 0;
        W_.resize(N_, 0);
        Psi_X_.resize(M_, 0);
        return;
    }
    const double thresh = sv_rtol * S(0);
    rank_ = 0;
    while (rank_ < S.size() && S(rank_) > thresh)
        ++rank_;

    const Eigen::MatrixXd Vr = svd.matrixV().leftCols(rank_);  // N x rank
    const Eigen::VectorXd Sr = S.head(rank_);
    W_ = Vr.array().rowwise() / Sr.transpose().array();  // N x rank
    Psi_X_ = A * W_;  // M x rank (= U[:,kept])
}

Eigen::VectorXd StableBasis1D::solve(const Eigen::VectorXd& y) const
{
    // Solve the interpolation system Psi_X b = y in least-squares sense.
    //
    // In exact arithmetic Psi_X = A V S^{-1} = U[:,kept] has orthonormal
    // columns, which would make b = Psi_X^T y. In float64 that orthonormality
    // is LOST at the threshold mode: the last retained singular value sits at
    // ~sv_rtol*S0 ~ 1e-13*S0, so forming A (V/S) divides by ~1e-13 and the
    // rounding in that column drifts Psi_X^T Psi_X from I by ~3e-6. The
    // transpose shortcut then carries that ~3e-6 error into b, which inflates
    // the train residual to ~1e-9 and the off-node error to ~1e-3. A
    // column-pivoted Householder QR solves the actual least-squares problem and
    // restores train RMSE ~1e-16 and off-node accuracy ~1e-10 at the same rank
    // (matching numpy.linalg.lstsq in the prototype).
    return Psi_X_.colPivHouseholderQr().solve(y);
}

Eigen::MatrixXd StableBasis1D::evalBasis(const Eigen::VectorXd& xstar) const
{
    Eigen::MatrixXd A = eigenfunctions(xstar);  // m x N
    A.array().rowwise() *= sqrt_lam_.transpose().array();
    return A * W_;  // m x rank
}

Eigen::VectorXd StableBasis1D::predict(const Eigen::VectorXd& xstar,
                                       const Eigen::VectorXd& b) const
{
    return evalBasis(xstar) * b;
}

double StableBasis1D::conditionNumber() const
{
    if (Psi_X_.size() == 0) return 0.0;
    Eigen::BDCSVD<Eigen::MatrixXd> svd(Psi_X_);
    const Eigen::VectorXd& S = svd.singularValues();
    if (S.size() == 0 || S(S.size() - 1) == 0.0) return 0.0;
    return S(0) / S(S.size() - 1);
}

// ---------------------------------------------------------------------------
// StableBasisND: d-dimensional, gradient-enhanced stable basis.
// ---------------------------------------------------------------------------

namespace {

// All multi-indices alpha in N^dim with sum(alpha) <= max_degree, graded order
// (by total degree, then lexicographic) -- the tensor truncation set.
Eigen::MatrixXi gradedMultiIndices(int dim, int max_degree)
{
    if (dim < 0) return Eigen::MatrixXi(0, 0);
    if (max_degree < 0) return Eigen::MatrixXi(0, dim);
    if (dim > 0 && max_degree == std::numeric_limits<int>::max())
        throw std::invalid_argument(
            "graded multi-index degree exceeds the representable range");
    std::vector<std::vector<int>> idx;
    std::vector<int> a(static_cast<std::size_t>(dim), 0);
    // odometer over {0..max_degree}^dim, keep sum <= max_degree
    while (true) {
        long long s = 0;
        for (int k = 0; k < dim; ++k)
            s += a[k];
        if (s <= max_degree) idx.push_back(a);
        int k = dim - 1;
        while (k >= 0) {
            if (++a[k] <= max_degree) break;
            a[k] = 0;
            --k;
        }
        if (k < 0) break;
    }
    std::sort(idx.begin(), idx.end(),
              [](const std::vector<int>& p, const std::vector<int>& q) {
                  int sp = 0, sq = 0;
                  for (int v: p)
                      sp += v;
                  for (int v: q)
                      sq += v;
                  if (sp != sq) return sp < sq;
                  return p < q;
              });
    Eigen::MatrixXi M(static_cast<Eigen::Index>(idx.size()), dim);
    for (Eigen::Index i = 0; i < M.rows(); ++i)
        for (int k = 0; k < dim; ++k)
            M(i, k) = idx[i][k];
    return M;
}

}  // namespace

Eigen::Index StableBasisND::standardChop(const Eigen::VectorXd& coeffs,
                                         double tol)
{
    // Port of the Aurentz-Trefethen standardChop algorithm
    // (doi:10.1145/2998442). Indices are kept 1-based to match the paper;
    // returns the count of leading entries to retain, or coeffs.size() when no
    // plateau is found.
    if (coeffs.size() >
        static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return coeffs.size();
    const int n = static_cast<int>(coeffs.size());
    if (tol >= 1.0) return 1;
    if (n < 17 || n == std::numeric_limits<int>::max()) return n;
    // Step 1: monotone-nonincreasing envelope, normalized to begin at 1.
    std::vector<double> m(n + 1, 0.0);
    m[n] = std::abs(coeffs(n - 1));
    for (int j = n - 1; j >= 1; --j)
        m[j] = std::max(std::abs(coeffs(j - 1)), m[j + 1]);
    if (m[1] == 0.0) return 1;
    std::vector<double> env(n + 1, 0.0);
    for (int j = 1; j <= n; ++j)
        env[j] = m[j] / m[1];
    // Step 2: scan for a plateau point.
    int plateauPoint = 0, j2 = 0;
    bool found = false;
    for (int j = 2; j <= n; ++j) {
        const double j2_rounded =
            std::round(1.25 * static_cast<double>(j) + 5.0);
        if (!(j2_rounded <= static_cast<double>(n))) return n;
        j2 = static_cast<int>(j2_rounded);
        if (j2 > n) return n;  // no plateau -> not happy
        const double e1 = env[j], e2 = env[j2];
        const double r = 3.0 * (1.0 - std::log(e1) / std::log(tol));
        if (e1 == 0.0 || e2 / e1 > r) {
            plateauPoint = j - 1;
            found = true;
            break;
        }
    }
    if (!found) return n;
    // Step 3: refine the cutoff with a left-biasing linear tilt.
    if (env[plateauPoint] == 0.0) return std::max(plateauPoint, 1);
    const double t76 = std::pow(tol, 7.0 / 6.0);
    int j3 = 0;
    for (int j = 1; j <= n; ++j)
        if (env[j] >= t76) ++j3;
    if (j3 < j2) {
        j2 = j3 + 1;
        if (j2 <= n) env[j2] = t76;
    }
    const double slope = (-1.0 / 3.0) * std::log10(tol);
    int dmin = 1;
    double best = std::numeric_limits<double>::infinity();
    for (int j = 1; j <= j2; ++j) {
        const double lin = (j2 > 1) ? slope * static_cast<double>(j - 1) /
                                          static_cast<double>(j2 - 1)
                                    : 0.0;
        const double cc = std::log10(env[j]) + lin;
        if (cc < best) {
            best = cc;
            dmin = j;
        }
    }
    return std::max(dmin - 1, 1);
}

int StableBasisND::autoMaxDegree(const Eigen::VectorXd& eps, double alpha,
                                 int dim, double target_tol, int max_degree_cap)
{
    // The largest sqrt(lambda) at total degree D concentrates the degree in the
    // slowest-decaying dimension: env(D) = prod_k sqrt(lam0_k) (max_k
    // sqrt(r_k))^D, a geometric series. standardChop on this per-degree
    // envelope returns where the Mercer expansion resolves the kernel to
    // target_tol, giving an eps-adaptive degree in place of a fixed constant.
    if (dim < 0 || max_degree_cap < 0 ||
        max_degree_cap == std::numeric_limits<int>::max() ||
        eps.size() < static_cast<Eigen::Index>(dim) || !std::isfinite(alpha) ||
        alpha == 0.0 || !std::isfinite(target_tol) || !(target_tol > 0.0))
        throw std::invalid_argument(
            "auto max degree arguments exceed the representable range");
    double prod_lam0 = 1.0, max_sqrt_r = 0.0;
    for (int k = 0; k < dim; ++k) {
        const double e = eps(k);
        if (!std::isfinite(e))
            throw std::invalid_argument(
                "auto max degree arguments exceed the representable range");
        const double beta = std::pow(1.0 + std::pow(2.0 * e / alpha, 2), 0.25);
        const double delta2 = alpha * alpha / 2.0 * (beta * beta - 1.0);
        const double denom = alpha * alpha + delta2 + e * e;
        const double rr = e * e / denom;
        const double lam0 = std::sqrt(alpha * alpha / denom);
        prod_lam0 *= std::sqrt(lam0);
        max_sqrt_r = std::max(max_sqrt_r, std::sqrt(rr));
    }
    Eigen::VectorXd env(max_degree_cap + 1);
    for (int D = 0; D <= max_degree_cap; ++D)
        env(D) = prod_lam0 * std::pow(max_sqrt_r, static_cast<double>(D));
    const int cut = static_cast<int>(standardChop(env, target_tol));
    int deg = cut - 1;  // degrees 0..cut-1 retained
    if (deg < 1) deg = 1;
    if (deg > max_degree_cap) deg = max_degree_cap;
    return deg;
}

bool StableBasisND::gradedModeCountExceedsLimit(int dim, int max_degree,
                                                Eigen::Index limit)
{
    if (dim < 0 || max_degree < 0 || limit < 0) return true;
    if (dim == 0 || max_degree == 0) return 1 > limit;
    if (max_degree > std::numeric_limits<int>::max() - dim) return true;

    const int k = std::min(dim, max_degree);
    const int n = dim + max_degree;
    long double count = 1.0L;
    const long double cap = static_cast<long double>(limit);
    for (int i = 1; i <= k; ++i) {
        count *= static_cast<long double>(n - k + i);
        count /= static_cast<long double>(i);
        if (count > cap) return true;
    }
    return count > cap;
}

int StableBasisND::capMaxDegreeByModeCount(int dim, int requested_degree,
                                           Eigen::Index mode_limit)
{
    if (requested_degree <= 0) return 0;
    if (mode_limit <= 0) return 0;
    int degree = requested_degree;
    while (degree > 0 && gradedModeCountExceedsLimit(dim, degree, mode_limit))
        --degree;
    return degree;
}

namespace {
std::atomic<std::size_t> g_stable_basis_factorizations{0};
}
std::size_t StableBasisND::factorizationCount() noexcept
{
    return g_stable_basis_factorizations.load(std::memory_order_relaxed);
}
void StableBasisND::recordDroppedSpectrum(const Eigen::VectorXd& S)
{
    // Largest eigenvalue s^2 the truncation discarded: the exact weight of a
    // discarded component in (K + sigma2 I)^-1 lies in
    // [1/(dropped_s2_max_ + sigma2), 1/sigma2]; the posterior formulas use
    // the lower end, which never overshoots the explicit posterior and is
    // exact to dropped_s2_max_/sigma2 relative (eps s2_max/sigma2 for the
    // resolution cutoff).
    //
    // A dropped eigenvalue below the eigensolver's backward error n eps s2_max
    // is rounding, not spectrum: its size and sign change with the solver,
    // and a weight 1/(s2 + sigma2) built on it moves every posterior
    // quantity by s2/sigma2 relative from one evaluation to the next. Such a
    // direction is null, and its weight is 1/sigma2.
    dropped_s2_max_ = 0.0;
    if (rank_ >= 0 && rank_ < S.size()) {
        const double s = S(rank_);
        const double s2 = std::isfinite(s) ? s * s : 0.0;
        const double s2_max =
            S.size() > 0 && std::isfinite(S(0)) ? S(0) * S(0) : 0.0;
        const double resolution =
            static_cast<double>(std::max<Eigen::Index>(1, S.size())) *
            std::numeric_limits<double>::epsilon() * s2_max;
        dropped_s2_max_ = s2 > resolution ? s2 : 0.0;
    }
}

void StableBasisND::factorizeKernel(const Eigen::MatrixXd& kernel,
                                    double sv_rtol, double sv_abs_tol,
                                    double sv_chop_tol)
{
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    ScopedPhaseTimer factorization_timer(PhaseTimers::factorization_seconds);
    ++PhaseTimers::factorization_count;
    PhaseTimers::factorization_rows += kernel.rows();
    g_stable_basis_factorizations.fetch_add(1, std::memory_order_relaxed);
    lapack_rrr_value_range_used_ = false;
    fast_kernel_eigensolver_used_ = false;
    last_kernel_factorize_driver_ = "eigen";
    condition_number_ = 0.0;
    dim_ = 0;
    M_ = static_cast<int>(kernel.rows());
    max_degree_ = 0;
    gradient_enhanced_ = true;
    affine_full_dim_ = 0;
    midx_.resize(0, 0);
    sqrt_lam_.resize(0);
    W_.resize(0, 0);
    A_train_.resize(0, 0);
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;

    if (kernel.rows() == 0 || kernel.rows() != kernel.cols()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(kernel.rows(), 0);
        Sr_.resize(0);
        return;
    }

    Eigen::MatrixXd sym = overflowSafeSymmetricPart(kernel);
    bordered_assembly_error_ = kernelAssemblyErrorBound(kernel, sym);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es =
        timedSymmetricEigen(sym);
    if (es.info() != Eigen::Success ||
        es.eigenvalues().size() != kernel.rows() ||
        es.eigenvectors().rows() != kernel.rows() ||
        es.eigenvectors().cols() != kernel.rows()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(kernel.rows(), 0);
        Sr_.resize(0);
        return;
    }

    Eigen::VectorXd evals_asc = es.eigenvalues();
    Eigen::MatrixXd evecs_asc = es.eigenvectors();
    gpr::linalg::canonicalizeEigenpairs(evals_asc, evecs_asc);
    const Eigen::Index n = evals_asc.size();
    Eigen::VectorXd S(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::Index src = n - 1 - i;
        S(i) = std::sqrt(std::max(0.0, evals_asc(src)));
    }

    rank_ = static_cast<int>(keptSingularRankWithChop(
        S, dualKernelSingularCutoff(S, sv_rtol, sv_abs_tol), sv_chop_tol,
        chop_sigma2_));
    recordDroppedSpectrum(S);
    Sr_ = S.head(rank_);
    Psi_.resize(kernel.rows(), rank_);
    for (Eigen::Index i = 0; i < rank_; ++i) {
        const Eigen::Index src = n - 1 - i;
        Psi_.col(i) = evecs_asc.col(src);
    }
    bordered_kernel_ = std::move(sym);
    condition_number_ = rank_ > 0 ? 1.0 : 0.0;
}

#ifdef GPR_LINALG_SCALAPACK
bool StableBasisND::factorizeKernelDistributed(const Eigen::MatrixXd& kernel,
                                               double sv_rtol,
                                               double sv_abs_tol,
                                               double sv_chop_tol)
{
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    ScopedPhaseTimer factorization_timer(PhaseTimers::factorization_seconds);
    ++PhaseTimers::factorization_count;
    PhaseTimers::factorization_rows += kernel.rows();
    lapack_rrr_value_range_used_ = false;
    last_kernel_factorize_driver_ = "serial_floor";
    condition_number_ = 0.0;
    dim_ = 0;
    M_ = static_cast<int>(kernel.rows());
    max_degree_ = 0;
    gradient_enhanced_ = true;
    affine_full_dim_ = 0;
    midx_.resize(0, 0);
    sqrt_lam_.resize(0);
    W_.resize(0, 0);
    A_train_.resize(0, 0);
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;

    if (kernel.rows() == 0 || kernel.rows() != kernel.cols()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(kernel.rows(), 0);
        Sr_.resize(0);
        return kernel.rows() == kernel.cols();
    }

    Eigen::MatrixXd sym = overflowSafeSymmetricPart(kernel);
    bordered_assembly_error_ = kernelAssemblyErrorBound(kernel, sym);
    Eigen::MatrixXd evecs_asc;
    Eigen::VectorXd evals_asc;
    if (kernel.rows() >
        static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        M_ = 0;
        Psi_.resize(kernel.rows(), 0);
        Sr_.resize(0);
        return false;
    }
    auto& st = backend().distributed();
    st.initialize();
    int eigensystem_ok = 0;
    const char* full_driver = "serial_floor";
    last_kernel_factorize_driver_ = full_driver;
    if (dispatchAllEigenpairs(backend(), sym, evals_asc, evecs_asc,
                              &full_driver)) {
        eigensystem_ok = 1;
        last_kernel_factorize_driver_ = full_driver;
    }
    if (eigensystem_ok == 0) {
        if (st.is_root()) {
            eigensystem_ok =
                fastAllEigenpairs(backend().mpi(), sym, evals_asc, evecs_asc)
                    ? 1
                    : 0;
            if (eigensystem_ok == 0) {
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es =
                    timedSymmetricEigen(sym);
                if (es.info() == Eigen::Success &&
                    es.eigenvalues().size() == kernel.rows() &&
                    es.eigenvectors().rows() == kernel.rows() &&
                    es.eigenvectors().cols() == kernel.rows()) {
                    evals_asc = es.eigenvalues();
                    evecs_asc = es.eigenvectors();
                    gpr::linalg::canonicalizeEigenpairs(evals_asc, evecs_asc);
                    eigensystem_ok = 1;
                }
            }
            if (eigensystem_ok != 0 && (evals_asc.size() != kernel.rows() ||
                                        evecs_asc.rows() != kernel.rows() ||
                                        evecs_asc.cols() != kernel.rows()))
                eigensystem_ok = 0;
        }
        MPI_Bcast(&eigensystem_ok, 1, MPI_INT, 0, st.world_comm());
        const int n_int = static_cast<int>(kernel.rows());
        if (eigensystem_ok != 0) {
            if (!st.is_root()) {
                evals_asc.resize(n_int);
                evecs_asc.resize(n_int, n_int);
            }
            MPI_Bcast(evals_asc.data(), n_int, MPI_DOUBLE, 0, st.world_comm());
            // Chunk the n * n eigenvector broadcast so n >= 46341 does not
            // overflow MPI's int count argument.
            const std::size_t total = static_cast<std::size_t>(n_int) *
                                      static_cast<std::size_t>(n_int);
            const std::size_t max_chunk =
                static_cast<std::size_t>(std::numeric_limits<int>::max());
            for (std::size_t offset = 0; offset < total;) {
                const int chunk =
                    static_cast<int>(std::min(total - offset, max_chunk));
                MPI_Bcast(evecs_asc.data() + offset, chunk, MPI_DOUBLE, 0,
                          st.world_comm());
                offset += static_cast<std::size_t>(chunk);
            }
        }
    }
    if (eigensystem_ok == 0 || evals_asc.size() != kernel.rows() ||
        evecs_asc.rows() != kernel.rows() ||
        evecs_asc.cols() != kernel.rows()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(kernel.rows(), 0);
        Sr_.resize(0);
        return false;
    }

    const Eigen::Index n = evals_asc.size();
    Eigen::VectorXd S(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::Index src = n - 1 - i;
        S(i) = std::sqrt(std::max(0.0, evals_asc(src)));
    }

    rank_ = static_cast<int>(keptSingularRankWithChop(
        S, dualKernelSingularCutoff(S, sv_rtol, sv_abs_tol), sv_chop_tol,
        chop_sigma2_));
    recordDroppedSpectrum(S);
    Sr_ = S.head(rank_);
    Psi_.resize(kernel.rows(), rank_);
    for (Eigen::Index i = 0; i < rank_; ++i) {
        const Eigen::Index src = n - 1 - i;
        Psi_.col(i) = evecs_asc.col(src);
    }
    bordered_kernel_ = std::move(sym);
    condition_number_ = rank_ > 0 ? 1.0 : 0.0;
    return true;
}
#endif

bool StableBasisND::factorizeKernelLapackRrr(const Eigen::MatrixXd& kernel,
                                             double sv_rtol, double sv_abs_tol,
                                             double sv_chop_tol,
                                             bool allow_value_range)
{
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    ScopedPhaseTimer factorization_timer(PhaseTimers::factorization_seconds);
    ++PhaseTimers::factorization_count;
    PhaseTimers::factorization_rows += kernel.rows();
    lapack_rrr_value_range_used_ = false;
    last_kernel_factorize_driver_ = "unset";
    condition_number_ = 0.0;
    dim_ = 0;
    M_ = static_cast<int>(kernel.rows());
    max_degree_ = 0;
    gradient_enhanced_ = true;
    affine_full_dim_ = 0;
    midx_.resize(0, 0);
    sqrt_lam_.resize(0);
    W_.resize(0, 0);
    A_train_.resize(0, 0);
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;

    if (kernel.rows() == 0 || kernel.rows() != kernel.cols()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(kernel.rows(), 0);
        Sr_.resize(0);
        return kernel.rows() == kernel.cols();
    }

    Eigen::MatrixXd sym = overflowSafeSymmetricPart(kernel);
    bordered_assembly_error_ = kernelAssemblyErrorBound(kernel, sym);
    Eigen::VectorXd evals_asc;
    Eigen::MatrixXd evecs_asc;
    bool used_cached_spectrum = false;
    const Eigen::Index cached_n = cached_spectrum_matrix_.rows();
    if (cached_n > 0 && cached_n < sym.rows() &&
        cached_spectrum_matrix_.cols() == cached_n &&
        cached_spectrum_evals_.size() == cached_n &&
        cached_spectrum_evecs_.rows() == cached_n &&
        cached_spectrum_evecs_.cols() == cached_n &&
        sym.topLeftCorner(cached_n, cached_n) == cached_spectrum_matrix_ &&
        extendSymmetricSpectrum(sym, cached_spectrum_evals_,
                                cached_spectrum_evecs_, evals_asc, evecs_asc)) {
        used_cached_spectrum = true;
        ++lapack_rrr_extensions_;
        last_kernel_factorize_driver_ = "lapack_rrr_arrowhead";
    } else if (cached_n == sym.rows() &&
               cached_spectrum_matrix_.cols() == cached_n &&
               cached_spectrum_matrix_ == sym &&
               cached_spectrum_evals_.size() == cached_n &&
               cached_spectrum_evecs_.rows() == cached_n &&
               cached_spectrum_evecs_.cols() == cached_n) {
        evals_asc = cached_spectrum_evals_;
        evecs_asc = cached_spectrum_evecs_;
        used_cached_spectrum = true;
        last_kernel_factorize_driver_ = "lapack_rrr_cache";
    }
    bool used_value_range = false;
    // DSYEVR range='V' returns eigenpairs with lambda in (vl, vu]. The HS-SVD
    // cutoff keeps singular values S > max(sv_rtol*S0, sv_abs_tol). A
    // Gershgorin upper bound S0 <= sqrt(upper_eval) proves that sv_abs_tol is
    // the active cutoff here, so vl=sv_abs_tol^2 removes exactly the same tail
    // as the full-spectrum path. standardChop needs the tail shape and keeps
    // the full-spectrum driver.
    if (!used_cached_spectrum && allow_value_range && sv_chop_tol <= 0.0 &&
        sv_abs_tol > 0.0) {
        const double upper_eval = symmetricEigenUpperBound(sym);
        const double upper_singular = std::sqrt(std::max(0.0, upper_eval));
        if (std::isfinite(upper_singular) &&
            sv_abs_tol >= sv_rtol * upper_singular &&
            fastEigenpairsAbove(backend().mpi(), sym, sv_abs_tol * sv_abs_tol,
                                evals_asc, evecs_asc,
                                &last_kernel_factorize_driver_)) {
            used_value_range = true;
        }
    }
    if (!used_cached_spectrum && !used_value_range &&
        !fastAllEigenpairs(backend().mpi(), sym, evals_asc, evecs_asc,
                           &last_kernel_factorize_driver_)) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(kernel.rows(), 0);
        Sr_.resize(0);
        return false;
    }
    // A value-range query returns only eigenvalues above vl. The full driver
    // returns one pair per row.
    const bool spectrum_shape_ok =
        evecs_asc.rows() == kernel.rows() &&
        evecs_asc.cols() >= evals_asc.size() && evals_asc.size() > 0 &&
        (used_value_range || evals_asc.size() == kernel.rows());
    if (!spectrum_shape_ok) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(kernel.rows(), 0);
        Sr_.resize(0);
        return false;
    }
    if (!used_cached_spectrum && !used_value_range) ++lapack_rrr_full_solves_;
    // A partial value-range spectrum is not a basis the next border can
    // extend. The full spectrum is the one DSYEVR would return again.
    if (!used_value_range && evals_asc.size() == sym.rows() &&
        evecs_asc.rows() == sym.rows() && evecs_asc.cols() == sym.rows()) {
        cached_spectrum_matrix_ = sym;
        cached_spectrum_evals_ = evals_asc;
        cached_spectrum_evecs_ = evecs_asc;
    }

    const Eigen::Index n = evals_asc.size();
    Eigen::VectorXd S(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::Index src = n - 1 - i;
        S(i) = std::sqrt(std::max(0.0, evals_asc(src)));
    }

    rank_ = static_cast<int>(keptSingularRankWithChop(
        S, dualKernelSingularCutoff(S, sv_rtol, sv_abs_tol), sv_chop_tol,
        chop_sigma2_));
    recordDroppedSpectrum(S);
    Sr_ = S.head(rank_);
    Psi_.resize(kernel.rows(), rank_);
    for (Eigen::Index i = 0; i < rank_; ++i) {
        const Eigen::Index src = n - 1 - i;
        Psi_.col(i) = evecs_asc.col(src);
    }
    bordered_kernel_ = std::move(sym);
    lapack_rrr_value_range_used_ = used_value_range;
    condition_number_ = rank_ > 0 ? 1.0 : 0.0;
    return true;
}

namespace {

// Shared finalization for the noisy-objective factorizations. evals_asc /
// evecs_asc hold the ascending eigensystem of C = K + sigma2 I; this stores
// the descending noisy eigenvalues mu_i, the orthonormal eigenbasis Psi, and
// the signal singular values Sr_(i) = sqrt(max(0, mu_i - sigma2)) used only by
// the shrink / predict paths. No eigenpair is dropped: the objective needs the
// full spectrum so the logdet and quadratic form are exact eigen-contractions.
void finalizeNoisyKernel(const Eigen::VectorXd& evals_asc,
                         const Eigen::MatrixXd& evecs_asc, double sigma2,
                         int& rank_out, Eigen::MatrixXd& Psi_out,
                         Eigen::VectorXd& Sr_out, Eigen::VectorXd& mu_out,
                         double& condition_number_out)
{
    const Eigen::Index n = evals_asc.size();
    if (evecs_asc.cols() < n ||
        n > static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
        rank_out = 0;
        Psi_out.resize(std::max<Eigen::Index>(0, evecs_asc.rows()), 0);
        Sr_out.resize(0);
        mu_out.resize(0);
        condition_number_out = 0.0;
        return;
    }
    Psi_out.resize(evecs_asc.rows(), n);
    Sr_out.resize(n);
    mu_out.resize(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::Index src = n - 1 - i;  // descending
        const double lambda = evals_asc(src);
        const double mu =
            std::isnan(lambda) ? lambda : std::max(sigma2, lambda);
        mu_out(i) = mu;
        Sr_out(i) = std::sqrt(std::max(0.0, mu - sigma2));
        Psi_out.col(i) = evecs_asc.col(src);
    }
    rank_out = static_cast<int>(n);
    condition_number_out = n > 0 ? 1.0 : 0.0;
}

}  // namespace

void StableBasisND::factorizeNoisyKernel(const Eigen::MatrixXd& noisy_kernel,
                                         double sigma2)
{
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    ScopedPhaseTimer factorization_timer(PhaseTimers::factorization_seconds);
    ++PhaseTimers::factorization_count;
    PhaseTimers::factorization_rows += noisy_kernel.rows();
    lapack_rrr_value_range_used_ = false;
    condition_number_ = 0.0;
    dim_ = 0;
    M_ = static_cast<int>(noisy_kernel.rows());
    max_degree_ = 0;
    gradient_enhanced_ = true;
    affine_full_dim_ = 0;
    midx_.resize(0, 0);
    sqrt_lam_.resize(0);
    W_.resize(0, 0);
    A_train_.resize(0, 0);
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;

    if (noisy_kernel.rows() == 0 ||
        noisy_kernel.rows() != noisy_kernel.cols()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(noisy_kernel.rows(), 0);
        Sr_.resize(0);
        return;
    }

    const Eigen::MatrixXd sym = overflowSafeSymmetricPart(noisy_kernel);
    // cuSOLVER syevd is divide-and-conquer -- the GPU equivalent of Eigen's
    // SelfAdjointEigenSolver -- so it is the faithful accelerator for this
    // (non-RRR) path. The flag's MRRR algorithm choice is preserved on the
    // CPU fallback below.
    auto* cusolver = availableGpuEigensolver(backend().mpi());
    Eigen::VectorXd evals_gpu;
    Eigen::MatrixXd evecs_gpu;
    if (cusolver && cusolver->allEigenpairs(sym, evals_gpu, evecs_gpu) &&
        evals_gpu.size() == sym.rows() && evecs_gpu.rows() == sym.rows() &&
        evecs_gpu.cols() == evals_gpu.size()) {
        finalizeNoisyKernel(evals_gpu, evecs_gpu, sigma2, rank_, Psi_, Sr_,
                            noisy_eigvals_, condition_number_);
        return;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es =
        timedSymmetricEigen(sym);
    if (es.info() != Eigen::Success ||
        es.eigenvalues().size() != noisy_kernel.rows() ||
        es.eigenvectors().rows() != noisy_kernel.rows() ||
        es.eigenvectors().cols() != es.eigenvalues().size()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(noisy_kernel.rows(), 0);
        Sr_.resize(0);
        return;
    }
    finalizeNoisyKernel(es.eigenvalues(), es.eigenvectors(), sigma2, rank_,
                        Psi_, Sr_, noisy_eigvals_, condition_number_);
}

bool StableBasisND::factorizeNoisyKernelLapackRrr(
    const Eigen::MatrixXd& noisy_kernel, double sigma2)
{
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    ScopedPhaseTimer factorization_timer(PhaseTimers::factorization_seconds);
    ++PhaseTimers::factorization_count;
    PhaseTimers::factorization_rows += noisy_kernel.rows();
    lapack_rrr_value_range_used_ = false;
    condition_number_ = 0.0;
    dim_ = 0;
    M_ = static_cast<int>(noisy_kernel.rows());
    max_degree_ = 0;
    gradient_enhanced_ = true;
    affine_full_dim_ = 0;
    midx_.resize(0, 0);
    sqrt_lam_.resize(0);
    W_.resize(0, 0);
    A_train_.resize(0, 0);
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;

    if (noisy_kernel.rows() == 0 ||
        noisy_kernel.rows() != noisy_kernel.cols()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(noisy_kernel.rows(), 0);
        Sr_.resize(0);
        return noisy_kernel.rows() == noisy_kernel.cols();
    }

    const Eigen::MatrixXd sym = overflowSafeSymmetricPart(noisy_kernel);
    Eigen::VectorXd evals_asc;
    Eigen::MatrixXd evecs_asc;
    if (!fastAllEigenpairs(backend().mpi(), sym, evals_asc, evecs_asc)) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(noisy_kernel.rows(), 0);
        Sr_.resize(0);
        noisy_eigvals_.resize(0);
        return false;
    }
    if (evals_asc.size() != noisy_kernel.rows() ||
        evecs_asc.rows() != noisy_kernel.rows() ||
        evecs_asc.cols() != evals_asc.size()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(noisy_kernel.rows(), 0);
        Sr_.resize(0);
        noisy_eigvals_.resize(0);
        return false;
    }
    finalizeNoisyKernel(evals_asc, evecs_asc, sigma2, rank_, Psi_, Sr_,
                        noisy_eigvals_, condition_number_);
    dropped_s2_max_ = 0.0;
    if (static_cast<Eigen::Index>(rank_) != evals_asc.size()) return false;
    return true;
}

void StableBasisND::factorizeKernelRandomized(const Eigen::MatrixXd& kernel,
                                              int sketch_size, int n_power_iter,
                                              double sv_rtol, double sv_abs_tol,
                                              double sv_chop_tol)
{
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    lapack_rrr_value_range_used_ = false;
    condition_number_ = 0.0;
    if (sketch_size <= 0) {
        factorizeKernel(kernel, sv_rtol, sv_abs_tol, sv_chop_tol);
        return;
    }

    dim_ = 0;
    M_ = static_cast<int>(kernel.rows());
    max_degree_ = 0;
    gradient_enhanced_ = true;
    affine_full_dim_ = 0;
    midx_.resize(0, 0);
    sqrt_lam_.resize(0);
    W_.resize(0, 0);
    A_train_.resize(0, 0);
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;

    if (kernel.rows() == 0 || kernel.rows() != kernel.cols()) {
        rank_ = 0;
        dropped_s2_max_ = 0.0;
        Psi_.resize(kernel.rows(), 0);
        Sr_.resize(0);
        return;
    }

    Eigen::MatrixXd sym = overflowSafeSymmetricPart(kernel);
    bordered_assembly_error_ = kernelAssemblyErrorBound(kernel, sym);
    const Eigen::Index n = sym.rows();
    Eigen::Index l = std::min<Eigen::Index>(
        std::max<Eigen::Index>(1, static_cast<Eigen::Index>(sketch_size)), n);
    const int n_power = std::max(0, n_power_iter);

    for (;;) {
        std::mt19937_64 gen(0x5EED1234ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        Eigen::MatrixXd Omega(n, l);
        for (Eigen::Index j = 0; j < l; ++j)
            for (Eigen::Index i = 0; i < n; ++i)
                Omega(i, j) = nd(gen);

        Eigen::MatrixXd Y = sym * Omega;
        for (int p = 0; p < n_power; ++p) {
            const Eigen::MatrixXd Qp =
                Eigen::HouseholderQR<Eigen::MatrixXd>(Y).householderQ() *
                Eigen::MatrixXd::Identity(n, l);
            Y = sym * Qp;
        }
        const Eigen::MatrixXd Q =
            Eigen::HouseholderQR<Eigen::MatrixXd>(Y).householderQ() *
            Eigen::MatrixXd::Identity(n, l);
        Eigen::MatrixXd T = Q.transpose() * sym * Q;
        T = overflowSafeSymmetricPart(T);

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es =
            timedSymmetricEigen(T);
        if (es.info() != Eigen::Success || es.eigenvalues().size() != l ||
            es.eigenvectors().rows() != l || es.eigenvectors().cols() != l) {
            rank_ = 0;
            dropped_s2_max_ = 0.0;
            noisy_eigvals_.resize(0);
            Psi_.resize(n, 0);
            Sr_.resize(0);
            return;
        }

        const Eigen::VectorXd evals_asc = es.eigenvalues();
        const Eigen::MatrixXd evecs_asc = es.eigenvectors();
        Eigen::VectorXd S(l);
        Eigen::MatrixXd Z(l, l);
        for (Eigen::Index i = 0; i < l; ++i) {
            const Eigen::Index src = l - 1 - i;
            S(i) = std::sqrt(std::max(0.0, evals_asc(src)));
            Z.col(i) = evecs_asc.col(src);
        }

        const Eigen::Index rk = keptSingularRankWithChop(
            S, dualKernelSingularCutoff(S, sv_rtol, sv_abs_tol), sv_chop_tol,
            chop_sigma2_);
        if (rk == l && l < n) {
            l = std::min<Eigen::Index>(2 * l, n);
            continue;
        }

        rank_ = static_cast<int>(rk);

        recordDroppedSpectrum(S);
        Sr_ = S.head(rk);
        Psi_ = Q * Z.leftCols(rk);
        bordered_kernel_ = std::move(sym);
        condition_number_ = rank_ > 0 ? 1.0 : 0.0;
        return;
    }
}

void StableBasisND::liftFromDeflatedSubspace(
    Eigen::Index full_rows, Eigen::MatrixXd lifted_psi,
    const detail::RigidDeflationState& deflation, double extra_assembly_error)
{
    M_ = static_cast<int>(full_rows);
    Psi_ = std::move(lifted_psi);
    const Eigen::Index expected_deflated = deflation.deflated_rows;
    const bool has_deflated_bordered =
        deflation.active && deflation.full_rows == full_rows &&
        bordered_kernel_.rows() == expected_deflated &&
        bordered_kernel_.cols() == expected_deflated;
    clearBorderedCache();
    if (has_deflated_bordered) {
        if (extra_assembly_error > 0.0 && std::isfinite(extra_assembly_error)) {
            bordered_assembly_error_ += extra_assembly_error;
        }
        bordered_deflation_ =
            std::make_shared<detail::RigidDeflationState>(deflation);
    } else {
        bordered_kernel_.resize(0, 0);
        bordered_assembly_error_ = 0.0;
    }
}

bool StableBasisND::factorizeKernelAppend(const StableBasisND& old_basis,
                                          const Eigen::MatrixXd& cross_old_new,
                                          const Eigen::MatrixXd& new_kernel,
                                          double sv_rtol, double sv_abs_tol,
                                          double sv_chop_tol)
{
    const Eigen::MatrixXd& old_bordered = old_basis.bordered_kernel_;
    const double old_asm_error = old_basis.bordered_assembly_error_;
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    g_stable_basis_factorizations.fetch_add(1, std::memory_order_relaxed);
    lapack_rrr_value_range_used_ = false;
    fast_kernel_eigensolver_used_ = false;
    condition_number_ = 0.0;
    dim_ = 0;
    M_ = 0;
    max_degree_ = 0;
    gradient_enhanced_ = true;
    affine_full_dim_ = 0;
    overall_scale_ = 1.0;
    eps_.resize(0);
    beta_.resize(0);
    delta2_.resize(0);
    midx_.resize(0, 0);
    sqrt_lam_.resize(0);
    W_.resize(0, 0);
    A_train_.resize(0, 0);
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;

    const Eigen::Index n_old = old_basis.numObs();
    const Eigen::Index n_new = new_kernel.rows();
    const Eigen::Index r_old = old_basis.rank();
    const Eigen::Index int_max =
        static_cast<Eigen::Index>(std::numeric_limits<int>::max());
    if (n_old < 0 || n_new < 0 || n_old > int_max || n_new > int_max ||
        n_new > int_max - n_old) {
        M_ = 0;
        rank_ = 0;
        Psi_.resize(0, 0);
        Sr_.resize(0);
        return false;
    }
    M_ = static_cast<int>(n_old + n_new);
    if (n_old <= 0 || n_new <= 0 || new_kernel.cols() != n_new ||
        cross_old_new.rows() != n_old || cross_old_new.cols() != n_new ||
        old_basis.leftSingularVectors().rows() != n_old ||
        old_basis.leftSingularVectors().cols() != r_old ||
        old_basis.singularValues().size() != r_old || r_old <= 0) {
        rank_ = 0;
        Psi_.resize(std::max<Eigen::Index>(0, n_old + n_new), 0);
        Sr_.resize(0);
        return false;
    }

    const Eigen::MatrixXd& U = old_basis.leftSingularVectors();
    const Eigen::VectorXd& S = old_basis.singularValues();
    const Eigen::MatrixXd C = cross_old_new;
    const Eigen::MatrixXd D = overflowSafeSymmetricPart(new_kernel);

    Eigen::MatrixXd UtC;
    if (linalg::trainingProductConfigured())
        UtC = linalg::trainingProduct(U, C, true);
    else
        UtC.noalias() = U.transpose() * C;
    const Eigen::MatrixXd residual = C - U * UtC;

    Eigen::MatrixXd Q(n_old, 0);
    if (residual.size() > 0) {
        Eigen::BDCSVD<Eigen::MatrixXd> rsvd(residual, Eigen::ComputeThinU);
        const Eigen::VectorXd& Rsv = rsvd.singularValues();
        Eigen::Index q_rank = 0;
        if (Rsv.size() > 0 && Rsv(0) > 0.0) {
            const double kernel_scale =
                std::max(C.norm(), S.array().square().matrix().norm());
            const double tol = std::numeric_limits<double>::epsilon() *
                               static_cast<double>(
                                   std::max(residual.rows(), residual.cols())) *
                               kernel_scale;
            while (q_rank < Rsv.size() && Rsv(q_rank) > tol)
                ++q_rank;
        }
        if (q_rank > 0) {
            Q = rsvd.matrixU().leftCols(q_rank);
            Q -= U * (U.transpose() * Q);
            Q = Eigen::HouseholderQR<Eigen::MatrixXd>(Q).householderQ() *
                Eigen::MatrixXd::Identity(n_old, q_rank);
        }
    }

    const Eigen::Index q = Q.cols();
    const Eigen::Index m_small = r_old + q + n_new;
    if (m_small > static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
        rank_ = 0;
        Psi_.resize(n_old + n_new, 0);
        Sr_.resize(0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        return false;
    }
    Eigen::MatrixXd projected = Eigen::MatrixXd::Zero(m_small, m_small);
    projected.topLeftCorner(r_old, r_old).diagonal() =
        S.array().square().matrix();
    projected.block(0, r_old + q, r_old, n_new) = UtC;
    projected.block(r_old + q, 0, n_new, r_old) = UtC.transpose();
    if (q > 0) {
        Eigen::MatrixXd QtC;
        if (linalg::trainingProductConfigured())
            QtC = linalg::trainingProduct(Q, C, true);
        else
            QtC.noalias() = Q.transpose() * C;
        projected.block(r_old, r_old + q, q, n_new) = QtC;
        projected.block(r_old + q, r_old, n_new, q) = QtC.transpose();
    }
    projected.bottomRightCorner(n_new, n_new) = D;
    projected = 0.5 * (projected + projected.transpose()).eval();

    Eigen::VectorXd evals_asc;
    Eigen::MatrixXd evecs_asc;
    // Same dispatch as the full-refactorize paths: distributed across ranks
    // when there is more than one, else cuSOLVER above the size floor and
    // LAPACK below it. The projected block is near-full-size on
    // flat-spectrum kernels, so this eigensolve dominates the per-append
    // cost and is the one worth spreading.
    // This block is a diagonal bordered by the appended rows, because U
    // already diagonalises the old kernel, and an arrowhead has an
    // O(k m^2) solver where this dense call is O(m^3). It is not used,
    // and the reason is the width: an acquisition appends
    // delta_images * (1 + 3 natoms) rows, so k is thirty to sixty rather
    // than one or two. gpr::linalg::arrowheadEigen absorbs one border
    // column per pass and accumulates the basis with a dense product each
    // time, which is O(k m^3) in total and loses to one dense solve as
    // soon as k passes a handful: measured at m = 800, 4.84x faster at
    // k = 1, 0.56x at k = 8, 0.09x at k = 62.
    //
    // The structure is still there to be used; successive bordering is
    // just the wrong way to use it at this width, and a block
    // divide-and-conquer that never forms the accumulated basis densely
    // is the right one.
    auto solve_local = [&]() -> bool {
        bool solved = false;
        if (fastAllEigenpairs(backend().mpi(), projected, evals_asc,
                              evecs_asc)) {
            fast_kernel_eigensolver_used_ = true;
            solved = true;
        } else {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es =
                timedSymmetricEigen(projected);
            if (es.info() == Eigen::Success) {
                evals_asc = es.eigenvalues();
                evecs_asc = es.eigenvectors();
                solved = true;
            }
        }
        if (!solved) return false;
        if (evals_asc.size() != m_small || evecs_asc.rows() != m_small ||
            evecs_asc.cols() != m_small || !evals_asc.allFinite() ||
            !evecs_asc.allFinite())
            return false;
        gpr::linalg::canonicalizeEigenpairs(evals_asc, evecs_asc);
        return evals_asc.allFinite() && evecs_asc.allFinite();
    };
    const char* append_driver = "serial_floor";
    int eigen_ok = 0;
    if (dispatchAllEigenpairs(backend(), projected, evals_asc, evecs_asc,
                              &append_driver)) {
        last_kernel_factorize_driver_ = append_driver;
        eigen_ok = 1;
    }
#ifdef GPR_LINALG_SCALAPACK
    else {
        auto& st_append = backend().distributed();
        st_append.initialize();
        if (st_append.nprocs() > 1) {
            // Ranks must enter the later GEMM with one spectrum. A per-rank
            // fallback here deadlocks or mixes columns.
            if (st_append.is_root()) eigen_ok = solve_local() ? 1 : 0;
            MPI_Bcast(&eigen_ok, 1, MPI_INT, 0, st_append.world_comm());
            if (eigen_ok != 0) {
                const Eigen::Index max_int =
                    static_cast<Eigen::Index>(std::numeric_limits<int>::max());
                if (m_small > max_int ||
                    m_small > max_int / std::max<Eigen::Index>(m_small, 1)) {
                    eigen_ok = 0;
                } else {
                    const int n_int = static_cast<int>(m_small);
                    if (!st_append.is_root()) {
                        evals_asc.resize(n_int);
                        evecs_asc.resize(n_int, n_int);
                    }
                    MPI_Bcast(evals_asc.data(), n_int, MPI_DOUBLE, 0,
                              st_append.world_comm());
                    MPI_Bcast(evecs_asc.data(), n_int * n_int, MPI_DOUBLE, 0,
                              st_append.world_comm());
                }
            }
        } else {
            eigen_ok = solve_local() ? 1 : 0;
        }
    }
#else
    else {
        eigen_ok = solve_local() ? 1 : 0;
    }
#endif
    if (eigen_ok == 0 || evals_asc.size() != m_small ||
        evecs_asc.rows() != m_small || evecs_asc.cols() != m_small ||
        !evals_asc.allFinite() || !evecs_asc.allFinite()) {
        rank_ = 0;
        Psi_.resize(n_old + n_new, 0);
        Sr_.resize(0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        return false;
    }
    Eigen::VectorXd Snew(m_small);
    Eigen::MatrixXd Z(m_small, m_small);
    for (Eigen::Index i = 0; i < m_small; ++i) {
        const Eigen::Index src = m_small - 1 - i;
        Snew(i) = std::sqrt(std::max(0.0, evals_asc(src)));
        Z.col(i) = evecs_asc.col(src);
    }

    rank_ = static_cast<int>(keptSingularRankWithChop(
        Snew, dualKernelSingularCutoff(Snew, sv_rtol, sv_abs_tol), sv_chop_tol,
        chop_sigma2_));
    recordDroppedSpectrum(Snew);
    Sr_ = Snew.head(rank_);

    Eigen::MatrixXd P = Eigen::MatrixXd::Zero(n_old + n_new, m_small);
    P.block(0, 0, n_old, r_old) = U;
    if (q > 0) P.block(0, r_old, n_old, q) = Q;
    P.block(n_old, r_old + q, n_new, n_new).setIdentity();
    // Near-full rank makes this an O(n^3) product every append. Disjoint
    // output columns distribute the work while retaining a replicated basis.
    {
        const Eigen::MatrixXd Zr = Z.leftCols(rank_);
        bool multiplied = false;
#ifdef GPR_LINALG_SCALAPACK
        auto& state = backend().distributed();
        state.initialize();
        if (!reproducibleBasis() && state.nprocs() > 1 &&
            std::min({P.rows(), P.cols(), Zr.cols()}) >=
                gpr::linalg::kMinDistributedGemmOrder) {
            multiplied = backend().distributed_gemm_nn(P, Zr, Psi_);
        }
#endif
        if (!multiplied) {
            Psi_.resize(P.rows(), Zr.cols());
            if (!linalg::tryTrainingProduct(P, Zr, Psi_)) {
                auto* gpu = availableGpuEigensolver(backend().mpi());
                if (!(gpu != nullptr && gpu->gemmNN(P, Zr, Psi_))) {
                    Psi_.noalias() = P * Zr;
                }
            }
        }
    }
    if (rank_ > 0 && old_bordered.rows() == n_old &&
        old_bordered.cols() == n_old) {
        bordered_kernel_.resize(n_old + n_new, n_old + n_new);
        bordered_kernel_.topLeftCorner(n_old, n_old) = old_bordered;
        bordered_kernel_.topRightCorner(n_old, n_new) = C;
        bordered_kernel_.bottomLeftCorner(n_new, n_old) = C.transpose();
        bordered_kernel_.bottomRightCorner(n_new, n_new) = D;
        bordered_assembly_error_ = old_asm_error;
    }
    noisy_eigvals_.resize(0);
    condition_number_ = rank_ > 0 ? 1.0 : 0.0;
    return rank_ > 0;
}

bool StableBasisND::permuteObservationRows(
    const Eigen::VectorXi& source_for_target)
{
    const Eigen::Index n = Psi_.rows();
    if (source_for_target.size() != n) return false;
    std::vector<unsigned char> seen(static_cast<std::size_t>(n), 0);
    Eigen::MatrixXd Psi_next(Psi_.rows(), Psi_.cols());
    Eigen::MatrixXd A_next;
    const bool permute_design = A_train_.rows() == n;
    if (A_train_.size() > 0 && !permute_design) return false;
    if (permute_design) A_next.resize(A_train_.rows(), A_train_.cols());

    for (Eigen::Index target = 0; target < n; ++target) {
        const Eigen::Index src = source_for_target(target);
        if (src < 0 || src >= n) return false;
        auto& visited = seen[static_cast<std::size_t>(src)];
        if (visited != 0) return false;
        visited = 1;
        Psi_next.row(target) = Psi_.row(src);
        if (permute_design) A_next.row(target) = A_train_.row(src);
    }

    Psi_ = std::move(Psi_next);
    if (permute_design) A_train_ = std::move(A_next);
    if (bordered_kernel_.rows() == n && bordered_kernel_.cols() == n) {
        Eigen::MatrixXd K_next(n, n);
        for (Eigen::Index r = 0; r < n; ++r) {
            const Eigen::Index sr = source_for_target(r);
            for (Eigen::Index c = 0; c < n; ++c) {
                K_next(r, c) = bordered_kernel_(sr, source_for_target(c));
            }
        }
        bordered_kernel_ = std::move(K_next);
    } else {
        bordered_kernel_.resize(0, 0);
        bordered_assembly_error_ = 0.0;
    }
    clearBorderedCache();
    return true;
}

Eigen::MatrixXd StableBasisND::affineSpanBasis(
    const Eigen::MatrixXd& centered_X)
{
    const Eigen::Index d = centered_X.cols();
    if (centered_X.rows() == 0 || d == 0) return Eigen::MatrixXd(d, 0);

    Eigen::BDCSVD<Eigen::MatrixXd> svd(centered_X, Eigen::ComputeThinV);
    const Eigen::VectorXd& S = svd.singularValues();
    if (S.size() == 0 || S(0) == 0.0) return Eigen::MatrixXd(d, 0);

    const double tol = std::numeric_limits<double>::epsilon() *
                       static_cast<double>(std::max(centered_X.rows(), d)) *
                       S(0);
    Eigen::Index rank = 0;
    while (rank < S.size() && S(rank) > tol)
        ++rank;
    return svd.matrixV().leftCols(rank);
}

void StableBasisND::projectToAffineSpan(const Eigen::MatrixXd& centered_X,
                                        const Eigen::MatrixXd& basis,
                                        Eigen::MatrixXd& coords,
                                        Eigen::MatrixXd& residuals)
{
    coords = centered_X * basis;
    residuals = centered_X - coords * basis.transpose();
}

void StableBasisND::eigen1d(double xk, int dim, Eigen::VectorXd& val,
                            Eigen::VectorXd& deriv) const
{
    Eigen::VectorXd second;
    eigen1dSecond(xk, dim, val, deriv, second);
}

void StableBasisND::eigen1dSecond(double xk, int dim, Eigen::VectorXd& val,
                                  Eigen::VectorXd& deriv,
                                  Eigen::VectorXd& second) const
{
    // Normalized Hermite recurrence (see StableBasis1D::eigenfunctions):
    //   psi_0 = sqrt(beta), psi_1 = sqrt(2 beta) u,
    //   psi_{n+1} = sqrt(2/(n+1)) u psi_n - sqrt(n/(n+1)) psi_{n-1},
    //   u=alpha*beta*x.
    // phi_n(x) = exp(-delta2 x^2) psi_n. The derivative uses dpsi_n/du =
    // sqrt(2n) psi_{n-1}, so phi_n'(x) = exp(-delta2 x^2)[ alpha*beta*sqrt(2n)
    // psi_{n-1} - 2 delta2 x psi_n ].
    const int P = max_degree_;
    if (P < 0) {
        val.resize(0);
        deriv.resize(0);
        second.resize(0);
        return;
    }
    const double beta = beta_(dim);
    const double delta2 = delta2_(dim);
    const double u = alpha_ * beta * xk;
    const double env = std::exp(-delta2 * xk * xk);
    val.resize(P + 1);
    deriv.resize(P + 1);
    second.resize(P + 1);
    Eigen::VectorXd psi(P + 1);
    psi(0) = std::sqrt(beta);
    if (P >= 1) psi(1) = std::sqrt(2.0) * std::sqrt(beta) * u;
    for (int n = 1; n < P; ++n)
        psi(n + 1) = std::sqrt(2.0 / (n + 1)) * u * psi(n) -
                     std::sqrt(static_cast<double>(n) / (n + 1)) * psi(n - 1);
    for (int n = 0; n <= P; ++n) {
        val(n) = env * psi(n);
        const double dpsi =
            (n > 0) ? alpha_ * beta * std::sqrt(2.0 * n) * psi(n - 1) : 0.0;
        const double ddpsi =
            (n > 1)
                ? alpha_ * alpha_ * beta * beta * 2.0 *
                      std::sqrt(static_cast<double>(n) * (n - 1)) * psi(n - 2)
                : 0.0;
        deriv(n) = env * (dpsi - 2.0 * delta2 * xk * psi(n));
        second(n) =
            env * (ddpsi - 4.0 * delta2 * xk * dpsi +
                   (4.0 * delta2 * delta2 * xk * xk - 2.0 * delta2) * psi(n));
    }
}

void StableBasisND::eigen1dEpsDerivative(double xk, int dim,
                                         Eigen::VectorXd& val,
                                         Eigen::VectorXd& dval_eps) const
{
    // phi_n and d phi_n/d eps_k via the normalized psi recurrence carried in
    // parallel with its eps-derivative; closed forms verified in
    // scripts/derive_hssvd_eps_gradient.py and StableBasis1D's finite-diff
    // test.
    const int P = max_degree_;
    if (P < 0) {
        val.resize(0);
        dval_eps.resize(0);
        return;
    }
    const double beta = beta_(dim);
    const double delta2 = delta2_(dim);
    const double eps = eps_(dim);
    const double u = alpha_ * beta * xk;
    const double env = std::exp(-delta2 * xk * xk);
    const double dbeta = 2.0 * eps / (alpha_ * alpha_ * beta * beta * beta);
    const double ddelta2 = alpha_ * alpha_ * beta * dbeta;
    const double du = alpha_ * dbeta * xk;
    const double denv = env * (-(xk * xk) * ddelta2);
    const double sb = std::sqrt(beta);
    const double dsb = dbeta / (2.0 * sb);
    val.resize(P + 1);
    dval_eps.resize(P + 1);
    Eigen::VectorXd psi(P + 1), dpsi(P + 1);
    psi(0) = sb;
    dpsi(0) = dsb;
    if (P >= 1) {
        psi(1) = std::sqrt(2.0) * sb * u;
        dpsi(1) = std::sqrt(2.0) * (dsb * u + sb * du);
    }
    for (int n = 1; n < P; ++n) {
        const double a = std::sqrt(2.0 / (n + 1));
        const double b = std::sqrt(static_cast<double>(n) / (n + 1));
        psi(n + 1) = a * u * psi(n) - b * psi(n - 1);
        dpsi(n + 1) = a * (du * psi(n) + u * dpsi(n)) - b * dpsi(n - 1);
    }
    for (int n = 0; n <= P; ++n) {
        val(n) = env * psi(n);
        dval_eps(n) = denv * psi(n) + env * dpsi(n);
    }
}

void StableBasisND::eigenTensor(const Eigen::MatrixXd& X, bool want_grad,
                                Eigen::MatrixXd& Phi,
                                std::vector<Eigen::MatrixXd>& dPhi) const
{
    const Eigen::Index m = X.rows();
    const Eigen::Index N = midx_.rows();
    // Per-(point,dim) 1D tables: V[i][k] = phi_n(x_ik), D[i][k] = phi_n'(x_ik).
    std::vector<std::vector<Eigen::VectorXd>> V(m), D(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        V[i].resize(dim_);
        D[i].resize(dim_);
        for (int k = 0; k < dim_; ++k)
            eigen1d(X(i, k), k, V[i][k], D[i][k]);
    }
    Phi.setOnes(m, N);
    for (Eigen::Index c = 0; c < N; ++c)
        for (Eigen::Index i = 0; i < m; ++i) {
            double p = 1.0;
            for (int k = 0; k < dim_; ++k)
                p *= V[i][k](midx_(c, k));
            Phi(i, c) = p;
        }
    if (!want_grad) return;
    dPhi.assign(dim_, Eigen::MatrixXd::Zero(m, N));
    for (int j = 0; j < dim_; ++j)
        for (Eigen::Index c = 0; c < N; ++c)
            for (Eigen::Index i = 0; i < m; ++i) {
                double p = 1.0;
                for (int k = 0; k < dim_; ++k)
                    p *= (k == j) ? D[i][k](midx_(c, k)) : V[i][k](midx_(c, k));
                dPhi[j](i, c) = p;
            }
}

void StableBasisND::eigenTensorEpsDerivative(const Eigen::MatrixXd& X, int j,
                                             Eigen::MatrixXd& Phi,
                                             Eigen::MatrixXd& dPhi_eps) const
{
    const Eigen::Index m = X.rows();
    const Eigen::Index N = midx_.rows();
    // Per-(point,dim) 1D tables; dim j also carries d phi_n/d eps_j.
    std::vector<std::vector<Eigen::VectorXd>> V(m);
    std::vector<Eigen::VectorXd> dVj(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        V[i].resize(dim_);
        for (int k = 0; k < dim_; ++k) {
            if (k == j) {
                eigen1dEpsDerivative(X(i, k), k, V[i][k], dVj[i]);
            } else {
                Eigen::VectorXd d;
                eigen1d(X(i, k), k, V[i][k], d);
            }
        }
    }
    Phi.setOnes(m, N);
    dPhi_eps.setZero(m, N);
    for (Eigen::Index c = 0; c < N; ++c)
        for (Eigen::Index i = 0; i < m; ++i) {
            double p = 1.0, dp = 1.0;  // product rule: dim j uses d phi/d eps_j
            for (int k = 0; k < dim_; ++k) {
                p *= V[i][k](midx_(c, k));
                dp *= (k == j) ? dVj[i](midx_(c, k)) : V[i][k](midx_(c, k));
            }
            Phi(i, c) = p;
            dPhi_eps(i, c) = dp;
        }
}

void StableBasisND::buildSqrtLamAndPrune(const Eigen::VectorXd& r,
                                         const Eigen::VectorXd& lam0,
                                         double scl, double prune_rtol)
{
    const Eigen::Index Nfull = midx_.rows();
    Eigen::VectorXd lamfull(Nfull);
    for (Eigen::Index c = 0; c < Nfull; ++c) {
        double s = 1.0;
        for (int k = 0; k < dim_; ++k)
            s *= std::sqrt(lam0(k)) * std::pow(std::sqrt(r(k)), midx_(c, k));
        lamfull(c) = scl * s;
    }
    if (prune_rtol <= 0.0 || Nfull == 0) {
        sqrt_lam_ = std::move(lamfull);
        return;
    }
    // Mercer / Karhunen-Loeve truncation: a mode whose sqrt(lambda) is below
    // prune_rtol * max sqrt(lambda) scales its design column below the SVD
    // tail, so it cannot contribute a retained singular vector. Dropping it up
    // front shrinks the eigenfunction-tensor build and the SVD without changing
    // the retained rank or singular values.
    const double thresh = prune_rtol * lamfull.maxCoeff();
    std::vector<Eigen::Index> keep;
    keep.reserve(static_cast<size_t>(Nfull));
    for (Eigen::Index c = 0; c < Nfull; ++c)
        if (lamfull(c) >= thresh) keep.push_back(c);
    const Eigen::Index Nk = static_cast<Eigen::Index>(keep.size());
    Eigen::MatrixXi midx_keep(Nk, dim_);
    Eigen::VectorXd lam_keep(Nk);
    for (Eigen::Index j = 0; j < Nk; ++j) {
        midx_keep.row(j) = midx_.row(keep[static_cast<size_t>(j)]);
        lam_keep(j) = lamfull(keep[static_cast<size_t>(j)]);
    }
    midx_ = std::move(midx_keep);
    sqrt_lam_ = std::move(lam_keep);
}

void StableBasisND::eigenTensorCols(const Eigen::MatrixXd& X, bool want_grad,
                                    Eigen::Index c0, Eigen::Index count,
                                    Eigen::MatrixXd& Phi,
                                    std::vector<Eigen::MatrixXd>& dPhi) const
{
    const Eigen::Index m = X.rows();
    // Per-(point,dim) 1D tables shared across all requested columns.
    std::vector<std::vector<Eigen::VectorXd>> V(m), D(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        V[i].resize(dim_);
        D[i].resize(dim_);
        for (int k = 0; k < dim_; ++k)
            eigen1d(X(i, k), k, V[i][k], D[i][k]);
    }
    Phi.setOnes(m, count);
    for (Eigen::Index cc = 0; cc < count; ++cc) {
        const Eigen::Index c = c0 + cc;
        for (Eigen::Index i = 0; i < m; ++i) {
            double p = 1.0;
            for (int k = 0; k < dim_; ++k)
                p *= V[i][k](midx_(c, k));
            Phi(i, cc) = p;
        }
    }
    if (!want_grad) return;
    dPhi.assign(dim_, Eigen::MatrixXd::Zero(m, count));
    for (int j = 0; j < dim_; ++j)
        for (Eigen::Index cc = 0; cc < count; ++cc) {
            const Eigen::Index c = c0 + cc;
            for (Eigen::Index i = 0; i < m; ++i) {
                double p = 1.0;
                for (int k = 0; k < dim_; ++k)
                    p *= (k == j) ? D[i][k](midx_(c, k)) : V[i][k](midx_(c, k));
                dPhi[j](i, cc) = p;
            }
        }
}

void StableBasisND::factorize(const Eigen::MatrixXd& X,
                              const Eigen::VectorXd& eps, double alpha,
                              int max_degree, bool gradient_enhanced,
                              double sv_rtol)
{
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    lapack_rrr_value_range_used_ = false;
    condition_number_ = 0.0;
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;
    if (X.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        X.cols() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        eps.size() < X.cols() || !X.allFinite() || !eps.allFinite() ||
        !std::isfinite(alpha)) {
        rank_ = 0;
        dim_ = 0;
        M_ = 0;
        max_degree_ = 0;
        affine_full_dim_ = 0;
        Psi_.resize(0, 0);
        Sr_.resize(0);
        W_.resize(0, 0);
        A_train_.resize(0, 0);
        midx_.resize(0, 0);
        sqrt_lam_.resize(0);
        beta_.resize(0);
        delta2_.resize(0);
        eps_.resize(0);
        condition_number_ = 0.0;
        return;
    }
    dim_ = static_cast<int>(X.cols());
    M_ = static_cast<int>(X.rows());
    alpha_ = alpha;
    max_degree_ = max_degree;
    gradient_enhanced_ = gradient_enhanced;
    affine_full_dim_ = 0;
    overall_scale_ = 1.0;
    eps_ = eps;
    // Per-dimension Fasshauer-McCourt constants.
    beta_.resize(dim_);
    delta2_.resize(dim_);
    Eigen::VectorXd r(dim_), lam0(dim_);
    for (int k = 0; k < dim_; ++k) {
        const double e = eps_(k);
        beta_(k) = std::pow(1.0 + std::pow(2.0 * e / alpha, 2), 0.25);
        delta2_(k) = alpha * alpha / 2.0 * (beta_(k) * beta_(k) - 1.0);
        const double denom = alpha * alpha + delta2_(k) + e * e;
        r(k) = e * e / denom;
        lam0(k) = std::sqrt(alpha * alpha / denom);
    }
    midx_ = gradedMultiIndices(dim_, max_degree);
    const Eigen::Index N = midx_.rows();
    // sqrt(lambda_alpha) = prod_k sqrt(lam0_k) * sqrt(r_k)^{alpha_k}.
    sqrt_lam_.resize(N);
    for (Eigen::Index c = 0; c < N; ++c) {
        double s = 1.0;
        for (int k = 0; k < dim_; ++k)
            s *= std::sqrt(lam0(k)) * std::pow(std::sqrt(r(k)), midx_(c, k));
        sqrt_lam_(c) = s;
    }

    // Stacked design A_full = [Phi ; dPhi rows] diag(sqrt_lam).
    Eigen::MatrixXd Phi;
    std::vector<Eigen::MatrixXd> dPhi;
    eigenTensor(X, gradient_enhanced_, Phi, dPhi);
    const Eigen::Index nobs = gradient_enhanced_
                                  ? static_cast<Eigen::Index>(M_) *
                                        (static_cast<Eigen::Index>(1) + dim_)
                                  : static_cast<Eigen::Index>(M_);
    Eigen::MatrixXd A(nobs, N);
    A.topRows(M_) = Phi;
    if (gradient_enhanced_)
        for (Eigen::Index i = 0; i < M_; ++i)
            for (int j = 0; j < dim_; ++j)
                A.row(static_cast<Eigen::Index>(M_) +
                      i * static_cast<Eigen::Index>(dim_) + j) = dPhi[j].row(i);
    A.array().rowwise() *= sqrt_lam_.transpose().array();

    // Thin SVD + Mercer-tail truncation (cf. StableBasis1D::factorize).
    if (nobs <= 0 || N <= 0 || !A.allFinite()) {
        rank_ = 0;
        Psi_.resize(std::max<Eigen::Index>(0, nobs), 0);
        Sr_.resize(0);
        W_.resize(std::max<Eigen::Index>(0, N), 0);
        A_train_.resize(0, 0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        condition_number_ = 0.0;
        return;
    }
    Eigen::BDCSVD<Eigen::MatrixXd> svd(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& S = svd.singularValues();
    if (S.size() == 0 || !S.allFinite() || !svd.matrixU().allFinite() ||
        !svd.matrixV().allFinite() ||
        S.size() > static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
        rank_ = 0;
        Psi_.resize(nobs, 0);
        Sr_.resize(0);
        W_.resize(N, 0);
        A_train_.resize(0, 0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        condition_number_ = 0.0;
        return;
    }
    const double thresh = sv_rtol * S(0);
    rank_ = 0;
    while (rank_ < S.size() && S(rank_) > thresh)
        ++rank_;
    recordDroppedSpectrum(S);
    const Eigen::MatrixXd Vr = svd.matrixV().leftCols(rank_);
    Sr_ = S.head(rank_);
    W_ = Vr.array().rowwise() / Sr_.transpose().array();
    // Psi = U[:,kept] taken DIRECTLY from the SVD: A W = A (V/S) = U exactly,
    // so svd.matrixU() avoids the A*W GEMM (~37% of the decompose, the largest
    // single cost) AND is strictly more orthonormal -- A*W divides by the
    // ~1e-13 threshold singular value, drifting Psi^T Psi from I by ~3e-6,
    // which the solveNoisy projector (1/sigma2)(y - Psi Psi^T y) then
    // amplifies. W_ is still kept for the prediction path (predictEnergy = A_E
    // W b).
    Psi_ = svd.matrixU().leftCols(rank_);
    // Thin U is orthonormal only to a few ulps. Off-diagonal gram entries,
    // divided by a small retained singular value, push an in-range
    // cancellation past the local roundoff. The nearest orthonormal factor
    // of those columns, applied to W as well, leaves the diagonal at the
    // column-norm residue and keeps A W aligned with Psi.
    if (rank_ > 0) {
        const Eigen::MatrixXd gram = Psi_.transpose() * Psi_;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> gram_solver(gram);
        if (gram_solver.info() == Eigen::Success &&
            gram_solver.eigenvalues()(0) > 0.0) {
            const Eigen::VectorXd inv_sqrt =
                gram_solver.eigenvalues().cwiseSqrt().cwiseInverse();
            const Eigen::MatrixXd polar =
                gram_solver.eigenvectors() * inv_sqrt.asDiagonal() *
                gram_solver.eigenvectors().transpose();
            Psi_ = Psi_ * polar;
            W_ = W_ * polar;
        }
    }
    A_train_ =
        A;  // retained for the noisy-GP cross-covariance k*(x*) = A(x*) A^T
    condition_number_ = rank_ > 0 ? 1.0 : 0.0;
}

void StableBasisND::factorizeGPCartesian(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& eps, double alpha,
    double overall_scale, int max_degree,
    const std::vector<Eigen::MatrixXd>& jacobians, bool component_major,
    double sv_rtol, int sketch_size, int n_power_iter, double mode_prune_rtol,
    double sv_abs_tol)
{
    validateJointJacobians(X, jacobians);
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    lapack_rrr_value_range_used_ = false;
    condition_number_ = 0.0;
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;
    if (X.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        X.cols() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        eps.size() < X.cols() || !X.allFinite() || !eps.allFinite() ||
        !std::isfinite(alpha) || !std::isfinite(overall_scale) ||
        overall_scale < 0.0) {
        rank_ = 0;
        dim_ = 0;
        M_ = 0;
        max_degree_ = 0;
        affine_full_dim_ = 0;
        overall_scale_ = 1.0;
        Psi_.resize(0, 0);
        Sr_.resize(0);
        W_.resize(0, 0);
        A_train_.resize(0, 0);
        midx_.resize(0, 0);
        sqrt_lam_.resize(0);
        beta_.resize(0);
        delta2_.resize(0);
        eps_.resize(0);
        condition_number_ = 0.0;
        return;
    }
    dim_ = static_cast<int>(X.cols());
    M_ = static_cast<int>(X.rows());
    alpha_ = alpha;
    max_degree_ = max_degree;
    gradient_enhanced_ = true;
    affine_full_dim_ = 0;
    overall_scale_ = overall_scale;
    eps_ = eps;
    beta_.resize(dim_);
    delta2_.resize(dim_);
    Eigen::VectorXd r(dim_), lam0(dim_);
    for (int k = 0; k < dim_; ++k) {
        const double e = eps_(k);
        beta_(k) = std::pow(1.0 + std::pow(2.0 * e / alpha, 2), 0.25);
        delta2_(k) = alpha * alpha / 2.0 * (beta_(k) * beta_(k) - 1.0);
        const double denom = alpha * alpha + delta2_(k) + e * e;
        r(k) = e * e / denom;
        lam0(k) = std::sqrt(alpha * alpha / denom);
    }
    midx_ = gradedMultiIndices(dim_, max_degree);
    // sqrt(lambda_alpha), with the overall kernel scale magnSigma2 folded in:
    // K = A A^T scales by overall_scale when sqrt_lam *= sqrt(overall_scale).
    const double scl = std::sqrt(overall_scale);
    buildSqrtLamAndPrune(r, lam0, scl, mode_prune_rtol);
    const Eigen::Index N = midx_.rows();

    // Eigenfunctions Phi (M x N) and descriptor gradients dPhi[k] (M x N).
    Eigen::MatrixXd Phi;
    std::vector<Eigen::MatrixXd> dPhi;
    eigenTensor(X, /*want_grad=*/true, Phi, dPhi);

    Eigen::Index ngrad = 0;
    for (const auto& J: jacobians)
        ngrad += J.cols();
    const Eigen::Index nobs = static_cast<Eigen::Index>(M_) + ngrad;
    Eigen::MatrixXd A(nobs, N);
    A.topRows(M_) = Phi;  // energy rows (sqrt_lam applied below)
    // Cartesian-force rows: contract the descriptor-gradient features with the
    // descriptor Jacobian column. config i, component c ->
    //   row = sum_k dPhi[k](i,:) * J_i(k,c).
    // component_major: rows ordered [comp 0 across configs, comp 1 across
    // configs, ...] to match the GP's G-column-major target; else config-major.
    // Cartesian-force row (config i, component c): contract the descriptor-
    // gradient features with the descriptor Jacobian column. The per-(i,c) AXPY
    // here beats a per-config GEMM because the contraction dim (dim_, ~3) is
    // too small for BLAS GEMM to amortize its overhead + the dPhi gather
    // (cachegrind: GEMM 330M vs AXPY 326M/solve, measured at 47c88ac7).
    auto force_row = [&](int i, Eigen::Index c) {
        Eigen::RowVectorXd g = Eigen::RowVectorXd::Zero(N);
        for (int k = 0; k < dim_; ++k)
            g += jacobians[i](k, c) * dPhi[k].row(i);
        return g;
    };
    Eigen::Index row = M_;
    if (component_major) {
        const Eigen::Index C = jacobians.empty() ? 0 : jacobians[0].cols();
        for (Eigen::Index c = 0; c < C; ++c)
            for (int i = 0; i < M_; ++i)
                A.row(row++) = force_row(i, c);
    } else {
        for (int i = 0; i < M_; ++i)
            for (Eigen::Index c = 0; c < jacobians[i].cols(); ++c)
                A.row(row++) = force_row(i, c);
    }
    A.array().rowwise() *= sqrt_lam_.transpose().array();

    if (nobs <= 0 || N <= 0 || !A.allFinite()) {
        rank_ = 0;
        Psi_.resize(std::max<Eigen::Index>(0, nobs), 0);
        Sr_.resize(0);
        W_.resize(std::max<Eigen::Index>(0, N), 0);
        A_train_.resize(0, 0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        condition_number_ = 0.0;
        return;
    }

    if (sketch_size > 0 && sketch_size < nobs) {
        factorizeFromDesignRandomized(A, sketch_size, n_power_iter, sv_rtol,
                                      sv_abs_tol);
        return;
    }

    Eigen::BDCSVD<Eigen::MatrixXd> svd(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& S = svd.singularValues();
    const Eigen::Index kept =
        keptSingularRank(S, singularCutoff(S, sv_rtol, sv_abs_tol));
    if (S.size() == 0 || !S.allFinite() || !svd.matrixU().allFinite() ||
        !svd.matrixV().allFinite() ||
        kept > static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
        rank_ = 0;
        Psi_.resize(nobs, 0);
        Sr_.resize(0);
        W_.resize(N, 0);
        A_train_.resize(0, 0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        condition_number_ = 0.0;
        return;
    }
    rank_ = static_cast<int>(kept);
    recordDroppedSpectrum(S);
    const Eigen::MatrixXd Vr = svd.matrixV().leftCols(rank_);
    Sr_ = S.head(rank_);
    W_ = Vr.array().rowwise() / Sr_.transpose().array();
    // Psi = U[:,kept] taken DIRECTLY from the SVD: A W = A (V/S) = U exactly,
    // so svd.matrixU() avoids the A*W GEMM (~37% of the decompose, the largest
    // single cost) AND is strictly more orthonormal -- A*W divides by the
    // ~1e-13 threshold singular value, drifting Psi^T Psi from I by ~3e-6,
    // which the solveNoisy projector (1/sigma2)(y - Psi Psi^T y) then
    // amplifies. W_ is still kept for the prediction path (predictEnergy = A_E
    // W b).
    Psi_ = svd.matrixU().leftCols(rank_);
    A_train_ = A;
    condition_number_ = rank_ > 0 ? 1.0 : 0.0;
}

void StableBasisND::factorizeGPCartesianAffine(
    const Eigen::MatrixXd& U, const Eigen::VectorXd& eps, double alpha,
    double overall_scale, int max_degree,
    const std::vector<Eigen::MatrixXd>& jac_tangent,
    const std::vector<Eigen::MatrixXd>& jac_normal, bool component_major,
    double sv_rtol, int sketch_size, int n_power_iter, double mode_prune_rtol,
    double sv_abs_tol)
{
    validateJointAffineJacobians(U, jac_tangent, jac_normal);
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    lapack_rrr_value_range_used_ = false;
    condition_number_ = 0.0;
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;
    if (U.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        U.cols() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        eps.size() < U.cols() || !U.allFinite() || !eps.allFinite() ||
        !std::isfinite(alpha) || !std::isfinite(overall_scale) ||
        overall_scale < 0.0) {
        rank_ = 0;
        dim_ = 0;
        M_ = 0;
        max_degree_ = 0;
        affine_full_dim_ = 0;
        overall_scale_ = 1.0;
        Psi_.resize(0, 0);
        Sr_.resize(0);
        W_.resize(0, 0);
        A_train_.resize(0, 0);
        midx_.resize(0, 0);
        sqrt_lam_.resize(0);
        beta_.resize(0);
        delta2_.resize(0);
        eps_.resize(0);
        condition_number_ = 0.0;
        return;
    }
    dim_ = static_cast<int>(U.cols());
    M_ = static_cast<int>(U.rows());
    alpha_ = alpha;
    max_degree_ = max_degree;
    gradient_enhanced_ = true;
    affine_full_dim_ = jac_normal.empty() ? 0 : jac_normal[0].rows();
    overall_scale_ = overall_scale;
    eps_ = eps;
    beta_.resize(dim_);
    delta2_.resize(dim_);
    Eigen::VectorXd r(dim_), lam0(dim_);
    for (int k = 0; k < dim_; ++k) {
        const double e = eps_(k);
        beta_(k) = std::pow(1.0 + std::pow(2.0 * e / alpha, 2), 0.25);
        delta2_(k) = alpha * alpha / 2.0 * (beta_(k) * beta_(k) - 1.0);
        const double denom = alpha * alpha + delta2_(k) + e * e;
        r(k) = e * e / denom;
        lam0(k) = std::sqrt(alpha * alpha / denom);
    }
    midx_ = gradedMultiIndices(dim_, max_degree);
    const double scl = std::sqrt(overall_scale);
    buildSqrtLamAndPrune(r, lam0, scl, mode_prune_rtol);
    const Eigen::Index N = midx_.rows();
    const Eigen::Index ncols = N * (1 + affine_full_dim_);

    Eigen::MatrixXd Phi;
    std::vector<Eigen::MatrixXd> dPhi;
    eigenTensor(U, /*want_grad=*/true, Phi, dPhi);
    Eigen::MatrixXd Phi_s =
        Phi.array().rowwise() * sqrt_lam_.transpose().array();
    std::vector<Eigen::MatrixXd> dPhi_s(dim_);
    for (int k = 0; k < dim_; ++k)
        dPhi_s[k] = dPhi[k].array().rowwise() * sqrt_lam_.transpose().array();

    Eigen::Index ngrad = 0;
    for (const auto& J: jac_tangent)
        ngrad += J.cols();
    const Eigen::Index nobs = static_cast<Eigen::Index>(M_) + ngrad;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(nobs, ncols);
    A.block(0, 0, M_, N) = Phi_s;

    const double sqrt2 = std::sqrt(2.0);
    auto fill_force_row = [&](Eigen::Index row, int i, Eigen::Index comp) {
        Eigen::RowVectorXd tangent = Eigen::RowVectorXd::Zero(N);
        for (int k = 0; k < dim_; ++k)
            tangent += jac_tangent[i](k, comp) * dPhi_s[k].row(i);
        A.block(row, 0, 1, N) = tangent;
        for (Eigen::Index p = 0; p < affine_full_dim_; ++p) {
            A.block(row, (p + 1) * N, 1, N) =
                sqrt2 * jac_normal[i](p, comp) * Phi_s.row(i);
        }
    };

    Eigen::Index row = M_;
    if (component_major) {
        const Eigen::Index C = jac_tangent.empty() ? 0 : jac_tangent[0].cols();
        for (Eigen::Index comp = 0; comp < C; ++comp)
            for (int i = 0; i < M_; ++i)
                fill_force_row(row++, i, comp);
    } else {
        for (int i = 0; i < M_; ++i)
            for (Eigen::Index comp = 0; comp < jac_tangent[i].cols(); ++comp)
                fill_force_row(row++, i, comp);
    }

    if (nobs <= 0 || N <= 0 || !A.allFinite()) {
        rank_ = 0;
        Psi_.resize(std::max<Eigen::Index>(0, nobs), 0);
        Sr_.resize(0);
        W_.resize(std::max<Eigen::Index>(0, N), 0);
        A_train_.resize(0, 0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        condition_number_ = 0.0;
        return;
    }

    if (sketch_size > 0 && sketch_size < nobs) {
        factorizeFromDesignRandomized(A, sketch_size, n_power_iter, sv_rtol,
                                      sv_abs_tol);
        return;
    }

    Eigen::BDCSVD<Eigen::MatrixXd> svd(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& S = svd.singularValues();
    const Eigen::Index kept =
        keptSingularRank(S, singularCutoff(S, sv_rtol, sv_abs_tol));
    if (S.size() == 0 || !S.allFinite() || !svd.matrixU().allFinite() ||
        !svd.matrixV().allFinite() ||
        kept > static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
        rank_ = 0;
        Psi_.resize(nobs, 0);
        Sr_.resize(0);
        W_.resize(N, 0);
        A_train_.resize(0, 0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        condition_number_ = 0.0;
        return;
    }
    rank_ = static_cast<int>(kept);
    recordDroppedSpectrum(S);
    const Eigen::MatrixXd Vr = svd.matrixV().leftCols(rank_);
    Sr_ = S.head(rank_);
    W_ = Vr.array().rowwise() / Sr_.transpose().array();
    Psi_ = svd.matrixU().leftCols(rank_);
    A_train_ = A;
    condition_number_ = rank_ > 0 ? 1.0 : 0.0;
}

#ifdef GPR_LINALG_SCALAPACK
bool StableBasisND::factorizeGPCartesianDistributed(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& eps, double alpha,
    double overall_scale, int max_degree,
    const std::vector<Eigen::MatrixXd>& jacobians, bool component_major,
    double sv_rtol, double mode_prune_rtol)
{
    validateJointJacobians(X, jacobians);
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    lapack_rrr_value_range_used_ = false;
    condition_number_ = 0.0;
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;
    affine_full_dim_ = 0;
    overall_scale_ = overall_scale;
    auto abandon = [&]() {
        rank_ = 0;
        dim_ = 0;
        M_ = 0;
        max_degree_ = 0;
        affine_full_dim_ = 0;
        overall_scale_ = 1.0;
        Psi_.resize(0, 0);
        Sr_.resize(0);
        W_.resize(0, 0);
        A_train_.resize(0, 0);
        midx_.resize(0, 0);
        sqrt_lam_.resize(0);
        beta_.resize(0);
        delta2_.resize(0);
        eps_.resize(0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        condition_number_ = 0.0;
        return false;
    };
    if (X.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        X.cols() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        eps.size() < X.cols() || !X.allFinite() || !eps.allFinite() ||
        !std::isfinite(alpha) || !std::isfinite(overall_scale) ||
        overall_scale < 0.0) {
        return abandon();
    }
    for (const auto& J: jacobians) {
        if (!J.allFinite()) return abandon();
    }
    // Mercer/eigen setup is identical to factorizeGPCartesian (cheap, O(N));
    // every rank computes it so midx_/sqrt_lam_ are replicated for prediction.
    dim_ = static_cast<int>(X.cols());
    M_ = static_cast<int>(X.rows());
    alpha_ = alpha;
    max_degree_ = max_degree;
    gradient_enhanced_ = true;
    eps_ = eps;
    beta_.resize(dim_);
    delta2_.resize(dim_);
    Eigen::VectorXd r(dim_), lam0(dim_);
    for (int k = 0; k < dim_; ++k) {
        const double e = eps_(k);
        beta_(k) = std::pow(1.0 + std::pow(2.0 * e / alpha, 2), 0.25);
        delta2_(k) = alpha * alpha / 2.0 * (beta_(k) * beta_(k) - 1.0);
        const double denom = alpha * alpha + delta2_(k) + e * e;
        r(k) = e * e / denom;
        lam0(k) = std::sqrt(alpha * alpha / denom);
    }
    midx_ = gradedMultiIndices(dim_, max_degree);
    const double scl = std::sqrt(overall_scale);
    buildSqrtLamAndPrune(r, lam0, scl, mode_prune_rtol);
    const Eigen::Index N = midx_.rows();

    // This rank owns a contiguous block [c0, c0+count) of the N mode columns.
    auto& st = backend().distributed();
    st.initialize();
    {
        const Eigen::Index max_int =
            static_cast<Eigen::Index>(std::numeric_limits<int>::max());
        const Eigen::Index nprocs = std::max(1, st.nprocs());
        const Eigen::Index slack = std::max<Eigen::Index>(63, nprocs - 1);
        // col_block_nb adds (nprocs-1) and TSQR adds 63 before dividing.
        if (st.nprocs() <= 0 || N < 0 || N > max_int - slack) return abandon();
    }
    int c0i = 0, cnt = 0;
    st.col_block_range(static_cast<int>(N), c0i, cnt);
    const Eigen::Index c0 = c0i;
    const Eigen::Index count = cnt;

    // Build ONLY the local eigenfunction columns (the per-rank design work).
    Eigen::MatrixXd Phi;
    std::vector<Eigen::MatrixXd> dPhi;
    eigenTensorCols(X, /*want_grad=*/true, c0, count, Phi, dPhi);

    Eigen::Index ngrad = 0;
    for (const auto& J: jacobians)
        ngrad += J.cols();
    const Eigen::Index nobs = static_cast<Eigen::Index>(M_) + ngrad;
    Eigen::MatrixXd Aloc(nobs, count);
    if (count > 0) {
        Aloc.topRows(M_) = Phi;  // energy rows (sqrt_lam applied below)
        // Cartesian-force row (config i, component c): contract local
        // descriptor-gradient columns with the descriptor Jacobian column.
        auto force_row = [&](int i, Eigen::Index comp) {
            Eigen::RowVectorXd g = Eigen::RowVectorXd::Zero(count);
            for (int k = 0; k < dim_; ++k)
                g += jacobians[i](k, comp) * dPhi[k].row(i);
            return g;
        };
        Eigen::Index row = M_;
        if (component_major) {
            const Eigen::Index C = jacobians.empty() ? 0 : jacobians[0].cols();
            for (Eigen::Index comp = 0; comp < C; ++comp)
                for (int i = 0; i < M_; ++i)
                    Aloc.row(row++) = force_row(i, comp);
        } else {
            for (int i = 0; i < M_; ++i)
                for (Eigen::Index comp = 0; comp < jacobians[i].cols(); ++comp)
                    Aloc.row(row++) = force_row(i, comp);
        }
        Aloc.array().rowwise() *=
            sqrt_lam_.segment(c0, count).transpose().array();
    }

    // Thin SVD of the mode-distributed design via TSQR (#90): local QR of each
    // rank's A_local^T block, gather/refactor the tiny R, dense SVD of R, then
    // V = A^T U S^{-1}. Pure MPI + Eigen -- no pdgesvd, no Gram, conditioning
    // preserved. U/S/V are gathered to replicated (nobs x k, k, N x k).
    Eigen::MatrixXd U, V;
    Eigen::VectorXd S;
    {
        const Eigen::Index max_int =
            static_cast<Eigen::Index>(std::numeric_limits<int>::max());
        if (nobs < 0 || nobs > max_int) return abandon();
        int local_finite = Aloc.allFinite() ? 1 : 0;
        if (st.nprocs() > 1) {
            MPI_Allreduce(MPI_IN_PLACE, &local_finite, 1, MPI_INT, MPI_MIN,
                          st.world_comm());
        }
        if (local_finite == 0) return abandon();
        if (!backend().distributed_thin_svd_tsqr(Aloc, static_cast<int>(nobs),
                                                 static_cast<int>(N), U, S, V))
            return abandon();
        if (S.size() != U.cols() || S.size() != V.cols() || U.rows() != nobs ||
            V.rows() != N || !S.allFinite() || !U.allFinite() ||
            !V.allFinite() || S.size() > max_int) {
            return abandon();
        }
    }
    if (S.size() == 0) {
        rank_ = 0;
        Psi_.resize(nobs, 0);
        Sr_.resize(0);
        W_.resize(N, 0);
        A_train_.resize(0, 0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        condition_number_ = 0.0;
        return true;
    }
    const double thresh = sv_rtol * S(0);
    rank_ = 0;
    while (rank_ < S.size() && S(rank_) > thresh)
        ++rank_;
    recordDroppedSpectrum(S);
    const Eigen::MatrixXd Vr = V.leftCols(rank_);  // N x rank
    Sr_ = S.head(rank_);
    W_ = Vr.array().rowwise() / Sr_.transpose().array();
    Psi_ = U.leftCols(rank_);  // nobs x rank (= the kept left singular vectors)
    // The production reduced-coefficient predict path uses A_E*W_*p only; the
    // full nobs x N design is never assembled on one rank, so A_train_ (the
    // explicit alpha-K cross-covariance and reconstructKernel) stays empty.
    A_train_.resize(0, 0);
    condition_number_ = rank_ > 0 ? 1.0 : 0.0;
    return true;
}
#endif  // GPR_LINALG_SCALAPACK

// Randomized range finder (HMT, SIAM Review 2011, Alg 4.4 subspace iteration +
// 5.1). Recovers the same top-rank left singular vectors Psi = U[:,kept],
// singular values Sr, and W = V/Sr as the dense BDCSVD -- to the truncation
// tolerance -- but via sketched GEMMs, never the Gram A A^T (so cond(Psi) stays
// O(1)). The two GEMMs A*Omega (nobs x l) and Q^T A (l x N) are the surface the
// ScaLAPACK path distributes block-cyclically over the N modes; the QR is the
// TSQR target. A fixed-seed PRNG keeps the factorization deterministic.
void StableBasisND::factorizeFromDesignRandomized(const Eigen::MatrixXd& A,
                                                  int sketch, int n_power,
                                                  double sv_rtol,
                                                  double sv_abs_tol)
{
    bordered_kernel_.resize(0, 0);
    bordered_assembly_error_ = 0.0;
    clearBorderedCache();
    condition_number_ = 0.0;
    noisy_eigvals_.resize(0);
    dropped_s2_max_ = 0.0;
    const Eigen::Index nobs = A.rows();
    const Eigen::Index N = A.cols();
    std::mt19937_64 gen(0xC0FFEEULL);  // fixed seed -> reproducible
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::Index l = std::min<Eigen::Index>(sketch, nobs);
    if (l <= 0 || N <= 0 || nobs <= 0 || !A.allFinite()) {
        rank_ = 0;
        Psi_.resize(std::max<Eigen::Index>(0, nobs), 0);
        Sr_.resize(0);
        W_.resize(std::max<Eigen::Index>(0, N), 0);
        A_train_.resize(0, 0);
        dropped_s2_max_ = 0.0;
        noisy_eigvals_.resize(0);
        condition_number_ = 0.0;
        return;
    }

    for (;;) {
        Eigen::MatrixXd Omega(N, l);
        for (Eigen::Index j = 0; j < l; ++j)
            for (Eigen::Index i = 0; i < N; ++i)
                Omega(i, j) = nd(gen);

        // Y = A Omega, then n_power subspace iterations Y <- A (A^T Y) with a
        // QR reorthonormalization each half-step to fight round-off (HMT 4.4).
        Eigen::MatrixXd Y = A * Omega;  // nobs x l
        for (int p = 0; p < n_power; ++p) {
            const Eigen::MatrixXd Q1 =
                Eigen::HouseholderQR<Eigen::MatrixXd>(Y).householderQ() *
                Eigen::MatrixXd::Identity(nobs, l);
            const Eigen::MatrixXd Z = A.transpose() * Q1;  // N x l
            const Eigen::MatrixXd Q2 =
                Eigen::HouseholderQR<Eigen::MatrixXd>(Z).householderQ() *
                Eigen::MatrixXd::Identity(N, l);
            Y = A * Q2;  // nobs x l
        }
        const Eigen::MatrixXd Q =
            Eigen::HouseholderQR<Eigen::MatrixXd>(Y).householderQ() *
            Eigen::MatrixXd::Identity(nobs, l);  // nobs x l, orthonormal

        const Eigen::MatrixXd B = Q.transpose() * A;  // l x N
        Eigen::BDCSVD<Eigen::MatrixXd> svdB(
            B, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd& S = svdB.singularValues();
        const double thresh = singularCutoff(S, sv_rtol, sv_abs_tol);
        const Eigen::Index rk = keptSingularRank(S, thresh);
        if (S.size() == 0 || !S.allFinite() || !svdB.matrixU().allFinite() ||
            !svdB.matrixV().allFinite() ||
            rk > static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
            rank_ = 0;
            Psi_.resize(nobs, 0);
            Sr_.resize(0);
            W_.resize(N, 0);
            A_train_.resize(0, 0);
            dropped_s2_max_ = 0.0;
            noisy_eigvals_.resize(0);
            condition_number_ = 0.0;
            return;
        }

        // If the kept rank saturates the sketch (and room remains), the range
        // dimension was too small to capture the spectrum down to the
        // threshold -- grow it and retry (bounded by nobs, the exact rank cap).
        if (rk == l && l < nobs) {
            l = std::min<Eigen::Index>(2 * l, nobs);
            continue;
        }

        rank_ = static_cast<int>(rk);

        recordDroppedSpectrum(S);
        // A = Q B = Q (U_b S V_b^T) = (Q U_b) S V_b^T, so U = Q U_b, V = V_b.
        Psi_ = Q * svdB.matrixU().leftCols(rk);  // nobs x rank
        Sr_ = S.head(rk);
        const Eigen::MatrixXd Vr = svdB.matrixV().leftCols(rk);  // N x rank
        W_ = Vr.array().rowwise() / Sr_.transpose().array();
        A_train_ = A;
        condition_number_ = rank_ > 0 ? 1.0 : 0.0;
        return;
    }
}

void StableBasisND::designAt(const Eigen::MatrixXd& Xstar, Eigen::MatrixXd& A_E,
                             std::vector<Eigen::MatrixXd>& A_g) const
{
    Eigen::MatrixXd Phi;
    std::vector<Eigen::MatrixXd> dPhi;
    eigenTensor(Xstar, true, Phi, dPhi);
    A_E = Phi.array().rowwise() * sqrt_lam_.transpose().array();
    A_g.resize(dim_);
    for (int j = 0; j < dim_; ++j)
        A_g[j] = dPhi[j].array().rowwise() * sqrt_lam_.transpose().array();
}

void StableBasisND::designAtAffineEnergy(const Eigen::MatrixXd& Ustar,
                                         const Eigen::MatrixXd& residuals,
                                         Eigen::MatrixXd& A_E,
                                         AffineVariancePrior* prior) const
{
    Eigen::MatrixXd Phi;
    std::vector<Eigen::MatrixXd> dPhi;
    eigenTensor(Ustar, false, Phi, dPhi);
    const Eigen::Index m = Ustar.rows();
    const Eigen::Index N = midx_.rows();
    Eigen::MatrixXd Phi_s =
        Phi.array().rowwise() * sqrt_lam_.transpose().array();
    if (prior) {
        // The residual kernel is one on the diagonal. The prior diagonal
        // therefore equals the span feature norm in the working type.
        prior->stable = linalg::stablePosteriorVarianceEnabled();
        prior->diagonal.resize(m);
        using Work = gpr::extended::WorkingReal;
        if (prior->stable) {
            for (Eigen::Index i = 0; i < m; ++i)
                prior->diagonal(i) = Phi_s.row(i).cast<Work>().squaredNorm();
        } else {
            for (Eigen::Index i = 0; i < m; ++i)
                prior->diagonal(i) =
                    static_cast<Work>(Phi_s.row(i).squaredNorm());
        }
    }
    A_E = Eigen::MatrixXd::Zero(m, N * (1 + affine_full_dim_));
    const double sqrt2 = std::sqrt(2.0);
    for (Eigen::Index i = 0; i < m; ++i) {
        const double scale = std::exp(-residuals.row(i).squaredNorm());
        A_E.block(i, 0, 1, N) = scale * Phi_s.row(i);
        for (Eigen::Index p = 0; p < affine_full_dim_; ++p) {
            A_E.block(i, (p + 1) * N, 1, N) =
                scale * sqrt2 * residuals(i, p) * Phi_s.row(i);
        }
    }
}

Eigen::VectorXd StableBasisND::solve(const Eigen::VectorXd& y) const
{
    return Psi_.colPivHouseholderQr().solve(y);
}

Eigen::VectorXd StableBasisND::predictEnergy(const Eigen::MatrixXd& Xstar,
                                             const Eigen::VectorXd& b) const
{
    Eigen::MatrixXd A_E;
    std::vector<Eigen::MatrixXd> A_g;
    designAt(Xstar, A_E, A_g);
    return (A_E * W_) * b;
}

Eigen::MatrixXd StableBasisND::predictGradient(const Eigen::MatrixXd& Xstar,
                                               const Eigen::VectorXd& b) const
{
    Eigen::MatrixXd A_E;
    std::vector<Eigen::MatrixXd> A_g;
    designAt(Xstar, A_E, A_g);
    Eigen::MatrixXd G(Xstar.rows(), dim_);
    for (int j = 0; j < dim_; ++j)
        G.col(j) = (A_g[j] * W_) * b;
    return G;
}

Eigen::VectorXd StableBasisND::predictEnergyAffine(
    const Eigen::MatrixXd& Ustar, const Eigen::MatrixXd& residuals,
    const Eigen::VectorXd& b) const
{
    Eigen::MatrixXd A_E;
    designAtAffineEnergy(Ustar, residuals, A_E);
    return (A_E * W_) * b;
}

Eigen::VectorXd StableBasisND::energyAffineDesignRow(
    const Eigen::MatrixXd& Ustar, const Eigen::MatrixXd& residuals) const
{
    Eigen::MatrixXd A_E;
    designAtAffineEnergy(Ustar, residuals, A_E);
    if (A_E.rows() < 1) return {};
    return (A_E * W_).row(0).transpose();
}

Eigen::MatrixXd StableBasisND::predictGradientAffine(
    const Eigen::MatrixXd& Ustar, const Eigen::MatrixXd& residuals,
    const Eigen::MatrixXd& basis, const Eigen::VectorXd& b) const
{
    Eigen::MatrixXd Phi;
    std::vector<Eigen::MatrixXd> dPhi;
    eigenTensor(Ustar, true, Phi, dPhi);
    const Eigen::Index m = Ustar.rows();
    const Eigen::Index N = midx_.rows();
    Eigen::MatrixXd Phi_s =
        Phi.array().rowwise() * sqrt_lam_.transpose().array();
    std::vector<Eigen::MatrixXd> dPhi_s(dim_);
    for (int k = 0; k < dim_; ++k)
        dPhi_s[k] = dPhi[k].array().rowwise() * sqrt_lam_.transpose().array();

    const Eigen::VectorXd coeff = W_ * b;
    const Eigen::VectorXd base_coeff = coeff.head(N);
    const double sqrt2 = std::sqrt(2.0);
    const Eigen::MatrixXd projector =
        Eigen::MatrixXd::Identity(affine_full_dim_, affine_full_dim_) -
        basis * basis.transpose();
    Eigen::MatrixXd G(m, affine_full_dim_);

    for (Eigen::Index i = 0; i < m; ++i) {
        const Eigen::RowVectorXd ri = residuals.row(i);
        const double scale = std::exp(-ri.squaredNorm());
        const double base_value = Phi_s.row(i).dot(base_coeff);
        Eigen::VectorXd normal_values(affine_full_dim_);
        for (Eigen::Index p = 0; p < affine_full_dim_; ++p) {
            normal_values(p) = Phi_s.row(i).dot(coeff.segment((p + 1) * N, N));
        }
        const double normal_dot = ri.dot(normal_values);

        Eigen::RowVectorXd gu = Eigen::RowVectorXd::Zero(dim_);
        for (int k = 0; k < dim_; ++k) {
            double val = dPhi_s[k].row(i).dot(base_coeff);
            for (Eigen::Index p = 0; p < affine_full_dim_; ++p)
                val += sqrt2 * ri(p) *
                       dPhi_s[k].row(i).dot(coeff.segment((p + 1) * N, N));
            gu(k) = scale * val;
        }

        Eigen::RowVectorXd gr(affine_full_dim_);
        for (Eigen::Index p = 0; p < affine_full_dim_; ++p) {
            gr(p) =
                scale * (-2.0 * ri(p) * base_value +
                         sqrt2 * (normal_values(p) - 2.0 * ri(p) * normal_dot));
        }
        G.row(i) = gu * basis.transpose() + gr * projector;
    }
    return G;
}

Eigen::MatrixXd StableBasisND::predictGradientHessianVectorAffine(
    const Eigen::MatrixXd& Ustar, const Eigen::MatrixXd& residuals,
    const Eigen::MatrixXd& basis, const Eigen::MatrixXd& tangent_directions,
    const Eigen::MatrixXd& residual_directions, const Eigen::VectorXd& b) const
{
    const Eigen::Index m = Ustar.rows();
    const Eigen::Index N = midx_.rows();

    std::vector<std::vector<Eigen::VectorXd>> V(m), D(m), DD(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        V[i].resize(dim_);
        D[i].resize(dim_);
        DD[i].resize(dim_);
        for (int k = 0; k < dim_; ++k)
            eigen1dSecond(Ustar(i, k), k, V[i][k], D[i][k], DD[i][k]);
    }

    Eigen::MatrixXd Phi(m, N);
    std::vector<Eigen::MatrixXd> dPhi(dim_, Eigen::MatrixXd::Zero(m, N));
    std::vector<Eigen::MatrixXd> d2PhiDirection(dim_,
                                                Eigen::MatrixXd::Zero(m, N));

    for (Eigen::Index c = 0; c < N; ++c) {
        for (Eigen::Index i = 0; i < m; ++i) {
            double p = 1.0;
            for (int k = 0; k < dim_; ++k)
                p *= V[i][k](midx_(c, k));
            Phi(i, c) = p;

            for (int j = 0; j < dim_; ++j) {
                double gp = 1.0;
                for (int k = 0; k < dim_; ++k)
                    gp *=
                        (k == j) ? D[i][k](midx_(c, k)) : V[i][k](midx_(c, k));
                dPhi[j](i, c) = gp;

                double hp = 0.0;
                for (int l = 0; l < dim_; ++l) {
                    double term = tangent_directions(i, l);
                    for (int k = 0; k < dim_; ++k) {
                        if (k == j && k == l)
                            term *= DD[i][k](midx_(c, k));
                        else if (k == j || k == l)
                            term *= D[i][k](midx_(c, k));
                        else
                            term *= V[i][k](midx_(c, k));
                    }
                    hp += term;
                }
                d2PhiDirection[j](i, c) = hp;
            }
        }
    }

    const Eigen::MatrixXd Phi_s =
        Phi.array().rowwise() * sqrt_lam_.transpose().array();
    std::vector<Eigen::MatrixXd> dPhi_s(dim_), d2PhiDirection_s(dim_);
    for (int k = 0; k < dim_; ++k) {
        dPhi_s[k] = dPhi[k].array().rowwise() * sqrt_lam_.transpose().array();
        d2PhiDirection_s[k] =
            d2PhiDirection[k].array().rowwise() * sqrt_lam_.transpose().array();
    }

    const Eigen::VectorXd coeff = W_ * b;
    const Eigen::VectorXd base_coeff = coeff.head(N);
    const double sqrt2 = std::sqrt(2.0);
    const Eigen::MatrixXd projector =
        Eigen::MatrixXd::Identity(affine_full_dim_, affine_full_dim_) -
        basis * basis.transpose();
    Eigen::MatrixXd HV(m, affine_full_dim_);

    for (Eigen::Index i = 0; i < m; ++i) {
        const Eigen::RowVectorXd ri = residuals.row(i);
        const Eigen::RowVectorXd dri = residual_directions.row(i);
        const double scale = std::exp(-ri.squaredNorm());
        const double dscale = -2.0 * scale * ri.dot(dri);

        const double base_value = Phi_s.row(i).dot(base_coeff);
        Eigen::RowVectorXd base_grad = Eigen::RowVectorXd::Zero(dim_);
        Eigen::RowVectorXd base_hv = Eigen::RowVectorXd::Zero(dim_);
        for (int k = 0; k < dim_; ++k) {
            base_grad(k) = dPhi_s[k].row(i).dot(base_coeff);
            base_hv(k) = d2PhiDirection_s[k].row(i).dot(base_coeff);
        }
        const double dbase_value = base_grad.dot(tangent_directions.row(i));

        Eigen::VectorXd normal_values(affine_full_dim_);
        Eigen::VectorXd dnormal_values(affine_full_dim_);
        Eigen::MatrixXd normal_grad =
            Eigen::MatrixXd::Zero(affine_full_dim_, dim_);
        Eigen::MatrixXd normal_hv =
            Eigen::MatrixXd::Zero(affine_full_dim_, dim_);
        for (Eigen::Index p = 0; p < affine_full_dim_; ++p) {
            const Eigen::VectorXd normal_coeff = coeff.segment((p + 1) * N, N);
            normal_values(p) = Phi_s.row(i).dot(normal_coeff);
            for (int k = 0; k < dim_; ++k) {
                normal_grad(p, k) = dPhi_s[k].row(i).dot(normal_coeff);
                normal_hv(p, k) = d2PhiDirection_s[k].row(i).dot(normal_coeff);
            }
            dnormal_values(p) =
                normal_grad.row(p).dot(tangent_directions.row(i));
        }

        Eigen::RowVectorXd gu_arg = base_grad;
        Eigen::RowVectorXd dgu_arg = base_hv;
        for (Eigen::Index p = 0; p < affine_full_dim_; ++p) {
            gu_arg += sqrt2 * ri(p) * normal_grad.row(p);
            dgu_arg += sqrt2 *
                       (dri(p) * normal_grad.row(p) + ri(p) * normal_hv.row(p));
        }
        const Eigen::RowVectorXd dgu = dscale * gu_arg + scale * dgu_arg;

        const double normal_dot = ri.dot(normal_values);
        const double dnormal_dot =
            dri.dot(normal_values) + ri.dot(dnormal_values);
        const double h = base_value + sqrt2 * normal_dot;
        const double dh = dbase_value + sqrt2 * dnormal_dot;

        Eigen::RowVectorXd gr_arg(affine_full_dim_);
        Eigen::RowVectorXd dgr_arg(affine_full_dim_);
        for (Eigen::Index p = 0; p < affine_full_dim_; ++p) {
            gr_arg(p) = -2.0 * ri(p) * h + sqrt2 * normal_values(p);
            dgr_arg(p) = -2.0 * dri(p) * h - 2.0 * ri(p) * dh +
                         sqrt2 * dnormal_values(p);
        }
        const Eigen::RowVectorXd dgr = dscale * gr_arg + scale * dgr_arg;
        HV.row(i) = dgu * basis.transpose() + dgr * projector;
    }
    return HV;
}

Eigen::VectorXd StableBasisND::posteriorMeanReducedCoeffs(
    const Eigen::VectorXd& y, double sigma2) const
{
    // p_i = S_i^2/(S_i^2+sigma2) * (Psi^T y)_i. predictEnergy(x*, p) then
    // yields A_E(x*) W p = A_E(x*) A_train^T (K+sigma2 I)^{-1} y without
    // forming alpha.
    const Eigen::ArrayXd s2 = Sr_.array().square();
    const Eigen::ArrayXd shrink =
        stablePosteriorShrinkage(s2, sigma2, Psi_.rows());
    return (shrink * (Psi_.transpose() * y).array()).matrix();
}

namespace {
// Resolution floor for the likelihood variance in the stable basis.
//
// The retained eigenvalues s^2 of the kernel Gram matrix carry the backward
// error of a symmetric eigensolver, |delta s^2| <= c n eps ||K||_2, so a
// noisy eigenvalue s^2 + sigma2 is resolvable only when sigma2 (or s^2)
// exceeds n eps s2_max. Below that, every dropped or near-null component
// would be weighted 1/sigma2 against a spectrum that cannot represent it;
// the floor is the smallest noise the double-precision spectrum resolves.
// Written as a condition bound on the SQUARED spectrum,
//   (s2_max + f)/(s2_min + f) <= kappa,   kappa = 1/(n eps),
// so f >= (s2_max - kappa s2_min)/(kappa - 1). The earlier version applied
// the singular-value bound 1/sqrt(eps) to the eigenvalues, i.e. it raised
// sigma2 to sqrt(eps) s2_max whenever the kernel had any near-null
// direction: on the two-geometry CuH2 fixture (s2_max ~ 1, sigma2 = 1e-8)
// that put the dual training-row latent variance at 1.66x the exact
// posterior and the LOO calibration at 2.15 against 1.0 on the dense
// factor. The test LatentEnergyVarianceMatchesExplicitDenseReference pins
// both backends to the explicit posterior.
inline double spectralFloorSigma2(const Eigen::VectorXd& Sr, double sigma2,
                                  Eigen::Index nobs, double resolution_factor)
{
    if (Sr.size() == 0) return sigma2;
    if (!(resolution_factor > 0.0 && resolution_factor < 1.0)) return sigma2;
    namespace dir = gpr::extended::directed;
    // f = (s2_max - kappa s2_min)/(kappa - 1) with kappa = 1/r, r the
    // resolution factor, is
    //   f = (r s2_max - s2_min)/(1 - r).
    // r is n eps or eps, both exact in binary64. The floor is a lower limit on
    // the noise, so the stored value must not fall below f: s2_max, the
    // product with r and the quotient round up, s2_min and the divisor round
    // down, and the difference rounds up. Round-to-nearest here could store a
    // floor below the exact value by an ulp.
    const double s2_max = dir::mulUp(Sr(0), Sr(0));  // Sr is descending
    // The discarded observation-space complement has zero signal in the
    // retained model. Its minimum eigenvalue controls inverse conditioning.
    const double s2_min =
        Sr.size() < nobs ? 0.0
                         : dir::mulDown(Sr(Sr.size() - 1), Sr(Sr.size() - 1));
    const double numerator =
        dir::subUp(dir::mulUp(resolution_factor, s2_max), s2_min);
    const double denominator = dir::subDown(1.0, resolution_factor);
    const double floor = dir::divUp(numerator, denominator);
    return (std::isfinite(floor) && floor > sigma2) ? floor : sigma2;
}

inline double conditionFlooredSigma2(const Eigen::VectorXd& Sr, double sigma2,
                                     Eigen::Index nobs)
{
    const double neps = static_cast<double>(std::max<Eigen::Index>(1, nobs)) *
                        std::numeric_limits<double>::epsilon();
    return spectralFloorSigma2(Sr, sigma2, nobs, neps);
}

// The stable posterior variance is instead a sum of a nonnegative feature
// tail and terms sigma2/(s_i^2 + sigma2) c_i^2. ExactSum rounds that local
// Schur reduction once, so resolving one squared eigenvalue needs eps*s2_max
// rather than the n-row projector bound:
//   (s2_max + f)/(s2_min + f) <= 1/eps.
// The legacy variance reductions keep the n*eps floor bit for bit.
inline double varianceFlooredSigma2(const Eigen::VectorXd& Sr, double sigma2,
                                    Eigen::Index nobs)
{
    if (!linalg::stablePosteriorVarianceEnabled())
        return conditionFlooredSigma2(Sr, sigma2, nobs);
    return spectralFloorSigma2(Sr, sigma2, nobs,
                               std::numeric_limits<double>::epsilon());
}

double nonnegativeEigenmodeVariance(const Eigen::VectorXd& projected,
                                    const Eigen::VectorXd& residual,
                                    const Eigen::VectorXd& singular_values,
                                    double sigma2, double complement_eigenvalue,
                                    bool use_complement, linalg::ExactSum prior)
{
    const double prior_value = prior.value();
    const linalg::ExactSum original_prior = prior;
    Eigen::VectorXd retained_coordinates(singular_values.size());
    for (Eigen::Index mode = 0; mode < singular_values.size(); ++mode) {
        const double singular = singular_values(mode);
        if (!(singular > 0.0) || !std::isfinite(singular))
            return std::numeric_limits<double>::quiet_NaN();
        const double coordinate = projected(mode) / singular;
        retained_coordinates(mode) = coordinate;
        prior.addProduct(-coordinate, coordinate);
    }

    Eigen::VectorXd complement_coordinates;
    if (use_complement) {
        if (!(complement_eigenvalue > 0.0) ||
            !std::isfinite(complement_eigenvalue))
            return std::numeric_limits<double>::quiet_NaN();
        complement_coordinates = residual / std::sqrt(complement_eigenvalue);
        for (Eigen::Index row = 0; row < complement_coordinates.size(); ++row)
            prior.addProduct(-complement_coordinates(row),
                             complement_coordinates(row));
    }

    double unresolved_tail = prior.value();
    // ExactSum itself cannot change the sign: it rounds the exact reduction
    // once. A one-ulp negative tail can only come from the rounded basis
    // projection. Its backward-error allowance is eps times this query's
    // local prior, not the number of training observations times a global
    // spectral scale.
    const double tail_roundoff =
        std::numeric_limits<double>::epsilon() * std::abs(prior_value);
    if (unresolved_tail < 0.0) {
        if (std::abs(unresolved_tail) <= tail_roundoff)
            unresolved_tail = 0.0;
        else {
            // A few low-level callers provide a noisy self-covariance that is
            // positive semidefinite only after conditioning, rather than a
            // latent joint covariance. Such an input has no nonnegative
            // unresolved latent tail. Preserve that algebraic API with one
            // exact Schur reduction; production kernel queries take the
            // nonnegative branch below.
            linalg::ExactSum direct = original_prior;
            for (Eigen::Index mode = 0; mode < singular_values.size(); ++mode) {
                const double s2 = singular_values(mode) * singular_values(mode);
                direct.addTripleProduct(-retained_coordinates(mode),
                                        retained_coordinates(mode),
                                        s2 / (s2 + sigma2));
            }
            if (use_complement) {
                const double explained =
                    complement_eigenvalue / (complement_eigenvalue + sigma2);
                for (Eigen::Index row = 0; row < complement_coordinates.size();
                     ++row)
                    direct.addTripleProduct(-complement_coordinates(row),
                                            complement_coordinates(row),
                                            explained);
            }
            double value = direct.value();
            if (value < 0.0 && std::abs(value) <= tail_roundoff) value = 0.0;
            return value >= 0.0 ? value
                                : std::numeric_limits<double>::quiet_NaN();
        }
    }

    linalg::ExactSum variance;
    variance.add(unresolved_tail);
    for (Eigen::Index mode = 0; mode < singular_values.size(); ++mode) {
        const double s2 = singular_values(mode) * singular_values(mode);
        const double attenuation = sigma2 / (s2 + sigma2);
        variance.addTripleProduct(retained_coordinates(mode),
                                  retained_coordinates(mode), attenuation);
    }
    if (use_complement) {
        const double attenuation = sigma2 / (complement_eigenvalue + sigma2);
        for (Eigen::Index row = 0; row < complement_coordinates.size(); ++row)
            variance.addTripleProduct(complement_coordinates(row),
                                      complement_coordinates(row), attenuation);
    }
    return variance.value();
}

// Second projection of the query cross covariance onto the retained basis,
// so a retained-range query enters the unresolved tail quadratically in the
// orthogonality error.
void projectOntoStableBasis(const Eigen::MatrixXd& psi,
                            const Eigen::MatrixXd& cross,
                            Eigen::MatrixXd& projected,
                            Eigen::MatrixXd& residual)
{
    projected = psi.transpose() * cross;
    residual = cross - psi * projected;
    const Eigen::MatrixXd correction = psi.transpose() * residual;
    residual.noalias() -= psi * correction;
    projected += correction;
}

}  // namespace

double StableBasisND::conditionFlooredNoise(double sigma2) const
{
    return conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
}

double StableBasisND::varianceFlooredNoise(double sigma2) const
{
    return varianceFlooredSigma2(Sr_, sigma2, Psi_.rows());
}

double StableBasisND::conditionFlooredSigma2ForTesting(
    const Eigen::VectorXd& singular_values, double sigma2, Eigen::Index nobs)
{
    return conditionFlooredSigma2(singular_values, sigma2, nobs);
}

StableBasisPosteriorWeights StableBasisND::noisyPosteriorWeights(
    const Eigen::VectorXd& y, double sigma2) const
{
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    const Eigen::VectorXd z = Psi_.transpose() * y;
    // mu_i = S_i^2 + sigma2, the eigenvalues of K + sigma2 I. When the basis
    // was built from the noisy kernel directly (factorizeNoisyKernel), use the
    // stored mu_i so the inverse never re-forms the cancelling sum S_i^2 +
    // sigma2 (the signal S_i^2 = mu_i - sigma2 lost digits at assembly).
    const Eigen::ArrayXd mu =
        hasNoisyEigenvalues() ? Eigen::ArrayXd(noisy_eigvals_.array())
                              : Eigen::ArrayXd(Sr_.array().square() + sigma2);
    const Eigen::ArrayXd s2 = mu - sigma2;
    const Eigen::ArrayXd shrink =
        stablePosteriorShrinkage(s2, sigma2, Psi_.rows());
    Eigen::ArrayXd projected_inverse = mu.inverse();
    for (Eigen::Index i = 0; i < projected_inverse.size(); ++i) {
        if (s2(i) > 0.0) projected_inverse(i) = shrink(i) / s2(i);
    }
    const Eigen::VectorXd noisy_projected =
        Psi_ * (projected_inverse * z.array()).matrix();
    StableBasisPosteriorWeights weights;
    weights.alpha = noisy_projected;
    const double complement = complementWeight(sigma2);
    if (complement > 0.0) {
        weights.alpha += complement * (y - Psi_ * z);
    }
    weights.reduced = (shrink * z.array()).matrix();
    return weights;
}

Eigen::VectorXd StableBasisND::solveNoisy(const Eigen::VectorXd& y,
                                          double sigma2) const
{
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    // (K + sigma2 I)^{-1} y with K = Psi diag(S^2) Psi^T (Psi orthonormal):
    //   = Psi diag(1/(S^2+sigma2)) (Psi^T y) + (1/sigma2)(y - Psi (Psi^T y)).
    // mu_i = S_i^2 + sigma2; the noisy-objective path stores mu_i directly so
    // the inverse avoids the cancelling sum S_i^2 + sigma2.
    const Eigen::VectorXd p = Psi_.transpose() * y;  // rank
    const Eigen::ArrayXd mu =
        hasNoisyEigenvalues() ? Eigen::ArrayXd(noisy_eigvals_.array())
                              : Eigen::ArrayXd(Sr_.array().square() + sigma2);
    const Eigen::ArrayXd d = mu.inverse();
    Eigen::VectorXd solved = Psi_ * (d.matrix().asDiagonal() * p);
    const double complement = complementWeight(sigma2);
    if (complement > 0.0) {
        solved += complement * (y - Psi_ * p);
    }
    return solved;
}

Eigen::VectorXd StableBasisND::noisySelfQuadratic(const Eigen::MatrixXd& rhs,
                                                  double sigma2) const
{
    if (rhs.rows() != Psi_.rows() || Psi_.cols() != Sr_.size() ||
        !(sigma2 > 0.0)) {
        return Eigen::VectorXd();
    }
    if (rhs.cols() == 0) return Eigen::VectorXd();

    const Eigen::MatrixXd z = Psi_.transpose() * rhs;
    const Eigen::ArrayXd inv_projected =
        (Sr_.array().square() + sigma2).inverse();
    Eigen::VectorXd quad(rhs.cols());
    for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
        const double projected =
            (z.col(j).array().square() * inv_projected).sum();
        const double residual2 = (rhs.col(j) - Psi_ * z.col(j)).squaredNorm();
        // y^T (K + sigma2 I)^-1 y with the inverse solveNoisy applies to the
        // targets, so the complement keeps the mean-path weight; posterior
        // covariance subtractions use covarianceComplementWeight instead.
        quad(j) = projected + residual2 * complementWeight(sigma2);
    }
    return quad;
}

Eigen::VectorXd StableBasisND::noisyRangeSelfQuadratic(
    const Eigen::MatrixXd& rhs, double sigma2) const
{
    // Same regularized operator as the mean path: every mean, logdet,
    // and LOO route floors sigma2 through conditionFlooredSigma2; a raw
    // sigma2 here yields moments of a DIFFERENT posterior (systematic
    // overconfidence exactly when the floor is active).
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    if (rhs.rows() != Psi_.rows() || Psi_.cols() != Sr_.size() ||
        !(sigma2 > 0.0)) {
        return Eigen::VectorXd();
    }
    if (rhs.cols() == 0) return Eigen::VectorXd();

    const Eigen::MatrixXd z = Psi_.transpose() * rhs;
    const Eigen::ArrayXd inv_projected =
        (Sr_.array().square() + sigma2).inverse();
    Eigen::VectorXd quad(rhs.cols());
    for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
        quad(j) = (z.col(j).array().square() * inv_projected).sum();
    }
    return quad;
}

Eigen::VectorXd StableBasisND::stableRangePosteriorDiagonal(
    const Eigen::MatrixXd& rhs, const Eigen::VectorXd& prior,
    const Eigen::VectorXd& signal, double sigma2, bool check_variance) const
{
    if (prior.size() != rhs.cols() || signal.size() != prior.size())
        throw linalg::StableVarianceError(
            "stable range posterior variance: prior, signal and query "
            "columns disagree");
    if (rhs.rows() != Psi_.rows() || Psi_.cols() != Sr_.size())
        throw linalg::StableVarianceError(
            "stable range posterior variance: cross covariance does not match "
            "the stable basis");
    sigma2 = varianceFlooredSigma2(Sr_, sigma2, Psi_.rows());
    if (!(sigma2 > 0.0) || !std::isfinite(sigma2))
        throw linalg::StableVarianceError(
            "stable range posterior variance: noise floor is not finite and "
            "positive");
    Eigen::VectorXd variance(rhs.cols());
    if (rhs.cols() == 0) return variance;
    Eigen::MatrixXd projected, residual;
    projectOntoStableBasis(Psi_, rhs, projected, residual);
    const Eigen::VectorXd no_residual;
    for (Eigen::Index column = 0; column < rhs.cols(); ++column) {
        linalg::ExactSum local_prior;
        local_prior.add(prior(column));
        variance(column) = nonnegativeEigenmodeVariance(
            projected.col(column), no_residual, Sr_, sigma2, 0.0,
            /*use_complement=*/false, local_prior);
        if (check_variance)
            linalg::requireStablePosteriorVariance(variance(column),
                                                   signal(column));
    }
    return variance;
}

struct StableBasisND::BorderedFactorCache {
    using Extended = gpr::extended::WorkingReal;
    using ExtendedMatrix =
        Eigen::Matrix<Extended, Eigen::Dynamic, Eigen::Dynamic>;
    using ExtendedVector = Eigen::Matrix<Extended, Eigen::Dynamic, 1>;

    Eigen::Index n = 0;
    Eigen::Index rk = 0;
    bool is_kernel_path = false;
    ExtendedMatrix Q;
    ExtendedMatrix R;
    Extended eps_k = 0.0L;
    int eps_k_ops = 0;
    Extended lambda_min_cert = 0.0L;
    Extended q_orth_res = 0.0L;
    Extended q_norm_f = 0.0L;
    Extended q_norm_2 = 0.0L;
    Extended r_norm_f2 = 0.0L;
};

struct StableBasisND::BorderedRmCache {
    using Extended = gpr::extended::WorkingReal;
    using ExtendedMatrix =
        Eigen::Matrix<Extended, Eigen::Dynamic, Eigen::Dynamic>;

    double sigma2 = -1.0;
    ExtendedMatrix Rm;
    Extended rm_residual = 0;
    Extended rm_norm_2 = 0;
    Extended mu_min = 0;
};

void StableBasisND::clearBorderedCache() noexcept
{
    bordered_deflation_.reset();
    std::lock_guard<std::mutex> lock(bordered_cache_.mutex);
    bordered_cache_.factor.reset();
    bordered_cache_.error.clear();
    bordered_cache_.rm.reset();
}

bool StableBasisND::extendedCertificationEnabledLocked() const
{
    if (bordered_cache_.extended_override == 0) return false;
    return gpr::extended::certificationAvailable();
}

void StableBasisND::assumeExtendedCertificationForTesting(bool available)
{
    if (available && !gpr::extended::certificationAvailable()) {
        throw std::invalid_argument(
            "extended certification cannot be enabled on this platform");
    }
    std::lock_guard<std::mutex> lock(bordered_cache_.mutex);
    bordered_cache_.factor.reset();
    bordered_cache_.error.clear();
    bordered_cache_.rm.reset();
    bordered_cache_.extended_override = available ? 1 : 0;
}

void StableBasisND::buildBorderedFactorLocked() const
{
    if (!extendedCertificationEnabledLocked()) {
        throw BorderedVarianceError(
            "this platform cannot certify the bordered variance");
    }
    using Extended = gpr::extended::WorkingReal;
    using ExtendedMatrix =
        Eigen::Matrix<Extended, Eigen::Dynamic, Eigen::Dynamic>;
    using ExtendedVector = Eigen::Matrix<Extended, Eigen::Dynamic, 1>;

    if (!bordered_cache_.error.empty()) {
        throw BorderedVarianceError(bordered_cache_.error);
    }

    if (!bordered_cache_.factor) {
        try {
            auto factor = std::make_shared<BorderedFactorCache>();
            const Eigen::Index n = borderedKernelOrder();
            factor->n = n;
            if (bordered_kernel_.rows() == n && bordered_kernel_.cols() == n) {
                factor->is_kernel_path = true;
                if (n == 0) {
                    factor->rk = 0;
                    factor->Q.resize(0, 0);
                    factor->R.resize(0, 0);
                } else {
                    if (!bordered_kernel_.allFinite()) {
                        throw BorderedVarianceError(
                            "the kernel matrix is not positive semidefinite");
                    }
                    const ExtendedMatrix raw =
                        bordered_kernel_.cast<Extended>();
                    const ExtendedMatrix sym =
                        Extended(0.5L) * (raw + raw.transpose());
                    // Entry: raw_ij + raw_ji, the half and the subtraction.
                    const Extended sym_residual = certifiedResidual(
                        sym - raw,
                        Extended(0.5L) *
                                (raw.cwiseAbs() + raw.transpose().cwiseAbs()) +
                            raw.cwiseAbs(),
                        3);

                    ExtendedVector diag_scale(n);
                    ExtendedVector inv_scale(n);
                    bool any_positive_diag = false;
                    Extended min_pos_d = 0.0L;
                    Extended max_d = 0.0L;
                    for (Eigen::Index i = 0; i < n; ++i) {
                        const Extended v = sym(i, i);
                        if (!(v >= Extended(0)) || !workingIsFinite(v)) {
                            throw BorderedVarianceError(
                                "the kernel matrix is not positive "
                                "semidefinite");
                        }
                        if (v > 0.0L) {
                            any_positive_diag = true;
                            const Extended d = workingSqrt(v);
                            diag_scale(i) = d;
                            inv_scale(i) = 1.0L / d;
                            if (min_pos_d == 0.0L || d < min_pos_d)
                                min_pos_d = d;
                            if (d > max_d) max_d = d;
                        } else {
                            for (Eigen::Index j = 0; j < n; ++j) {
                                if (sym(i, j) != 0.0L || sym(j, i) != 0.0L) {
                                    throw BorderedVarianceError(
                                        "the kernel matrix is not positive "
                                        "semidefinite");
                                }
                            }
                            diag_scale(i) = 0.0L;
                            inv_scale(i) = 0.0L;
                        }
                    }

                    if (!any_positive_diag) {
                        factor->rk = 0;
                        factor->Q.resize(n, 0);
                        factor->R.resize(0, 0);
                        factor->eps_k = directedUpper(
                            static_cast<Extended>(bordered_assembly_error_) +
                                sym_residual,
                            kAssemblyPairOps);
                        factor->eps_k_ops = kAssemblyPairOps;
                    } else {
                        ExtendedMatrix equilibrated = sym;
                        for (Eigen::Index i = 0; i < n; ++i) {
                            for (Eigen::Index j = 0; j < n; ++j) {
                                equilibrated(i, j) *=
                                    inv_scale(i) * inv_scale(j);
                            }
                        }
                        equilibrated =
                            Extended(0.5L) *
                            (equilibrated + equilibrated.transpose());
                        ExtendedMatrix rescaled = equilibrated;
                        for (Eigen::Index i = 0; i < n; ++i) {
                            for (Eigen::Index j = 0; j < n; ++j) {
                                rescaled(i, j) *= diag_scale(i) * diag_scale(j);
                            }
                        }
                        // Entry: d_i d_j, the product with the entry and the
                        // subtraction.
                        ExtendedMatrix rescaled_abs = equilibrated.cwiseAbs();
                        for (Eigen::Index i = 0; i < n; ++i) {
                            for (Eigen::Index j = 0; j < n; ++j) {
                                rescaled_abs(i, j) *=
                                    workingAbs(diag_scale(i) * diag_scale(j));
                            }
                        }
                        const Extended scale_residual = certifiedResidual(
                            sym - rescaled, sym.cwiseAbs() + rescaled_abs, 3);

                        Eigen::MatrixXd eq_double = equilibrated.cast<double>();
                        eq_double = 0.5 * (eq_double + eq_double.transpose());
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es =
                            timedSymmetricEigen(eq_double);
                        if (es.info() != Eigen::Success ||
                            es.eigenvalues().size() != n ||
                            !es.eigenvalues().allFinite() ||
                            !es.eigenvectors().allFinite()) {
                            throw BorderedVarianceError(
                                "the bordered kernel eigendecomposition "
                                "failed");
                        }

                        const ExtendedVector evals_asc =
                            es.eigenvalues().cast<Extended>();
                        const ExtendedMatrix evecs_asc =
                            es.eigenvectors().cast<Extended>();
                        const Extended lambda_max = evals_asc(n - 1);
                        const Extended lambda_min = evals_asc(0);
                        if (!(lambda_max > Extended(0)) ||
                            !workingIsFinite(lambda_max) ||
                            !workingIsFinite(lambda_min)) {
                            throw BorderedVarianceError(
                                "the kernel matrix is not positive "
                                "semidefinite");
                        }

                        // Entry: V Lambda, the n products of the sum, the
                        // subtraction. n + 2 operations in any order.
                        const Extended es_residual = certifiedResidual(
                            equilibrated - evecs_asc * evals_asc.asDiagonal() *
                                               evecs_asc.transpose(),
                            equilibrated.cwiseAbs() +
                                evecs_asc.cwiseAbs() *
                                    evals_asc.cwiseAbs().asDiagonal() *
                                    evecs_asc.transpose().cwiseAbs(),
                            static_cast<long long>(n) + 2);
                        // Entry: the n products, the sum and the subtraction
                        // from the identity.
                        const Extended orth_residual = certifiedResidual(
                            ExtendedMatrix::Identity(n, n) -
                                evecs_asc.transpose() * evecs_asc,
                            ExtendedMatrix::Identity(n, n) +
                                evecs_asc.transpose().cwiseAbs() *
                                    evecs_asc.cwiseAbs(),
                            static_cast<long long>(n) + 1);
                        if (!(orth_residual < Extended(1)) ||
                            !workingIsFinite(es_residual) ||
                            !workingIsFinite(orth_residual)) {
                            throw BorderedVarianceError(
                                "the bordered kernel eigenbasis is not "
                                "orthonormal");
                        }

                        Eigen::Index rk = 0;
                        while (rk < n && evals_asc(n - 1 - rk) > 0.0L)
                            ++rk;
                        if (rk == 0) {
                            throw BorderedVarianceError(
                                "the kernel matrix has no positive "
                                "eigenvalues");
                        }

                        const gpr::extended::FormedFactor<Extended> formed =
                            gpr::extended::formScaledFactor<Extended>(
                                diag_scale, evecs_asc, evals_asc, rk,
                                kFormedFactorEntryOps);
                        if (!workingIsFinite(formed.gram_error)) {
                            throw BorderedVarianceError(
                                "the bordered factor entries exceed "
                                "working-precision resolution");
                        }
                        const ExtendedMatrix& B = formed.B;
                        Eigen::HouseholderQR<ExtendedMatrix> qr(B);
                        factor->Q =
                            qr.householderQ() * ExtendedMatrix::Identity(n, rk);
                        factor->R =
                            qr.matrixQR()
                                .topLeftCorner(rk, rk)
                                .template triangularView<Eigen::Upper>();
                        factor->rk = rk;
                        const Extended qr_residual = certifiedResidual(
                            B - factor->Q * factor->R,
                            B.cwiseAbs() +
                                factor->Q.cwiseAbs() * factor->R.cwiseAbs(),
                            static_cast<long long>(rk) + 1);
                        factor->q_orth_res = certifiedResidual(
                            ExtendedMatrix::Identity(rk, rk) -
                                factor->Q.transpose() * factor->Q,
                            ExtendedMatrix::Identity(rk, rk) +
                                factor->Q.transpose().cwiseAbs() *
                                    factor->Q.cwiseAbs(),
                            static_cast<long long>(n) + 1);
                        if (!(factor->q_orth_res < Extended(1)) ||
                            !workingIsFinite(qr_residual) ||
                            !workingIsFinite(factor->q_orth_res)) {
                            throw BorderedVarianceError(
                                "the bordered QR factor is ill-conditioned");
                        }
                        factor->q_norm_f = factor->Q.norm();
                        factor->q_norm_2 =
                            workingSqrt(Extended(1) + factor->q_orth_res);
                        const Extended r_norm_f = factor->R.norm();
                        factor->r_norm_f2 = r_norm_f * r_norm_f;

                        const Extended max_d2 = max_d * max_d;
                        const Extended neg_eval = lambda_min < Extended(0)
                                                      ? -lambda_min
                                                      : Extended(0);
                        const Extended eps_pos =
                            max_d2 * (es_residual +
                                      (Extended(1) + orth_residual) * neg_eval);
                        const long long b_entries =
                            static_cast<long long>(B.size());
                        if (b_entries > (1LL << 26)) {
                            throw BorderedVarianceError(
                                "the bordered factor exceeds the eps_K "
                                "operation count");
                        }
                        const Extended eps_qr =
                            qr_residual *
                            (Extended(2) * formed.norm + qr_residual);
                        // ||Bh Bh^T - B B^T||_F for the factor formed in
                        // the working type, with an absolute allowance for
                        // entries near underflow (see formScaledFactor).
                        const Extended eps_bb = formed.gram_error;
                        const long long eps_k_ops =
                            kEpsKSumAdditions +
                            std::max<long long>(
                                kEpsPosOps,
                                b_entries +
                                    std::max(kEpsQrExtraOps, kEpsBbExtraOps));
                        factor->eps_k = directedUpper(
                            static_cast<Extended>(bordered_assembly_error_) +
                                sym_residual + scale_residual + eps_pos +
                                eps_qr + eps_bb,
                            eps_k_ops);
                        factor->eps_k_ops = static_cast<int>(eps_k_ops);
                        factor->lambda_min_cert = directedLower(
                            (rk == n && min_pos_d > Extended(0) &&
                             lambda_min > Extended(0))
                                ? lambda_min * (Extended(1) - orth_residual) *
                                      min_pos_d * min_pos_d
                                : Extended(0),
                            kLambdaCertMulOps);
                    }
                }
            } else {
                throw BorderedVarianceError(
                    "bordered variance requires an exact stored kernel");
            }
            bordered_cache_.factor = std::move(factor);
            ++bordered_cache_.builds;
        } catch (const BorderedVarianceError& err) {
            bordered_cache_.error = err.what();
            throw;
        } catch (const std::exception& err) {
            bordered_cache_.error = err.what();
            throw BorderedVarianceError(err.what());
        }
    }
}

std::pair<std::shared_ptr<const StableBasisND::BorderedFactorCache>,
          std::shared_ptr<const StableBasisND::BorderedRmCache>>
StableBasisND::ensureBorderedFactorAndRm(double sigma2) const
{
    using Extended = gpr::extended::WorkingReal;
    using ExtendedMatrix =
        Eigen::Matrix<Extended, Eigen::Dynamic, Eigen::Dynamic>;

    if (!(sigma2 >= 0.0) || !std::isfinite(sigma2)) {
        throw BorderedVarianceError(
            "bordered variance inputs do not match the stable basis");
    }

    std::lock_guard<std::mutex> lock(bordered_cache_.mutex);
    buildBorderedFactorLocked();

    const auto factor = bordered_cache_.factor;
    if (!factor->is_kernel_path) {
        throw BorderedVarianceError(
            "bordered variance requires an exact stored kernel");
    }
    // sigma2 is the condition-floored requested noise. Replacing it with a
    // larger certificate noise raises the posterior, so the lower endpoint
    // would no longer bound the requested value.
    const Extended sigma2_ext(sigma2);
    const Extended mu_raw =
        sigma2_ext + factor->lambda_min_cert - factor->eps_k;
    const Extended mu_min = directedLower(mu_raw, kMuMinOps);
    if (!(mu_min > Extended(0)) || !workingIsFinite(mu_min)) {
        throw BorderedVarianceError(
            "the bordered covariance is not certified positive definite at "
            "this noise level");
    }

    if (!bordered_cache_.rm || bordered_cache_.rm->sigma2 != sigma2) {
        auto rm_cache = std::make_shared<BorderedRmCache>();
        rm_cache->sigma2 = sigma2;
        rm_cache->mu_min = mu_min;
        const Eigen::Index rk = factor->rk;
        if (rk > 0) {
            Extended residual = 0;
            if (sigma2 > 0.0) {
                ExtendedMatrix stacked = ExtendedMatrix::Zero(2 * rk, rk);
                stacked.topRows(rk) = factor->R.transpose();
                const Extended s_sig = workingSqrt(sigma2_ext);
                for (Eigen::Index i = 0; i < rk; ++i)
                    stacked(rk + i, i) = s_sig;
                Eigen::HouseholderQR<ExtendedMatrix> stacked_qr(stacked);
                rm_cache->Rm = stacked_qr.matrixQR()
                                   .topLeftCorner(rk, rk)
                                   .template triangularView<Eigen::Upper>();
                residual = certifiedResidual(
                    factor->R * factor->R.transpose() +
                        sigma2_ext * ExtendedMatrix::Identity(rk, rk) -
                        rm_cache->Rm.transpose() * rm_cache->Rm,
                    factor->R.cwiseAbs() * factor->R.transpose().cwiseAbs() +
                        sigma2_ext * ExtendedMatrix::Identity(rk, rk) +
                        rm_cache->Rm.transpose().cwiseAbs() *
                            rm_cache->Rm.cwiseAbs(),
                    gramResidualEntryOps(rk));
            } else {
                // Householder QR of R^T is the LQ factorization of R:
                // R^T = Q Rm, so Rm^T Rm = R R^T and R = Rm^T Q^T.
                // Rm = R would certify the different product R^T R.
                // R is not normal, so the residual is measured.
                Eigen::HouseholderQR<ExtendedMatrix> transpose_qr(
                    factor->R.transpose());
                rm_cache->Rm = transpose_qr.matrixQR()
                                   .topLeftCorner(rk, rk)
                                   .template triangularView<Eigen::Upper>();
                residual = certifiedResidual(
                    factor->R * factor->R.transpose() -
                        rm_cache->Rm.transpose() * rm_cache->Rm,
                    factor->R.cwiseAbs() * factor->R.transpose().cwiseAbs() +
                        rm_cache->Rm.transpose().cwiseAbs() *
                            rm_cache->Rm.cwiseAbs(),
                    gramResidualEntryOps(rk));
            }
            rm_cache->rm_residual = residual;
            rm_cache->rm_norm_2 = rm_cache->Rm.norm();
            if (!workingIsFinite(rm_cache->rm_residual) ||
                !workingIsFinite(rm_cache->rm_norm_2)) {
                throw BorderedVarianceError(
                    "the bordered noise factor is not finite");
            }
        }
        bordered_cache_.rm = std::move(rm_cache);
    }

    return {factor, bordered_cache_.rm};
}

StableBasisND::TrainingNoiseReport StableBasisND::borderedTrainingNoiseReport(
    double sigma2) const
{
    if (!(sigma2 >= 0.0) || !std::isfinite(sigma2)) {
        throw BorderedVarianceError(
            "bordered variance inputs do not match the stable basis");
    }
    TrainingNoiseReport out;
    out.requested = sigma2;
    out.floored = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    out.floor_active = out.floored > sigma2;

    std::lock_guard<std::mutex> lock(bordered_cache_.mutex);
    if (!extendedCertificationEnabledLocked()) return out;
    buildBorderedFactorLocked();
    const auto factor = bordered_cache_.factor;
    using Extended = gpr::extended::WorkingReal;
    const Extended gap_raw = factor->eps_k - factor->lambda_min_cert;
    const Extended gap_hi =
        gpr::extended::WorkingPrecision<Extended>::nextUp(gap_raw);
    out.gap = gpr::extended::roundUpToDouble(gap_hi);
    out.certifiable = true;
    return out;
}

BorderedNoiseReport StableBasisND::borderedNoiseReport(double sigma2) const
{
    return borderedNoiseReport(sigma2, 1.0);
}

BorderedNoiseReport StableBasisND::borderedNoiseReport(
    double sigma2, double output_variance_scale) const
{
    if (!(output_variance_scale > 0.0) ||
        !std::isfinite(output_variance_scale)) {
        throw BorderedVarianceError(
            "bordered variance inputs do not match the stable basis");
    }
    const TrainingNoiseReport training = borderedTrainingNoiseReport(sigma2);
    BorderedNoiseReport report;
    // requested and floored round the same way, so the floor never lowers the
    // reported noise.
    double up = 0.0;
    gpr::extended::outwardProduct(training.requested, output_variance_scale,
                                  report.requested, up);
    gpr::extended::outwardProduct(training.floored, output_variance_scale,
                                  report.floored, up);
    report.floor_active = training.floor_active;
    // The enclosure is computed at the floored noise, not at a larger one.
    report.interval = report.floored;
    if (!training.certifiable) {
        report.certificate_gap = std::numeric_limits<double>::infinity();
        report.certified = false;
        return report;
    }
    // The certificate is decided from the scaled endpoints: floored rounded
    // down and the gap rounded up, so a one-unit gap in training units that
    // collapses under the multiply is not certified.
    double gap_down = 0.0;
    gpr::extended::outwardProduct(training.gap, output_variance_scale, gap_down,
                                  report.certificate_gap);
    report.certified = report.floored > report.certificate_gap;
    return report;
}

BorderedNoiseReport StableBasisND::borderedNoiseReport(double sigma2,
                                                       double y_scale,
                                                       double calibration) const
{
    using Work = gpr::extended::WorkingReal;
    const auto scale =
        gpr::extended::varianceScaleEnclosure<Work>(y_scale, calibration);
    if (!scale.valid) {
        throw BorderedVarianceError(
            "bordered variance inputs do not match the stable basis");
    }
    const TrainingNoiseReport training = borderedTrainingNoiseReport(sigma2);
    BorderedNoiseReport report;
    report.requested =
        gpr::extended::scaledLowerBound(training.requested, scale);
    report.floored = gpr::extended::scaledLowerBound(training.floored, scale);
    report.floor_active = training.floor_active;
    report.interval = report.floored;
    if (!training.certifiable) {
        report.certificate_gap = std::numeric_limits<double>::infinity();
        report.certified = false;
        return report;
    }
    report.certificate_gap =
        gpr::extended::scaledUpperBound(training.gap, scale);
    report.certified = report.floored > report.certificate_gap;
    return report;
}

std::vector<BorderedVarianceInterval>
StableBasisND::noisyBorderedVarianceIntervals(const Eigen::MatrixXd& rhs,
                                              const Eigen::VectorXd& prior_diag,
                                              double sigma2) const
{
    return noisyBorderedVarianceIntervals(rhs, prior_diag, sigma2,
                                          BorderedSchurSign::ClampNegative);
}

std::vector<BorderedVarianceInterval>
StableBasisND::noisyBorderedVarianceIntervals(const Eigen::MatrixXd& rhs,
                                              const Eigen::VectorXd& prior_diag,
                                              double sigma2,
                                              BorderedSchurSign sign) const
{
    if (rhs.rows() != Psi_.rows() || rhs.cols() != prior_diag.size() ||
        Psi_.cols() != Sr_.size() || !(sigma2 >= 0.0) ||
        !std::isfinite(sigma2) || !rhs.allFinite() || !prior_diag.allFinite()) {
        throw BorderedVarianceError(
            "bordered variance inputs do not match the stable basis");
    }
    // The interval encloses the posterior of the operator the trained factor
    // inverts: mean, logdet and LOO all floor sigma2 through
    // conditionFlooredSigma2, so a raw sigma2 below the floor would certify
    // (or refuse) a different matrix K + sigma2 I than the one trained on.
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    for (Eigen::Index i = 0; i < prior_diag.size(); ++i) {
        if (!(prior_diag(i) >= 0.0)) {
            throw BorderedVarianceError(
                "the bordered covariance is not positive semidefinite");
        }
    }
    std::vector<BorderedVarianceInterval> intervals(
        static_cast<std::size_t>(rhs.cols()));
    if (rhs.cols() == 0) return intervals;

    const auto [factor, rm_cache] = ensureBorderedFactorAndRm(sigma2);
    sigma2 = rm_cache->sigma2;

    using Extended = gpr::extended::WorkingReal;
    using ExtendedVector = Eigen::Matrix<Extended, Eigen::Dynamic, 1>;
    const Eigen::Index n = factor->n;
    const Eigen::Index rk = factor->rk;
    const Extended sigma2_ext(sigma2);
    const Extended unit_work =
        gpr::extended::WorkingPrecision<Extended>::unitRoundoff();
    const Extended n_ext = static_cast<Extended>(n);
    const Extended r_ext = static_cast<Extended>(rk);
    const Extended nr_order = n_ext + r_ext + 4.0L;
    const Extended sum_order = n_ext + r_ext + 4.0L;
    if (!(nr_order * unit_work < Extended(1)) ||
        !(sum_order * unit_work < Extended(1))) {
        throw BorderedVarianceError(
            "the bordered covariance order exceeds unit roundoff resolution");
    }
    const Extended gamma_r_work =
        (rk > 0) ? (r_ext * unit_work) / (Extended(1) - r_ext * unit_work)
                 : Extended(0);
    const Extended gamma_nr_work =
        (nr_order * unit_work) / (Extended(1) - nr_order * unit_work);
    const Extended gamma_sum_work =
        (sum_order * unit_work) / (Extended(1) - sum_order * unit_work);

    const Extended w_lo =
        (sigma2 > 0.0) ? (Extended(1) / sigma2_ext) : Extended(0);

    Eigen::MatrixXd rhs_projected;
    const Eigen::MatrixXd* rhs_effective = &rhs;
    if (bordered_deflation_) {
        rhs_projected = bordered_deflation_->projectRows(rhs);
        rhs_effective = &rhs_projected;
    }

    for (Eigen::Index column = 0; column < rhs.cols(); ++column) {
        const Extended prior = static_cast<Extended>(prior_diag(column));
        const ExtendedVector k_vec =
            rhs_effective->col(column).cast<Extended>();
        const Extended k_norm = k_vec.norm();

        ExtendedVector y_q(rk), w_q(rk), alpha(rk);
        ExtendedVector k_perp = k_vec;
        Extended q_k_perp = 0.0L;
        ExtendedVector v_q = ExtendedVector::Zero(n);
        if (rk > 0) {
            y_q = factor->Q.transpose() * k_vec;
            k_perp.noalias() -= factor->Q * y_q;
            const ExtendedVector dy = factor->Q.transpose() * k_perp;
            k_perp.noalias() -= factor->Q * dy;
            y_q += dy;
            q_k_perp = (factor->Q.transpose() * k_perp).norm();

            w_q = y_q;
            rm_cache->Rm.transpose()
                .template triangularView<Eigen::Lower>()
                .solveInPlace(w_q);
            alpha = w_q;
            rm_cache->Rm.template triangularView<Eigen::Upper>().solveInPlace(
                alpha);
            v_q = -(factor->Q * alpha);
        }

        const Extended k_perp_norm2 = k_perp.squaredNorm();
        const Extended k_perp_norm = workingSqrt(k_perp_norm2);
        const ExtendedVector v_perp = -w_lo * k_perp;
        const Extended w_perp2 = w_lo * k_perp_norm2;
        const ExtendedVector v = v_q + v_perp;

        Extended schur = prior;
        Extended correction = 0.0L;
        auto neumaier_add = [&](const Extended term) {
            const Extended next = schur + term;
            correction += workingAbs(schur) >= workingAbs(term)
                              ? (schur - next) + term
                              : (term - next) + schur;
            schur = next;
        };
        if (rk > 0) {
            for (Eigen::Index row = 0; row < rk; ++row)
                neumaier_add(-w_q(row) * w_q(row));
        }
        if (w_perp2 > 0.0L) neumaier_add(-w_perp2);
        schur += correction;
        if (!workingIsFinite(schur)) {
            throw BorderedVarianceError(
                "the bordered covariance is not positive semidefinite");
        }

        const Extended y_q_norm = (rk > 0) ? y_q.norm() : Extended(0);
        const Extended w_q_norm = (rk > 0) ? w_q.norm() : Extended(0);
        const Extended alpha_norm = (rk > 0) ? alpha.norm() : Extended(0);
        const Extended v_norm2 = v.squaredNorm();
        const Extended v_norm = workingSqrt(v_norm2);

        const Extended rho_split = Extended(2) * gamma_nr_work *
                                   (k_norm + factor->q_norm_f * y_q_norm);
        const Extended delta_y =
            (rk > 0) ? gamma_r_work * (rm_cache->Rm.transpose().cwiseAbs() *
                                       w_q.cwiseAbs())
                                          .norm()
                     : Extended(0);
        const Extended delta_w =
            (rk > 0) ? gamma_r_work *
                           (rm_cache->Rm.cwiseAbs() * alpha.cwiseAbs()).norm()
                     : Extended(0);
        const Extended rho_solve = rm_cache->rm_norm_2 * delta_w + delta_y;

        const Extended e_split_q = directedUpper(
            Extended(2) *
                (gamma_nr_work * factor->q_norm_f * k_norm * alpha_norm +
                 rho_split * (alpha_norm + w_lo * k_perp_norm) +
                 w_lo * y_q_norm * q_k_perp),
            kESplitQOps);
        const Extended e_solve_q = directedUpper(
            Extended(2) * delta_y * alpha_norm + delta_w * delta_w +
                rm_cache->rm_residual * alpha_norm * alpha_norm,
            kESolveQOps);
        const Extended qt_v_err = directedUpper(
            factor->q_orth_res * alpha_norm + w_lo * q_k_perp, kQtVErrOps);
        const Extended e_orth_q = directedUpper(
            factor->r_norm_f2 * qt_v_err *
                    (Extended(2) * alpha_norm + qt_v_err) +
                sigma2_ext * (factor->q_orth_res * alpha_norm * alpha_norm +
                              Extended(2) * w_lo * alpha_norm * q_k_perp),
            kEOrthQOps);
        const Extended e_sum = directedUpper(
            gamma_sum_work * (prior + w_q_norm * w_q_norm + w_perp2), kESumOps);
        const Extended e_kernel =
            directedUpper(factor->eps_k * v_norm2, kEKernelOps);
        const Extended e_q_hi = directedUpper(
            e_split_q + e_solve_q + e_orth_q + e_sum + e_kernel, kEQHiSumOps);

        // sigma^2 > 0 absorbs the complement into Rm. At sigma^2 = 0 the
        // complement is the exact null component and stays in the residual.
        const Extended r_perp = (sigma2 > 0.0) ? Extended(0) : k_perp_norm;
        const Extended r_norm = directedUpper(
            rho_split +
                factor->q_norm_2 *
                    (rho_solve + rm_cache->rm_residual * alpha_norm +
                     factor->r_norm_f2 *
                         (factor->q_orth_res * alpha_norm + w_lo * q_k_perp)) +
                r_perp + factor->eps_k * v_norm,
            kRNormOps);
        const Extended r2 = directedUpper(r_norm * r_norm, kSquareOps);
        const Extended e_res = directedUpper(r2 / rm_cache->mu_min, kResDivOps);
        const Extended e_lower = directedUpper(e_q_hi + e_res, kELowerAddOps);
        const Extended e_upper = e_q_hi;
        if (!workingIsFinite(e_lower) || !workingIsFinite(e_upper)) {
            throw BorderedVarianceError(
                "the bordered variance error bound is not finite");
        }

        Extended raw_lo = schur - e_lower;
        Extended raw_hi = schur + e_upper;
        if (!workingIsFinite(raw_lo) || !workingIsFinite(raw_hi)) {
            throw BorderedVarianceError(
                "the bordered variance interval is not finite");
        }
        if (sign == BorderedSchurSign::ClampNegative) {
            if (!(raw_hi >= Extended(0))) {
                throw BorderedVarianceError(
                    "the bordered variance upper bound is negative");
            }
            if (raw_lo < Extended(0)) raw_lo = Extended(0);
        }
        const double lo = gpr::extended::roundDownToDouble(raw_lo);
        const double hi = gpr::extended::roundUpToDouble(raw_hi);
        if (!(hi >= lo)) {
            throw BorderedVarianceError(
                "bordered variance interval endpoints are inconsistent");
        }
        intervals[static_cast<std::size_t>(column)] = {lo, hi};
    }
    return intervals;
}

Eigen::VectorXd StableBasisND::noisyInverseDiagonal(double sigma2) const
{
    // Same regularized operator as the mean path: every mean, logdet,
    // and LOO route floors sigma2 through conditionFlooredSigma2; a raw
    // sigma2 here yields moments of a DIFFERENT posterior (systematic
    // overconfidence exactly when the floor is active).
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    if (Psi_.rows() == 0 || Psi_.cols() != Sr_.size() || !(sigma2 > 0.0)) {
        return Eigen::VectorXd();
    }

    const Eigen::ArrayXd shrink =
        Sr_.array().square() / (Sr_.array().square() + sigma2);
    // diag_i = sum_j psi_ij^2/(s_j^2 + sigma2) + w_c (1 - sum_j psi_ij^2),
    // w_c the complement weight (1/sigma2 when nothing above the resolution
    // cutoff was dropped). Leave-one-out scores and the variance
    // calibration pair this diagonal with alpha from solveNoisy, so both
    // carry the mean-path weight of one (K + sigma2 I)^-1; joint posterior
    // covariance uses covarianceComplementWeight.
    const double w_c = complementWeight(sigma2);
    const bool use_noisy =
        hasNoisyEigenvalues() && noisy_eigvals_.size() == Psi_.cols();
    Eigen::VectorXd diag = Eigen::VectorXd::Constant(Psi_.rows(), w_c);
    for (Eigen::Index j = 0; j < Psi_.cols(); ++j) {
        const double mu =
            use_noisy ? noisy_eigvals_(j) : Sr_(j) * Sr_(j) + sigma2;
        const double inv_noisy = 1.0 / mu;
        diag.array() += (inv_noisy - w_c) * Psi_.col(j).array().square();
    }
    return diag;
}

Eigen::VectorXd StableBasisND::noisyInverseDiagonalEntries(
    const Eigen::VectorXi& rows, double sigma2) const
{
    // Floored identically to noisyInverseDiagonal; the two must describe
    // the same posterior or a caller mixing them sees two noise models.
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    if (Psi_.rows() == 0 || Psi_.cols() != Sr_.size() || !(sigma2 > 0.0)) {
        return Eigen::VectorXd();
    }

    const Eigen::ArrayXd shrink =
        Sr_.array().square() / (Sr_.array().square() + sigma2);
    const double inv_sigma2 = 1.0 / sigma2;
    const double w_c = complementWeight(sigma2);
    const bool use_noisy =
        hasNoisyEigenvalues() && noisy_eigvals_.size() == Psi_.cols();
    Eigen::VectorXd out(rows.size());
    for (Eigen::Index r = 0; r < rows.size(); ++r) {
        const Eigen::Index row = rows(r);
        if (row < 0 || row >= Psi_.rows()) {
            out(r) = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double value = w_c;
        for (Eigen::Index j = 0; j < Psi_.cols(); ++j) {
            const double mu =
                use_noisy ? noisy_eigvals_(j) : Sr_(j) * Sr_(j) + sigma2;
            const double inv_noisy = 1.0 / mu;
            value += (inv_noisy - w_c) * Psi_(row, j) * Psi_(row, j);
        }
        (void)inv_sigma2;
        (void)shrink;
        out(r) = value;
    }
    return out;
}

double StableBasisND::leaveOneOutNegativeLogPredictiveDensity(
    const Eigen::VectorXd& y, double sigma2) const
{
    if (y.size() != Psi_.rows() || !(sigma2 > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const Eigen::VectorXd alpha = solveNoisy(y, sigma2);
    const Eigen::VectorXd inv_diag = noisyInverseDiagonal(sigma2);
    if (alpha.size() != y.size() || inv_diag.size() != y.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double nlp = 0.0;
    const double log_two_pi = std::log(2.0 * std::acos(-1.0));
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        const double q = inv_diag(i);
        if (!(q > 0.0) || !std::isfinite(q) || !std::isfinite(alpha(i))) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        nlp += 0.5 * (log_two_pi - std::log(q) + alpha(i) * alpha(i) / q);
    }
    return nlp;
}

bool looCalibrationIsUnityFromCholeskyDiagonal(const Eigen::VectorXd& alpha,
                                               const Eigen::VectorXd& diagonal)
{
    if (alpha.size() < 2 || alpha.size() != diagonal.size()) return false;
    // q_i = ||L^-1 e_i||^2 >= 1 / L_ii^2 gives
    // alpha_i^2 / q_i <= (alpha_i L_ii)^2. A strict majority below the
    // chi-square median bounds both middle entries for an even sample.
    // The margin keeps a rounded score at the boundary inconclusive.
    constexpr double kChiSquare1Median = 0.4549364231195727;
    const double limit = std::sqrt(kChiSquare1Median) *
                         (1.0 - 128.0 * std::numeric_limits<double>::epsilon());
    Eigen::Index below = 0;
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        if (!std::isfinite(alpha(i)) || !std::isfinite(diagonal(i)) ||
            !(diagonal(i) > 0.0))
            return false;
        if (std::abs(alpha(i)) * diagonal(i) < limit) ++below;
    }
    return below > alpha.size() / 2;
}

double looVarianceCalibrationFactor(const Eigen::VectorXd& alpha,
                                    const Eigen::VectorXd& inv_diag)
{
    // z_i^2 = alpha_i^2 / q_i with alpha = (K + sigma2 I)^-1 y and
    // q_i = [(K + sigma2 I)^-1]_ii is the squared leave-one-out z-score of
    // row i (Sundararajan-Keerthi). A calibrated posterior has z_i marginally
    // standard normal, so z_i^2 ~ chi-square(1) with population median
    // Phi^-1(0.75)^2 = 0.4549364231195727 (a distributional constant). The
    // factor is the median z^2 over that reference; calibrated or
    // under-confident models (c <= 1) are left untouched. Backend-independent
    // on purpose: the dense Cholesky and the HS-SVD dual basis must report
    // the same calibrated variance for the same data.
    if (alpha.size() < 2 || alpha.size() != inv_diag.size()) return 1.0;
    std::vector<double> z2;
    z2.reserve(static_cast<std::size_t>(alpha.size()));
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        const double q = inv_diag(i);
        if (!(q > 0.0) || !std::isfinite(q) || !std::isfinite(alpha(i)))
            return 1.0;
        z2.push_back(alpha(i) * alpha(i) / q);
    }
    std::sort(z2.begin(), z2.end());
    const std::size_t n = z2.size();
    const double median_z2 =
        (n % 2 == 1) ? z2[n / 2] : 0.5 * (z2[n / 2 - 1] + z2[n / 2]);
    constexpr double kChiSquare1Median = 0.4549364231195727;
    const double c = median_z2 / kChiSquare1Median;
    return (std::isfinite(c) && c > 1.0) ? c : 1.0;
}

double StableBasisND::computeVarianceCalibrationFactor(const Eigen::VectorXd& y,
                                                       double sigma2) const
{
    if (y.size() < 2 || y.size() != Psi_.rows()) return 1.0;
    const Eigen::VectorXd alpha = solveNoisy(y, sigma2);
    const Eigen::VectorXd q = noisyInverseDiagonal(sigma2);
    return looVarianceCalibrationFactor(alpha, q);
}

Eigen::VectorXd StableBasisND::noisyInverseSandwichDiagonal(
    const Eigen::MatrixXd& dK, double sigma2) const
{
    // Same regularized operator as the mean path: every mean, logdet,
    // and LOO route floors sigma2 through conditionFlooredSigma2; a raw
    // sigma2 here yields moments of a DIFFERENT posterior (systematic
    // overconfidence exactly when the floor is active).
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    if (Psi_.rows() == 0 || Psi_.cols() != Sr_.size() || !(sigma2 > 0.0) ||
        dK.rows() != Psi_.rows() || dK.cols() != Psi_.rows()) {
        return Eigen::VectorXd();
    }

    // Differentiate the same operator as noisyInverseDiagonal.
    const bool use_noisy =
        hasNoisyEigenvalues() && noisy_eigvals_.size() == Psi_.cols();
    const Eigen::ArrayXd mu =
        use_noisy ? Eigen::ArrayXd(noisy_eigvals_.array())
                  : Eigen::ArrayXd(Sr_.array().square() + sigma2);
    const double q = complementWeight(sigma2);
    const Eigen::ArrayXd d = mu.inverse() - q;
    const Eigen::MatrixXd H = Psi_ * d.matrix().asDiagonal();
    const Eigen::MatrixXd gram = Psi_.transpose() * dK * Psi_;
    const Eigen::VectorXd left =
        (H.array() * (dK.transpose() * Psi_).array()).rowwise().sum();
    const Eigen::VectorXd right =
        ((dK * H).array() * Psi_.array()).rowwise().sum();
    const Eigen::VectorXd low_rank =
        ((H * gram).array() * H.array()).rowwise().sum();
    return (q * q) * dK.diagonal() + q * (left + right) + low_rank;
}

double
StableBasisND::leaveOneOutNegativeLogPredictiveDensityDirectionalDerivative(
    const Eigen::VectorXd& y, double sigma2, const Eigen::MatrixXd& dK) const
{
    if (y.size() != Psi_.rows() || !(sigma2 > 0.0) ||
        dK.rows() != Psi_.rows() || dK.cols() != Psi_.rows()) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const Eigen::VectorXd alpha = solveNoisy(y, sigma2);
    const Eigen::VectorXd inv_diag = noisyInverseDiagonal(sigma2);
    const Eigen::VectorXd dalpha = -solveNoisy(dK * alpha, sigma2);
    const Eigen::VectorXd dq = -noisyInverseSandwichDiagonal(dK, sigma2);
    if (alpha.size() != y.size() || inv_diag.size() != y.size() ||
        dalpha.size() != y.size() || dq.size() != y.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double derivative = 0.0;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        const double q = inv_diag(i);
        if (!(q > 0.0) || !std::isfinite(q) || !std::isfinite(alpha(i)) ||
            !std::isfinite(dalpha(i)) || !std::isfinite(dq(i))) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        derivative +=
            0.5 * ((-1.0 / q - alpha(i) * alpha(i) / (q * q)) * dq(i) +
                   2.0 * alpha(i) * dalpha(i) / q);
    }
    return derivative;
}

Eigen::MatrixXd StableBasisND::noisyInverse(double sigma2) const
{
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    // (K+sigma2 I)^-1 = q I + Psi diag(1/mu - q) Psi^T, with q the
    // complement weight solveNoisy and noisyInverseDiagonal use.
    const Eigen::Index n = Psi_.rows();
    if (n == 0 || Psi_.cols() != Sr_.size() || !(sigma2 > 0.0)) {
        return Eigen::MatrixXd();
    }
    const bool use_noisy =
        hasNoisyEigenvalues() && noisy_eigvals_.size() == Psi_.cols();
    const Eigen::ArrayXd mu =
        use_noisy ? Eigen::ArrayXd(noisy_eigvals_.array())
                  : Eigen::ArrayXd(Sr_.array().square() + sigma2);
    const double q = complementWeight(sigma2);
    const Eigen::ArrayXd d = mu.inverse() - q;
    Eigen::MatrixXd inv = Eigen::MatrixXd::Identity(n, n) * q;
    inv.noalias() += Psi_ * d.matrix().asDiagonal() * Psi_.transpose();
    return inv;
}

double StableBasisND::leaveOneOutNegativeLogPredictiveDensityGrouped(
    const Eigen::VectorXd& y, double sigma2,
    const std::vector<std::vector<Eigen::Index>>& groups) const
{
    if (y.size() != Psi_.rows() || !(sigma2 > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::VectorXd alpha = solveNoisy(y, sigma2);
    if (alpha.size() != y.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    // Block-diagonal of (K+sigma2 I)^-1 WITHOUT forming the dense n x n
    // inverse. noisyInverse() = q I + Psi diag(d) Psi^T, d = 1/mu - q;
    // q = 0 for a full basis and 1/s otherwise.
    // grouped LOO needs only the b x b diagonal blocks Cinv_BB, so build each
    // directly from the b x r rows of Psi: Cinv_BB = q I_b + Psi_B diag(d)
    // Psi_B^T. This is O(sum_B b^2 r) with no O(n^2 r) inverse assembly and no
    // O(n^2) storage.
    const double sig_f = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    const Eigen::Index rrank = Sr_.size();
    if (Psi_.rows() != y.size() || Psi_.cols() != rrank || !(sig_f > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::ArrayXd mu =
        hasNoisyEigenvalues() ? Eigen::ArrayXd(noisy_eigvals_.array())
                              : Eigen::ArrayXd(Sr_.array().square() + sig_f);
    // The complement weight is the one solveNoisy gives alpha, so the block
    // inverse and the weights describe one and the same (K + sigma2 I)^-1.
    const double q = complementWeight(sig_f);
    const Eigen::ArrayXd d = mu.inverse() - q;
    const double log_two_pi = std::log(2.0 * std::acos(-1.0));
    double nlp = 0.0;
    for (const auto& g: groups) {
        const Eigen::Index b = static_cast<Eigen::Index>(g.size());
        if (b <= 0) continue;
        Eigen::MatrixXd PB(b, rrank);  // Psi rows for this block
        Eigen::VectorXd aB(b);
        for (Eigen::Index r = 0; r < b; ++r) {
            const Eigen::Index idx = g[static_cast<size_t>(r)];
            if (idx < 0 || idx >= alpha.size())
                return std::numeric_limits<double>::quiet_NaN();
            aB(r) = alpha(idx);
            PB.row(r) = Psi_.row(idx);
        }
        Eigen::MatrixXd M =
            (PB * d.matrix().asDiagonal()) * PB.transpose();  // low-rank part
        M.diagonal().array() += q;
        // Condition-floor ridge: a redundant geometry block makes Cinv_BB
        // near-singular so its inverse (the LOO predictive covariance) blows up
        // and the score/gradient go pathological (the 19/24 divergence). Floor
        // the smallest eigenvalue at max_diag*sqrt(eps) so cond(M) <=
        // 1/sqrt(eps).
        const double ridge =
            std::sqrt(std::numeric_limits<double>::epsilon()) *
            std::max(1e-300, M.diagonal().cwiseAbs().maxCoeff());
        M.diagonal().array() += ridge;
        const Eigen::LDLT<Eigen::MatrixXd> ldlt(M);
        if (ldlt.info() != Eigen::Success ||
            (ldlt.vectorD().array() <= 0.0).any())
            return std::numeric_limits<double>::quiet_NaN();
        const Eigen::VectorXd Sa = ldlt.solve(aB);  // (Cinv_BB)^-1 alpha_B
        const double logdetM = ldlt.vectorD().array().log().sum();
        const double quad = aB.dot(Sa);
        if (!std::isfinite(logdetM) || !std::isfinite(quad))
            return std::numeric_limits<double>::quiet_NaN();
        nlp += 0.5 * (static_cast<double>(b) * log_two_pi - logdetM + quad);
    }
    return nlp;
}

double StableBasisND::
    leaveOneOutNegativeLogPredictiveDensityGroupedDirectionalDerivative(
        const Eigen::VectorXd& y, double sigma2, const Eigen::MatrixXd& dK,
        const std::vector<std::vector<Eigen::Index>>& groups) const
{
    if (y.size() != Psi_.rows() || !(sigma2 > 0.0) ||
        dK.rows() != Psi_.rows() || dK.cols() != Psi_.rows()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double sig_f = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    const Eigen::Index rrank = Sr_.size();
    const Eigen::VectorXd alpha = solveNoisy(y, sigma2);
    if (alpha.size() != y.size() || Psi_.rows() != y.size() ||
        Psi_.cols() != rrank || !(sig_f > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    // The value is the objective of the truncated kernel K_r = P S^2 P^T
    // (P = Psi): a dropped direction carries no kernel variance at any
    // theta, so the kernel derivative it sees is dK with its dropped-dropped
    // block removed,
    //   dK_r = dK - Q dK Q = R P^T + P R^T + P G P^T,
    // with G = P^T dK P (r x r) and R = dK P - P G = Q dK P (n x r), the
    // coupling of the retained modes into the complement. R is formed as a
    // residual, so a structurally null direction contributes rounding of dK
    // and not a q-weighted copy of it.
    //
    // Cinv = q I + P D P^T with D = 1/mu - q, so Cinv P = P diag(1/mu) and
    // Cinv R = q R (P^T R = 0). The sandwich S = Cinv dK_r Cinv is then
    //   S = P Minv G Minv P^T + q (R Minv P^T + P Minv R^T),
    // whose block S_BB follows from the b x r rows of P and R. The dense
    // form q^2 dK_BB + q[(dK P)_B D P_B^T + sym] + P_B D G D P_B^T is equal
    // in exact arithmetic and cancels q^2 |dK| against itself, which at
    // q = 1/sigma2 and a collapsed length scale leaves no digits.
    const double q = complementWeight(sig_f);
    const Eigen::ArrayXd mu =
        hasNoisyEigenvalues() ? Eigen::ArrayXd(noisy_eigvals_.array())
                              : Eigen::ArrayXd(Sr_.array().square() + sig_f);
    const Eigen::VectorXd minv = mu.inverse().matrix();
    const Eigen::VectorXd dvec = (mu.inverse() - q).matrix();
    const Eigen::MatrixXd dKP = dK * Psi_;             // n x r
    const Eigen::MatrixXd G = Psi_.transpose() * dKP;  // r x r
    const Eigen::MatrixXd R = dKP - Psi_ * G;          // n x r
    // dK_r alpha = R z + P (G z + R^T alpha), z = P^T alpha.
    const Eigen::VectorXd z = Psi_.transpose() * alpha;
    const Eigen::VectorXd u = R * z + Psi_ * (G * z + R.transpose() * alpha);
    const Eigen::VectorXd dalpha = -solveNoisy(u, sigma2);
    if (dalpha.size() != y.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::MatrixXd MinvGMinv =
        minv.asDiagonal() * G * minv.asDiagonal();  // r x r
    double deriv = 0.0;
    for (const auto& g: groups) {
        const Eigen::Index b = static_cast<Eigen::Index>(g.size());
        if (b <= 0) continue;
        Eigen::MatrixXd PB(b, rrank), RB(b, rrank);
        Eigen::VectorXd aB(b), daB(b);
        for (Eigen::Index r = 0; r < b; ++r) {
            const Eigen::Index gr = g[static_cast<size_t>(r)];
            if (gr < 0 || gr >= alpha.size())
                return std::numeric_limits<double>::quiet_NaN();
            aB(r) = alpha(gr);
            daB(r) = dalpha(gr);
            PB.row(r) = Psi_.row(gr);
            RB.row(r) = R.row(gr);
        }
        Eigen::MatrixXd M = (PB * dvec.asDiagonal()) * PB.transpose();
        M.diagonal().array() += q;                              // Cinv_BB
        const Eigen::MatrixXd PBMinv = PB * minv.asDiagonal();  // b x r
        const Eigen::MatrixXd cross = RB * PBMinv.transpose();  // b x b
        const Eigen::MatrixXd dM =
            -(PB * MinvGMinv * PB.transpose() +
              q * (cross + cross.transpose()));  // = -S_BB
        // Same condition-floor ridge as the value (treated as a constant in
        // theta -- the ridge is O(sqrt(eps)) so its dtheta term is negligible).
        const double ridge =
            std::sqrt(std::numeric_limits<double>::epsilon()) *
            std::max(1e-300, M.diagonal().cwiseAbs().maxCoeff());
        M.diagonal().array() += ridge;
        const Eigen::LDLT<Eigen::MatrixXd> ldlt(M);
        if (ldlt.info() != Eigen::Success ||
            (ldlt.vectorD().array() <= 0.0).any())
            return std::numeric_limits<double>::quiet_NaN();
        const Eigen::MatrixXd Sig = ldlt.solve(Eigen::MatrixXd::Identity(b, b));
        const Eigen::VectorXd Sa = Sig * aB;  // Sigma alpha_B
        // d(-logdet M) = -tr(Sigma dM)
        const double dlogdet = -(Sig * dM).trace();
        // d(alpha_B^T Sigma alpha_B) = 2 alpha_B^T Sigma dalpha_B
        //                              - (Sigma alpha_B)^T dM (Sigma alpha_B)
        const double dquad = 2.0 * Sa.dot(daB) - Sa.dot(dM * Sa);
        if (!std::isfinite(dlogdet) || !std::isfinite(dquad))
            return std::numeric_limits<double>::quiet_NaN();
        deriv += 0.5 * (dlogdet + dquad);
    }
    return deriv;
}

double StableBasisND::logDetNoisy(double sigma2) const
{
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    // eigenvalues of K+sigma2 I: S_i^2+sigma2 (i<rank), sigma2 (the rest).
    // The noisy-objective path stores mu_i = eig(K+sigma2 I) directly (no mode
    // dropped, rank == nobs), so sum log(mu_i) is the exact log-determinant.
    const Eigen::Index nobs = Psi_.rows();
    if (hasNoisyEigenvalues()) {
        if (noisy_eigvals_.size() != nobs ||
            !(noisy_eigvals_.array() > 0.0).all() ||
            !noisy_eigvals_.allFinite()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return noisy_eigvals_.array().log().sum();
    }
    double ld = (Sr_.array().square() + sigma2).log().sum();
    ld += static_cast<double>(nobs - rank_) * std::log(sigma2);
    return ld;
}

Eigen::VectorXd StableBasisND::posteriorMeanWeights(
    const Eigen::VectorXd& alpha) const
{
    if (alpha.size() != Psi_.rows() || !std::isfinite(dropped_s2_max_))
        throw std::invalid_argument(
            "posterior mean weights do not match the stable basis");
    if (!linalg::stablePosteriorVarianceEnabled() || dropped_s2_max_ > 0.0 ||
        Psi_.cols() == Psi_.rows())
        return alpha;
    Eigen::VectorXd coefficients = Psi_.transpose() * alpha;
    coefficients += Psi_.transpose() * (alpha - Psi_ * coefficients);
    return Psi_ * coefficients;
}

Eigen::VectorXd StableBasisND::posteriorMeanEnergy(
    const Eigen::MatrixXd& Xstar, const Eigen::VectorXd& alpha) const
{
    // mu(x*) = k*(x*)^T alpha, k*(x*) = A(x*) A_train^T, so
    //   mu(x*) = A_E(x*) (A_train^T alpha).
    Eigen::MatrixXd A_E;
    std::vector<Eigen::MatrixXd> A_g;
    designAt(Xstar, A_E, A_g);
    const Eigen::VectorXd v =
        A_train_.transpose() * posteriorMeanWeights(alpha);  // N
    return A_E * v;
}

Eigen::MatrixXd StableBasisND::posteriorMeanGradient(
    const Eigen::MatrixXd& Xstar, const Eigen::VectorXd& alpha) const
{
    Eigen::MatrixXd A_E;
    std::vector<Eigen::MatrixXd> A_g;
    designAt(Xstar, A_E, A_g);
    const Eigen::VectorXd v =
        A_train_.transpose() * posteriorMeanWeights(alpha);  // N
    Eigen::MatrixXd G(Xstar.rows(), dim_);
    for (int j = 0; j < dim_; ++j)
        G.col(j) = A_g[j] * v;
    return G;
}

bool stabilizePosteriorCovariance(Eigen::MatrixXd& covariance)
{
    if (covariance.rows() != covariance.cols() || !covariance.allFinite())
        return false;
    const Eigen::VectorXd diagonal = covariance.diagonal();
    if ((diagonal.array() < 0.0).any()) return false;
    if (covariance.rows() <= 1) return true;

    // sqrt(d_i * d_j) overflows when both marginals are large even though
    // the geometric mean is finite. Scaling each square root keeps that
    // product inside the finite range.
    const auto geometric_mean = [](double left, double right) noexcept {
        if (!(left > 0.0) || !(right > 0.0)) return 0.0;
        return std::sqrt(left) * std::sqrt(right);
    };

    // Finiteness and positive-semidefiniteness are decided before any clamp.
    // Clamping an overflowing ratio to +/-1, or dropping a large negative
    // eigenvalue, hides an input that is not a covariance. A negative
    // eigenvalue inside the backward-error allowance is the rounding of a
    // singular posterior; only that one is projected onto the PSD cone.
    // The grouped LOO ridge floors a near-null eigenvalue at scale*sqrt(eps),
    // so a retained block has cond <= 1/sqrt(eps). A cancelled correlation
    // entry is then wrong by at most cond*eps = sqrt(eps), measured on the
    // unit scale of a correlation. An entrywise perturbation of that size
    // has Frobenius norm at most n*sqrt(eps), and Weyl's inequality moves an
    // eigenvalue by at most that. The allowance is therefore
    // c*n*eps*||R|| with c = 1/sqrt(eps) and ||R|| = 1. A computed entry
    // outside [-1, 1] is the defect, so ||R|| does not grow with it. The
    // congruence by sqrt(diagonal) then preserves the cancellation-free
    // marginal variances.
    Eigen::MatrixXd correlation =
        Eigen::MatrixXd::Identity(covariance.rows(), covariance.cols());
    for (Eigen::Index column = 0; column < covariance.cols(); ++column) {
        for (Eigen::Index row = 0; row < column; ++row) {
            const double scale =
                geometric_mean(diagonal(row), diagonal(column));
            if (!std::isfinite(scale)) return false;
            double value = 0.0;
            if (!(scale > 0.0)) {
                if (covariance(row, column) != 0.0) return false;
            } else {
                value = covariance(row, column) / scale;
                if (!std::isfinite(value)) return false;
            }
            correlation(row, column) = value;
            correlation(column, row) = value;
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(correlation);
    if (solver.info() != Eigen::Success) return false;
    const Eigen::VectorXd raw_eigenvalues = solver.eigenvalues();
    if (!raw_eigenvalues.allFinite()) return false;
    const double eps = std::numeric_limits<double>::epsilon();
    const double rows = static_cast<double>(correlation.rows());
    // ||R|| is the unit scale of a correlation, not the largest entry.
    constexpr double correlation_norm = 1.0;
    const double backward_constant = 1.0 / std::sqrt(eps);
    const double tolerance = backward_constant * rows * eps * correlation_norm;
    if (!std::isfinite(tolerance) ||
        !(raw_eigenvalues.minCoeff() >= -tolerance))
        return false;
    const Eigen::VectorXd eigenvalues = raw_eigenvalues.cwiseMax(0.0);
    correlation = solver.eigenvectors() * eigenvalues.asDiagonal() *
                  solver.eigenvectors().transpose();
    const Eigen::VectorXd norm =
        correlation.diagonal().cwiseMax(0.0).cwiseSqrt();
    if ((norm.array() <= 0.0).any()) return false;
    Eigen::MatrixXd stabilized = covariance;
    for (Eigen::Index column = 0; column < stabilized.cols(); ++column) {
        for (Eigen::Index row = 0; row < column; ++row) {
            const double norm_scale = norm(row) * norm(column);
            if (!(norm_scale > 0.0) || !std::isfinite(norm_scale)) return false;
            const double rho =
                std::clamp(correlation(row, column) / norm_scale, -1.0, 1.0);
            const double scale =
                geometric_mean(diagonal(row), diagonal(column));
            if (!std::isfinite(scale) || !std::isfinite(rho)) return false;
            stabilized(row, column) = rho * scale;
            stabilized(column, row) = stabilized(row, column);
            if (!std::isfinite(stabilized(row, column))) return false;
        }
    }
    stabilized.diagonal() = diagonal;
    if (!stabilized.allFinite()) return false;
    covariance = stabilized;
    return true;
}

Eigen::VectorXd StableBasisND::posteriorVarianceDiagonal(
    const Eigen::MatrixXd& cross, const Eigen::VectorXd& prior,
    double sigma2) const
{
    sigma2 = varianceFlooredSigma2(Sr_, sigma2, Psi_.rows());
    if (cross.rows() != Psi_.rows() || prior.size() != cross.cols() ||
        Psi_.cols() != Sr_.size())
        throw linalg::StableVarianceError(
            "stable posterior variance: cross covariance does not match the "
            "stable basis");
    if (!(sigma2 > 0.0) || !std::isfinite(sigma2))
        throw linalg::StableVarianceError(
            "stable posterior variance: noise floor is not finite and "
            "positive");

    Eigen::MatrixXd projected, residual;
    projectOntoStableBasis(Psi_, cross, projected, residual);
    // A complement whose spectrum is below the eigensolver's backward-error
    // threshold is the null space of the retained model. Its cross residual
    // is projection roundoff and belongs in the unresolved prior tail; do not
    // divide it by an invented signal eigenvalue.
    if (!std::isfinite(dropped_s2_max_))
        throw linalg::StableVarianceError(
            "stable posterior variance: complement eigenvalue is not "
            "finite");
    const bool use_complement = dropped_s2_max_ > 0.0;
    const double complement_eigenvalue = covarianceComplementEigenvalue();
    Eigen::VectorXd variance(prior.size());
    for (Eigen::Index column = 0; column < cross.cols(); ++column) {
        linalg::ExactSum local_prior;
        local_prior.add(prior(column));
        variance(column) = nonnegativeEigenmodeVariance(
            projected.col(column), residual.col(column), Sr_, sigma2,
            complement_eigenvalue, use_complement, local_prior);
    }
    return variance;
}

Eigen::MatrixXd StableBasisND::posteriorCovariance(const Eigen::MatrixXd& cross,
                                                   const Eigen::MatrixXd& prior,
                                                   double sigma2) const
{
    if (prior.rows() != prior.cols() || prior.rows() != cross.cols())
        throw linalg::StableVarianceError(
            "stable posterior covariance: prior and query columns disagree");
    const Eigen::VectorXd diagonal =
        posteriorVarianceDiagonal(cross, prior.diagonal(), sigma2);
    sigma2 = varianceFlooredSigma2(Sr_, sigma2, Psi_.rows());

    Eigen::MatrixXd projected, residual;
    projectOntoStableBasis(Psi_, cross, projected, residual);
    Eigen::MatrixXd retained = projected;
    for (Eigen::Index mode = 0; mode < Sr_.size(); ++mode) {
        if (!(Sr_(mode) > 0.0) || !std::isfinite(Sr_(mode)))
            throw linalg::StableVarianceError(
                "stable posterior covariance: retained singular value is not "
                "finite and positive");
        retained.row(mode) /= Sr_(mode);
    }
    if (!std::isfinite(dropped_s2_max_))
        throw linalg::StableVarianceError(
            "stable posterior covariance: complement eigenvalue is not "
            "finite");
    const bool use_complement = dropped_s2_max_ > 0.0;
    Eigen::MatrixXd complement;
    if (use_complement) {
        complement = residual / std::sqrt(dropped_s2_max_);
    }

    // For each pair, combine the unresolved-tail subtraction and the
    // noise-damped retained terms in one exact accumulator:
    //   T_ij = K_ij - sum_m c_mi c_mj,
    //   C_ij = T_ij + sum_m sigma2/(s_m^2+sigma2) c_mi c_mj.
    // The diagonal is the explicitly nonnegative form; sharing these exact
    // pair reductions keeps the surrounding covariance and every linear
    // action consistent with it.
    Eigen::MatrixXd covariance(prior.rows(), prior.cols());
    for (Eigen::Index column = 0; column < prior.cols(); ++column) {
        for (Eigen::Index row = 0; row < column; ++row) {
            linalg::ExactSum value;
            value.add(prior(row, column));
            for (Eigen::Index mode = 0; mode < Sr_.size(); ++mode) {
                value.addProduct(-retained(mode, row), retained(mode, column));
                const double s2 = Sr_(mode) * Sr_(mode);
                value.addTripleProduct(retained(mode, row),
                                       retained(mode, column),
                                       sigma2 / (s2 + sigma2));
            }
            if (use_complement) {
                const double attenuation = sigma2 / (dropped_s2_max_ + sigma2);
                for (Eigen::Index mode = 0; mode < complement.rows(); ++mode) {
                    value.addProduct(-complement(mode, row),
                                     complement(mode, column));
                    value.addTripleProduct(complement(mode, row),
                                           complement(mode, column),
                                           attenuation);
                }
            }
            covariance(row, column) = value.value();
            covariance(column, row) = covariance(row, column);
        }
        covariance(column, column) = diagonal(column);
    }
    return covariance;
}

double StableBasisND::posteriorVarianceAction(const Eigen::MatrixXd& cross,
                                              const Eigen::MatrixXd& prior,
                                              const Eigen::VectorXd& weights,
                                              double sigma2) const
{
    if (prior.rows() != prior.cols() || prior.rows() != cross.cols() ||
        weights.size() != prior.rows() || cross.rows() != Psi_.rows() ||
        Psi_.cols() != Sr_.size())
        throw linalg::StableVarianceError(
            "stable posterior action variance: weights, prior and cross "
            "covariance disagree");
    sigma2 = varianceFlooredSigma2(Sr_, sigma2, Psi_.rows());
    if (!(sigma2 > 0.0) || !std::isfinite(sigma2))
        throw linalg::StableVarianceError(
            "stable posterior action variance: noise floor is not finite and "
            "positive");

    Eigen::MatrixXd action(cross.rows(), 1);
    for (Eigen::Index row = 0; row < cross.rows(); ++row) {
        linalg::ExactSum value;
        for (Eigen::Index column = 0; column < cross.cols(); ++column)
            value.addProduct(cross(row, column), weights(column));
        action(row, 0) = value.value();
    }
    Eigen::MatrixXd projected, residual;
    projectOntoStableBasis(Psi_, action, projected, residual);

    linalg::ExactSum local_prior;
    for (Eigen::Index column = 0; column < prior.cols(); ++column)
        for (Eigen::Index row = 0; row < prior.rows(); ++row)
            local_prior.addTripleProduct(weights(row), prior(row, column),
                                         weights(column));
    if (!std::isfinite(dropped_s2_max_))
        throw linalg::StableVarianceError(
            "stable posterior action variance: complement eigenvalue is not "
            "finite");
    return nonnegativeEigenmodeVariance(
        projected.col(0), residual.col(0), Sr_, sigma2,
        covarianceComplementEigenvalue(), dropped_s2_max_ > 0.0, local_prior);
}

namespace {
// The type the design variance accumulates in. It must carry more than
// binary64, so it follows the working type, not the native long double.
using DesignVarianceReal = gpr::extended::WorkingReal;

double affineResidualTail(double squared_radius)
{
    // The residual expansion retains mass exp(-x) * (1 + x), with
    // x = 2 * |r|^2. The missing fraction is the integral of t * exp(-t)
    // from zero to x.
    const double x = 2.0 * squared_radius;
    if (x >= 48.0) return 1.0;
    if (x >= 1.0 / 16.0) return std::fma(-x, std::exp(-x), -std::expm1(-x));

    // Integrate the exponential series through degree eight. For this
    // interval the first omitted term is below binary64 unit roundoff
    // relative to the tail.
    double term = 0.5;
    double sum = term;
    for (int k = 1; k <= 8; ++k) {
        term *= -x * (k + 1) / (k * (k + 2));
        sum += term;
    }
    return x * x * sum;
}
}  // namespace

Eigen::VectorXd StableBasisND::rangeVarianceFromDesign(
    const Eigen::MatrixXd& A_E, double sigma2,
    const AffineVariancePrior* affine_prior) const
{
    sigma2 = conditionFlooredSigma2(Sr_, sigma2, Psi_.rows());
    const Eigen::Index m = A_E.rows();
    if (!(sigma2 > 0.0) || !std::isfinite(sigma2)) {
        throw BorderedVarianceError(
            "design variance requires a strictly positive noise variance");
    }
    if (affine_prior && affine_prior->diagonal.size() != m) {
        throw BorderedVarianceError(
            "exact prior diagonal size mismatch in design variance");
    }
    using Extended = DesignVarianceReal;
    using ExtendedMatrix =
        Eigen::Matrix<Extended, Eigen::Dynamic, Eigen::Dynamic>;
    using ExtendedVector = Eigen::Matrix<Extended, Eigen::Dynamic, 1>;
    const Extended sigma2_ext = static_cast<Extended>(sigma2);
    const Extended s_sig = workingSqrt(sigma2_ext);
    const ExtendedMatrix A_train_ext = A_train_.cast<Extended>();
    const Eigen::Index nobs = A_train_ext.rows();
    const Eigen::Index N = A_train_ext.cols();

    ExtendedMatrix stacked(N + nobs, nobs);
    stacked.topRows(N) = A_train_ext.transpose();
    stacked.bottomRows(nobs) = s_sig * ExtendedMatrix::Identity(nobs, nobs);
    Eigen::HouseholderQR<ExtendedMatrix> qr(stacked);
    const ExtendedMatrix R_m = qr.matrixQR()
                                   .topLeftCorner(nobs, nobs)
                                   .template triangularView<Eigen::Upper>();

    // k*(x*) = A_train a*, formed in the working type. In binary64 each entry
    // carries a relative error of u, and the solve below is not insensitive
    // to it: the variance is the minimum over u of |a - A^T u|^2 + sigma2 |u|^2
    // only for the exact right-hand side, and a perturbation dk raises it by
    // dk^T (A A^T + sigma2 I)^-1 dk <= |dk|^2/sigma2, which at the condition
    // floor of a rank-deficient basis is no longer below the final rounding.
    Eigen::VectorXd var(m);
    for (Eigen::Index i = 0; i < m; ++i) {
        const ExtendedVector a_star = A_E.row(i).transpose().cast<Extended>();
        const ExtendedVector ks = A_train_ext * a_star;
        ExtendedVector w = ks;
        R_m.transpose().template triangularView<Eigen::Lower>().solveInPlace(w);
        ExtendedVector u = w;
        R_m.template triangularView<Eigen::Upper>().solveInPlace(u);
        const ExtendedVector res = a_star - A_train_ext.transpose() * u;
        Extended value = res.squaredNorm() + sigma2_ext * u.squaredNorm();
        if (affine_prior) {
            Extended missing = affine_prior->diagonal(i);
            if (!affine_prior->stable) {
                const Extended a_norm2 = a_star.squaredNorm();
                if (!(missing >= a_norm2)) {
                    throw BorderedVarianceError(
                        "affine prior diagonal is smaller than its truncated "
                        "design norm");
                }
                missing -= a_norm2;
            } else if (!(missing >= Extended(0)) || !workingIsFinite(missing)) {
                throw BorderedVarianceError(
                    "unrepresented prior variance is negative or nonfinite");
            }
            value += missing;
        }
        if (!workingIsFinite(value))
            throw BorderedVarianceError("design variance is not finite");
        var(i) = gpr::extended::roundUpToDouble(value);
    }
    return var;
}

Eigen::VectorXd StableBasisND::posteriorVarianceEnergy(
    const Eigen::MatrixXd& Xstar, double sigma2) const
{
    Eigen::MatrixXd A_E;
    std::vector<Eigen::MatrixXd> A_g;
    designAt(Xstar, A_E, A_g);
    return rangeVarianceFromDesign(A_E, sigma2);
}

Eigen::VectorXd StableBasisND::posteriorVarianceEnergyAffine(
    const Eigen::MatrixXd& Ustar, const Eigen::MatrixXd& residuals,
    double sigma2) const
{
    Eigen::MatrixXd A_E;
    AffineVariancePrior affine_prior;
    designAtAffineEnergy(Ustar, residuals, A_E, &affine_prior);
    if (affine_prior.stable) {
        // Form the missing mass independently of the binary64 design entries.
        // Their rounded squared norm can exceed the prior for near-span
        // queries.
        for (Eigen::Index i = 0; i < affine_prior.diagonal.size(); ++i)
            affine_prior.diagonal(i) *= DesignVarianceReal(
                affineResidualTail(residuals.row(i).squaredNorm()));
    }
    return rangeVarianceFromDesign(A_E, sigma2, &affine_prior);
}

double StableBasisND::conditionNumber() const
{
    return condition_number_;
}

Eigen::MatrixXd StableBasisND::reconstructKernel(bool truncated) const
{
    if (truncated) {
        if (Psi_.size() == 0 || Sr_.size() == 0) return Eigen::MatrixXd();
        // K_trunc = Psi diag(S^2) Psi^T (the rank-kept kernel solveNoisy uses).
        return Psi_ * Sr_.array().square().matrix().asDiagonal() *
               Psi_.transpose();
    }
    // K_exact = A_full A_full^T (the full Mercer Gram at this max_degree).
    if (A_train_.size() == 0) return Eigen::MatrixXd();
    return A_train_ * A_train_.transpose();
}

namespace {

// Rounded operations on one term of the latent variance
//   eta2 - eta2^2 q,  q = w_c + sum_k psi_k^2 (1/(s_k^2 + eta2) - w_c),
// as the caller forms it in binary64, and the depth a term passes through.
//   chain      s_k^2, + eta2, the reciprocal, - w_c, psi_k^2 and the product:
//              6 operations, one per factor of the term.
//   reduction  the rank terms are added in some order. Any order, including
//              a blocked dot product, a thread split and a tree over a
//              process grid, has at most rank - 1 additions on any term, so
//              rank - 1 bounds every layout and keeps the bound the same for
//              every rank count, grid and thread count.
//   assembly   + w_c, eta2 * eta2, the product with q and the subtraction
//              from eta2: 4 operations.
inline constexpr long long kLatentTermChainOps = 6;
inline constexpr long long kLatentAssemblyOps = 4;

// The magnitude is formed in the loop below: a term passes through the same
// 6 operations, then at most rank additions into `sum` (which starts at the
// complement weight), then eta2 * eta2, the product with sum and eta2 +.
inline constexpr long long kLatentMagnitudeAssemblyOps = 3;

long long latentMagnitudeOperationDepth(Eigen::Index rank)
{
    return kLatentTermChainOps + static_cast<long long>(rank) +
           kLatentMagnitudeAssemblyOps;
}

long long latentVarianceOperationDepth(Eigen::Index rank)
{
    const long long reduction = rank > 0 ? static_cast<long long>(rank) - 1 : 0;
    return kLatentTermChainOps + reduction + kLatentAssemblyOps;
}

}  // namespace

namespace {

std::atomic<long long> g_schur_floored{0};
std::atomic<long long> g_schur_proven_negative{0};
std::atomic<long long> g_schur_uncertified{0};
std::atomic<long long> g_schur_raised{0};

void recordSchurFloor(const StableBasisND::SchurFloorReport& report) noexcept
{
    if (report.floored)
        g_schur_floored.fetch_add(report.floored, std::memory_order_relaxed);
    if (report.proven_negative)
        g_schur_proven_negative.fetch_add(report.proven_negative,
                                          std::memory_order_relaxed);
    if (report.uncertified)
        g_schur_uncertified.fetch_add(report.uncertified,
                                      std::memory_order_relaxed);
    if (report.raised)
        g_schur_raised.fetch_add(report.raised, std::memory_order_relaxed);
}

}  // namespace

long long StableBasisND::latentVarianceOperationDepthForTesting(
    Eigen::Index rank) noexcept
{
    return latentVarianceOperationDepth(rank);
}

int StableBasisND::designVarianceWorkingDigitsForTesting() noexcept
{
    return std::numeric_limits<DesignVarianceReal>::digits;
}

Eigen::VectorXd StableBasisND::rangeVarianceFromDesignForTesting(
    const Eigen::MatrixXd& A_E, double sigma2) const
{
    return rangeVarianceFromDesign(A_E, sigma2);
}

void StableBasisND::borderedEpsKForTesting(double& hi, double& lo,
                                           int& operations) const
{
    using Extended = gpr::extended::WorkingReal;
    std::lock_guard<std::mutex> lock(bordered_cache_.mutex);
    buildBorderedFactorLocked();
    const auto factor = bordered_cache_.factor;
    hi = static_cast<double>(factor->eps_k);
    lo = static_cast<double>(factor->eps_k - static_cast<Extended>(hi));
    operations = factor->eps_k_ops;
}

StableBasisND::SchurFloorReport StableBasisND::schurFloorTotals() noexcept
{
    SchurFloorReport totals;
    totals.floored = g_schur_floored.load(std::memory_order_relaxed);
    totals.proven_negative =
        g_schur_proven_negative.load(std::memory_order_relaxed);
    totals.uncertified = g_schur_uncertified.load(std::memory_order_relaxed);
    totals.raised = g_schur_raised.load(std::memory_order_relaxed);
    return totals;
}

void StableBasisND::resetSchurFloorTotals() noexcept
{
    g_schur_floored.store(0, std::memory_order_relaxed);
    g_schur_proven_negative.store(0, std::memory_order_relaxed);
    g_schur_uncertified.store(0, std::memory_order_relaxed);
    g_schur_raised.store(0, std::memory_order_relaxed);
}

StableBasisND::SchurFloorReport StableBasisND::floorCertifiedSchurDiagonal(
    const Eigen::MatrixXd& cross, const Eigen::VectorXd& prior, double sigma2,
    Eigen::VectorXd& value, const std::vector<char>* skip) const
{
    if (cross.cols() != value.size() || prior.size() != value.size() ||
        cross.rows() != Psi_.rows() ||
        (skip && static_cast<Eigen::Index>(skip->size()) != value.size()))
        throw std::invalid_argument(
            "Schur diagonal certification needs one cross column and one "
            "prior entry per value");
    const double inf = std::numeric_limits<double>::infinity();
    SchurFloorReport report;
    std::vector<Eigen::Index> negative;
    for (Eigen::Index i = 0; i < value.size(); ++i) {
        if (skip && (*skip)[static_cast<std::size_t>(i)]) continue;
        if (std::isnan(value(i)) || value(i) == -inf) {
            value(i) = inf;
            ++report.uncertified;
        } else if (value(i) < 0.0) {
            if (!cross.col(i).allFinite() || !std::isfinite(prior(i))) {
                value(i) = inf;
                ++report.uncertified;
            } else {
                negative.push_back(i);
            }
        }
    }
    if (!negative.empty()) {
        std::vector<BorderedVarianceInterval> intervals;
        bool enclosed = false;
        if (supportsBorderedVarianceInterval() && std::isfinite(sigma2) &&
            sigma2 >= 0.0) {
            Eigen::MatrixXd rhs(cross.rows(),
                                static_cast<Eigen::Index>(negative.size()));
            Eigen::VectorXd prior_subset(rhs.cols());
            for (Eigen::Index k = 0; k < rhs.cols(); ++k) {
                rhs.col(k) = cross.col(negative[static_cast<std::size_t>(k)]);
                prior_subset(k) = prior(negative[static_cast<std::size_t>(k)]);
            }
            try {
                intervals = noisyBorderedVarianceIntervals(
                    rhs, prior_subset, sigma2,
                    BorderedSchurSign::PreserveSigned);
                enclosed = intervals.size() == negative.size();
            } catch (const std::runtime_error&) {
                enclosed = false;
            }
        }
        for (std::size_t k = 0; k < negative.size(); ++k) {
            double& entry = value(negative[k]);
            if (!enclosed) {
                entry = inf;
                ++report.uncertified;
            } else if (intervals[k].upper < 0.0) {
                entry = inf;
                ++report.proven_negative;
            } else if (intervals[k].lower <= 0.0) {
                // The enclosure contains zero, so the true value may be zero
                // and the negative computed value is roundoff.
                entry = 0.0;
                ++report.floored;
            } else {
                // The enclosure is wholly positive: binary64 cancellation put
                // the computed value below a true value of at least lower.
                entry = intervals[k].lower;
                ++report.raised;
            }
        }
    }
    recordSchurFloor(report);
    return report;
}

double StableBasisND::trainingRowLatentErrorBound(
    Eigen::Index row, double statistical_sigma2) const
{
    using Extended = gpr::extended::WorkingReal;
    const double inf = std::numeric_limits<double>::infinity();
    if (row < 0 || row >= Psi_.rows() || Psi_.cols() != Sr_.size() ||
        !(statistical_sigma2 > 0.0) || !std::isfinite(statistical_sigma2))
        return inf;
    try {
        const Eigen::Index rank = Psi_.cols();
        const Extended eta2(statistical_sigma2);
        const Extended complement(
            covarianceComplementWeight(statistical_sigma2));
        Extended sum = complement;
        Extended row_norm2 = 0;
        for (Eigen::Index k = 0; k < rank; ++k) {
            const Extended psi = static_cast<Extended>(Psi_(row, k));
            const Extended s = static_cast<Extended>(Sr_(k));
            const Extended psi2 = psi * psi;
            const Extended inverse = Extended(1) / (s * s + eta2);
            sum += psi2 * (inverse + complement);
            row_norm2 += psi2;
        }
        // Magnitude of every term of eta2 - eta2^2 q. Each double operation
        // on a term costs at most one unit roundoff of that term, and a term
        // passes through latentVarianceOperationDepth(rank) of them.
        const long long ops = latentVarianceOperationDepth(rank);
        const Extended magnitude = directedUpper(
            eta2 + eta2 * eta2 * sum, latentMagnitudeOperationDepth(rank));
        const Extended unit(std::ldexp(1.0, -53));
        const Extended order = static_cast<Extended>(ops);
        if (!(order * unit < Extended(1))) return inf;
        const Extended gamma =
            directedUpper((order * unit) / (Extended(1) - order * unit), 4);
        Extended bound = directedUpper(gamma * magnitude, 1);
        // The latent variance is eta2 (1 - eta2 w_c)(1 - ||psi_row||^2) plus
        // nonnegative terms, so a retained row longer than 1 by delta lets
        // it fall below zero by at most eta2 delta.
        const Extended norm2 =
            directedUpper(row_norm2, 2 * static_cast<long long>(rank) + 2);
        if (norm2 > Extended(1))
            bound = directedUpper(bound + eta2 * (norm2 - Extended(1)), 3);
        if (!gpr::extended::workingFinite(bound)) return inf;
        return gpr::extended::roundUpToDouble(bound);
    } catch (const BorderedVarianceError&) {
        return inf;
    }
}

double StableBasisND::floorLatentVariance(double latent, double error_bound,
                                          SchurFloorReport* report) noexcept
{
    if (latent >= 0.0) return latent;
    const double inf = std::numeric_limits<double>::infinity();
    SchurFloorReport local;
    double result = inf;
    if (!std::isfinite(latent) || !std::isfinite(error_bound) ||
        !(error_bound >= 0.0))
        ++local.uncertified;
    else if (latent + error_bound >= 0.0) {
        ++local.floored;
        result = 0.0;
    } else
        ++local.proven_negative;
    recordSchurFloor(local);
    if (report) {
        report->floored += local.floored;
        report->proven_negative += local.proven_negative;
        report->uncertified += local.uncertified;
    }
    return result;
}

}  // namespace gpr
