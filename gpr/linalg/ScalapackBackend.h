// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// ScaLAPACK backend -- MPI-distributed dense linear algebra.
// Implements the 7 gpr::linalg functions using pdpotrf/pdtrsm/pdpotri
// over a 2D block-cyclic BLACS process grid.

#ifndef GPR_LINALG_SCALAPACKBACKEND_H_
#define GPR_LINALG_SCALAPACKBACKEND_H_

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../numerics/PortableMath.h"
#include "CanonicalTriangular.h"
#include "CompensatedSum.h"
#include "CovarianceEquilibration.h"
#include "DistributedState.h"
#include "ExactSchur.h"
#include "LinalgThreads.h"
#include "LocalExecutor.h"
#include "MpiCollectives.h"
#include "TeamFactor.h"
#include "TrainingProduct.h"
#ifdef GPR_LINALG_SLATE
#include "SlateKernels.h"
#endif
#include "TrainingCholesky.h"
// pdpotrf_/pdtrsm_/pdpotri_/pdgemv_/pdsyrk_/pdtran_ and the BLACS symbols are
// runtime-loaded forwarders from ScalapackLib.h (pulled in via
// DistributedState.h above); the incremental-Cholesky append path uses pdsyrk
// (Schur complement D - Y^T Y, uplo='L', trans='T') and pdtran (transpose Y
// into the appended L_new bottom-left block).

namespace gpr {
namespace linalg {

// Hard-fail when a distributed solve is asked to rebuild its
// Cholesky cache from a dense L matrix that has been resized to
// 0x0 by an earlier distributed factorisation. The recovery
// branch in forward_solve / back_solve / forward_solve_*_distributed
// (cache invalid OR cached_n != m) calls
// ~DistributedState::scatter(L, m, m, desc)~, which on rank 0 passes
// ~global_data = &dummy~ when ~L.size() == 0~ but tells Cpdgemr2d
// the global block is ~m x m~. Cpdgemr2d then walks off the
// stack-allocated ~dummy~ pointer -- segfault inside the BLACS
// redistribution.
//
// The legitimate reach into this branch is a caller that knows
// the cache is stale and provides a fresh dense L (e.g. unit
// tests calling forward_solve on a hand-built L). The illegitimate
// reach is a caller whose dense L was overwritten by
// ~cholesky_distributed~ on a different GP instance (e.g. OCINEB's
// internal AtomicDimer GP trains, mutates the singleton cache to
// its own size, then control returns to the NEB GP whose dense L
// is 0x0). The legitimate path keeps L; the illegitimate path
// aborts here with a diagnostic instead of segfaulting deeper in
// Cpdgemr2d.
//
// Why abort instead of silently rebuild: rebuilding from R_matrix
// requires a full pdpotrf, but the L this function takes is the
// raw factor -- we have no R_matrix in scope. Returning a zero or
// junk solution silently corrupts the variance computation, which
// is the bug class the abort is meant to prevent. The fix is at
// the call site (refresh the cache via decomposeCovarianceMatrix
// before the next solve), not here.
inline void requireRebuildableDenseL(
    const EigenMatrix& L, int m, const char* fn,
    DistributedState& st = DistributedState::instance())
{
    if (L.rows() == m && L.cols() == m && L.size() != 0) {
        st.initialize();
        return;
    }
    if (st.is_root()) {
        if (L.rows() == 0 || L.cols() == 0) {
            std::fprintf(
                stderr,
                "[gpr::linalg::%s] cache miss with empty dense L: "
                "requested m=%d, cached_n=%d, has_cached_L=%d. "
                "Upstream cholesky_distributed resized this->L to 0x0 "
                "and the cache now belongs to a different GP instance. "
                "Caller must refresh the model (e.g. updateModelWithFullData "
                "or refreshCovarianceCache) before this solve.\n",
                fn, m, st.cached_n(), st.has_cached_L() ? 1 : 0);
        } else {
            std::fprintf(
                stderr,
                "[gpr::linalg::%s] cache miss with dense L shape %ldx%ld; "
                "requested m=%d. The dense factor must be m by m before "
                "it can be scattered.\n",
                fn, static_cast<long>(L.rows()), static_cast<long>(L.cols()),
                m);
        }
    }
    std::abort();
}

inline void ordered_sum_bcast(
    double* data, int count,
    DistributedState& st = DistributedState::instance())
{
    if (count <= 0 || st.nprocs() == 1) return;
    ordered_sum_bcast(data, count, st.communication()->view());
}

template <int Factors, std::integral Count>
inline void exact_sum_bcast(ExactAccumulator<Factors>* sums, Count count,
                            DistributedState& st = DistributedState::instance())
{
    if (count <= 0 || st.nprocs() == 1) return;
    exact_sum_bcast(sums, count, st.communication()->view());
}

/**
 * Reduction for buffers whose per-rank contributions have DISJOINT
 * support: every entry is nonzero on at most one rank and +0.0 (from
 * setZero) everywhere else. IEEE-754 addition gives x + (+0.0) = x and
 * (+0.0) + (+0.0) = +0.0 exactly, so MPI_SUM under any reduction tree
 * returns the unique contributor bit-for-bit -- identical to
 * ordered_sum_bcast and to the single-rank assembly, at
 * MPI_Allreduce's O(log P) cost instead of the Gather(P * count) +
 * root long-double sum + Bcast round-trip.
 *
 * Applies to the one-owner-per-block covariance assemblies
 * (ownsBlock gating writes each block and its transpose partner
 * from exactly one rank via assignBlockToMatrix assignment, never
 * accumulation). Overlapping partial sums (per-rank training-slice
 * means, trace terms, scalar log-marginal contributions) require
 * ordered_sum_bcast to fix their reduction order for a given partition.
 * Different partitions can produce different rounded local sums.
 */
inline void disjoint_sum_bcast(
    double* data, int count,
    DistributedState& st = DistributedState::instance())
{
    if (count <= 0) return;

    if (st.nprocs() == 1) return;

    disjoint_sum_bcast(data, count, st.communication()->view());
}

// Replicated inputs and output, with each rank computing disjoint output
// columns. Column-major storage makes each contribution contiguous; gathering
// these blocks requires no floating-point reduction. All ranks must provide
// identical input matrices, and C must be distinct from A and B.
inline bool distributed_gemm_nn(
    const EigenMatrix& A, const EigenMatrix& B, EigenMatrix& C,
    DistributedState& st = DistributedState::instance())
{
    if (A.cols() != B.rows() || &C == &A || &C == &B) return false;
    constexpr Eigen::Index max_count = std::numeric_limits<int>::max();
    if (B.cols() > max_count ||
        A.rows() > max_count / std::max<Eigen::Index>(1, B.cols()))
        return false;

    st.initialize();
    int failed = 0;
    std::string failure;
    try {
        C.setZero(A.rows(), B.cols());
    } catch (const std::exception& exception) {
        failed = 1;
        failure = exception.what();
    }
    if (failed == 0 && C.size() != 0 && A.cols() != 0) {
        constexpr Eigen::Index kColTile = 64;
        const Eigen::Index n_tiles = (B.cols() + kColTile - 1) / kColTile;
        const bool device_product = trainingProductConfigured();
        const bool global_device_product =
            device_product && std::min({A.rows(), A.cols(), B.cols()}) >= 128;
        for (Eigen::Index tile = st.myrank(); tile < n_tiles;
             tile += st.nprocs()) {
            const Eigen::Index start = tile * kColTile;
            const Eigen::Index count = std::min(kColTile, B.cols() - start);
            try {
                auto output = C.middleCols(start, count);
                if (!global_device_product ||
                    !tryTrainingProduct(A, B.middleCols(start, count), output,
                                        false, false, 1.0, 0.0, true))
                    output.noalias() = A * B.middleCols(start, count);
            } catch (const std::exception& exception) {
                failed = 1;
                failure = exception.what();
                break;
            }
        }
    }
    // Every rank reaches the same error decision before the output gather.
    if (st.nprocs() > 1)
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                      st.world_comm());
    if (failed)
        throw std::runtime_error(failure.empty()
                                     ? "training product failed on another rank"
                                     : failure);
    if (st.nprocs() == 1 || C.size() == 0 || A.cols() == 0) return true;

    replicate_owned_values(C.data(), static_cast<std::size_t>(C.size()),
                           st.communication()->view());
    return true;
}

// Small products keep the local BLAS path to avoid collective latency.
inline constexpr Eigen::Index kMinDistributedGemmOrder = 512;

/// Raises the BLAS thread count to the kernel-block worker count for the
/// scope of a large dense solve and restores it afterwards.
class ScopedSolveThreads {
public:
    ScopedSolveThreads() noexcept
        : previous_(blasThreadCount()),
          target_(solveThreadTarget()),
          raised_(previous_ > 0 && target_ > previous_)
    {
        if (raised_) configureLinalgThreads(target_);
        if (std::getenv("GPR_GEOM_DEBUG") != nullptr) {
            static bool reported = false;
            if (!reported) {
                reported = true;
                std::fprintf(stderr,
                             "[solve-threads] previous=%d target=%d raised=%d "
                             "now=%d\n",
                             previous_, target_, raised_ ? 1 : 0,
                             blasThreadCount());
            }
        }
    }
    /// Kernel workers can be reassigned to a dense solve. CPU affinity caps
    /// that budget; it does not grant every rank all CPUs in an allocation.
    [[nodiscard]] static int solveThreadTarget() noexcept
    {
        const int affinity = affinityCpuCount();
        const int workers = LocalExecutor().concurrency();
        return affinity > 0 ? std::min(affinity, workers) : workers;
    }
    ~ScopedSolveThreads()
    {
        if (raised_) configureLinalgThreads(previous_);
    }
    ScopedSolveThreads(const ScopedSolveThreads&) = delete;
    ScopedSolveThreads& operator=(const ScopedSolveThreads&) = delete;

private:
    int previous_ = 0;
    int target_ = 0;
    bool raised_ = false;
};

/**
 * LP64 INTEGER workspace length from a ScaLAPACK workspace query.
 * A query that is not finite, is below 1, or is above the signed
 * 32-bit index limit is unusable. Every rank adopts that decision, so
 * a wrapped Fortran INTEGER length cannot become a one-entry buffer
 * on only some ranks. When every query is usable, the grid keeps the
 * largest one, which is legal when it is at least the routine lower
 * bound (LWORK >= LWMIN). Collective.
 */
inline double lp64WorkspaceLimit()
{
    return std::min(static_cast<double>(kLp64IndexLimit),
                    static_cast<double>(std::numeric_limits<int>::max()));
}

inline bool collective_ok(bool ok, const DistributedState& st)
{
    int flag = ok ? 1 : 0;
    if (st.nprocs() > 1)
        MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MIN,
                      st.world_comm());
    return flag == 1;
}

inline long long satAdd(long long a, long long b)
{
    if (b > 0 && a > std::numeric_limits<long long>::max() - b)
        return std::numeric_limits<long long>::max();
    if (b < 0 && a < std::numeric_limits<long long>::min() - b)
        return std::numeric_limits<long long>::min();
    return a + b;
}

inline long long satMul(long long a, long long b)
{
    if (a <= 0 || b <= 0) return 0;
    if (a > std::numeric_limits<long long>::max() / b)
        return std::numeric_limits<long long>::max();
    return a * b;
}

inline int gridProcessCount(const DistributedState& st)
{
    const int nprow = st.nprow();
    const int npcol = st.npcol();
    if (nprow <= 0 || npcol <= 0) return 0;
    const long long prod = static_cast<long long>(nprow) * npcol;
    if (prod <= 0 || prod > std::numeric_limits<int>::max()) return 0;
    return static_cast<int>(prod);
}

inline int callNumroc(int n, int nb, int iproc, int isrc, int nprocs)
{
    if (n <= 0 || nb <= 0 || nprocs <= 0 || iproc < 0 || isrc < 0) return 0;
    return numroc_(&n, &nb, &iproc, &isrc, &nprocs);
}

inline int wrappedSource(int src, int nprocs)
{
    if (nprocs <= 0) return 0;
    int wrapped = src % nprocs;
    if (wrapped < 0) wrapped += nprocs;
    return wrapped;
}

// Lower bound of PDGESVD LWMIN for JOBU=JOBVT='V' and IA=JA=1.
// Coordinate 0 of both 1D grids owns NUMROC(., 1, 0, 0, NPROCS)
// rows and columns, and WBDTOSVD on that process is at least
// SIZE*(NRU+NCVT) + MAX(1, 4*SIZE).
inline double pdgesvdWorkspaceFloor(int m, int n, const DistributedState& st)
{
    const int nprocs = gridProcessCount(st);
    if (m <= 0 || n <= 0 || nprocs <= 0) return 1.0;
    const long long size = std::min(m, n);
    const long long sizeb = std::max(m, n);
    const long long nru = callNumroc(m, 1, 0, 0, nprocs);
    const long long ncvt = callNumroc(n, 1, 0, 0, nprocs);
    const long long bidiag = std::max(1LL, satMul(4, size));
    long long bound = 1;
    bound = satAdd(bound, satMul(6, sizeb));
    bound = satAdd(bound, satMul(size, satAdd(nru, ncvt)));
    bound = satAdd(bound, bidiag);
    return static_cast<double>(bound);
}

// Lower bound of PDSYEV LWMIN for JOBZ='V', UPLO='L', IA=JA=1.
// LDC is largest at 1D coordinate 0. SIZEMQRLEFT is nonnegative,
// so QRMEM = MAX(0, 2*N-2) does not overstate that process.
inline double pdsyevWorkspaceFloor(int n, const int* desc,
                                   const DistributedState& st)
{
    const int nprocs = gridProcessCount(st);
    const int nb = desc != nullptr ? desc[5] : 0;
    if (n <= 0 || nb <= 0 || nprocs <= 0) return 1.0;
    const long long ldc =
        std::max(1LL, static_cast<long long>(callNumroc(n, nb, 0, 0, nprocs)));
    const long long qrmem = std::max(0LL, satAdd(satMul(2, n), -2));
    long long bound = satMul(5, n);
    bound = satAdd(bound, satMul(n, ldc));
    bound = satAdd(bound, qrmem);
    bound = satAdd(bound, 1);
    return static_cast<double>(bound);
}

// Exact PDSYEVD LWMIN maximum over the grid for IA=JA=1.
// LWMIN = MAX(1+6*N+2*NP*NQ, 3*N+MAX(NB*(NP+1), 3*NB)) + 2*N.
inline double pdsyevdWorkspaceFloor(int n, const int* desc,
                                    const DistributedState& st)
{
    const int nprow = st.nprow();
    const int npcol = st.npcol();
    const int nb = desc != nullptr ? desc[5] : 0;
    if (n <= 0 || nb <= 0 || nprow <= 0 || npcol <= 0) return 1.0;
    const int src_row = wrappedSource(desc[6], nprow);
    const int src_col = wrappedSource(desc[7], npcol);
    long long best = 1;
    for (int row = 0; row < nprow; ++row) {
        const long long np = callNumroc(n, nb, row, src_row, nprow);
        for (int col = 0; col < npcol; ++col) {
            const long long nq = callNumroc(n, nb, col, src_col, npcol);
            const long long tril =
                satAdd(satMul(3, n),
                       std::max(satMul(nb, satAdd(np, 1)), satMul(3, nb)));
            const long long gram =
                satAdd(satAdd(1, satMul(6, n)), satMul(2, satMul(np, nq)));
            const long long length = satAdd(std::max(gram, tril), satMul(2, n));
            if (length > best) best = length;
        }
    }
    return static_cast<double>(best);
}

inline long long pdsyevdIworkspaceFloor(int n, const DistributedState& st)
{
    if (n <= 0) return 1;
    const int npcol = st.npcol() > 0 ? st.npcol() : 1;
    return satAdd(satAdd(satMul(7, n), satMul(8, npcol)), 2);
}

// PDSYEVR LWMIN for JOBZ='V', RANGE='A', UPLO='L' before the
// PJLAENV optimum bump. The same value is computed on every rank.
inline double pdsyevrWorkspaceFloor(int n, const int* desc,
                                    const DistributedState& st)
{
    const int nprow = st.nprow();
    const int npcol = st.npcol();
    const int nprocs = gridProcessCount(st);
    const int nb = desc != nullptr ? desc[5] : 0;
    if (n <= 0 || nb <= 0 || nprow <= 0 || npcol <= 0 || nprocs <= 0)
        return 1.0;
    const long long indwork = satAdd(satMul(5, n), 3);
    const long long np00 = callNumroc(n, nb, 0, 0, nprow);
    const long long mq00 = callNumroc(n, nb, 0, 0, npcol);
    const long long panel = std::max(
        satMul(18, n), satAdd(satMul(np00, mq00), satMul(2, satMul(nb, nb))));
    const long long iceil = (static_cast<long long>(n) + nprocs - 1) / nprocs;
    long long lwmin = satAdd(indwork, panel);
    if (lwmin > 0) --lwmin;
    lwmin = satAdd(lwmin, satMul(satAdd(iceil, 2), n));
    if (lwmin < 3) lwmin = 3;
    return static_cast<double>(lwmin);
}

inline long long pdsyevrIworkspaceFloor(int n, const DistributedState& st)
{
    const int nprocs = gridProcessCount(st);
    if (n <= 0 || nprocs <= 0) return 1;
    const long long nnp =
        std::max(static_cast<long long>(n),
                 std::max(static_cast<long long>(nprocs) + 1, 4LL));
    return satAdd(satMul(12, nnp), satMul(2, n));
}

inline int lp64Workspace(double query, const char* routine,
                         const DistributedState& st, double least = 1.0)
{
    const double limit = lp64WorkspaceLimit();
    if (!std::isfinite(least) || !(least >= 1.0)) least = 1.0;
    const bool usable = std::isfinite(query) && query >= 1.0 && query <= limit;
    double size = usable ? std::ceil(query) : 0.0;
    int ok = usable ? 1 : 0;
    if (st.nprocs() > 1) {
        MPI_Allreduce(MPI_IN_PLACE, &size, 1, MPI_DOUBLE, MPI_MAX,
                      st.world_comm());
        MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, st.world_comm());
    }
    if (ok == 0 || !std::isfinite(size) || !(size >= least) || !(size <= limit))
        throw std::length_error(
            std::string(routine) + " asks for a workspace of " +
            std::to_string(std::isfinite(query) ? query : 0.0) +
            " entries, past the " + std::to_string(kLp64IndexLimit) +
            " an LP64 ScaLAPACK indexes; run on more processes");
    return static_cast<int>(size);
}

inline int lp64Iworkspace(int query, long long least, const char* routine,
                          const DistributedState& st)
{
    const double limit = lp64WorkspaceLimit();
    if (least < 1) least = 1;
    const bool usable = static_cast<long long>(query) >= least &&
                        static_cast<double>(query) <= limit;
    double size = usable ? static_cast<double>(query) : 0.0;
    int ok = usable ? 1 : 0;
    if (st.nprocs() > 1) {
        MPI_Allreduce(MPI_IN_PLACE, &size, 1, MPI_DOUBLE, MPI_MAX,
                      st.world_comm());
        MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, st.world_comm());
    }
    if (ok == 0 || !std::isfinite(size) ||
        !(size >= static_cast<double>(least)) || !(size <= limit))
        throw std::length_error(
            std::string(routine) + " asks for an integer workspace of " +
            std::to_string(query) + " entries, past the " +
            std::to_string(kLp64IndexLimit) +
            " an LP64 ScaLAPACK indexes; run on more processes");
    return static_cast<int>(size);
}

inline void cached_trsm_left_lower(
    int m, int ncols, double* b_buf, const int* desc_b, bool transpose,
    const char* fn, DistributedState& st = DistributedState::instance())
{
#ifdef GPR_LINALG_SLATE
    if (st.reproducible()) {
        slate_kernels::configure_nested_blas_threading(st);
        // Substitution follows the fixed tile order of the factorization.
        canonical::trsmCachedLowerFactor(st, b_buf, desc_b, m, ncols,
                                         transpose);
        return;
    }
    if (slate_kernels::trsm_left_lower(st.cached_L(), st.cached_L_desc(), m,
                                       b_buf, desc_b, ncols, transpose, st)) {
        return;
    }
    if (st.is_root()) {
        std::fprintf(stderr,
                     "[gpr::linalg::%s] SLATE triangular solve failed\n", fn);
    }
    std::abort();
#else
    (void)fn;
    if (st.reproducible() ||
        st.tile_kernels(st.cached_L_desc(), "pdtrsm", desc_b)) {
        // Tile-ordered substitution: the result does not depend on the grid.
        ScopedTileKernelThreads tile_threads(st);
        canonical::trsmCachedLowerFactor(st, b_buf, desc_b, m, ncols,
                                         transpose);
        return;
    }
    // ScaLAPACK uses the rank's idle cores for BLAS. SLATE manages its own
    // task team and requires a single BLAS thread inside each task.
    ScopedSolveThreads solve_threads;
    KernelWall wall(KernelWall::Kind::Solve);
    int one = 1;
    double alpha = 1.0;
    const char* trans = transpose ? "T" : "N";
    pdtrsm_("L", "L", trans, "N", &m, &ncols, &alpha, st.cached_L(), &one, &one,
            st.cached_L_desc(), b_buf, &one, &one, desc_b);
#endif
}

// Only the diagonal is replicated. Matrix entries and the physical factor
// stay in their block-cyclic layout throughout the conditioning operation.
inline void transformDistributedLower(std::vector<double>& buffer,
                                      const int* desc, int n,
                                      const CovarianceEquilibration& scaling,
                                      bool restore_factor, DistributedState& st)
{
    const int myrow = st.myrow(), mycol = st.mycol();
    const int nprow = st.nprow(), npcol = st.npcol();
    const int row_coord = (myrow - desc[6] + nprow) % nprow;
    const int col_coord = (mycol - desc[7] + npcol) % npcol;
    const int rows = numroc_(&n, &desc[4], &myrow, &desc[6], &nprow);
    const int cols = numroc_(&n, &desc[5], &mycol, &desc[7], &npcol);
    std::vector<int> global_rows(static_cast<std::size_t>(rows));
    std::vector<double> inverse_rows;
    if (restore_factor) inverse_rows.resize(global_rows.size());
    for (int i = 0; i < rows; ++i) {
        const int gi = st.global_index_for_local(i, desc[4], row_coord, nprow);
        global_rows[static_cast<std::size_t>(i)] = gi;
        if (restore_factor)
            inverse_rows[static_cast<std::size_t>(i)] =
                scaling.physicalFactor(1.0, gi);
    }
    for (int j = 0; j < cols; ++j) {
        const int gj = st.global_index_for_local(j, desc[5], col_coord, npcol);
        const int first = static_cast<int>(
            std::lower_bound(global_rows.begin(), global_rows.end(), gj) -
            global_rows.begin());
        double* column = buffer.data() + static_cast<std::size_t>(j) * desc[8];
        if (restore_factor) {
            for (int i = first; i < rows; ++i)
                column[i] *= inverse_rows[static_cast<std::size_t>(i)];
        } else {
            for (int i = first; i < rows; ++i)
                column[i] = scaling.covariance(
                    column[i], global_rows[static_cast<std::size_t>(i)], gj);
        }
    }
}

inline bool equilibrateDistributedLower(std::vector<double>& buffer,
                                        const int* desc, int n,
                                        CovarianceEquilibration& scaling,
                                        DistributedState& st)
{
    const int mycol = st.mycol(), npcol = st.npcol();
    const int row_coord = (st.myrow() - desc[6] + st.nprow()) % st.nprow();
    const int col_coord = (mycol - desc[7] + npcol) % npcol;
    const int cols = numroc_(&n, &desc[5], &mycol, &desc[7], &npcol);
    Eigen::VectorXd diagonal = Eigen::VectorXd::Zero(n);
    for (int j = 0; j < cols; ++j) {
        const int gj = st.global_index_for_local(j, desc[5], col_coord, npcol);
        if ((gj / desc[4]) % st.nprow() != row_coord) continue;
        const int i =
            st.local_index_for_global(gj, desc[4], row_coord, st.nprow());
        diagonal(gj) = buffer[static_cast<std::size_t>(j) * desc[8] + i];
    }
    ordered_sum_bcast(diagonal.data(), n, st);
    if (!scaling.compute(diagonal)) return false;
    transformDistributedLower(buffer, desc, n, scaling, false, st);
    return true;
}

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L,
                     DistributedState& st = DistributedState::instance())
{
    if (C.rows() != C.cols() ||
        C.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return false;
    st.initialize();

    const int n = static_cast<int>(C.rows());

    int desc_std[9];
    std::vector<double> buf_std = st.scatter(C, n, n, desc_std);
    CovarianceEquilibration scaling;
    if (!equilibrateDistributedLower(buf_std, desc_std, n, scaling, st))
        return false;

    if (trainingCholeskyDistributedSelected(n)) {
        if (!trainingCholeskyDistributed(buf_std.data(), desc_std, n, st))
            return false;
    } else {
#ifdef GPR_LINALG_SLATE
        // Reproducible arithmetic uses the same tile order on every grid.
        if (st.reproducible()) {
            slate_kernels::configure_nested_blas_threading(st);
            if (!canonical::potrfLower(st, buf_std.data(), desc_std, n))
                return false;
        } else if (!slate_kernels::potrf_lower(buf_std.data(), desc_std, n, st))
            return false;
#else
        if (st.reproducible() || st.tile_kernels(desc_std, "pdpotrf")) {
            ScopedTileKernelThreads tile_threads(st);
            if (!canonical::potrfLower(st, buf_std.data(), desc_std, n))
                return false;
        } else {
            KernelWall wall(KernelWall::Kind::Factor);
            int info = 0, one = 1;
            pdpotrf_("L", &n, buf_std.data(), &one, &one, desc_std, &info);
            if (info != 0) return false;
        }
#endif
    }

    transformDistributedLower(buf_std, desc_std, n, scaling, true, st);
    st.cache_L(std::move(buf_std), desc_std, n);
    L.resize(0, 0);
    return true;
}

inline bool cholesky_distributed(
    std::vector<double> C_dist, const int* desc, int n, EigenMatrix& L,
    DistributedState& st = DistributedState::instance())
{
    st.initialize();

    int local_desc[9];
    std::copy_n(desc, 9, local_desc);
    CovarianceEquilibration scaling;
    if (!equilibrateDistributedLower(C_dist, local_desc, n, scaling, st))
        return false;

    if (trainingCholeskyDistributedSelected(n)) {
        if (!trainingCholeskyDistributed(C_dist.data(), local_desc, n, st))
            return false;
    } else {
#ifdef GPR_LINALG_SLATE
        // Reproducible arithmetic uses the same tile order on every grid.
        if (st.reproducible()) {
            slate_kernels::configure_nested_blas_threading(st);
            if (!canonical::potrfLower(st, C_dist.data(), local_desc, n))
                return false;
        } else if (!slate_kernels::potrf_lower(C_dist.data(), local_desc, n,
                                               st))
            return false;
#else
        if (st.reproducible() || st.tile_kernels(local_desc, "pdpotrf")) {
            ScopedTileKernelThreads tile_threads(st);
            if (!canonical::potrfLower(st, C_dist.data(), local_desc, n))
                return false;
        } else {
            KernelWall wall(KernelWall::Kind::Factor);
            int info = 0;
            int one = 1;
            pdpotrf_("L", &n, C_dist.data(), &one, &one, local_desc, &info);
            if (info != 0) return false;
        }
#endif
    }

    transformDistributedLower(C_dist, local_desc, n, scaling, true, st);
    st.cache_L(std::move(C_dist), local_desc, n);
    L.resize(0, 0);
    return true;
}

inline EigenMatrix forward_solve_mat(
    const EigenMatrix& L, const EigenMatrix& B,
    DistributedState& st = DistributedState::instance())
{
    if (B.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        B.cols() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "forward_solve_mat order exceeds an LP64 ScaLAPACK index");
    const int m = static_cast<int>(B.rows());
    const int ncols = static_cast<int>(B.cols());

    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(L, m, "forward_solve_mat", st);
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9];
    std::vector<double> b_buf = st.scatter(B, m, ncols, desc_b);
    cached_trsm_left_lower(m, ncols, b_buf.data(), desc_b,
                           /*transpose=*/false, "forward_solve_mat", st);
    return st.gather(b_buf.data(), desc_b, m, ncols);
}

// Distributed thin SVD A = U S V^T via ScaLAPACK pdgesvd (#89, HS-SVD strong
// scaling). A is the replicated design (m x n, m=nobs <= n=N modes); the SVD
// distributes over the BLACS grid. Returns U (m x k), S (k), V (n x k),
// k=min(m,n), gathered to replicated for the (small) downstream Psi/Sr/W. The
// distributed pdgesvd is the kernel; the per-rank design build is the larger
// strong-scaling lever (follow-on). Returns false on a ScaLAPACK error.
inline bool distributed_thin_svd(
    const EigenMatrix& A, EigenMatrix& U, Eigen::VectorXd& S, EigenMatrix& V,
    DistributedState& st = DistributedState::instance())
{
    st.initialize();
    if (A.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
        A.cols() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return false;
    const int m = static_cast<int>(A.rows());
    const int n = static_cast<int>(A.cols());
    const int k = std::min(m, n);

    int descA[9], descU[9], descVT[9];
    st.make_desc(m, n, descA);
    st.make_desc(m, k, descU);
    st.make_desc(k, n, descVT);
    // pdgesvd has no 64-bit counterpart here; refuse before any work.
    for (const int* desc: {descA, descU, descVT})
        st.require_lp64(desc, "pdgesvd");
    std::vector<double> Aloc = st.scatter(A, m, n, descA);     // m x n
    std::vector<double> Uloc = st.alloc_local(m, k, descU);    // m x k
    std::vector<double> VTloc = st.alloc_local(k, n, descVT);  // k x n
    std::vector<double> Svec(static_cast<size_t>(k), 0.0);

    const double svd_work_floor = pdgesvdWorkspaceFloor(m, n, st);
    int one = 1, info = 0, lwork = -1;
    double wq = 0.0;
    pdgesvd_("V", "V", &m, &n, Aloc.data(), &one, &one, descA, Svec.data(),
             Uloc.data(), &one, &one, descU, VTloc.data(), &one, &one, descVT,
             &wq, &lwork, &info);  // workspace query
    if (!collective_ok(info == 0, st)) return false;
    lwork = lp64Workspace(wq, "pdgesvd", st, svd_work_floor);
    std::vector<double> work(static_cast<size_t>(lwork), 0.0);
    pdgesvd_("V", "V", &m, &n, Aloc.data(), &one, &one, descA, Svec.data(),
             Uloc.data(), &one, &one, descU, VTloc.data(), &one, &one, descVT,
             work.data(), &lwork, &info);
    if (!collective_ok(info == 0, st)) return false;

    U = st.gather(Uloc.data(), descU, m, k);
    const EigenMatrix VT = st.gather(VTloc.data(), descVT, k, n);
    V = VT.transpose();  // n x k
    S = Eigen::Map<Eigen::VectorXd>(Svec.data(), k);
    return true;
}

// Every multi-rank eigensolve must enter a collective driver. A size floor
// used to turn the common dimer orders into a rank-0 serial fallback, hiding
// both regressions and process-grid dependence.
inline constexpr Eigen::Index kMinDistributedSymmetricEigenOrder = 1;

inline bool distributed_symmetric_eigen(
    const EigenMatrix& A, Eigen::VectorXd& eigenvalues,
    EigenMatrix& eigenvectors, const char** driver_name = nullptr,
    DistributedState& st = DistributedState::instance())
{
    st.initialize();
    if (A.rows() != A.cols() ||
        A.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return false;
    const int n = static_cast<int>(A.rows());
    if (n == 0) {
        eigenvalues.resize(0);
        eigenvectors.resize(0, 0);
        return true;
    }

    int descA[9], descZ[9];
    // The eigensolvers have no 64-bit counterpart here; refuse before work.
    st.make_desc(n, n, descA);
    st.make_desc(n, n, descZ);
    st.require_lp64(descA, "pdsyev");
    st.require_lp64(descZ, "pdsyev");
    std::vector<double> Aloc = st.scatter(A, n, n, descA);
    const std::vector<double> Aloc_input = Aloc;
    std::vector<double> Zloc = st.alloc_local(n, n, descZ);
    std::vector<double> Wvec(static_cast<size_t>(n), 0.0);

    auto pdsyev_symmetric_eigen = [&]() {
        Aloc = Aloc_input;
        std::fill(Zloc.begin(), Zloc.end(), 0.0);
        std::fill(Wvec.begin(), Wvec.end(), 0.0);
        int one = 1, info = 0, lwork = -1;
        double wq = 0.0;
        pdsyev_("V", "L", &n, Aloc.data(), &one, &one, descA, Wvec.data(),
                Zloc.data(), &one, &one, descZ, &wq, &lwork, &info);
        if (!collective_ok(info == 0, st)) return false;
        lwork =
            lp64Workspace(wq, "pdsyev", st, pdsyevWorkspaceFloor(n, descA, st));
        std::vector<double> work(static_cast<size_t>(lwork), 0.0);
        Aloc = Aloc_input;
        info = 0;
        pdsyev_("V", "L", &n, Aloc.data(), &one, &one, descA, Wvec.data(),
                Zloc.data(), &one, &one, descZ, work.data(), &lwork, &info);
        return collective_ok(info == 0, st);
    };

    auto pdsyevd_symmetric_eigen = [&]() {
        if (!pdsyevd_available_()) return false;
        Aloc = Aloc_input;
        std::fill(Zloc.begin(), Zloc.end(), 0.0);
        std::fill(Wvec.begin(), Wvec.end(), 0.0);
        int one = 1, info = 0, lwork = -1, liwork = -1;
        double wq = 0.0;
        int iwq = 0;
        pdsyevd_("V", "L", &n, Aloc.data(), &one, &one, descA, Wvec.data(),
                 Zloc.data(), &one, &one, descZ, &wq, &lwork, &iwq, &liwork,
                 &info);
        if (!collective_ok(info == 0, st)) return false;
        lwork = lp64Workspace(wq, "pdsyevd", st,
                              pdsyevdWorkspaceFloor(n, descA, st));
        liwork =
            lp64Iworkspace(iwq, pdsyevdIworkspaceFloor(n, st), "pdsyevd", st);
        std::vector<double> work(static_cast<size_t>(lwork), 0.0);
        std::vector<int> iwork(static_cast<std::size_t>(liwork), 0);
        Aloc = Aloc_input;
        info = 0;
        pdsyevd_("V", "L", &n, Aloc.data(), &one, &one, descA, Wvec.data(),
                 Zloc.data(), &one, &one, descZ, work.data(), &lwork,
                 iwork.data(), &liwork, &info);
        return collective_ok(info == 0, st);
    };

    auto pdsyevr_symmetric_eigen = [&]() {
        if (!pdsyevr_available_()) return false;
        Aloc = Aloc_input;
        std::fill(Zloc.begin(), Zloc.end(), 0.0);
        std::fill(Wvec.begin(), Wvec.end(), 0.0);
        int one = 1, info = 0, lwork = -1, liwork = -1;
        int il = 1, iu = n, m = 0, nz = 0;
        double vl = 0.0, vu = 0.0, wq = 0.0;
        int iwq = 0;
        pdsyevr_("V", "A", "L", &n, Aloc.data(), &one, &one, descA, &vl, &vu,
                 &il, &iu, &m, &nz, Wvec.data(), Zloc.data(), &one, &one, descZ,
                 &wq, &lwork, &iwq, &liwork, &info);
        if (!collective_ok(info == 0, st)) return false;
        lwork = lp64Workspace(wq, "pdsyevr", st,
                              pdsyevrWorkspaceFloor(n, descA, st));
        liwork =
            lp64Iworkspace(iwq, pdsyevrIworkspaceFloor(n, st), "pdsyevr", st);
        std::vector<double> work(static_cast<size_t>(lwork), 0.0);
        std::vector<int> iwork(static_cast<std::size_t>(liwork), 0);
        Aloc = Aloc_input;
        info = 0;
        m = 0;
        nz = 0;
        pdsyevr_("V", "A", "L", &n, Aloc.data(), &one, &one, descA, &vl, &vu,
                 &il, &iu, &m, &nz, Wvec.data(), Zloc.data(), &one, &one, descZ,
                 work.data(), &lwork, iwork.data(), &liwork, &info);
        return collective_ok(info == 0 && m == n && nz == n, st);
    };

    const char* selected_driver = nullptr;
#ifdef GPR_LINALG_SLATE
    if (!unconstrainedLibraryReductions()) {
        Aloc = Aloc_input;
        if (collective_ok(
                slate_kernels::heev_lower(Aloc.data(), descA, n, Zloc.data(),
                                          descZ, Wvec, st),
                st))
            selected_driver = "slate_heev_canonical";
    }
#endif
    // Netlib ScaLAPACK's PDSYEVD can report INFO=0 after PDORMTR rejected its
    // internally chosen workspace (notably on narrow process grids), leaving
    // finite but invalid eigenvectors. PDSYEV is a collective eigensolver too
    // and does not take that broken PDORMTR path, so make it the portable
    // system-ScaLAPACK driver rather than accepting a false success.
    if (selected_driver == nullptr && pdsyev_symmetric_eigen()) {
        selected_driver = "pdsyev";
    } else if (selected_driver == nullptr && pdsyevr_symmetric_eigen()) {
        selected_driver = "pdsyevr";
    } else if (selected_driver == nullptr && pdsyevd_symmetric_eigen()) {
        selected_driver = "pdsyevd";
    }
#ifdef GPR_LINALG_SLATE
    if (selected_driver == nullptr) {
        Aloc = Aloc_input;
        if (!collective_ok(
                slate_kernels::heev_lower(Aloc.data(), descA, n, Zloc.data(),
                                          descZ, Wvec, st),
                st)) {
            return false;
        }
        selected_driver = "slate_heev";
    }
#endif
    if (selected_driver == nullptr) return false;

    if (st.nprocs() > 1)
        MPI_Bcast(Wvec.data(), n, MPI_DOUBLE, 0, st.world_comm());
    eigenvectors = st.gather(Zloc.data(), descZ, n, n);
    eigenvalues = Eigen::Map<Eigen::VectorXd>(Wvec.data(), n);
    const bool valid = eigenvectors.rows() == n && eigenvectors.cols() == n &&
                       eigenvalues.size() == n && eigenvectors.allFinite() &&
                       eigenvalues.allFinite();
    if (valid) {
        for (int col = 0; col < n; ++col) {
            Eigen::Index pivot = 0;
            double best = -1.0;
            for (Eigen::Index row = 0; row < n; ++row) {
                const double mag = std::abs(eigenvectors(row, col));
                if (mag > best) {
                    best = mag;
                    pivot = row;
                }
            }
            if (eigenvectors(pivot, col) < 0.0)
                eigenvectors.col(col) = -eigenvectors.col(col);
        }
        if (driver_name != nullptr) *driver_name = selected_driver;
    }
    return valid;
}

// Mode-distributed thin SVD (#89, the strong-scaling entry). Each rank passes
// the CONTIGUOUS column block it owns: A_local is m x count for the modes in
// DistributedState::col_block_range, so the (~60%) per-rank design build never
// forms the full m x n design on any single rank. The block redistributes from
// the 1 x np column grid into the block-cyclic compute grid via Cpdgemr2d, then
// pdgesvd runs exactly as distributed_thin_svd. U (m x k), S (k), V (n x k),
// k = min(m, n), gathered to replicated. Returns false on a ScaLAPACK error.
inline bool distributed_thin_svd_colblock(
    const EigenMatrix& A_local, int m, int n, EigenMatrix& U,
    Eigen::VectorXd& S, EigenMatrix& V,
    DistributedState& st = DistributedState::instance())
{
    st.initialize();
    const int k = std::min(m, n);

    int descSrc[9], descA[9], descU[9], descVT[9];
    st.make_col_desc(m, n, descSrc);  // 1 x np contiguous column blocks
    st.make_desc(m, n, descA);
    st.make_desc(m, k, descU);
    st.make_desc(k, n, descVT);
    // Cpdgemr2d and pdgesvd have no 64-bit counterpart here; refuse before
    // any work.
    for (const int* desc: {descSrc, descA, descU, descVT})
        st.require_lp64(desc, "pdgesvd");
    std::vector<double> Aloc = st.alloc_local(m, n, descA);  // block-cyclic
    std::vector<double> Uloc = st.alloc_local(m, k, descU);
    std::vector<double> VTloc = st.alloc_local(k, n, descVT);
    std::vector<double> Svec(static_cast<size_t>(k), 0.0);

    // Redistribute the per-rank column block into the compute grid. Ranks with
    // an empty block (count == 0) still participate in the collective; their
    // source pointer is unused by Cpdgemr2d so a dummy keeps it non-null.
    double dummy = 0.0;
    const double* src = A_local.size() ? A_local.data() : &dummy;
    Cpdgemr2d(m, n, src, 1, 1, descSrc, Aloc.data(), 1, 1, descA,
              st.compute_ictxt());

    const double svd_work_floor = pdgesvdWorkspaceFloor(m, n, st);
    int one = 1, info = 0, lwork = -1;
    double wq = 0.0;
    pdgesvd_("V", "V", &m, &n, Aloc.data(), &one, &one, descA, Svec.data(),
             Uloc.data(), &one, &one, descU, VTloc.data(), &one, &one, descVT,
             &wq, &lwork, &info);  // workspace query
    if (!collective_ok(info == 0, st)) return false;
    lwork = lp64Workspace(wq, "pdgesvd", st, svd_work_floor);
    std::vector<double> work(static_cast<size_t>(lwork), 0.0);
    pdgesvd_("V", "V", &m, &n, Aloc.data(), &one, &one, descA, Svec.data(),
             Uloc.data(), &one, &one, descU, VTloc.data(), &one, &one, descVT,
             work.data(), &lwork, &info);
    if (!collective_ok(info == 0, st)) return false;

    U = st.gather(Uloc.data(), descU, m, k);
    const EigenMatrix VT = st.gather(VTloc.data(), descVT, k, n);
    V = VT.transpose();  // n x k
    S = Eigen::Map<Eigen::VectorXd>(Svec.data(), k);
    return true;
}

// TSQR-based mode-distributed thin SVD (#90). The design A is distributed by
// mode-columns, so A^T is tall-skinny (N >> nobs) with its rows (modes)
// distributed across ranks -- exactly the communication-avoiding TSQR target
// (Demmel-Grigori-Hoemmen-Langou, SIAM J. Sci. Comput. 2012). Pure MPI + Eigen:
// no ScaLAPACK/BLACS, no pdgesvd, never the Gram A A^T (so cond(Psi) stays
// O(1)). The steps:
//   1. local QR of each rank's A_local^T block (count x nobs) -> R_local
//      (rloc x nobs, rloc=min(count,nobs)); each local QR is unconditioned.
//   2. Allgatherv the tiny R factors, stack, re-factor -> the global R
//      (nobs x nobs). This is the one-level reduction; for the rank counts here
//      (<= a few tens) it costs one collective of ~np*nobs^2 doubles, far below
//      pdgesvd's distributed bidiagonalization, and it sidesteps the small-
//      matrix Comm_create overhead entirely.
//   3. dense SVD of R (nobs x nobs): R = U_R S V_R^T. Since A^T = Q R with Q
//   the
//      composed (implicit) TSQR factor, A = V_R S (Q U_R)^T, so the left
//      singular vectors of A are U_A = V_R (replicated, free) and S = diag.
//   4. compose the local and stacked QR factors with U_R to form V. Applying
//      orthogonal factors preserves small singular modes without division by S.
//      The contiguous mode-row blocks are gathered to V (N x k).
// Returns U (nobs x k), S (k), V (N x k), k=min(nobs,N). TSQR is the exact QR
// of A^T to machine precision, so S matches the dense Eigen SVD. A_local is
// this rank's contiguous column block per DistributedState::col_block_range.
inline bool distributed_thin_svd_tsqr(
    const EigenMatrix& A_local, int nobs, int N, EigenMatrix& U,
    Eigen::VectorXd& S, EigenMatrix& V,
    DistributedState& st = DistributedState::instance())
{
    st.initialize();
    MPI_Comm comm = st.world_comm();
    const int np = st.nprocs();
    const int myrank = st.myrank();
    const int count = static_cast<int>(A_local.cols());
    const int k = std::min(nobs, N);
    if (k <= 0) {
        U.resize(nobs, 0);
        S.resize(0);
        V.resize(N, 0);
        return true;
    }

    std::vector<int> vrows(np, 0);
    if (np > 1) {
        MPI_Allgather(&count, 1, MPI_INT, vrows.data(), 1, MPI_INT, comm);
    } else {
        vrows[0] = count;
    }
    std::vector<int> col_offsets(np + 1, 0);
    for (int r = 0; r < np; ++r)
        col_offsets[r + 1] = col_offsets[r] + vrows[r];
    if (col_offsets[np] != N) return false;

    constexpr int kLeafCols = 64;
    const int n_leaves = (N + kLeafCols - 1) / kLeafCols;
    std::vector<int> leaf_r_rows(n_leaves, 0), leaf_r_offsets(n_leaves + 1, 0);
    for (int leaf = 0; leaf < n_leaves; ++leaf) {
        const int g0 = leaf * kLeafCols;
        const int g1 = std::min(N, g0 + kLeafCols);
        leaf_r_rows[leaf] = std::min(g1 - g0, nobs);
        leaf_r_offsets[leaf + 1] = leaf_r_offsets[leaf] + leaf_r_rows[leaf];
    }
    const int total_rows = leaf_r_offsets[n_leaves];
    const std::int64_t stacked_elems =
        static_cast<std::int64_t>(total_rows) * nobs;
    if (exceedsLp64(stacked_elems))
        throw std::length_error("TSQR: stacked R factors of " +
                                std::to_string(stacked_elems) +
                                " entries exceed the MPI count range");
    const std::int64_t gathered_elems = static_cast<std::int64_t>(N) * k;
    if (exceedsLp64(gathered_elems))
        throw std::length_error("TSQR: right singular vectors of " +
                                std::to_string(gathered_elems) +
                                " entries exceed the MPI count range");

    // Route columns from rank-contiguous input blocks into fixed 64-mode leaves
    // so every leaf QR factor is independent of np.
    std::vector<EigenMatrix> my_leaf_cols;
    std::vector<int> my_leaves;
    for (int leaf = myrank; leaf < n_leaves; leaf += np) {
        const int g0 = leaf * kLeafCols;
        const int g1 = std::min(N, g0 + kLeafCols);
        my_leaves.push_back(leaf);
        my_leaf_cols.emplace_back(nobs, g1 - g0);
    }

    if (np == 1) {
        for (std::size_t idx = 0; idx < my_leaves.size(); ++idx) {
            const int leaf = my_leaves[idx];
            const int g0 = leaf * kLeafCols;
            const int len = static_cast<int>(my_leaf_cols[idx].cols());
            my_leaf_cols[idx] = A_local.middleCols(g0, len);
        }
    } else {
        std::vector<int> send_cols(np, 0), recv_cols(np, 0);
        const int my_g0 = col_offsets[myrank];
        const int my_g1 = col_offsets[myrank + 1];
        for (int g = my_g0; g < my_g1; ++g)
            ++send_cols[(g / kLeafCols) % np];
        for (int src = 0; src < np; ++src) {
            for (int g = col_offsets[src]; g < col_offsets[src + 1]; ++g) {
                if ((g / kLeafCols) % np == myrank) ++recv_cols[src];
            }
        }
        std::vector<int> send_counts(np, 0), send_displs(np, 0);
        std::vector<int> recv_counts(np, 0), recv_displs(np, 0);
        int send_total = 0, recv_total = 0;
        for (int r = 0; r < np; ++r) {
            if (exceedsLp64(static_cast<std::int64_t>(send_total) +
                            static_cast<std::int64_t>(send_cols[r]) * nobs) ||
                exceedsLp64(static_cast<std::int64_t>(recv_total) +
                            static_cast<std::int64_t>(recv_cols[r]) * nobs))
                throw std::length_error(
                    "TSQR: leaf redistribution exceeds the MPI count range");
            send_displs[r] = send_total;
            send_counts[r] = send_cols[r] * nobs;
            send_total += send_counts[r];
            recv_displs[r] = recv_total;
            recv_counts[r] = recv_cols[r] * nobs;
            recv_total += recv_counts[r];
        }
        std::vector<double> send_buf(std::max(1, send_total), 0.0);
        std::vector<int> cursor = send_displs;
        for (int g = my_g0; g < my_g1; ++g) {
            const int dst = (g / kLeafCols) % np;
            std::copy_n(A_local.col(g - my_g0).data(), nobs,
                        send_buf.data() + cursor[dst]);
            cursor[dst] += nobs;
        }
        std::vector<double> recv_buf(std::max(1, recv_total), 0.0);
        MPI_Alltoallv(send_buf.data(), send_counts.data(), send_displs.data(),
                      MPI_DOUBLE, recv_buf.data(), recv_counts.data(),
                      recv_displs.data(), MPI_DOUBLE, comm);

        int rpos = 0;
        for (int src = 0; src < np; ++src) {
            for (int g = col_offsets[src]; g < col_offsets[src + 1]; ++g) {
                const int leaf = g / kLeafCols;
                if (leaf % np != myrank) continue;
                const std::size_t local_leaf =
                    static_cast<std::size_t>((leaf - myrank) / np);
                const int col_in_leaf = g - leaf * kLeafCols;
                std::copy_n(recv_buf.data() + rpos, nobs,
                            my_leaf_cols[local_leaf].col(col_in_leaf).data());
                rpos += nobs;
            }
        }
    }

    // 1. Fixed-leaf QR of each owned leaf^T and canonical stacking into R_all.
    EigenMatrix R_all = EigenMatrix::Zero(total_rows, nobs);
    std::vector<Eigen::HouseholderQR<EigenMatrix>> qr_leaves(my_leaves.size());
    for (std::size_t idx = 0; idx < my_leaves.size(); ++idx) {
        const int leaf = my_leaves[idx];
        const int rloc = leaf_r_rows[leaf];
        const EigenMatrix At = my_leaf_cols[idx].transpose();
        qr_leaves[idx].compute(At);
        R_all.middleRows(leaf_r_offsets[leaf], rloc) =
            qr_leaves[idx]
                .matrixQR()
                .topRows(rloc)
                .template triangularView<Eigen::Upper>();
    }
    if (np > 1) {
        replicate_owned_values(R_all.data(),
                               static_cast<std::size_t>(R_all.size()),
                               st.communication()->view());
    }

    // 2. Global R then its dense SVD with deterministic singular-vector signs.
    Eigen::HouseholderQR<EigenMatrix> qr_all(R_all);
    const int r_final_rows = std::min(total_rows, nobs);
    const EigenMatrix R_final = qr_all.matrixQR()
                                    .topRows(r_final_rows)
                                    .template triangularView<Eigen::Upper>();
    Eigen::BDCSVD<EigenMatrix> svdR(R_final,
                                    Eigen::ComputeThinU | Eigen::ComputeThinV);
    S = svdR.singularValues().head(k);
    U = svdR.matrixV().leftCols(k);
    EigenMatrix U_R = svdR.matrixU().leftCols(k);
    for (int col = 0; col < k; ++col) {
        Eigen::Index pivot = 0;
        double best = -1.0;
        for (Eigen::Index row = 0; row < U.rows(); ++row) {
            const double mag = std::abs(U(row, col));
            if (mag > best) {
                best = mag;
                pivot = row;
            }
        }
        if (U(pivot, col) < 0.0) {
            U.col(col) = -U.col(col);
            U_R.col(col) = -U_R.col(col);
        }
    }

    // 3. V = Q_leaf Q_stacked U_R assembled into global mode rows.
    EigenMatrix stacked_vectors = EigenMatrix::Zero(total_rows, k);
    stacked_vectors.topRows(U_R.rows()) = U_R;
    stacked_vectors = (qr_all.householderQ() * stacked_vectors).eval();

    V.setZero(N, k);
    for (std::size_t idx = 0; idx < my_leaves.size(); ++idx) {
        const int leaf = my_leaves[idx];
        const int g0 = leaf * kLeafCols;
        const int leaf_len = static_cast<int>(my_leaf_cols[idx].cols());
        const int rloc = leaf_r_rows[leaf];
        EigenMatrix local_vectors = EigenMatrix::Zero(leaf_len, k);
        local_vectors.topRows(rloc) =
            stacked_vectors.middleRows(leaf_r_offsets[leaf], rloc);
        V.middleRows(g0, leaf_len) =
            qr_leaves[idx].householderQ() * local_vectors;
    }
    if (np > 1) {
        replicate_owned_values(V.data(), static_cast<std::size_t>(V.size()),
                               st.communication()->view());
    }
    return true;
}

inline EigenMatrix back_solve_mat(
    const EigenMatrix& L, const EigenMatrix& B,
    DistributedState& st = DistributedState::instance())
{
    const int m = static_cast<int>(B.rows());
    const int ncols = static_cast<int>(B.cols());

    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(L, m, "back_solve_mat", st);
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9];
    std::vector<double> b_buf = st.scatter(B, m, ncols, desc_b);
    cached_trsm_left_lower(m, ncols, b_buf.data(), desc_b,
                           /*transpose=*/true, "back_solve_mat", st);
    return st.gather(b_buf.data(), desc_b, m, ncols);
}

/// Column-wise sums of squares of a block-cyclic matrix whose tiles are
/// owned whole by one rank. Each tile column contributes a partial sum
/// accumulated in a fixed order inside the tile; the partials enter an exact
/// accumulator, so the replicated result is independent of the grid.
inline Eigen::VectorXd columnSquaredNormsExact(const std::vector<double>& buf,
                                               const int* desc, int m,
                                               int ncols, DistributedState& st)
{
    const int nb = desc[4];
    const int lld = desc[8];
    const int local_cols = st.local_cols(ncols);
    std::vector<ExactSum> total(static_cast<std::size_t>(ncols));
    parallelFor(static_cast<long>(local_cols), [&](long lj) {
        const int local_j = static_cast<int>(lj);
        const int global_j =
            st.global_index_for_local(local_j, desc[5], st.mycol(), st.npcol());
        if (global_j >= ncols) return;
        const double* column =
            buf.data() + static_cast<std::size_t>(local_j) * lld;
        ExactSum& accum = total[static_cast<std::size_t>(global_j)];
        for (int tile = st.myrow(); tile * nb < m; tile += st.nprow()) {
            const int begin = (tile / st.nprow()) * nb;
            const int rows = std::min(nb, m - tile * nb);
            CompensatedSum partial;
            for (int r = 0; r < rows; ++r)
                partial.addProduct(column[begin + r], column[begin + r]);
            accum.add(partial.sum);
            accum.add(partial.corr);
        }
    });
    exact_sum_bcast(total.data(), ncols, st);
    Eigen::VectorXd result(ncols);
    for (int j = 0; j < ncols; ++j)
        result(j) = total[static_cast<std::size_t>(j)].value();
    return result;
}

inline Eigen::VectorXd columnSchurComplementsExact(
    const std::vector<double>& buf, const int* desc, int m, int ncols,
    const Eigen::VectorXd& prior, DistributedState& st)
{
    if (prior.size() != ncols)
        throw std::invalid_argument(
            "bordered Cholesky prior and cross covariance disagree");
    const int nb = desc[4];
    const int lld = desc[8];
    const int local_cols = st.local_cols(ncols);
    std::vector<ExactSum> total(static_cast<std::size_t>(ncols));
    parallelFor(static_cast<long>(local_cols), [&](long lj) {
        const int local_j = static_cast<int>(lj);
        const int global_j =
            st.global_index_for_local(local_j, desc[5], st.mycol(), st.npcol());
        if (global_j >= ncols) return;
        const double* column =
            buf.data() + static_cast<std::size_t>(local_j) * lld;
        ExactSum& accum = total[static_cast<std::size_t>(global_j)];
        for (int tile = st.myrow(); tile * nb < m; tile += st.nprow()) {
            const int begin = (tile / st.nprow()) * nb;
            const int rows = std::min(nb, m - tile * nb);
            for (int row = 0; row < rows; ++row)
                accum.addSquare(column[begin + row], /*negative=*/true);
        }
    });
    exact_sum_bcast(total.data(), ncols, st);
    Eigen::VectorXd result(ncols);
    parallelFor(static_cast<long>(ncols), [&](long col) {
        const int column = static_cast<int>(col);
        total[static_cast<std::size_t>(column)].add(prior(column));
        result(column) = total[static_cast<std::size_t>(column)].value();
    });
    return result;
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& L, const EigenMatrix& B,
    DistributedState& st = DistributedState::instance())
{
    const int m = static_cast<int>(B.rows());
    const int ncols = static_cast<int>(B.cols());

    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(L, m, "forward_solve_mat_colwise_squared_norm",
                                 st);
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9];
    std::vector<double> b_buf = st.scatter(B, m, ncols, desc_b);
    cached_trsm_left_lower(m, ncols, b_buf.data(), desc_b,
                           /*transpose=*/false,
                           "forward_solve_mat_colwise_squared_norm", st);

    return columnSquaredNormsExact(b_buf, desc_b, m, ncols, st);
}

/// Relative forward error of a Schur complement formed from the cached
/// distributed factor (choleskySchurRelativeError). ||L||_F is summed over
/// the lower triangle of the local blocks. ||L^-1||_1 is
/// upperInverseNorm1FromResidual: the 1-norm of the inverse from one cached
/// triangular solve, corrected by the residual of that solve. A column-sum
/// lift alone leaves out the triangular-solve error and is not a
/// certificate. The factor itself is never gathered. Every rank receives the
/// same value, and every rank must call it.
inline double cachedFactorSchurRelativeError(
    int m, DistributedState& st = DistributedState::instance())
{
    const int* desc = st.cached_L_desc();
    const double* factor = st.cached_L();
    const int myrow = st.myrow(), mycol = st.mycol();
    const int nprow = st.nprow(), npcol = st.npcol();
    const int row_coord = (myrow - desc[6] + nprow) % nprow;
    const int col_coord = (mycol - desc[7] + npcol) % npcol;
    const int rows = numroc_(&m, &desc[4], &myrow, &desc[6], &nprow);
    const int cols = numroc_(&m, &desc[5], &mycol, &desc[7], &npcol);
    const std::size_t lld = static_cast<std::size_t>(desc[8]);
    ExactAccumulator<2> square;
    for (int j = 0; j < cols; ++j) {
        const int gj = st.global_index_for_local(j, desc[5], col_coord, npcol);
        for (int i = 0; i < rows; ++i) {
            const int gi =
                st.global_index_for_local(i, desc[4], row_coord, nprow);
            if (gi < gj) continue;
            const double value = factor[static_cast<std::size_t>(i) +
                                        static_cast<std::size_t>(j) * lld];
            square.addSquare(value);
        }
    }
    exact_sum_bcast(&square, 1, st);
    const double frobenius = std::sqrt(square.value());

    const EigenMatrix identity = EigenMatrix::Identity(m, m);
    int descriptor[9];
    std::vector<double> buffer = st.scatter(identity, m, m, descriptor);
    cached_trsm_left_lower(m, m, buffer.data(), descriptor, false,
                           "bordered_cholesky_conditioning", st);
    const EigenMatrix inverse = st.gather(buffer.data(), descriptor, m, m);
    const double infinity = std::numeric_limits<double>::infinity();
    double inverse_norm = infinity;
    if (m > 0 && inverse.rows() == m && inverse.cols() == m &&
        inverse.allFinite()) {
        Eigen::MatrixXd product = Eigen::MatrixXd::Zero(m, m);
        Eigen::VectorXd column_abs = Eigen::VectorXd::Zero(m);
        // Each lower-triangular entry is owned by one rank. Summing the
        // rounded partials with MPI_Allreduce follows the reduction tree, so
        // np=1 and np>1 can disagree. ExactSum records every product, and
        // exact_sum_bcast sums those integers with MPI_Allreduce. The sum is
        // exact only because integer addition is associative, so value()
        // rounds once to the same bits on every rank and every rank count.
        std::vector<ExactAccumulator<1>> column_sum(static_cast<std::size_t>(m));
        for (int j = 0; j < cols; ++j) {
            const int gj =
                st.global_index_for_local(j, desc[5], col_coord, npcol);
            for (int i = 0; i < rows; ++i) {
                const int gi =
                    st.global_index_for_local(i, desc[4], row_coord, nprow);
                if (gi < gj) continue;
                const double value = factor[static_cast<std::size_t>(i) +
                                            static_cast<std::size_t>(j) * lld];
                column_sum[static_cast<std::size_t>(gj)].add(std::abs(value));
            }
        }
        exact_sum_bcast(column_sum.data(), m, st);
        for (int column = 0; column < m; ++column)
            column_abs(column) =
                column_sum[static_cast<std::size_t>(column)].value();
        // One row-chunk of ExactSums is enough to hold the products. Every
        // rank takes the same chunks, so the reductions stay aligned.
        constexpr int kRowChunk = 4;
        for (int row0 = 0; row0 < m; row0 += kRowChunk) {
            const int nchunk = std::min(kRowChunk, m - row0);
            const int count = nchunk * m;
            std::vector<ExactAccumulator<2>> partial(static_cast<std::size_t>(count));
            for (int j = 0; j < cols; ++j) {
                const int gj =
                    st.global_index_for_local(j, desc[5], col_coord, npcol);
                for (int i = 0; i < rows; ++i) {
                    const int gi =
                        st.global_index_for_local(i, desc[4], row_coord, nprow);
                    if (gi < gj || gi < row0 || gi >= row0 + nchunk) continue;
                    const double value =
                        factor[static_cast<std::size_t>(i) +
                               static_cast<std::size_t>(j) * lld];
                    if (value == 0.0) continue;
                    ExactAccumulator<2>* const row =
                        partial.data() + static_cast<std::size_t>(gi - row0) *
                                             static_cast<std::size_t>(m);
                    for (int k = 0; k < m; ++k)
                        row[k].addProduct(value, inverse(gj, k));
                }
            }
            exact_sum_bcast(partial.data(), count, st);
            for (int r = 0; r < nchunk; ++r) {
                for (int k = 0; k < m; ++k) {
                    product(row0 + r, k) =
                        partial[static_cast<std::size_t>(r) *
                                    static_cast<std::size_t>(m) +
                                static_cast<std::size_t>(k)]
                            .value();
                }
            }
        }
        const double computed = inverse.cwiseAbs().colwise().sum().maxCoeff();
        const Eigen::MatrixXd residual = identity - product;
        const double residual_norm =
            residual.allFinite()
                ? residual.cwiseAbs().colwise().sum().maxCoeff()
                : infinity;
        const double factor_norm = column_abs.maxCoeff();
        inverse_norm = upperInverseNorm1FromResidual(computed, residual_norm,
                                                     factor_norm, m);
    }
    return choleskySchurRelativeError(m, frobenius, inverse_norm);
}

/// requireStablePosteriorVariance over a Schur diagonal formed from the
/// cached distributed factor. The diagonal is replicated, so every rank
/// asks for the conditioning together or none does, and every rank throws
/// together.
inline void requireCachedFactorSchurDiagonal(Eigen::VectorXd& diagonal,
                                             const Eigen::VectorXd& prior,
                                             int m, DistributedState& st)
{
    requireStableSchurDiagonal(
        diagonal, prior, [&] { return cachedFactorSchurRelativeError(m, st); });
}

inline Eigen::VectorXd bordered_cholesky_diagonal(
    const EigenMatrix& L, const EigenMatrix& B, const Eigen::VectorXd& prior,
    DistributedState& st = DistributedState::instance())
{
    const int m = static_cast<int>(B.rows());
    const int ncols = static_cast<int>(B.cols());
    if (prior.size() != ncols)
        throw std::invalid_argument(
            "bordered Cholesky prior and cross covariance disagree");
    if (m == 0 || ncols == 0) {
        Eigen::VectorXd diagonal = prior;
        requireStablePosteriorVariance(diagonal, prior);
        return diagonal;
    }

    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(L, m, "bordered_cholesky_diagonal", st);
        int descriptor[9];
        std::vector<double> factor = st.scatter(L, m, m, descriptor);
        st.cache_L(std::move(factor), descriptor, m);
    }

    int descriptor[9];
    std::vector<double> cross = st.scatter(B, m, ncols, descriptor);
    cached_trsm_left_lower(m, ncols, cross.data(), descriptor,
                           /*transpose=*/false, "bordered_cholesky_diagonal",
                           st);
    Eigen::VectorXd diagonal =
        columnSchurComplementsExact(cross, descriptor, m, ncols, prior, st);
    requireCachedFactorSchurDiagonal(diagonal, prior, m, st);
    return diagonal;
}

/// Distributed bilinear form M = (L^{-1} KK)^T (L^{-1} KK).
///
/// Given the lower Cholesky factor L of the training kernel K (m x m,
/// scattered into the DistributedState cache on first use, reused on
/// subsequent calls) and a distributed cross-covariance buffer KK_dist
/// (m x ncols, block-cyclic with descriptor desc_kk), returns the small
/// ncols x ncols matrix M = (L^{-1} KK)^T (L^{-1} KK).
///
/// Used by GaussianProcessRegression::calculateObservationPosteriorCovariance
/// to compute the posterior covariance between joint query channels:
///     K_post(i, j) = K_qq(i, j) - M(i, j),
/// since K^{-1} = L^{-T} L^{-1} so KK^T K^{-1} KK = (L^{-1} KK)^T
/// (L^{-1} KK).
///
/// The factor, triangular solve and symmetric product stay distributed.
/// Only the ncols x ncols result is gathered for the caller.
inline EigenMatrix forward_solve_mat_bilinear_distributed(
    const EigenMatrix& L, std::vector<double> b_buf, const int* desc_b, int m,
    int ncols, DistributedState& st = DistributedState::instance(),
    const Eigen::VectorXd* prior = nullptr,
    Eigen::VectorXd* posterior_diagonal = nullptr)
{
    if (m == 0 || ncols == 0) {
        // Nothing is observed (or nothing is queried), so the Gram matrix is
        // zero and the posterior diagonal is the prior itself. The caller
        // reads *posterior_diagonal whenever it passed one in.
        if (prior != nullptr && posterior_diagonal != nullptr) {
            if (prior->size() != ncols)
                throw std::invalid_argument(
                    "bordered Cholesky prior and cross covariance disagree");
            *posterior_diagonal = *prior;
            if (stablePosteriorVarianceEnabled())
                requireStablePosteriorVariance(*posterior_diagonal, *prior);
        }
        return EigenMatrix::Zero(ncols, ncols);
    }
    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(L, m, "forward_solve_mat_bilinear_distributed",
                                 st);
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int local_desc_b[9];
    std::copy_n(desc_b, 9, local_desc_b);
    cached_trsm_left_lower(m, ncols, b_buf.data(), local_desc_b,
                           /*transpose=*/false,
                           "forward_solve_mat_bilinear_distributed", st);
    if (prior != nullptr && posterior_diagonal != nullptr) {
        *posterior_diagonal = columnSchurComplementsExact(b_buf, local_desc_b,
                                                          m, ncols, *prior, st);
        if (stablePosteriorVarianceEnabled())
            requireCachedFactorSchurDiagonal(*posterior_diagonal, *prior, m,
                                             st);
    }

#ifdef GPR_LINALG_SLATE
    if (st.reproducible()) {
        slate_kernels::configure_nested_blas_threading(st);
        const EigenMatrix solved =
            st.gather(b_buf.data(), local_desc_b, m, ncols);
        return canonical::gramTiles(solved, local_desc_b[4]);
    }
    int desc_product[9];
    st.make_desc(ncols, ncols, desc_product);
    std::vector<double> product(
        static_cast<std::size_t>(desc_product[8]) * st.local_cols(ncols), 0.0);
    if (!slate_kernels::gram_lower(b_buf.data(), local_desc_b, m, ncols,
                                   product.data(), desc_product, st))
        throw std::runtime_error("SLATE posterior covariance product failed");
    const EigenMatrix gathered =
        st.gather(product.data(), desc_product, ncols, ncols);
    return gathered.selfadjointView<Eigen::Lower>();
#else
    int desc_product[9];
    st.make_desc(ncols, ncols, desc_product);
    if (st.reproducible() ||
        st.tile_kernels(local_desc_b, "pdsyrk", desc_product)) {
        // The solved block is replicated and multiplied in a fixed tile
        // order, so the covariance carries the same bits on every grid.
        const EigenMatrix solved =
            st.gather(b_buf.data(), local_desc_b, m, ncols);
        return canonical::gramTiles(solved, local_desc_b[4]);
    }
    std::vector<double> product(
        static_cast<std::size_t>(desc_product[8]) * st.local_cols(ncols), 0.0);
    const int one = 1;
    const double alpha = 1.0, beta = 0.0;
    pdsyrk_("L", "T", &ncols, &m, &alpha, b_buf.data(), &one, &one,
            local_desc_b, &beta, product.data(), &one, &one, desc_product);
    const EigenMatrix gathered =
        st.gather(product.data(), desc_product, ncols, ncols);
    return gathered.selfadjointView<Eigen::Lower>();
#endif
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm_distributed(
    const EigenMatrix& L, std::vector<double> b_buf, const int* desc_b, int m,
    int ncols, DistributedState& st = DistributedState::instance())
{
    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(
            L, m, "forward_solve_mat_colwise_squared_norm_distributed", st);
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int local_desc_b[9];
    std::copy_n(desc_b, 9, local_desc_b);
    cached_trsm_left_lower(m, ncols, b_buf.data(), local_desc_b,
                           /*transpose=*/false,
                           "forward_solve_mat_colwise_squared_norm_distributed",
                           st);

    return columnSquaredNormsExact(b_buf, local_desc_b, m, ncols, st);
}

inline Eigen::VectorXd bordered_cholesky_diagonal_distributed(
    const EigenMatrix& L, std::vector<double> b_buf, const int* desc_b, int m,
    int ncols, const Eigen::VectorXd& prior,
    DistributedState& st = DistributedState::instance())
{
    if (prior.size() != ncols)
        throw std::invalid_argument(
            "bordered Cholesky prior and cross covariance disagree");
    if (m == 0 || ncols == 0) {
        Eigen::VectorXd diagonal = prior;
        requireStablePosteriorVariance(diagonal, prior);
        return diagonal;
    }
    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(L, m, "bordered_cholesky_diagonal_distributed",
                                 st);
        int descriptor[9];
        std::vector<double> factor = st.scatter(L, m, m, descriptor);
        st.cache_L(std::move(factor), descriptor, m);
    }

    int descriptor[9];
    std::copy_n(desc_b, 9, descriptor);
    cached_trsm_left_lower(m, ncols, b_buf.data(), descriptor,
                           /*transpose=*/false,
                           "bordered_cholesky_diagonal_distributed", st);
    Eigen::VectorXd diagonal =
        columnSchurComplementsExact(b_buf, descriptor, m, ncols, prior, st);
    requireCachedFactorSchurDiagonal(diagonal, prior, m, st);
    return diagonal;
}

/// Diagonal of (L L^T)^-1 from distributed columns of L^-1.
/// Triangular inversion avoids solving for the known zero upper triangle.
/// The owned factor is immutable; only the resulting diagonal is replicated.
inline Eigen::VectorXd cholesky_inverse_diagonal_distributed(
    const EigenMatrix& L, int order,
    DistributedState& st = DistributedState::instance())
{
    if (order <= 0) return Eigen::VectorXd();
    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != order) {
        requireRebuildableDenseL(L, order,
                                 "cholesky_inverse_diagonal_distributed", st);
        int desc[9];
        std::vector<double> local_factor = st.scatter(L, order, order, desc);
        st.cache_L(std::move(local_factor), desc, order);
    }
    if (st.reproducible() || st.tile_kernels(st.cached_L_desc(), "pdtrtri")) {
        // Column j of L^{-1} has squared norm (K^{-1})_{jj}. The tile-ordered
        // solve and the exact column sums give the same bits on every grid.
        ScopedTileKernelThreads tile_threads(st);
        const int* descriptor = st.cached_L_desc();
        const std::size_t count =
            static_cast<std::size_t>(descriptor[8]) * st.local_cols(order);
        std::vector<double> work(std::max<std::size_t>(1, count), 0.0);
        {
            const canonical::TileGeometry g =
                canonical::geometryOf(st, descriptor);
            for (int k = 0; k < g.tiles(order); ++k) {
                if (g.ownerRow(k) != g.myrow || g.ownerCol(k) != g.mycol)
                    continue;
                const int bk = g.span(k, order);
                canonical::tileAt(work.data(), descriptor[8], g, k, k, bk, bk)
                    .setIdentity();
            }
        }
        canonical::trsm(st, canonical::Triangle::Lower, st.cached_L(),
                        descriptor, work.data(), descriptor, order, order,
                        true);
        return columnSquaredNormsExact(work, descriptor, order, order, st);
    }
#ifndef GPR_LINALG_SLATE
    ScopedSolveThreads solve_threads;
    const int* descriptor = st.cached_L_desc();
    const int stride = descriptor[8];
    const int rows = st.local_rows(order), columns = st.local_cols(order);
    const std::size_t count = static_cast<std::size_t>(stride) * columns;
    std::vector<double> work(std::max<std::size_t>(1, count), 0.0);
    if (rows > 0 && columns > 0) std::copy_n(st.cached_L(), count, work.data());
    const int one = 1;
    int info = 0;
    ScalapackLib::instance().pdtrtri("L", "N", &order, work.data(), &one, &one,
                                     descriptor, &info);
    if (info != 0) return Eigen::VectorXd{};
    std::vector<ExactAccumulator<2>> exact_diagonal(static_cast<std::size_t>(order));
    for (int column = 0; column < columns; ++column) {
        const int global_column = st.global_index_for_local(
            column, st.block_size(), st.mycol(), st.npcol());
        if (global_column >= order) continue;
        for (int row = 0; row < rows; ++row) {
            const int global_row = st.global_index_for_local(
                row, st.block_size(), st.myrow(), st.nprow());
            if (global_row < global_column || global_row >= order) continue;
            const double value =
                work[row + static_cast<std::size_t>(column) * stride];
            exact_diagonal[static_cast<std::size_t>(global_column)].addProduct(
                value, value);
        }
    }
    if (st.nprocs() > 1)
        exact_sum_bcast(exact_diagonal.data(), order,
                        st.communication()->view());
    Eigen::VectorXd diagonal(order);
    for (int i = 0; i < order; ++i)
        diagonal(i) = exact_diagonal[static_cast<std::size_t>(i)].value();
    return diagonal;
#else
    int desc_identity[9];
    std::vector<double> identity = st.alloc_local(order, order, desc_identity);
    if (identity.empty()) identity.resize(1, 0.0);
    const int local_rows = st.local_rows(order);
    const int local_cols = st.local_cols(order);
    for (int local_j = 0; local_j < local_cols; ++local_j) {
        const int global_j = st.global_index_for_local(local_j, st.block_size(),
                                                       st.mycol(), st.npcol());
        if (global_j >= order ||
            (global_j / st.block_size()) % st.nprow() != st.myrow())
            continue;
        const int local_i = st.local_index_for_global(global_j, st.block_size(),
                                                      st.myrow(), st.nprow());
        if (local_i >= 0 && local_i < local_rows) {
            identity[static_cast<size_t>(local_j) * local_rows + local_i] = 1.0;
        }
    }
    return forward_solve_mat_colwise_squared_norm_distributed(
        L, std::move(identity), desc_identity, order, order, st);
#endif
}

inline Eigen::VectorXd forward_solve(
    const EigenMatrix& L, const Eigen::VectorXd& b,
    DistributedState& st = DistributedState::instance())
{
    const int m = static_cast<int>(b.size());

    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(L, m, "forward_solve", st);
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9], ncols = 1;
    std::vector<double> b_buf = st.scatter_colvector_root(b, m, desc_b);
    cached_trsm_left_lower(m, ncols, b_buf.data(), desc_b,
                           /*transpose=*/false, "forward_solve", st);
    EigenMatrix X = st.gather(b_buf.data(), desc_b, m, ncols);
    return X.col(0);
}

inline Eigen::VectorXd back_solve(
    const EigenMatrix& L, const Eigen::VectorXd& b,
    DistributedState& st = DistributedState::instance())
{
    const int m = static_cast<int>(b.size());

    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(L, m, "back_solve", st);
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9], ncols = 1;
    std::vector<double> x_buf = st.scatter_colvector_root(b, m, desc_b);
    cached_trsm_left_lower(m, ncols, x_buf.data(), desc_b,
                           /*transpose=*/true, "back_solve", st);
    EigenMatrix X = st.gather(x_buf.data(), desc_b, m, ncols);
    return X.col(0);
}

inline double trace_cholesky_solve_scalapack(
    const EigenMatrix& L, const EigenMatrix& B,
    DistributedState& st = DistributedState::instance())
{
    const int m = static_cast<int>(B.rows());
    const int ncols = static_cast<int>(B.cols());

    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(L, m, "trace_cholesky_solve_scalapack", st);
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9];
    std::vector<double> work = st.scatter(B, m, ncols, desc_b);
    cached_trsm_left_lower(m, ncols, work.data(), desc_b,
                           /*transpose=*/false,
                           "trace_cholesky_solve_scalapack", st);
    cached_trsm_left_lower(m, ncols, work.data(), desc_b,
                           /*transpose=*/true, "trace_cholesky_solve_scalapack",
                           st);

    const int diag_n = std::min(m, ncols);
    const int local_rows = st.local_rows(m);
    // The diagonal entries are deterministic doubles; an exact accumulator
    // makes the trace independent of how the diagonal is distributed.
    ExactAccumulator<1> local_trace;
    for (int i = 0; i < diag_n; ++i) {
        const int owner_row = (i / st.block_size()) % st.nprow();
        const int owner_col = (i / st.block_size()) % st.npcol();
        if (owner_row != st.myrow() || owner_col != st.mycol()) continue;

        const int local_i = st.local_index_for_global(i, st.block_size(),
                                                      st.myrow(), st.nprow());
        const int local_j = st.local_index_for_global(i, st.block_size(),
                                                      st.mycol(), st.npcol());
        local_trace.add(work[static_cast<size_t>(local_i) +
                             static_cast<size_t>(local_j) * local_rows]);
    }

    exact_sum_bcast(&local_trace, 1, st);
    return local_trace.value();
}

// Compute the rank-local contribution to trace(C^{-1} B) using the cached
// distributed Cholesky factor; no MPI reduction is performed. Callers that
// evaluate several B matrices in a row should accumulate the per-call local
// values into a vector and reduce them with a single ordered_sum_bcast, which
// trades 2 * n_calls MPI collectives for 2 without altering the per-call
// PDTRSM math (so the reduction-order sensitivity that sank e47e89b2 cannot
// reappear here).
inline ExactSum trace_cholesky_solve_scalapack_distributed_local(
    const EigenMatrix& L, const double* B_dist, const int* desc_b, int m,
    int ncols, DistributedState& st = DistributedState::instance())
{
    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != m) {
        requireRebuildableDenseL(
            L, m, "trace_cholesky_solve_scalapack_distributed_local", st);
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    const int local_rows = st.local_rows(m);
    const int local_cols = st.local_cols(ncols);
    std::vector<double> work(
        B_dist, B_dist + static_cast<size_t>(local_rows) * local_cols);

    cached_trsm_left_lower(m, ncols, work.data(), desc_b,
                           /*transpose=*/false,
                           "trace_cholesky_solve_scalapack_distributed_local",
                           st);
    cached_trsm_left_lower(m, ncols, work.data(), desc_b,
                           /*transpose=*/true,
                           "trace_cholesky_solve_scalapack_distributed_local",
                           st);

    const int diag_n = std::min(m, ncols);
    ExactSum local_trace;
    for (int i = 0; i < diag_n; ++i) {
        const int owner_row = (i / st.block_size()) % st.nprow();
        const int owner_col = (i / st.block_size()) % st.npcol();
        if (owner_row != st.myrow() || owner_col != st.mycol()) continue;

        const int local_i = st.local_index_for_global(i, st.block_size(),
                                                      st.myrow(), st.nprow());
        const int local_j = st.local_index_for_global(i, st.block_size(),
                                                      st.mycol(), st.npcol());
        local_trace.add(work[static_cast<size_t>(local_i) +
                             static_cast<size_t>(local_j) * local_rows]);
    }

    return local_trace;
}

inline double trace_cholesky_solve_scalapack_distributed(
    const EigenMatrix& L, const double* B_dist, const int* desc_b, int m,
    int ncols, DistributedState& st = DistributedState::instance())
{
    ExactSum trace = trace_cholesky_solve_scalapack_distributed_local(
        L, B_dist, desc_b, m, ncols, st);
    exact_sum_bcast(&trace, 1, st);
    return trace.value();
}

/**
 * Lower triangle of C^{-1}, in the layout of the cached factor of order n
 * (L, when not empty, replaces the cache first). The reproducible
 * factorization forms it with the tile-ordered inverse, whose bits do not
 * depend on the grid; the library factorization uses pdpotri. The inverse
 * costs about 2n^3/3, against 2n^3 for substitutions on n columns. It is
 * returned, not cached. Returns false when the library inverse fails.
 */
inline bool factor_inverse_lower(const EigenMatrix& L, int n,
                                 std::vector<double>& inverse, int* desc,
                                 DistributedState& st)
{
    if (L.size() != 0 || !st.has_cached_L() || st.cached_n() != n) {
        requireRebuildableDenseL(L, n, "factor_inverse_lower", st);
        int factor_desc[9];
        std::vector<double> Lbuf = st.scatter(L, n, n, factor_desc);
        st.cache_L(std::move(Lbuf), factor_desc, n);
    }
    std::copy_n(st.cached_L_desc(), 9, desc);
    const auto copyFactor = [&] {
        inverse.assign(st.cached_L(),
                       st.cached_L() + static_cast<size_t>(st.local_rows(n)) *
                                           st.local_cols(n));
    };
#ifdef GPR_LINALG_SLATE
    if (st.reproducible()) {
        slate_kernels::configure_nested_blas_threading(st);
        if (!st.has_cached_U())
            st.cache_U(canonical::transposeFactor(st, st.cached_L(), desc, n));
        canonical::choleskyInverseLower(st, st.cached_L(), desc, n, inverse,
                                        st.cached_U());
        return true;
    }
    copyFactor();
    return slate_kernels::potri_lower(inverse.data(), desc, n, st);
#else
    if (st.reproducible() || st.tile_kernels(desc, "pdpotri")) {
        // The transposed factor serves the back substitutions too; keep it
        // with the factor rather than build a second one here.
        ScopedTileKernelThreads tile_threads(st);
        if (!st.has_cached_U())
            st.cache_U(canonical::transposeFactor(st, st.cached_L(), desc, n));
        canonical::choleskyInverseLower(st, st.cached_L(), desc, n, inverse,
                                        st.cached_U());
        return true;
    }
    copyFactor();
    ScopedSolveThreads solve_threads;
    int info = 0, one = 1;
    pdpotri_("L", &n, inverse.data(), &one, &one, desc, &info);
    return info == 0;
#endif
}

/**
 * This rank's exact share of tr(A B) for symmetric n x n matrices: A is
 * read on its lower triangle in the layout of desc (leading dimension
 * lda), and b(i, j) returns entry (i, j) of B for i >= j. Off-diagonal
 * products count twice. Every product enters the accumulator exactly, so
 * the merged sum does not depend on how the entries are distributed.
 */
template <class Entry>
inline ExactSum trace_lower_symmetric_local(const double* A, int lda, int n,
                                            Entry&& b, DistributedState& st)
{
    const int lr = st.local_rows(n), lc = st.local_cols(n);
    const int nb = st.block_size();
    // One accumulator per block of local columns on the tile threads; exact
    // accumulators merge exactly, in any order.
    const long blocks = (lc + nb - 1) / nb;
    std::vector<ExactSum> partial(static_cast<size_t>(std::max(1L, blocks)));
    parallelFor(blocks, [&](long block) {
        ExactSum& sum = partial[static_cast<size_t>(block)];
        const int j0 = static_cast<int>(block) * nb;
        for (int jl = j0; jl < std::min(lc, j0 + nb); ++jl) {
            const int j = (jl / nb * st.npcol() + st.mycol()) * nb + jl % nb;
            for (int il = 0; il < lr; ++il) {
                const int i =
                    (il / nb * st.nprow() + st.myrow()) * nb + il % nb;
                if (i < j) continue;
                sum.addTripleProduct(
                    i == j ? 1.0 : 2.0,
                    A[static_cast<size_t>(il) + static_cast<size_t>(jl) * lda],
                    b(i, j, il, jl));
            }
        }
    });
    ExactSum local;
    for (const ExactSum& sum: partial)
        local.merge(sum);
    return local;
}

/**
 * tr(C^{-1} B) for a symmetric replicated B, or tr(C^{-1}) when B is null,
 * from the inverse of the factor (see factor_inverse_lower). The same
 * formula runs at every rank count. Returns NaN when the inverse fails.
 */
inline double trace_inverse_times_symmetric(
    const EigenMatrix& L, const EigenMatrix* B, int n,
    DistributedState& st = DistributedState::instance())
{
    if (B != nullptr && (B->rows() != n || B->cols() != n)) {
        if (st.is_root())
            std::fprintf(stderr,
                         "[gpr::linalg::trace_inverse_times_symmetric] "
                         "matrix is %ldx%ld, factor order %d\n",
                         static_cast<long>(B->rows()),
                         static_cast<long>(B->cols()), n);
        std::abort();
    }
    std::vector<double> inverse;
    int desc[9];
    const bool ok = factor_inverse_lower(L, n, inverse, desc, st);
    int all_ok = ok ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &all_ok, 1, MPI_INT, MPI_MIN, st.world_comm());
    if (!all_ok) return std::numeric_limits<double>::quiet_NaN();
    ExactSum local = trace_lower_symmetric_local(
        inverse.data(), std::max(1, desc[8]), n,
        [&](int i, int j, int, int) {
            return B != nullptr ? (*B)(i, j) : (i == j ? 1.0 : 0.0);
        },
        st);
    exact_sum_bcast(&local, 1, st);
    return local.value();
}

inline EigenMatrix cholesky_inverse(
    const EigenMatrix& L, DistributedState& st = DistributedState::instance())
{
    const int n = (L.rows() > 0) ? static_cast<int>(L.rows()) : st.cached_n();

    if (L.size() == 0 && st.has_cached_inv() && st.cached_inv_n() == n) {
        EigenMatrix invC =
            st.gather(st.cached_inv(), st.cached_inv_desc(), n, n, true);
        if (invC.size() != 0) {
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < j; ++i)
                    invC(i, j) = invC(j, i);
        }
        return invC;
    }

    std::vector<double> work;
    int desc[9];
    if (!factor_inverse_lower(L, n, work, desc, st)) return EigenMatrix{};
    st.cache_inv(std::move(work), desc, n);

    EigenMatrix invC =
        st.gather(st.cached_inv(), st.cached_inv_desc(), n, n, true);
    if (invC.size() != 0) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < j; ++i)
                invC(i, j) = invC(j, i);
    }
    return invC;
}

inline void cache_cholesky_inverse(
    const EigenMatrix& L, DistributedState& st = DistributedState::instance())
{
    const int n = (L.rows() > 0) ? static_cast<int>(L.rows()) : st.cached_n();
    if (L.size() == 0 && st.has_cached_L() && st.cached_n() == n &&
        st.has_cached_inv() && st.cached_inv_n() == n)
        return;

    // The factor inverse shares the transpose used by the posterior solve.
    // Its reproducible path reads the factor without copying the full matrix.
    std::vector<double> work;
    int desc[9];
    if (!factor_inverse_lower(L, n, work, desc, st)) return;
    st.cache_inv(std::move(work), desc, n);
}

inline double observation_tile_lower_trace_colmajor_unchecked(
    const double* lower_colmajor, int leading_dim, int n,
    const EigenMatrix& block, int row_component, int col_component,
    int tile_size, bool transpose_block = false)
{
    const Eigen::Index obs_rows = transpose_block ? block.cols() : block.rows();
    const Eigen::Index obs_cols = transpose_block ? block.rows() : block.cols();

    double trace = 0.0;
    for (Eigen::Index local_j = 0; local_j < obs_cols; ++local_j) {
        const int global_col =
            static_cast<int>(local_j) * tile_size + col_component;
        for (Eigen::Index local_i = 0; local_i < obs_rows; ++local_i) {
            const int global_row =
                static_cast<int>(local_i) * tile_size + row_component;
            if (global_row < global_col) continue;
            if (global_row >= n || global_col >= n) continue;

            const double value = transpose_block ? block(local_j, local_i)
                                                 : block(local_i, local_j);
            const double weight = (global_row == global_col) ? 1.0 : 2.0;
            const size_t inv_idx = static_cast<size_t>(global_row) +
                                   static_cast<size_t>(global_col) *
                                       static_cast<size_t>(leading_dim);
            trace += weight * lower_colmajor[inv_idx] * value;
        }
    }
    return trace;
}

inline double cached_inverse_observation_tile_trace_np1(
    const EigenMatrix& block, int row_component, int col_component,
    int tile_size, bool transpose_block = false,
    DistributedState& st = DistributedState::instance())
{
    if (!st.has_cached_inv()) {
        if (st.is_root()) {
            std::fprintf(stderr,
                         "[gpr::linalg::cached_inverse_observation_tile_"
                         "trace_np1] cached inverse missing\n");
        }
        std::abort();
    }
    if (st.nprocs() != 1) {
        if (st.is_root()) {
            std::fprintf(stderr,
                         "[gpr::linalg::cached_inverse_observation_tile_"
                         "trace_np1] requires nprocs=1, got %d\n",
                         st.nprocs());
        }
        std::abort();
    }
    if (tile_size <= 0 || row_component < 0 || col_component < 0 ||
        row_component >= tile_size || col_component >= tile_size) {
        if (st.is_root()) {
            std::fprintf(stderr,
                         "[gpr::linalg::cached_inverse_observation_tile_"
                         "trace_np1] invalid tile layout: row_component=%d "
                         "col_component=%d tile_size=%d\n",
                         row_component, col_component, tile_size);
        }
        std::abort();
    }

    const int n = st.cached_inv_n();
    const int inv_local_rows = st.local_rows(n);
    const Eigen::Index obs_rows = transpose_block ? block.cols() : block.rows();
    const Eigen::Index obs_cols = transpose_block ? block.rows() : block.cols();
    const int max_row =
        obs_rows > 0
            ? (static_cast<int>(obs_rows) - 1) * tile_size + row_component
            : row_component;
    const int max_col =
        obs_cols > 0
            ? (static_cast<int>(obs_cols) - 1) * tile_size + col_component
            : col_component;
    if (max_row >= n || max_col >= n) {
        if (st.is_root()) {
            std::fprintf(stderr,
                         "[gpr::linalg::cached_inverse_observation_tile_"
                         "trace_np1] tile indices exceed cached inverse "
                         "size %d: max_row=%d max_col=%d\n",
                         n, max_row, max_col);
        }
        std::abort();
    }
    return observation_tile_lower_trace_colmajor_unchecked(
        st.cached_inv(), inv_local_rows, n, block, row_component, col_component,
        tile_size, transpose_block);
}

inline double trace_cached_inverse_times_symmetric_distributed(
    const double* B_dist, const int* desc_b, int n,
    DistributedState& st = DistributedState::instance())
{
    if (!st.has_cached_inv() || st.cached_inv_n() != n) {
        if (st.is_root()) {
            std::fprintf(stderr,
                         "[gpr::linalg::trace_cached_inverse_times_"
                         "symmetric_distributed] cached inverse missing: "
                         "requested n=%d, cached_inv_n=%d, has_cached_inv=%d\n",
                         n, st.cached_inv_n(), st.has_cached_inv() ? 1 : 0);
        }
        std::abort();
    }
    if (desc_b == nullptr) {
        if (st.is_root()) {
            std::fprintf(stderr,
                         "[gpr::linalg::trace_cached_inverse_times_"
                         "symmetric_distributed] null distributed matrix\n");
        }
        std::abort();
    }

    const int inv_local_rows = st.local_rows(n);
    const int b_owned_rows = st.local_rows(n);
    const int b_owned_cols = st.local_cols(n);
    if (B_dist == nullptr && b_owned_rows > 0 && b_owned_cols > 0) {
        if (st.is_root()) {
            std::fprintf(stderr,
                         "[gpr::linalg::trace_cached_inverse_times_"
                         "symmetric_distributed] null non-empty local block\n");
        }
        std::abort();
    }
    const int b_local_rows = std::max(1, desc_b[8]);
    const double* inv_dist = st.cached_inv();

    // Every owned product enters an exact accumulator, so the trace does
    // not depend on which rank owns an entry.
    ExactSum local_trace;
    for (int global_col = 0; global_col < n; ++global_col) {
        for (int global_row = global_col; global_row < n; ++global_row) {
            if (!st.owns_global_entry(global_row, global_col)) continue;

            const int local_i = st.local_index_for_global(
                global_row, st.block_size(), st.myrow(), st.nprow());
            const int local_j = st.local_index_for_global(
                global_col, st.block_size(), st.mycol(), st.npcol());
            const size_t inv_idx = static_cast<size_t>(local_i) +
                                   static_cast<size_t>(local_j) *
                                       static_cast<size_t>(inv_local_rows);
            const size_t b_idx = static_cast<size_t>(local_i) +
                                 static_cast<size_t>(local_j) *
                                     static_cast<size_t>(b_local_rows);

            const double weight = (global_row == global_col) ? 1.0 : 2.0;
            local_trace.addTripleProduct(weight, inv_dist[inv_idx],
                                         B_dist[b_idx]);
        }
    }

    exact_sum_bcast(&local_trace, 1, st);
    return local_trace.value();
}

inline EigenMatrix cholesky_inverse_root(
    const EigenMatrix& L, DistributedState& st = DistributedState::instance())
{
    const int n = (L.rows() > 0) ? static_cast<int>(L.rows()) : st.cached_n();

    std::vector<double> work;
    int desc[9];
    if (L.size() == 0 && st.has_cached_L() && st.cached_n() == n) {
        int lr = st.local_rows(n), lc = st.local_cols(n);
        work.assign(st.cached_L(),
                    st.cached_L() + static_cast<size_t>(lr) * lc);
        std::copy_n(st.cached_L_desc(), 9, desc);
    } else {
        work = st.scatter(L, n, n, desc);
    }

    if (st.reproducible() || st.tile_kernels(desc, "pdpotri")) {
        ScopedTileKernelThreads tile_threads(st);
        std::vector<double> inverse;
        canonical::choleskyInverseLower(st, work.data(), desc, n, inverse);
        work = std::move(inverse);
    } else {
        int info = 0, one = 1;
        pdpotri_("L", &n, work.data(), &one, &one, desc, &info);
        if (info != 0) {
            // pdpotri failed; mirror the empty-return shape used by the
            // other cholesky_inverse variants above so the caller's
            // invC.size() == 0 sentinel triggers the same fall-back.
            return EigenMatrix{};
        }
    }
    EigenMatrix invC = st.gather(work.data(), desc, n, n, false);
    if (invC.size() != 0) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < j; ++i)
                invC(i, j) = invC(j, i);
    }
    return invC;
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B,
                            DistributedState& st = DistributedState::instance())
{
    st.initialize();

    const auto sz = A.size();
    double sum = 0.0;
    const double* a = A.data();
    const double* b = B.data();
    for (Eigen::Index i = 0; i < sz; ++i)
        sum += a[i] * b[i];

    if (st.nprocs() == 1) return sum;

    double result = 0.0;
    if (st.is_root()) result = sum;
    MPI_Bcast(&result, 1, MPI_DOUBLE, 0, st.world_comm());
    return result;
}

inline double log_det_cholesky(
    const EigenMatrix& L, DistributedState& st = DistributedState::instance())
{
    st.initialize();

    // Prefer the L the caller actually passed in: cholesky() now populates
    // the dense L on every rank, so the right-by-construction sum-of-logs
    // is the local diagonal traversal -- it also tolerates callers that
    // build L outside of cholesky() (the EigenBackend parity tests assemble
    // a hand-crafted diagonal L). Only fall back to the cached distributed
    // L if no dense L was provided (e.g. legacy SVGD oracle paths that
    // touch the cache directly).
    if (L.rows() > 0 && L.cols() > 0) {
        const int n = static_cast<int>(L.rows());
        ExactAccumulator<1> sum;
        for (int i = 0; i < n; ++i)
            sum.add(numerics::log(L(i, i)));
        return sum.value();
    }
    if (!st.has_cached_L()) return 0.0;

    const int n = st.cached_n();
    const int local_rows = st.local_rows(n);
    // The logarithms are deterministic doubles; accumulating them exactly
    // makes the reduced sum independent of how the diagonal is distributed.
    ExactAccumulator<1> local_sum;
    for (int i = 0; i < n; ++i) {
        const int owner_row = (i / st.block_size()) % st.nprow();
        const int owner_col = (i / st.block_size()) % st.npcol();
        if (owner_row != st.myrow() || owner_col != st.mycol()) continue;

        const int local_i = st.local_index_for_global(i, st.block_size(),
                                                      st.myrow(), st.nprow());
        const int local_j = st.local_index_for_global(i, st.block_size(),
                                                      st.mycol(), st.npcol());
        local_sum.add(numerics::log(
            st.cached_L()[static_cast<size_t>(local_i) +
                          static_cast<size_t>(local_j) * local_rows]));
    }

    exact_sum_bcast(&local_sum, 1, st);
    return local_sum.value();
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SCALAPACKBACKEND_H_
