// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ScalapackPDPotrfInverse.h"

#include "CanonicalTriangular.h"
#include "ExactSum.h"

#ifdef GPR_LINALG_SCALAPACK

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#ifdef __unix__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "Backend.h"
#include "DistributedState.h"
#include "TeamFactor.h"
#include "TrainingCholesky.h"
#ifdef GPR_LINALG_SLATE
#include "SlateKernels.h"
#endif

// All four virtuals operate directly on the distributed L factor owned by
// this object. Each pdtrsm is one triangular solve; KernelInverse::solve is
// K x = b under K = L L^T, so it costs the pair (L y = b then L^T x = y),
// not a single triangular solve:
//
//   solve(b)            -> two pdtrsm's over an n x 1 RHS
//                          (two pdtrsm's: L y = b, L^T x = y => x = K^{-1} b)
//   solve_mat(B)        -> two pdtrsm's over an n x nrhs RHS
//                          (two pdtrsm's, matrix RHS)
//   log_det()           -> diagonal traversal of owned distributed L
//                          (diag traversal of L with ordered_sum_bcast,
//                          times 2 to convert sum log L_ii into log|K|)
//   trace_inv_times(A)  -> two pdtrsm's over A's distributed buffer
//                          pdtrsm's + diag-of-Z reduction; Z = K^{-1} A)
//
// None of the four go through Eigen LLT or DistributedState's singleton factor
// storage. DistributedState supplies the BLACS grid, descriptors, and scatter /
// gather helpers; numerical kernels consume L_dist_/L_desc_ directly.

namespace gpr {
namespace linalg {

namespace {
struct SharedFactorStorage {
    std::shared_ptr<double> data;
    bool writer = true;
};

SharedFactorStorage allocateSharedFactor(Eigen::Index entries,
                                         const DistributedState& state)
{
    SharedFactorStorage result;
#ifdef __unix__
    if (state.nprocs() <= 1 || entries == 0) return result;
    constexpr auto byte_limit = std::min(
        static_cast<std::uintmax_t>(std::numeric_limits<off_t>::max()),
        static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max()));
    if (entries < 0 ||
        static_cast<std::uintmax_t>(entries) > byte_limit / sizeof(double))
        throw std::length_error("shared Cholesky storage is too large");
    MPI_Comm local = MPI_COMM_NULL;
    MPI_Comm_split_type(state.world_comm(), MPI_COMM_TYPE_SHARED,
                        state.myrank(), MPI_INFO_NULL, &local);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(local, &rank);
    MPI_Comm_size(local, &ranks);
    const auto bytes = static_cast<std::size_t>(entries) * sizeof(double);
    void* mapping = MAP_FAILED;
    int valid = 1;
    if (ranks > 1) {
        char path[] = "/tmp/gpr-factor-XXXXXX";
        int fd = -1;
        bool created = false;
        if (rank == 0) {
            fd = mkstemp(path);
            created = fd >= 0;
            valid = created && ftruncate(fd, static_cast<off_t>(bytes)) == 0;
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, local);
        MPI_Bcast(path, sizeof(path), MPI_CHAR, 0, local);
        if (valid) {
            if (rank != 0) fd = open(path, O_RDONLY);
            if (fd >= 0)
                mapping = mmap(nullptr, bytes,
                               rank == 0 ? PROT_READ | PROT_WRITE : PROT_READ,
                               MAP_SHARED, fd, 0);
            valid = mapping != MAP_FAILED;
        }
        if (fd >= 0) close(fd);
        // Every reader holds a mapping before the name is removed. Mapping
        // lifetime is local; retiring a posterior requires no MPI collective.
        MPI_Barrier(local);
        if (created) unlink(path);
        result.writer = rank == 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN,
                  state.world_comm());
    MPI_Comm_free(&local);
    if (!valid) {
        if (mapping != MAP_FAILED) munmap(mapping, bytes);
        throw std::runtime_error("cannot allocate shared Cholesky storage");
    }
    if (mapping != MAP_FAILED)
        result.data = std::shared_ptr<double>(
            static_cast<double*>(mapping),
            [bytes](double* data) { munmap(data, bytes); });
#else
    (void)entries;
    (void)state;
#endif
    return result;
}
}  // namespace

ScalapackPDPotrfInverse::ScalapackPDPotrfInverse(
    std::shared_ptr<DistributedState> state)
    : state_(std::move(state))
{
    if (!state_)
        throw std::invalid_argument(
            "distributed inverse requires a process grid");
}

DistributedState& ScalapackPDPotrfInverse::state() const
{
    return state_ ? *state_ : DistributedState::instance();
}

void ScalapackPDPotrfInverse::require_factor() const
{
    if (!factored_ || grid_generation_ != state().grid_generation() ||
        factorization_generation_ !=
            DistributedState::factorization_generation())
        throw std::logic_error(
            "distributed inverse requires a factor on its active grid and "
            "factorization");
}

bool ScalapackPDPotrfInverse::factorise(const EigenMatrix& covariance)
{
    if (covariance.rows() <= 0 || covariance.rows() != covariance.cols() ||
        covariance.rows() > std::numeric_limits<int>::max() ||
        !covariance.allFinite())
        return factorise({}, nullptr, 0);
    auto& st = state();
    st.initialize();
    const int order = static_cast<int>(covariance.rows());
    int descriptor[9];
    auto values = st.scatter(covariance, order, order, descriptor);
    return factorise(std::move(values), descriptor, order);
}

EigenMatrix ScalapackPDPotrfInverse::lowerFactor() const
{
    require_factor();
    EigenMatrix lower = state().gather(L_dist_.data(), L_desc_, n_, n_);
    lower.triangularView<Eigen::StrictlyUpper>().setZero();
    return lower;
}

CholeskyPanels ScalapackPDPotrfInverse::lowerFactorPanels() const
{
    require_factor();
    const auto& st = state();
    constexpr int transfer_elements = 1024 * 1024;
    const int panel_columns = std::min<int>(
        CholeskyPanels::panel_columns, std::max(1, transfer_elements / n_));
    SharedFactorStorage storage;
    CholeskyPanels panels(n_, panel_columns, [&](Eigen::Index entries) {
        storage = allocateSharedFactor(entries, st);
        return storage.data;
    });
    double dummy = 0.0;
    const double* source = L_dist_.empty() ? &dummy : L_dist_.data();
    int first = 0;
    for (Eigen::Index i = 0; i < panels.panelCount(); ++i) {
        const int rows = n_ - first;
        const int columns = std::min(panel_columns, rows);
        if (st.nprocs() == 1) {
            auto panel = panels.panel(i);
            for (int column = 0; column < columns; ++column)
                std::copy_n(
                    source +
                        static_cast<std::size_t>(first + column) * L_desc_[8] +
                        first,
                    rows, panel.col(column).data());
        } else {
            // Packed by hand: Cpdgemr2d forms LP64 offsets into the local
            // factor and cannot reach past 2^31 - 1 local entries.
            const Eigen::MatrixXd transfer =
                st.gather_block(source, L_desc_, first, first, rows, columns,
                                /*broadcast_result=*/true);
            if (storage.writer) panels.panel(i) = transfer;
        }
        first += columns;
    }
    std::atomic_thread_fence(std::memory_order_release);
    if (st.nprocs() > 1) MPI_Barrier(st.world_comm());
    std::atomic_thread_fence(std::memory_order_acquire);
    panels.shared_read_only_ = panels.hasSharedStorage();
    return panels;
}

EigenMatrix ScalapackPDPotrfInverse::precision() const
{
    require_factor();
    auto work = L_dist_;
#ifdef GPR_LINALG_SLATE
    if (state().reproducible()) {
        slate_kernels::configure_nested_blas_threading(state());
        std::vector<double> inverse_values;
        canonical::choleskyInverseLower(state(), work.data(), L_desc_, n_,
                                        inverse_values);
        work = std::move(inverse_values);
    } else if (!slate_kernels::potri_lower(work.data(), L_desc_, n_, state()))
        throw std::runtime_error("distributed Cholesky inverse failed");
#else
    if (state().tile_kernels(L_desc_, "pdpotri")) {
        ScopedTileKernelThreads tile_threads(state());
        std::vector<double> inverse_values;
        canonical::choleskyInverseLower(state(), work.data(), L_desc_, n_,
                                        inverse_values);
        work = std::move(inverse_values);
    } else {
        int info = 0, one = 1;
        pdpotri_("L", &n_, work.data(), &one, &one, L_desc_, &info);
        if (info != 0)
            throw std::runtime_error("distributed Cholesky inverse failed");
    }
#endif
    EigenMatrix inverse = state().gather(work.data(), L_desc_, n_, n_);
    inverse = inverse.selfadjointView<Eigen::Lower>();
    return inverse;
}

bool ScalapackPDPotrfInverse::factorise(std::vector<double> K_distributed,
                                        const int desc[9], int n)
{
    // Reset to the unfactored state up-front. Prevents a partial-failure
    // path (n <= 0, cholesky_distributed returns false, future exception
    // out of the in-place pdpotrf) from leaving the operator silently
    // re-using a stale L from a prior successful factorise on a different
    // K. Subsequent solve/log_det/trace_inv_times will then throw via the
    // factored_ guard rather than return numerically wrong answers.
    factored_ = false;
    L_dist_.clear();
    substitution_.reset();
    n_ = 0;
    std::fill_n(L_desc_, 9, 0);

    if (n <= 0) return false;

    auto& st = state();
    st.initialize();
    if (desc == nullptr ||
        (desc[1] != st.context() && desc[1] != st.lin_context()) ||
        desc[2] != n || desc[3] != n)
        return false;

    int local_desc[9];
    std::copy_n(desc, 9, local_desc);
    if (trainingCholeskyDistributedSelected(n)) {
        if (!trainingCholeskyDistributed(K_distributed.data(), local_desc, n,
                                         st))
            return false;
    } else {
#ifdef GPR_LINALG_SLATE
        // Reproducible arithmetic uses the same tile order on every grid.
        if (st.reproducible()) {
            slate_kernels::configure_nested_blas_threading(st);
            if (!canonical::potrfLower(st, K_distributed.data(), local_desc, n))
                return false;
        } else if (!slate_kernels::potrf_lower(K_distributed.data(), local_desc,
                                               n, st)) {
            return false;
        }
#else
        if (st.tile_kernels(local_desc, "pdpotrf")) {
            ScopedTileKernelThreads tile_threads(st);
            if (!canonical::potrfLower(st, K_distributed.data(), local_desc, n))
                return false;
        } else {
            KernelWall wall(KernelWall::Kind::Factor);
            int info = 0;
            int one = 1;
            pdpotrf_("L", &n, K_distributed.data(), &one, &one, local_desc,
                     &info);
            if (info != 0) {
                return false;
            }
        }
#endif
    }

    L_dist_ = std::move(K_distributed);
    std::copy_n(local_desc, 9, L_desc_);
    n_ = n;
    grid_generation_ = st.grid_generation();
    factorization_generation_ = DistributedState::factorization_generation();
    factored_ = true;
    return true;
}

Eigen::VectorXd ScalapackPDPotrfInverse::solve(const Eigen::VectorXd& b) const
{
    require_factor();
    // K x = b with K = L L^T factors as: solve L y = b (forward, pdtrsm
    // with trans=N), then L^T x = y (back, pdtrsm with trans=T).
    auto& st = state();
    int desc_b[9];
    int ncols = 1;
    const bool linear = L_desc_[1] == st.lin_context();
    std::vector<double> work =
        linear ? st.scatter_lin_colvector_root(b, n_, desc_b)
               : st.scatter_colvector_root(b, n_, desc_b);
#ifdef GPR_LINALG_SLATE
    // The factor and its substitutions use the same arithmetic mode.
    if (st.reproducible()) {
        slate_kernels::configure_nested_blas_threading(st);
        canonical::solveLowerFactorCached(st, substitution_, L_dist_.data(),
                                          L_desc_, work.data(), desc_b, n_,
                                          ncols);
    } else if (!slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                               work.data(), desc_b, ncols,
                                               /*transpose=*/false, st) ||
               !slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                               work.data(), desc_b, ncols,
                                               /*transpose=*/true, st)) {
        throw std::runtime_error(
            "ScalapackPDPotrfInverse: SLATE triangular solve failed");
    }
#else
    if (st.tile_kernels(L_desc_, "pdtrsm", desc_b)) {
        ScopedTileKernelThreads tile_threads(st);
        canonical::solveLowerFactorCached(st, substitution_, L_dist_.data(),
                                          L_desc_, work.data(), desc_b, n_,
                                          ncols);
    } else {
        KernelWall wall(KernelWall::Kind::Solve);
        int one = 1;
        double alpha = 1.0;
        pdtrsm_("L", "L", "N", "N", &n_, &ncols, &alpha, L_dist_.data(), &one,
                &one, L_desc_, work.data(), &one, &one, desc_b);
        pdtrsm_("L", "L", "T", "N", &n_, &ncols, &alpha, L_dist_.data(), &one,
                &one, L_desc_, work.data(), &one, &one, desc_b);
    }
#endif
    return linear ? st.gather_lin_colvector_root(work.data(), desc_b, n_)
                  : st.gather_colvector_root(work.data(), desc_b, n_);
}

EigenMatrix ScalapackPDPotrfInverse::solve_mat(const EigenMatrix& B) const
{
    require_factor();
    // Solve K X = B via L L^T X = B: forward solve L Y = B, then back
    // solve L^T X = Y. At np=1 this matches DenseLLT to 1e-10.
    auto& st = state();
    int desc_b[9];
    int ncols = static_cast<int>(B.cols());
    const bool linear = L_desc_[1] == st.lin_context();
    std::vector<double> work = linear ? st.scatter_lin(B, n_, ncols, desc_b)
                                      : st.scatter(B, n_, ncols, desc_b);
#ifdef GPR_LINALG_SLATE
    // The factor and its substitutions use the same arithmetic mode.
    if (st.reproducible()) {
        slate_kernels::configure_nested_blas_threading(st);
        canonical::solveLowerFactorCached(st, substitution_, L_dist_.data(),
                                          L_desc_, work.data(), desc_b, n_,
                                          ncols);
    } else if (!slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                               work.data(), desc_b, ncols,
                                               /*transpose=*/false, st) ||
               !slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                               work.data(), desc_b, ncols,
                                               /*transpose=*/true, st)) {
        throw std::runtime_error(
            "ScalapackPDPotrfInverse: SLATE triangular solve failed");
    }
#else
    if (st.tile_kernels(L_desc_, "pdtrsm", desc_b)) {
        ScopedTileKernelThreads tile_threads(st);
        canonical::solveLowerFactorCached(st, substitution_, L_dist_.data(),
                                          L_desc_, work.data(), desc_b, n_,
                                          ncols);
    } else {
        KernelWall wall(KernelWall::Kind::Solve);
        int one = 1;
        double alpha = 1.0;
        pdtrsm_("L", "L", "N", "N", &n_, &ncols, &alpha, L_dist_.data(), &one,
                &one, L_desc_, work.data(), &one, &one, desc_b);
        pdtrsm_("L", "L", "T", "N", &n_, &ncols, &alpha, L_dist_.data(), &one,
                &one, L_desc_, work.data(), &one, &one, desc_b);
    }
#endif
    return st.gather(work.data(), desc_b, n_, ncols);
}

double ScalapackPDPotrfInverse::log_det() const
{
    require_factor();
    auto& st = state();
    const auto grid = canonical::geometryOf(st, L_desc_);
    ExactSum local_sum;
    for (int i = 0; i < n_; ++i) {
        const int owner_row = (i / grid.nb) % grid.nprow;
        const int owner_col = (i / grid.nb) % grid.npcol;
        if (owner_row != grid.myrow || owner_col != grid.mycol) continue;

        const int local_i =
            st.local_index_for_global(i, grid.nb, grid.myrow, grid.nprow);
        const int local_j =
            st.local_index_for_global(i, grid.nb, grid.mycol, grid.npcol);
        local_sum.add(std::log(L_dist_[static_cast<size_t>(local_i) +
                                       static_cast<size_t>(local_j) *
                                           static_cast<size_t>(L_desc_[8])]));
    }
    exact_sum_bcast(&local_sum, 1, st);
    return 2.0 * local_sum.value();
}

double ScalapackPDPotrfInverse::trace_inv_times(const EigenMatrix& A) const
{
    require_factor();
    // Scatter A through the BLACS layout, apply two pdtrsm's
    // (L Y = A, L^T Z = Y so Z = K^{-1} A), then sum the diagonal via
    // owner-aware local extraction + ordered_sum_bcast. No symmetry
    // exploitation on A; matches the base KernelInverse contract.
    auto& st = state();
    int desc_a[9];
    int ncols = static_cast<int>(A.cols());
    const bool linear = L_desc_[1] == st.lin_context();
    std::vector<double> work = linear ? st.scatter_lin(A, n_, ncols, desc_a)
                                      : st.scatter(A, n_, ncols, desc_a);
#ifdef GPR_LINALG_SLATE
    // The factor and its substitutions use the same arithmetic mode.
    if (st.reproducible()) {
        slate_kernels::configure_nested_blas_threading(st);
        canonical::solveLowerFactorCached(st, substitution_, L_dist_.data(),
                                          L_desc_, work.data(), desc_a, n_,
                                          ncols);
    } else if (!slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                               work.data(), desc_a, ncols,
                                               /*transpose=*/false, st) ||
               !slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                               work.data(), desc_a, ncols,
                                               /*transpose=*/true, st)) {
        throw std::runtime_error(
            "ScalapackPDPotrfInverse: SLATE triangular solve failed");
    }
#else
    if (st.tile_kernels(L_desc_, "pdtrsm", desc_a)) {
        ScopedTileKernelThreads tile_threads(st);
        canonical::solveLowerFactorCached(st, substitution_, L_dist_.data(),
                                          L_desc_, work.data(), desc_a, n_,
                                          ncols);
    } else {
        KernelWall wall(KernelWall::Kind::Solve);
        int one = 1;
        double alpha = 1.0;
        pdtrsm_("L", "L", "N", "N", &n_, &ncols, &alpha, L_dist_.data(), &one,
                &one, L_desc_, work.data(), &one, &one, desc_a);
        pdtrsm_("L", "L", "T", "N", &n_, &ncols, &alpha, L_dist_.data(), &one,
                &one, L_desc_, work.data(), &one, &one, desc_a);
    }
#endif

    const int diag_n = std::min(n_, ncols);
    const auto grid = canonical::geometryOf(st, desc_a);
    ExactSum local_trace;
    for (int i = 0; i < diag_n; ++i) {
        const int owner_row = (i / grid.nb) % grid.nprow;
        const int owner_col = (i / grid.nb) % grid.npcol;
        if (owner_row != grid.myrow || owner_col != grid.mycol) continue;

        const int local_i =
            st.local_index_for_global(i, grid.nb, grid.myrow, grid.nprow);
        const int local_j =
            st.local_index_for_global(i, grid.nb, grid.mycol, grid.npcol);
        local_trace.add(work[static_cast<size_t>(local_i) +
                             static_cast<size_t>(local_j) *
                                 static_cast<size_t>(desc_a[8])]);
    }
    exact_sum_bcast(&local_trace, 1, st);
    return local_trace.value();
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SCALAPACK
