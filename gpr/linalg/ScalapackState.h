// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

// Singleton managing BLACS process grid and ScaLAPACK descriptor/buffer
// utilities for the distributed dense linear algebra backend.

#ifndef GPR_LINALG_SCALAPACKSTATE_H_
#define GPR_LINALG_SCALAPACKSTATE_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include <mpi.h>

#include "../../backend/Macros.h"

// ScaLAPACK / BLACS / PBLAS C-callable Fortran routines.
// Conda-forge scalapack 2.1.0 uses lowercase + underscore mangling.
extern "C" {

// BLACS (C interface -- no underscore)
void Cblacs_pinfo(int* mypnum, int* nprocs);
void Cblacs_get(int context, int request, int* value);
void Cblacs_gridinit(int* context, const char* order, int np_row, int np_col);
void Cblacs_gridinfo(int context, int* np_row, int* np_col,
                     int* my_row, int* my_col);
void Cblacs_gridexit(int context);
void Cblacs_exit(int doneflag);
int Cblacs2sys_handle(int context);

// ScaLAPACK tools (Fortran interface -- underscore)
void descinit_(int* desc, const int* m, const int* n, const int* mb,
               const int* nb, const int* irsrc, const int* icsrc,
               const int* ictxt, const int* lld, int* info);
int numroc_(const int* n, const int* nb, const int* iproc,
            const int* isrcproc, const int* nprocs);

// Redistribution
void Cpdgemr2d(int m, int n,
               const double* a, int ia, int ja, const int* desca,
               double* b, int ib, int jb, const int* descb, int ictxt);

}  // extern "C"

namespace gpr {
namespace linalg {

class ScalapackState {
public:
    static ScalapackState& instance()
    {
        static ScalapackState inst;
        return inst;
    }

    static int recommended_block_size(int requested_block, int nprocs)
    {
        (void)nprocs;
        if (requested_block <= 0) return 64;
        return requested_block;
    }

    static int recommended_nprow(int nprocs, int block_size)
    {
        int nprow = static_cast<int>(std::sqrt(static_cast<double>(nprocs)));
        // The dimer/derivative kernels use tiny observation tiles (for example
        // block_size=7). A square BLACS grid then over-fragments the local
        // panels and makes >=16-rank training slower than 8 ranks. Keep the
        // process-row count small for these tiny tiles.
        if (block_size <= 16) {
            if (nprocs == 2) {
                nprow = 2;
            } else if (nprocs > 4) {
                nprow = 2;
            }
        }
        if (nprow < 1) nprow = 1;
        while (nprocs % nprow != 0) --nprow;
        return nprow;
    }

    // Idempotent initialization. Call before any ScaLAPACK operation.
    void initialize(int block_size = 0)
    {
        // Hot-path fast exit: when callers pass block_size=0 (the no-override
        // default used by every per-iter site such as
        // applyCrossCovarianceFunction and accumulateCrossCovarianceMatVecLocal),
        // and we are already initialized, the requested grid cannot change.
        // Skip all of MPI_Initialized + MPI_Comm_size + MPI_Comm_rank + the
        // two getenv calls + the recommended-block / recommended-nprow math.
        // Cachegrind on synthetic n_obs=200 attributed ~113M instructions to
        // glibc getenv alone before this fast exit.
        if (initialized_ && block_size == 0) return;

        // Ensure MPI is up (BLACS piggybacks on MPI)
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (!mpi_up) {
            MPI_Init(nullptr, nullptr);
            owns_mpi_ = true;
        }

        int next_nprocs = 1;
        int next_myrank = 0;
        MPI_Comm_size(MPI_COMM_WORLD, &next_nprocs);
        MPI_Comm_rank(MPI_COMM_WORLD, &next_myrank);

        if (const char* env_block = std::getenv("GPR_SCALAPACK_BLOCK_SIZE")) {
            const int parsed = std::atoi(env_block);
            if (parsed > 0) block_size = parsed;
        } else if (block_size <= 0) {
            block_size = initialized_ ? mb_ : recommended_block_size(64, next_nprocs);
        } else {
            block_size = recommended_block_size(block_size, next_nprocs);
        }

        // Create BLACS process grid (as close to square as possible)
        int next_nprow = recommended_nprow(next_nprocs, block_size);
        if (const char* env_nprow = std::getenv("GPR_SCALAPACK_NPROW")) {
            const int parsed = std::atoi(env_nprow);
            if (parsed > 0 && next_nprocs % parsed == 0) next_nprow = parsed;
        }
        const int next_npcol = next_nprocs / next_nprow;

        if (initialized_) {
            const bool same_grid =
                mb_ == block_size && nprocs_ == next_nprocs &&
                myrank_ == next_myrank && nprow_ == next_nprow &&
                npcol_ == next_npcol;
            if (same_grid) return;

            Cblacs_gridexit(ictxt_);
            ictxt_ = -1;
            has_L_ = false;
            has_inv_ = false;
            L_cache_.clear();
            Inv_cache_.clear();
            L_n_ = 0;
            Inv_n_ = 0;
            ++L_generation_;
            desc_cache_.clear();
            initialized_ = false;
        }

        nprocs_ = next_nprocs;
        myrank_ = next_myrank;
        mb_ = block_size;
        nprow_ = next_nprow;
        npcol_ = next_npcol;

        Cblacs_get(-1, 0, &ictxt_);
        Cblacs_gridinit(&ictxt_, "Row-major", nprow_, npcol_);
        Cblacs_gridinfo(ictxt_, &nprow_, &npcol_, &myrow_, &mycol_);

        initialized_ = true;
    }

    // Fill a 9-element ScaLAPACK descriptor for an (m x n) distributed matrix.
    // The descriptor depends only on (m, n, mb_, ictxt_); since mb_ and ictxt_
    // are stable between initialize() reconfigurations and a small number of
    // distinct (m, n) shapes are reused per gradient call (training NxN cov,
    // Nx1 RHS, derivative blocks), cache the BLACS descinit_ output so repeat
    // shapes skip the Fortran call. The cache invalidates whenever
    // initialize() actually reconfigures the grid (see desc_cache_.clear()
    // call there).
    void make_desc(int m, int n, int* desc) const
    {
        for (const auto& entry : desc_cache_) {
            if (entry.m == m && entry.n == n) {
                std::copy_n(entry.desc, 9, desc);
                return;
            }
        }
        int lld = std::max(1, local_rows(m));
        int info = 0;
        int zero = 0;
        descinit_(desc, &m, &n, &mb_, &mb_, &zero, &zero, &ictxt_, &lld, &info);
        assert(info == 0);
        DescCacheEntry entry;
        entry.m = m;
        entry.n = n;
        std::copy_n(desc, 9, entry.desc);
        desc_cache_.push_back(entry);
    }

    // Local row count for global dimension m on this rank.
    int local_rows(int m) const
    {
        int zero = 0;
        return numroc_(&m, &mb_, &myrow_, &zero, &nprow_);
    }

    // Local column count for global dimension n on this rank.
    int local_cols(int n) const
    {
        int zero = 0;
        return numroc_(&n, &mb_, &mycol_, &zero, &npcol_);
    }

    int local_index_for_global(int global_index, int block_size,
                               int proc_coord, int nprocs_dim) const
    {
        const int block = global_index / block_size;
        const int intra = global_index % block_size;
        const int owner = block % nprocs_dim;
        assert(owner == proc_coord);
        const int local_block = block / nprocs_dim;
        return local_block * block_size + intra;
    }

    int global_index_for_local(int local_index, int block_size,
                               int proc_coord, int nprocs_dim) const
    {
        const int local_block = local_index / block_size;
        const int intra = local_index % block_size;
        const int global_block = local_block * nprocs_dim + proc_coord;
        return global_block * block_size + intra;
    }

    // Scatter a global ColMajor matrix (meaningful on rank 0) into a
    // block-cyclic distributed buffer. Returns local buffer; fills desc.
    //
    // For small matrices, dispatch to the Bcast-based scatter_root_bcast to
    // avoid Cpdgemr2d's MPI datatype churn (Type_commit / Type_free pairs
    // mpiP attributed to this routine at np=16). The 65 536-element
    // threshold (m*n bytes ~= 512 KB at double precision) keeps PET-MAD's
    // 68x68 L cache scatter on the latency-friendly path while leaving
    // larger problems on Cpdgemr2d's bandwidth-friendly targeted send.
    std::vector<double> scatter(const EigenMatrix& global,
                                int m, int n, int* desc) const
    {
        if (nprocs_ > 1 && static_cast<size_t>(m) * static_cast<size_t>(n) <=
                               65536) {
            return scatter_root_bcast(global, m, n, desc);
        }

        make_desc(m, n, desc);
        int lr = local_rows(m);
        int lc = local_cols(n);
        std::vector<double> local(static_cast<size_t>(lr) * lc, 0.0);

        if (nprocs_ == 1) {
            // Single rank: just copy (no redistribution overhead)
            assert(lr == m && lc == n);
            if (global.size() > 0)
                std::copy_n(global.data(), static_cast<size_t>(m) * n,
                            local.data());
            return local;
        }

        // Build a single-process descriptor covering the full matrix on rank 0
        int desc_g[9];
        int lld_g = std::max(1, m);
        int zero = 0;
        int info = 0;
        descinit_(desc_g, &m, &n, &m, &n, &zero, &zero, &ictxt_, &lld_g, &info);
        assert(info == 0);

        // Redistribute: rank-0 global -> distributed block-cyclic. Non-root
        // ranks may keep the dense matrix empty when the caller only
        // materializes the assembled covariance on the root rank.
        double dummy = 0.0;
        const double* global_data =
            (is_root() && global.size() == static_cast<Eigen::Index>(m) * n)
                ? global.data()
                : &dummy;
        Cpdgemr2d(m, n,
                  global_data, 1, 1, desc_g,
                  local.data(), 1, 1, desc,
                  ictxt_);
        return local;
    }

    // Broadcast a replicated root matrix and pack the owned entries directly
    // into the distributed (m x n) block-cyclic layout. This avoids
    // Cpdgemr2d's datatype/communicator churn (Type_commit / Type_free pairs
    // visible in mpiP at np=16) for the L-cache initial scatter that hits
    // every training-set-size change. Trade-off: tree-broadcast moves
    // m*n*log(np) bytes total vs Cpdgemr2d's m*n targeted, so this wins on
    // latency-dominated configurations and at small m*n; loses at very
    // large m*n where bandwidth dominates.
    std::vector<double> scatter_root_bcast(const EigenMatrix& global,
                                           int m, int n, int* desc) const
    {
        make_desc(m, n, desc);
        const int lr = local_rows(m);
        const int lc = local_cols(n);
        std::vector<double> local(static_cast<size_t>(lr) * lc, 0.0);

        if (nprocs_ == 1) {
            assert(lr == m && lc == n);
            if (global.size() > 0)
                std::copy_n(global.data(), static_cast<size_t>(m) * n,
                            local.data());
            return local;
        }

        EigenMatrix replicated =
            (is_root() && global.size() == static_cast<Eigen::Index>(m) * n)
                ? global
                : EigenMatrix::Zero(m, n);
        if (replicated.rows() != m || replicated.cols() != n)
            replicated = EigenMatrix::Zero(m, n);
        MPI_Bcast(replicated.data(), m * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Local block-cyclic extraction: each rank pulls only the entries it
        // owns under the descriptor's MB x NB tiling on (nprow_ x npcol_).
        for (int gj = 0; gj < n; ++gj) {
            const int owner_col = (gj / mb_) % npcol_;
            if (owner_col != mycol_) continue;
            const int local_j =
                local_index_for_global(gj, mb_, mycol_, npcol_);
            const size_t col_offset =
                static_cast<size_t>(local_j) * static_cast<size_t>(lr);
            for (int gi = 0; gi < m; ++gi) {
                const int owner_row = (gi / mb_) % nprow_;
                if (owner_row != myrow_) continue;
                const int local_i =
                    local_index_for_global(gi, mb_, myrow_, nprow_);
                local[static_cast<size_t>(local_i) + col_offset] =
                    replicated(gi, gj);
            }
        }
        return local;
    }

    // Broadcast a replicated root vector and pack the owned entries directly
    // into the distributed (m x 1) ScaLAPACK layout. This avoids Cpdgemr2d's
    // datatype/communicator churn on the hot vector-solve path.
    std::vector<double> scatter_colvector_root(const Eigen::VectorXd& global,
                                               int m, int* desc) const
    {
        make_desc(m, 1, desc);
        const int lr = local_rows(m);
        const int lc = local_cols(1);
        std::vector<double> local(static_cast<size_t>(lr) * lc, 0.0);

        if (nprocs_ == 1) {
            assert(lr == m && lc == 1);
            if (global.size() > 0)
                std::copy_n(global.data(), static_cast<size_t>(m),
                            local.data());
            return local;
        }

        Eigen::VectorXd replicated =
            is_root() ? global : Eigen::VectorXd::Zero(m);
        if (replicated.size() != m) replicated.resize(m);
        MPI_Bcast(replicated.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (lc == 0 || mycol_ != 0) return local;

        for (int i = 0; i < m; ++i) {
            const int owner_row = (i / mb_) % nprow_;
            if (owner_row != myrow_) continue;
            const int local_i =
                local_index_for_global(i, mb_, myrow_, nprow_);
            local[static_cast<size_t>(local_i)] = replicated(i);
        }
        return local;
    }

    // Gather a distributed buffer back into a global EigenMatrix.
    // By default the gathered matrix is broadcast to all ranks for callers
    // that still need replicated results; large square intermediates can stay
    // root-local by passing broadcast_result=false.
    EigenMatrix gather(const double* local, const int* desc,
                       int m, int n, bool broadcast_result = true) const
    {
        EigenMatrix global;

        if (nprocs_ == 1) {
            global = EigenMatrix::Zero(m, n);
            int lr = local_rows(m);
            int lc = local_cols(n);
            std::copy_n(local, static_cast<size_t>(lr) * lc, global.data());
            return global;
        }

        if (broadcast_result || is_root()) {
            global = EigenMatrix::Zero(m, n);
        } else {
            global = EigenMatrix::Zero(1, 1);
        }

        // Single-process descriptor on rank 0
        int desc_g[9];
        int lld_g = std::max(1, m);
        int zero = 0;
        int info = 0;
        descinit_(desc_g, &m, &n, &m, &n, &zero, &zero, &ictxt_, &lld_g, &info);
        assert(info == 0);

        // Redistribute: distributed -> rank-0 global
        Cpdgemr2d(m, n,
                  local, 1, 1, desc,
                  global.data(), 1, 1, desc_g,
                  ictxt_);

        if (broadcast_result) {
            MPI_Bcast(global.data(), m * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else if (!is_root()) {
            global.resize(0, 0);
        }
        return global;
    }

    // Gather a distributed (m x 1) ScaLAPACK vector back to root using a
    // scalar reduction on the replicated global vector. This is cheaper than
    // a general matrix redistribution for the frequent training RHS solves.
    Eigen::VectorXd gather_colvector_root(const double* local, const int* desc,
                                          int m,
                                          bool broadcast_result = true) const
    {
        (void)desc;
        if (nprocs_ == 1) {
            Eigen::VectorXd global(m);
            std::copy_n(local, static_cast<size_t>(m), global.data());
            return global;
        }

        Eigen::VectorXd local_full = Eigen::VectorXd::Zero(m);
        if (mycol_ == 0 && local_cols(1) > 0) {
            for (int i = 0; i < m; ++i) {
                const int owner_row = (i / mb_) % nprow_;
                if (owner_row != myrow_) continue;
                const int local_i =
                    local_index_for_global(i, mb_, myrow_, nprow_);
                local_full(i) = local[static_cast<size_t>(local_i)];
            }
        }

        // When the caller wants the result replicated everywhere (the hot
        // path: forward_solve / back_solve return), MPI_Allreduce sums and
        // distributes in one collective. The previous Reduce + Bcast pair
        // was a single-rank latency serialization point that mattered for
        // the small training-vector solves on PET-MAD (m ~= 68). For the
        // root-only case we keep MPI_Reduce, which avoids broadcasting to
        // every rank when the caller does not need the global.
        if (broadcast_result) {
            MPI_Allreduce(MPI_IN_PLACE, local_full.data(), m, MPI_DOUBLE,
                          MPI_SUM, MPI_COMM_WORLD);
            return local_full;
        }

        Eigen::VectorXd global =
            is_root() ? Eigen::VectorXd::Zero(m) : Eigen::VectorXd();
        double* recvbuf = is_root() ? global.data() : nullptr;
        MPI_Reduce(local_full.data(), recvbuf, m, MPI_DOUBLE, MPI_SUM, 0,
                   MPI_COMM_WORLD);
        return global;
    }

    // Cache the distributed L buffer after cholesky() for reuse in solves.
    void cache_L(std::vector<double> L_dist, const int* desc, int n)
    {
        L_cache_ = std::move(L_dist);
        std::copy_n(desc, 9, L_desc_);
        L_n_ = n;
        has_L_ = true;
        has_inv_ = false;
        ++L_generation_;
    }

    bool has_cached_L() const { return has_L_; }
    const double* cached_L() const { return L_cache_.data(); }
    double* cached_L_mut() { return L_cache_.data(); }
    const int* cached_L_desc() const { return L_desc_; }
    int cached_n() const { return L_n_; }
    std::uint64_t cached_L_generation() const { return L_generation_; }
    void invalidate_L()
    {
        has_L_ = false;
        ++L_generation_;
    }

    void cache_inv(std::vector<double> inv_dist, const int* desc, int n)
    {
        Inv_cache_ = std::move(inv_dist);
        std::copy_n(desc, 9, Inv_desc_);
        Inv_n_ = n;
        has_inv_ = true;
    }

    bool has_cached_inv() const { return has_inv_; }
    const double* cached_inv() const { return Inv_cache_.data(); }
    const int* cached_inv_desc() const { return Inv_desc_; }
    int cached_inv_n() const { return Inv_n_; }
    void invalidate_inv() { has_inv_ = false; }

    bool owns_global_entry(int global_row, int global_col) const
    {
        const int owner_row = (global_row / mb_) % nprow_;
        const int owner_col = (global_col / mb_) % npcol_;
        return owner_row == myrow_ && owner_col == mycol_;
    }

    double cached_inv_local_entry(int global_row, int global_col) const
    {
        assert(has_inv_);
        assert(owns_global_entry(global_row, global_col));

        const int local_i =
            local_index_for_global(global_row, mb_, myrow_, nprow_);
        const int local_j =
            local_index_for_global(global_col, mb_, mycol_, npcol_);
        const int local_rows_cached = local_rows(Inv_n_);
        return Inv_cache_[static_cast<size_t>(local_i) +
                          static_cast<size_t>(local_j) * local_rows_cached];
    }

    // Accessors
    int context() const { return ictxt_; }
    int nprocs() const { return nprocs_; }
    int myrank() const { return myrank_; }
    int myrow() const { return myrow_; }
    int mycol() const { return mycol_; }
    int nprow() const { return nprow_; }
    int npcol() const { return npcol_; }
    int block_size() const { return mb_; }
    bool is_root() const { return myrank_ == 0; }

private:
    ScalapackState() = default;
    ~ScalapackState()
    {
        if (!initialized_) return;
        int mpi_fin = 0;
        MPI_Finalized(&mpi_fin);
        if (mpi_fin) return;

        Cblacs_gridexit(ictxt_);
        if (owns_mpi_) MPI_Finalize();
    }
    ScalapackState(const ScalapackState&) = delete;
    ScalapackState& operator=(const ScalapackState&) = delete;

    int ictxt_ = -1;
    int nprow_ = 1, npcol_ = 1;
    int myrow_ = 0, mycol_ = 0;
    int nprocs_ = 1, myrank_ = 0;
    int mb_ = 64;
    bool initialized_ = false;
    bool owns_mpi_ = false;

    // Cached Cholesky factor (distributed layout)
    std::vector<double> L_cache_;
    int L_desc_[9] = {};
    int L_n_ = 0;
    bool has_L_ = false;
    std::uint64_t L_generation_ = 0;

    std::vector<double> Inv_cache_;
    int Inv_desc_[9] = {};
    int Inv_n_ = 0;
    bool has_inv_ = false;

    // Cached BLACS descriptors keyed on (m, n). descinit_ depends only on
    // (m, n, mb_, ictxt_) which are stable between initialize()
    // reconfigurations, so a few-entry linear-search cache eliminates the
    // per-call descinit_ overhead for the small set of repeat shapes
    // (training NxN cov, Nx1 RHS, derivative NxN, etc.).
    struct DescCacheEntry {
        int m;
        int n;
        int desc[9];
    };
    mutable std::vector<DescCacheEntry> desc_cache_;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SCALAPACKSTATE_H_
