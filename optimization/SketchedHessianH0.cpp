// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "SketchedHessianH0.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace gpr {
namespace optim {

namespace {

// splitmix64 sample stream -> Box-Muller -> standard Gaussian. Seeded
// identically on every rank so Omega is bit-reproducible without comm.
struct GaussianSampler {
    uint64_t state;

    explicit GaussianSampler(uint64_t seed) : state(seed != 0 ? seed : 1ULL) {}

    [[nodiscard]] double next() noexcept
    {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z1 = state;
        z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBULL;
        z1 ^= z1 >> 31;
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z2 = state;
        z2 = (z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z2 = (z2 ^ (z2 >> 27)) * 0x94D049BB133111EBULL;
        z2 ^= z2 >> 31;
        // Box-Muller; +1e-12 keeps u1 strictly positive for log.
        const double u1 = static_cast<double>(z1 & 0xFFFFFFFFULL)
                          / 4294967296.0 + 1e-12;
        const double u2 = static_cast<double>(z2 >> 32) / 4294967296.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
    }
};

}  // namespace

SketchedHessianH0::SketchedHessianH0(int n_dof, int sketch_rank, uint64_t seed,
                                     double tikhonov_eps)
    : n_dof_(n_dof),
      sketch_rank_(std::min(std::max(sketch_rank, 1), n_dof)),
      seed_(seed != 0 ? seed : 1ULL),
      tikhonov_eps_(tikhonov_eps)
{
    if (n_dof_ <= 0) {
        throw std::invalid_argument(
            "SketchedHessianH0: n_dof must be positive");
    }
    Omega_.resize(n_dof_, sketch_rank_);
    Y_.setZero(n_dof_, sketch_rank_);

    // Replicated Gaussian sketch. Same seed -> same Omega on every
    // rank, no MPI needed.
    GaussianSampler sampler(seed_);
    for (int j = 0; j < sketch_rank_; ++j) {
        for (int i = 0; i < n_dof_; ++i) {
            Omega_(i, j) = sampler.next();
        }
    }
}

void SketchedHessianH0::rebuild(const HessianVectorProductFn& hvp)
{
    if (!hvp) {
        throw std::invalid_argument(
            "SketchedHessianH0::rebuild: HvP functor is null");
    }

    int rank = 0;
    int nprocs = 1;
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    }
#endif

    // Column-distribute the k Y-columns across ranks. Each rank
    // evaluates a disjoint slice of HvPs; no rank duplicates work
    // unless k < nprocs (then trailing ranks idle, as expected for
    // very small sketches).
    Eigen::MatrixXd Y_local = Eigen::MatrixXd::Zero(n_dof_, sketch_rank_);
    for (int j = 0; j < sketch_rank_; ++j) {
        if (j % nprocs == rank) {
            Y_local.col(j) = hvp(Omega_.col(j));
        }
    }

#ifdef GPR_HAVE_MPI
    if (mpi_up && nprocs > 1) {
        // Single Allreduce-SUM stitches the disjoint column stripes
        // into a globally-replicated Y. Cheaper than Allgather with
        // strided source offsets and degenerates correctly when
        // sketch_rank < nprocs (idle ranks contribute zeros).
        Y_.resize(n_dof_, sketch_rank_);
        MPI_Allreduce(Y_local.data(), Y_.data(),
                      static_cast<int>(Y_local.size()), MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
    } else
#endif
    {
        Y_ = std::move(Y_local);
    }

    // Mid = Omega^T Y. Tiny (k x k); replicated on every rank from
    // identical Omega and Y. Symmetrise to absorb FD asymmetry, then
    // LDLT with a Tikhonov shift so the apply stays defined when the
    // HvP range is rank-deficient (Frangella-Tropp-Udell 2023, eq.
    // 2.4).
    Eigen::MatrixXd mid = Omega_.transpose() * Y_;
    mid = 0.5 * (mid + mid.transpose());
    mid.diagonal().array() += tikhonov_eps_;
    mid_ldlt_.compute(mid);
    if (mid_ldlt_.info() != Eigen::Success) {
        throw std::runtime_error(
            "SketchedHessianH0::rebuild: LDLT of Nystrom mid-matrix failed");
    }
    ready_ = true;
}

Eigen::VectorXd SketchedHessianH0::apply(const Eigen::VectorXd& q,
                                         double gamma_residual) const
{
    if (!ready_) {
        // Fall back to the legacy scalar H0 when the sketch hasn't
        // been built yet (first L-BFGS step of the first outer iter).
        return gamma_residual * q;
    }
    if (q.size() != n_dof_) {
        throw std::invalid_argument(
            "SketchedHessianH0::apply: q size mismatch with n_dof");
    }
    const Eigen::VectorXd Otq = Omega_.transpose() * q;
    const Eigen::VectorXd Ytq = Y_.transpose() * q;
    const Eigen::VectorXd rhs = Otq - gamma_residual * Ytq;
    const Eigen::VectorXd inner = mid_ldlt_.solve(rhs);
    return gamma_residual * q + Omega_ * inner;
}

}  // namespace optim
}  // namespace gpr
