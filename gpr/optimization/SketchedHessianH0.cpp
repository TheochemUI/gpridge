// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "SketchedHessianH0.h"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>

#include "../linalg/CollectiveAssembly.h"
#include "../numerics/SplitMix64.h"

namespace gpr {
namespace optim {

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
    if (tikhonov_eps_ < 0.0 || !std::isfinite(tikhonov_eps_))
        throw std::invalid_argument("SketchedHessianH0: invalid regularizer");
    Omega_.resize(n_dof_, sketch_rank_);
    Y_.setZero(n_dof_, sketch_rank_);

    // Replicated Gaussian sketch. Same seed -> same Omega on every
    // rank, no MPI needed.
    numerics::SplitMix64 sampler(seed_);
    for (int j = 0; j < sketch_rank_; ++j)
        numerics::fillSketchNormal(sampler, Omega_.col(j));
}

void SketchedHessianH0::rebuild(const HessianVectorProductFn& hvp)
{
    rebuild(hvp, linalg::MpiContext::activeWorld());
}

void SketchedHessianH0::rebuild(const HessianVectorProductFn& hvp,
                                const linalg::MpiContext& owners)
{
    ready_ = false;
    // Each column has exactly one writer. Share exceptions before reducing
    // any columns, including on ranks with no work when k < nprocs.
    std::span<Eigen::MatrixXd> columns(&Y_, 1);
    linalg::assembleCollectively(owners, columns, [&] {
        if (!hvp)
            throw std::invalid_argument(
                "SketchedHessianH0::rebuild: HvP functor is null");
        if (owners.is_distributed()) Y_.setZero();
        for (Eigen::Index j = owners.rank; j < sketch_rank_;
             j += owners.nprocs) {
            const auto action = hvp(Omega_.col(j));
            if (action.size() != n_dof_)
                throw std::invalid_argument(
                    "SketchedHessianH0::rebuild: wrong Hessian product size");
            if (!action.allFinite())
                throw std::runtime_error(
                    "SketchedHessianH0::rebuild: non-finite Hessian product");
            Y_.col(j) = action;
        }
    });

    // Symmetrise the projected Hessian to absorb finite-difference error.
    Eigen::MatrixXd mid = Omega_.transpose() * Y_;
    mid = (0.5 * (mid + mid.transpose())).eval();
    mid.diagonal().array() += tikhonov_eps_;
    if (!mid.allFinite())
        throw std::runtime_error(
            "SketchedHessianH0::rebuild: non-finite projected Hessian");
    mid_ldlt_.compute(mid);
    if (mid_ldlt_.info() != Eigen::Success ||
        !mid_ldlt_.vectorD().allFinite() ||
        (mid_ldlt_.vectorD().array() == 0.0).any()) {
        throw std::runtime_error(
            "SketchedHessianH0::rebuild: LDLT of Nystrom mid-matrix failed");
    }
    ready_ = true;
}

Eigen::VectorXd SketchedHessianH0::apply(const Eigen::VectorXd& q,
                                         double gamma_residual) const
{
    if (q.size() != n_dof_) {
        throw std::invalid_argument(
            "SketchedHessianH0::apply: q size mismatch with n_dof");
    }
    if (!ready_) return gamma_residual * q;
    const Eigen::VectorXd Otq = Omega_.transpose() * q;
    const Eigen::VectorXd Ytq = Y_.transpose() * q;
    const Eigen::VectorXd rhs = Otq - gamma_residual * Ytq;
    const Eigen::VectorXd inner = mid_ldlt_.solve(rhs);
    return gamma_residual * q + Omega_ * inner;
}

}  // namespace optim
}  // namespace gpr
