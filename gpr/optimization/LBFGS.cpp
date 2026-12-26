// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * LBFGS.cpp
 *
 *  Created on: 31 Mar 2021
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "LBFGS.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <rgmin/optimize.hpp>
#include <stdexcept>

#include "../ml/RgminAbi.h"
#include "../numerics/SplitMix64.h"

namespace gpr::optim {

void excludeNonPositiveCurvatureBlock(Eigen::VectorXd& s, Eigen::VectorXd& y,
                                      Eigen::Index offset, Eigen::Index length)
{
    if (s.size() != y.size() || offset < 0 || length <= 0 ||
        length > s.size() || offset > s.size() - length)
        return;
#if RGMIN_ABI_VERSION_MINOR >= 76
    rgmin_abi::requireCompatibleLibrary();
    ::rgmin::lbfgs_exclude_nonpositive_block(
        s.data(), y.data(), static_cast<std::size_t>(s.size()),
        static_cast<std::size_t>(offset), static_cast<std::size_t>(length));
#else
    const double curvature =
        s.segment(offset, length).dot(y.segment(offset, length));
    if (std::isfinite(curvature) && curvature <= 0.0) {
        s.segment(offset, length).setZero();
        y.segment(offset, length).setZero();
    }
#endif
}

double barzilaiBorweinInverseScale(const Eigen::VectorXd& s,
                                   const Eigen::VectorXd& y, double fallback)
{
    if (s.size() != y.size() || s.size() == 0) return fallback;
#if RGMIN_ABI_VERSION_MINOR >= 76
    rgmin_abi::requireCompatibleLibrary();
    return ::rgmin::lbfgs_bb2_inverse_scale(
        s.data(), y.data(), static_cast<std::size_t>(s.size()), fallback);
#else
    const double sy = s.dot(y);
    const double yy = y.squaredNorm();
    const double scale = (yy > 0.0 && std::isfinite(yy)) ? sy / yy : fallback;
    return sy > 0.0 && std::isfinite(sy) && scale > 0.0 && std::isfinite(scale)
               ? scale
               : fallback;
#endif
}

std::vector<std::size_t> fillSketchIndices(std::size_t count, int keep,
                                           std::uint64_t seed,
                                           std::uint64_t& state)
{
    if (keep <= 0 || static_cast<std::size_t>(keep) >= count) return {};
    if (state == 0) state = seed == 0 ? 1 : seed;
    std::vector<std::size_t> indices(count);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    // Partial Fisher-Yates selects the pairs. Both sweeps need them in
    // chronological order, independent of the order in which they fell.
    const auto k = static_cast<std::size_t>(keep);
    for (std::size_t i = 0; i < k; ++i) {
        const auto pick =
            i + numerics::SplitMix64::advance(state) % (count - i);
        std::swap(indices[i], indices[pick]);
    }
    indices.resize(k);
    std::sort(indices.begin(), indices.end());
    return indices;
}

namespace {

using ApplyH0 = std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

extern "C" int32_t gprLbfgsApplyH0(void* user, const double* v, double* out,
                                   std::size_t n)
{
    const auto& apply = *static_cast<const ApplyH0*>(user);
    try {
        const Eigen::Map<const Eigen::VectorXd> in(
            v, static_cast<Eigen::Index>(n));
        const Eigen::VectorXd applied = apply(in);
        if (static_cast<std::size_t>(applied.size()) != n ||
            !applied.allFinite())
            return 1;
        std::copy_n(applied.data(), n, out);
        return 0;
    } catch (...) {
        return 1;
    }
}

Eigen::VectorXd directionFromHistory(const std::deque<Eigen::VectorXd>& s_hist,
                                     const std::deque<Eigen::VectorXd>& y_hist,
                                     const std::deque<double>& rho_hist,
                                     const Eigen::VectorXd& force, double scale,
                                     const ApplyH0* apply,
                                     std::span<const std::size_t> indices)
{
    const auto n = static_cast<std::size_t>(force.size());
    if (n == 0 || s_hist.size() != y_hist.size() ||
        s_hist.size() != rho_hist.size()) {
        throw std::runtime_error(
            "rgmin L-BFGS direction: history does not match the force");
    }
    rgmin_abi::requireCompatibleLibrary();
    const auto count = indices.empty() ? s_hist.size() : indices.size();
    ::rgmin::LbfgsPairs pairs(n, count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto k = indices.empty() ? i : indices[i];
        if (!indices.empty() &&
            (k >= s_hist.size() || (i > 0 && k <= indices[i - 1]))) {
            throw std::invalid_argument("invalid L-BFGS history selection");
        }
        const auto& s = s_hist[k];
        const auto& y = y_hist[k];
        if (s.size() != y.size()) {
            throw std::runtime_error(
                "rgmin L-BFGS direction: a pair is not one length");
        }
        // rgmin checks the dimension, compensated curvature and reciprocal.
        // A declined pair stays out of both sweeps. A bad length throws.
        pairs.push_rho(s.data(), y.data(), rho_hist[k],
                       static_cast<std::size_t>(s.size()));
    }
    Eigen::VectorXd direction(force.size());
    if (apply) {
        pairs.direction_apply(force.data(), gprLbfgsApplyH0,
                              const_cast<ApplyH0*>(apply), direction.data(), n);
    } else {
        const Eigen::VectorXd diag =
            Eigen::VectorXd::Constant(force.size(), scale);
        pairs.direction_diagonal(force.data(), diag.data(), direction.data(),
                                 n);
    }
    if (!direction.allFinite()) {
        throw std::runtime_error("rgmin L-BFGS direction is not finite");
    }
    return direction;
}

}  // namespace

Eigen::VectorXd twoLoopRecursion(const std::deque<Eigen::VectorXd>& s_hist,
                                 const std::deque<Eigen::VectorXd>& y_hist,
                                 const std::deque<double>& rho_hist,
                                 const Eigen::VectorXd& force, double H0)
{
    return twoLoopRecursion(s_hist, y_hist, rho_hist, force, H0, {});
}

Eigen::VectorXd twoLoopRecursion(const std::deque<Eigen::VectorXd>& s_hist,
                                 const std::deque<Eigen::VectorXd>& y_hist,
                                 const std::deque<double>& rho_hist,
                                 const Eigen::VectorXd& force, double H0,
                                 std::span<const std::size_t> indices)
{
    if (!(H0 > 0.0) || !std::isfinite(H0)) {
        throw std::runtime_error(
            "rgmin L-BFGS direction: H0 scale is not positive");
    }
    return directionFromHistory(s_hist, y_hist, rho_hist, force, H0, nullptr,
                                indices);
}

Eigen::VectorXd twoLoopRecursion(const std::deque<Eigen::VectorXd>& s_hist,
                                 const std::deque<Eigen::VectorXd>& y_hist,
                                 const std::deque<double>& rho_hist,
                                 const Eigen::VectorXd& force,
                                 const ApplyH0& apply_H0)
{
    return directionFromHistory(s_hist, y_hist, rho_hist, force, 0.0, &apply_H0,
                                {});
}

}  // namespace gpr::optim
