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

#include <rgmin.h>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpr {
namespace optim {

void excludeNonPositiveCurvatureBlock(Eigen::VectorXd& s, Eigen::VectorXd& y,
                                      Eigen::Index offset, Eigen::Index length)
{
    if (s.size() != y.size() || offset < 0 || length <= 0 ||
        length > s.size() || offset > s.size() - length)
        return;
    const double curvature =
        s.segment(offset, length).dot(y.segment(offset, length));
    if (!(std::isfinite(curvature) && curvature > 0.0)) {
        s.segment(offset, length).setZero();
        y.segment(offset, length).setZero();
    }
}

double barzilaiBorweinInverseScale(const Eigen::VectorXd& s,
                                   const Eigen::VectorXd& y, double fallback)
{
    const double sy = s.dot(y);
    const double yy = y.squaredNorm();
    const double scale = (yy > 0.0 && std::isfinite(yy)) ? sy / yy : fallback;
    if (sy > 0.0 && std::isfinite(sy) && scale > 0.0 && std::isfinite(scale)) {
        return scale;
    }
    return fallback;
}

Eigen::VectorXd twoLoopRecursion(const std::deque<Eigen::VectorXd>& s_hist,
                                 const std::deque<Eigen::VectorXd>& y_hist,
                                 const std::deque<double>& rho_hist,
                                 const Eigen::VectorXd& force, double H0)
{
    if (!(H0 > 0.0) || !std::isfinite(H0)) {
        throw std::runtime_error(
            "rgmin L-BFGS direction: H0 scale is not positive");
    }
    return twoLoopRecursion(
        s_hist, y_hist, rho_hist, force,
        [H0](const Eigen::VectorXd& v) -> Eigen::VectorXd { return H0 * v; });
}

namespace {

extern "C" int32_t gprLbfgsApplyH0(void* user, const double* v, double* out,
                                   std::size_t n)
{
    const auto* apply = static_cast<
        const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>*>(user);
    try {
        const Eigen::Map<const Eigen::VectorXd> in(
            v, static_cast<Eigen::Index>(n));
        const Eigen::VectorXd applied = (*apply)(in);
        if (static_cast<std::size_t>(applied.size()) != n ||
            !applied.allFinite())
            return 1;
        for (std::size_t i = 0; i < n; ++i)
            out[i] = applied[static_cast<Eigen::Index>(i)];
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // namespace

Eigen::VectorXd twoLoopRecursion(
    const std::deque<Eigen::VectorXd>& s_hist,
    const std::deque<Eigen::VectorXd>& y_hist,
    const std::deque<double>& rho_hist, const Eigen::VectorXd& force,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& apply_H0)
{
    const auto n = static_cast<std::size_t>(force.size());
    auto raise_rgmin = []() {
        const char* msg = rgmin_last_error();
        const std::string text = msg != nullptr && msg[0] != '\0'
                                     ? msg
                                     : "rgmin L-BFGS direction failed";
        throw std::runtime_error(text);
    };
    if (n == 0 || s_hist.size() != y_hist.size() ||
        s_hist.size() != rho_hist.size()) {
        throw std::runtime_error(
            "rgmin L-BFGS direction: history does not match the force");
    }
    rgmin_lbfgs_pairs_t* pairs = rgmin_lbfgs_pairs_create(n, s_hist.size());
    if (pairs == nullptr) raise_rgmin();
    for (std::size_t k = 0; k < s_hist.size(); ++k) {
        const auto len = static_cast<std::size_t>(s_hist[k].size());
        if (static_cast<std::size_t>(y_hist[k].size()) != len) {
            rgmin_lbfgs_pairs_free(pairs);
            throw std::runtime_error(
                "rgmin L-BFGS direction: a pair is not one length");
        }
        int32_t stored = 0;
        // stored == 0 is the relative-curvature gate (s·y <= 1e-8
        // ||s|| ||y||) or a rho that is not finite and positive. The
        // pair stays out of the handle. A failed call throws
        // rgmin_last_error() and does not run another two-loop.
        const double sy = s_hist[k].dot(y_hist[k]);
        const double s_norm = s_hist[k].stableNorm();
        const double y_norm = y_hist[k].stableNorm();
        const double relative = 1.0e-8 * s_norm * y_norm;
        if (!s_hist[k].allFinite() || !y_hist[k].allFinite() ||
            !std::isfinite(sy) || !std::isfinite(s_norm) ||
            !std::isfinite(y_norm) || !(sy > 0.0) || !(sy > relative) ||
            !(rho_hist[k] > 0.0) || !std::isfinite(rho_hist[k])) {
            continue;
        }
        if (rgmin_lbfgs_pairs_push_rho(pairs, s_hist[k].data(),
                                       y_hist[k].data(), rho_hist[k], len,
                                       &stored) != RGMIN_SUCCESS) {
            const char* msg = rgmin_last_error();
            const std::string text = msg != nullptr ? msg : "";
            rgmin_lbfgs_pairs_free(pairs);
            throw std::runtime_error(
                text.empty() ? "rgmin_lbfgs_pairs_push_rho failed" : text);
        }
        if (stored == 0) continue;
    }
    Eigen::VectorXd direction(force.size());
    const auto status = rgmin_lbfgs_direction(
        pairs, force.data(), nullptr, gprLbfgsApplyH0,
        const_cast<void*>(static_cast<const void*>(&apply_H0)),
        direction.data(), n);
    rgmin_lbfgs_pairs_free(pairs);
    if (status != RGMIN_SUCCESS) {
        const char* msg = rgmin_last_error();
        const std::string text = msg != nullptr ? msg : "";
        throw std::runtime_error(text.empty() ? "rgmin_lbfgs_direction failed"
                                              : text);
    }
    if (!direction.allFinite()) {
        throw std::runtime_error("rgmin L-BFGS direction is not finite");
    }
    return direction;
}

} /* namespace optim */
} /* namespace gpr */
