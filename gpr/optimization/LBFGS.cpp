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

#ifdef USE_RGMIN
#include <rgmin.h>
#endif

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
    if (std::isfinite(curvature) && curvature <= 0.0) {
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
    return twoLoopRecursion(
        s_hist, y_hist, rho_hist, force,
        [H0](const Eigen::VectorXd& v) -> Eigen::VectorXd { return H0 * v; });
}

#ifdef USE_RGMIN
namespace {

extern "C" int32_t gprLbfgsApplyH0(void* user, const double* v, double* out,
                                   std::size_t n)
{
    const auto* apply = static_cast<
        const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>*>(user);
    const Eigen::Map<const Eigen::VectorXd> in(v, static_cast<Eigen::Index>(n));
    const Eigen::VectorXd applied = (*apply)(in);
    if (static_cast<std::size_t>(applied.size()) != n) return 1;
    for (std::size_t i = 0; i < n; ++i)
        out[i] = applied[static_cast<Eigen::Index>(i)];
    return 0;
}

}  // namespace
#endif

namespace {

// Nocedal-Wright 7.4 in index order. q starts at -g and each dot is
// sum_i a_i b_i from the first coordinate. This is the recursion the
// 0.5 pair handle ran, and the one a caller of twoLoopRecursion holds
// the rhos for.
Eigen::VectorXd twoLoopReference(
    const std::deque<Eigen::VectorXd>& s_hist,
    const std::deque<Eigen::VectorXd>& y_hist,
    const std::deque<double>& rho_hist, const Eigen::VectorXd& force,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& apply_H0)
{
    const std::size_t m = s_hist.size();
    Eigen::VectorXd q = -force;
    std::vector<double> alpha(m, 0.0);
    for (int i = static_cast<int>(m) - 1; i >= 0; --i) {
        const std::size_t k = static_cast<std::size_t>(i);
        alpha[k] = rho_hist[k] * s_hist[k].dot(q);
        q -= alpha[k] * y_hist[k];
    }
    Eigen::VectorXd z = apply_H0(q);
    for (std::size_t i = 0; i < m; ++i) {
        const double beta = rho_hist[i] * y_hist[i].dot(z);
        z += s_hist[i] * (alpha[i] - beta);
    }
    return z;
}

}  // namespace

Eigen::VectorXd twoLoopRecursion(
    const std::deque<Eigen::VectorXd>& s_hist,
    const std::deque<Eigen::VectorXd>& y_hist,
    const std::deque<double>& rho_hist, const Eigen::VectorXd& force,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& apply_H0)
{
#ifdef USE_RGMIN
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
    bool kept_every_pair = true;
    for (std::size_t k = 0; k < s_hist.size(); ++k) {
        const auto len = static_cast<std::size_t>(s_hist[k].size());
        if (static_cast<std::size_t>(y_hist[k].size()) != len) {
            rgmin_lbfgs_pairs_free(pairs);
            throw std::runtime_error(
                "rgmin L-BFGS direction: a pair is not one length");
        }
        int32_t stored = 0;
        // A length other than the handle dimension fails. Success with
        // stored == 0 is the relative-curvature gate: s·y <= 1e-8
        // ||s|| ||y||, or a rho that is not finite and positive. The
        // reference recursion has no such gate. A pair it would keep
        // and this gate drops is a different update, so the direction
        // below is the reference one.
        if (rgmin_lbfgs_pairs_push_rho(pairs, s_hist[k].data(),
                                       y_hist[k].data(), rho_hist[k], len,
                                       &stored) != RGMIN_SUCCESS) {
            const char* msg = rgmin_last_error();
            const std::string text = msg != nullptr ? msg : "";
            rgmin_lbfgs_pairs_free(pairs);
            throw std::runtime_error(
                text.empty() ? "rgmin_lbfgs_pairs_push_rho failed" : text);
        }
        if (stored == 0) kept_every_pair = false;
    }
    if (kept_every_pair) {
        Eigen::VectorXd direction(force.size());
        const auto status = rgmin_lbfgs_direction(
            pairs, force.data(), nullptr, gprLbfgsApplyH0,
            const_cast<void*>(static_cast<const void*>(&apply_H0)),
            direction.data(), n);
        rgmin_lbfgs_pairs_free(pairs);
        if (status != RGMIN_SUCCESS) {
            const char* msg = rgmin_last_error();
            const std::string text = msg != nullptr ? msg : "";
            throw std::runtime_error(
                text.empty() ? "rgmin_lbfgs_direction failed" : text);
        }
        return direction;
    }
    rgmin_lbfgs_pairs_free(pairs);
#endif
    return twoLoopReference(s_hist, y_hist, rho_hist, force, apply_H0);
}

LBFGS::LBFGS()
{
    default_scaling = 0.01;
}

LBFGS::~LBFGS() { }

void LBFGS::execute(const FieldMatrixd& F, const LBFGSInfo& info,
                    Eigen::VectorXd& rot_orient)
{
    // Adapt the LBFGSInfo row-major matrices to the deque kernel
    // signature. The dimer convention stores y_k = -deltaF.row(k)
    // (sign-flip because deltaF tracks the NEB-force change but the
    // kernel expects the gradient change). rho_k = 1/(y_k . s_k).
    const Index_t m = info.deltaOrient.rows();
    std::deque<Eigen::VectorXd> s_hist;
    std::deque<Eigen::VectorXd> y_hist;
    std::deque<double> rho_hist;
    double H0 = default_scaling;
    for (Index_t i = 0; i < m; ++i) {
        Eigen::VectorXd s = info.deltaOrient.row(i);
        Eigen::VectorXd y = -info.deltaF.row(i);
        const double sy = s.dot(y);
        if (!(sy > 0.0) || !std::isfinite(sy)) continue;
        H0 = barzilaiBorweinInverseScale(s, y, default_scaling);
        s_hist.push_back(std::move(s));
        y_hist.push_back(std::move(y));
        rho_hist.push_back(1.0 / sy);
    }
    const Eigen::VectorXd force =
        Eigen::Map<const Eigen::VectorXd>(F.data(), F.size());
    rot_orient = twoLoopRecursion(s_hist, y_hist, rho_hist, force, H0);
}

} /* namespace optim */
} /* namespace gpr */
