// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * LBFGS.cpp
 *
 *  Created on: 31 Mar 2021
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "LBFGS.h"

#include <cmath>
#include <utility>
#include <vector>

namespace gpr {
namespace optim {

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

Eigen::VectorXd twoLoopRecursion(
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
    // The reference recursion admits every stored pair, negative curvature
    // included, and scales H0 by the newest pair whatever its sign. A
    // positive-curvature filter empties the history exactly where the
    // effective-force landscape turns stiff, the update degenerates to
    // scaled gradient descent, and the walk creeps: fast-or-stuck inner
    // iteration counts against the reference's uniform ones. Only an exact
    // zero or non-finite product is excluded, as division demands.
    for (Index_t i = 0; i < m; ++i) {
        Eigen::VectorXd s = info.deltaOrient.row(i);
        Eigen::VectorXd y = -info.deltaF.row(i);
        const double sy = s.dot(y);
        if (sy == 0.0 || !std::isfinite(sy)) continue;
        const double yy = y.squaredNorm();
        if (yy > 0.0 && std::isfinite(yy)) H0 = sy / yy;
        s_hist.push_back(std::move(s));
        y_hist.push_back(std::move(y));
        rho_hist.push_back(1.0 / sy);
    }
    if (!(std::isfinite(H0)) || H0 == 0.0) H0 = default_scaling;
    const Eigen::VectorXd force =
        Eigen::Map<const Eigen::VectorXd>(F.data(), F.size());
    rot_orient = twoLoopRecursion(s_hist, y_hist, rho_hist, force, H0);
}

} /* namespace optim */
} /* namespace gpr */
