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

#include <vector>

namespace gpr {
namespace optim {

Eigen::VectorXd twoLoopRecursion(const std::deque<Eigen::VectorXd>& s_hist,
                                 const std::deque<Eigen::VectorXd>& y_hist,
                                 const std::deque<double>& rho_hist,
                                 const Eigen::VectorXd& force, double H0)
{
    return twoLoopRecursion(
        s_hist, y_hist, rho_hist, force,
        [H0](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            return H0 * v;
        });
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
    for (Index_t i = 0; i < m; ++i) {
        s_hist.emplace_back(info.deltaOrient.row(i));
        y_hist.emplace_back(-info.deltaF.row(i));
        rho_hist.push_back(1.0 / y_hist.back().dot(s_hist.back()));
    }
    // Initial inverse-Hessian scaling: Nocedal & Wright eq. 7.20
    // gamma = s_{m-1}.y_{m-1} / y_{m-1}.y_{m-1}, falling back to
    // default_scaling when no curvature pair is available yet.
    double H0 = default_scaling;
    if (m > 0) {
        const Eigen::VectorXd& s_last = s_hist.back();
        const Eigen::VectorXd& y_last = y_hist.back();
        H0 = s_last.dot(y_last) / y_last.dot(y_last);
    }
    const Eigen::VectorXd force =
        Eigen::Map<const Eigen::VectorXd>(F.data(), F.size());
    rot_orient = twoLoopRecursion(s_hist, y_hist, rho_hist, force, H0);
}

} /* namespace optim */
} /* namespace gpr */
