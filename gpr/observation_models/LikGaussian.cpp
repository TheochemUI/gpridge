// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * LikGaussian.cpp
 *
 *  Created on: 22 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "LikGaussian.h"

namespace gpr {

double LikGaussian::evaluateLogPrior()
{
    return 0.;
}

void LikGaussian::evaluateLogPriorGradient(FieldMatrixd& lpg)
{
    lpg.resize(0, 0);
}

Eigen::VectorXd LikGaussian::evaluateTrainingVariance(const Coord& x)
{
    FieldMatrixd covariance;
    evaluateTrainingCovarianceMatrix(x, covariance);
    return covariance.diagonal();
}

void LikGaussian::evaluateTrainingCovarianceMatrix(const Coord& x,
                                                   FieldMatrixd& C)
{
    Eigen::Index n = x.rows();

    C.resize(n, n);
    C.setZero();
    C.diagonal().setConstant(sigma2);

    // Heteroscedastic tag for virtual (conditioning-only) rows: any
    // assembly row whose coordinates bitwise-match a registered virtual
    // geometry gets extra noise on its diagonal. Both sides are pure
    // copies of the same observation rows, so exact comparison is the
    // correct identity test and no index bookkeeping survives row
    // permutation or subset selection incorrectly. The repetitive
    // layout appends the block id as a trailing column of x; only the
    // leading coordinate columns participate in the match.
    // Robust rows: every channel of a geometry whose leave-one-geometry-
    // out residual exceeded the model's expectation carries the extra
    // noise its Student-t weight prescribes (see updateRobustRowWeights).
    const Eigen::Index n_robust = robust_geometries_.rows();
    if (n_robust > 0 && robust_extra_sigma2_.size() == n_robust &&
        (x.cols() == robust_geometries_.cols() ||
         x.cols() == robust_geometries_.cols() + 1)) {
        const Eigen::Index dr = robust_geometries_.cols();
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index v = 0; v < n_robust; ++v) {
                if (!(robust_extra_sigma2_(v) > 0.0)) continue;
                if ((x.row(i).head(dr).array() ==
                     robust_geometries_.row(v).array())
                        .all()) {
                    C(i, i) += robust_extra_sigma2_(v);
                    break;
                }
            }
        }
    }
    const Eigen::Index n_virtual = virtual_geometries_.rows();
    if (n_virtual == 0 || !(virtual_noise_sigma2_ > 0.0)) return;
    const Eigen::Index d = virtual_geometries_.cols();
    if (x.cols() != d && x.cols() != d + 1) return;
    const bool has_block_column = x.cols() == d + 1;
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index v = 0; v < n_virtual; ++v) {
            if ((x.row(i).head(d).array() == virtual_geometries_.row(v).array())
                    .all()) {
                // Derivative-only constraint: the energy row of a
                // virtual geometry is effectively removed (the raw
                // energy scale is absorbed by the constant-offset
                // block, so a prior-mean energy target would build an
                // artificial wall); the derivative rows carry the soft
                // pin noise.
                const bool is_energy_row = has_block_column && x(i, d) == 0.0;
                C(i, i) += is_energy_row ? kVirtualEnergyRowNoise
                                         : virtual_noise_sigma2_;
                break;
            }
        }
    }
}

} /* namespace gpr */
