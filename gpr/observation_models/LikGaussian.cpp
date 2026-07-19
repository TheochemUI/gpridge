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
    const Eigen::Index n_virtual = virtual_geometries_.rows();
    if (n_virtual == 0 || !(virtual_noise_sigma2_ > 0.0)) return;
    const Eigen::Index d = virtual_geometries_.cols();
    if (x.cols() != d && x.cols() != d + 1) return;
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index v = 0; v < n_virtual; ++v) {
            if ((x.row(i).head(d).array() ==
                 virtual_geometries_.row(v).array())
                    .all()) {
                C(i, i) += virtual_noise_sigma2_;
                break;
            }
        }
    }
}

} /* namespace gpr */
