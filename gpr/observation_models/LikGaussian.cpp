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
    for (Eigen::Index i = 0; i < C.rows(); ++i) {
        C(i, i) = sigma2;
    }
}

} /* namespace gpr */
