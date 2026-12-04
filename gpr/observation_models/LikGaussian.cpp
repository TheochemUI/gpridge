// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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
    const Eigen::Index n = x.rows();
    Eigen::VectorXd variance = Eigen::VectorXd::Constant(n, sigma2);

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
                    variance(i) += robust_extra_sigma2_(v);
                    break;
                }
            }
        }
    }
    const Eigen::Index n_virtual = virtual_geometries_.rows();
    if (n_virtual == 0 || !(virtual_noise_sigma2_ > 0.0)) return variance;
    const Eigen::Index d = virtual_geometries_.cols();
    if (x.cols() != d && x.cols() != d + 1) return variance;
    const bool has_block_column = x.cols() == d + 1;
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index v = 0; v < n_virtual; ++v) {
            if ((x.row(i).head(d).array() == virtual_geometries_.row(v).array())
                    .all()) {
                // Derivative-only constraint: the energy row of a
                // virtual geometry is effectively removed (its
                // standardized residual is absorbed by the mean, so a
                // prior-mean energy target would build an artificial
                // wall). The removal constant stays in training units.
                // The derivative rows carry the soft pin, converted
                // from the registered physical variance into the same
                // units as sigma2.
                const bool is_energy_row = has_block_column && x(i, d) == 0.0;
                const double pin_noise =
                    virtual_noise_sigma2_ / training_output_variance_scale_;
                variance(i) +=
                    is_energy_row ? kVirtualEnergyRowNoise : pin_noise;
                break;
            }
        }
    }
    return variance;
}

void LikGaussian::evaluateTrainingCovarianceMatrix(const Coord& x,
                                                   FieldMatrixd& C)
{
    C = evaluateTrainingVariance(x).asDiagonal();
}

} /* namespace gpr */
