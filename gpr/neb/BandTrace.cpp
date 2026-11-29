// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "BandTrace.h"

#include <cmath>

#include "NEBPath.h"
#include "gpr/ml/GaussianProcessRegression.h"

namespace gpr::neb {

OieBandTraceRecord captureOieBandTrace(
    const NEBPath& path, GaussianProcessRegression& gp, int outer,
    const std::vector<double>& acquisition_variance, bool con_geometry,
    bool global_snapshot, int oracle_calls)
{
    OieBandTraceRecord rec;
    rec.outer = outer;
    rec.oracle_calls = oracle_calls;
    const int count = path.numImages();
    rec.energies.resize(count);
    rec.posterior_energy_variance.assign(count, 0.0);
    rec.neb_force_norm.assign(count, 0.0);
    rec.measured.resize(count);
    if (global_snapshot)
        rec.global_posterior_mean.R.resize(count,
                                           path.image(0).positions.size());
    if (con_geometry) rec.positions.resize(count);
    for (int i = 0; i < count; ++i) {
        const auto& image = path.image(i);
        rec.energies[i] = image.energy;
        rec.measured[i] = image.evaluated ? 1.0 : 0.0;
        if (global_snapshot)
            rec.global_posterior_mean.R.row(i) = image.positions.transpose();
        if (i > 0 && i < count - 1) {
            if (i < static_cast<int>(acquisition_variance.size()))
                rec.posterior_energy_variance[i] = acquisition_variance[i];
            const double force = path.nebForce(i).norm();
            rec.neb_force_norm[i] = std::isfinite(force) ? force : 0.0;
        }
        if (con_geometry) {
            rec.positions[i].assign(
                image.positions.data(),
                image.positions.data() + image.positions.size());
            rec.gradients.resize(count);
            rec.gradients[i].assign(
                image.gradient.data(),
                image.gradient.data() + image.gradient.size());
        }
    }
    if (global_snapshot) {
        rec.global_posterior_variance.R = rec.global_posterior_mean.R;
        gp.calculatePotentialDispatched(rec.global_posterior_mean);
        gp.calculateVarianceDispatched(rec.global_posterior_variance);
    }
    rec.magn_sigma2 = gp.getSexpAtCovarianceFunction().getMagnSigma2();
    rec.sigma2_noise = gp.getSigma2();
    const auto& lengths = gp.getSexpAtCovarianceFunction().getLengthScaleRef();
    rec.length_scales.assign(lengths.data(), lengths.data() + lengths.size());
    return rec;
}

}  // namespace gpr::neb
