// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
#pragma once

#include <vector>

#include "structures/Structures.h"

namespace gpr {
class GaussianProcessRegression;
namespace neb {
class NEBPath;

/// Band state and a global posterior evaluated at the recorded geometries.
/// Acquisition variances describe the selection step; the global posterior
/// mean and variance describe one fitted state without replacing measured rows.
struct OieBandTraceRecord {
    int outer = 0;
    std::vector<double> energies;
    std::vector<double> posterior_energy_variance;
    std::vector<double> neb_force_norm;
    std::vector<double> measured;
    double magn_sigma2 = 0.0;
    double sigma2_noise = 0.0;
    std::vector<double> length_scales;
    std::vector<std::vector<double>> positions;
    /// Per-image Cartesian gradients, same layout as positions. Empty when
    /// the trace did not record geometry.
    std::vector<std::vector<double>> gradients;
    Observation global_posterior_mean;
    Observation global_posterior_variance;
};

/// Query the fitted global model without updating the band or refitting.
[[nodiscard]] OieBandTraceRecord captureOieBandTrace(
    const NEBPath& path, GaussianProcessRegression& gp, int outer,
    const std::vector<double>& acquisition_variance, bool con_geometry);

}  // namespace neb
}  // namespace gpr
