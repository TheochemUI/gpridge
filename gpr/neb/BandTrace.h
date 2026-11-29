// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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
    /// Oracle calls made by the end of this outer iteration.
    int oracle_calls = -1;
    std::vector<double> length_scales;
    std::vector<std::vector<double>> positions;
    /// Per-image Cartesian gradients, same layout as positions. Empty when
    /// the trace did not record geometry.
    std::vector<std::vector<double>> gradients;
    /// Global posterior at the band images. Empty unless the snapshot was
    /// requested: it is the one part of the record the loop does not
    /// already hold.
    Observation global_posterior_mean;
    Observation global_posterior_variance;
};

/// Record what the outer iteration already holds (band energies, the
/// measured mask, NEB force norms, the acquisition variance,
/// hyperparameters, the oracle-call count). With \p global_snapshot the
/// fitted global model is also queried at every image, without updating
/// the band or refitting.
[[nodiscard]] OieBandTraceRecord captureOieBandTrace(
    const NEBPath& path, GaussianProcessRegression& gp, int outer,
    const std::vector<double>& acquisition_variance, bool con_geometry,
    bool global_snapshot = true, int oracle_calls = -1);

}  // namespace neb
}  // namespace gpr
