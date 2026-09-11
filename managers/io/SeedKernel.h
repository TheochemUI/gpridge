// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
#pragma once

#include <iosfwd>
#include <string>

namespace gpr {
class GaussianProcessRegression;
struct AtomsConfiguration;
struct InputParameters;

namespace io {

/// Atomic descriptor identity; moving positions belong to the observations.
[[nodiscard]] std::string seedKernelAtomsIdentity(
    const AtomsConfiguration& atoms);
[[nodiscard]] std::string seedKernelIdentity(
    const GaussianProcessRegression& gp, const AtomsConfiguration& atoms);

/// Restore the archived type map after checking physical atom identity.
bool readSeedKernelAtomTypes(std::istream& input, AtomsConfiguration& atoms,
                             const InputParameters& parameters);

/// Write fitted covariance parameters, output units, and descriptor identity.
void writeSeedKernel(std::ostream& out, const GaussianProcessRegression& gp,
                      const AtomsConfiguration& atoms);

/// Validate the complete seed before changing any model parameter.
bool readSeedKernel(std::istream& input, GaussianProcessRegression& gp,
                     const AtomsConfiguration& atoms, bool require_identity,
                     bool preserve_source_noise = false);

}  // namespace io
}  // namespace gpr
