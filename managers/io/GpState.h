// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <optional>
#include <string>

#include "../../structures/Structures.h"

namespace gpr {
class GaussianProcessRegression;
struct AtomsConfiguration;
namespace neb {
struct ActiveLearningSession;
}

namespace io {

/// Trained GP snapshot: the observation rows, the fitted hyperparameters,
/// and the seed-kernel text that rebuilds charts and the heat prior.
/// Numeric arrays are the bit pattern written into the file.
struct TrainedGpState {
    Observation observations;
    FieldMatrixd length_scale;
    FieldMatrixd atomistic_length_scale;
    bool has_atomistic_length_scale = false;
    double magn_sigma2 = 0.0;
    double const_sigma2 = 0.0;
    double sigma2 = 0.0;
    double output_mean = 0.0;
    double output_scale = 1.0;
    bool output_mean_frozen = false;
    double pair_cutoff = 0.0;
    double pair_cutoff_width = 0.0;
    int model_profile = 0;
    bool has_pair_kernel = false;
    std::string kernel_text;
    std::string identity;
};

/// Write `gp-state.npz`. A second save of the same state is the same bytes.
/// When `recorded_output_mean` is set, that value is stored in
/// `output_mean.npy` and on the kernel `outputTransform` line. The model
/// is not modified.
void saveTrainedGpState(
    const std::string& path, const GaussianProcessRegression& gp,
    const Observation& observations, const AtomsConfiguration& atoms,
    std::optional<double> recorded_output_mean = std::nullopt);

[[nodiscard]] TrainedGpState loadTrainedGpState(const std::string& path);

/// A state that carries observations and no pair kernel.
[[nodiscard]] TrainedGpState observationState(const Observation& observations);

/// Install the saved hyperparameters. Raw float64 values overwrite the
/// text kernel, so a load/apply round trip keeps the bits.
/// Returns false when the kernel does not match this model.
bool applyTrainedGpState(GaussianProcessRegression& gp,
                         const TrainedGpState& state,
                         const AtomsConfiguration& atoms,
                         bool require_identity);

/// Refuse a seed whose rows are non-finite, the wrong length, or a
/// different width from this search. expected_cols < 0 skips the width
/// check. The message names how many rows would have been kept.
void refuseNonFiniteSeedRows(const Observation& observations,
                             Eigen::Index expected_cols = -1);

/// Copy seed rows into the session. They are prior data: append does not
/// count an oracle call. The hook installs hyperparameters once the
/// session builds its GP. expected_cols < 0 skips the width check; a
/// seed with rows of any other width is refused before a column is stored.
int seedSession(neb::ActiveLearningSession& session,
                const TrainedGpState& state, bool require_identity,
                Eigen::Index expected_cols = -1);

/// `--gp-init` names the npz file. `--restart` names a directory or a
/// previous output file; the npz is that directory's `gp-state.npz`, or
/// the sibling of the output file.
[[nodiscard]] std::string resolveGpStatePath(const std::string& spec,
                                             bool restart);

/// Directory of an output path, or `.` when the path has no directory.
[[nodiscard]] std::string outputDirectory(const std::string& output_path);

}  // namespace io
}  // namespace gpr
