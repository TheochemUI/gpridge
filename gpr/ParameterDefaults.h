// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_PARAMETER_DEFAULTS_H_
#define GPR_PARAMETER_DEFAULTS_H_

#include "structures/Structures.h"

namespace gpr {

struct CanonicalDimerDefaultOptions {
    int report_level = 1;
    double actdist_fro = 30.3;
    int evict_frozen = 0;
    int nn_frozen = 0;
    int nn_auto = 1;
    bool use_prune = false;
    int fps_history = 10;
};

/// Also installs the published Student-t magnitude prior (nu = 20, s2 = 1).
/// prior_s2 is the scale of the Gaussian length prior as well.
void applyCanonicalReadconDimerDefaults(
    InputParameters& parameters,
    const CanonicalDimerDefaultOptions& options = {});

/// Options of an unflagged ``gprd`` invocation. The CLI member defaults
/// and ``gpr_dimer_config_defaults`` both read this record.
[[nodiscard]] CanonicalDimerDefaultOptions gprdUnflaggedDimerOptions();

/// The parameter block ``gprd`` installs before it applies flags: the
/// canonical readcon dimer defaults, then the GP hyperparameter block
/// in ``main``. ``gpr_dimer_search`` starts from the same block.
void applyGprdDimerDefaults(
    InputParameters& parameters,
    const CanonicalDimerDefaultOptions& options = gprdUnflaggedDimerOptions());

[[nodiscard]] bool defaultDimerImage1EachPhase(
    bool use_hssvd, bool use_hssvd_analytic_curvature) noexcept;

}  // namespace gpr

#endif  // GPR_PARAMETER_DEFAULTS_H_
