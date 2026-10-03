// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ParameterDefaults.h"

namespace gpr {

namespace {

constexpr double kDimerSeparation = 0.01;
constexpr double kTranslationStep = 0.1;
constexpr double kTranslationMaxStep = 0.05;
constexpr double kDimerForceTolerance = 0.1;
constexpr double kInitialRotationAngleTolerance = 0.0873;
constexpr int kInitialRotationIterations = 6;
constexpr double kGpRotationAngleTolerance = 0.01;
constexpr int kGpRotationToleranceDivisor = 10;
constexpr double kMiddlePointMaxDisplacement = 0.5;
constexpr double kInteratomicDistanceRatioLimit = 2.0 / 3.0;
constexpr int kDimerOuterIterations = 300;
constexpr int kDimerInnerIterations = 200;
constexpr int kLargeIterationPolicy = 2;
constexpr double kSpecialDistanceStep = 0.02;
constexpr int kPruneWarmup = 10;
constexpr int kPruneDropCount = 4;
constexpr double kPruneThreshold = 0.5;
constexpr double kRotationRemovalProjectionThreshold = 50000.0;

}  // namespace

void applyCanonicalReadconDimerDefaults(
    InputParameters& parameters, const CanonicalDimerDefaultOptions& options)
{
    parameters.dimer_sep.value = kDimerSeparation;
    parameters.method_rot.value = "LBFGS_alg";
    parameters.method_trans.value = "LBFGS_alg";
    parameters.param_trans.value[0] = kTranslationStep;
    parameters.param_trans.value[1] = kTranslationMaxStep;
    parameters.T_dimer.value = kDimerForceTolerance;
    parameters.T_anglerot_init.value = kInitialRotationAngleTolerance;
    parameters.num_iter_initrot.value = kInitialRotationIterations;
    parameters.T_anglerot_gp.value = kGpRotationAngleTolerance;
    parameters.divisor_T_dimer_gp.value = kGpRotationToleranceDivisor;
    parameters.disp_max.value = kMiddlePointMaxDisplacement;
    parameters.ratio_at_limit.value = kInteratomicDistanceRatioLimit;
    parameters.num_bigiter.value = kDimerOuterIterations;
    parameters.num_iter.value = kDimerInnerIterations;
    parameters.islarge_num_iter.value = kLargeIterationPolicy;
    parameters.dist_sp.value[0] = kSpecialDistanceStep;
    parameters.report_level.value = options.report_level;
    parameters.actdist_fro.value = options.actdist_fro;
    parameters.evict_frozen.value = options.evict_frozen;
    parameters.nn_frozen.value = options.nn_frozen;
    parameters.nn_auto.value = options.nn_auto;
    parameters.es_dist_metric.value = DistanceMetricType::EMD;
    parameters.fps_metric.value = DistanceMetricType::EMD;
    parameters.fps_history.value = options.fps_history;
    parameters.rot_opt.value = "lbfgs";
    parameters.use_prune.value = options.use_prune;
    parameters.start_prune_at.value = kPruneWarmup;
    parameters.nprune_vals.value = kPruneDropCount;
    parameters.prune_threshold.value = kPruneThreshold;
    parameters.rotation_removal_projection_threshold.value =
        kRotationRemovalProjectionThreshold;
}

bool defaultDimerImage1EachPhase(
    const bool use_hssvd, const bool /*use_hssvd_analytic_curvature*/) noexcept
{
    // A companion force observation constrains the learned curvature even
    // when the GP Hessian itself is evaluated analytically.
    return use_hssvd;
}

}  // namespace gpr
