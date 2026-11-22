// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ModelHandle.h
 * @brief The state behind a gpr_model_t. Private to the library and its
 * tests: it is not installed and not part of the C ABI.
 */

#ifndef GPR_CAPI_MODEL_HANDLE_H
#define GPR_CAPI_MODEL_HANDLE_H

#include <memory>

#include "../ml/GaussianProcessRegression.h"
#include "gpr_optim_c.h"

struct gpr_model_s {
    gpr_model_type_t type;
    std::unique_ptr<gpr::GaussianProcessRegression> model;
    gpr::AtomsConfiguration atoms_config;
    gpr::Observation training_data;
    bool initialized = false;
    bool trained = false;
    int n_coords = 0;
    /// Evidence, in nats, that rows judged by gpr_model_rows_agree_checked
    /// have cost since the last hyperparameter fit.
    double evidence_spent = 0.0;
    gpr::GaussianProcessRegression::EvidencePosteriorStamp evidence_stamp{};
};

#endif  // GPR_CAPI_MODEL_HANDLE_H
