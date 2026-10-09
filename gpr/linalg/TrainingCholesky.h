// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include "TrainingProduct.h"

namespace gpr::linalg {

/// Panel boundaries are independent of the process grid.
/// Native arithmetic factors and solves panels; Scheme II updates the trailing
/// matrix. Only the lower triangle is an input. Failure can modify that input.
bool trainingCholeskyLower(ProductMatrix lower);
bool trainingCholeskySelected(Eigen::Index order);

#ifdef GPR_LINALG_SCALAPACK
class DistributedState;
/// Preserve the supplied block-cyclic layout. Replicated workspace is one
/// column panel, not the covariance matrix. All ranks call this collectively.
bool trainingCholeskyDistributed(double* lower, const int* descriptor,
                                 int order, const DistributedState& state);
#endif

}  // namespace gpr::linalg
