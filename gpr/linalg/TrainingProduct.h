// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <Eigen/Core>
#include <string>

namespace gpr::linalg {

using ConstProductMatrix =
    Eigen::Ref<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
using ProductMatrix = Eigen::Ref<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;

/// Select a Scheme II device library. Empty selects the native backend.
/// Explicit library or device errors throw; they cannot masquerade as a run
/// with the requested arithmetic. Configure before training starts.
void configureTrainingProductLibrary(const std::string& library);
bool trainingProductConfigured();

/// C = alpha op(A) op(B) + beta C. Returns false when the native backend
/// should handle the product (no device library, or a small matrix).
/// C must have the output dimensions and must not overlap either input.
bool tryTrainingProduct(ConstProductMatrix a, ConstProductMatrix b,
                        ProductMatrix c, bool transpose_a = false,
                        bool transpose_b = false, double alpha = 1.0,
                        double beta = 0.0);

/// Allocating form with a native Eigen product when no device product runs.
Eigen::MatrixXd trainingProduct(ConstProductMatrix a, ConstProductMatrix b,
                                bool transpose_a = false,
                                bool transpose_b = false);

}  // namespace gpr::linalg
