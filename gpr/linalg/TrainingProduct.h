// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <memory>
#include <string>

namespace gpr::linalg {

namespace schemeii {
class Context;
}

using ConstProductMatrix =
    Eigen::Ref<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
using ProductMatrix = Eigen::Ref<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;

/// Select a Scheme II product. A path loads a device library through the
/// v1 C ABI; "scheme2:fp64[...]" or "scheme2:int8[...]" selects an
/// in-process CPU engine (see schemeii::parseOptions). Empty selects the
/// native backend. Explicit library or device errors throw; they cannot
/// masquerade as a run with the requested arithmetic. Configure before
/// training starts.
void configureTrainingProductLibrary(const std::string& library);
/// A device library or an in-process engine is configured.
bool trainingProductConfigured();
/// A device library (not an in-process engine) is configured.
bool trainingProductLibraryLoaded();
/// The in-process Scheme II engine, or null. The reproducible distributed
/// kernels take their tile products from it.
std::shared_ptr<const schemeii::Context> schemeIIContext();

/// C = alpha op(A) op(B) + beta C. Returns false when the native backend
/// should handle the product (no device library, or a small matrix).
/// C must have the output dimensions and must not overlap either input.
/// A partitioned call uses a size decision made for the global product, so
/// changing the process grid cannot switch a local block's arithmetic.
bool tryTrainingProduct(ConstProductMatrix a, ConstProductMatrix b,
                        ProductMatrix c, bool transpose_a = false,
                        bool transpose_b = false, double alpha = 1.0,
                        double beta = 0.0, bool partitioned = false);

/// Allocating form with a native Eigen product when no device product runs.
Eigen::MatrixXd trainingProduct(ConstProductMatrix a, ConstProductMatrix b,
                                bool transpose_a = false,
                                bool transpose_b = false);

}  // namespace gpr::linalg
