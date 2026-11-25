// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file gpr_optim_testing.h
 * @brief C++ test seam onto the native model behind a C API handle.
 *
 * Not part of the C ABI and not installed. The C API keeps gpr_model_s
 * opaque; tests that must compare a handle's output with a reference built
 * from the same native model reach it through these functions instead of
 * restating the handle layout.
 */

#ifndef GPR_CAPI_GPR_OPTIM_TESTING_H_
#define GPR_CAPI_GPR_OPTIM_TESTING_H_

#include "gpr_optim_c.h"

namespace gpr {
class GaussianProcessRegression;
}

namespace gpr::capi::testing {

/**
 * @brief The native Gaussian process behind @p model.
 *
 * A test may change reporting options on it, such as the variance
 * convention, before it queries the handle.
 * @return nullptr for a NULL, released or non-GP handle, or one that has not
 *         been initialized.
 */
[[nodiscard]] gpr::GaussianProcessRegression* nativeModel(
    gpr_model_t model) noexcept;

/**
 * @brief Select the HS-SVD or the dense Cholesky posterior of a trained
 *        handle and condition it again on the handle's training data.
 * @return GPR_SUCCESS, GPR_ERR_NULL_HANDLE for a dead handle,
 *         GPR_ERR_NOT_TRAINED before gpr_model_train, or the status of a
 *         failed conditioning.
 */
int setHssvdBackend(gpr_model_t model, gpr_hssvd_backend_t selection);

}  // namespace gpr::capi::testing

#endif  // GPR_CAPI_GPR_OPTIM_TESTING_H_
