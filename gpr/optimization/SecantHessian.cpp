// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "SecantHessian.h"

#include <cstdint>

#include "../ml/RgminAbi.h"

// BFGS has no local update. rgmin is required, and the export has to be
// visible. A header that does not declare it stops the build here.
#if !defined(GPR_RGMIN_BFGS_HESSIAN) || !defined(GPR_RGMIN_SR1_HESSIAN)
#error \
    "gpridge requires rgmin_bfgs_hessian_update and rgmin_sr1_hessian_update. The local BFGS and SR1 updates were removed."
#endif
#if !__has_include(<rgsaddle.h>)
#error \
    "gpridge requires rgsaddle (rgsaddle_hessian_bofill). The local Bofill update was removed."
#endif

#include <rgmin.h>

namespace gpr::optim {

bool SecantHessian::update(Eigen::MatrixXd& matrix, SecantHessianMethod method,
                           const Eigen::VectorXd& step,
                           const Eigen::VectorXd& gradient_change)
{
    const std::int64_t n = matrix.rows();
    if (n == 0 || n != matrix.cols() || step.size() != n ||
        gradient_change.size() != n || !matrix.allFinite() ||
        !step.allFinite() || !gradient_change.allFinite())
        return false;

    // Both libraries take row-major storage. Keep a rejected or nonfinite
    // update out of the caller's matrix, including when the kernel wrote it.
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        packed = matrix;
    switch (method) {
        case SecantHessianMethod::BFGS: {
            rgmin_abi::requireCompatibleLibrary();
            const auto status = rgmin_bfgs_hessian_update(
                n, packed.data(), step.data(), gradient_change.data());
            // From ABI 1.77 an identical BFGS pair advances the reference.
            // Curvature refusal has its own status.
            if (status == RGMIN_HESSIAN_UPDATE_SKIPPED)
                return rgmin_abi::libraryStamp().minor >= 77;
            if (status != RGMIN_SUCCESS) return false;
            break;
        }
        case SecantHessianMethod::SR1:
            rgmin_abi::requireCompatibleLibrary();
            if (rgmin_sr1_hessian_update(n, packed.data(), step.data(),
                                         gradient_change.data()) !=
                RGMIN_SUCCESS)
                return false;
            break;
        case SecantHessianMethod::Bofill: {
            const int status = bofillThroughLoadedRgsaddle(
                n, packed.data(), step.data(), gradient_change.data());
            if (status < 0)
                throw std::runtime_error(bofillRgsaddleAbiRefusal());
            if (status == 0) return false;
            break;
        }
        default:
            return false;
    }
    if (!packed.allFinite()) return false;
    matrix = packed;
    return true;
}

}  // namespace gpr::optim
