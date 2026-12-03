// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "SecantHessian.h"

#include <cstdint>
#include <vector>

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
namespace {

void packRowMajor(const Eigen::MatrixXd& matrix, std::vector<double>& packed)
{
    const Eigen::Index n = matrix.rows();
    const auto nn = static_cast<std::size_t>(n);
    packed.resize(nn * nn);
    for (Eigen::Index col = 0; col < n; ++col) {
        for (Eigen::Index row = 0; row < n; ++row) {
            packed[static_cast<std::size_t>(row) * nn +
                   static_cast<std::size_t>(col)] = matrix(row, col);
        }
    }
}

bool finiteRowMajor(Eigen::MatrixXd& matrix, std::vector<double>& packed)
{
    for (double value: packed) {
        if (!std::isfinite(value)) return false;
    }
    const Eigen::Index n = matrix.rows();
    const auto nn = static_cast<std::size_t>(n);
    for (Eigen::Index col = 0; col < n; ++col) {
        for (Eigen::Index row = 0; row < n; ++row) {
            matrix(row, col) = packed[static_cast<std::size_t>(row) * nn +
                                      static_cast<std::size_t>(col)];
        }
    }
    return true;
}

}  // namespace

bool SecantHessian::updateBfgs(Eigen::MatrixXd& matrix,
                               const Eigen::VectorXd& step,
                               const Eigen::VectorXd& gradient_change)
{
    std::vector<double> packed;
    packRowMajor(matrix, packed);
    const auto applied = rgmin_bfgs_hessian_update(
        static_cast<std::int64_t>(matrix.rows()), packed.data(), step.data(),
        gradient_change.data());
    // ABI 1.77 reports an accepted BFGS update with identical entries as
    // SKIPPED and reports curvature refusal separately. An accepted pair
    // advances the reference even when the matrix entries are identical.
    if (applied == RGMIN_HESSIAN_UPDATE_SKIPPED)
        return rgmin_abi::libraryStamp().minor >= 77;
    if (applied != RGMIN_SUCCESS) return false;
    return finiteRowMajor(matrix, packed);
}

bool SecantHessian::updateSr1(Eigen::MatrixXd& matrix,
                              const Eigen::VectorXd& step,
                              const Eigen::VectorXd& gradient_change)
{
    std::vector<double> packed;
    packRowMajor(matrix, packed);
    const auto applied = rgmin_sr1_hessian_update(
        static_cast<std::int64_t>(matrix.rows()), packed.data(), step.data(),
        gradient_change.data());
    // A skip leaves the Hessian and, through observe, the reference.
    if (applied == RGMIN_HESSIAN_UPDATE_SKIPPED) return false;
    if (applied != RGMIN_SUCCESS) return false;
    return finiteRowMajor(matrix, packed);
}

bool SecantHessian::updateBofill(Eigen::MatrixXd& matrix,
                                 const Eigen::VectorXd& step,
                                 const Eigen::VectorXd& gradient_change)
{
    std::vector<double> packed;
    packRowMajor(matrix, packed);
    const int through = bofillThroughLoadedRgsaddle(
        static_cast<std::int64_t>(matrix.rows()), packed.data(), step.data(),
        gradient_change.data());
    if (through < 0) throw std::runtime_error(bofillRgsaddleAbiRefusal());
    if (through == 0) return false;
    return finiteRowMajor(matrix, packed);
}

}  // namespace gpr::optim
