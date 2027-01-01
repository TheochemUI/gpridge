// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "IRAAlign.h"

#include <limits>

#include "LebedevLaikov.h"
#include "RgdescAlignment.h"

namespace aux {

namespace {

bool fitFrame(const Eigen::VectorXd& reference, const Eigen::VectorXd& mobile,
              rgdesc_align_fit_t& fit)
{
    const Eigen::Index n = reference.size();
    if (n == 0 || n != mobile.size() || n % 3 != 0 ||
        !reference.allFinite() || !mobile.allFinite())
        return false;
    const auto target = detail::alignmentCloud(reference);
    const auto source = detail::alignmentCloud(mobile);
    auto config = rgdesc_align_fit_config_default();
    config.summation = 1;  // Exact sums for the centroids and covariance.
    return rgdesc_align_fit(&target, &source, &config, &fit) == RGDESC_OK;
}

bool place(const rgdesc_align_fit_t& fit, const Eigen::VectorXd& mobile,
           Eigen::VectorXd& aligned)
{
    aligned.resize(mobile.size());
    return rgdesc_align_apply(&fit, mobile.data(),
                              static_cast<std::size_t>(mobile.size() / 3),
                              aligned.data()) == RGDESC_OK &&
           aligned.allFinite();
}

}  // namespace

namespace detail {

OracleOrientation kabschOrientation(const Eigen::VectorXd& reference,
                                    const Eigen::VectorXd& positions)
{
    OracleOrientation out;
    out.positions = positions;
    rgdesc_align_fit_t fit{};
    Eigen::VectorXd aligned;
    if (!fitFrame(reference, positions, fit) || !place(fit, positions, aligned))
        return out;

    // rgdesc multiplies a row vector on the right. The force pullback
    // uses the transpose of the corresponding column-vector map.
    using Rows = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
    const Eigen::Matrix3d rotation =
        Eigen::Map<const Rows>(fit.rotation).transpose();
    const Eigen::Map<const Eigen::Vector3d> translation(fit.translation);
    constexpr double identity_tol = 1.0e-9;
    if ((aligned - positions).cwiseAbs().maxCoeff() < identity_tol &&
        (rotation - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() <
            identity_tol &&
        translation.cwiseAbs().maxCoeff() < identity_tol)
        return out;
    out.positions.swap(aligned);
    out.rotation = rotation;
    out.translation = translation;
    out.passthrough = false;
    return out;
}

}  // namespace detail

Eigen::VectorXd kabschAlignProductToReactant(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions)
{
    rgdesc_align_fit_t fit{};
    Eigen::VectorXd aligned;
    if (!fitFrame(reactant_positions, product_positions, fit) ||
        !place(fit, product_positions, aligned))
        return product_positions;
    return aligned;
}

double rigidAlignedRmsd(const Eigen::VectorXd& reference,
                        const Eigen::VectorXd& mobile)
{
    rgdesc_align_fit_t fit{};
    if (!fitFrame(reference, mobile, fit))
        return std::numeric_limits<double>::quiet_NaN();
    return fit.rmsd;
}

}  // namespace aux
