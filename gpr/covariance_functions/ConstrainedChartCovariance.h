// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_CONSTRAINEDCHARTCOVARIANCE_H_
#define GPR_CONSTRAINEDCHARTCOVARIANCE_H_

#include <Eigen/Dense>
#include <memory>

#include "../auxiliary/InternalCoordinates.h"

namespace gpr {

/// Jidling 2017 linearly constrained covariance on a fixed tangent chart.
///
/// The InternalCoordinateChart thin-SVD basis N spans the nonredundant
/// Wilson row space. A latent GP q on those coordinates has covariance
/// K_q. The ambient Cartesian field is f = N q, so
///
///     K = N K_q N^T .
///
/// Any direction v orthogonal to range(N) satisfies K v = 0: zero prior
/// variance by construction. A descriptor nullspace can contain physical
/// bending at a linear geometry; this algebra does not make those directions
/// forbidden motion. A projected vector-field covariance alone does not
/// establish consistency with a scalar energy process. arXiv 1703.00787.
class ConstrainedChartCovariance {
public:
    explicit ConstrainedChartCovariance(
        std::shared_ptr<const geometry::InternalCoordinateChart> chart);

    [[nodiscard]] const geometry::InternalCoordinateChart& chart() const
    {
        return *chart_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept
    {
        return chart_->tangentBasis();
    }
    [[nodiscard]] Eigen::Index ambientDimension() const noexcept
    {
        return chart_->anchor().size();
    }
    [[nodiscard]] Eigen::Index latentDimension() const noexcept
    {
        return chart_->rank();
    }

    /// Single-geometry sandwich. K_q is r x r; the result is D x D.
    [[nodiscard]] Eigen::MatrixXd projectLatent(
        const Eigen::MatrixXd& K_q) const;

    /// n-point sandwich with the same anchored N at every geometry.
    /// K_q is (n r) x (n r); the result is (n D) x (n D).
    [[nodiscard]] Eigen::MatrixXd projectLatentField(
        const Eigen::MatrixXd& K_q, Eigen::Index n_points) const;

    /// Scalar latent kernel k (n x n) shared by every tangent component:
    /// \f$K = k \otimes (N N^T)\f$.
    [[nodiscard]] Eigen::MatrixXd kroneckerAmbient(
        const Eigen::MatrixXd& scalar_kernel) const;

    /// K = k N N^T = k P for a scalar latent kernel value k.
    [[nodiscard]] Eigen::MatrixXd isotropicAmbient(double latent_kernel) const;

    /// Ambient prior quadratic form v^T K v. Zero for v orthogonal to N.
    [[nodiscard]] double ambientVariance(const Eigen::MatrixXd& K_q,
                                         const Eigen::VectorXd& v) const;

    /// Lift a latent vector: f = N q.
    [[nodiscard]] Eigen::VectorXd liftLatent(const Eigen::VectorXd& q) const;

private:
    void requireLatentGram(const Eigen::MatrixXd& K_q,
                           Eigen::Index expected_rows) const;

    std::shared_ptr<const geometry::InternalCoordinateChart> chart_;
};

}  // namespace gpr

#endif  // GPR_CONSTRAINEDCHARTCOVARIANCE_H_
