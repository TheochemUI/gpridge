#ifndef GPR_NEB_FINGERPRINTBAND_H
#define GPR_NEB_FINGERPRINTBAND_H

// Band relaxation in the GP's own coordinates.
//
// The kernel measures geometry through the lengthscale-whitened
// inverse-distance features phi_tilde_k = phi_k / l_pt(k); in those
// coordinates the squared-exponential kernel is isotropic with unit
// lengthscale, so the one-dimensional saddle-curvature transfer
// analysis applies per coordinate exactly (the faithful band u <= 1/4
// and the resolution limit d_min carry no transfer-of-constants
// problem, unlike the Cartesian EMD expressions that measurement
// rejected). Relaxing the band in phi_tilde therefore gives the
// optimizer steps that are natural in the kernel metric.
//
// This adapter decorates a Cartesian band objective: positions() and
// setPositions() speak whitened feature coordinates, force() pulls
// the Cartesian NEB force back through the lengthscale-scaled
// descriptor Jacobian's pseudo-inverse, and the inverse coordinate
// map runs a Gauss-Newton iteration with a Cartesian-step fallback.
// The convergence test and every certificate stay Cartesian: the
// adapter changes the geometry of the steps, never the meaning of
// termination.

#include <Eigen/Dense>
#include <functional>
#include <vector>

#include "../auxiliary/InverseDistanceDescriptor.h"
#include "GPNEB.h"

namespace gpr {
namespace neb {
namespace detail {

class FingerprintBandObjective final : public GlobalLBFGSObjective {
public:
    // inner: the Cartesian band objective (positions are the
    // concatenated interior-image coordinates). conf_info supplies the
    // pairtype table; lengthscales: one entry per pairtype (or a
    // single shared entry), the live fitted values.
    FingerprintBandObjective(GlobalLBFGSObjective& inner,
                             const AtomsConfiguration& conf_info,
                             const Eigen::VectorXd& lengthscales);

    [[nodiscard]] Eigen::VectorXd positions() const override;
    [[nodiscard]] Eigen::VectorXd force() const override;
    void setPositions(const Eigen::VectorXd& positions) override;
    bool refresh(bool finite_difference_step) override;
    [[nodiscard]] Eigen::Index imageDof() const override;

    // Whitened features of one image's Cartesian coordinates.
    void imageFeatures(const Eigen::VectorXd& x_image,
                       Eigen::VectorXd& phi_tilde) const;
    // Whitened features and the whitened Jacobian.
    void imageFeaturesWithJacobian(const Eigen::VectorXd& x_image,
                                   Eigen::VectorXd& phi_tilde,
                                   EigenMatrix& J_tilde) const;

    [[nodiscard]] Eigen::Index featureDim() const { return d_feat_; }
    [[nodiscard]] int lastBackTransformIterations() const
    {
        return last_back_transform_iterations_;
    }

private:
    // Truncated pseudo-inverse of the whitened Jacobian. The rank cut
    // keeps singular values above sigma_max * n * machine-eps (the
    // standard numerical-rank tolerance); for an isolated molecule the
    // retained rank is at most 3N - 6 by construction of the
    // descriptor's rigid-motion invariance.
    static EigenMatrix truncatedPseudoInverse(const EigenMatrix& J);

    GlobalLBFGSObjective& inner_;
    const AtomsConfiguration& conf_info_;
    Eigen::VectorXd inv_lengthscale_per_feature_;
    Eigen::Index d_feat_ = 0;
    Eigen::Index cart_dof_ = 0;
    int last_back_transform_iterations_ = 0;
};

}  // namespace detail
}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_FINGERPRINTBAND_H
