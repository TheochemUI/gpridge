#include "FingerprintBand.h"

#include <cmath>
#include <limits>

namespace gpr {
namespace neb {
namespace detail {

FingerprintBandObjective::FingerprintBandObjective(
    GlobalLBFGSObjective& inner, const AtomsConfiguration& conf_info,
    const Eigen::VectorXd& lengthscales)
    : inner_(inner), conf_info_(conf_info)
{
    d_feat_ = InverseDistanceDescriptor::featureDimension(conf_info_);
    cart_dof_ = inner_.imageDof();
    const std::vector<int> pairtypes =
        InverseDistanceDescriptor::featurePairtypes(conf_info_);
    inv_lengthscale_per_feature_.resize(d_feat_);
    for (Eigen::Index f = 0; f < d_feat_; ++f) {
        // Single shared lengthscale covers every pairtype; the ARD
        // case indexes per feature.
        const Eigen::Index idx =
            lengthscales.size() == 1
                ? 0
                : static_cast<Eigen::Index>(
                      pairtypes[static_cast<std::size_t>(f)]);
        const double l = idx >= 0 && idx < lengthscales.size()
                             ? lengthscales(idx)
                             : lengthscales(0);
        inv_lengthscale_per_feature_(f) =
            std::isfinite(l) && l > 0.0 ? 1.0 / l : 1.0;
    }
}

void FingerprintBandObjective::imageFeatures(const Eigen::VectorXd& x_image,
                                             Eigen::VectorXd& phi_tilde) const
{
    Coord x;
    x.resize(1, x_image.size());
    x.row(0) = x_image.transpose();
    Eigen::VectorXd phi;
    InverseDistanceDescriptor::compute(x, conf_info_, phi);
    phi_tilde = phi.cwiseProduct(inv_lengthscale_per_feature_);
}

void FingerprintBandObjective::imageFeaturesWithJacobian(
    const Eigen::VectorXd& x_image, Eigen::VectorXd& phi_tilde,
    EigenMatrix& J_tilde) const
{
    Coord x;
    x.resize(1, x_image.size());
    x.row(0) = x_image.transpose();
    Eigen::VectorXd phi;
    EigenMatrix J;
    InverseDistanceDescriptor::computeWithJacobian(x, conf_info_, phi, J);
    phi_tilde = phi.cwiseProduct(inv_lengthscale_per_feature_);
    J_tilde = inv_lengthscale_per_feature_.asDiagonal() * J;
}

EigenMatrix FingerprintBandObjective::truncatedPseudoInverse(
    const EigenMatrix& J)
{
    Eigen::JacobiSVD<EigenMatrix> svd(
        J, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& s = svd.singularValues();
    if (s.size() == 0) return EigenMatrix::Zero(J.cols(), J.rows());
    const double tol = s(0) *
                       static_cast<double>(std::max(J.rows(), J.cols())) *
                       std::numeric_limits<double>::epsilon();
    Eigen::VectorXd s_inv = Eigen::VectorXd::Zero(s.size());
    for (Eigen::Index i = 0; i < s.size(); ++i) {
        if (s(i) > tol) s_inv(i) = 1.0 / s(i);
    }
    return svd.matrixV() * s_inv.asDiagonal() * svd.matrixU().transpose();
}

Eigen::VectorXd FingerprintBandObjective::positions() const
{
    const Eigen::VectorXd x_all = inner_.positions();
    if (x_all.size() == 0 || cart_dof_ <= 0) return Eigen::VectorXd();
    const Eigen::Index n_images = x_all.size() / cart_dof_;
    Eigen::VectorXd out(n_images * d_feat_);
    for (Eigen::Index i = 0; i < n_images; ++i) {
        Eigen::VectorXd phi_tilde;
        imageFeatures(x_all.segment(i * cart_dof_, cart_dof_), phi_tilde);
        out.segment(i * d_feat_, d_feat_) = phi_tilde;
    }
    return out;
}

Eigen::VectorXd FingerprintBandObjective::force() const
{
    // Pull the Cartesian NEB force back to the whitened feature
    // space: F_phi = (J_tilde^+)^T F_x per image. The NEB projection
    // (tangent and spring decomposition) stays Cartesian inside the
    // inner objective; the adapter changes only the geometry the
    // optimizer steps in.
    const Eigen::VectorXd x_all = inner_.positions();
    const Eigen::VectorXd f_all = inner_.force();
    if (x_all.size() == 0 || f_all.size() != x_all.size() || cart_dof_ <= 0)
        return Eigen::VectorXd();
    const Eigen::Index n_images = x_all.size() / cart_dof_;
    Eigen::VectorXd out(n_images * d_feat_);
    for (Eigen::Index i = 0; i < n_images; ++i) {
        Eigen::VectorXd phi_tilde;
        EigenMatrix J_tilde;
        imageFeaturesWithJacobian(x_all.segment(i * cart_dof_, cart_dof_),
                                  phi_tilde, J_tilde);
        const EigenMatrix J_pinv = truncatedPseudoInverse(J_tilde);
        out.segment(i * d_feat_, d_feat_) =
            J_pinv.transpose() * f_all.segment(i * cart_dof_, cart_dof_);
    }
    return out;
}

void FingerprintBandObjective::setPositions(const Eigen::VectorXd& positions)
{
    // Inverse coordinate map per image: Gauss-Newton on
    // phi_tilde(x) = target with J_tilde^+ steps. The map is local and
    // well-conditioned at band step sizes; when the iteration fails to
    // reduce the residual the image keeps its largest successful
    // update (the Cartesian fallback: no motion at all on immediate
    // failure), so a pathological target can never tear an image off
    // the band.
    const Eigen::VectorXd x_all = inner_.positions();
    if (x_all.size() == 0 || cart_dof_ <= 0) return;
    const Eigen::Index n_images = x_all.size() / cart_dof_;
    if (positions.size() != n_images * d_feat_) return;
    Eigen::VectorXd x_new = x_all;
    int worst_iterations = 0;
    const int max_newton = 8;
    for (Eigen::Index i = 0; i < n_images; ++i) {
        Eigen::VectorXd x_img = x_all.segment(i * cart_dof_, cart_dof_);
        const Eigen::VectorXd target = positions.segment(i * d_feat_, d_feat_);
        Eigen::VectorXd phi_tilde;
        EigenMatrix J_tilde;
        imageFeaturesWithJacobian(x_img, phi_tilde, J_tilde);
        double residual = (phi_tilde - target).norm();
        const double target_scale = std::max(1.0, target.norm());
        int it = 0;
        for (; it < max_newton; ++it) {
            if (residual <=
                std::sqrt(std::numeric_limits<double>::epsilon()) *
                    target_scale)
                break;
            const EigenMatrix J_pinv = truncatedPseudoInverse(J_tilde);
            const Eigen::VectorXd dx = J_pinv * (target - phi_tilde);
            if (!dx.allFinite()) break;
            const Eigen::VectorXd x_try = x_img + dx;
            Eigen::VectorXd phi_try;
            EigenMatrix J_try;
            imageFeaturesWithJacobian(x_try, phi_try, J_try);
            const double r_try = (phi_try - target).norm();
            if (!(r_try < residual)) break;
            x_img = x_try;
            phi_tilde = phi_try;
            J_tilde = J_try;
            residual = r_try;
        }
        worst_iterations = std::max(worst_iterations, it);
        x_new.segment(i * cart_dof_, cart_dof_) = x_img;
    }
    last_back_transform_iterations_ = worst_iterations;
    inner_.setPositions(x_new);
}

bool FingerprintBandObjective::refresh(bool finite_difference_step)
{
    return inner_.refresh(finite_difference_step);
}

Eigen::Index FingerprintBandObjective::imageDof() const
{
    return d_feat_;
}

}  // namespace detail
}  // namespace neb
}  // namespace gpr
