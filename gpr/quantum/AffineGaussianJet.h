// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gpr::quantum {
// An isotropic Gaussian energy/gradient posterior in an affine coordinate
// chart. Orthogonal gradient components share one covariance factor. The
// tangent block retains energies and derivatives along the span of the training
// coordinates.
class AffineGaussianJet {
public:
    using M = Eigen::MatrixXd;
    using V = Eigen::VectorXd;
    struct Prediction {
        double energy{}, energyVariance{};
        V gradient, gradientVariance;
        M hessian;
    };

private:
    struct Factor {
        V scale;
        Eigen::LLT<M> llt;
        double logDet{};
        void compute(const M& covariance)
        {
            if (!covariance.allFinite() ||
                (covariance.diagonal().array() <= 0).any())
                throw std::invalid_argument(
                    "Positive finite Gaussian covariance diagonal required");
            scale = covariance.diagonal().array().sqrt().inverse();
            const M normalized =
                scale.asDiagonal() * covariance * scale.asDiagonal();
            llt.compute(normalized);
            if (llt.info() != Eigen::Success)
                throw std::runtime_error(
                    "Gaussian jet covariance is not positive definite");
            const M lower = llt.matrixL();
            logDet = 2 * lower.diagonal().array().log().sum() -
                     2 * scale.array().log().sum();
        }
        M solve(const M& rhs) const
        {
            const M scaled = scale.asDiagonal() * rhs;
            const M result = scale.asDiagonal() * llt.solve(scaled);
            if (!result.allFinite())
                throw std::runtime_error("Gaussian jet solve is nonfinite");
            return result;
        }
    };
    Eigen::Index n_{}, d_{}, r_{};
    double length2_{}, variance_{}, nlml_{}, spanError_{};
    V anchor_, alpha_;
    M basis_, normal_, sites_, physicalSites_, beta_;
    double energyNoise_{}, gradientNoise_{};
    Factor tangentFactor_, normalFactor_;
    static void require(bool yes, const char* message)
    {
        if (!yes) throw std::invalid_argument(message);
    }

public:
    AffineGaussianJet(const M& sites, const V& energies, const M& gradients,
                      double length, double variance,
                      double energyNoiseVariance, double gradientNoiseVariance)
        : n_(sites.rows()),
          d_(sites.cols()),
          length2_(length * length),
          variance_(variance)
    {
        require(n_ > 0 && d_ > 0 && energies.size() == n_ &&
                    gradients.rows() == n_ && gradients.cols() == d_ &&
                    sites.allFinite() && energies.allFinite() &&
                    gradients.allFinite(),
                "Matching finite Gaussian jet observations required");
        require(length > 0 && length2_ > 0 && std::isfinite(length2_) &&
                    variance > 0 && std::isfinite(variance) &&
                    energyNoiseVariance >= 0 &&
                    std::isfinite(energyNoiseVariance) &&
                    gradientNoiseVariance >= 0 &&
                    std::isfinite(gradientNoiseVariance),
                "Finite positive kernel scales and nonnegative noise required");
        physicalSites_ = sites;
        energyNoise_ = energyNoiseVariance;
        gradientNoise_ = gradientNoiseVariance;
        anchor_ = sites.row(0).transpose();
        const M centered = sites.rowwise() - anchor_.transpose();
        const Eigen::JacobiSVD<M> svd(centered.transpose(),
                                      Eigen::ComputeThinU);
        require(svd.info() == Eigen::Success,
                "Gaussian training-span decomposition failed");
        const double threshold =
            64 * std::numeric_limits<double>::epsilon() *
            std::min(double(std::max(n_, d_)) * svd.singularValues()[0],
                     length);
        r_ = (svd.singularValues().array() > threshold).count();
        basis_ = svd.matrixU().leftCols(r_);
        normal_ = M::Identity(d_, d_) - basis_ * basis_.transpose();
        sites_ = centered * basis_;
        spanError_ = (centered - sites_ * basis_.transpose()).norm();
        const auto count = n_ * (r_ + 1);
        M tangent = M::Zero(count, count), normal = M::Zero(n_, n_);
        V values(count);
        const M tangentGradients = gradients * basis_;
        for (Eigen::Index i = 0; i < n_; ++i) {
            values[i * (r_ + 1)] = energies[i];
            // No tangent span: sites_ has no columns and no storage.
            if (r_ > 0)
                values.segment(i * (r_ + 1) + 1, r_) =
                    tangentGradients.row(i).transpose();
            for (Eigen::Index j = 0; j < n_; ++j) {
                const double tangentDistance2 =
                    r_ == 0 ? 0.0
                            : (sites_.row(i) - sites_.row(j)).squaredNorm();
                const double k =
                    variance_ * std::exp(-tangentDistance2 / (2 * length2_));
                normal(i, j) = k / length2_;
                tangent(i * (r_ + 1), j * (r_ + 1)) = k;
                if (r_ == 0) continue;
                const V delta = (sites_.row(i) - sites_.row(j)).transpose();
                tangent.block(i * (r_ + 1), j * (r_ + 1) + 1, 1, r_) =
                    k * delta.transpose() / length2_;
                tangent.block(i * (r_ + 1) + 1, j * (r_ + 1), r_, 1) =
                    -k * delta / length2_;
                tangent.block(i * (r_ + 1) + 1, j * (r_ + 1) + 1, r_, r_) =
                    k * (M::Identity(r_, r_) / length2_ -
                         delta * delta.transpose() / (length2_ * length2_));
            }
            tangent(i * (r_ + 1), i * (r_ + 1)) += energyNoiseVariance;
            tangent.diagonal().segment(i * (r_ + 1) + 1, r_).array() +=
                gradientNoiseVariance;
            normal(i, i) += gradientNoiseVariance;
        }
        tangentFactor_.compute(tangent);
        normalFactor_.compute(normal);
        alpha_ = tangentFactor_.solve(values);
        const M residualGradients = gradients * normal_;
        beta_ = normalFactor_.solve(residualGradients);
        beta_ = beta_ * normal_;
        nlml_ = .5 * (values.dot(alpha_) +
                      (residualGradients.array() * beta_.array()).sum() +
                      tangentFactor_.logDet + (d_ - r_) * normalFactor_.logDet +
                      n_ * (d_ + 1) * std::log(2 * std::acos(-1.)));
        require(std::isfinite(nlml_), "Gaussian jet likelihood is nonfinite");
    }
    Eigen::Index dimension() const
    {
        return d_;
    }
    Eigen::Index spanDimension() const
    {
        return r_;
    }
    Eigen::Index tangentFactorDimension() const
    {
        return n_ * (r_ + 1);
    }
    Eigen::Index normalFactorDimension() const
    {
        return n_;
    }
    double spanReconstructionError() const
    {
        return spanError_;
    }
    double negativeLogLikelihood() const
    {
        return nlml_;
    }

    Prediction predict(const V& coordinate, bool uncertainty = true) const
    {
        require(coordinate.size() == d_ && coordinate.allFinite(),
                "Finite matching Gaussian query required");
        const V displacement = coordinate - anchor_,
                r = basis_.transpose() * displacement,
                z = normal_ * displacement;
        V gradient = V::Zero(r_), h = V::Zero(d_),
          cross = V::Zero(n_ * (r_ + 1)), kernels(n_);
        M hessian = M::Zero(r_, r_), hDerivative = M::Zero(r_, d_),
          hContraction = M::Zero(r_, r_);
        M crossDerivative = M::Zero(r_, cross.size()), kernelDerivative(n_, d_);
        double mean = 0;
        for (Eigen::Index i = 0; i < n_; ++i) {
            // sites_ has no storage when the training span is empty.
            const V delta = r_ == 0 ? V() : V(r - sites_.row(i).transpose());
            const double k =
                variance_ * std::exp(-delta.squaredNorm() / (2 * length2_));
            kernels[i] = k;
            const V b = r_ == 0 ? V() : V(alpha_.segment(i * (r_ + 1) + 1, r_));
            const double value = alpha_[i * (r_ + 1)] + delta.dot(b) / length2_;
            const M second = delta * delta.transpose() / (length2_ * length2_) -
                             M::Identity(r_, r_) / length2_;
            mean += k * value;
            gradient += k * (b - delta * value) / length2_;
            hessian += k * (second * value -
                            (delta * b.transpose() + b * delta.transpose()) /
                                (length2_ * length2_));
            h += k * beta_.row(i).transpose() / length2_;
            hDerivative -= k * delta * beta_.row(i) / (length2_ * length2_);
            hContraction += k * second * beta_.row(i).dot(z) / length2_;
            cross[i * (r_ + 1)] = k;
            if (r_ > 0) {
                cross.segment(i * (r_ + 1) + 1, r_) = k * delta / length2_;
                crossDerivative.col(i * (r_ + 1)) = -k * delta / length2_;
                crossDerivative.block(0, i * (r_ + 1) + 1, r_, r_) =
                    -k * second;
            }
            kernelDerivative.row(i) =
                -k * (r_ == 0 ? z : V(basis_ * delta + z)).transpose() /
                length2_;
        }
        const double value = mean + z.dot(h),
                     attenuation = std::exp(-z.squaredNorm() / (2 * length2_));
        const V fullGradient = basis_ * (gradient + hDerivative * z) + h,
                logGradient = -z / length2_;
        const M fullHessian =
            basis_ * (hessian + hContraction) * basis_.transpose() +
            basis_ * hDerivative + hDerivative.transpose() * basis_.transpose();
        Prediction result;
        result.energy = attenuation * value;
        result.gradient = attenuation * (fullGradient + value * logGradient);
        result.hessian = attenuation *
                         (fullHessian + logGradient * fullGradient.transpose() +
                          fullGradient * logGradient.transpose() +
                          value * (logGradient * logGradient.transpose() -
                                   normal_ / length2_));
        Eigen::Index owner = -1;
        if (uncertainty)
            for (Eigen::Index i = 0; i < n_; ++i)
                if ((coordinate.array() ==
                     physicalSites_.row(i).transpose().array())
                        .all()) {
                    owner = i;
                    break;
                }
        if (uncertainty && owner >= 0 && energyNoise_ <= variance_ &&
            gradientNoise_ <= variance_ / length2_) {
            // Conditioning an owned observation gives D-D(K+D)^-1D. This
            // keeps exact noiseless constraints and avoids subtracting two
            // prior-scale covariances to resolve an observation-scale result.
            const auto offset = owner * (r_ + 1);
            M selection = M::Zero(n_ * (r_ + 1), r_ + 1);
            selection.block(offset, 0, r_ + 1, r_ + 1).setIdentity();
            const M response = tangentFactor_.solve(selection);
            V normalSelection = V::Zero(n_);
            normalSelection[owner] = 1.;
            const M normalResponse = normalFactor_.solve(normalSelection);
            result.energyVariance =
                energyNoise_ * (1 - energyNoise_ * response(offset, 0));
            result.gradientVariance.resize(d_);
            for (Eigen::Index j = 0; j < d_; ++j) {
                // No tangent span: basis_ has no columns and no storage, so
                // row(j) at j > 0 would offset a null pointer.
                double tangent = 0;
                if (r_ > 0) {
                    const M inverseGradients =
                        response.block(offset + 1, 1, r_, r_);
                    tangent = basis_.row(j).dot(
                        (inverseGradients * basis_.row(j).transpose()).eval());
                }
                const double inverse =
                    tangent + normal_(j, j) * normalResponse(owner, 0);
                result.gradientVariance[j] =
                    gradientNoise_ * (1 - gradientNoise_ * inverse);
            }
        } else if (uncertainty) {
            const V normalSolved = normalFactor_.solve(kernels);
            const double normalQuadratic = kernels.dot(normalSolved),
                         l4 = length2_ * length2_;
            const V tangentSolved = tangentFactor_.solve(cross);
            result.energyVariance =
                variance_ - attenuation * attenuation *
                                (cross.dot(tangentSolved) +
                                 z.squaredNorm() * normalQuadratic / l4);
            const M fullCross = attenuation * (basis_ * crossDerivative +
                                               logGradient * cross.transpose());
            const M tangentResponse =
                tangentFactor_.solve(fullCross.transpose());
            const M normalResponse = normalFactor_.solve(kernelDerivative);
            result.gradientVariance.resize(d_);
            for (Eigen::Index j = 0; j < d_; ++j) {
                const double reduction =
                    normal_(j, j) * normalQuadratic +
                    2 * z[j] * kernels.dot(normalResponse.col(j)) +
                    z.squaredNorm() *
                        kernelDerivative.col(j).dot(normalResponse.col(j));
                result.gradientVariance[j] =
                    variance_ / length2_ -
                    fullCross.row(j).dot(tangentResponse.col(j)) -
                    attenuation * attenuation * reduction / l4;
            }
        }
        require(std::isfinite(result.energy) && result.gradient.allFinite() &&
                    result.hessian.allFinite(),
                "Gaussian jet prediction is nonfinite");
        require(!uncertainty || (std::isfinite(result.energyVariance) &&
                                 result.gradientVariance.allFinite()),
                "Gaussian jet covariance is nonfinite");
        return result;
    }
};
}  // namespace gpr::quantum
