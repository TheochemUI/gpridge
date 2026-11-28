// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

//
//  SexpatCF.inl
//  gpr_dimer
//
//  Created by Maxim Masterov on 21/01/2021.
//

#ifndef SexpatCF_inl
#define SexpatCF_inl

#include "../numerics/PortableMath.h"

namespace gpr {

inline void SexpatCF::setMagnSigma2(double value)
{
    magnSigma2 = value;
}

inline void SexpatCF::setLengthScale(double value)
{
    auto& lengths = getLengthScaleRef();
    // An empty matrix is one scalar length. The prior checks use that
    // count, and nothing is resized until every check has passed.
    const bool grow = lengths.size() == 0;
    const Eigen::Index prospective = grow ? Eigen::Index{1} : lengths.size();
    // A configured length prior is only defined for a finite positive
    // length. Storing any other value makes the value, the gradient and
    // the curvature disagree, so the setter refuses it.
    if (!(value > 0.0) || !std::isfinite(value)) {
        bool required = use_pc_lengthscale_prior_;
        if (!required && usesClassicJointEnergyForcePrior(model_profile_) &&
            prior_parameters_gaussian.getS2() > 0.0)
            required = true;
        if (!required && use_hierarchical_prior_) {
            for (Eigen::Index i = 0; i < prospective && !required; ++i) {
                if (!(hierarchicalPriorVariance(i + 1) > 0.0)) continue;
                required = usesClassicJointEnergyForcePrior(model_profile_)
                               ? hierarchicalAnchored(i)
                               : true;
            }
        }
        if (required)
            throw std::domain_error(
                "length-scale prior requires a finite, positive length "
                "scale");
    }
    // Growing 0 -> 1 while a hierarchical prior is sized for zero lengths
    // would make the packed mu one entry short. Extend it only for a
    // positive finite length; any other value is refused first.
    const bool extend_hierarchical_mu =
        grow && use_hierarchical_prior_ && hierarchical_mu_log_.size() == 1;
    if (grow && use_hierarchical_prior_) {
        if (extend_hierarchical_mu) {
            if (!(value > 0.0) || !std::isfinite(value))
                throw std::domain_error(
                    "length-scale prior requires a finite, positive length "
                    "scale");
        } else if (hierarchical_mu_log_.size() != 1 + prospective) {
            throw std::invalid_argument(
                "hierarchical prior mu length must be 1 + the active length "
                "scale count");
        }
    }
    Eigen::VectorXd grown_mu;
    if (extend_hierarchical_mu) {
        grown_mu = hierarchical_mu_log_;
        grown_mu.conservativeResize(1 + prospective);
        grown_mu(prospective) = numerics::log(value);
    }
    if (grow) lengths.resize(1, 1);
    if (extend_hierarchical_mu) hierarchical_mu_log_ = std::move(grown_mu);
    lengths.setConstant(value);
    clearDistanceCache();
}

inline void SexpatCF::setFarFieldRadius(double radius)
{
    dist_calculator_.setFarFieldRadius(radius);
    far_field_radius_ = dist_calculator_.farFieldRadius();
}

inline void SexpatCF::setConfInfo(const AtomsConfiguration& value)
{
    clearGeodesicHeatKernel();
    conf_info = value;
}

inline void SexpatCF::setParameters(const Eigen::VectorXd& w)
{
    auto& lengths = getLengthScaleRef();
    magnSigma2 = numerics::exp(w(0));
    for (Eigen::Index n = 0; n < lengths.size(); ++n)
        *(lengths.data() + n) = numerics::exp(w(n + 1));
    clearDistanceCache();
}

inline double SexpatCF::getMagnSigma2()
{
    return magnSigma2;
}

inline FieldMatrixd& SexpatCF::getLengthScaleRef()
{
    return usesManifoldChart() ? chart_length_scale_ : lengthScale;
}

inline const FieldMatrixd& SexpatCF::getLengthScaleRef() const
{
    return usesManifoldChart() ? chart_length_scale_ : lengthScale;
}

inline void SexpatCF::clear()
{
    clearGeodesicHeatKernel();
    initialized = false;
    magnSigma2 = 0.;
    lengthScale.setConstant(0.);
    chart_length_scale_.setConstant(0.);
    conf_info.clearDistribution();
}

inline void SexpatCF::setPriorParametersGaussian(const PriorBase& prior)
{
    prior_parameters_gaussian.setParameters(prior);
}

inline void SexpatCF::setPriorParametersSqrtt(const PriorBase& prior)
{
    prior_parameters_sqrtt.setParameters(prior);
}

inline void SexpatCF::setPriorParametersLogNormal(const PriorBase& prior)
{
    prior_parameters_lognormal.setParameters(prior);
}

inline PriorBase SexpatCF::getPriorParametersGaussian()
{
    return prior_parameters_gaussian;
}

inline PriorBase SexpatCF::getPriorParametersSqrtt()
{
    return prior_parameters_sqrtt;
}

inline PriorBase SexpatCF::getPriorParametersLogNormal()
{
    return prior_parameters_lognormal;
}

inline void SexpatCF::setUseLogNormalMagnPrior(bool enabled) noexcept
{
    use_lognormal_magn_prior_ = enabled;
}

inline bool SexpatCF::useLogNormalMagnPrior() const noexcept
{
    return use_lognormal_magn_prior_;
}

inline void SexpatCF::setModelProfile(GPModelProfile profile)
{
    model_profile_ = profile;
    if (usesClassicJointEnergyForcePrior(profile)) {
        clearHierarchicalPrior();
        // Chart and heat components have independent configuration; choosing
        // a profile preserves independently configured PC and covariance
        // components.
    }
}

inline void SexpatCF::setHierarchicalPrior(const Eigen::VectorXd& mu_log,
                                           double s2_log)
{
    // Empty disables the prior. Any other length is checked against the
    // length scales already configured, the same way a PC rate vector is.
    // A later change in that count is reported by the value, gradient and
    // curvature rather than stored as a second, silent shape.
    if (mu_log.size() > 0 &&
        mu_log.size() != 1 + getLengthScaleRef().size())
        throw std::invalid_argument(
            "hierarchical prior mu length must be 1 + the active length "
            "scale count");
    for (Eigen::Index i = 0; i < mu_log.size(); ++i) {
        if (!std::isfinite(mu_log(i)))
            throw std::invalid_argument(
                "hierarchical prior mu must be finite");
    }
    hierarchical_mu_log_ = mu_log;
    hierarchical_s2_log_ = s2_log;
    hierarchical_s2_log_per_.resize(0);
    use_hierarchical_prior_ = (mu_log.size() > 0 && s2_log > 0.0);
}

inline void SexpatCF::setHierarchicalPrior(const Eigen::VectorXd& mu_log,
                                           double s2_log,
                                           const Eigen::VectorXd& s2_log_per)
{
    setHierarchicalPrior(mu_log, s2_log);
    hierarchical_s2_log_per_ =
        s2_log_per.size() == mu_log.size() ? s2_log_per : Eigen::VectorXd();
    // A prior with no shared width still applies to the parameters that
    // carry their own.
    use_hierarchical_prior_ =
        mu_log.size() > 0 &&
        (s2_log > 0.0 || (hierarchical_s2_log_per_.array() > 0.0).any());
}

inline void SexpatCF::clearHierarchicalPrior()
{
    use_hierarchical_prior_ = false;
    hierarchical_mu_log_.resize(0);
    hierarchical_s2_log_ = 0.0;
    hierarchical_s2_log_per_.resize(0);
    hierarchical_anchor_.clear();
}

inline void SexpatCF::setPcLengthScalePrior(const Eigen::VectorXd& lambda)
{
    if (lambda.size() == 0) {
        clearPcLengthScalePrior();
        return;
    }
    if (lambda.size() != getLengthScaleRef().size())
        throw std::invalid_argument(
            "PC length-scale prior rate count must match the active length "
            "scales");
    for (Eigen::Index i = 0; i < lambda.size(); ++i) {
        if (!std::isfinite(lambda(i)) || lambda(i) <= 0.0)
            throw std::invalid_argument(
                "PC length-scale prior rates must be finite and "
                "strictly positive");
    }
    pc_lambda_ = lambda;
    use_pc_lengthscale_prior_ = true;
}

inline void SexpatCF::clearPcLengthScalePrior()
{
    use_pc_lengthscale_prior_ = false;
    pc_lambda_.resize(0);
}

inline Eigen::VectorXd SexpatCF::combineParameters()
{
    const auto& lengths = getLengthScaleRef();
    Eigen::VectorXd res(1 + lengths.size());

    res(0) = numerics::log(magnSigma2);

    for (Eigen::Index n = 0; n < lengths.size(); ++n)
        res(n + 1) = numerics::log(*(lengths.data() + n));

    // NOTE: Only magnSigma2 and lengths are packed, matching MATLAB
    // gpcf_sexpat_pak. Prior parameters are not part of the optimization
    // vector.
    return res;
}

} /* namespace gpr */

#endif /* SexpatCF_inl */
