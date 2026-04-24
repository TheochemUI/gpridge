// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

//
//  SexpatCF.inl
//  gpr_dimer
//
//  Created by Maxim Masterov on 21/01/2021.
//

#ifndef SexpatCF_inl
#define SexpatCF_inl

namespace gpr {

inline void SexpatCF::setMagnSigma2(double value)
{
    magnSigma2 = value;
}

inline void SexpatCF::setLengthScale(double value)
{
    lengthScale.setConstant(value);
}

inline void SexpatCF::setConfInfo(const AtomsConfiguration& value)
{
    conf_info = value;
}

inline void SexpatCF::setParameters(const Eigen::VectorXd& w)
{
    magnSigma2 = std::exp(w(0));
    for (Eigen::Index n = 0; n < lengthScale.size(); ++n)
        *(lengthScale.data() + n) = std::exp(w(n + 1));
}

inline double SexpatCF::getMagnSigma2()
{
    return magnSigma2;
}

inline FieldMatrixd& SexpatCF::getLengthScaleRef()
{
    return lengthScale;
}

inline const FieldMatrixd& SexpatCF::getLengthScaleRef() const
{
    return lengthScale;
}

inline void SexpatCF::clear()
{
    initialized = false;
    magnSigma2 = 0.;
    lengthScale.setConstant(0.);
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

inline PriorBase SexpatCF::getPriorParametersGaussian()
{
    return prior_parameters_gaussian;
}

inline PriorBase SexpatCF::getPriorParametersSqrtt()
{
    return prior_parameters_sqrtt;
}

inline Eigen::VectorXd SexpatCF::combineParameters()
{
    Eigen::VectorXd res(1 + lengthScale.size());

    res(0) = log(magnSigma2);

    for (Eigen::Index n = 0; n < lengthScale.size(); ++n)
        res(n + 1) = log(*(lengthScale.data() + n));

    // NOTE: Only magnSigma2 and lengthScale are packed, matching MATLAB
    // gpcf_sexpat_pak. Prior parameters are not part of the optimization
    // vector.
    return res;
}

} /* namespace gpr */

#endif /* SexpatCF_inl */
