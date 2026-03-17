// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

//
//  ConstantCF.inl
//  gpr_dimer
//
//  Created by Maxim Masterov on 21/01/2021.
//

#ifndef ConstantCF_inl
#define ConstantCF_inl

namespace gpr {

inline void ConstantCF::setConstSigma2(const double _constSigma2)
{
    constSigma2 = _constSigma2;
}

inline void ConstantCF::setParameters(const Eigen::VectorXd& /*w*/)
{
    // No-op: constSigma2 is not optimized by SCG (combineParameters returns
    // empty), so it must not be unpacked from the shared parameter vector w.
    // The MATLAB gpcf_constant_unpak only unpacks when the parameter is in the
    // optimization set; since combineParameters() is empty, it never is.
}

inline double ConstantCF::getConstSigma2()
{
    return constSigma2;
}

inline Eigen::VectorXd ConstantCF::combineParameters()
{
    Eigen::VectorXd res;
    return res;
}

} /* namespace gpr */

#endif /* ConstantCF_inl */
