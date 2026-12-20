// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ConstantCF.h"

#include <cmath>
#include <stdexcept>

namespace gpr {

ConstantCF::ConstantCF()
{
    constSigma2 = 0.;
}

double ConstantCF::calculateLogPrior()
{
    return 0;
}

FieldMatrixd ConstantCF::calculateLogPriorGradient()
{
    return FieldMatrixd();
}

void ConstantCF::calculateGradOfCovMatrix(const Coord &x, Coord &x2,
                                          std::vector<FieldMatrixd> &DKff)
{
    if (x2.size() == 0) x2 = x;
    DKff.clear();
    (void)x;
}

void ConstantCF::calculateGradOfCovMatrixWithDerivatives(
    const Coord & /*x*/, Coord & /*x2*/, FieldMatrixIdx & /*dims*/,
    std::vector<FieldMatrixd> &DKff)
{
    DKff.clear();
}

void ConstantCF::calculateGradOfCovMatrixWithDerivatives2(
    const Coord & /*x*/, Coord & /*x2*/, FieldMatrixIdx & /*dims1*/,
    FieldMatrixIdx & /*dims2*/, std::vector<FieldMatrixd> &DKff)
{
    DKff.clear();
}

void ConstantCF::ginput2(const Coord &x, Coord &x2, FieldMatrixIdx &dims,
                         std::vector<FieldMatrixd> &DKff)
{
    if (x2.size() == 0) x2 = x;
    DKff.resize(dims.size());
    for (Eigen::Index i = 0; i < dims.size(); ++i) {
        DKff[i].resize(x.rows(), x2.rows());
        DKff[i].setZero();
    }
}

void ConstantCF::ginput3(const Coord &x, Coord &x2, FieldMatrixIdx &dims1,
                         FieldMatrixIdx &dims2, std::vector<FieldMatrixd> &DKff)
{
    if (x2.size() == 0) x2 = x;
    DKff.resize(dims1.size() * dims2.size());
    for (Eigen::Index i = 0; i < (dims1.size() * dims2.size()); ++i) {
        DKff[i].resize(x.rows(), x2.rows());
        DKff[i].setZero();
    }
}

void ConstantCF::ginput4(const Coord &x, Coord &x2, FieldMatrixIdx &dims,
                         std::vector<FieldMatrixd> &DKff)
{
    if (x2.size() == 0) x2 = x;
    DKff.resize(dims.size());
    for (Eigen::Index i = 0; i < dims.size(); ++i) {
        DKff[i].resize(x.rows(), x2.rows());
        DKff[i].setZero();
    }
}

void ConstantCF::calculateCovarianceMatrix(const Coord &x, Coord &x2,
                                           FieldMatrixd &C)
{
    if (x2.size() == 0) x2 = x;
    if (!(constSigma2 >= 0.0) || !std::isfinite(constSigma2))
        throw std::invalid_argument(
            "constant covariance magnitude must be finite and non-negative");
    C.resize(x.rows(), x2.rows());
    C.setConstant(this->constSigma2);
}

} /* namespace gpr */
