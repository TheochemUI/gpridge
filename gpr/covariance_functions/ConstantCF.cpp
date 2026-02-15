// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "ConstantCF.h"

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
    FieldMatrixd temp;

    if (x2.size() == 0) x2 = x;
}

void ConstantCF::calculateGradOfCovMatrixWithDerivatives(
    const Coord &x, Coord &x2, FieldMatrixIdx &dims,
    std::vector<FieldMatrixd> &DKff)
{
    FieldMatrixd temp;
}

void ConstantCF::calculateGradOfCovMatrixWithDerivatives2(
    const Coord &x, Coord &x2, FieldMatrixIdx &dims1, FieldMatrixIdx &dims2,
    std::vector<FieldMatrixd> &DKff)
{
    // This function does nothing!
    // See the MATLAB code, which has unsattisfied if-condition
}

void ConstantCF::ginput2(const Coord &x, Coord &x2, FieldMatrixIdx &dims,
                         std::vector<FieldMatrixd> &DKff)
{
    FieldMatrixd temp;

    DKff.resize(dims.size());
    temp.resize(x.rows(), x2.rows());

    for (Eigen::Index i = 0; i < temp.size(); ++i)
        *(temp.data() + i) = 0.;

    for (Eigen::Index i = 0; i < dims.size(); ++i) {
        DKff[i].resize(temp.rows(), temp.cols());
        DKff[i] = temp;
    }
}

void ConstantCF::ginput3(const Coord &x, Coord &x2, FieldMatrixIdx &dims1,
                         FieldMatrixIdx &dims2, std::vector<FieldMatrixd> &DKff)
{
    FieldMatrixd temp;

    DKff.resize(dims1.size() * dims2.size());
    temp.resize(x.rows(), x2.rows());

    for (Eigen::Index i = 0; i < temp.size(); ++i)
        *(temp.data() + i) = 0.;

    for (Eigen::Index i = 0; i < (dims1.size() * dims2.size()); ++i) {
        DKff[i].resize(temp.rows(), temp.cols());
        DKff[i] = temp;
    }
}

void ConstantCF::ginput4(const Coord &x, Coord &x2, FieldMatrixIdx &dims,
                         std::vector<FieldMatrixd> &DKff)
{
    FieldMatrixd temp;

    DKff.resize(dims.size());
    temp.resize(x.rows(), x2.rows());

    for (Eigen::Index i = 0; i < temp.size(); ++i)
        *(temp.data() + i) = 0.;

    for (Eigen::Index i = 0; i < dims.size(); ++i) {
        DKff[i].resize(temp.rows(), temp.cols());
        DKff[i] = temp;
    }
}

void ConstantCF::calculateCovarianceMatrix(const Coord &x, Coord &x2,
                                           FieldMatrixd &C)
{
    FieldMatrixd temp;
    temp.resize(x.rows(), x2.rows());
    C.resize(x.rows(), x2.rows());

    for (Eigen::Index i = 0; i < temp.size(); ++i)
        *(temp.data() + i) = this->constSigma2;

    C = temp;
}

} /* namespace gpr */
