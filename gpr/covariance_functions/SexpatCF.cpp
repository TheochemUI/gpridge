// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * SexpAt.cpp
 *
 *  Created on: 8 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "SexpatCF.h"

#include <cfloat>

#include "../../managers/io/ErrorManager.h"
#include "../auxiliary/Distance.h"
#include "../auxiliary/Gradient.h"
#include "../prior/PriorGaussian.h"
#include "../prior/PriorSqrtt.h"

namespace gpr {

SexpatCF::SexpatCF()
{
    clear();
}

SexpatCF::~SexpatCF()
{
    clear();
}

double SexpatCF::calculateLogPrior()
{
    PriorGaussian prior_gaussian;
    PriorSqrtt prior_sqrtt;
    double sum_length_scale = 0.;
    FieldMatrixd magnSigma2_loc;
    double lp = 0.;

    prior_gaussian.setParameters(prior_parameters_gaussian);
    prior_sqrtt.setParameters(prior_parameters_sqrtt);

    // NOTE: magnSigma2 is scalar; wrapped in 1x1 Field for the prior API
    magnSigma2_loc.resize(1, 1);
    magnSigma2_loc(0, 0) = magnSigma2;

    for (Eigen::Index n = 0; n < lengthScale.size(); ++n) {
        sum_length_scale += log(*(lengthScale.data() + n));
    }

    lp += prior_sqrtt.calculateLogPrior(magnSigma2_loc) + log(magnSigma2);

    lp += prior_gaussian.calculateLogPrior(lengthScale) + sum_length_scale;

    return lp;
}

FieldMatrixd SexpatCF::calculateLogPriorGradient()
{
    FieldMatrixd lpg;
    PriorGaussian prior_gaussian;
    PriorSqrtt prior_sqrtt;
    FieldMatrixd lpgs;
    FieldMatrixd magnSigma2_loc;
    Eigen::Index num_length_scales = lengthScale.size();

    prior_gaussian.setParameters(prior_parameters_gaussian);
    prior_sqrtt.setParameters(prior_parameters_sqrtt);

    // NOTE: magnSigma2 is scalar; wrapped in 1x1 Field for the prior API
    lpg.resize(1, 1 + num_length_scales);
    magnSigma2_loc.resize(1, 1);
    magnSigma2_loc(0, 0) = magnSigma2;

    // NOTE: lpgs has exactly 1 element here because magnSigma2_loc is scalar.
    // PriorBase::calculateLogPriorGradient returns a matrix matching input
    // size.
    lpgs = prior_sqrtt.calculateLogPriorGradient(magnSigma2_loc);
    lpg(0, 0) = *(lpgs.data()) * magnSigma2 + 1.;

    // NOTE: lpgs has exactly num_length_scales elements here (one per
    // pairtype).
    lpgs = prior_gaussian.calculateLogPriorGradient(lengthScale);
    for (Eigen::Index n = 0; n < lengthScale.size(); ++n) {
        lpg(0, 1 + n) = *(lpgs.data() + n) * *(lengthScale.data() + n) + 1.;
        //    lpg(0, 2) = lpgs[num_length_scales+1];
    }

    return lpg;
}

void SexpatCF::calculateCovarianceMatrix(const Coord& x1, Coord& x2,
                                         FieldMatrixd& C)
{
    // Based on equation (2.3)
    if (x2.size() == 0) x2 = x1;

    aux::Distance dist_calculator;
    FieldMatrixd dist_field;

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist_field);

    C.resize(dist_field.rows(), dist_field.cols());

    for (Eigen::Index n = 0; n < C.size(); ++n) {
        // dist_field^2 because dist_at returns sqrt(dist)
        *(C.data() + n) = magnSigma2 * exp(-*(dist_field.data() + n) *
                                           *(dist_field.data() + n) * 0.5);
        truncateValue(*(C.data() + n));
    }
}

void SexpatCF::calculateTrainingCovarianceMatrix(const Coord& x,
                                                 FieldMatrixd& C)
{
    //    [n, m] =size(x);
    //    C = ones(n, 1).*gpcf.magnSigma2;
    //    C(C<eps)=0;

    // PERF: Allocates on each call. If called in a tight loop, the caller
    // should pre-allocate C and pass it in sized, or reuse a buffer.
    C.resize(x.rows(), 1);
    for (Eigen::Index n = 0; n < C.size(); ++n) {
        *(C.data() + n) = magnSigma2;
        truncateValue(*(C.data() + n));
    }
}

void SexpatCF::truncateValue(double& value)
{
    if (fabs(value) <= DBL_EPSILON) value = 0.;
}

void SexpatCF::calculateGradOfCovMatrix(const Coord& x1, Coord& x2,
                                        std::vector<FieldMatrixd>& DKff)
{
    aux::Distance dist_calculator;
    io::ErrorManager err;
    FieldMatrixd dist;
    std::vector<FieldMatrixd> dist_pt;
    FieldMatrixd K, DK_l;
    std::vector<Index_t> i1;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    // Evaluate: DKff{1} = d Kff / d magnSigma2
    //           DKff{2} = d Kff / d lengthScale
    // NOTE! Here we have already taken into account that the parameters
    // are transformed through log() and thus dK/dlog(p) = p * dK/dp
    // evaluate the gradient for training covariance
    if (x1.cols() != x2.cols()) {
        err << "gpcf_sexp -> _ghyper: The number of columns in x and x2 has to "
               "be the same.\n";
    }

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);

    // We need squared distance here
    for (Eigen::Index n = 0; n < dist.size(); ++n)
        *(dist.data() + n) *= *(dist.data() + n);

    K.resize(dist.rows(), dist.cols());

    for (Eigen::Index n = 0; n < K.size(); ++n) {
        *(K.data() + n) = magnSigma2 * exp(-0.5 * *(dist.data() + n));
        truncateValue(*(K.data() + n));
    }
    DKff.push_back(K);

    if (lengthScale.size() == 1) {
        // In the case of an isotropic sexp
        DK_l.resize(dist.rows(), dist.cols());
        for (Eigen::Index n = 0; n < DK_l.size(); ++n)
            *(DK_l.data() + n) = -magnSigma2 * exp(-0.5 * *(dist.data() + n)) *
                                 *(dist.data() + n);
        DKff.push_back(DK_l);
    } else {
        dist_calculator.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

        DK_l.resize(dist.rows(), dist.cols());
        for (Index_t m = 0; m < conf_info.n_pt; ++m) {
            for (Eigen::Index n = 0; n < DK_l.size(); ++n) {
                *(DK_l.data() + n) = -magnSigma2 *
                                     exp(-0.5 * *(dist.data() + n)) *
                                     *(dist_pt[m].data() + n);
            }
            DKff.push_back(DK_l);
        }
    }
}

void SexpatCF::calculateGradOfCovMatrixWithDerivatives(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
    std::vector<FieldMatrixd>& DKff)
{
    std::vector<FieldMatrixd> Cdm;
    aux::Distance dist_calculator;
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    std::vector<FieldMatrixd> dist_pt;
    std::vector<FieldMatrixd> DK_pt;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    FieldMatrixd DK;
    uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D1_pt;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    ginput4(x1, x2, dims, Cdm);

    for (Index_t n = 0; n < Cdm.size(); ++n)
        DKff.push_back(Cdm[n]);

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);
    dist_calculator.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // Note, `dist` and `D1` have the same size
    DK.resize(dist.rows(), dist.cols());

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        for (Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
            for (Eigen::Index m = 0; m < DK.size(); ++m) {
                double expdist =
                    exp(-0.5 * *(dist.data() + m) * *(dist.data() + m));
                *(DK.data() + m) = -magnSigma2 * expdist *
                                       *(derivatives_pt.D1[pt].data() + m) +
                                   0.5 * magnSigma2 * expdist *
                                       *(derivatives.D1[n].data() + m) *
                                       *(dist_pt[pt].data() + m);
            }
            DK_pt.push_back(DK);
        }
    }

    for (Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
        DKff.push_back(DK_pt[pt]);
    }
}

void SexpatCF::calculateGradOfCovMatrixWithDerivatives2(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims1, FieldMatrixIdx& dims2,
    std::vector<FieldMatrixd>& DKff)
{
    std::vector<FieldMatrixd> Cdm;
    aux::Distance dist_calculator;
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    std::vector<FieldMatrixd> dist_pt;
    std::vector<FieldMatrixd> DK_pt;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    std::vector<FieldMatrixd> DKdd;
    FieldMatrixd DK;
    uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D1_pt |
        OptionsForGradCalculation::D2_pt | OptionsForGradCalculation::D12_pt;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    if (dims1(0, 0) == dims2(0, 0))
        ginput2(x1, x2, dims1, DKdd);
    else
        ginput3(x1, x2, dims1, dims2, DKdd);

    DKff.push_back(DKdd[0]);

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);
    dist_calculator.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesDiffDim(
        x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
        Directions::x, derivatives, derivatives_pt);

    DK.resize(dist.rows(), dist.cols());
    for (Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
        for (Eigen::Index n = 0; n < dims1.size(); ++n) {
            for (Eigen::Index m = 0; m < dist.size(); ++m) {
                double expdist =
                    exp(-0.5 * *(dist.data() + m) * *(dist.data() + m));
                *(DK.data() + m) = -magnSigma2 * expdist *
                                       *(derivatives_pt.D12[pt].data() + m) -
                                   0.25 * magnSigma2 * expdist *
                                       *(derivatives.D1[n].data() + m) *
                                       *(derivatives.D2[n].data() + m) *
                                       *(dist_pt[pt].data() + m);
                *(DK.data() + m) += 0.5 * magnSigma2 * expdist *
                                    (*(derivatives.D1[n].data() + m) *
                                         *(derivatives_pt.D2[pt].data() + m) +
                                     *(derivatives.D2[n].data() + m) *
                                         *(derivatives_pt.D1[pt].data() + m) +
                                     *(dist_pt[pt].data() + m) *
                                         *(derivatives.D12[n].data() + m));
            }
        }
        DKff.push_back(DK);
    }
}

void SexpatCF::ginput2(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                       std::vector<FieldMatrixd>& DKff)
{
    aux::Distance dist_calculator;
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    FieldMatrixd DK;
    FieldMatrixd DK2;
    uint8_t calc_options = OptionsForGradCalculation::D1 |
                           OptionsForGradCalculation::D2 |
                           OptionsForGradCalculation::D12;

    DKff.clear();

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // Note, `dist` and `D1` have the same size
    DK.resize(dist.rows(), dist.cols());
    DK2.resize(dist.rows(), dist.cols());

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        for (Eigen::Index m = 0; m < dist.size(); ++m) {
            double expdist =
                exp(-0.5 * *(dist.data() + m) * *(dist.data() + m));
            *(DK.data() + m) =
                -0.5 * magnSigma2 * expdist * *(derivatives.D12[n].data() + m);
            *(DK2.data() + m) = 0.25 * magnSigma2 * expdist *
                                *(derivatives.D1[n].data() + m) *
                                *(derivatives.D2[n].data() + m);
            *(DK.data() + m) += *(DK2.data() + m);
        }

        DKff.push_back(DK);
    }
}

void SexpatCF::ginput3(const Coord& x1, Coord& x2, FieldMatrixIdx& dims1,
                       FieldMatrixIdx& dims2, std::vector<FieldMatrixd>& DKff)
{
    aux::Distance dist_calculator;
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;  // dummy object
    FieldMatrixd DK;
    FieldMatrixd DK2;
    uint8_t calc_options = OptionsForGradCalculation::D1 |
                           OptionsForGradCalculation::D2 |
                           OptionsForGradCalculation::D12;

    DKff.clear();

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesDiffDim(
        x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
        Directions::y, derivatives, derivatives_pt);

    // Note, `dist` and `D1` have the same size
    DK.resize(dist.rows(), dist.cols());
    DK2.resize(dist.rows(), dist.cols());

    Index_t n = 0;
    for (Eigen::Index i = 0; i < dims1.size(); ++i) {
        for (Eigen::Index j = 0; j < dims2.size(); ++j) {
            for (Eigen::Index m = 0; m < dist.size(); ++m) {
                double expdist =
                    exp(-0.5 * *(dist.data() + m) * *(dist.data() + m));
                *(DK.data() + m) = -0.5 * magnSigma2 * expdist *
                                   *(derivatives.D12[n].data() + m);
                *(DK2.data() + m) = 0.25 * magnSigma2 * expdist *
                                    *(derivatives.D1[n].data() + m) *
                                    *(derivatives.D2[n].data() + m);
                *(DK.data() + m) += *(DK2.data() + m);
            }

            DKff.push_back(DK);
            ++n;
        }
    }
}

void SexpatCF::ginput4(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                       std::vector<FieldMatrixd>& DKff)
{
    aux::Distance dist_calculator;
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    FieldMatrixd DK;
    uint8_t calc_options = OptionsForGradCalculation::D1;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);

    // We need squared distance here
    for (Eigen::Index n = 0; n < dist.size(); ++n)
        *(dist.data() + n) *= *(dist.data() + n);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // Note, `dist` and `D1` have the same size
    DK.resize(dist.rows(), dist.cols());

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        for (Eigen::Index m = 0; m < dist.size(); ++m) {
            *(DK.data() + m) = -0.5 * magnSigma2 *
                               exp(-0.5 * *(dist.data() + m)) *
                               *(derivatives.D1[n].data() + m);
        }

        DKff.push_back(DK);
    }
}

} /* namespace gpr */
