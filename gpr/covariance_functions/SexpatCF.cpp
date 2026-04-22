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
#ifdef USE_HIGHWAY
#include "SexpatCFHwy.h"
#endif

#include <cfloat>

#include "../../managers/io/ErrorManager.h"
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

    FieldMatrixd dist_field;

    // Fused path: get squared distances directly, skip sqrt + square roundtrip
    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist_field);

    // dist_field contains squared distances; apply exp(-0.5 * d_sq)
    C.resize(dist_field.rows(), dist_field.cols());
#ifdef USE_HIGHWAY
    if (dist_field.size() >= 8) {
        gpr::hwy_kernels::se_kernel_exp_truncate_sq(
            dist_field.data(), C.data(), magnSigma2, DBL_EPSILON,
            dist_field.size());
    } else {
#endif
    C = (magnSigma2 * (-0.5 * dist_field.array()).exp()).matrix();
    C = (C.array().abs() > DBL_EPSILON).select(C, 0.0);
#ifdef USE_HIGHWAY
    }
#endif
}

void SexpatCF::calculateTrainingCovarianceMatrix(const Coord& x,
                                                 FieldMatrixd& C)
{
    C.resize(x.rows(), 1);
    if (fabs(magnSigma2) <= DBL_EPSILON)
        C.setZero();
    else
        C.setConstant(magnSigma2);
}

void SexpatCF::truncateValue(double& value)
{
    if (fabs(value) <= DBL_EPSILON) value = 0.;
}

void SexpatCF::calculateGradOfCovMatrix(const Coord& x1, Coord& x2,
                                        std::vector<FieldMatrixd>& DKff)
{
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

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    // K = magnSigma2 * exp(-0.5 * dist²), truncated
    K = (magnSigma2 * (-0.5 * dist.array()).exp()).matrix();
    K = (K.array().abs() > DBL_EPSILON).select(K, 0.0);
    DKff.push_back(K);

    if (lengthScale.size() == 1) {
        // Isotropic case: DK_l = -K .* dist²
        DK_l = (-K.array() * dist.array()).matrix();
        DKff.push_back(DK_l);
    } else {
        dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

        // K already contains magnSigma2 * exp(-0.5 * dist²)
        // DK_l[m] = -magnSigma2 * exp(-0.5 * dist²) .* dist_pt[m]
        //         = -K .* dist_pt[m] (but K was truncated, use exp directly)
        auto exp_array = (-0.5 * dist.array()).exp();
        for (Index_t m = 0; m < conf_info.n_pt; ++m) {
            DK_l = (-magnSigma2 * exp_array * dist_pt[m].array()).matrix();
            DKff.push_back(DK_l);
        }
    }
}

void SexpatCF::calculateGradOfCovMatrixWithDerivatives(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
    std::vector<FieldMatrixd>& DKff)
{
    std::vector<FieldMatrixd> Cdm;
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

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // dist already stores squared distances here.
    auto expdist = (-0.5 * dist.array()).exp().eval();

    // The PET-MAD training path requests one directional block at a time.
    // Fast-path that case to avoid building an extra temporary vector.
    if (dims.size() == 1) {
        DKff.reserve(Cdm.size() + conf_info.n_pt);
        DKff.push_back(Cdm[0]);

        const auto& d1 = derivatives.D1[0];
        for (Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
            DKff.push_back(
                (magnSigma2 * expdist *
                 (-derivatives_pt.D1[pt].array() +
                  0.5 * d1.array() * dist_pt[pt].array()))
                    .matrix());
        }
        return;
    }

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        for (Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
            DK = (magnSigma2 * expdist *
                  (-derivatives_pt.D1[pt].array() +
                   0.5 * derivatives.D1[n].array() * dist_pt[pt].array()))
                     .matrix();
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

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesDiffDim(
        x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
        Directions::x, derivatives, derivatives_pt);

    // dist already stores squared distances here.
    auto expdist = (-0.5 * dist.array()).exp().eval();

    if (dims1.size() == 1 && dims2.size() == 1) {
        DKff.reserve(1 + conf_info.n_pt);
        DKff.push_back(DKdd[0]);

        const auto& d1 = derivatives.D1[0];
        const auto& d2 = derivatives.D2[0];
        const auto& d12 = derivatives.D12[0];
        for (Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
            DKff.push_back(
                (magnSigma2 * expdist *
                 (-derivatives_pt.D12[pt].array() -
                  0.25 * d1.array() * d2.array() * dist_pt[pt].array() +
                  0.5 * (d1.array() * derivatives_pt.D2[pt].array() +
                         d2.array() * derivatives_pt.D1[pt].array() +
                         dist_pt[pt].array() * d12.array())))
                    .matrix());
        }
        return;
    }

    for (Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
        for (Eigen::Index n = 0; n < dims1.size(); ++n) {
            DK = (magnSigma2 * expdist *
                  (-derivatives_pt.D12[pt].array() -
                   0.25 * derivatives.D1[n].array() *
                       derivatives.D2[n].array() * dist_pt[pt].array() +
                   0.5 * (derivatives.D1[n].array() *
                              derivatives_pt.D2[pt].array() +
                          derivatives.D2[n].array() *
                              derivatives_pt.D1[pt].array() +
                          dist_pt[pt].array() * derivatives.D12[n].array())))
                     .matrix();
        }
        DKff.push_back(DK);
    }
}

void SexpatCF::ginput2(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                       std::vector<FieldMatrixd>& DKff)
{
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    FieldMatrixd DK;
    uint8_t calc_options = OptionsForGradCalculation::D1 |
                           OptionsForGradCalculation::D2 |
                           OptionsForGradCalculation::D12;

    DKff.clear();

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // dist already stores squared distances here.
    auto expdist = (-0.5 * dist.array()).exp().eval();

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        DK = (magnSigma2 * expdist *
              (-0.5 * derivatives.D12[n].array() +
               0.25 * derivatives.D1[n].array() * derivatives.D2[n].array()))
                 .matrix();
        DKff.push_back(DK);
    }
}

void SexpatCF::ginput3(const Coord& x1, Coord& x2, FieldMatrixIdx& dims1,
                       FieldMatrixIdx& dims2, std::vector<FieldMatrixd>& DKff)
{
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;  // dummy object
    FieldMatrixd DK;
    uint8_t calc_options = OptionsForGradCalculation::D1 |
                           OptionsForGradCalculation::D2 |
                           OptionsForGradCalculation::D12;

    DKff.clear();

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesDiffDim(
        x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
        Directions::y, derivatives, derivatives_pt);

    // dist already stores squared distances here.
    auto expdist = (-0.5 * dist.array()).exp().eval();

    Index_t n = 0;
    for (Eigen::Index i = 0; i < dims1.size(); ++i) {
        for (Eigen::Index j = 0; j < dims2.size(); ++j) {
            DK =
                (magnSigma2 * expdist *
                 (-0.5 * derivatives.D12[n].array() +
                  0.25 * derivatives.D1[n].array() * derivatives.D2[n].array()))
                    .matrix();
            DKff.push_back(DK);
            ++n;
        }
    }
}

void SexpatCF::ginput4(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                       std::vector<FieldMatrixd>& DKff)
{
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    FieldMatrixd DK;
    uint8_t calc_options = OptionsForGradCalculation::D1;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // Pre-compute the common exponential factor
    auto exp_factor = (-0.5 * magnSigma2 * (-0.5 * dist.array()).exp()).eval();

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        DK = (exp_factor * derivatives.D1[n].array()).matrix();
        DKff.push_back(DK);
    }
}

void SexpatCF::cacheDistances(const Coord& x1, const Coord& x2)
{
    dist_calculator_.cacheInverseDistances(x1, x2, conf_info);
}

void SexpatCF::clearDistanceCache()
{
    dist_calculator_.clearCache();
}

} /* namespace gpr */
