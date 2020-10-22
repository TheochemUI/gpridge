/*
 * GPCF.cpp
 *
 *  Created on: 8 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GPCF.h"
#include "Distance.h"
#include "Gradient.h"
#include "../managers/io/ErrorManager.h"
#include "prior/PriorGaussian.h"
#include "prior/PriorSqrtt.h"
#include <cfloat>

namespace gpr {

GPCF::GPCF() {
    clear();
}

GPCF::~GPCF() {
    clear();
}

void GPCF::sexpat() {//SexpParam &varargin) {

//    // This function initializes SexpParam structure
//    bool init = false;  // FIXME: check if this boolean should be used at all
//    io::ErrorManager err;
//
//    parameters.setDefaultValues();
//    parameters_prior.setDefaultValues();
//
//    if (initialized) {
//        init = true;
//        parameters.type = "gpcf_sexpat";
//    }
//    else {
//        if (varargin.type != "gpcf_sexpat") {
//            err << "'type' argument does not seem to be a valid covariance "
//                    "function structure";
//        }
//        init = false;
//    }
//
//    // Initialize parameters
//    if (init) {
//        parameters.lengthScale = varargin.lengthScale;
//        parameters.magnSigma2 = varargin.magnSigma2;
//
//        // TODO: check if this operation  is safe:
//        parameters.conf_info = varargin.conf_info;
//    }
//
//    // Initialize prior structure
//    if (init) {
//        parameters_prior.clear();
//        parameters_prior.lengthScale =
//                                                    varargin.lengthScale_prior;
//        parameters_prior.magnSigma2 = varargin.magnSigma2_prior;
//    }
//
//    // Initialize metric
//    if (varargin.metric != "") {
//        parameters.metric = varargin.metric;
//        parameters.lengthScale = 0.;
//        parameters_prior.lengthScale = 0.;
//    }
//    else {
//        // FIXME: metric seems to be a structure. Need to find out what members
//        //        does it have
////        parameters.lengthScale =
////                        parameters.metric.lengthScale;
////        parameters_prior.lengthScale =
////                        parameters_prior.metric.lengthScale;
//        parameters.metric = "";
//    }
//
//    // selectedVariables
//    parameters.selectedVariables = varargin.selectedVariables;
////    if ~ismember('selectedVariables',ip.UsingDefaults)
////      if ~isfield(gpcf,'metric')
////        gpcf.selectedVariables = ip.Results.selectedVariables;
////      elseif isfield(gpcf,'metric')
////        if ~isempty(ip.Results.selectedVariables)
////          gpcf.metric=metric_euclidean(gpcf.metric,...
////                                       'components',...
////                                       num2cell(ip.Results.selectedVariables));
////          if ~ismember('lengthScale',ip.UsingDefaults)
////            gpcf.metric.lengthScale=ip.Results.lengthScale;
////            gpcf = rmfield(gpcf, 'lengthScale');
////          end
////          if ~ismember('lengthScale_prior',ip.UsingDefaults)
////            gpcf.metric.p.lengthScale=ip.Results.lengthScale_prior;
////            gpcf.p = rmfield(gpcf.p, 'lengthScale');
////          end
////        else
////          if ~isfield(gpcf,'lengthScale')
////            gpcf.lengthScale = gpcf.metric.lengthScale;
////          end
////          if ~isfield(gpcf.p,'lengthScale')
////            gpcf.p.lengthScale = gpcf.metric.p.lengthScale;
////          end
////          gpcf = rmfield(gpcf, 'metric');
////        end
////      end
////      end
}

//void GPCF::sexpat_pak(vector3_reg &w, std::string &s[2], vector3_reg &h) {
//
//    w.set(0., 0., 0.);
//    s[0] = "";
//    s[1] = "";
//    h.set(0., 0., 0.);
//
//    if (fabs(parameters_prior.magnSigma2) <= DBL_EPSILON) {
//        w.x = log(parameters.magnSigma2);
//        s[0] = "log(sexp.magnSigma2)";
//        h.x = 1.;
//
//        // Hyperparameters of magnSigma2
//        double wh, hh;
//        std::string sh;
//
//        // FIXME: what does it do? (implement)
////        gpcf.p.magnSigma2.fh.pak(parameters_prior.magnSigma2,
////                ww, sh, hh);
//
//        std::string sub_string = "prior-";
//        std::string::size_type i = sh.find(sub_string);
//        if (i != std::string::npos)
//            sh.erase(i, sub_string.length());
//
//        w.y = wh;
//        s[1] = sh;
//        h.y = 1. + hh;
//    }
//
//////    if isfield(gpcf,'metric') {
//////      [wh sh]=gpcf.metric.fh.pak(gpcf.metric);
//////      w = [w wh];
//////      s = [s; sh];
//////    }
//////    else
////    {
////      if ((parameters_prior.lengthScale) > DBL_EPSILON) {
////        w.z = log(parameters.lengthScale);
//////        if numel(gpcf.lengthScale)>1 {
//////          s = [s; sprintf('log(sexp.lengthScale x %d)',numel(gpcf.lengthScale))];
//////        }
//////        else
//////        {
//////          s = [s; 'log(sexp.lengthScale)'];
//////        }
//////        h = [h ones(1,numel(gpcf.lengthScale))];
////
////        // Hyperparameters of lengthScale
//////        [wh  sh, hh] = gpcf.p.lengthScale.fh.pak(gpcf.p.lengthScale);
//////        sh=strcat(repmat('prior-', size(sh,1),1),sh);
////        w.z = wh;
////        s[1] = sh;
////        h.z = 1. + hh;
////      }
////    }
//}

void GPCF::sexpat_lp(const PriorParameters& prior_parameters_gaussian,
        const PriorParameters& prior_parameters_sqrtt, double &lp) {

    PriorGaussian prior_gaussian;
    PriorSqrtt prior_sqrtt;
    double sum_length_scale = 0.;
    Field<double> magnSigma2_loc;

    prior_gaussian.setParameters(prior_parameters_gaussian);
    prior_sqrtt.setParameters(prior_parameters_sqrtt);

    // FIXME: check if magnSigma2 should be a Field, avoid unnecessary
    //        memory allocations
    magnSigma2_loc.resize(1, 1);
    magnSigma2_loc(0, 0) = magnSigma2;

    for(Index_t n = 0; n < lengthScale.getSize(); ++n) {
        sum_length_scale += log(lengthScale[n]);
    }

    lp = 0.;

    lp += prior_sqrtt.lp(magnSigma2_loc) + log(magnSigma2);

    lp += prior_gaussian.lp(lengthScale) + sum_length_scale;
}

void GPCF::sexpat_lpg(const PriorParameters& prior_parameters_gaussian,
        const PriorParameters& prior_parameters_sqrtt, Field<double>& lpg) {

    PriorGaussian prior_gaussian;
    PriorSqrtt prior_sqrtt;
    Field<double> lpgs;
    Field<double> magnSigma2_loc;
    Index_t lll = lengthScale.getSize();

    prior_gaussian.setParameters(prior_parameters_gaussian);
    prior_sqrtt.setParameters(prior_parameters_sqrtt);

    // FIXME: check if magnSigma2 should be a Field, avoid unnecessary
    //        memory allocations
    lpg.resize(1, 1 + lll);
    magnSigma2_loc.resize(1, 1);
    magnSigma2_loc(0, 0) = magnSigma2;

    // FIXME: check if lpgs may have two elements
    prior_sqrtt.lpg(magnSigma2_loc, lpgs);
    lpg(0, 0) = lpgs[0] * magnSigma2 + 1.;
//    lpg(0, 1) = lpgs[1];

    // FIXME: check if lpgs may have more then lll elements
    prior_gaussian.lpg(lengthScale, lpgs);
    for(Index_t n = 0; n < lengthScale.getSize(); ++n) {
        lpg(0, 1 + n) = lpgs[n] * lengthScale[n] + 1.;
//    lpg(0, 2) = lpgs[lll+1];
    }
}

void GPCF::sexpat_cov(const Coord& x1, Coord& x2, Field<double>& C) {

    // Based on equation (2.3)
    if (x2.isEmpty())
        x2 = x1;

    Distance dist_calculator;
    Field<double> dist_field;

    dist_calculator.dist_at(x1, x2, conf_info,
            lengthScale, dist_field);

    C.resize(dist_field.getNi(), dist_field.getNj());

    for(Index_t n = 0; n < C.getSize(); ++n) {
        // dist_field^2 because dist_at returns sqrt(dist)
        C[n] = magnSigma2 * exp(-dist_field[n] * dist_field[n] * 0.5);
        truncateValue(C[n]);
    }
}

void GPCF::sexpat_trcov(Coord& x, Field<double>& C) {

    sexpat_cov(x, x, C);
}

void GPCF::sexpat_trvar(Coord& x, Field<double>& C) {

    //    [n, m] =size(x);
//    C = ones(n, 1).*gpcf.magnSigma2;
//    C(C<eps)=0;

    // FIXME: bad allocation!
    C.resize(x.getNi(), 1);
    for(Index_t n = 0; n < C.getSize(); ++n) {
        C[n] = magnSigma2;
        truncateValue(C[n]);
    }
}

void GPCF::truncateValue(double& value) {
    if (fabs(value) <= DBL_EPSILON)
        value = 0.;
}

void GPCF::sexpat_cfg(const PriorParameters& prior_parameters_gaussian,
        const PriorParameters& prior_parameters_sqrtt, const Coord& x1,
        Coord& x2, std::vector<Field<double> >& DKff) {

    Distance dist_calculator;
    io::ErrorManager err;
    Field<double> dist;
    std::vector<Field<double> > dist_pt;
    Field<double> K, DK_l;
    std::vector<Index_t> i1;

    if (x2.isEmpty())
        x2 = x1;

    // Evaluate: DKff{1} = d Kff / d magnSigma2
    //           DKff{2} = d Kff / d lengthScale
    // NOTE! Here we have already taken into account that the parameters
    // are transformed through log() and thus dK/dlog(p) = p * dK/dp
    // evaluate the gradient for training covariance
    if (x1.getNj() != x2.getNj()) {
        err << "gpcf_sexp -> _ghyper: The number of columns in x and x2 has to be the same.\n";
    }

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);

    // We need squared distance here
    for(Index_t n = 0; n < dist.getSize(); ++n)
        dist[n] *= dist[n];

    K.resize(dist.getNi(), dist.getNj());

    for(Index_t n = 0; n < K.getSize(); ++n) {
        K[n] = magnSigma2 * exp(-0.5 * dist[n]);
        truncateValue(K[n]);
    }
    DKff.push_back(K);


    if (lengthScale.getSize() == 1) {
        // In the case of an isotropic sexp
        DK_l.resize(dist.getNi(), dist.getNj());
        for(Index_t n = 0; n < DK_l.getSize(); ++n)
            DK_l[n] = - magnSigma2 * exp(-0.5 * dist[n]) * dist[n];
        DKff.push_back(DK_l);
    }
    else {
        dist_calculator.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

        DK_l.resize(dist.getNi(), dist.getNj());
        for(Index_t m = 0; m < conf_info.n_pt; ++m) {
            for(Index_t n = 0; n < DK_l.getSize(); ++n) {
                DK_l[n] = - magnSigma2 * exp(-0.5 * dist[n]) * dist_pt[m][n];
            }
            DKff.push_back(DK_l);
        }
    }
}

void GPCF::sexpat_cfdg(const Coord& x1, Coord& x2, Field<Index_t>& dims,
        std::vector<Field<double> >& DKff) {

    std::vector<Field<double> > Cdm;
    Distance dist_calculator;
    Gradient grad_calculator;
    Field<double> dist;
    std::vector<Field<double> > dist_pt;
    std::vector<Field<double> > DK_pt;
    Pair<std::vector<Field<double> > > derivatives;
    Field<double> DK;

    if (x2.isEmpty())
        x2 = x1;

    sexpat_ginput4(x1, x2, dims, Cdm);

    for(Index_t n = 0; n < Cdm.size(); ++n)
        DKff.push_back(Cdm[n]);

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);
    dist_calculator.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesX_vec(x1, x2, conf_info, lengthScale,
            dims, derivatives);

    // Note, `dist` and `D1` have the same size
    DK.resize(dist.getNi(), dist.getNj());

    for(Index_t n = 0; n < dims.getSize(); ++ n) {
        for(Index_t pt = 0; pt < conf_info.n_pt; ++ pt) {
            for(Index_t m = 0; m < DK.getSize(); ++m) {
                double expdist = exp(-0.5 * dist[m] * dist[m]);
                DK[m] = -magnSigma2 * expdist * derivatives.second[pt][m]
                        + 0.5 * magnSigma2 * expdist * derivatives.first[n][m]
                                * dist_pt[pt][m];
            }
            DK_pt.push_back(DK);
        }
    }

    for(Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
        DKff.push_back(DK_pt[pt]);
    }
}

void GPCF::sexpat_cfdg2(const Coord& x1, Coord& x2, Field<Index_t>& dims1,
            Field<Index_t>& dims2, std::vector<Field<double> >& DKff) {

    std::vector<Field<double> > Cdm;
    Distance dist_calculator;
    Gradient grad_calculator;
    Field<double> dist;
    std::vector<Field<double> > dist_pt;
    std::vector<Field<double> > DK_pt;
    Triplet<std::vector<Field<double> > > derivatives;
    Triplet<std::vector<Field<double> > > derivatives_pt;
    std::vector<Field<double> > DKdd;
    Field<double> DK;

    if (x2.isEmpty())
        x2 = x1;

    if (dims1(0, 0) == dims2(0, 0))
        sexpat_ginput2(x1, x2, dims1, DKdd);
    else
        sexpat_ginput3(x1, x2, dims1, dims2, DKdd);

    DKff.push_back(DKdd[0]);

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);
    dist_calculator.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesX1X2DiffDim_vec(x1, x2, conf_info, lengthScale,
                dims1, dims2, derivatives, derivatives_pt);

    DK.resize(dist.getNi(), dist.getNj());
    for(Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
        for(Index_t n = 0; n < dims1.getSize(); ++n) {
            for(Index_t m = 0; m < dist.getSize(); ++m) {
                double expdist = exp(-0.5 * dist[m] * dist[m]);
                DK[m] = -magnSigma2 * expdist * derivatives_pt.third[pt][m]
                        - 0.25 * magnSigma2 * expdist * derivatives.first[n][m]
                                * derivatives.second[n][m] * dist_pt[pt][m];
                DK[m] += 0.5 * magnSigma2 * expdist
                        * (derivatives.first[n][m]
                                * derivatives_pt.second[pt][m]
                                + derivatives.second[n][m]
                                * derivatives_pt.first[pt][m]
                                + dist_pt[pt][m] * derivatives.third[n][m]);
            }
        }
        DKff.push_back(DK);
    }
}

void GPCF::sexpat_ginput2(const Coord& x1, Coord& x2, Field<Index_t>& dims,
        std::vector<Field<double> >& DKff) {

    Distance dist_calculator;
    Gradient grad_calculator;
    Field<double> dist;
    Triplet<std::vector<Field<double> > > derivatives;
    Field<double> DK;
    Field<double> DK2;

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesX1X2(x1, x2, conf_info, lengthScale,
            dims, derivatives);

    // Note, `dist` and `D1` have the same size
    DK.resize(dist.getNi(), dist.getNj());
    DK2.resize(dist.getNi(), dist.getNj());

    for(Index_t n = 0; n < dims.getSize(); ++n) {
        for(Index_t m = 0; m < dist.getSize(); ++m) {
            double expdist = exp(-0.5 * dist[m] * dist[m]);
            DK[m] = -0.5 * magnSigma2 * expdist * derivatives.third[n][m];
            DK2[m] = 0.25 * magnSigma2 * expdist * derivatives.first[n][m]
                    * derivatives.second[n][m];
            DK[m] += DK2[m];
        }

        DKff.push_back(DK);
    }
}

void GPCF::sexpat_ginput3(const Coord& x1, Coord& x2, Field<Index_t>& dims1,
        Field<Index_t>& dims2, std::vector<Field<double> >& DKff) {

    Distance dist_calculator;
    Gradient grad_calculator;
    Field<double> dist;
    Triplet<std::vector<Field<double> > > derivatives;
    Field<double> DK;
    Field<double> DK2;

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesX1X2DiffDim(x1, x2, conf_info, lengthScale,
                dims1, dims2, derivatives);

    // Note, `dist` and `D1` have the same size
    DK.resize(dist.getNi(), dist.getNj());
    DK2.resize(dist.getNi(), dist.getNj());

    Index_t n = 0;
    for(Index_t i = 0; i < dims1.getSize(); ++i) {
        for(Index_t j = 0; j < dims2.getSize(); ++j) {
            for(Index_t m = 0; m < dist.getSize(); ++m) {
                double expdist = exp(-0.5 * dist[m] * dist[m]);
                DK[m] = -0.5 * magnSigma2 * expdist * derivatives.third[n][m];
                DK2[m] = 0.25 * magnSigma2 * expdist * derivatives.first[n][m]
                        * derivatives.second[n][m];
                DK[m] += DK2[m];
            }

            DKff.push_back(DK);
            ++n;
        }
    }
}

void GPCF::sexpat_ginput4(const Coord& x1, Coord& x2, Field<Index_t>& dims,
        std::vector<Field<double> >& DKff) {

    Distance dist_calculator;
    Gradient grad_calculator;
    Field<double> dist;
    std::vector<Field<double> > D1;
    Field<double> DK;

    if (x2.isEmpty())
        x2 = x1;

    dist_calculator.dist_at(x1, x2, conf_info, lengthScale, dist);

    // We need squared distance here
    for(Index_t n = 0; n < dist.getSize(); ++n)
        dist[n] *= dist[n];

    grad_calculator.calculateDerivativesX(x1, x2, conf_info, lengthScale,
                dims, D1);

    // Note, `dist` and `D1` have the same size
    DK.resize(dist.getNi(), dist.getNj());

    for(Index_t n = 0; n < dims.getSize(); ++ n) {
        for(Index_t m = 0; m < dist.getSize(); ++m)
            DK[m] = -0.5 * magnSigma2 * exp(-0.5 * dist[m]) * D1[n][m];

        DKff.push_back(DK);
    }
}
} /* namespace gpr */
