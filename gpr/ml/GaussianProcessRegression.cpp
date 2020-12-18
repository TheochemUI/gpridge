/*
 * GaussianProcessRegression.cpp
 *
 *  Created on: 3 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GaussianProcessRegression.h"

#include <stdio.h>

#include <Eigen/Core>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <iostream>
#include <vector>

#include "../../backend/DistibutionFunctions.h"
#include "../../managers/io/ErrorManager.h"
#include "../../structures/Structures.h"
#include "../Enums.h"
#include "../auxiliary/AdditionalFunctionality.h"
#include "../auxiliary/Distance.h"

namespace gpr {

GaussianProcessRegression::GaussianProcessRegression()
{
    sigma2 = 1e-8;
    jitter_sigma2 = 0.;
    optimization_alg = SCG_opt;

    lik_gaussian = new LikGaussian;
    const_cov_fun = new ConstantCF;
    sexpat_cov_func = new SexpatCF;
}

GaussianProcessRegression::~GaussianProcessRegression()
{
    if (lik_gaussian != nullptr) {
        delete lik_gaussian;
        lik_gaussian = nullptr;
    }
    if (const_cov_fun != nullptr) {
        delete const_cov_fun;
        const_cov_fun = nullptr;
    }
    if (sexpat_cov_func != nullptr) {
        delete sexpat_cov_func;
        sexpat_cov_func = nullptr;
    }
}

void GaussianProcessRegression::initialize(const Parameters& parameters,
                                           const ConfInfo& conf_info)
{
    PriorParameters prior_parameters;
    
    sigma2 = parameters.gp_sigma2.value;
    jitter_sigma2 = parameters.jitter_sigma2.value;
    
    if (parameters.optimization_alg.value == "SCG_opt") {
        optimization_alg = SCG_opt;
    }
    // Add "else if" here for yet another algorithm
    else {
        optimization_alg = SCG_opt;
    }

    // Initialize Gaussian likelyhood
    prior_parameters.setMu(parameters.prior_mu.value);
    prior_parameters.setNu(parameters.prior_nu.value);
    prior_parameters.setS2(parameters.prior_s2.value);
    lik_gaussian->setSigma2(parameters.sigma2.value);
    
    // Initialize constant covariance function
//    Field<double> lengthScale; <----- ? is it calculated or is in initial data?

//    sexpat_cov_func->setMagnSigma2(parameters.magnSigma2.value);
    sexpat_cov_func->setConfInfo(conf_info);
    sexpat_cov_func->setPriorParametersSqrtt(prior_parameters);
    sexpat_cov_func->setPriorParametersGaussian(prior_parameters);
    
//    // Initialize constant covariance function
//    const_cov_fun->setConstSigma2(parameters.constSigma2.value);
//    const_cov_fun->setConstSigma2prior(parameters.constSigma2.value);
}

// used to be update()
// calculation for R_all2 should be moved out
void GaussianProcessRegression::setHyperparameters(const Observation& all_obs,
                                       const ConfInfo& conf_info)
{
    aux::Distance distance;
    Field<double> dist;
    Field<double> dummy(1, 1);
    double mean_y;
    double range_x;
    double range_y;
    double norm_inv;
    PriorParameters prior_parameters;
    
    math::DistributionFunctions distr_func;
    aux::AuxiliaryFunctionality aux_func;
    Coord R_all2;

    mean_y = all_obs.E.getMean();
    range_y = all_obs.E.getMaxElt() - all_obs.E.getMinElt();

    // range_x = max(max(dist_at(R_all,R_all,conf_info,1)));
    dummy.set(1);
    distance.dist_at(all_obs.R, all_obs.R, conf_info, dummy, dist);
    range_x = dist.getMaxElt();

#ifndef NDEBUG
    assertMsg(const_cov_fun != nullptr,
              "Object of constant covariance function is not allocated!");
    assertMsg(sexpat_cov_func != nullptr,
              "Object of sexpAt covariance function is not allocated!");
#endif
    
    const_cov_fun->setConstSigma2(std::max(1., mean_y * mean_y));

    norm_inv = distr_func.normalCDFInverse(0.75, 0., range_y / 3.);
    sexpat_cov_func->setMagnSigma2(norm_inv * norm_inv);

    norm_inv = distr_func.normalCDFInverse(0.75, 0., range_x / 3.);
    aux_func.repmatConst(1, conf_info.n_pt, norm_inv,
                    sexpat_cov_func->getLengthScaleRef());

    prior_parameters = sexpat_cov_func->getPriorParametersSqrtt();
    prior_parameters.setS2(std::max(1., (range_y / 3.) * (range_y / 3.)));
    sexpat_cov_func->setPriorParametersSqrtt(prior_parameters);

    prior_parameters = sexpat_cov_func->getPriorParametersGaussian();
    prior_parameters.setS2(std::max(1., (range_x / 3.) * (range_x / 3.)));
    sexpat_cov_func->setPriorParametersGaussian(prior_parameters);
    
    // R_all2 =
    // [repmat(R_all,D+1,1),reshape(repmat(0:D,size(R_all,1),1),[],1)];
//    aux_func.assembleMatrixOfRepetitiveCoordinates(R_all, R_all2);

    // gp = gp_optim(gp,R_all2,[E_all;G_all(:)],'opt',opt,'optimf',optimf);
    // FIXME: make a proper call:
    // optimize();

    // FIXME: check what does it do:
    // param_gp = [param_gp;exp(gp_pak(gp))]

    // [~, C] = gp_trcov(gp, R_all2);
    // L = chol(C,'lower');
    // a = L'\(L\[E_all;G_all(:)]);
    // FIXME: make a proper call:
    // calculateCovarianceMatrix(R_all, E_all, G_all);

    // pot_gp = @(R) potential_gp(R,gp,R_all2,a);
}

void GaussianProcessRegression::evaluateTrainingCovarianceMatrix(const Eigen::MatrixXd& x,
                                                                 Eigen::MatrixXd& K)
{
    Index_t n = (Index_t)x.rows();
    //    Index_t m = x.cols();
    //    Index_t ncf = 2;              // number of covariance functions
    Eigen::VectorXd ind_Ddim;
    Eigen::VectorXd uDdim;          // unique derivatives' dimensions
    Eigen::MatrixXd Ktemp;
    Eigen::MatrixXd x_loc = x;          // FIXME: this copy is unnecessary

    K.resize(n, n);
    ind_Ddim.resize(n);

    K.setZero();
    ind_Ddim.setZero();

    extractIndicesFromMatrix(x_loc, ind_Ddim, uDdim);

    // Apply all covariance functions
    applyCovarianceFunction(x_loc, ind_Ddim, uDdim, *const_cov_fun, Ktemp);
    K = K + Ktemp;
    
    applyCovarianceFunction(x_loc, ind_Ddim, uDdim, *sexpat_cov_func,
                            Ktemp);
    K = K + Ktemp;

    // TODO: check
    // The following lines from the MATLAB code make no sense!
    //    n = size(K,1);
    //    n1 = n+1;
    //    K(1:n1:end)=K(1:n1:end) + gp.jitterSigma2;

    //    C = C + gp.lik.fh.trcov(gp.lik, x1);
    Field<double> C;
    Coord x_coord;
    x_coord.resize((Index_t)x_loc.rows(), (Index_t)x_loc.cols());
    for (Index_t i = 0; i < x_coord.getNi(); ++i) {
        for (Index_t j = 0; j < x_coord.getNj(); ++j) {
            x_coord(i, j) = x_loc(i, j);
        }
    }
    
#ifndef NDEBUG
    assertMsg(lik_gaussian != nullptr,
              "Object of Gausian likelyhood is not allocated!");
#endif
    lik_gaussian->trcov(x_coord, C);
    
    for (Index_t i = 0; i < C.getNi(); ++i) {
        for (Index_t j = 0; j < C.getNj(); ++j) {
            K(i, j) += C(i, j);
        }
    }
}

void GaussianProcessRegression::evaluateCovarianceMatrix(const Eigen::MatrixXd& x1,
                                                         const Eigen::MatrixXd& x2,
                                                         Eigen::MatrixXd& C)
{
    Index_t n = (Index_t)x1.rows();
    Index_t m = (Index_t)x1.cols();
    Index_t n1 = (Index_t)x2.rows();
    Index_t m1 = (Index_t)x2.cols();
    Eigen::MatrixXd temp_x1(n, m), temp_x2(n1, m1), Ktemp;
    Eigen::VectorXd ind_Ddim, ind_Ddim2;
    Eigen::VectorXd uDdim, uDdim2;
    Index_t deriv = (Index_t)x2.cols();

    C.resize(n, n1);

    temp_x1 = x1; //.extractEigenMatrix();
    temp_x2 = x2; //.extractEigenMatrix();

    C.setZero();
    Ktemp.setZero();

    /* TODO: Assuming derivative observations are in use.
     * In the matlab the following if condition is part of the code:
     * if isfield(gp,'deriv') && gp.deriv  % derivative observations in use
     */

    ind_Ddim = temp_x1.col(deriv - 1);
    ind_Ddim2 = temp_x2.col(deriv - 1);

    extractIndicesFromMatrix(temp_x1, ind_Ddim, uDdim);
    extractIndicesFromMatrix(temp_x2, ind_Ddim2, uDdim2);

    /* Evaluate all covariance matrices */
    evaluate_covariance_function(temp_x1, temp_x2, ind_Ddim, uDdim,
                                 ind_Ddim2, uDdim2, *sexpat_cov_func,
                                 Ktemp);
    C += Ktemp;

    evaluate_covariance_function(temp_x1, temp_x2, ind_Ddim, uDdim,
                                 ind_Ddim2, uDdim2, *const_cov_fun, Ktemp);
    C += Ktemp;
}

void GaussianProcessRegression::extractCoordinatesByIndex(
    const Eigen::MatrixXd& x, const Eigen::VectorXd& ind_Ddim,
    const Index_t ind, Coord& x_loc)
{
    Index_t row_counter = 0;

    for (Index_t i = 0; i < x.rows(); ++i) {
        if (ind_Ddim[i] == ind) {
            for (Index_t j = 0; j < x.cols(); ++j) {
                x_loc(row_counter, j) = x(i, j);
            }
            ++row_counter;
        }
    }
}

void GaussianProcessRegression::assignBlockToMatrix(
    const Eigen::VectorXd& ind_Ddim1, const Eigen::VectorXd& ind_Ddim2,
    const Index_t row_val, const Index_t col_val, const Field<double>& field,
    Eigen::MatrixXd& matrix, bool transpose_field)
{
    // FIXME: this is a forehead approach to find and replace a block in
    // a matrix. Should be changed!
    Index_t i_conter = 0;
    for (Index_t i = 0; i < matrix.rows(); ++i) {
        if (ind_Ddim1(i) == row_val) {
            Index_t j_conter = 0;
            for (Index_t j = 0; j < matrix.cols(); ++j) {
                if (ind_Ddim2(j) == col_val) {
                    if (!transpose_field)
                        matrix(i, j) = field(i_conter, j_conter);
                    else
                        matrix(i, j) = field(j_conter, i_conter);
                    ++j_conter;
                }
            }
            ++i_conter;
        }
    }
}

void GaussianProcessRegression::removeColumn(const Index_t column_ind,
                                             Eigen::MatrixXd& matrix)
{
    Index_t num_rows = (Index_t)matrix.rows();
    Index_t num_cols = (Index_t)matrix.cols() - 1;

    if (column_ind < num_cols)
        matrix.block(0, column_ind, num_rows, num_cols - column_ind) =
            matrix.block(0, column_ind + 1, num_rows, num_cols - column_ind);

    matrix.conservativeResize(num_rows, num_cols);
}

void GaussianProcessRegression::extractIndicesFromMatrix(
    Eigen::MatrixXd& x, Eigen::VectorXd& ind_Ddim, Eigen::VectorXd& uDdim)
{
    Index_t deriv = (Index_t)x.cols();
    std::vector<double> uDdim1;
    //        ind_Ddim = x_loc(Eigen::all, deriv - 1);

    // for (Index_t n = 0; n < ind_Ddim.rows(); ++n)
    //     ind_Ddim(n) = x(n, deriv - 1);
    //  NOTE: This for loop reduced to one line of code.
    ind_Ddim = x.col(deriv - 1);

    uDdim1.insert(uDdim1.begin(), ind_Ddim.data(), ind_Ddim.data()+ind_Ddim.size());
    // uDdim.resize(ind_Ddim.rows());
    // for (Index_t n = 0; n < uDdim.size(); ++n)
    //     uDdim[n] = ind_Ddim[n];
    
    // erase all non positive values
    // FIXME: optimize
    auto it = std::remove_if(uDdim1.begin(), uDdim1.end(),
                             [](const double value) { return value <= 0; });
    uDdim1.erase(it, uDdim1.end());

    // erase all duplicates and sort
    sort(uDdim1.begin(), uDdim1.end());
    uDdim1.erase(unique(uDdim1.begin(), uDdim1.end()), uDdim1.end());

    // take only the non-index columns
    removeColumn(deriv - 1, x);
    
    Eigen::Map<Eigen::VectorXd> map(uDdim1.data(), uDdim1.size());
    uDdim = map;
}

void GaussianProcessRegression::evaluateEnergyAndGradient(
    const Eigen::VectorXd& w, const Eigen::MatrixXd& x,
    const Eigen::VectorXd& y, EnergyAndGradient& energy_and_gradient)
{
    setParameters(w);
    
    *energy_and_gradient.energy = evaluateEnergy(w, x, y);
   
    if (fabs(*energy_and_gradient.energy) <= DBL_EPSILON) {
        io::ErrorManager err;
        err << "Energy field is empty!"
            << "\n";
        energy_and_gradient.gradient->setZero();
    } else {
        evaluateGradient(w, x, y, *energy_and_gradient.gradient);
    }
}

double GaussianProcessRegression::evaluateEnergy(const Eigen::VectorXd& w,
                                                 const Eigen::MatrixXd& x,
                                                 const Eigen::VectorXd& y)
{
    // FIXME: shouldn't it be a private pointer?
    LikGaussian lik_gaussian;
    Index_t n = (Index_t)x.rows();
    Eigen::MatrixXd C;
    Eigen::MatrixXd L;
    Eigen::VectorXd b;
    Eigen::LLT<Eigen::MatrixXd> llt;
    double zc = 0., edata = 0., eprior = 0.;
    double eprior_tmp = 0.;
    double energy = 0.;

    evaluateTrainingCovarianceMatrix(x, C);
    llt.compute(C);
    L = llt.matrixL();

    // Test if the matrix is positive definite
    if (llt.info() == Eigen::NumericalIssue) {
        std::cout << "Warning! Matrix L is not positive definite"
                  << "\n";
        energy = 0.;
    } else {
        b = L.triangularView<Eigen::Lower>().solve(y);

        zc = 0.;
        for (Index_t n = 0; n < L.rows(); ++n) {
            zc += log(L(n, n));
        }
        edata = 0.5 * n * log(2 * M_PI) + zc + 0.5 * b.dot(b);

        // Evaluate the prior contribution to the error from covariance
        // functions
#ifndef NDEBUG
    assertMsg(const_cov_fun != nullptr,
              "Object of Gausian likelyhood is not allocated!");
    assertMsg(sexpat_cov_func != nullptr,
              "Object of Gausian likelyhood is not allocated!");
#endif
        
        const_cov_fun->evaluateLogPrior(eprior_tmp);
        eprior -= eprior_tmp;

        sexpat_cov_func->evaluateLogPrior(eprior_tmp);
        eprior -= eprior_tmp;

        // Evaluate the prior contribution to the error from Gaussian likelihood
        lik_gaussian.lp(eprior_tmp);
        eprior -= eprior_tmp;

        energy = edata + eprior;
    }

    return energy;
}

void GaussianProcessRegression::evaluateGradient(const Eigen::VectorXd& w,
                                                 const Eigen::MatrixXd& x,
                                                 const Eigen::VectorXd& y,
                                                 Eigen::VectorXd& gradient)
{
    Eigen::MatrixXd C;
    Eigen::MatrixXd invC;
    Eigen::VectorXd b;
    Eigen::VectorXd ind_Ddim;
    Eigen::VectorXd uDdim;
    Eigen::MatrixXd x_loc = x;  // FIXME: this copy is unnecessary
    Field<double> gdata;
    Field<double> gprior;

    ind_Ddim.resize(x.rows());
    ind_Ddim.setZero();

    evaluateTrainingCovarianceMatrix(x, C);

    invC = C.inverse();
    b = C.lu().solve(y);

    std::cout.precision(14);
    std::cout.setf(std::ios::scientific);

    // Gradient with respect to covariance function parameters
    extractIndicesFromMatrix(x_loc, ind_Ddim, uDdim);

    calculateGradientWithCovFunc(x_loc, ind_Ddim, uDdim, b, invC,
                                 *const_cov_fun, gdata, gprior);

    calculateGradientWithCovFunc(x_loc, ind_Ddim, uDdim, b, invC,
                                 *sexpat_cov_func, gdata, gprior);

    // Gradient with respect to Gaussian likelihood function parameters
    // Evaluate the gradient from Gaussian likelihood
    Field<double> gprior_lik;
    
#ifndef NDEBUG
    assertMsg(lik_gaussian != nullptr,
              "Object of Gausian likelyhood is not allocated!");
#endif
    lik_gaussian->lpg(gprior_lik);

    if (!gprior_lik.isEmpty()) {
        gprior_lik *= -1.;
        gprior.append(gprior_lik);
    }

    if (!gprior.isEmpty()) {
        if (gradient.rows() != gprior.getSize())
            gradient.resize(gprior.getSize());
        for (Index_t n = 0; n < gradient.rows(); ++n)
            gradient[n] = gdata[n] + gprior[n];
    }
}

void GaussianProcessRegression::setParameters(const Eigen::VectorXd& w)
{
    if (w.rows() == 0) return;

#ifndef NDEBUG
    assertMsg(sexpat_cov_func != nullptr,
              "Object of Gausian likelyhood is not allocated!");
    assertMsg(const_cov_fun != nullptr,
              "Object of Gausian likelyhood is not allocated!");
    assertMsg(lik_gaussian != nullptr,
              "Object of Gausian likelyhood is not allocated!");
#endif
    
    sexpat_cov_func->setParameters(w);
    const_cov_fun->setParameters(w);
    lik_gaussian->setParameters(w);
}

void GaussianProcessRegression::prepareAuxiliaryVector(
    const Eigen::MatrixXd& R_all, const Field<double>& E_all,
    const Coord& G_all, Eigen::VectorXd& a)
{
    // This function mimics the following MATLAB code
    // [~, C] = gp_trcov(gp, R_all2);
    // L = chol(C,'lower');
    // a = L'\(L\[E_all;G_all(:)]);

    Eigen::MatrixXd C;
    Eigen::MatrixXd L;
    Eigen::VectorXd b;
    Eigen::VectorXd tmp;
    Eigen::LLT<Eigen::MatrixXd> llt;
    Index_t counter = 0;

    // [~, C] = gp_trcov(gp, R_all2);
    evaluateTrainingCovarianceMatrix(R_all, C);
    
    // L = chol(C,'lower');
    llt.compute(C);
    L = llt.matrixL();

    // assemble: [E_all;G_all(:)]
    counter = 0;
    tmp.resize(E_all.getSize() + G_all.getSize());
    for (Index_t n = 0; n < E_all.getSize(); ++n) {
        tmp[counter++] = E_all[n];
    }
    for (Index_t j = 0; j < G_all.getNj(); ++j) {
        for (Index_t i = 0; i < G_all.getNi(); ++i) {
            tmp[counter++] = G_all(i, j);
        }
    }

    // a = L'\(L\[E_all;G_all(:)]);
    b = L.triangularView<Eigen::Lower>().solve(tmp);
    a = L.transpose().triangularView<Eigen::Upper>().solve(b);
}

void GaussianProcessRegression::calculatePotential(const Observation& all_obs,
                        Observation& image1)
{
    // NOTE: C is a truncated covariance!
    
    Index_t N_im = image1.R.getNi();
    Eigen::MatrixXd R_mod;
    Eigen::MatrixXd R_all2;
    Eigen::MatrixXd KK;
    Eigen::VectorXd EG_R;
    Eigen::VectorXd a;
    Index_t counter = 0;
    aux::AuxiliaryFunctionality aux_func;
    
    // R_all2 = [repmat(R_all,D+1,1),reshape(repmat(0:D,size(R_all,1),1),[],1)];
    aux_func.assembleMatrixOfRepetitiveCoordinates(all_obs.R, R_all2);
    
    prepareAuxiliaryVector(R_all2, all_obs.E, all_obs.G, a);

    // [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod);

    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]);
    evaluateCovarianceMatrix(R_all2, R_mod, KK);

    // EG_R = KK'*a;
    EG_R = KK.transpose() * a;

    // E_R = EG_R(1:N_im,1);
    image1.E.resize(1, N_im);
    for (Index_t n = 0; n < N_im; ++n)
    image1.E[n] = EG_R(n);

    // G_R = reshape(EG_R((N_im+1):end,1),N_im,D);
    counter = N_im;
    image1.G.resize(N_im, image1.R.getNj());
    for (Index_t j = 0; j < image1.G.getNj(); ++j) {
        for (Index_t i = 0; i < image1.G.getNi(); ++i) {
            image1.G(i, j) = EG_R(counter++);
        }
    }
}

void GaussianProcessRegression::optimize(Observation& observation)
{
    // FIXME: add check for the type of minimization algorithm
    aux::AuxiliaryFunctionality aux_func;
    funcmin::SCG scg;
    Eigen::MatrixXd R_matrix;
    Eigen::VectorXd energy_and_gradient;    // combined energy and gradient
    Eigen::VectorXd parameters_cf;          // assembled parameters of covariance
                                            // functions and likelyhood
    
    aux_func.assembleMatrixOfRepetitiveCoordinates(observation.R, R_matrix);
    aux_func.assembleVectorFromEnergyAndGradient(observation, energy_and_gradient);
    
    // The order is taken from gp_pak.m from MATLAB.
    // Note that only sexpat_cov_func actually return some meaningful data
    // parameters_cf = const_cov_fun->combineParameters();
    parameters_cf = sexpat_cov_func->combineParameters();
    // parameters_cf = lik_gaussian->combineParameters();

    scg.optimize(R_matrix, energy_and_gradient, parameters_cf,
                 &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                 *this);
}

} /* namespace gpr */
