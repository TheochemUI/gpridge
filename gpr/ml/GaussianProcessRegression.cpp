/*
 * GaussianProcessRegression.cpp
 *
 *  Created on: 3 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GaussianProcessRegression.h"
#include "../Enums.h"
#include "../../structures/Structures.h"
#include "../../managers/io/ErrorManager.h"
#include <Eigen/Core>
#include <iostream>
#include <algorithm>
#include <vector>

namespace gpr {

GaussianProcessRegression::GaussianProcessRegression() {

    sigma2 = 1e-8;
    jitter_sigma2 = 0.;
    tol_fun = 1e-4;
    tol_X = 1e-4;
    optimization_alg = CG_opt;
    deriv = 1;
}

GaussianProcessRegression::~GaussianProcessRegression() {
}

void GaussianProcessRegression::initialize() {

    double constSigma2 = 0.;
    double magnSigma2 = 0.;
    ConfInfo conf_info;
    ConfInfo conf_info_inactive;

    sigma2 = 1e-8;
    jitter_sigma2 = 0.;
    tol_fun = 1e-4;
    tol_X = 1e-4;
    optimization_alg = CG_opt;

    std::cout << conf_info.conf_fro.getNi() << " active and "
            << conf_info_inactive.conf_fro.getNi() << " inactive frozen atoms "
                    " in the beginning.\n";

//    cfc = gpcf_constant('constSigma2_prior',prior_fixed);
//    [conf_info,conf_info_inactive,~] = update_active_fro(conf_info,conf_info_inactive,R_all,actdist_fro);
//    fprintf('%g active and %g inactive frozen atoms in the beginning.\n', size(conf_info.conf_fro,1), size(conf_info_inactive.conf_ifro,1));
//    cfat = gpcf_sexpat('magnSigma2_prior', prior_sqrtt('nu',20), 'lengthScale_prior', prior_gaussian(), 'conf_info', conf_info);
//    lik = lik_gaussian('sigma2', 1e-8, 'sigma2_prior', prior_fixed);
//    gp = gp_set('cf',{cfc,cfat}, 'lik', lik, 'deriv', D+1, 'jitterSigma2', 0);
//    opt = optimset('TolFun', 1e-4, 'TolX', 1e-4, 'display', 'off');
//    optimf = @fminscg;
}

void GaussianProcessRegression::update() {

    // That's how it should look like, based on MATLAB script

//    mean_y = mean(E_all);
//    range_y = max(E_all)-min(E_all);
//    range_x = max(max(dist_at(R_all,R_all,conf_info,1)));
//    gp.cf{1}.constSigma2 = max(1,mean_y^2);
//    gp.cf{2}.p.magnSigma2.s2 = max(1,(range_y/3)^2);
//    gp.cf{2}.p.lengthScale.s2 = max(1,(range_x/3)^2);
//
//    gp.cf{2}.magnSigma2 = norminv(0.75,0,range_y/3)^2;
//    gp.cf{2}.lengthScale = repmat(norminv(0.75,0,range_x/3),1,conf_info.n_pt);
//
//    R_all2 = [repmat(R_all,D+1,1),reshape(repmat(0:D,size(R_all,1),1),[],1)];
//
//    gp = gp_optim(gp,R_all2,[E_all;G_all(:)],'opt',opt,'optimf',optimf);
//
//    param_gp = [param_gp;exp(gp_pak(gp))]
//    [~, C] = gp_trcov(gp, R_all2);
//    L = chol(C,'lower');
//    a = L'\(L\[E_all;G_all(:)]);
//    pot_gp = @(R) potential_gp(R,gp,R_all2,a);
}

void GaussianProcessRegression::trcov(const Eigen::MatrixXd& x,
        const Field<Index_t>& indices, SexpAt& sexpat_cov_func,
        gpcf_constant& const_cov_fun, Eigen::MatrixXd& K) {

    Index_t n = x.rows();
//    Index_t m = x.cols();
//    Index_t ncf = 2;            // number of covariance functions
    Eigen::VectorXd ind_Ddim;
    std::vector<double> uDdim;
    Eigen::MatrixXd Ktemp;
    Eigen::MatrixXd x_loc = x;  // FIXME: this copy is unnecessary

    K.resize(n, n);
    ind_Ddim.resize(n);

    K.setZero();
    ind_Ddim.setZero();

    if (deriv) {
//        ind_Ddim = x_loc(Eigen::all, deriv - 1);
        for(Index_t n = 0; n < ind_Ddim.rows(); ++n)
            ind_Ddim(n) = x_loc(n, deriv - 1);

        uDdim.resize(ind_Ddim.rows());
        for(Index_t n = 0; n < uDdim.size(); ++n)
            uDdim[n] = ind_Ddim[n];

        // erase all non positive values
        // FIXME: optimize
        auto it = std::remove_if(uDdim.begin(), uDdim.end(),
                [](const double value) {return value <= 0;});
        uDdim.erase(it, uDdim.end());

        // erase all duplicates and sort
        sort(uDdim.begin(), uDdim.end());
        uDdim.erase(unique(uDdim.begin(), uDdim.end()), uDdim.end());

        // take only the non-index columns
        removeColumn(deriv - 1, x_loc);
    }

    // Apply all covariance functions
    if (deriv) {
//        std::cout << K;
//        std::cout << "\n=======\n";
        applyCovarianceFunction(x_loc, ind_Ddim, uDdim, sexpat_cov_func, Ktemp);
//        std::cout << "\n=======\n";
        K = K + Ktemp;
    }
    else {
        // Regular GP without derivative observations
        // FIXME: This one is not used in CuH2 example
        io::ErrorManager err;
        err << "Regular GP without derivative observations is not implemented\n";
//        K = K + gpcf.fh.trcov(gpcf, x1);
    }

//    std::cout << K;
    // TODO: check
    // The following lines from MATLAB code make no sense!
//    n = size(K,1);
//    n1 = n+1;
//    K(1:n1:end)=K(1:n1:end) + gp.jitterSigma2;
}

void GaussianProcessRegression::applyCovarianceFunction(const Eigen::MatrixXd& x,
        const Eigen::VectorXd &ind_Ddim, const std::vector<double>& uDdim,
        SexpAt& cov_func, Eigen::MatrixXd& Ktemp) {

    Field<double> Kff;
    std::vector<Field<double> > Kdf;
    std::vector<Field<double> > Kdf2;
    std::vector<Field<double> > D;
    Field<Index_t> dims1, dims2;
    Coord x_loc_0, x_loc_1, x_loc_2;

    // FIXME: check, currently we assume that ind_Ddim has pair of indices
    x_loc_0.resize(2, x.cols());
    x_loc_1.resize(2, x.cols());
    x_loc_2.resize(2, x.cols());

    dims1.resize(1, 1);
    dims2.resize(1, 1);

    // One dimensional input
    if (x.cols() < 2) {
        // FIXME: this part is not executed in CuH2 case

        // FIXME: is it correct?
        dims1(0, 0) = 0;

        extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);
        extractCoordinatesByIndex(x, ind_Ddim, 1, x_loc_1);

        cov_func.trcov(x_loc_0, Kff);
        cov_func.ginput4(x_loc_1, x_loc_0, dims1, Kdf);
        cov_func.ginput2(x_loc_1, x_loc_1, dims1, D);

        // TODO: check if this allocation is correct
        // FIXME: should be done with Eigen
        // temp = [Kff Kdf{1}'; Kdf{1} D{1}];
        // assuming that:
        //      size(Kff,1) == size(Kdf{1},1)
        //      size(Kdf,1) == size(D{1},1)
        //      size(Kff Kdf{1}',2) == size(Kdf{1} D{1},2)
        //      size(Kdf,1) == size(Kdf,2)
        Ktemp.resize(
                Kff.getNi() + Kdf[0].getNi(),
                Kff.getNj() + Kdf[0].getNj());
        Ktemp.setZero();

        for(Index_t i = 0; i < Ktemp.rows(); ++i) {
            for(Index_t j = 0; j < Ktemp.cols(); ++j) {
                // block by block
                if (i > 0 && i < Kff.getNi()) {
                    if (j > 0 && j < Kff.getNj()) {
                        Ktemp(i, j) = Kff(i, j);
                    }
                    if (j >= Kff.getNj() && j < Ktemp.cols()) {
                        Ktemp(i, j) = Kdf[0](j - Kff.getNj(), i);
                    }
                }

                if (i >= Kff.getNi() && i < Ktemp.rows()) {
                    if (j > 0 && j < Kdf[0].getNj()) {
                        Ktemp(i, j) = Kdf[0](i, j);
                    }
                    if (j >= Kdf[0].getNj() && j < Ktemp.cols()) {
                        Ktemp(i, j) = D[0](i, j - Kdf[0].getNj());
                    }
                }
            }
        }
    }
    else {
        Field<double> tmp_cov;

        Ktemp.resize(x.rows(), x.rows());
        Ktemp.setZero();

        extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);
        // the block of covariance matrix
        cov_func.trcov(x_loc_0, tmp_cov);

        // FIXME: pointless copy. Data types in `trcov` should be
        // changed to avoid this copy.
        assignBlockToMatrix(ind_Ddim, 0, 0, tmp_cov, Ktemp);

        for(Index_t n = 0; n < uDdim.size(); ++n) {
            dims1(0, 0) = uDdim[n];
            extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc_1);

            // the blocks on the left side, below Kff
            cov_func.ginput4(x_loc_1, x_loc_0, dims1, Kdf);
            cov_func.ginput2(x_loc_1, x_loc_1, dims1, D);

            // Ktemp(ind_Ddim==uDdim(u1),ind_Ddim==0) = Kdf{1};
            assignBlockToMatrix(ind_Ddim, uDdim[n], 0, Kdf[0], Ktemp);

            // Ktemp(ind_Ddim==0,ind_Ddim==uDdim(u1)) = Kdf{1}';
            assignBlockToMatrix(ind_Ddim, 0, uDdim[n], Kdf[0], Ktemp, true);

            // Ktemp(ind_Ddim==uDdim(u1),ind_Ddim==uDdim(u1)) = D{1};
            assignBlockToMatrix(ind_Ddim, uDdim[n], uDdim[n], D[0], Ktemp);

            for(Index_t m = n + 1; m < uDdim.size(); ++m) {
                dims2(0, 0) = uDdim[m];
                extractCoordinatesByIndex(x, ind_Ddim, uDdim[m], x_loc_2);
                cov_func.ginput3(x_loc_1, x_loc_2, dims1, dims2, Kdf2);

                // Ktemp(ind_Ddim==uDdim(u1),ind_Ddim==uDdim2(u2)) = Kdf2{1};
                assignBlockToMatrix(ind_Ddim, uDdim[n], uDdim[m], Kdf2[0],
                        Ktemp);

                // Ktemp(ind_Ddim==uDdim2(u2),ind_Ddim==uDdim(u1)) = Kdf2{1}';
                assignBlockToMatrix(ind_Ddim, uDdim[m], uDdim[n], Kdf2[0],
                        Ktemp, true);
            }

//            std::cout << "==========\n";
//            std::cout << "==========\n";
//            std::cout << Ktemp << "\n";
////            for(Index_t i = 0; i < Kdf[0].getNi(); ++i) {
////                for(Index_t j = 0; j < Kdf[0].getNj(); ++j) {
////                    std::cout << Kdf[0](i, j) << " ";
////                }
////                std::cout << "\n";
////            }
        }
        return;
    }
}

void GaussianProcessRegression::extractCoordinatesByIndex(
        const Eigen::MatrixXd& x, const Eigen::VectorXd &ind_Ddim,
        const Index_t ind, Coord& x_loc) {

    Index_t row_counter = 0;

    for(Index_t i = 0;  i < x.rows(); ++i) {
        if (ind_Ddim[i] == ind) {
            for(Index_t j = 0;  j < x.cols(); ++j) {
                x_loc(row_counter, j) = x(i, j);
            }
            ++row_counter;
        }
    }
}

void GaussianProcessRegression::assignBlockToMatrix(
        const Eigen::VectorXd &ind_Ddim, const Index_t row_val,
        const Index_t col_val, const Field<double>& field,
        Eigen::MatrixXd& matrix, bool transpose_field) {

    // FIXME: this is a forehead approach to find and replace a block in
    // a matrix. Should be changed!
    Index_t i_conter = 0;
    for(Index_t i = 0; i < matrix.rows(); ++i) {
        if (ind_Ddim(i) == row_val) {
            Index_t j_conter = 0;
            for(Index_t j = 0; j < matrix.cols(); ++j) {
                if (ind_Ddim(j) == col_val) {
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
        Eigen::MatrixXd &matrix) {

    Index_t num_rows = matrix.rows();
    Index_t num_cols = matrix.cols() - 1;

    if (column_ind < num_cols)
        matrix.block(0, column_ind, num_rows, num_cols - column_ind) =
                matrix.block(0, column_ind + 1, num_rows,
                        num_cols - column_ind);

    matrix.conservativeResize(num_rows, num_cols);
}
} /* namespace gpr */
