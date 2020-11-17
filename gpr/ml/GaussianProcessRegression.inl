/*
 * GaussianProcessRegression.inl
 *
 *  Created on: 17 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ML_GAUSSIANPROCESSREGRESSION_INL_
#define GPR_ML_GAUSSIANPROCESSREGRESSION_INL_

namespace gpr {

template <typename CovFunc>
void GaussianProcessRegression::applyCovarianceFunction(const Eigen::MatrixXd& x,
        const Eigen::VectorXd &ind_Ddim, const std::vector<double>& uDdim,
        CovFunc& cov_func, Eigen::MatrixXd& Ktemp) {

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

}

#endif /* GPR_ML_GAUSSIANPROCESSREGRESSION_INL_ */
