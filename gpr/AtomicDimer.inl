/*
 * AtomicDimer.inl
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ATOMICDIMER_INL_
#define GPR_ATOMICDIMER_INL_

namespace gpr {

template <typename CovFunc>
void AtomicDimer::calculateGradientWithCovFunc(const Eigen::MatrixXd& x,
        const Eigen::VectorXd& ind_Ddim,
        const std::vector<double>& uDdim,
        const Eigen::VectorXd& b,
        const Eigen::MatrixXd& invC,
        CovFunc& cov_func,
        Field<double>& gdata,
        Field<double>& gprior) {

    std::vector<Field<double> > DKffa;
    Coord x_loc_0, x_loc_1, x_loc_2;
    std::vector<Eigen::MatrixXd> DKffc;
    Field<Index_t> dims1, dims2;
    Field<double> gprior_cf;

    // FIXME: check, currently we assume that ind_Ddim has pair of indices
    x_loc_0.resize(2, x.cols());
    x_loc_1.resize(2, x.cols());
    x_loc_2.resize(2, x.cols());

    dims1.resize(1, 1);
    dims2.resize(1, 1);

    cov_func.lpg(gprior_cf);
    gprior_cf *= -1.;

    gpr_model->extractCoordinatesByIndex(x, ind_Ddim, 0, x_loc_0);
    cov_func.cfg(x_loc_0, x_loc_0, DKffa);

    if (DKffa.size() != 0) {
        gdata.resize(DKffa.size());
        DKffc.resize(DKffa.size());
        for(Index_t elt = 0; elt < DKffa.size(); ++elt) {
            DKffc[elt].resize(x.rows(), x.rows());
            gpr_model->assignBlockToMatrix(ind_Ddim, 0, 0, DKffa[elt], DKffc[elt]);
        }

        for(Index_t n = 0; n < uDdim.size(); ++n) {
            std::vector<Field<double> > Kdf;
            std::vector<Field<double> > Kdf2;
            std::vector<Field<double> > D;

            dims1(0, 0) = uDdim[n];
            gpr_model->extractCoordinatesByIndex(x, ind_Ddim, uDdim[n], x_loc_1);

            // the blocks on the left side, below Kff
            cov_func.cfdg(x_loc_1, x_loc_0, dims1, Kdf);
            cov_func.cfdg2(x_loc_1, x_loc_1, dims1, dims1, D);

            for(Index_t elt = 0; elt < DKffa.size(); ++elt) {
                // DKffc{inp}(ind_Ddim==uDdim(u1),ind_Ddim==0) = Kdf{inp};
                gpr_model->assignBlockToMatrix(ind_Ddim, uDdim[n], 0, Kdf[elt],
                        DKffc[elt]);

                // DKffc{inp}(ind_Ddim==0,ind_Ddim==uDdim(u1)) = Kdf{inp}';
                gpr_model->assignBlockToMatrix(ind_Ddim, 0, uDdim[n], Kdf[elt],
                        DKffc[elt], true);

                // DKffc{inp}(ind_Ddim==uDdim(u1),ind_Ddim==uDdim(u1)) = D{inp};
                gpr_model->assignBlockToMatrix(ind_Ddim, uDdim[n], uDdim[n], D[elt],
                        DKffc[elt]);
            }

            for(Index_t m = n + 1; m < uDdim.size(); ++m) {
                dims2(0, 0) = uDdim[m];
                gpr_model->extractCoordinatesByIndex(x, ind_Ddim, uDdim[m], x_loc_2);
                cov_func.cfdg2(x_loc_1, x_loc_2, dims1, dims2, Kdf2);

                for(Index_t elt = 0; elt < DKffa.size(); ++elt) {
                    // DKffc{inp}(ind_Ddim==uDdim(u1),ind_Ddim==uDdim2(u2)) = Kdf2{inp};
                    gpr_model->assignBlockToMatrix(ind_Ddim, uDdim[n], uDdim[m],
                            Kdf2[elt], DKffc[elt]);

                    // DKffc{inp}(ind_Ddim==uDdim2(u2),ind_Ddim==uDdim(u1)) = Kdf2{inp}';
                    gpr_model->assignBlockToMatrix(ind_Ddim, uDdim[m], uDdim[n],
                            Kdf2[elt], DKffc[elt], true);
                }
            }
        }

        // Evaluate the gradient with respect to covariance function parameters
        for(Index_t elt = 0; elt < DKffa.size(); ++elt) {

            double Bdl = b.dot(DKffc[elt] * b);
            double Cdl = 0.;

            for(Index_t i = 0; i < invC.rows(); ++i) {
                for(Index_t j = 0; j < invC.cols(); ++j) {
                    Cdl += invC(i, j) * DKffc[elt](i, j);
                }
            }
            gdata(elt) = 0.5 * (Cdl - Bdl);
        }
        gprior.append(gprior_cf);
    }
}

}

#endif /* GPR_ATOMICDIMER_INL_ */
