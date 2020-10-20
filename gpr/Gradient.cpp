/*
 * Gradient.cpp
 *
 *  Created on: 20 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Gradient.h"

namespace gpr {

void Gradient::calculateDerivatives(const Coord& x1, const Coord& x2,
        const ConfInfo& conf_info, const Field<double>& lengthscale,
        const Field<Index_t>& dims, std::vector<Field<double> >& derivatives) {

    for(Index_t n = 0; n < dims.getSize(); ++ n) {
        Index_t i_dim = dims[n] - 1;
        Index_t i = ceil(i_dim / 3.);
        Field<double> D1;

        Index_t n1 = x1.getNi();
        Index_t n2 = x2.getNi();
        Index_t N_mov = conf_info.atomtype_mov.getNj();
        Index_t N_fro = conf_info.atomtype_fro.getNj();
        Field<double> s2;

        D1.resize(n1, n2);
        s2.resize(1, lengthscale.getSize());

        for(Index_t n = 0; n < s2.getSize(); ++n)
            s2[n] = 1. / (lengthscale[n] * lengthscale[n]);

        if (N_mov > 1) {
            for(Index_t j = 0; j < N_mov; ++j) {
                if (i != j) {
                    Index_t pt = conf_info.pairtype(
                            conf_info.atomtype_mov(0, i),
                            conf_info.atomtype_mov(0, j));
                    double s2_val = s2(0, pt);
                    for(Index_t n = 0; n < n1; ++n) {
                        double r_ij_1 = (x1.at(n, j) - x1.at(n, i)).length();
                        double derivative_x = (x1.at(n, i).x - x1.at(n, j).x)
                                / (r_ij_1 * r_ij_1 * r_ij_1);
                        for(Index_t m = 0; m < n2; ++m) {
                            double r_ij_2 = (x2.at(m, j) - x2.at(m, i)).length();
                            double deriv_ij = 0.;

                            deriv_ij = -4. * s2_val
                                    * (1. / r_ij_1 - 1. / r_ij_2);

                            deriv_ij *= derivative_x;
                            D1(n, m) += deriv_ij;
                        }
                    }
                }
            }
        }

        if (N_fro > 0) {
            for(Index_t j = 0; j < N_fro; ++j) {
                Index_t pt = conf_info.pairtype(
                        conf_info.atomtype_mov(0, i),
                        conf_info.atomtype_fro(0, j));
                double s2_val = s2(0, pt);
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 =
                            (x1.at(n, i) - conf_info.conf_fro.at(0, j)).length();
                    double derivative_x = (x1.at(n, i).x
                            - conf_info.conf_fro.at(0, j).x)
                            / (r_ij_1 * r_ij_1 * r_ij_1);
                    for(Index_t m = 0; m < n2; ++m) {
                        double r_ij_2 =
                                (x2.at(m, i) - conf_info.conf_fro.at(0, j)).length();
                        double deriv_ij = 0.;

                        deriv_ij = -4. * s2_val
                                * (1. / r_ij_1 - 1. / r_ij_2);

                        deriv_ij *= derivative_x;
                        D1(n, m) += deriv_ij;
                    }
                }
            }
        }

        derivatives.push_back(D1);
    }
}

void Gradient::calculateDerivatives_vec(const Coord& x1, const Coord& x2,
        const ConfInfo& conf_info, const Field<double>& lengthscale,
        const Field<Index_t>& dims, std::vector<Field<double> >& derivatives,
        std::vector<Field<double> >& derivatives_pt) {

    Field<double> D1;
    Index_t n1 = x1.getNi();
    Index_t n2 = x2.getNi();
    Index_t N_mov = conf_info.atomtype_mov.getNj();
    Index_t N_fro = conf_info.atomtype_fro.getNj();
    Field<double> s2;

    D1.resize(n1, n2);
    s2.resize(1, lengthscale.getSize());

    for(Index_t pt = 0; pt < conf_info.n_pt; ++ pt)
        derivatives_pt.push_back(D1);

    for(Index_t n = 0; n < dims.getSize(); ++ n) {
        Index_t i_dim = dims[n] - 1;
        Index_t i = ceil(i_dim / 3.);

        for(Index_t n = 0; n < s2.getSize(); ++n)
            s2[n] = 1. / (lengthscale[n] * lengthscale[n]);

        if (N_mov > 1) {
            for(Index_t j = 0; j < N_mov; ++j) {
                if (i != j) {
                    Index_t pt = conf_info.pairtype(
                            conf_info.atomtype_mov(0, i),
                            conf_info.atomtype_mov(0, j));
                    double s2_val = s2(0, pt);
                    for(Index_t n = 0; n < n1; ++n) {
                        double r_ij_1 = (x1.at(n, j) - x1.at(n, i)).length();
                        double derivative_x = (x1.at(n, i).x - x1.at(n, j).x)
                                / (r_ij_1 * r_ij_1 * r_ij_1);
                        for(Index_t m = 0; m < n2; ++m) {
                            double r_ij_2 = (x2.at(m, j) - x2.at(m, i)).length();
                            double deriv_ij = 0.;

                            deriv_ij = -4. * s2_val
                                    * (1. / r_ij_1 - 1. / r_ij_2);

                            deriv_ij *= derivative_x;
                            D1(n, m) += deriv_ij;
                            derivatives_pt[pt](n, m) -= deriv_ij;
                        }
                    }
                }
            }
        }

        if (N_fro > 0) {
            for(Index_t j = 0; j < N_fro; ++j) {
                Index_t pt = conf_info.pairtype(
                        conf_info.atomtype_mov(0, i),
                        conf_info.atomtype_fro(0, j));
                double s2_val = s2(0, pt);
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 =
                            (x1.at(n, i) - conf_info.conf_fro.at(0, j)).length();
                    double derivative_x = (x1.at(n, i).x
                            - conf_info.conf_fro.at(0, j).x)
                            / (r_ij_1 * r_ij_1 * r_ij_1);
                    for(Index_t m = 0; m < n2; ++m) {
                        double r_ij_2 =
                                (x2.at(m, i) - conf_info.conf_fro.at(0, j)).length();
                        double deriv_ij = 0.;

                        deriv_ij = -4. * s2_val
                                * (1. / r_ij_1 - 1. / r_ij_2);

                        deriv_ij *= derivative_x;
                        D1(n, m) += deriv_ij;
                        derivatives_pt[pt](n, m) -= deriv_ij;
                    }
                }
            }
        }

        derivatives.push_back(D1);
    }
}
} /* namespace gpr */
