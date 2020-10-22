/*
 * Gradient.cpp
 *
 *  Created on: 20 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Gradient.h"

namespace gpr {

void Gradient::calculateDerivativesX(const Coord& x1, const Coord& x2,
        const ConfInfo& conf_info, const Field<double>& lengthScale,
        const Field<Index_t>& dims, std::vector<Field<double> >& derivatives) {

    Field<double> s2;
    Field<double> D1;
    Index_t n1 = x1.getNi();
    Index_t n2 = x2.getNi();
    Index_t N_mov = conf_info.atomtype_mov.getNj();
    Index_t N_fro = conf_info.atomtype_fro.getNj();

    D1.resize(n1, n2);
    s2.resize(1, lengthScale.getSize());

    for(Index_t n = 0; n < s2.getSize(); ++n)
        s2[n] = 1. / (lengthScale[n] * lengthScale[n]);

    for(Index_t dim_counter = 0; dim_counter < dims.getSize(); ++dim_counter) {
        Index_t i_dim = dims[dim_counter] - 1;
        Index_t i = ceil(i_dim / 3.);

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

void Gradient::calculateDerivativesX_vec(const Coord& x1, const Coord& x2,
        const ConfInfo& conf_info, const Field<double>& lengthScale,
        const Field<Index_t>& dims,
        Pair<std::vector<Field<double> > >& derivatives) {

    Field<double> D1;
    Index_t n1 = x1.getNi();
    Index_t n2 = x2.getNi();
    Index_t N_mov = conf_info.atomtype_mov.getNj();
    Index_t N_fro = conf_info.atomtype_fro.getNj();
    Field<double> s2;

    D1.resize(n1, n2);
    s2.resize(1, lengthScale.getSize());

    for(Index_t pt = 0; pt < conf_info.n_pt; ++ pt)
        derivatives.second.push_back(D1);

    for(Index_t dim_counter = 0; dim_counter < dims.getSize(); ++dim_counter) {
        Index_t i_dim = dims[dim_counter] - 1;
        Index_t i = ceil(i_dim / 3.);

        for(Index_t n = 0; n < s2.getSize(); ++n)
            s2[n] = 1. / (lengthScale[n] * lengthScale[n]);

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
                            derivatives.second[pt](n, m) -= deriv_ij;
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
                        derivatives.second[pt](n, m) -= deriv_ij;
                    }
                }
            }
        }

        derivatives.first.push_back(D1);
    }
}

void Gradient::calculateDerivativesX1X2(const Coord& x1, const Coord& x2,
        const ConfInfo& conf_info, const Field<double>& lengthScale,
        const Field<Index_t>& dims,
        Triplet<std::vector<Field<double> > >& derivatives) {

    Field<double> s2;
    Field<double> D1;
    Field<double> D2;
    Field<double> D12;
    Index_t n1 = x1.getNi();
    Index_t n2 = x2.getNi();
    Index_t N_mov = conf_info.atomtype_mov.getNj();
    Index_t N_fro = conf_info.atomtype_fro.getNj();

    D1.resize(n1, n2);
    D2.resize(n1, n2);
    D12.resize(n1, n2);
    s2.resize(1, lengthScale.getSize());

    for(Index_t n = 0; n < s2.getSize(); ++n)
        s2[n] = 1. / (lengthScale[n] * lengthScale[n]);

    for(Index_t dim_counter = 0; dim_counter < dims.getSize(); ++dim_counter) {
        Index_t i_dim = dims[dim_counter];
        Index_t i = ceil(i_dim / 3.) - 1;

        if (N_mov > 1) {
            for(Index_t j = 0; j < N_mov; ++j) {
                if (i != j) {
                    Index_t pt = conf_info.pairtype(
                            conf_info.atomtype_mov(0, i),
                            conf_info.atomtype_mov(0, j));
                    double s2_val = s2(0, pt);
                    double temp = -4. * s2_val;
                    for(Index_t n = 0; n < n1; ++n) {
                        double r_ij_1 = (x1.at(n, j) - x1.at(n, i)).length();
                        double temp_1 = (x1.at(n, i).x - x1.at(n, j).x)
                                / (r_ij_1 * r_ij_1 * r_ij_1);
                        for(Index_t m = 0; m < n2; ++m) {
                            double deriv_ij_1 = 0.;
                            double deriv_ij_2 = 0.;
                            double deriv_ij_12 = 0.;
                            double r_ij_2 = (x2.at(m, j) - x2.at(m, i)).length();
                            double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                            double temp_2 = (x2.at(m, i).x - x2.at(m, j).x)
                                    / (r_ij_2 * r_ij_2 * r_ij_2);

                            deriv_ij_1 = temp * temp_0 * temp_1;
                            deriv_ij_2 = -temp * temp_0 * temp_2;
                            deriv_ij_12 = temp * temp_1 * temp_2;

                            D1(n, m) += deriv_ij_1;
                            D2(n, m) += deriv_ij_2;
                            D12(n, m) += deriv_ij_12;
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
                double temp = -4. * s2_val;
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 =
                            (x1.at(n, i) - conf_info.conf_fro.at(0, j)).length();
                    double temp_1 = (x1.at(n, i).x
                            - conf_info.conf_fro.at(0, j).x)
                            / (r_ij_1 * r_ij_1 * r_ij_1);
                    for(Index_t m = 0; m < n2; ++m) {
                        double deriv_ij_1 = 0.;
                        double deriv_ij_2 = 0.;
                        double deriv_ij_12 = 0.;
                        double r_ij_2 = (x2.at(m, i)
                                - conf_info.conf_fro.at(0, j)).length();
                        double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                        double temp_2 = (x2.at(m, i).x
                                - conf_info.conf_fro.at(0, j).x)
                                / (r_ij_2 * r_ij_2 * r_ij_2);

                        deriv_ij_1 = temp * temp_0 * temp_1;
                        deriv_ij_2 = -temp * temp_0 * temp_2;
                        deriv_ij_12 = temp * temp_1 * temp_2;

                        D1(n, m) += deriv_ij_1;
                        D2(n, m) += deriv_ij_2;
                        D12(n, m) += deriv_ij_12;
                    }
                }
            }
        }

        derivatives.first.push_back(D1);
        derivatives.second.push_back(D2);
        derivatives.third.push_back(D12);
    }
}

void Gradient::calculateDerivativesX1X2DiffDim(const Coord& x1, const Coord& x2,
            const ConfInfo& conf_info, const Field<double>& lengthScale,
            const Field<Index_t>& dims1, const Field<Index_t>& dims2,
            Triplet<std::vector<Field<double> > >& derivatives) {

    Field<double> D1;
    Field<double> D2;
    Field<double> D12;
    Field<double> s2;
    Index_t n1 = x1.getNi();
    Index_t n2 = x2.getNi();
    Index_t N_mov = conf_info.atomtype_mov.getNj();
    Index_t N_fro = conf_info.atomtype_fro.getNj();

    D1.resize(n1, n2);
    D2.resize(n1, n2);
    D12.resize(n1, n2);
    s2.resize(1, lengthScale.getSize());

    for(Index_t n = 0; n < s2.getSize(); ++n)
        s2[n] = 1. / (lengthScale[n] * lengthScale[n]);

    for(Index_t dim_counter_1 = 0; dim_counter_1 < dims1.getSize(); ++dim_counter_1) {
        for(Index_t dim_counter_2 = 0; dim_counter_2 < dims2.getSize(); ++dim_counter_2) {
            Index_t i_dim_1 = dims1[dim_counter_1];
            Index_t i_1 = ceil(i_dim_1 / 3.) - 1;
            Index_t i_dim_2 = dims2[dim_counter_2];
            Index_t i_2 = ceil(i_dim_2 / 3.) - 1;

            Index_t i, j;

            if (i_1 != i_2) {
                i = i_1;

                if (N_mov > 1) {
                    for(Index_t j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            Index_t pt = conf_info.pairtype(
                                    conf_info.atomtype_mov(0, i),
                                    conf_info.atomtype_mov(0, j));
                            double s2_val = s2(0, pt);
                            double temp = -4. * s2_val;
                            for(Index_t n = 0; n < n1; ++n) {
                                double r_ij_1 =
                                        (x1.at(n, j) - x1.at(n, i)).length();
                                double temp_1 = (x1.at(n, i).x - x1.at(n, j).x)
                                        / (r_ij_1 * r_ij_1 * r_ij_1);
                                for(Index_t m = 0; m < n2; ++m) {
                                    double deriv_ij_1 = 0.;
                                    double r_ij_2 =
                                            (x2.at(m, j) - x2.at(m, i)).length();
                                    double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);

                                    deriv_ij_1 = temp * temp_0 * temp_1;

                                    D1(n, m) += deriv_ij_1;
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
                        double temp = -4. * s2_val;
                        for(Index_t n = 0; n < n1; ++n) {
                            double r_ij_1 = (x1.at(n, i)
                                    - conf_info.conf_fro.at(0, j)).length();
                            double temp_1 = (x1.at(n, i).x
                                    - conf_info.conf_fro.at(0, j).x)
                                    / (r_ij_1 * r_ij_1 * r_ij_1);
                            for(Index_t m = 0; m < n2; ++m) {
                                double deriv_ij_1 = 0.;
                                double r_ij_2 = (x2.at(m, i)
                                        - conf_info.conf_fro.at(0, j)).length();
                                double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);

                                deriv_ij_1 = temp * temp_0 * temp_1;

                                D1(n, m) += deriv_ij_1;
                            }
                        }
                    }
                }

                i = i_2;
                if (N_mov > 1) {
                    for(Index_t j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            Index_t pt = conf_info.pairtype(
                                    conf_info.atomtype_mov(0, i),
                                    conf_info.atomtype_mov(0, j));
                            double s2_val = s2(0, pt);
                            double temp = -4. * s2_val;
                            for(Index_t n = 0; n < n1; ++n) {
                                double r_ij_1 =
                                        (x1.at(n, j) - x1.at(n, i)).length();
                                for(Index_t m = 0; m < n2; ++m) {
                                    double deriv_ij_2 = 0.;
                                    double r_ij_2 =
                                            (x2.at(m, j) - x2.at(m, i)).length();
                                    double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                                    double temp_2 = (x2.at(m, i).y
                                            - x2.at(m, j).y)
                                            / (r_ij_1 * r_ij_1 * r_ij_1);
                                    deriv_ij_2 = -temp * temp_0 * temp_2;

                                    D2(n, m) += deriv_ij_2;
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
                        double temp = -4. * s2_val;
                        for(Index_t n = 0; n < n1; ++n) {
                            double r_ij_1 = (x1.at(n, i)
                                    - conf_info.conf_fro.at(0, j)).length();
                            for(Index_t m = 0; m < n2; ++m) {
                                double deriv_ij_2 = 0.;
                                double r_ij_2 = (x2.at(m, i)
                                        - conf_info.conf_fro.at(0, j)).length();
                                double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                                double temp_2 = (x2.at(m, i).y
                                        - conf_info.conf_fro.at(0, j).y)
                                        / (r_ij_2 * r_ij_2 * r_ij_2);

                                deriv_ij_2 = -temp * temp_0 * temp_2;

                                D2(n, m) += deriv_ij_2;
                            }
                        }
                    }
                }

                i = i_1;
                j = i_2;

                Index_t pt = conf_info.pairtype(conf_info.atomtype_mov(0, i),
                        conf_info.atomtype_fro(0, j));

                double s2_val = s2(0, pt);
                double temp = -4. * s2_val;
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 = (x1.at(n, j) - x1.at(n, i)).length();
                    double temp_1 = (x1.at(n, i).x - x1.at(n, j).x)
                            / (r_ij_1 * r_ij_1 * r_ij_1);
                    for(Index_t m = 0; m < n2; ++m) {
                        double deriv_ij_12 = 0.;
                        double r_ij_2 = (x2.at(m, j) - x2.at(m, i)).length();
                        double temp_2 = (x2.at(m, i).y - x2.at(m, j).y)
                                / (r_ij_2 * r_ij_2 * r_ij_2);

                        deriv_ij_12 = temp * temp_1 * temp_2;

                        D12(n, m) += deriv_ij_12;
                    }
                }
            }
            else {
                i = i_1;

                if (N_mov > 1) {
                    for(Index_t j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            Index_t pt = conf_info.pairtype(
                                    conf_info.atomtype_mov(0, i),
                                    conf_info.atomtype_mov(0, j));
                            double s2_val = s2(0, pt);
                            double temp = -4. * s2_val;
                            for(Index_t n = 0; n < n1; ++n) {
                                double r_ij_1 =
                                        (x1.at(n, j) - x1.at(n, i)).length();
                                double temp_1 = (x1.at(n, i).x - x1.at(n, j).x)
                                        / (r_ij_1 * r_ij_1 * r_ij_1);
                                for(Index_t m = 0; m < n2; ++m) {
                                    double deriv_ij_1 = 0.;
                                    double deriv_ij_2 = 0.;
                                    double deriv_ij_12 = 0.;
                                    double r_ij_2 =
                                            (x2.at(m, j) - x2.at(m, i)).length();
                                    double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                                    double temp_2 = (x2.at(m, i).y
                                            - x2.at(m, j).y)
                                            / (r_ij_2 * r_ij_2 * r_ij_2);

                                    deriv_ij_1 = temp * temp_0 * temp_1;
                                    deriv_ij_2 = -temp * temp_0 * temp_2;
                                    deriv_ij_12 = temp * temp_1 * temp_2;

                                    D1(n, m) += deriv_ij_1;
                                    D2(n, m) += deriv_ij_2;
                                    D12(n, m) += deriv_ij_12;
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
                        double temp = -4. * s2_val;
                        for(Index_t n = 0; n < n1; ++n) {
                            double r_ij_1 = (x1.at(n, i)
                                    - conf_info.conf_fro.at(0, j)).length();
                            double temp_1 = (x1.at(n, i).x
                                    - conf_info.conf_fro.at(0, j).x)
                                    / (r_ij_1 * r_ij_1 * r_ij_1);
                            for(Index_t m = 0; m < n2; ++m) {
                                double deriv_ij_1 = 0.;
                                double deriv_ij_2 = 0.;
                                double deriv_ij_12 = 0.;
                                double r_ij_2 = (x2.at(m, i)
                                        - conf_info.conf_fro.at(0, j)).length();
                                double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                                double temp_2 = (x2.at(m, i).y
                                        - conf_info.conf_fro.at(0, j).y)
                                        / (r_ij_2 * r_ij_2 * r_ij_2);

                                deriv_ij_1 = temp * temp_0 * temp_1;
                                deriv_ij_2 = -temp * temp_0 * temp_2;
                                deriv_ij_12 = temp * temp_1 * temp_2;

                                D1(n, m) += deriv_ij_1;
                                D2(n, m) += deriv_ij_2;
                                D12(n, m) += deriv_ij_12;
                            }
                        }
                    }
                }
            }
            derivatives.first.push_back(D1);
            derivatives.second.push_back(D2);
            derivatives.third.push_back(D12);
        }
    }
}

void Gradient::calculateDerivativesX1X2DiffDim_vec(const Coord& x1, const Coord& x2,
        const ConfInfo& conf_info, const Field<double>& lengthScale,
        const Field<Index_t>& dims1, const Field<Index_t>& dims2,
        Triplet<std::vector<Field<double> > >& derivatives,
        Triplet<std::vector<Field<double> > >& derivatives_pt) {

    Field<double> D1;
    Field<double> D2;
    Field<double> D12;
    Field<double> s2;
    Index_t n1 = x1.getNi();
    Index_t n2 = x2.getNi();
    Index_t N_mov = conf_info.atomtype_mov.getNj();
    Index_t N_fro = conf_info.atomtype_fro.getNj();

    D1.resize(n1, n2);
    D2.resize(n1, n2);
    D12.resize(n1, n2);
    s2.resize(1, lengthScale.getSize());

    for(Index_t pt = 0; pt < conf_info.n_pt; ++ pt) {
        derivatives_pt.first.push_back(D1);
        derivatives_pt.second.push_back(D1);
        derivatives_pt.third.push_back(D1);
    }

    for(Index_t n = 0; n < s2.getSize(); ++n)
        s2[n] = 1. / (lengthScale[n] * lengthScale[n]);

    for(Index_t dim_counter_1 = 0; dim_counter_1 < dims1.getSize(); ++dim_counter_1) {
        for(Index_t dim_counter_2 = 0; dim_counter_2 < dims2.getSize(); ++dim_counter_2) {
            Index_t i_dim_1 = dims1[dim_counter_1];
            Index_t i_1 = ceil(i_dim_1 / 3.) - 1;
            Index_t i_dim_2 = dims2[dim_counter_2];
            Index_t i_2 = ceil(i_dim_2 / 3.) - 1;

            Index_t i, j;

            if (i_1 != i_2) {
                i = i_1;

                if (N_mov > 1) {
                    for(Index_t j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            Index_t pt = conf_info.pairtype(
                                    conf_info.atomtype_mov(0, i),
                                    conf_info.atomtype_mov(0, j));
                            double s2_val = s2(0, pt);
                            double temp = -4. * s2_val;
                            for(Index_t n = 0; n < n1; ++n) {
                                double r_ij_1 =
                                        (x1.at(n, j) - x1.at(n, i)).length();
                                double temp_1 = (x1.at(n, i).x - x1.at(n, j).x)
                                        / (r_ij_1 * r_ij_1 * r_ij_1);
                                for(Index_t m = 0; m < n2; ++m) {
                                    double deriv_ij_1 = 0.;
                                    double r_ij_2 =
                                            (x2.at(m, j) - x2.at(m, i)).length();
                                    double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);

                                    deriv_ij_1 = temp * temp_0 * temp_1;

                                    D1(n, m) += deriv_ij_1;
                                    derivatives_pt.first[pt](n, m) -= deriv_ij_1;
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
                        double temp = -4. * s2_val;
                        for(Index_t n = 0; n < n1; ++n) {
                            double r_ij_1 = (x1.at(n, i)
                                    - conf_info.conf_fro.at(0, j)).length();
                            double temp_1 = (x1.at(n, i).x
                                    - conf_info.conf_fro.at(0, j).x)
                                    / (r_ij_1 * r_ij_1 * r_ij_1);
                            for(Index_t m = 0; m < n2; ++m) {
                                double deriv_ij_1 = 0.;
                                double r_ij_2 = (x2.at(m, i)
                                        - conf_info.conf_fro.at(0, j)).length();
                                double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);

                                deriv_ij_1 = temp * temp_0 * temp_1;

                                D1(n, m) += deriv_ij_1;
                                derivatives_pt.first[pt](n, m) -= deriv_ij_1;
                            }
                        }
                    }
                }

                i = i_2;
                if (N_mov > 1) {
                    for(Index_t j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            Index_t pt = conf_info.pairtype(
                                    conf_info.atomtype_mov(0, i),
                                    conf_info.atomtype_mov(0, j));
                            double s2_val = s2(0, pt);
                            double temp = -4. * s2_val;
                            for(Index_t n = 0; n < n1; ++n) {
                                double r_ij_1 =
                                        (x1.at(n, j) - x1.at(n, i)).length();
                                for(Index_t m = 0; m < n2; ++m) {
                                    double deriv_ij_2 = 0.;
                                    double r_ij_2 =
                                            (x2.at(m, j) - x2.at(m, i)).length();
                                    double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                                    double temp_2 = (x2.at(m, i).x
                                            - x2.at(m, j).x)
                                            / (r_ij_1 * r_ij_1 * r_ij_1);
                                    deriv_ij_2 = -temp * temp_0 * temp_2;

                                    D2(n, m) += deriv_ij_2;
                                    derivatives_pt.second[pt](n, m) -= deriv_ij_2;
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
                        double temp = -4. * s2_val;
                        for(Index_t n = 0; n < n1; ++n) {
                            double r_ij_1 = (x1.at(n, i)
                                    - conf_info.conf_fro.at(0, j)).length();
                            for(Index_t m = 0; m < n2; ++m) {
                                double deriv_ij_2 = 0.;
                                double r_ij_2 = (x2.at(m, i)
                                        - conf_info.conf_fro.at(0, j)).length();
                                double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                                double temp_2 = (x2.at(m, i).x
                                        - conf_info.conf_fro.at(0, j).x)
                                        / (r_ij_2 * r_ij_2 * r_ij_2);

                                deriv_ij_2 = -temp * temp_0 * temp_2;

                                D2(n, m) += deriv_ij_2;
                                derivatives_pt.second[pt](n, m) -= deriv_ij_2;
                            }
                        }
                    }
                }

                i = i_1;
                j = i_2;

                Index_t pt = conf_info.pairtype(conf_info.atomtype_mov(0, i),
                        conf_info.atomtype_fro(0, j));

                double s2_val = s2(0, pt);
                double temp = -4. * s2_val;
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 = (x1.at(n, j) - x1.at(n, i)).length();
                    double temp_1 = (x1.at(n, i).x - x1.at(n, j).x)
                            / (r_ij_1 * r_ij_1 * r_ij_1);
                    for(Index_t m = 0; m < n2; ++m) {
                        double deriv_ij_12 = 0.;
                        double r_ij_2 = (x2.at(m, j) - x2.at(m, i)).length();
                        double temp_2 = (x2.at(m, i).x - x2.at(m, j).x)
                                / (r_ij_2 * r_ij_2 * r_ij_2);

                        deriv_ij_12 = temp * temp_1 * temp_2;

                        D12(n, m) += deriv_ij_12;
                        derivatives_pt.third[pt](n, m) -= deriv_ij_12;
                    }
                }
            }
            else {
                i = i_1;

                if (N_mov > 1) {
                    for(Index_t j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            Index_t pt = conf_info.pairtype(
                                    conf_info.atomtype_mov(0, i),
                                    conf_info.atomtype_mov(0, j));
                            double s2_val = s2(0, pt);
                            double temp = -4. * s2_val;
                            for(Index_t n = 0; n < n1; ++n) {
                                double r_ij_1 =
                                        (x1.at(n, j) - x1.at(n, i)).length();
                                double temp_1 = (x1.at(n, i).x - x1.at(n, j).x)
                                        / (r_ij_1 * r_ij_1 * r_ij_1);
                                for(Index_t m = 0; m < n2; ++m) {
                                    double deriv_ij_1 = 0.;
                                    double deriv_ij_2 = 0.;
                                    double deriv_ij_12 = 0.;
                                    double r_ij_2 =
                                            (x2.at(m, j) - x2.at(m, i)).length();
                                    double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                                    double temp_2 = (x2.at(m, i).x
                                            - x2.at(m, j).x)
                                            / (r_ij_2 * r_ij_2 * r_ij_2);

                                    deriv_ij_1 = temp * temp_0 * temp_1;
                                    deriv_ij_2 = -temp * temp_0 * temp_2;
                                    deriv_ij_12 = temp * temp_1 * temp_2;

                                    D1(n, m) += deriv_ij_1;
                                    D2(n, m) += deriv_ij_2;
                                    D12(n, m) += deriv_ij_12;

                                    derivatives_pt.first[pt](n, m)  -= deriv_ij_1;
                                    derivatives_pt.second[pt](n, m) -= deriv_ij_2;
                                    derivatives_pt.third[pt](n, m)  -= deriv_ij_12;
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
                        double temp = -4. * s2_val;
                        for(Index_t n = 0; n < n1; ++n) {
                            double r_ij_1 = (x1.at(n, i)
                                    - conf_info.conf_fro.at(0, j)).length();
                            double temp_1 = (x1.at(n, i).x
                                    - conf_info.conf_fro.at(0, j).x)
                                    / (r_ij_1 * r_ij_1 * r_ij_1);
                            for(Index_t m = 0; m < n2; ++m) {
                                double deriv_ij_1 = 0.;
                                double deriv_ij_2 = 0.;
                                double deriv_ij_12 = 0.;
                                double r_ij_2 = (x2.at(m, i)
                                        - conf_info.conf_fro.at(0, j)).length();
                                double temp_0 = (1. / r_ij_1 - 1. / r_ij_2);
                                double temp_2 = (x2.at(m, i).x
                                        - conf_info.conf_fro.at(0, j).x)
                                        / (r_ij_2 * r_ij_2 * r_ij_2);

                                deriv_ij_1 = temp * temp_0 * temp_1;
                                deriv_ij_2 = -temp * temp_0 * temp_2;
                                deriv_ij_12 = temp * temp_1 * temp_2;

                                D1(n, m) += deriv_ij_1;
                                D2(n, m) += deriv_ij_2;
                                D12(n, m) += deriv_ij_12;

                                derivatives_pt.first[pt](n, m)  -= deriv_ij_1;
                                derivatives_pt.second[pt](n, m) -= deriv_ij_2;
                                derivatives_pt.third[pt](n, m)  -= deriv_ij_12;
                            }
                        }
                    }
                }
            }
            derivatives.first.push_back(D1);
            derivatives.second.push_back(D2);
            derivatives.third.push_back(D12);
        }
    }
}
} /* namespace gpr */
