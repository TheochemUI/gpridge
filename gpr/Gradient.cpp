/*
 * Gradient.cpp
 *
 *  Created on: 20 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Gradient.h"
#include "Enums.h"

namespace gpr {

double Gradient::calculateDerivative(const double lengtScale2_rec,
        const double val1, const double val2) {

    return -4. * lengtScale2_rec * val1 * val2;
}

void Gradient::resizeDerivativeFields(const Coord& x1, const Coord& x2,
        const ConfInfo& conf_info, const uint8_t calc_options,
        const uint8_t field_type, Field<double>& D,
        std::vector<Field<double> >& D_pt) {

    D.resize(x1.getNi(), x2.getNi());
    if (calc_options & field_type) {
        for(Index_t pt = 0; pt < conf_info.n_pt; ++ pt)
            D_pt.push_back(D);
    }
}

void Gradient::evaluateValueInDerivativeField(const Pair<Index_t>& at,
        const uint8_t calc_options, const uint8_t field_type,
        const double lengtScale2_rec, const Index_t pt,
        const double val1, const double val2, Field<double>& D,
        std::vector<Field<double> >& D_pt) {

    if (calc_options & field_type) {
        double deriv_ij = calculateDerivative(lengtScale2_rec, val1, val2);
        D(at.first, at.second) += deriv_ij;

        // Shift field type by 4 bits to the left to see if X_pt field
        // should be allocated
        if (calc_options & (field_type << 4))
            D_pt[pt](at.first, at.second) -= deriv_ij;
    }
}

void Gradient::pushBackDerivative(const uint8_t calc_options,
        const uint8_t field_type, Field<double>& D,
        std::vector<Field<double> >& D_vec) {

    if (calc_options & field_type)
        D_vec.push_back(D);
}

void Gradient::calculateDerivativesX(const Coord& x1, const Coord& x2,
        const ConfInfo& conf_info, const Field<double>& lengthScale,
        const Field<Index_t>& dims,
        uint8_t calc_options,
        Derivatives<std::vector<Field<double> > >& derivatives,
        Derivatives<std::vector<Field<double> > >& derivatives_pt) {

    Field<double> D1;
    Field<double> D2;
    Field<double> D12;
    Index_t n1 = x1.getNi();
    Index_t n2 = x2.getNi();
    Index_t N_mov = conf_info.atomtype_mov.getNj();
    Index_t N_fro = conf_info.atomtype_fro.getNj();
    Field<double> s2;

    s2.resize(1, lengthScale.getSize());

    resizeDerivativeFields(x1, x2, conf_info,
                           calc_options, OptionsForGradCalculation::D1_pt,
                           D1,
                           derivatives_pt.D1);

    resizeDerivativeFields(x1, x2, conf_info,
                           calc_options, OptionsForGradCalculation::D2_pt,
                           D2,
                           derivatives_pt.D2);

    resizeDerivativeFields(x1, x2, conf_info,
                           calc_options, OptionsForGradCalculation::D12_pt,
                           D12,
                           derivatives_pt.D12);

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
                    double lengtScale2_rec = 1.
                            / (lengthScale[pt] * lengthScale[pt]);
                    for(Index_t n = 0; n < n1; ++n) {
                        double r_ij_1 = (x1.at(n, j) - x1.at(n, i)).length();
                        double deriv_x1 = (x1.at(n, i).x - x1.at(n, j).x)
                                / (r_ij_1 * r_ij_1 * r_ij_1);
                        for(Index_t m = 0; m < n2; ++m) {
                            double r_ij_2 = (x2.at(m, j) - x2.at(m, i)).length();
                            double r_diff_rec = (1. / r_ij_1 - 1. / r_ij_2);
                            double deriv_x2 = (x2.at(m, i).x - x2.at(m, j).x)
                                    / (r_ij_2 * r_ij_2 * r_ij_2);

                            evaluateValueInDerivativeField(
                                    {n, m},
                                    calc_options,
                                    OptionsForGradCalculation::D1,
                                    lengtScale2_rec,
                                    pt,
                                    deriv_x1,
                                    r_diff_rec,
                                    D1,
                                    derivatives_pt.D1);

                            evaluateValueInDerivativeField(
                                    {n, m},
                                    calc_options,
                                    OptionsForGradCalculation::D2,
                                    lengtScale2_rec,
                                    pt,
                                    -r_diff_rec,
                                    deriv_x2,
                                    D2,
                                    derivatives_pt.D2);

                            evaluateValueInDerivativeField(
                                    {n, m},
                                    calc_options,
                                    OptionsForGradCalculation::D12,
                                    lengtScale2_rec,
                                    pt,
                                    deriv_x1,
                                    deriv_x2,
                                    D12,
                                    derivatives_pt.D12);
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
                double lengtScale2_rec = 1.
                        / (lengthScale[pt] * lengthScale[pt]);
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1 =
                            (x1.at(n, i) - conf_info.conf_fro.at(0, j)).length();
                    double deriv_x1 = (x1.at(n, i).x
                            - conf_info.conf_fro.at(0, j).x)
                            / (r_ij_1 * r_ij_1 * r_ij_1);
                    for(Index_t m = 0; m < n2; ++m) {
                        double r_ij_2 = (x2.at(m, i)
                                - conf_info.conf_fro.at(0, j)).length();
                        double r_diff_rec = (1. / r_ij_1 - 1. / r_ij_2);
                        double deriv_x2 = (x2.at(m, i).x
                                - conf_info.conf_fro.at(0, j).x)
                                / (r_ij_2 * r_ij_2 * r_ij_2);

                        evaluateValueInDerivativeField(
                                {n, m},
                                calc_options,
                                OptionsForGradCalculation::D1,
                                lengtScale2_rec,
                                pt,
                                deriv_x1,
                                r_diff_rec,
                                D1,
                                derivatives_pt.D1);

                        evaluateValueInDerivativeField(
                                {n, m},
                                calc_options,
                                OptionsForGradCalculation::D2,
                                lengtScale2_rec,
                                pt,
                                -r_diff_rec,
                                deriv_x2,
                                D2,
                                derivatives_pt.D2);

                        evaluateValueInDerivativeField(
                                {n, m},
                                calc_options,
                                OptionsForGradCalculation::D12,
                                lengtScale2_rec,
                                pt,
                                deriv_x1,
                                deriv_x2,
                                D12,
                                derivatives_pt.D12);
                    }
                }
            }
        }


        pushBackDerivative(
                calc_options,
                OptionsForGradCalculation::D1,
                D1,
                derivatives.D1);

        pushBackDerivative(
                        calc_options,
                        OptionsForGradCalculation::D2,
                        D2,
                        derivatives.D2);

        pushBackDerivative(
                        calc_options,
                        OptionsForGradCalculation::D12,
                        D12,
                        derivatives.D12);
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
