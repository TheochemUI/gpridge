// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * Gradient.cpp
 *
 *  Created on: 20 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Gradient.h"

namespace aux {

double Gradient::calculateDerivative(const double lengtScale2_rec,
                                     const double val1, const double val2)
{
    return -4. * lengtScale2_rec * val1 * val2;
}

void Gradient::resizeDerivativeFields(const gpr::Coord& x1,
                                      const gpr::Coord& x2,
                                      const gpr::AtomsConfiguration& conf_info,
                                      const uint8_t calc_options,
                                      const uint8_t field_type,
                                      gpr::FieldMatrixd& D,
                                      std::vector<gpr::FieldMatrixd>& D_pt)
{
    D.resize(x1.rows(), x2.rows());
    D.setZero();
    D_pt.clear();
    if (calc_options & field_type) {
        D_pt.resize(conf_info.n_pt, D);
    }
}

void Gradient::evaluateValueInDerivativeField(
    const gpr::Pair<Eigen::Index>& at, const uint8_t calc_options,
    const uint8_t field_type, const double lengtScale2_rec,
    const gpr::Index_t pt, const double val1, const double val2,
    gpr::FieldMatrixd& D, std::vector<gpr::FieldMatrixd>& D_pt)
{
    if (calc_options & field_type) {
        double deriv_ij = calculateDerivative(lengtScale2_rec, val1, val2);
        D(at.first, at.second) += deriv_ij;

        // Shift field type by 4 bits to the left to see if X_pt field
        // should be allocated
        if (calc_options & (field_type << 4))
            D_pt[pt](at.first, at.second) -= deriv_ij;
    }
}

void Gradient::pushBackDerivativeField(const uint8_t calc_options,
                                       const uint8_t field_type,
                                       gpr::FieldMatrixd& D,
                                       std::vector<gpr::FieldMatrixd>& D_vec)
{
    if (calc_options & field_type) D_vec.push_back(D);
}

void Gradient::calculateGradientBetweenMovingAtoms(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthScale, const gpr::Index_t direction_x1,
    const gpr::Index_t direction_x2, const gpr::Indices2D& ind,
    uint8_t calc_options, gpr::Derivatives<gpr::FieldMatrixd*> derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives_pt,
    std::vector<double>& invr2, std::vector<double>& deriv2)
{
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();

    gpr::Index_t pt = conf_info.pairtype(conf_info.atoms_mov.type(0, ind.i),
                                         conf_info.atoms_mov.type(0, ind.j));

    double lengtScale2_rec =
        1. / (*(lengthScale.data() + pt) * *(lengthScale.data() + pt));

    // Pre-compute x2-dependent quantities outside the n-loop
    invr2.resize(n2);
    deriv2.resize(n2);
    for (Eigen::Index m = 0; m < n2; ++m) {
        double r_ij_2 =
            (gpr::coord::at(x2, m, ind.j) - gpr::coord::at(x2, m, ind.i))
                .norm();
        double r_ij_2_inv = 1.0 / r_ij_2;
        invr2[m] = r_ij_2_inv;
        deriv2[m] = (gpr::coord::at(x2, m, ind.i)(direction_x2) -
                     gpr::coord::at(x2, m, ind.j)(direction_x2)) *
                    r_ij_2_inv * r_ij_2_inv * r_ij_2_inv;
    }

    for (Eigen::Index n = 0; n < n1; ++n) {
        double r_ij_1 =
            (gpr::coord::at(x1, n, ind.j) - gpr::coord::at(x1, n, ind.i))
                .norm();
        double invr1 = 1.0 / r_ij_1;
        double deriv_x1 = (gpr::coord::at(x1, n, ind.i)(direction_x1) -
                           gpr::coord::at(x1, n, ind.j)(direction_x1)) *
                          invr1 * invr1 * invr1;
        for (Eigen::Index m = 0; m < n2; ++m) {
            double r_diff_rec = invr1 - invr2[m];

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D1,
                lengtScale2_rec, pt, deriv_x1, r_diff_rec, *derivatives.D1,
                derivatives_pt.D1);

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D2,
                lengtScale2_rec, pt, -r_diff_rec, deriv2[m], *derivatives.D2,
                derivatives_pt.D2);

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D12,
                lengtScale2_rec, pt, deriv_x1, deriv2[m], *derivatives.D12,
                derivatives_pt.D12);
        }
    }
}

void Gradient::calculateGradientBetweenMovingAndFrozenAtoms(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthScale, const gpr::Index_t direction_x1,
    const gpr::Index_t direction_x2, const gpr::Indices2D& ind,
    uint8_t calc_options, gpr::Derivatives<gpr::FieldMatrixd*> derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives_pt,
    std::vector<double>& invr2, std::vector<double>& deriv2)
{
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();

    gpr::Index_t pt =
        conf_info.pairtype(conf_info.atoms_mov.type(0, ind.i),
                           conf_info.atoms_froz_active.type(0, ind.j));

    double lengtScale2_rec =
        1. / (*(lengthScale.data() + pt) * *(lengthScale.data() + pt));

    Eigen::Vector3d froz_active_pos =
        gpr::coord::at(conf_info.atoms_froz_active.positions, 0, ind.j);
    double coord_x1 = froz_active_pos(direction_x1);
    double coord_x2 = froz_active_pos(direction_x2);

    // Pre-compute x2-dependent quantities outside the n-loop
    invr2.resize(n2);
    deriv2.resize(n2);
    for (Eigen::Index m = 0; m < n2; ++m) {
        Eigen::Vector3d x2_vec = gpr::coord::at(x2, m, ind.i);
        double r_ij_2 = (x2_vec - froz_active_pos).norm();
        double r_ij_2_rec = 1. / r_ij_2;
        invr2[m] = r_ij_2_rec;
        deriv2[m] = (x2_vec(direction_x2) - coord_x2) * r_ij_2_rec *
                    r_ij_2_rec * r_ij_2_rec;
    }

    for (Eigen::Index n = 0; n < n1; ++n) {
        Eigen::Vector3d x1_vec = gpr::coord::at(x1, n, ind.i);
        double r_ij_1 = (x1_vec - froz_active_pos).norm();
        double r_ij_1_rec = 1. / r_ij_1;
        double deriv_x1 = (x1_vec(direction_x1) - coord_x1) * r_ij_1_rec *
                          r_ij_1_rec * r_ij_1_rec;

        for (Eigen::Index m = 0; m < n2; ++m) {
            double r_diff_rec = r_ij_1_rec - invr2[m];

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D1,
                lengtScale2_rec, pt, deriv_x1, r_diff_rec, *derivatives.D1,
                derivatives_pt.D1);

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D2,
                lengtScale2_rec, pt, -r_diff_rec, deriv2[m], *derivatives.D2,
                derivatives_pt.D2);

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D12,
                lengtScale2_rec, pt, deriv_x1, deriv2[m], *derivatives.D12,
                derivatives_pt.D12);
        }
    }
}

void Gradient::calculateDerivativesSameDim(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthScale, const gpr::FieldMatrixIdx& dims,
    uint8_t calc_options,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives_pt)
{
    gpr::FieldMatrixd D1;
    gpr::FieldMatrixd D2;
    gpr::FieldMatrixd D12;
    std::vector<double> invr2_scratch;
    std::vector<double> deriv2_scratch;
    Eigen::Index N_mov = conf_info.atoms_mov.type.cols();
    Eigen::Index N_fro = conf_info.atoms_froz_active.type.cols();

    derivatives.D1.clear();
    derivatives.D2.clear();
    derivatives.D12.clear();
    if (calc_options & OptionsForGradCalculation::D1)
        derivatives.D1.reserve(dims.size());
    if (calc_options & OptionsForGradCalculation::D2)
        derivatives.D2.reserve(dims.size());
    if (calc_options & OptionsForGradCalculation::D12)
        derivatives.D12.reserve(dims.size());

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D1_pt, D1,
                           derivatives_pt.D1);

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D2_pt, D2,
                           derivatives_pt.D2);

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D12_pt, D12,
                           derivatives_pt.D12);

    for (Eigen::Index dim_counter = 0; dim_counter < dims.size();
         ++dim_counter) {
        gpr::Index_t i_dim = *(dims.data() + dim_counter);
        gpr::Index_t i = ceil(i_dim / 3.) - 1;
        gpr::Index_t xyz = i_dim - i * 3 - 1;

        // Gradient between moving atoms
        if (N_mov > 1) {
            for (Eigen::Index j = 0; j < N_mov; ++j) {
                if (i != j) {
                    calculateGradientBetweenMovingAtoms(
                        x1, x2, conf_info, lengthScale, xyz, xyz, {i, j},
                        calc_options, {&D1, &D2, &D12}, derivatives_pt,
                        invr2_scratch, deriv2_scratch);
                }
            }
        }

        // Gradient from moving atoms to active frozen atoms
        if (N_fro > 0) {
            for (Eigen::Index j = 0; j < N_fro; ++j) {
                calculateGradientBetweenMovingAndFrozenAtoms(
                    x1, x2, conf_info, lengthScale, xyz, xyz, {i, j},
                    calc_options, {&D1, &D2, &D12}, derivatives_pt,
                    invr2_scratch, deriv2_scratch);
            }
        }

        pushBackDerivativeField(calc_options, OptionsForGradCalculation::D1, D1,
                                derivatives.D1);

        pushBackDerivativeField(calc_options, OptionsForGradCalculation::D2, D2,
                                derivatives.D2);

        pushBackDerivativeField(calc_options, OptionsForGradCalculation::D12,
                                D12, derivatives.D12);
    }
}

void Gradient::calculateDerivativesDiffDim(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthScale, const gpr::FieldMatrixIdx& dims1,
    const gpr::FieldMatrixIdx& dims2, const uint8_t calc_options,
    [[maybe_unused]] const uint8_t direction_x2,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives_pt)
{
    gpr::FieldMatrixd D1;
    gpr::FieldMatrixd D2;
    gpr::FieldMatrixd D12;
    std::vector<double> invr2_scratch;
    std::vector<double> deriv2_scratch;
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();
    Eigen::Index N_mov = conf_info.atoms_mov.type.cols();
    Eigen::Index N_fro = conf_info.atoms_froz_active.type.cols();
    const Eigen::Index n_cross_terms = dims1.size() * dims2.size();

    D1.resize(n1, n2);
    D1.setZero();
    D2.resize(n1, n2);
    D2.setZero();
    D12.resize(n1, n2);
    D12.setZero();

    derivatives.D1.clear();
    derivatives.D2.clear();
    derivatives.D12.clear();
    if (calc_options & OptionsForGradCalculation::D1)
        derivatives.D1.reserve(n_cross_terms);
    if (calc_options & OptionsForGradCalculation::D2)
        derivatives.D2.reserve(n_cross_terms);
    if (calc_options & OptionsForGradCalculation::D12)
        derivatives.D12.reserve(n_cross_terms);

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D1_pt, D1,
                           derivatives_pt.D1);

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D2_pt, D2,
                           derivatives_pt.D2);

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D12_pt, D12,
                           derivatives_pt.D12);

    for (Eigen::Index dim_counter_1 = 0; dim_counter_1 < dims1.size();
         ++dim_counter_1) {
        for (Eigen::Index dim_counter_2 = 0; dim_counter_2 < dims2.size();
             ++dim_counter_2) {
            gpr::Index_t i_dim_1 = *(dims1.data() + dim_counter_1);
            gpr::Index_t i_1 = ceil(i_dim_1 / 3.) - 1;
            gpr::Index_t i_dim_2 = *(dims2.data() + dim_counter_2);
            gpr::Index_t i_2 = ceil(i_dim_2 / 3.) - 1;
            gpr::Index_t xyz_1 = i_dim_1 - i_1 * 3 - 1;
            gpr::Index_t xyz_2 = i_dim_2 - i_2 * 3 - 1;
            gpr::Index_t i;

            if (i_1 != i_2) {
                i = i_1;
                if (N_mov > 1) {
                    for (Eigen::Index j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            calculateGradientBetweenMovingAtoms(
                                x1, x2, conf_info, lengthScale, xyz_1, xyz_1,
                                {i, j},
                                calc_options &
                                    (OptionsForGradCalculation::D1 |
                                     OptionsForGradCalculation::D1_pt),
                                {&D1, &D2, &D12}, derivatives_pt,
                                invr2_scratch, deriv2_scratch);
                        }
                    }
                }

                if (N_fro > 0) {
                    for (Eigen::Index j = 0; j < N_fro; ++j) {
                        calculateGradientBetweenMovingAndFrozenAtoms(
                            x1, x2, conf_info, lengthScale, xyz_1, xyz_1,
                            {i, j},
                            calc_options & (OptionsForGradCalculation::D1 |
                                            OptionsForGradCalculation::D1_pt),
                            {&D1, &D2, &D12}, derivatives_pt, invr2_scratch,
                            deriv2_scratch);
                    }
                }

                i = i_2;
                if (N_mov > 1) {
                    for (Eigen::Index j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            calculateGradientBetweenMovingAtoms(
                                x1, x2, conf_info, lengthScale, xyz_2, xyz_2,
                                {i, j},
                                calc_options &
                                    (OptionsForGradCalculation::D2 |
                                     OptionsForGradCalculation::D2_pt),
                                {&D1, &D2, &D12}, derivatives_pt,
                                invr2_scratch, deriv2_scratch);
                        }
                    }
                }

                if (N_fro > 0) {
                    for (Eigen::Index j = 0; j < N_fro; ++j) {
                        calculateGradientBetweenMovingAndFrozenAtoms(
                            x1, x2, conf_info, lengthScale, xyz_2, xyz_2,
                            {i, j},
                            calc_options & (OptionsForGradCalculation::D2 |
                                            OptionsForGradCalculation::D2_pt),
                            {&D1, &D2, &D12}, derivatives_pt, invr2_scratch,
                            deriv2_scratch);
                    }
                }

                calculateGradientBetweenMovingAtoms(
                    x1, x2, conf_info, lengthScale, xyz_1, xyz_2, {i_1, i_2},
                    calc_options & (OptionsForGradCalculation::D12 |
                                    OptionsForGradCalculation::D12_pt),
                    {&D1, &D2, &D12}, derivatives_pt, invr2_scratch,
                    deriv2_scratch);

                // We need to multiply D12 and D12_pt by -1, because
                // calculateGradientBetweenMovingAndFrozenAtoms function
                // evaluates gradient of x2 with opposite sign (according to the
                // Matlab code)
                for (Eigen::Index n = 0; n < D12.size(); ++n) {
                    *(D12.data() + n) *= -1;
                }

                if (calc_options & OptionsForGradCalculation::D12_pt) {
                    for (size_t n = 0; n < derivatives_pt.D12.size(); ++n) {
                        for (Eigen::Index m = 0;
                             m < derivatives_pt.D12[n].size(); ++m) {
                            *(derivatives_pt.D12[n].data() + m) *= -1.;
                        }
                    }
                }
            } else {
                i = i_1;

                if (N_mov > 1) {
                    for (Eigen::Index j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            calculateGradientBetweenMovingAtoms(
                                x1, x2, conf_info, lengthScale, xyz_1, xyz_2,
                                {i, j}, calc_options, {&D1, &D2, &D12},
                                derivatives_pt, invr2_scratch,
                                deriv2_scratch);
                        }
                    }
                }

                if (N_fro > 0) {
                    for (Eigen::Index j = 0; j < N_fro; ++j) {
                        calculateGradientBetweenMovingAndFrozenAtoms(
                            x1, x2, conf_info, lengthScale, xyz_1, xyz_2,
                            {i, j}, calc_options, {&D1, &D2, &D12},
                            derivatives_pt, invr2_scratch, deriv2_scratch);
                    }
                }
            }

            pushBackDerivativeField(calc_options, OptionsForGradCalculation::D1,
                                    D1, derivatives.D1);

            pushBackDerivativeField(calc_options, OptionsForGradCalculation::D2,
                                    D2, derivatives.D2);

            pushBackDerivativeField(calc_options,
                                    OptionsForGradCalculation::D12, D12,
                                    derivatives.D12);
        }
    }
}

} /* namespace aux */
