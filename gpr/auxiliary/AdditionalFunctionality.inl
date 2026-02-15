// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

//
//  AdditionalFunctionality.inl
//  gpr_dimer
//
//  Created by Maxim Masterov on 21/01/2021.
//

#ifndef AdditionalFunctionality_inl
#define AdditionalFunctionality_inl

namespace aux {

inline void AuxiliaryFunctionality::assembleMatrixOfRepetitiveCoordinates(
    const gpr::Coord& coord, gpr::EigenMatrix& matrix, Eigen::VectorXd& ind)
{
    // [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]
    Eigen::Index N_im = coord.rows();

    matrix.resize(coord.rows() * (coord.cols() + 1), coord.cols() + 1);
    ind.resize(coord.rows() * (coord.cols() + 1));

    for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
        for (Eigen::Index j = 0; j < matrix.cols() - 1; ++j) {
            matrix(i, j) = coord(i % N_im, j);
        }
    }

    Eigen::Index counter = 0;
    for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
        matrix(i, matrix.cols() - 1) = counter;
        ind(i) = counter;
        if (((i + 1) % N_im) == 0 || N_im == 1) ++counter;
    }
}

inline void AuxiliaryFunctionality::assembleVectorFromEnergyAndGradient(
    const gpr::Observation& observation, Eigen::VectorXd& vector)
{
    Eigen::Index counter = 0;

    vector.resize(observation.E.size() + observation.G.size());

    for (Eigen::Index n = 0; n < observation.E.size(); ++n)
        vector(counter++) = *(observation.E.data() + n);

    for (Eigen::Index j = 0; j < observation.G.cols(); ++j) {
        for (Eigen::Index i = 0; i < observation.G.rows(); ++i) {
            vector(counter++) = observation.G(i, j);
        }
    }
}

template <typename D, template <typename> class T>
inline void AuxiliaryFunctionality::repmatConst(const gpr::Index_t Ni,
                                                const gpr::Index_t Nj,
                                                const D value, T<D>& field)
{
    field.resize(Ni, Nj);
    field.setConstant(value);
}

} /* namespace aux */

#endif /* AdditionalFunctionality_inl */
