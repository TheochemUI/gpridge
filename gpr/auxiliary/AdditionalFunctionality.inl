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
    const Eigen::Index N_im = coord.rows();
    const Eigen::Index D = coord.cols();
    const Eigen::Index total_rows = N_im * (D + 1);

    matrix.resize(total_rows, D + 1);
    ind.resize(total_rows);

    // Replicate coordinate block D+1 times and fill index column
    for (Eigen::Index blk = 0; blk <= D; ++blk) {
        matrix.block(blk * N_im, 0, N_im, D) = coord;
        matrix.block(blk * N_im, D, N_im, 1).setConstant(
            static_cast<double>(blk));
        ind.segment(blk * N_im, N_im).setConstant(static_cast<double>(blk));
    }
}

inline void AuxiliaryFunctionality::assembleVectorFromEnergyAndGradient(
    const gpr::Observation& observation, Eigen::VectorXd& vector)
{
    const auto E_size = observation.E.size();
    const auto G_rows = observation.G.rows();
    const auto G_cols = observation.G.cols();

    vector.resize(E_size + G_rows * G_cols);

    // Copy energy block (contiguous in memory)
    vector.head(E_size) =
        Eigen::Map<const Eigen::VectorXd>(observation.E.data(), E_size);

    // Copy gradient block in column-major order via Eigen Map
    Eigen::Map<Eigen::MatrixXd> G_dest(vector.data() + E_size, G_rows, G_cols);
    G_dest = observation.G;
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
