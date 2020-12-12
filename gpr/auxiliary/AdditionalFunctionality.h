//
//  AdditionalFunctionality.h
//  gpr_dimer
//
//  Created by Maxim Masterov on 04/12/2020.
//

#ifndef AdditionalFunctionality_h
#define AdditionalFunctionality_h

#include "../../data_types/Coord.h"

namespace aux {
class AuxiliaryFunctionality {
public:
    AuxiliaryFunctionality() { }
    virtual ~AuxiliaryFunctionality() { }

    /**
     * \brief Assemble Eigen matrix with repetitive rows based on provided set
     * of coordinates \e R.
     *
     * This function mimics the following MATAB code:
     * \code{.m}
     * [N_im,D] = size(R);
     * matrix = [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)];
     * \endcode
     * The last column in the resulting \e matrix consists of repetitive integer
     * indices.
     *
     * \note The resulting \e matrix will have size [(size(R, 2) + 1) * size(R,
     * 1); size(R, 2) + 1].
     *
     * @param coord Original set of coordinates
     * @param matrix Matrix assembled using \e coord
     */
    inline void assembleMatrixOfRepetitiveCoordinates(const gpr::Coord& coord,
                                                      Eigen::MatrixXd& matrix)
    {
        // [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]
        Index_t N_im = coord.getNi();

        matrix.resize(coord.getNi() * (coord.getNj() + 1), coord.getNj() + 1);

        for (Index_t i = 0; i < matrix.rows(); ++i) {
            for (Index_t j = 0; j < matrix.cols() - 1; ++j) {
                matrix(i, j) = coord(i % N_im, j);
            }
        }

        Index_t counter = 0;
        for (Index_t i = 0; i < matrix.rows(); ++i) {
            matrix(i, matrix.cols() - 1) = counter;
            if (i % N_im) ++counter;
        }
    }

    /**
     * \brief Simple replica of the repmat from MATLAB.
     * \b repmat(ref_value, Ni, Nj)
     */
    template <typename D, template <typename> class T>
    inline void repmatConst(const Index_t Ni, const Index_t Nj, const D value,
                            T<D>& field)
    {
        field.resize(Ni, Nj);
        field.set(value);
    }
};
}  // namespace aux

#endif /* AdditionalFunctionality_h */
