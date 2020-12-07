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
     * \brief Assemble matrix with repetitive rows based on provided set of coordinates \e R.
     *
     * This function mimics the following MATAB code: \b
     * [N_im,D] = size(R) \b [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]
     * The last column in the new matrix consists of integer indices.
     *
     * \note The new matrix will have size(R, 2) + 1 columns, and (size(R, 2) + 1) * size(R, 1)  rows.
     *
     * @param R Original set of coordinates
     * @param R_mod Matrix assembled based on \e R
     */
    inline void assembleMatrixOfRepetitiveCoordinates(const gpr::Coord& R,
                                                      gpr::Coord& R_mod)
    {
        // [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]
        Index_t N_im = R.getNi();

        R_mod.resize(R.getNi() * (R.getNj() + 1), R.getNj() + 1);

        for (Index_t i = 0; i < R_mod.getNi(); ++i) {
            for (Index_t j = 0; j < R_mod.getNj() - 1; ++j) {
                R_mod(i, j) = R(i % N_im, j);
            }
        }

        Index_t counter = 0;
        for (Index_t i = 0; i < R_mod.getNi(); ++i) {
            R_mod(i, R_mod.getNj() - 1) = counter;
            if (i % N_im) ++counter;
        }
    }

    /**
     * \brief Simple replica of the repmat from MATLAB.
     * \b repmat(ref_value, Ni, Nj)
     */
    template <typename D, template <typename> class T>
    inline void repmat(const Index_t Ni, const Index_t Nj, const D value,
                       T<D>& field)
    {
        field.resize(Ni, Nj);
        field.set(value);
    }
};
}  // namespace aux

#endif /* AdditionalFunctionality_h */
