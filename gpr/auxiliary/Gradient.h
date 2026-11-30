// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * Gradient.h
 *
 *  Created on: 20 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_GRADIENT_H_
#define GPR_GRADIENT_H_

#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"

namespace aux {

/**
 * @brief Methods to calculate gradients (derivatives) with respect to different
 * directions.
 */
class Gradient {
public:
    Gradient() { }
    virtual ~Gradient() { }

    // Each pushed D1/D2/D12 block belongs to one requested coordinate.
    // calculateDerivativesSameDim and calculateDerivativesDiffDim clear
    // those matrices at the start of every coordinate, then add that
    // coordinate's pairs. The pair-type matrices are not stored per
    // coordinate: after a call that names several coordinates they hold
    // the sum of those coordinates.

    /**
     * @brief Evaluate gradient of covariance function with respect to both
     * input variables x and x2 (in same dimension).
     *
     * The \e first member of \e derivatives will contain a vector of fields for
     * every derivative calculated for \e x (analog of D1). The \e second member
     * of \e derivatives will contain derivatives calculated for active
     * pairtypes.
     * @warning derivatives_pt sums every coordinate named in @p dims.
     *          derivatives.D1/D2/D12 hold one block per coordinate.
     *
     * @param x1 Matrix of gpr::Coordinates
     * @param x2 Matrix of gpr::Coordinates
     * @param conf_info Configuration data for the GP model
     * @param lengthScale Length-scale
     * @param dims Derivative dimensions evaluated for both inputs
     * @param calc_options Determines which derivative to calculate (D1, D2,
     * D12)
     * @param derivatives Output derivative fields (one block per coordinate)
     * @param derivatives_pt Output derivatives for active pair types
     */
    void calculateDerivativesSameDim(
        const gpr::Coord& x1, const gpr::Coord& x2,
        const gpr::AtomsConfiguration& conf_info,
        const gpr::FieldMatrixd& lengthScale, const gpr::FieldMatrixIdx& dims,
        uint8_t calc_options,
        gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives,
        gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt);

    /// Same radius convention as Distance::setFarFieldRadius.
    /// @param radius Far-field radius.
    void setFarFieldRadius(double radius);
    [[nodiscard]] double farFieldRadius() const
    {
        return far_field_radius_;
    }

    /**
     * @brief Evaluate gradient of covariance function, of which has been taken
     * partial derivatives with respect to both input variables x and x2 with
     * respect to parameters (if specified).
     *
     * @warning derivatives_pt sums every coordinate pair named by
     *          @p dims1 and @p dims2. derivatives.D1/D2/D12 hold one
     *          block per pair.
     *
     * @param x1 Matrix of gpr::Coordinates
     * @param x2 Matrix of gpr::Coordinates
     * @param conf_info Configuration data for the GP model
     * @param lengthScale Length-scale
     * @param dims1 Coordinate-dimension indices differentiated in @p x1.
     * @param dims2 Coordinate-dimension indices differentiated in @p x2.
     * @param calc_options General type of the options to be calculated
     * @param direction_x2 Direction for the derivative calculation for \e x2
     * field.
     * @param derivatives Field of derivatives calculated at each \e dims
     *                    (one block per coordinate)
     * @param derivatives_pt Field of pairtype derivatives
     */
    void calculateDerivativesDiffDim(
        const gpr::Coord& x1, const gpr::Coord& x2,
        const gpr::AtomsConfiguration& conf_info,
        const gpr::FieldMatrixd& lengthScale, const gpr::FieldMatrixIdx& dims1,
        const gpr::FieldMatrixIdx& dims2, const uint8_t calc_options,
        const uint8_t direction_x2,
        gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives,
        gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt);

private:
    double far_field_radius_ = 0.0;

    /**
     * @brief Calculate derivative
     *
     * This function calculates derivative in the following form:
     * \f[
     *      res = -4 / l^2 val1 val2
     * \f]
     * where $l$ is the length-scale.
     *
     * @param lengtScale2_rec Value of the reciprocal squared length-scale
     * @param val1 First value
     * @param val2 Second value
     * @return
     */
    // Inlined here so the gradient hot path (called billions of times per
    // PET-MAD optimize via evaluateValueInDerivativeField below) can elide
    // the cross-translation-unit function call. Cachegrind on synthetic
    // n_obs=200 attributed 0.4% Ir + ~120M instructions to this trivial
    // 4-multiply expression alone.
    static inline double calculateDerivative(const double lengtScale2_rec,
                                             const double val1,
                                             const double val2)
    {
        return -4. * lengtScale2_rec * val1 * val2;
    }

    /**
     * @brief Evaluates the derivative between two values.
     *
     * This function adds the calculated derivative to the field \e D and
     * subtracts the derivative from the \e pt-th field of \e D_pt.
     *
     * @param at Row and column in the field of derivatives
     * @param calc_options General type of the options to be calculated
     * @param field_type Type of the field to be allocated (D1, D2, D12)
     * @param lengtScale2_rec Value of the reciprocal squared length-scale
     * @param pt Pairtype
     * @param val1 First value
     * @param val2 Second value
     * @param D Field of derivatives
     * @param D_pt Field of pairtype derivatives
     */
    // Inlined here: cachegrind attributed 4.7% Ir to this function with
    // 1.3 billion calls during a single-rank synthetic n_obs=200 train.
    // Out-of-line in Gradient.cpp the compiler could not inline across the
    // translation-unit boundary; bringing the body into the header lets
    // every callsite (the inner (n,m) accumulation loop in
    // calculateGradientBetweenMovingAtoms / MovingAndFrozen) elide the
    // function-call overhead and constant-fold the calc_options branch.
    static inline void evaluateValueInDerivativeField(
        const gpr::Pair<Eigen::Index>& at, const uint8_t calc_options,
        const uint8_t field_type, const double lengtScale2_rec,
        const gpr::Index_t pt, const double val1, const double val2,
        gpr::FieldMatrixd& D, std::vector<gpr::FieldMatrixd>& D_pt)
    {
        if (calc_options & field_type) {
            const double deriv_ij =
                calculateDerivative(lengtScale2_rec, val1, val2);
            // += sums the atom pairs of the coordinate currently being
            // assembled. The caller clears D before that coordinate.
            D(at.first, at.second) += deriv_ij;
            // The _pt field is allocated when the corresponding bit shifted
            // four positions to the left is set in calc_options.
            if (calc_options & (field_type << 4))
                D_pt[pt](at.first, at.second) -= deriv_ij;
        }
    }

    /**
     * @brief Calculate gradient between moving atoms
     *
     * @note x2-dependent inverse distances and derivative terms are
     *       pre-computed into vectors before the x1 loop, reducing the
     *       inner loop from O(n1 * n2) to O(n1 + n2) coordinate extractions
     *       per atom pair.
     *
     * @param x1 Matrix of gpr::Coordinates
     * @param x2 Matrix of gpr::Coordinates
     * @param conf_info Configuration data for the GP model
     * @param lengthScale Length-scale
     * @param direction_x1 Direction of the derivative for the \e x1 field
     * @param direction_x2 Direction of the derivative for the \e x2 field
     * @param ind Matrix indices at which the result is stored
     * @param calc_options General type of the options to be calculated
     * @param derivatives Field of derivatives calculated at each \e dims
     * @param derivatives_pt Field of pairtype derivatives
     * @param invr2_scratch Scratch storage for precomputed inverse squared
     *                      distances
     * @param deriv2_scratch Scratch storage for precomputed second derivatives
     */
    void calculateGradientBetweenMovingAtoms(
        const gpr::Coord& x1, const gpr::Coord& x2,
        const gpr::AtomsConfiguration& conf_info,
        const gpr::FieldMatrixd& lengthScale, const gpr::Index_t direction_x1,
        const gpr::Index_t direction_x2, const gpr::Indices2D& ind,
        uint8_t calc_options, gpr::Derivatives<gpr::FieldMatrixd*> derivatives,
        gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt,
        std::vector<double>& invr2_scratch,
        std::vector<double>& deriv2_scratch);

    /**
     * @brief Calculate gradient between moving and frozen atoms
     *
     * @note Same pre-computation pattern as
     * calculateGradientBetweenMovingAtoms: x2-dependent quantities are computed
     * once before the x1 loop.
     *
     * @param x1 Matrix of gpr::Coordinates
     * @param x2 Matrix of gpr::Coordinates
     * @param conf_info Configuration data for the GP model
     * @param lengthScale Length-scale
     * @param direction_x1 Direction of the derivative for the \e x1 field
     * @param direction_x2 Direction of the derivative for the \e x2 field
     * @param ind Matrix indices at which the result is stored
     * @param calc_options General type of the options to be calculated
     * @param derivatives Field of derivatives calculated at each \e dims
     * @param derivatives_pt Field of pairtype derivatives
     * @param invr2_scratch Scratch storage for precomputed inverse squared
     *                      distances
     * @param deriv2_scratch Scratch storage for precomputed second derivatives
     */
    void calculateGradientBetweenMovingAndFrozenAtoms(
        const gpr::Coord& x1, const gpr::Coord& x2,
        const gpr::AtomsConfiguration& conf_info,
        const gpr::FieldMatrixd& lengthScale, const gpr::Index_t direction_x1,
        const gpr::Index_t direction_x2, const gpr::Indices2D& ind,
        uint8_t calc_options, gpr::Derivatives<gpr::FieldMatrixd*> derivatives,
        gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt,
        std::vector<double>& invr2_scratch,
        std::vector<double>& deriv2_scratch);

    void accumulateFarFieldDerivatives(
        const gpr::Coord& x1, const gpr::Coord& x2,
        const gpr::AtomsConfiguration& conf_info,
        const gpr::FieldMatrixd& lengthScale, gpr::Index_t moving,
        gpr::Index_t direction_x1, gpr::Index_t direction_x2,
        uint8_t calc_options, gpr::FieldMatrixd& D1, gpr::FieldMatrixd& D2,
        gpr::FieldMatrixd& D12,
        gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt) const;

    /**
     * @brief Resize derivative field and filed of pairtype derivatives.
     *
     * @param x1 Matrix of gpr::Coordinates
     * @param x2 Matrix of gpr::Coordinates
     * @param conf_info Configuration data for the GP model
     * @param calc_options General type of the options to be calculated
     * @param field_type Type of the field to be allocated (D1, D2, D12)
     * @param D Allocated field of derivatives
     * @param D_pt Allocated field of pairtype derivatives
     */
    void resizeDerivativeFields(const gpr::Coord& x1, const gpr::Coord& x2,
                                const gpr::AtomsConfiguration& conf_info,
                                const uint8_t calc_options,
                                const uint8_t field_type, gpr::FieldMatrixd& D,
                                std::vector<gpr::FieldMatrixd>& D_pt);

    /**
     * @brief Append field \e D to vector of fields \e D_vec.
     *
     * @param calc_options General type of the options to be calculated
     * @param field_type Type of the field to be allocated (D1, D2, D12)
     * @param D Field of derivatives
     * @param D_vec Vector of fields of derivatives
     */
    void pushBackDerivativeField(const uint8_t calc_options,
                                 const uint8_t field_type, gpr::FieldMatrixd& D,
                                 std::vector<gpr::FieldMatrixd>& D_vec);
};

} /* namespace aux */

#endif /* GPR_GRADIENT_H_ */
