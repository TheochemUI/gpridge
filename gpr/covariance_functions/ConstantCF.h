// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_GPCF_CONSTANT_H
#define GPR_GPCF_CONSTANT_H

#include <stdio.h>

#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"

namespace gpr {

/**
 * @brief Constant  covariance function.
 */
class ConstantCF {
public:
    ConstantCF();
    ~ConstantCF() { }

    /**
     * @brief Evaluate the log prior of covariance function parameters.
     *
     * @return Result
     */
    double calculateLogPrior();

    /**
     * @brief Evaluate gradient of the log prior with respect to the parameters.
     *
     * @return Result
     */
    FieldMatrixd calculateLogPriorGradient();

    /**
     * @brief The function takes a matrix x of input vectors and returns DKff,
     * the gradients of covariance matrix Kff = k(X,X2) with respect to th (cell
     * array with matrix elements).
     *
     * This is a mandatory subfunction used in gradient computations.
     *
     * @param x Configurations for the first covariance argument.
     * @param x2 Configurations for the second covariance argument.
     * @param DKff Output covariance-matrix derivatives with respect to the
     *             covariance hyperparameters.
     */
    void calculateGradOfCovMatrix(const Coord &x, Coord &x2,
                                  std::vector<FieldMatrixd> &DKff);

    /**
     * @brief Evaluate gradient of covariance function, of which has been taken
     * partial derivative with respect to x, with respect to parameters.
     *
     * @param x Configurations for the first covariance argument.
     * @param x2 Configurations for the second covariance argument.
     * @param dims Coordinate-dimension indices for the derivative observations.
     * @param DKff Output derivative-covariance blocks differentiated with
     *             respect to the covariance hyperparameters.
     */
    void calculateGradOfCovMatrixWithDerivatives(
        const Coord &x, Coord &x2, FieldMatrixIdx &dims,
        std::vector<FieldMatrixd> &DKff);

    /**
     * @brief Evaluate gradient of covariance function, of which has been taken
     * partial derivatives with respect to both input variables x, with respect
     * to parameters.
     *
     * Returns DKff, the gradients of derivative covariance matrix
     * dK(df,df)/dhyp = d(d^2 k(X1,X2)/dX1dX2)/dhyp with respect to the
     * parameters.
     *
     * @param x Configurations for the first covariance argument.
     * @param x2 Configurations for the second covariance argument.
     * @param dims1 Coordinate-dimension indices for derivatives with respect
     *              to the first input.
     * @param dims2 Coordinate-dimension indices for derivatives with respect
     *              to the second input.
     * @param DKff Output second-derivative covariance blocks differentiated
     *             with respect to the covariance hyperparameters.
     */
    void calculateGradOfCovMatrixWithDerivatives2(
        const Coord &x, Coord &x2, FieldMatrixIdx &dims1, FieldMatrixIdx &dims2,
        std::vector<FieldMatrixd> &DKff);

    /**
     * @brief Evaluate gradient of covariance function with respect to both
     * input variables x and x2 (in same dimension).
     *
     * Returns DKff, the gradients of twice derivatived covariance matrix
     * K(df,df) = dk(X1,X2)/dX1dX2 (cell array with matrix elements). Input
     * variable's dimensions are expected to be same.
     *
     * @param x Configurations for the first covariance argument.
     * @param x2 Configurations for the second covariance argument.
     * @param dims Coordinate-dimension indices for derivative observations.
     * @param DKff Output second-derivative covariance blocks.
     */
    void ginput2(const Coord &x, Coord &x2, FieldMatrixIdx &dims,
                 std::vector<FieldMatrixd> &DKff);

    /**
     * @brief  Evaluate gradient of covariance function with
     * respect to both input variables x and x2 (in
     * different dimensions).
     *
     * DKff = GPCF_CONSTANT_GINPUT3(GPCF, X, X2) takes a covariance
     * function structure GPCF, a matrix X of input vectors and
     * returns DKff, the gradients of twice derivatived covariance
     * matrix K(df,df) = dk(X1,X2)/dX1dX2 (cell array with matrix
     * elements). The derivative is calculated in multidimensional
     * problem between input's observation dimensions which are not
     * same. This subfunction is needed when using derivative
     * observations.
     *
     *
     * @param x Configurations for the first covariance argument.
     * @param x2 Configurations for the second covariance argument.
     * @param dims1 Coordinate-dimension indices for derivatives with respect
     *              to the first input.
     * @param dims2 Coordinate-dimension indices for derivatives with respect
     *              to the second input.
     * @param DKff Output second-derivative covariance blocks.
     */
    void ginput3(const Coord &x, Coord &x2, FieldMatrixIdx &dims1,
                 FieldMatrixIdx &dims2, std::vector<FieldMatrixd> &DKff);

    /**
     * @brief Evaluate gradient of covariance function with respect to x.
     * Simplified and faster version of constant_ginput, returns full matrices.
     *
     * Returns DKff, the gradients of covariance matrix Kff = k(X,X2) with
     * respect to X (whole matrix). This function is needed when using
     * derivative observations.
     *
     * @param x Configurations for the first covariance argument.
     * @param x2 Configurations for the second covariance argument.
     * @param dims Coordinate-dimension indices for derivatives with respect
     *             to the first input.
     * @param DKff Output covariance-derivative blocks.
     */
    void ginput4(const Coord &x, Coord &x2, FieldMatrixIdx &dims,
                 std::vector<FieldMatrixd> &DKff);

    /**
     * @brief Evaluate covariance matrix between two input vectors
     *
     *    C = GP_CONSTANT_COV(GP, TX, X) takes in covariance function
     *    of a Gaussian process GP and two matrixes TX and X that
     *    contain input vectors to GP. Returns covariance matrix C.
     *    Every element ij of C contains covariance between inputs i
     *    in TX and j in X. This is a mandatory subfunction used for
     *    example in prediction and energy computations.
     *
     * @param x Configurations supplying the rows of the covariance matrix.
     * @param x2 Configurations supplying the columns of the covariance matrix.
     * @param C Output covariance matrix between @p x and @p x2.
     */
    void calculateCovarianceMatrix(const Coord &x, Coord &x2, FieldMatrixd &C);

    /**
     * @brief Set the constSigma2 value.
     */
    inline void setConstSigma2(const double _constSigma2);

    /**
     * @brief Set  parameters of \e this covariance function using the provided
     * vector.
     * @param w Vector of hyperparameters
     */
    inline void setParameters(const Eigen::VectorXd &w);

    inline double getConstSigma2();
    [[nodiscard]] inline double getConstSigma2() const noexcept
    {
        return constSigma2;
    }

    /**
     * @brief Combine parameters of the covariance function into one Eigen
     * vector.
     */
    inline Eigen::VectorXd combineParameters();

private:
    double constSigma2;
};

} /* namespace gpr */

#include "ConstantCF.inl"

#endif /* GPR_GPCF_CONSTANT_H */
