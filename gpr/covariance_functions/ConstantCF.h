#ifndef GPR_GPCF_CONSTANT_H
#define GPR_GPCF_CONSTANT_H

#include <stdio.h>

#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"

namespace gpr {

struct p {
    Field<double> constSigma2;
};

/**
 * \brief Constant  covariance function.
 */
class ConstantCF {
public:
    ConstantCF() { }
    ~ConstantCF() { }

    /**
     * \brief  Evaluate the log prior of covariance function parameters
     *	LP = GPCF_CONSTANT_LP(GPCF) takes a covariance function
     *	structure GPCF and returns log(p(th)), where th collects the
     *	parameters. This is a mandatory subfunction used for example
     *	in energy computations.
     *	See also
     *	    GPCF_CONSTANT_PAK, GPCF_CONSTANT_UNPAK, GPCF_CONSTANT_LPG, GP_E
     *	 Evaluate the prior contribution to the error. The parameters that
     *	 are sampled are from space W = log(w) where w is all the
     *	 "real" samples. On the other hand errors are evaluated in the
     *	 W-space so we need take into account also the Jacobian of
     *	 transformation W -> w = exp(W). See Gelman et al. (2013),
     *	 Bayesian Data Analysis, third edition, p. 21.
     *
     *  (Update: For now the function is left empty due to the uncalled if
     *condition.)
     *
     * @param lp
     */
    // lp()
    void evaluateLogPrior(double &lp);

    /**
     * \brief Evaluate gradient of the log prior with respect
     *               to the parameters.
     *  Description
     *    LPG = GPCF_CONSTANT_LPG(GPCF) takes a covariance function
     *    structure GPCF and returns LPG = d log (p(th))/dth, where th
     *    is the vector of parameters. This is a mandatory subfunction
     *    used for example in gradient computations.
     *
     *  See also
     *    GPCF_CONSTANT_PAK, GPCF_CONSTANT_UNPAK, GPCF_CONSTANT_LP, GP_G
     *
     * @param lpg
     */
    // lpg()
    void evaluateLogPriorGradient(Field<double> &lpg);

    /**
     * \brief
     *   The function takes covariance function structure GPCF, a matrix X of
     * input vectors and returns DKff, the gradients of covariance matrix Kff =
     * k(X,X) with respect to th (cell array with matrix elements). This is a
     * mandatory subfunction used in gradient computations.
     *
     *    This function takes a covariance function structure GPCF, a matrix X
     * of input vectors and returns DKff, the gradients of covariance matrix Kff
     * = k(X,X2) with respect to th (cell array with matrix elements). This
     * subfunction is needed when using sparse approximations (e.g. FIC).
     *
     *    DKff = GPCF_CONSTANT_CFG(GPCF, X, [], MASK)
     *    takes a covariance function structure GPCF, a matrix X of
     *    input vectors and returns DKff, the diagonal of gradients of
     *    covariance matrix Kff = k(X,X2) with respect to th (cell
     *    array with matrix elements). This subfunction is needed when
     *    using sparse approximations (e.g. FIC).
     *
     * @param x
     * @param x2
     * @param DKff
     */
    // used to be cfg
    void evaluateGradOfCovMatrix(Coord &x, Coord &x2,
                                 std::vector<Field<double>> &DKff);

    /**
     * \brief
     * Evaluate gradient of covariance function, of which has been taken partial
     * derivative with respect to x, with respect to parameters.
     *
     * DKff = GPCF_CONSTANT_CFDG(GPCF, X) takes a covariance function
     * structure GPCF, a matrix X of input vectors and returns
     * DKff, the gradients of derivatived covariance matrix
     * dK(df,f)/dhyp = d(d k(X,X)/dx)/dhyp, with respect to the
     * parameters
     *
     * Evaluate: DKff{1:m} = d Kff / d coeffSigma2
     * m is the dimension of inputs. If ARD is used, then multiple
     * coefficients. This subfunction is needed when using derivative
     * observations.
     *
     *
     *
     * @param x
     * @param x2
     * @param dims
     * @param DKff
     */
    // cfdg()
    void evaluateGradOfCovMatrixWithDerivatives(
        Coord &x, Coord &x2, Field<Index_t> &dims,
        std::vector<Field<double>> &DKff);

    /**
     * \brief
     * Evaluate gradient of covariance function, of
     * which has been taken partial derivatives with
     * respect to both input variables x, with respect
     * to parameters.
     *
     * DKff = GPCF_CONSTANT_CFDG2(GPCF, X) takes a covariance
     * function structure GPCF, a matrix X of input vectors and
     * returns DKff, the gradients of derivative covariance matrix
     * dK(df,df)/dhyp = d(d^2 k(X1,X2)/dX1dX2)/dhyp with respect to
     * the parameters
     * Evaluate: DKff{1:m} = d Kff / d coeffSigma
     * m is the dimension of inputs. If ARD is used, then multiple
     * lengthScales. This subfunction is needed when using derivative
     * observations.
     * NOTE: The functionality of this function seems to be modified in the
     * MATLAB code, check code.
     *
     *
     *
     * @param x
     * @param x2
     * @param dims1
     * @param dims2
     * @param DKff
     */
    // cfdg2()
    void evaluateGradOfCovMatrixWithDerivatives2(
        Coord &x, Coord &x2, Field<Index_t> &dims1, Field<Index_t> &dims2,
        std::vector<Field<double>> &DKff);

    /**
     * \brief
     * Evaluate gradient of covariance function with
     * respect to both input variables x and x2 (in
     * same dimension).
     *
     * DKff = GPCF_CONSTANT_GINPUT2(GPCF, X, X2) takes a covariance
     * function structure GPCF, a matrix X of input vectors and
     * returns DKff, the gradients of twice derivatived covariance
     * matrix K(df,df) = dk(X1,X2)/dX1dX2 (cell array with matrix
     * elements). Input variable's dimensions are expected to be
     * same. The function returns also DKff1 and DKff2 which are
     * parts of DKff and needed with CFDG2. DKff = DKff1 -
     * DKff2. This subfunction is needed when using derivative
     * observations.
     *
     * @param x
     * @param x2
     * @param dims
     * @param DKff
     */
    void ginput2(Coord &x, Coord &x2, Field<Index_t> &dims,
                 std::vector<Field<double>> &DKff);

    /**
     * \brief  Evaluate gradient of covariance function with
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
     * @param x
     * @param x2
     * @param dims1
     * @param dims2
     * @param DKff
     */
    void ginput3(Coord &x, Coord &x2, Field<Index_t> &dims1,
                 Field<Index_t> &dims2, std::vector<Field<double>> &DKff);

    /**
     * \brief
     * Evaluate gradient of covariance function with
     * respect to x. Simplified and faster version of
     * constant_ginput, returns full matrices.
     *
     * DKff = GPCF_CONSTANT_GINPUT4(GPCF, X) takes a covariance function
     * structure GPCF, a matrix X of input vectors and returns
     * DKff, the gradients of covariance matrix Kff = k(X,X) with
     * respect to X (whole matrix). This subfunction is needed when
     * using derivative observations.
     *
     * DKff = GPCF_CONSTANT_GINPUT4(GPCF, X, X2) takes a covariance
     * function structure GPCF, a matrix X of input vectors and
     * returns DKff, the gradients of covariance matrix Kff =
     * k(X,X2) with respect to X (whole matrix). This subfunction
     * is needed when using derivative observations.
     *
     * @param x
     * @param x2
     * @param dims
     * @param DKff
     */
    void ginput4(Coord &x, Coord &x2, Field<Index_t> &dims,
                 std::vector<Field<double>> &DKff);

    /**
     * \brief Evaluate covariance matrix between two input vectors
     *
     *    C = GP_CONSTANT_COV(GP, TX, X) takes in covariance function
     *    of a Gaussian process GP and two matrixes TX and X that
     *    contain input vectors to GP. Returns covariance matrix C.
     *    Every element ij of C contains covariance between inputs i
     *    in TX and j in X. This is a mandatory subfunction used for
     *    example in prediction and energy computations.
     *
     * @param x
     * @param x2
     * @param C
     */
    void evaluateCovarianceMatrix(Coord &x, Coord &x2, Field<double> &C);

    /**
     * \brief Set the constSigma2
     *
     * @param _constSigma2
     */
    inline void setConstSigma2(const double _constSigma2)
    {
        constSigma2 = _constSigma2;
    }

    /**
     * \brief Set the constSigma2prior
     *
     * @param _constSigma2prior
     */
    inline void setConstSigma2prior(const double _constSigma2prior)
    {
        constSigma2prior = _constSigma2prior;
    }

    /**
     * \brief Set the p_struct object
     *
     * @param _p_struct
     */
    inline void setPStruct(const Field<double> &_p_struct)
    {
        p_struct.constSigma2.resize(_p_struct.getSize());

        p_struct.constSigma2 = _p_struct;
    }

    /**
     * \brief Set  parameters of \e this covariance function using the provided
     * vector.
     * @param w Vector of parameters
     */
    inline void setParameters(const Eigen::VectorXd &w)
    {
        // FIXME: this function does nothing in MATLAB code (see
        // gpcf_constant_unpak)
        //        constSigma2 = std::exp(w(0));
    }
    
    inline double getConstSigma2()
    {
        return constSigma2;
    }

    inline double getConstSigma2prior()
    {
        return constSigma2prior;
    }
    
    
    /**
     * \brief Combine parameters of the covariance function into one Eigen vector.
     */
    inline Eigen::VectorXd combineParameters()
    {
        Eigen::VectorXd res;
        return res;
    }

private:
    bool initialized;
    double constSigma2;
    double constSigma2prior;
    p p_struct;
};

} /* namespace gpr */

#endif /* GPR_GPCF_CONSTANT_H */
