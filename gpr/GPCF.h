/*
 * GPCF.h
 *
 *  Created on: 8 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_GPCF_H_
#define GPR_GPCF_H_

#include <vector>
#include "../structures/Structures.h"
#include "../data_types/Field.h"
#include "../data_types/Coord.h"
#include "prior/PriorParameters.h"

namespace gpr {

class GPCF {
public:
    GPCF();
    virtual ~GPCF();

    /**
     * \brief A special GPstuff covariance function for atomic configurations.
     *
     * It is a version of 'gpcf_sexp.m' where the distance between configurations
     * C and C' is based on the changes of the inter-atomic distances:
     * \f[
     * dist(C,C') = sqrt(SUM_ij{[(1/r_ij-1/r_ij')/l_ij]^2}),
     * \f]
     * where r_ij and r_ij' are the distances between atoms i and j in configurations
     * C and C', respectively, and l_ij is the lengthscale of the corresponding
     * atom pair type.
     *
     * The input vectors x are assumed to be row vectors including the
     * coordinates of the moving atoms: [x_1,y_1,z_1,x_2,y_2,z_2,...].
     *
     * The parameter 'conf_info' is a structure array including necessary
     * information about the configurations:
     * conf_info.conf_fro: coordinates of active frozen atoms (N_fro x 3)
     * conf_info.atomtype_mov: atomtype indices for moving atoms (1 x N_mov)
     * conf_info.atomtype_fro: atomtype indices for active frozen atoms (1 x N_fro)
     * Atomtypes must be indexed as 1,2,...,n_at (may include also inactive atomtypes).
     * conf_info.pairtype: pairtype indices for pairs of atomtypes (n_at x n_at)
     * conf_info.n_pt: number of active pairtypes
     * Active pairtypes are indexed as 1,2,...,n_pt. Inactive pairtypes are given index 0.
     *
     * @param varargin Structure of SexpParam
     */
    void sexpat();//SexpParam &varargin);

    /**
     * \brief Combine GP covariance function parameters into one vector.
     *
     * The function takes a covariance function structure GPCF and combines
     * the covariance function parameters and their hyperparameters into a single
     * row vector \e w. This is a mandatory subfunction used for example in energy
     * and gradient computations.
     *
     * FIXME: add comments to the input/output parameters
     * @param ???
     * @param ???
     * @param ???
     */
//    void sexpat_pak(vector3_reg &w, std::string &s[2], vector3_reg &h);

//    void sexpat_unpak(gpcf,
//            w);
    /**
     * \brief Evaluate the log prior of covariance function parameters.
     *
     * This function takes a covariance function structure GPCF and returns
     * log(p(th)), where th collects the parameters. This is a mandatory
     * subfunction used for example in energy computations.
     *
     * Evaluate the prior contribution to the error. The parameters that are
     * sampled are transformed, e.g., W = log(w) where w is all the "real"
     * samples. On the other hand errors are evaluated in the W-space so we
     * need take into account also the Jacobian of transformation, e.g.,
     * W -> w = exp(W). See Gelman et al. (2013), Bayesian Data Analysis,
     * third edition, p. 21.
     */
    void sexpat_lp(const PriorParameters& prior_parameters_gaussian,
            const PriorParameters& prior_parameters_sqrtt, double &lp);

    /**
     * \brief Evaluate gradient of the log prior with respect to the parameters.
     *
     * This function takes a covariance function structure GPCF and returns
     * LPG = d log (p(th))/dth, where th is the vector of parameters. This is a
     * mandatory subfunction used in gradient computations.
     *
     * @param lpg
     */
    void sexpat_lpg(const PriorParameters& prior_parameters_gaussian,
            const PriorParameters& prior_parameters_sqrtt, Field<double>& lpg);

    /**
     * \brief Evaluate covariance matrix between two input vectors.
     *
     * The function takes in covariance function of a Gaussian process GP and
     * two matrixes TX and X that contain input vectors to GP. Returns covariance
     * matrix C. Every element ij of C contains covariance between inputs i in TX
     * and j in X. This is a mandatory subfunction used for example in prediction
     * and energy computations.
     * @param x1 ???
     * @param x2 ???
     * @param C  ???
     */
    void sexpat_cov(const Coord& x1, Coord& x2, Field<double>& C);

    /**
     * \brief Evaluate training covariance matrix of inputs.
     *
     * Function takes in covariance function of a Gaussian process GP and matrix
     * TX that contains training input vectors. Returns covariance matrix C. Every
     * element ij of C contains covariance between inputs i and j in TX. This is
     * a mandatory subfunction used for example in prediction and energy computations.
     * @param x ???
     * @param C ???
     */
    void sexpat_trcov(Coord& x, Field<double>& C);

    /**
     * \brief Evaluate training variance vector.
     *
     * Function takes in covariance function of a Gaussian process GPCF and matrix
     * TX that contains training inputs. Returns variance vector C. Every element
     * i of C contains variance of input i in TX. This is a mandatory subfunction
     * used for example in prediction and energy computations.
     * @param x ???
     * @param C ???
     */
    void sexpat_trvar(Coord& x, Field<double>& C);

    /**
     * \berif Evaluates gradient of covariance function hyper-prior with respect
     *        to the parameters.
     *
     * The function takes a covariance function structure GPCF, a matrix X of input
     * vectors and returns DKff, the gradients of covariance matrix Kff = k(X,X)
     * with respect to th (cell array with matrix elements). This is a mandatory
     * subfunction used for example in gradient computations.
     *
     * @param
     * @param
     * @param
     * @param
     * @param
     * @param
     */
    void sexpat_cfg(const PriorParameters& prior_parameters_gaussian,
            const PriorParameters& prior_parameters_sqrtt, const Coord& x1,
            Coord& x2, std::vector<Field<double> >& DKff);

    /**
     * \brief Evaluate gradient of covariance function, of which has been taken
     *        partial derivative with respect to x1, with respect to parameters.
     *
     * The function takes a covariance function structure GPCF, a matrix X of
     * input vectors and returns DKff, the gradients of derivatived covariance
     * matrix dK(df,f)/dhyp = d(d k(X,X)/dx)/dhyp, with respect to the parameters.
     *
     * Evaluate: DKff{1:m} = d Kff / d magnSigma2
     *           DKff{m+1:2m} = d Kff / d lengthScale_m
     * m is the dimension of inputs. If ARD is used, then multiple
     * lengthScales. This subfunction is needed when using derivative
     * observations.
     *
     *      dims - is a vector of input dimensions with respect to which the
     *             derivatives of the covariance function have been calculated
     *             [by default dims=1:size(x,2)]
     *
     *
     * Note! When coding the derivatives of the covariance function, remember
     * to double check them. See gp_cov for lines of code to check the
     * matrices
     * @param
     * @param
     * @param
     * @param
     * @param
     */
    void sexpat_cfdg(const Coord& x1, Coord& x2, Field<Index_t>& dims,
            std::vector<Field<double> >& DKff);

    /**
     * \brief Evaluate gradient of covariance function, of which has been taken
     * partial derivatives with respect to both input variables x and x2 with
     * respect to parameters.
     *
     * The function takes a covariance function structure GPCF, a matrix X of
     * input vectors and returns DKff, the gradients of derivative covariance
     * matrix dK(df,df)/dhyp = d(d^2 k(X1,X2)/dX1dX2)/dhyp with respect to the
     * parameters.
     *
     * Evaluate: DKff{1-m} = d Kff / d magnSigma2
     *           DKff{m+1-2m} = d Kff / d lengthScale_m
     * m is the dimension of inputs. If ARD is used, then multiple
     * lengthScales. This subfunction is needed when using derivative
     * observations.
     *
     * @param x1
     * @param x2
     * @param dims1
     * @param dims2
     * @param DKff
     */
    void sexpat_cfdg2(const Coord& x1, Coord& x2, Field<Index_t>& dims1,
            Field<Index_t>& dims2, std::vector<Field<double> >& DKff);

    /**
     * brief Evaluate gradient of covariance function with respect to both input
     * variables x and x2 (in same dimension).
     *
     * This function takes a covariance function structure GPCF, a matrix X of
     * input vectors and returns DKff, the gradients of twice derivatived covariance
     * matrix K(df,df) = dk(X1,X2)/dX1dX2 (cell array with matrix elements). Input
     * variable's dimensions are expected to be same. The function returns also
     * DKff1 and DKff2 which are parts of DKff and needed with CFDG2.
     * DKff = DKff1 - DKff2. This subfunction is needed when using derivative
     * observations.
     *
     * @param x1
     * @param x2
     * @param dims
     * @param DKff
     */
    void sexpat_ginput2(const Coord& x1, Coord& x2, Field<Index_t>& dims,
            std::vector<Field<double> >& DKff);

    /**
     * \brief Evaluate gradient of covariance function with respect to both input
     * variables x and x2 (in different dimensions).
     *
     * This function takes a covariance function structure GPCF, a matrix X of
     * input vectors and returns DKff, the gradients of twice derivatived covariance
     * matrix K(df,df) = dk(X1,X2)/dX1dX2 (cell array with matrix elements). The
     * derivative is calculated in multidimensional problem between input's
     * observation dimensions which are not same. This subfunction is needed when
     * using derivative observations.
     *
     * @param x1
     * @param x2
     * @param dims1
     * @param dims2
     * @param DKff
     */
    void sexpat_ginput3(const Coord& x1, Coord& x2, Field<Index_t>& dims1,
            Field<Index_t>& dims2, std::vector<Field<double> >& DKff);

    /**
     * \brief Evaluate gradient of covariance function with respect to x. Simplified
     * and faster version of sexp_ginput, returns full matrices.
     *
     * Returns DKff, the gradients of covariance matrix Kff = k(X,X2) with respect
     * to dimensions DIMS of X.
     *
     * @param prior_parameters_gaussian
     * @param prior_parameters_sqrtt
     * @param x1
     * @param x2
     * @param dims
     * @param DKff
     */
    void sexpat_ginput4(const Coord& x1, Coord& x2, Field<Index_t>& dims,
            std::vector<Field<double> >& DKff);

    // not used:
//    void sexpat_ginput(gpcf, x1, x2, i1,
//            DKff);
//    void sexpat_recappend(reccf, ri, gpcf,
//            reccf);
//    void sexpat_cf2ss(gpcf,x,
//            F,L,Qc,H,Pinf,dF,dQc,dPinf,params);

    inline void setMagnSigma2(double value) {
        magnSigma2 = value;
    }

    inline Field<double>& getLengthScaleRef() {
        return lengthScale;
    }

    inline void setLengthScale(double value) {
        lengthScale.set(value);
    }

    inline void setConfInfo(ConfInfo& value) {
        conf_info = value;
    }

    void clear() {

        initialized = false;
        magnSigma2 = 0.;
        lengthScale.set(0.);
        conf_info.clear();
    }

private:
    void truncateValue(double& value);

private:

    bool initialized;
    double magnSigma2;
    Field<double> lengthScale;
    ConfInfo conf_info;
};

} /* namespace gpr */

#endif /* GPR_GPCF_H_ */
