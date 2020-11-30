/*
 * GaussianProcessRegression.h
 *
 *  Created on: 3 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ML_GAUSSIANPROCESSREGRESSION_H_
#define GPR_ML_GAUSSIANPROCESSREGRESSION_H_

#include "../../data_types/Field.h"
#include "../covariance_functions/SexpAt.h"
#include "../covariance_functions/GPCF_constant.h"
#include "../observation_models/LikGaussian.h"
#include "../../structures/Structures.h"
#include <cmath>
#include <Eigen/Dense>
#include <set>
#include <stdio.h>

namespace gpr {

class GaussianProcessRegression {
public:
    GaussianProcessRegression();
    virtual ~GaussianProcessRegression();

    void initialize();

    void update();

    /**
     * \brief Evaluate training covariance matrix (gp_cov + noise covariance).
     *
     * K = GP_TRCOV(GP, TX, PREDCF) takes in Gaussian process GP and
     * matrix TX that contains training input vectors to GP. Returns
     * (noiseless) covariance matrix K for latent values, which is
     * formed as a sum of the covariance matrices from covariance
     * functions in gp.cf array. Every element ij of K contains
     * covariance between inputs i and j in TX. PREDCF is an array
     * specifying the indexes of covariance functions, which are used
     * for forming the matrix. If not given, the matrix is formed
     * with all functions.
     *
     * Returns the noisy covariance matrix C for observations y, which is sum of
     * noisless covariance matrix and diagonal term, for example, from Gaussian
     * noise.
     *
     * Every element ij of noisless covariance matrix contains covariance between
     * inputs i and j in \e x. The noisless covariance matrix is formed with all
     * covariance functions.
     *
     * @param x Training input vectors to GP
     * @param C Noisy covariance matrix for observations y
     */
    void trcov(const Eigen::MatrixXd& x,
               Eigen::MatrixXd& K);

    inline void setDeriv(Index_t value) {
        
        deriv = value;
    }

    inline void setJitterSigma2(Index_t value) {
        
        jitter_sigma2 = value;
    }

    inline void setParameters(const GPRSetup& parameters) {
        
        sigma2 = parameters.sigma2;
        jitter_sigma2 = parameters.jitter_sigma2;
        tol_fun = parameters.tol_fun;
        tol_X = parameters.tol_X;
        optimization_alg = parameters.optimization_alg;
        deriv = parameters.deriv;
    }

    inline void setLikGaussian(LikGaussian* _lik_gaussian) {
        
        lik_gaussian = _lik_gaussian;
    }

    inline LikGaussian* getLikGaussian() {
        
        return lik_gaussian;
    }

    inline void setSexpAtCovarianceFunction(SexpAt* _sexpat_cov_func) {
        
        sexpat_cov_func = _sexpat_cov_func;
    }

    inline void setConstantCovarianceFunction(gpcf_constant* _const_cov_fun) {
        
        const_cov_fun = _const_cov_fun;
    }

    void extractIndicesFromMatrix(Eigen::MatrixXd& x,
                                  Eigen::VectorXd& ind_Ddim,
                                  std::vector<double>& uDdim);

    /**
     * \brief Optimize paramaters of a Gaussian process
     *
     * This function optimizes the parameters of a GP structure given matrix X
     * of training inputs and vector Y of training targets.
     */
    void optimize();

    /**
     * \brief Evaluate the energy function (un-normalized negative marginal log
     * posterior) and its gradient.
     *
     * This function takes a Gaussian process structure GP together with a matrix
     * X of input vectors and a matrix Y of targets, and evaluates the energy
     * function E and its gradient G. Each row of X corresponds to one input vector
     * and each row of Y corresponds to one target vector.
     *
     * The energy is minus log posterior cost function:
     *  E = EDATA + EPRIOR = - log p(Y|X, th) - log p(th),
     * where th represents the parameters (lengthScale, magnSigma2...), X is
     * inputs and Y is observations (regression) or latent values (non-Gaussian
     * likelihood).
     */
    // i.e. gp_eg
    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const Eigen::MatrixXd& x,
                                   const Eigen::VectorXd& y,
                                   EnergyAndGradient& energy_and_gradient);


private:
    /**
     * \brief Evaluate the gradient of energy (GP_E) for Gaussian Process.
     *
     * This function takes a full GP parameter vector W, GP structure GP, a
     * matrix X of input vectors and a matrix Y of target vectors, and evaluates
     * the gradient G of the energy function (gp_e). Each row of X corresponds to
     * one input vector and each row of Y corresponds to one target vector.
     *
     * @param w
     * @param x
     * @param y
     * @param gradient
     */
    // i.e. gp_g
    void evaluateGradient(const Eigen::VectorXd& w,
                          const Eigen::MatrixXd& x,
                          const Eigen::VectorXd& y,
                          Eigen::VectorXd& gradient);

    /**
     * \brief Evaluate the energy function (un-normalized negative log marginal
     * posterior)
     *
     * This fuinction takes a Gaussian process structure GP together with a
     * matrix X of input vectors and a matrix Y of targets, and evaluates the
     * energy function E. Each row of X corresponds to one input vector and each
     * row of Y corresponds to one target vector.
     *
     * The energy is minus log posterior cost function:
     *  E = EDATA + EPRIOR = - log p(Y|X, th) - log p(th),
     * where th represents the parameters (lengthScale, magnSigma2...), X is
     * inputs and Y is observations (regression) or latent values (non-Gaussian
     * likelihood).
     *
     * OPTIONS is optional parameter-value pair
     *  z - optional observed quantity in triplet (x_i,y_i,z_i)
     *  Some likelihoods may use this. For example, in case of Poisson likelihood
     *  we have z_i=E_i, that is, expected value for ith case.
     *
     * @param w
     * @param x
     * @param y
     * @param energy
     */
    // i.e. gp_e
    double evaluateEnergy(const Eigen::VectorXd& w,
                          const Eigen::MatrixXd& x,
                          const Eigen::VectorXd& y);

    /**
     * \brief Set GP parameters.
     * This function sets parameters in the covariance functions \e sexpat and \e constant and in
     * the Gaussian likelyhood \e lik_gaussian.
     * @param w Vector of parameters.
     */
    void setParameters(const Eigen::VectorXd& w);
    
    /**
     * \brief Calculate gradient with respect to covariance function.
     */
    template <typename CovFunc>
    void calculateGradientWithCovFunc(const Eigen::MatrixXd& x,
                                      const Eigen::VectorXd& ind_Ddim,
                                      const std::vector<double>& uDdim,
                                      const Eigen::VectorXd& b,
                                      const Eigen::MatrixXd& invC,
                                      CovFunc& cov_func,
                                      Field<double>& gdata,
                                      Field<double>& gprior);

    template <typename CovFunc>
    void applyCovarianceFunction(const Eigen::MatrixXd& x,
                                 const Eigen::VectorXd &ind_Ddim,
                                 const std::vector<double>& uDdim,
                                 CovFunc& sexpat_cov_func,
                                 Eigen::MatrixXd& Ktemp);

    template <typename CovFunc>
    void evaluate_covariance_function(const Eigen::MatrixXd &x1,
                                      const Eigen::MatrixXd &x2,
                                      const Eigen::VectorXd &ind_Ddim,
                                      const std::vector<double> &uDdim,
                                      const Eigen::VectorXd &ind_Ddim2,
                                      const std::vector<double> &uDdim2,
                                      CovFunc &cov_func,
                                      Eigen::MatrixXd &Ktemp);

public:
    /**
     * \brief Extracts coordinates from \e x using value \e ind from \e ind_Ddim.
     * @param x
     * @param ind_Ddim
     * @param x_loc
     */
    void extractCoordinatesByIndex(const Eigen::MatrixXd& x,
                                   const Eigen::VectorXd &ind_Ddim,
                                   const Index_t ind,
                                   Coord& x_loc);

    /**
     * \brief Assigns \e field to \e matrix according to indices form \e ind_Ddim.
     *
     * This function performs the following operation (in MATLAB form):
     * \f[ matrix(ind_Ddim == row_val, ind_Ddim == col_val) = field; \f]
     *
     * \note \e matrix should be pre-allocated
     *
     * @param ind_Ddim
     * @param row_val
     * @param col_val
     * @param field
     * @param Ktemp
     */
    void assignBlockToMatrix(const Eigen::VectorXd &ind_Ddim,
                             const Index_t row_val,
                             const Index_t col_val,
                             const Field<double>& field,
                             Eigen::MatrixXd& matrix,
                             bool transpose_field = false);

    /**
     * @brief Assigns \e field to \e matrix according to indices form \e ind_Ddim and \e ind_Ddim2.
     *  NOTE: (TODO:) Created a second function for this operation due to the involvement of ind_Ddim2. This
     * can easily be combined with the original funtion.
     * 
     * @param ind_Ddim 
     * @param ind_Ddim2 
     * @param row_val 
     * @param col_val 
     * @param field 
     * @param matrix 
     * @param transpose_field 
     */
    void assignBlockToMatrix_cov(const Eigen::VectorXd &ind_Ddim,
                                 const Eigen::VectorXd &ind_Ddim2,
                                 const Index_t row_val,
                                 const Index_t col_val,
                                 const Field<double> &field,
                                 Eigen::MatrixXd &matrix,
                                 bool transpose_field = false);

    /**
     * \brief Removes column from the dense matrix.
     * @param column Column index
     * @param matrtix Dense matrix
     * \breif Removes column from the dense matrix.
     * @param column_ind Column index
     * @param matrix Dense matrix
     */
    void removeColumn(const Index_t column_ind,
                      Eigen::MatrixXd& matrix);

    /**
     * @brief Create and return a covariance matrix C
     * 
     * @param x1 
     * @param x2 
     * @param predcf 
     * @param C
     * @param sexpat_obj
     * @param gpcf_obj 
     */
    void cov(Coord &x1,
             Coord &x2,
             Coord &predcf,
             Coord &C,
             SexpAt &sexpat_obj,
             gpcf_constant &gpcf_const_obj);

    /**
     * @brief Erases zeros from Eigen vector
     * 
     * @param _vector 
     * @param result_vector 
     */
    void erase_zeros_Eigen_vector(Eigen::VectorXd& _vector, std::vector<double>& result_vector);


    /**
     * @brief Erases duplicates from a vector
     * 
     * @param _vector 
     * @param result_vector 
     */
    void erase_duplicates(std::vector<double>& _vector, std::vector<double>& result_vector);

private:
    double sigma2;
    double jitter_sigma2;
    double tol_fun;
    double tol_X;
    uint8_t optimization_alg;
    Index_t deriv;

    LikGaussian *lik_gaussian;
    SexpAt* sexpat_cov_func;
    gpcf_constant* const_cov_fun;
};

} /* namespace gpr */

#include "GaussianProcessRegression.inl"

#endif /* GPR_ML_GAUSSIANPROCESSREGRESSION_H_ */
