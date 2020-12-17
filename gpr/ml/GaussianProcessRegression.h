/*
 * GaussianProcessRegression.h
 *
 *  Created on: 3 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ML_GAUSSIANPROCESSREGRESSION_H_
#define GPR_ML_GAUSSIANPROCESSREGRESSION_H_

#include <stdio.h>

#include <Eigen/Dense>
#include <cmath>
#include <set>

#include "../auxiliary/AdditionalFunctionality.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"
#include "../covariance_functions/ConstantCF.h"
#include "../covariance_functions/SexpatCF.h"
#include "../observation_models/LikGaussian.h"
#include "SCG.h"

namespace gpr {

class GaussianProcessRegression {
public:
    GaussianProcessRegression();
    virtual ~GaussianProcessRegression();

    /**
     * \brief Initialize GPR class.
     *
     * @param conf_info Information about the configurations necessary for the GPR model
     * @param parameters Structure of parameters
     */
    void initialize(const Parameters& parameters, const ConfInfo& conf_info);

    /**
     * \brief Set up hyperparameters for GPR.
     */
    // used to be update()
    void setHyperparameters(const Observation& all_obs,
                            const ConfInfo& conf_info);

    /**
     * \brief Set up default parameters.
     *
     * This function allocates memory for the private pointers and calls for \b
     * setUpDefault() method on each pointer.
     */
    void setUpDefault();

    /**
     * \brief Evaluate training covariance matrix (gp_cov + noise covariance).
     *
     * The function takes in matrix \e x that contains training input vectors to
     * GPR. Returns the noisy covariance matrix \e cov_matrix for observations
     * y, which is sum of noisless covariance matrix and diagonal term, for
     * example, from Gaussian noise.
     *
     * Every element ij of noisless covariance matrix contains covariance
     * between inputs i and j in \e x. The noisless covariance matrix is formed
     * with all covariance functions.
     *
     * @param x Training input vectors to GP
     * @param cov_matrix Noisy covariance matrix for observations y
     */
    // used to be trcov
    void evaluateTrainingCovarianceMatrix(const Eigen::MatrixXd& x,
                                          Eigen::MatrixXd& cov_matrix);

    /**
     * \brief Evaluate covariance matrix between two input vectors.
     *
     * Function takes in Gaussian process GP and two matrixes TX and X that
     * contain input vectors to GP. Returns covariance matrix C. Every element
     * ij of C contains covariance between inputs i in TX and j in X. PREDCF is
     * an optional array specifying the indexes of covariance functions, which
     * are used for forming the matrix. If empty or not given, the matrix is
     * formed with all functions.
     *
     * @param x1 First input vector
     * @param x2 Second input vector
     * @param C Covariance matrix
     */
    void evaluateCovarianceMatrix(const Eigen::MatrixXd& x1,
                                  const Eigen::MatrixXd& x2,
                                  Eigen::MatrixXd& C);

    void extractIndicesFromMatrix(Eigen::MatrixXd& x, Eigen::VectorXd& ind_Ddim,
                                  std::vector<double>& uDdim);

    /**
     * \brief Evaluate the energy function (un-normalized negative marginal log
     * posterior) and its gradient.
     *
     * This function takes a Gaussian process structure GP together with a
     * matrix X of input vectors and a matrix Y of targets, and evaluates the
     * energy function E and its gradient G. Each row of X corresponds to one
     * input vector and each row of Y corresponds to one target vector.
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

    /**
     * \brief Calculate covariance matrix.
     * This function mimics the following steps from the MATLAB code:
     *   [~, C] = gp_trcov(gp, R_all);
     *   L = chol(C,'lower');
     *   a = L'\(L\[E_all;G_all(:)]);
     */
    void prepareAuxiliaryVector(const Eigen::MatrixXd& R_all,
                                const Field<double>& E_all, const Coord& G_all,
                                Eigen::VectorXd& a);

    /**
     * \brief Optimize paramaters of a Gaussian process
     *
     * This function optimizes the parameters of a GP structure given matrix X
     * of training inputs and vector Y of training targets.
     */
//    void optimize(const Eigen::MatrixXd& x, const Eigen::VectorXd& y,
//                  Eigen::VectorXd& w)
    void optimize(Observation& observation)
    {
        // FIXME: implement proper call to SCG->optimize();
        // FIXME: add check for the type of minimization algorithm
        // FIXME: add setup of the minimization algorithm
        aux::AuxiliaryFunctionality aux_func;
        funcmin::SCG scg;
        Eigen::MatrixXd R_matrix;
        Eigen::VectorXd energy_and_gradient;
        
        aux_func.assembleMatrixOfRepetitiveCoordinates(observation.R, R_matrix);
        
        aux_func.assembleVectorFromEnergyAndGradient(observation, energy_and_gradient);
        
        std::cout << R_matrix.rows() << " " << R_matrix.cols() << "\n";
        std::cout << energy_and_gradient.rows() << "\n";
        
//        scg.optimize(R_matrix, energy_and_gradient, w,
//                     &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
//                     *this);
    }

    /**
     * \brief Calculate potential within GPR model.
     *
     * This auxiliary function calculates energy and gradient predictions for
     * given images \e R according to a GPR model.
     *
     * @param R Coordinates of the images
     * @param R_all Coordinates of training data points
     * @param E_all Energy of training data points
     * @param G_all Gradient of training data points
     * @param E_R01_approx Energy for the images
     * @param G_R01_approx Gradient for the images
     */
    void calculatePotential(const gpr::Coord& R, const gpr::Coord& R_all,
                            const gpr::Field<double>& E_all,
                            const gpr::Coord& G_all,
                            gpr::Field<double>& E_R01_approx,
                            gpr::Coord& G_R01_approx);

    inline void setDeriv(Index_t value)
    {
        deriv = value;
    }

    inline void setJitterSigma2(Index_t value)
    {
        jitter_sigma2 = value;
    }

    inline void setParameters(const GPRSetup& parameters)
    {
        sigma2 = parameters.sigma2;
        jitter_sigma2 = parameters.jitter_sigma2;
        optimization_alg = parameters.optimization_alg;
        deriv = parameters.deriv;
    }

    inline LikGaussian* getLikGaussian()
    {
        return lik_gaussian;
    }

    inline SexpatCF* getSexpAtCovarianceFunction()
    {
        return sexpat_cov_func;
    }

    inline ConstantCF* getConstantCovarianceFunction()
    {
        return const_cov_fun;
    }

private:
    /**
     * \brief Evaluate the gradient of energy (GP_E) for Gaussian Process.
     *
     * This function takes a full GP parameter vector W, GP structure GP, a
     * matrix X of input vectors and a matrix Y of target vectors, and evaluates
     * the gradient G of the energy function (gp_e). Each row of X corresponds
     * to one input vector and each row of Y corresponds to one target vector.
     *
     * @param w
     * @param x
     * @param y
     * @param gradient
     */
    // i.e. gp_g
    void evaluateGradient(const Eigen::VectorXd& w, const Eigen::MatrixXd& x,
                          const Eigen::VectorXd& y, Eigen::VectorXd& gradient);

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
     *  Some likelihoods may use this. For example, in case of Poisson
     * likelihood we have z_i=E_i, that is, expected value for ith case.
     *
     * @param w
     * @param x Input vectors
     * @param y Matrix of targets
     * @return Energy
     */
    // i.e. gp_e
    double evaluateEnergy(const Eigen::VectorXd& w, const Eigen::MatrixXd& x,
                          const Eigen::VectorXd& y);

    /**
     * \brief Set GP parameters.
     * This function sets parameters in the covariance functions \e sexpat and
     * \e constant and in the Gaussian likelyhood \e lik_gaussian.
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
                                      CovFunc& cov_func, Field<double>& gdata,
                                      Field<double>& gprior);

    /**
     * \brief
     */
    template <typename CovFunc>
    void applyCovarianceFunction(const Eigen::MatrixXd& x,
                                 const Eigen::VectorXd& ind_Ddim,
                                 const std::vector<double>& uDdim,
                                 CovFunc& sexpat_cov_func,
                                 Eigen::MatrixXd& Ktemp);

    // FIXME: rename!
    template <typename CovFunc>
    void evaluate_covariance_function(
        const Eigen::MatrixXd& x1, const Eigen::MatrixXd& x2,
        const Eigen::VectorXd& ind_Ddim, const std::vector<double>& uDdim,
        const Eigen::VectorXd& ind_Ddim2, const std::vector<double>& uDdim2,
        CovFunc& cov_func, Eigen::MatrixXd& Ktemp);

public:
    /**
     * \brief Extracts coordinates from \e x using value \e ind from \e
     * ind_Ddim.
     * @param x
     * @param ind_Ddim
     * @param x_loc
     */
    void extractCoordinatesByIndex(const Eigen::MatrixXd& x,
                                   const Eigen::VectorXd& ind_Ddim,
                                   const Index_t ind, Coord& x_loc);

    /**
     * \brief Assigns \e field to \e matrix according to indices form \e
     * ind_Ddim1 and \e ind_Ddim2.
     *
     * This function performs the following operation (in MATLAB form):
     * \f[ matrix(ind_Ddim == row_val, ind_Ddim == col_val) = field; \f]
     *
     * \note \e matrix should be pre-allocated
     *
     * @param ind_Ddim1 Vector of dimensions used in rows
     * @param ind_Ddim2 Vector of dimensions used in columns
     * @param row_val Index of row
     * @param col_val Index of column
     * @param field Reference field
     * @param matrix Reference matrix
     * @param transpose_field True if the field should be transposed
     */
    void assignBlockToMatrix(const Eigen::VectorXd& ind_Ddim1,
                             const Eigen::VectorXd& ind_Ddim2,
                             const Index_t row_val, const Index_t col_val,
                             const Field<double>& field,
                             Eigen::MatrixXd& matrix,
                             bool transpose_field = false);

    /**
     * \brief Removes column from the dense matrix.
     * @param column_ind Column index
     * @param matrix Dense matrix
     */
    void removeColumn(const Index_t column_ind, Eigen::MatrixXd& matrix);

private:
    double sigma2;
    double jitter_sigma2;
    uint8_t optimization_alg;
    Index_t deriv;

    LikGaussian* lik_gaussian;
    SexpatCF* sexpat_cov_func;
    ConstantCF* const_cov_fun;
};

} /* namespace gpr */

#include "GaussianProcessRegression.inl"

#endif /* GPR_ML_GAUSSIANPROCESSREGRESSION_H_ */
