/*
 * GPR.h
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_GPR_H_
#define GPR_GPR_H_

#include "../data_types/Field.h"
#include "../structures/Structures.h"
#include "covariance_functions/SexpAt.h"
#include "covariance_functions/GPCF_constant.h"
#include "ml/GaussianProcessRegression.h"
#include <Eigen/Dense>

namespace gpr {

class AtomicDimer {
public:
    AtomicDimer();
    virtual ~AtomicDimer();

    /**
     * \brief This function uses the atomic GP-dimer method to converge to a
     * saddle point, starting from somewhere inside the convergence area.
     *
     * The relaxation of the dimer on the approximated energy surface
     * is done according to a dimer method, where a rotation step rotates
     * the dimer (a pair of images) towards its minimum energy orientation
     * to find the lowest curvature mode of the potential energy and
     * translation step moves the dimer towards the saddle point by
     * inverting the force component in the direction of the dimer.
     * After each relaxation phase, the energy and gradient are acquired at
     * the middle point of the dimer, and the GP hyperparameters are reoptimized.
     */
    void atomic_GP_dimer();

    /**
     * \brief Return unit vector along the direction of the final dimer.
     */
    inline Coord& getOrientation() {
        return orient;
    }

    /**
     * \brief Return coordinates of the middle point of the final dimer.
     */
    inline Coord& getMidPointCoord() {
        return R;
    }

    /**
     * \brief Return energy at the middle point of the final dimer.
     */
    inline Field<double>& getEnergy() {
        return E_R;
    }

    /**
     * \brief Return gradient at the middle point of the final dimer.
     */
    inline Coord& getGradient() {
        return G_R;
    }

    /**
     * \brief Return coordinates of all observation points.
     */
    inline std::vector<Coord> getMidPointCoordForAllObservationPoints() {
        return R_all;
    }

    /**
     * \brief Return energies for all observation points.
     */
    inline std::vector<Field<double> >& getEnergyForAllObservationPoints() {
        return E_all;
    }

    /**
     * \brief Return gradients for all observation points.
     */
    inline std::vector<Coord>& getGradientForAllObservationPoints() {
        return G_all;
    }

    /**
     * \brief Set GPR model.
     * @param _gpr_model Pointer tot he GPR model
     */
    void setGPRModel(GaussianProcessRegression* _gpr_model) {
        gpr_model = _gpr_model;
    }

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
    void evaluateEnergyAndGradient(const Coord& w,
            const Eigen::MatrixXd& x, const Eigen::VectorXd& y,
            SexpAt& sexpat_cov_func, gpcf_constant& const_cov_fun,
            double& energy, Coord& gradient);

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
    void evaluateGradient(const Coord& w, const Eigen::MatrixXd& x,
            const Eigen::VectorXd& y, SexpAt& sexpat_cov_func,
            gpcf_constant& const_cov_fun, Coord& gradient);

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
    double evaluateEnergy(const Coord& w, const Eigen::MatrixXd& x,
            const Eigen::VectorXd& y, SexpAt& sexpat_cov_func,
            gpcf_constant& const_cov_fun);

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

    /**
     * \brief Evaluate accurate energy and force at middle point of the dimer.
     */
    void evaluateAccurateEnergyAndForceAtMidPoind();

    /**
     * \brief Evaluate accurate energy and force at image 1 of the dimer.
     */
    void evaluateAccurateEnergyAndForce(Coord& location, Field<double>& energy,
            Coord& gradient);

    void updateLocationOfImage1();

    /**
     * \brief Rotate the dimer.
     */
    void rotateDimer(const double T_anglerot, bool terminate_loop);

    /**
     * \brief Translate the dimer.
     */
    void translateDimer();

    /**
     * \brief Update active frozen atoms.
     */
    void updateActiveFrozenAtoms();

    /**
     * \brief Limit translation of the atom.
     *
     * This function limits the move if any atom-wise step length is larger than
     * 99% of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic distance.
     */
    void limitTranslation();

    /**
     * \brief Return \e true if final convergence is reached.
     *
     * Function find maximum absolute component of the force acting on the middle point
     * of the dimer and returns \e true if the value is less than \e T_dimer.
     */
    bool isFinalConvergenceReached();

    /**
     * \brief Return \e true if rotational convergence is reached.
     */
    bool isRotationalConvergenceReached();

    /**
     * \brief Return \e true if inter atomic distance is too big.
     */
    bool isInterAtomicDistanceTooBig();

    /**
     * \brief Return total number of evaluations passed.
     */
    Index_t getNumEvaluations();

    /**
     * \brief This auxiliary function calculates energy and gradient predictions
     *        for given images 'R' according to a GP model specified by the
     *        remaining input variables.
     */
    void potential_gp(const Coord& R, const Coord& R_all2, Eigen::VectorXd& a,
            Field<double>& E_R01_approx, Coord& G_R01_approx);

    void checkIfMaxIterReachedAndPrintWarning(const Index_t iter_counter,
            const Index_t iter_limit);

private:

    Coord atoms_coords;
    Field<Index_t> freezed_atoms;
    vector3_reg cell_dimensions;

    Coord orient;                       //!< unit vector along the direction of the final dimer

    Coord R;                            //!< coordinates of the middle point of the final dimer
    Field<double> E_R;                  //!< energy at the middle point of the final dimer
    Coord G_R;                          //!< gradient at the middle point of the final dimer

    Coord R1;                           //!< coordinates of the image 1 of the final dimer
    Field<double> E_R1;                 //!< energy at the image 1 of the final dimer
    Coord G_R1;                         //!< gradient at the image 1 of the final dimer

    std::vector<Coord> R_all;           //!< coordinates of all observation points (N_obs x D)
    std::vector<Field<double> > E_all;  //!< energies for all observation points (N_obs x 1)
    std::vector<Coord> G_all;           //!< gradients for all observation points (N_obs x D)

    Field<double> E_zero_level;         //!< zero level of biased potential

//    GaussianProcessRegression gp; // the final GP model

    double T_dimer;                     //!< final convergence threshold for 'maxF_R', which is the
                                        //!< maximum component of the force acting on the middle
                                        //!< point of the dimer (i.e., the algorithm is stopped when
                                        //!< all components of the accurate force are below 'T_dimer')

    double T_anglerot_init;             //!< convergence threshold for rotation angle in the initial
                                        //!< rotations (the dimer is not rotated when the estimated
                                        //!< rotation angle is less than this)

    double T_anglerot_gp;               //!< convergence threshold for rotation angle during a relaxation
                                        //!< phase

    double dimer_sep;                   //!< dimer separation (distance from the middle point of the
                                        //!< dimer to the two images)

    IterationsLimits max_iter_init_rot;
    IterationsLimits max_iter_new_pairs;
    IterationsLimits max_iter_relax_rot;

    GaussianProcessRegression* gpr_model;

//    %%%%%   obs_at                 total numbers of inner iterations before new observations were taken
//    %%%%%   E_R_acc                accurate energy of the middle point of the dimer for each outer iteration
//    %%%%%   E_R_gp                 approximated energy of the middle point of the dimer for each inner iteration
//    %%%%%   maxF_R_acc             accurate maximum component of force acting on the middle point of the dimer for each outer iteration
//    %%%%%   maxF_R_gp              approximated maximum component of force acting on the middle point of the dimer for each inner iteration
//    %%%%%   param_gp_initrot       optimized GP hyperparameters for each outer iteration during initial rotations
//    %%%%%   param_gp               optimized GP hyperparameters for each outer iteration
//    %%%%%   obs_initrot            number of observations required for initial rotations
//    %%%%%   obs_total              number of total observations
//    %%%%%   num_esmax              number of outer iterations stopped by maximum inner iteration limit
//    %%%%%   num_es1                number of outer iterations stopped by inter-atomic stopping criterion
//    %%%%%   num_es2                number of outer iterations stopeed by raw distance stopping criterion
};

} /* namespace gpr */

#include "AtomicDimer.inl"

#endif /* GPR_GPR_H_ */
