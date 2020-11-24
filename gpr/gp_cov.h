#ifndef GPR_GP_COV_H
#define GPR_GP_COV_H

#include "../data_types/Coord.h"
#include "../data_types/Field.h"
#include "../structures/Structures.h"
#include "./covariance_functions/GPCF_constant.h"
#include "./covariance_functions/SexpAt.h"
#include "Eigen/Dense"
#include <vector>
#include <set>

namespace gpr
{
/* NOTE: Until the whole program is going to be unified, two object pointers of 
 * covariance function classes (gpcf_constant and sexpat) are created here instead 
 * of creating the whole set of variables again and creating getters and setters for
 * them. If the inheritance tree of this class includes the above mentioned classes,
 * then it is better to adjust these two class object pointers accordingly.
 */
class gp_cov
{
public:
    
    /**
     * @brief Create and return a covariance matrix C
     * 
     * @param x1 
     * @param x2 
     * @param predcf 
     * @param C 
     */
    void create_covariance_matrix(Coord &x1,
                                  Coord &x2,
                                  Coord &predcf,
                                  Coord &C);

    
    /**
     * @brief Erases zeros from Eigen vector
     * 
     * @param _vector 
     * @param result_vector 
     */
    void erase_zeros_Eigen_vector(Eigen::VectorXd& _vector, Eigen::VectorXd& result_vector);


    /**
     * @brief Erases duplicates from a vector
     * 
     * @param _vector 
     * @param result_vector 
     */
    void erase_duplicates(Eigen::VectorXd& _vector, Eigen::VectorXd& result_vector);

    /**
     * @brief Set the deriv for this class
     * 
     * @param _deriv 
     */
    inline void set_deriv(const Index_t _deriv)
    {
        this->deriv = _deriv;
    }

    /**
     * @brief Set the cf_constant object pointer
     * 
     * @param _gpcf_constant_ptr 
     */
    inline void set_gpcf_constant(gpcf_constant *const _gpcf_constant_ptr)
    {
        this->cf_constant = _gpcf_constant_ptr;
    }

    /**
     * @brief Set the cf_sexpat object pointer
     * 
     * @param _cf_sexpat_ptr 
     */
    inline void set_cf_sexpat(SexpAt *const _cf_sexpat_ptr)
    {
        this->cf_sexpat = _cf_sexpat_ptr;
    }

    /**
     * @brief Set the jitterSigma2 for this class 
     * 
     * @param _jittersigma2 
     */
    inline void set_jitter_sigma(const double _jittersigma2)
    {
        this->jitterSigma2 = _jittersigma2;
    }

private:

    Index_t deriv;
    gpcf_constant *cf_constant;
    SexpAt *cf_sexpat;
    double jitterSigma2;
};

}

#endif