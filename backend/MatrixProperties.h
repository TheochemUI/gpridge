//
//  MatrixProperties.hpp
//  gpr_dimer
//
//  Created by Maxim Masterov on 18/01/2021.
//

#ifndef MatrixProperties_hpp
#define MatrixProperties_hpp

#include <Eigen/Dense>

namespace math {
class MatrixProperties {
public:
    /**
     * \brief Return true if a matrix is Diagonally Dominant (DD).
     */
    bool isDD(const Eigen::MatrixXd& Matrix);
    
    /**
     * \brief Return true if a matrix is Positive Definite (PD).
     */
    bool isPD(const Eigen::MatrixXd& Matrix);
    
    /**
     * \brief Return true if a matrix is Positive Semi-Definite (PSD).
     */
    bool isPSD(const Eigen::MatrixXd& Matrix);
    
private:
    /**
     * \brief Calculate x^T A x.
     */
    double xTAx(const Eigen::MatrixXd& Matrix);
};
} // namespace math

#endif /* MatrixProperties_hpp */
