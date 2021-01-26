//
//  EigenValueProblem.hpp
//  gpr_dimer
//
//  Created by Maxim Masterov on 20/01/2021.
//

#ifndef EigenValueProblem_hpp
#define EigenValueProblem_hpp

#include <Eigen/Dense>

class EigenValueProblem {
public:
    /**
     * \brief Lanczos algorithm for the eigenvalue problem,
     *
     * \note Since algorithm works with Hermitiam matrices (i.e. symmetric), the output matrix is represented
     * as a tridiagonal.
     *
     * @param Matrix Input matrix
     * @param H Output 3-diagonal symmetric matrix
     * @param k Number of iterations (there is no other stop criteria inside)
     */
    void Lanczos(const uint32_t max_iter, const Eigen::MatrixXd& Matrix, Eigen::MatrixXd& H);
};

#endif /* EigenValueProblem_hpp */
