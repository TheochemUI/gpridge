/*
 * MatrixTest.h
 *
 *  Created on: 15 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_MATRIXTEST_H_
#define TESTS_MATRIXTEST_H_

#include "../../../backend/Matrix.h"
#include <gtest/gtest.h>

namespace tests {

class MatrixTest : public ::testing::Test {
protected:
    MatrixTest();

    math::Matrix<double> mat_d_1;
    math::Matrix<double> mat_d_2;

    math::Matrix<float> mat_f_1;
    math::Matrix<float> mat_f_2;

    math::Matrix<int> mat_i_1;
    math::Matrix<int> mat_i_2;

    Index_t rows;
    Index_t cols;
};

} /* namespace tests */

#endif /* TESTS_MATRIXTEST_H_ */
