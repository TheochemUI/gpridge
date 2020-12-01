/*
 * VectorTest.h
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_VECTORTEST_H_
#define TESTS_VECTORTEST_H_

#include <gtest/gtest.h>

#include "../../../backend/Vector.h"

namespace tests {

class VectorTest : public ::testing::Test {
protected:
    VectorTest();

    math::Vector<double> vec_d_1;
    math::Vector<double> vec_d_2;

    math::Vector<float> vec_f_1;
    math::Vector<float> vec_f_2;

    math::Vector<int> vec_i_1;
    math::Vector<int> vec_i_2;

    Index_t num_elts;
};

} /* namespace tests */

#endif /* TESTS_VECTORTEST_H_ */
