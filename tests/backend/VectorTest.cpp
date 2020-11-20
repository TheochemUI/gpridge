/*
 * VectorTest.cpp
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "VectorTest.h"
#include <cmath>
#include <limits>

namespace tests {

VectorTest::VectorTest() {
    num_elts = 100;

    vec_d_1.resize(num_elts);
    vec_d_2.resize(num_elts);

    vec_f_1.resize(num_elts);
    vec_f_2.resize(num_elts);

    vec_i_1.resize(num_elts);
    vec_i_2.resize(num_elts);
}

TEST_F(VectorTest, GetSize) {
    EXPECT_EQ(vec_d_1.getSize(), num_elts)
            << "Size of the vector is not equal to the expected one.";
    EXPECT_EQ(vec_f_1.getSize(), num_elts)
            << "Size of the vector is not equal to the expected one.";
    EXPECT_EQ(vec_i_1.getSize(), num_elts)
            << "Size of the vector is not equal to the expected one.";
}

TEST_F(VectorTest, VectorAssignmen) {

    Index_t mid_ind = num_elts / 2;

    vec_d_1 = 2.1;
    vec_f_1 = 2.1;
    vec_i_1 = 2;

    EXPECT_LE(std::fabs(vec_d_1[mid_ind] - 2.1), DBL_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_LE(std::fabs(vec_f_1[mid_ind] - 2.1), FLT_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_EQ(vec_i_1[mid_ind], 2)
            << "Elements of the vector are not equal to the expected one.";
}

TEST_F(VectorTest, VectorAssignFromVector) {
    math::Vector<double> vec;
    vec.resize(8);

    vec = {1., 2.,
          3., 9.,
          3., 6.,
          4., 7.};

    EXPECT_LE(std::fabs(vec(5) - 6.), DBL_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
}

TEST_F(VectorTest, VectorCopy) {

    Index_t mid_ind = num_elts / 2;

    vec_d_1 = 2.1;
    vec_f_1 = 2.1;
    vec_i_1 = 2;

    vec_d_2 = vec_d_1;
    vec_f_2 = vec_f_1;
    vec_i_2 = vec_i_1;

    EXPECT_LE(std::fabs(vec_d_2[mid_ind] - vec_d_1[mid_ind]), DBL_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_LE(std::fabs(vec_f_2[mid_ind] - vec_f_1[mid_ind]), DBL_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_EQ(vec_i_2[mid_ind], vec_i_1[mid_ind])
            << "Elements of the vector are not equal to the expected one.";
}

TEST_F(VectorTest, VectorScaling) {

    Index_t mid_ind = num_elts / 2;
    Index_t scale_factor = 2;

    vec_d_1 = 2.;
    vec_f_1 = 2.F;
    vec_i_1 = 2;

    vec_d_1 *= scale_factor;
    vec_f_1 *= scale_factor;
    vec_i_1 *= scale_factor;

    EXPECT_LE(std::fabs(vec_d_1[mid_ind] - 2. * scale_factor), DBL_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_LE(std::fabs(vec_f_1[mid_ind] - 2.F * scale_factor), FLT_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_EQ(vec_i_1[mid_ind], 2 * scale_factor)
            << "Elements of the vector are not equal to the expected one.";
}

TEST_F(VectorTest, ValueAccess) {

    Index_t mid_ind = num_elts / 2;

    vec_d_1[0] = 2.1;
    vec_f_1[0] = 2.1F;
    vec_i_1[0] = 2;

    vec_d_1[mid_ind] = 5.5;
    vec_f_1[mid_ind] = 5.5F;
    vec_i_1[mid_ind] = 5;

    EXPECT_LE(std::fabs(vec_d_1[0] - 2.1), DBL_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_LE(std::fabs(vec_f_1[0] - 2.1), FLT_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_EQ(vec_i_1[0], 2)
            << "Elements of the vector are not equal to the expected one.";

    EXPECT_LE(std::fabs(vec_d_1[mid_ind] - 5.5), DBL_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_LE(std::fabs(vec_f_1[mid_ind] - 5.5), FLT_EPSILON)
            << "Elements of the vector are not equal to the expected one.";
    EXPECT_EQ(vec_i_1[mid_ind], 5)
            << "Elements of the vector are not equal to the expected one.";
}

TEST_F(VectorTest, VectorDotDBL) {

    double res = 0.;
    double val_1 = 1.5;
    double val_2 = 2.5;
    double expected = 375.;     // result of dot product for the given values
                                // and vectors sizes

    vec_d_1 = val_1;
    vec_d_2 = val_2;

    res = vec_d_1 * vec_d_2;

    EXPECT_LE(std::fabs(res - expected), DBL_EPSILON)
            << "Result of dot product differ from the expected one.";
}

TEST_F(VectorTest, VectorDotFLT) {

    float res = 0.;
    float val_1 = 1.5;
    float val_2 = 2.5;
    float expected = 375.F;     // result of dot product for the given values
                                // and vectors sizes

    vec_f_1 = val_1;
    vec_f_2 = val_2;

    res = vec_f_1 * vec_f_2;


    EXPECT_LE(std::fabs(res - expected), FLT_EPSILON)
            << "Result of dot product differ from the expected one.";
}

TEST_F(VectorTest, VectorDotINT) {

    int res = 0.;
    int val_1 = 1;
    int val_2 = 2;
    int expected = 200;         // result of dot product for the given values
                                // and vectors sizes

    vec_i_1 = val_1;
    vec_i_2 = val_2;

    res = vec_i_1 * vec_i_2;


    EXPECT_EQ(res, expected)
            << "Result of dot product differ from the expected one.";
}

} /* namespace tests */
