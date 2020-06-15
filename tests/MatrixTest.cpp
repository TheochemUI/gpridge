/*
 * MatrixTest.cpp
 *
 *  Created on: 15 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include <cmath>
#include <limits>
#include "MatrixTest.h"

namespace tests {

MatrixTest::MatrixTest() {
    rows = 10;
    cols = 10;

    mat_d_1.resize(rows, cols);
    mat_d_2.resize(rows, cols);

    mat_f_1.resize(rows, cols);
    mat_f_2.resize(rows, cols);

    mat_i_1.resize(rows, cols);
    mat_i_2.resize(rows, cols);
}

TEST_F(MatrixTest, GetSize) {
    Index_t size = rows * cols;
    EXPECT_EQ(mat_d_1.getSize(), size);
    EXPECT_EQ(mat_f_1.getSize(), size);
    EXPECT_EQ(mat_i_1.getSize(), size);
}

TEST_F(MatrixTest, MatrixAssignmen) {

    Index_t mid_row = rows / 2;
    Index_t mid_col = cols / 2;

    mat_d_1 = 2.1;
    mat_f_1 = 2.1;
    mat_i_1 = 2;

    EXPECT_LE(std::fabs(mat_d_1(mid_row, mid_col) - 2.1), DBL_EPSILON);
    EXPECT_LE(std::fabs(mat_f_1(mid_row, mid_col) - 2.1), FLT_EPSILON);
    EXPECT_EQ(mat_i_1(mid_row, mid_col), 2);
}

TEST_F(MatrixTest, MatrixCopy) {

    Index_t mid_row = rows / 2;
    Index_t mid_col = cols / 2;

    mat_d_1 = 2.1;
    mat_f_1 = 2.1;
    mat_i_1 = 2;

    mat_d_2 = mat_d_1;
    mat_f_2 = mat_f_1;
    mat_i_2 = mat_i_1;

    EXPECT_LE(std::fabs(mat_d_2(mid_row, mid_col) - mat_d_1(mid_row, mid_col)), DBL_EPSILON);
    EXPECT_LE(std::fabs(mat_f_2(mid_row, mid_col) - mat_f_1(mid_row, mid_col)), DBL_EPSILON);
    EXPECT_EQ(mat_i_2(mid_row, mid_col), mat_i_1(mid_row, mid_col));
}

TEST_F(MatrixTest, MatrixScaling) {

    Index_t mid_row = rows / 2;
    Index_t mid_col = cols / 2;
    Index_t scale_factor = 2;

    mat_d_1 = 2.;
    mat_f_1 = 2.F;
    mat_i_1 = 2;

    mat_d_1 *= scale_factor;
    mat_f_1 *= scale_factor;
    mat_i_1 *= scale_factor;

    EXPECT_LE(std::fabs(mat_d_1(mid_row, mid_col) - 2. * scale_factor), DBL_EPSILON);
    EXPECT_LE(std::fabs(mat_f_1(mid_row, mid_col) - 2.F * scale_factor), FLT_EPSILON);
    EXPECT_EQ(mat_i_1(mid_row, mid_col), 2 * scale_factor);
}

TEST_F(MatrixTest, MatrixAccess1) {

    Index_t row = 0;
    Index_t col = cols / 4;

    mat_d_1 = 1.1;
    mat_f_1 = 1.1;
    mat_i_1 = 1;

    mat_d_1[col] = 2.1;
    mat_f_1[col] = 2.1;
    mat_i_1[col] = 2;

    EXPECT_LE(std::fabs(mat_d_1(row, col) - 2.1), DBL_EPSILON);
    EXPECT_LE(std::fabs(mat_f_1(row, col) - 2.1), FLT_EPSILON);
    EXPECT_EQ(mat_i_1(row, col), 2);
}

TEST_F(MatrixTest, MatrixAccess2) {

    Index_t row = rows / 3;
    Index_t col = cols / 4;
    Index_t id = col + row * rows;

    mat_d_1 = 1.1;
    mat_f_1 = 1.1;
    mat_i_1 = 1;

    mat_d_1[id] = 2.1;
    mat_f_1[id] = 2.1;
    mat_i_1[id] = 2;

    EXPECT_LE(std::fabs(mat_d_1(row, col) - 2.1), DBL_EPSILON);
    EXPECT_LE(std::fabs(mat_f_1(row, col) - 2.1), FLT_EPSILON);
    EXPECT_EQ(mat_i_1(row, col), 2);
}

TEST_F(MatrixTest, ValueAccess3) {

    Index_t mid_row = rows / 2;
    Index_t mid_col = cols / 2;

    mat_d_1[0] = 2.1;
    mat_f_1[0] = 2.1F;
    mat_i_1[0] = 2;

    mat_d_1(mid_row, mid_col) = 5.5;
    mat_f_1(mid_row, mid_col) = 5.5F;
    mat_i_1(mid_row, mid_col) = 5;

    EXPECT_LE(std::fabs(mat_d_1[0] - 2.1), DBL_EPSILON);
    EXPECT_LE(std::fabs(mat_f_1[0] - 2.1), FLT_EPSILON);
    EXPECT_EQ(mat_i_1[0], 2);

    EXPECT_LE(std::fabs(mat_d_1(mid_row, mid_col) - 5.5), DBL_EPSILON);
    EXPECT_LE(std::fabs(mat_f_1(mid_row, mid_col) - 5.5), FLT_EPSILON);
    EXPECT_EQ(mat_i_1(mid_row, mid_col), 5);
}



//TEST_F(MatrixTest, MatrixDotDBL) {
//
//    double res = 0.;
//    double val_1 = 1.5;
//    double val_2 = 2.5;
//    double expected = 375.;     // result of dot product for the given values
//                                // and vectors sizes
//
//    mat_d_1 = val_1;
//    mat_d_2 = val_2;
//
//    res = mat_d_1 * mat_d_2;
//
//
//    EXPECT_LE(std::fabs(res - expected), DBL_EPSILON);
//}
//
//TEST_F(MatrixTest, MatrixDotFLT) {
//
//    float res = 0.;
//    float val_1 = 1.5;
//    float val_2 = 2.5;
//    float expected = 375.F;     // result of dot product for the given values
//                                // and vectors sizes
//
//    mat_f_1 = val_1;
//    mat_f_2 = val_2;
//
//    res = mat_f_1 * mat_f_2;
//
//
//    EXPECT_LE(std::fabs(res - expected), FLT_EPSILON);
//}
//
//TEST_F(MatrixTest, MatrixDotINT) {
//
//    int res = 0.;
//    int val_1 = 1;
//    int val_2 = 2;
//    int expected = 200;         // result of dot product for the given values
//                                // and vectors sizes
//
//    mat_i_1 = val_1;
//    mat_i_2 = val_2;
//
//    res = mat_i_1 * mat_i_2;
//
//
//    EXPECT_EQ(res, expected);
//}

} /* namespace tests */
