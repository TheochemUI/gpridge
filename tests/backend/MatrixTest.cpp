/*
 * MatrixTest.cpp
 *
 *  Created on: 15 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "MatrixTest.h"
#include <cmath>
#include <limits>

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
    EXPECT_EQ(mat_d_1.getSize(), size)
            << "Size of the matrix is not equal to the expected one.";
    EXPECT_EQ(mat_f_1.getSize(), size)
            << "Size of the matrix is not equal to the expected one.";
    EXPECT_EQ(mat_i_1.getSize(), size)
            << "Size of the matrix is not equal to the expected one.";
}

TEST_F(MatrixTest, MatrixAssignmen) {

    Index_t mid_row = rows / 2;
    Index_t mid_col = cols / 2;

    mat_d_1 = 2.1;
    mat_f_1 = 2.1;
    mat_i_1 = 2;

    EXPECT_LE(std::fabs(mat_d_1(mid_row, mid_col) - 2.1), DBL_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_LE(std::fabs(mat_f_1(mid_row, mid_col) - 2.1), FLT_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_EQ(mat_i_1(mid_row, mid_col), 2)
            << "Elements of the matrix are not equal to the expected one.";
}

TEST_F(MatrixTest, MatrixAssignFromVector) {
    math::Matrix<double> mat;
    mat.resize(4, 2);

    mat = {1., 2.,
          3., 9.,
          3., 6.,
          4., 7.};

    EXPECT_LE(std::fabs(mat(1, 1) - 9.), DBL_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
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

    EXPECT_LE(std::fabs(mat_d_2(mid_row, mid_col) - mat_d_1(mid_row, mid_col)),
            DBL_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_LE(std::fabs(mat_f_2(mid_row, mid_col) - mat_f_1(mid_row, mid_col)), FLT_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_EQ(mat_i_2(mid_row, mid_col), mat_i_1(mid_row, mid_col))
            << "Elements of the matrix are not equal to the expected one.";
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

    EXPECT_LE(std::fabs(mat_d_1(mid_row, mid_col) - 2. * scale_factor), DBL_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_LE(std::fabs(mat_f_1(mid_row, mid_col) - 2.F * scale_factor), FLT_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_EQ(mat_i_1(mid_row, mid_col), 2 * scale_factor)
            << "Elements of the matrix are not equal to the expected one.";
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

    EXPECT_LE(std::fabs(mat_d_1(row, col) - 2.1), DBL_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_LE(std::fabs(mat_f_1(row, col) - 2.1), FLT_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_EQ(mat_i_1(row, col), 2)
            << "Elements of the matrix are not equal to the expected one.";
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

    EXPECT_LE(std::fabs(mat_d_1(row, col) - 2.1), DBL_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_LE(std::fabs(mat_f_1(row, col) - 2.1), FLT_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_EQ(mat_i_1(row, col), 2)
            << "Elements of the matrix are not equal to the expected one.";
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

    EXPECT_LE(std::fabs(mat_d_1[0] - 2.1), DBL_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_LE(std::fabs(mat_f_1[0] - 2.1), FLT_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_EQ(mat_i_1[0], 2)
            << "Elements of the matrix are not equal to the expected one.";

    EXPECT_LE(std::fabs(mat_d_1(mid_row, mid_col) - 5.5), DBL_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_LE(std::fabs(mat_f_1(mid_row, mid_col) - 5.5), FLT_EPSILON)
            << "Elements of the matrix are not equal to the expected one.";
    EXPECT_EQ(mat_i_1(mid_row, mid_col), 5)
            << "Elements of the matrix are not equal to the expected one.";
}

TEST_F(MatrixTest, MatrixMultiplicationDBL) {

    math::Matrix<double> m1, m2, m3;
    std::vector<double> result(8);

    m1.resize(4, 2);
    m2.resize(2, 3);

    result = {7.,  21., 7.,
              24., 81., 30.,
              21., 63., 21.,
              27., 78., 25.};

    m1 = {1., 2.,
          3., 9.,
          3., 6.,
          4., 7.};

    m2 = {5., 9., 1.,
          1., 6., 3.};

    m3 = m1 * m2;

    EXPECT_EQ(m3.getRows(), 4) << "The resulting matrix has wrong number of rows.";
    EXPECT_EQ(m3.getCols(), 3) << "The resulting matrix has wrong number of columns.";

    for(Index_t n = 0; n < result.size(); ++n) {
        EXPECT_LE(std::fabs(m3[n] - result[n]), DBL_EPSILON)
                << "The resulting matrix differ from the reference at " << n
                << "-th element.";
    }
}

TEST_F(MatrixTest, MatrixMultiplicationFLT) {

    math::Matrix<float> m1, m2, m3;
    std::vector<float> result(8);

    m1.resize(4, 2);
    m2.resize(2, 3);

    result = {7.F,  21.F, 7.F,
              24.F, 81.F, 30.F,
              21.F, 63.F, 21.F,
              27.F, 78.F, 25.F};

    m1 = {1.F, 2.F,
          3.F, 9.F,
          3.F, 6.F,
          4.F, 7.F};

    m2 = {5.F, 9.F, 1.F,
          1.F, 6.F, 3.F};

    m3 = m1 * m2;

    EXPECT_EQ(m3.getRows(), 4) << "The resulting matrix has wrong number of rows";
    EXPECT_EQ(m3.getCols(), 3) << "The resulting matrix has wrong number of columns";

    for(Index_t n = 0; n < result.size(); ++n) {
        EXPECT_LE(std::fabs(m3[n] - result[n]), FLT_EPSILON)
                << "The resulting matrix differ from the reference at " << n
                << "-th element.";
    }
}

TEST_F(MatrixTest, MatrixMultiplicationINT) {

    math::Matrix<float> m1, m2, m3;
    std::vector<float> result(8);

    m1.resize(4, 2);
    m2.resize(2, 3);

    result = {7,  21, 7,
              24, 81, 30,
              21, 63, 21,
              27, 78, 25};

    m1 = {1, 2,
          3, 9,
          3, 6,
          4, 7};

    m2 = {5, 9, 1,
          1, 6, 3};

    m3 = m1 * m2;

    EXPECT_EQ(m3.getRows(), 4) << "The resulting matrix has wrong number of rows";
    EXPECT_EQ(m3.getCols(), 3) << "The resulting matrix has wrong number of columns";

    for(Index_t n = 0; n < result.size(); ++n) {
        EXPECT_EQ(m3[n], result[n])
                << "The resulting matrix differ from the reference at " << n
                << "-th element.";
    }
}

} /* namespace tests */
