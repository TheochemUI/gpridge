/*
 * FieldTest.cpp
 *
 *  Created on: 26 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "FieldTest.h"

namespace tests {

FieldTest::FieldTest() {
    // TODO Auto-generated constructor stub

}

FieldTest::~FieldTest() {
    // TODO Auto-generated destructor stub
}

TEST_F(FieldTest, Resize1D) {

    gpr::Field<double> field;
    Index_t size = 10;

    field.resize(size);

    EXPECT_EQ(field.getDimensions(), 1)
            << "The field has the wrong number of dimensions..";
    EXPECT_EQ(field.getSize(0), size)
                << "The field has wrong number of elements.";
}

TEST_F(FieldTest, Resize2D) {

    gpr::Field<double> field;
    Index_t size_i = 3;
    Index_t size_j = 10;

    field.resize(size_i, size_j);

    EXPECT_EQ(field.getDimensions(), size_i)
            << "The field has the wrong number of dimensions..";
    EXPECT_EQ(field.getSize(0), size_j)
                << "The field has wrong number of elements in 0th dimension.";
    EXPECT_EQ(field.getSize(1), size_j)
                << "The field has wrong number of elements in 1st dimension.";
    EXPECT_EQ(field.getSize(2), size_j)
                << "The field has wrong number of elements in 3rd dimension.";
}

TEST_F(FieldTest, ExtractDimension) {
    gpr::Field<int> field1, field2;
    Index_t size_i = 3;
    Index_t size_j = 10;
    std::vector<int> ref(size_j);

    field1.resize(size_i, size_j);
    field2.resize(1, field1.getSize(0));

    ref = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    for(Index_t n = 0; n < field1.getDimensions(); ++n) {
        for(Index_t m = 0; m < field1.getSize(n); ++m) {
            field1(n, m) = n + m;
        }
    }

    field2 = field1.exctract(1);

    for(Index_t n = 0; n < field2.getSize(0); ++n) {
        EXPECT_EQ(field2(0, n), ref[n])
                    << "The field has wrong values.";
    }
}

TEST_F(FieldTest, OperatorStarEqScalar) {
    gpr::Field<int> field;
    Index_t size_i = 3;
    Index_t size_j = 10;
    std::vector<int> ref(size_j);
    int factor = -1;

    field.resize(size_i, size_j);

    ref = {-1, -2, -3, -4, -5, -6, -7, -8, -9, -10};

    for(Index_t n = 0; n < field.getDimensions(); ++n) {
        for(Index_t m = 0; m < field.getSize(n); ++m) {
            field(n, m) = n + m;
        }
    }

    field *= factor;

    for(Index_t n = 0; n < field.getSize(1); ++n) {
        EXPECT_EQ(field(1, n), ref[n])
                    << "The field has wrong values.";
    }
}

TEST_F(FieldTest, OperatorPlusEqVector) {
    gpr::Field<int> field;
    Index_t size_i = 3;
    Index_t size_j = 10;
    std::vector<int> data(size_j);
    std::vector<int> ref(size_j);

    field.resize(size_i, size_j);

    data = {-2, -3, -4, -5, -6, -7, -8, -9, -10, -11};
    ref = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};

    for(Index_t n = 0; n < field.getDimensions(); ++n) {
        for(Index_t m = 0; m < field.getSize(n); ++m) {
            field(n, m) = n + m;
        }
    }

    field += data;

    for(Index_t n = 0; n < field.getSize(1); ++n) {
        EXPECT_EQ(field(1, n), ref[n])
                    << "The field has wrong values.";
    }
}

TEST_F(FieldTest, OperatorEqVector) {
    gpr::Field<int> field;
    Index_t size_i = 3;
    Index_t size_j = 10;
    std::vector<int> data(size_j);

    field.resize(size_i, size_j);

    data = {-2, -3, -4, -5, -6, -7, -8, -9, -10, -11};

    field = data;

    for(Index_t n = 0; n < field.getSize(1); ++n) {
        EXPECT_EQ(field(1, n), data[n])
                    << "The field has wrong values.";
    }
}

TEST_F(FieldTest, OperatorParentheses) {
    gpr::Field<int> field;
    Index_t size_i = 3;
    Index_t size_j = 10;
    int ref_value = 5;

    field.resize(size_i, size_j);

    field(1, 6) = ref_value;

    EXPECT_EQ(field(1, 6), ref_value)
                << "The field has wrong value.";
}


} /* namespace tests */
