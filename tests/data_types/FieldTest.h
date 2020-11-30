/*
 * FieldTest.h
 *
 *  Created on: 26 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_FIELDTEST_H_
#define TESTS_FIELDTEST_H_

#include "../../../data_types/Field.h"
#include <gtest/gtest.h>

namespace tests {

class FieldTest : public ::testing::Test {
public:
    FieldTest();
    virtual ~FieldTest();
};

} /* namespace tests */

#endif /* TESTS_FIELDTEST_H_ */
