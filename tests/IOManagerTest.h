/*
 * IOManagerTest.h
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_IOMANAGERTEST_H_
#define TESTS_IOMANAGERTEST_H_

#include <gtest/gtest.h>
#include "../managers/io/IOManager.h"

namespace tests {

class IOManagerTest : public ::testing::Test{
public:
    IOManagerTest();
    virtual ~IOManagerTest();

    io::IOManager io_manager;
};

} /* namespace tests */

#endif /* TESTS_IOMANAGERTEST_H_ */
