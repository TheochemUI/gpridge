/*
 * IOManagerTest.h
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_FILEMANAGERTEST_H_
#define TESTS_FILEMANAGERTEST_H_

#include "../../../managers/io/FileManager.h"
#include <gtest/gtest.h>

namespace tests {

class FileManagerTest : public ::testing::Test{
protected:
    FileManagerTest();
    virtual ~FileManagerTest();

    io::FileManager io_manager;
};

} /* namespace tests */

#endif /* TESTS_FILEMANAGERTEST_H_ */
