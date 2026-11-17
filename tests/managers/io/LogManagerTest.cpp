// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <iostream>
#include <sstream>

#include "../../../managers/io/LogManager.h"

namespace {

std::string captured_write(gpr::io::LogManager& log)
{
    std::ostringstream captured;
    std::streambuf* previous = std::clog.rdbuf(captured.rdbuf());
    log << "hello " << 3 << "\n";
    std::clog.rdbuf(previous);
    return captured.str();
}

}  // namespace

TEST(LogManagerTest, AWriteReachesStdClogByDefault)
{
    gpr::io::LogManager log;
    EXPECT_TRUE(log.enabled());
    EXPECT_EQ(captured_write(log), "hello 3\n");
}

TEST(LogManagerTest, ADisabledLogDiscardsWhatIsWritten)
{
    gpr::io::LogManager log;
    log.setEnabled(false);
    EXPECT_FALSE(log.enabled());
    EXPECT_TRUE(captured_write(log).empty());
}

TEST(LogManagerTest, ALogCanBeEnabledAgain)
{
    gpr::io::LogManager log;
    log.setEnabled(false);
    log.setEnabled(true);
    EXPECT_EQ(captured_write(log), "hello 3\n");
}
