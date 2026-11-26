// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// The child-process worker behind the pentamer pins must report a dead or
// missing python as a readable error, not die of SIGPIPE, and must not leak
// descriptors when it cannot be created. Nothing here imports ASE.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "AseOracle.h"

namespace {

using ase_oracle::AseLennardJones;
using ase_oracle::kAtoms;

TEST(AseOraclePipeTest,
     MissingModuleAndBrokenPipeReportReadableErrorWithoutSigpipe)
{
    double coords[3 * kAtoms] = {};
    double forces[3 * kAtoms] = {};
    double energy = 0.0;

    // 1. Missing python module must throw a readable runtime_error naming
    // exit status rather than failing with generic "read failed" or SIGPIPE.
    try {
        AseLennardJones missing("python3",
                                "import definitely_nonexistent_ase_mod_xyz\n");
        missing.evaluate(coords, forces, &energy);
        FAIL() << "expected std::runtime_error for missing module";
    } catch (const std::runtime_error& err) {
        const std::string msg = err.what();
        EXPECT_NE(msg.find("exit"), std::string::npos) << msg;
    }

    // 2. Writing to a child that closed stdin and exited must not kill the
    // test with SIGPIPE (exit 141); it must throw with the child's exit code.
    try {
        AseLennardJones broken("python3",
                               "import sys\n"
                               "sys.stdin.close()\n"
                               "sys.stdout.buffer.write(b'R')\n"
                               "sys.stdout.buffer.flush()\n"
                               "sys.exit(42)\n");
        broken.evaluate(coords, forces, &energy);
        FAIL() << "expected std::runtime_error for broken pipe";
    } catch (const std::runtime_error& err) {
        const std::string msg = err.what();
        EXPECT_NE(msg.find("42"), std::string::npos) << msg;
    }
}

// Exhausts the descriptor table, then frees exactly two slots. The first
// pipe takes both and the second pipe fails with EMFILE.
TEST(AseOraclePipeTest, SecondPipeFailureClosesTheFirstPipe)
{
    rlimit original{};
    ASSERT_EQ(getrlimit(RLIMIT_NOFILE, &original), 0);
    rlimit limited = original;
    limited.rlim_cur = std::min<rlim_t>(original.rlim_cur, 256);
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &limited), 0);

    std::vector<int> filler;
    for (;;) {
        const int fd = open("/dev/null", O_RDONLY);
        if (fd < 0) break;
        filler.push_back(fd);
    }
    ASSERT_GE(filler.size(), static_cast<std::size_t>(4));
    close(filler.back());
    filler.pop_back();
    close(filler.back());
    filler.pop_back();

    bool threw = false;
    try {
        AseLennardJones oracle("python3", "pass\n");
    } catch (const std::runtime_error&) {
        threw = true;
    }

    const int first = open("/dev/null", O_RDONLY);
    const int second = open("/dev/null", O_RDONLY);
    const bool both_free = first >= 0 && second >= 0;
    if (first >= 0) close(first);
    if (second >= 0) close(second);
    for (const int fd: filler)
        close(fd);
    ASSERT_EQ(setrlimit(RLIMIT_NOFILE, &original), 0);

    EXPECT_TRUE(threw);
    EXPECT_TRUE(both_free) << "the first pipe leaked its descriptors";
}

}  // namespace
