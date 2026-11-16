// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// --linalg-threads must reach the team factor, the triangular solves and the
// Gram of the inverse, and the bits must not follow the count: a search that
// runs on more threads takes the oracle calls of the one-thread search.

#include <gtest/gtest.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <Eigen/Dense>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../../../gpr/linalg/LinalgThreads.h"
#include "../../../gpr/linalg/TeamFactor.h"

namespace {

// CPU clock ticks of every thread of this process, keyed by thread id.
std::map<long, long> threadTicks()
{
    std::map<long, long> ticks;
    for (const auto& entry:
         std::filesystem::directory_iterator("/proc/self/task")) {
        std::ifstream stat(entry.path() / "stat");
        std::string line;
        if (!std::getline(stat, line)) continue;
        // Fields after the parenthesised command: state is field 3, utime
        // and stime are fields 14 and 15.
        std::istringstream rest(line.substr(line.rfind(')') + 2));
        std::string field;
        long utime = 0, stime = 0;
        for (int index = 3; index <= 15 && rest >> field; ++index) {
            if (index == 14) utime = std::stol(field);
            if (index == 15) stime = std::stol(field);
        }
        ticks[std::stol(entry.path().filename().string())] = utime + stime;
    }
    return ticks;
}

Eigen::MatrixXd spd(Eigen::Index n, unsigned seed)
{
    std::srand(seed);
    const Eigen::MatrixXd a = Eigen::MatrixXd::Random(n, n);
    return a * a.transpose() +
           static_cast<double>(n) * Eigen::MatrixXd::Identity(n, n);
}

struct Outputs {
    Eigen::MatrixXd factor, forward, back, gram;
};

Outputs run(const Eigen::MatrixXd& covariance, const Eigen::MatrixXd& rhs)
{
    Outputs out;
    out.factor = covariance;
    EXPECT_TRUE(gpr::linalg::teamCholeskyLower(out.factor));
    out.factor.triangularView<Eigen::StrictlyUpper>().setZero();
    out.forward = rhs;
    gpr::linalg::teamSolveLower(out.factor, true, out.forward);
    out.back = rhs;
    gpr::linalg::teamSolveLower(out.factor, false, out.back);
    Eigen::MatrixXd inverse_factor =
        Eigen::MatrixXd::Identity(covariance.rows(), covariance.cols());
    gpr::linalg::teamSolveLower(out.factor, true, inverse_factor);
    out.gram.resize(covariance.rows(), covariance.cols());
    gpr::linalg::teamSymmetricGram(
        inverse_factor.data(), inverse_factor.outerStride(), out.gram.data(),
        out.gram.outerStride(), inverse_factor.rows());
    return out;
}

bool sameBits(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           std::memcmp(a.data(), b.data(),
                       sizeof(double) * static_cast<std::size_t>(a.size())) ==
               0;
}

void expectSameBits(const Outputs& a, const Outputs& b, const char* what)
{
    EXPECT_TRUE(sameBits(a.factor, b.factor)) << what << ": factor";
    EXPECT_TRUE(sameBits(a.forward, b.forward)) << what << ": forward solve";
    EXPECT_TRUE(sameBits(a.back, b.back)) << what << ": back solve";
    EXPECT_TRUE(sameBits(a.gram, b.gram)) << what << ": inverse Gram";
}

TEST(TeamKernelThreads, ConfiguredCountReachesFactorSolveAndGram)
{
    const Eigen::MatrixXd covariance = spd(1024, 7);
    std::srand(11);
    const Eigen::MatrixXd rhs = Eigen::MatrixXd::Random(1024, 512);

    gpr::linalg::configureLinalgThreads(1);
    const Outputs serial = run(covariance, rhs);

    gpr::linalg::configureLinalgThreads(4);
    const long caller = static_cast<long>(syscall(SYS_gettid));
    const auto before = threadTicks();
    Outputs threaded;
    const auto start = std::chrono::steady_clock::now();
    do {
        threaded = run(covariance, rhs);
    } while (std::chrono::steady_clock::now() - start <
             std::chrono::milliseconds(500));
    const auto after = threadTicks();
    gpr::linalg::configureLinalgThreads(1);

    int busy_helpers = 0;
    for (const auto& [tid, ticks]: after) {
        if (tid == caller) continue;
        const auto earlier = before.find(tid);
        const long previous = earlier == before.end() ? 0 : earlier->second;
        if (ticks > previous) ++busy_helpers;
    }
    EXPECT_GE(busy_helpers, 1)
        << "no thread besides the caller ran the team kernels";
    expectSameBits(serial, threaded, "1024 x 512");
}

TEST(TeamKernelThreads, BitsDoNotFollowTheThreadCount)
{
    const Eigen::Index orders[] = {31, 32, 47, 100, 257, 515, 1100};
    const Eigen::Index columns[] = {1, 2, 5, 33, 67, 301};
    for (const Eigen::Index n: orders) {
        const Eigen::MatrixXd covariance =
            spd(n, static_cast<unsigned>(n));
        for (const Eigen::Index cols: columns) {
            std::srand(static_cast<unsigned>(n * 131 + cols));
            const Eigen::MatrixXd rhs = Eigen::MatrixXd::Random(n, cols);
            gpr::linalg::configureLinalgThreads(1);
            const Outputs serial = run(covariance, rhs);
            for (const int threads: {2, 3, 8}) {
                gpr::linalg::configureLinalgThreads(threads);
                const Outputs threaded = run(covariance, rhs);
                const std::string what = std::to_string(n) + " x " +
                                         std::to_string(cols) + " on " +
                                         std::to_string(threads);
                expectSameBits(serial, threaded, what.c_str());
            }
        }
    }
    gpr::linalg::configureLinalgThreads(1);
}

}  // namespace
