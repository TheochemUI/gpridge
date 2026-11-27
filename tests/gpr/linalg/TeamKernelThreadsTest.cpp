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

#include "../../../gpr/linalg/DenseFactorOperations.h"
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

// Threads besides the caller that gained CPU time while `work` repeated for
// half a second on four linalg threads.
template <class Work>
int busyHelpers(Work work)
{
    gpr::linalg::configureLinalgThreads(4);
    const long caller = static_cast<long>(syscall(SYS_gettid));
    const auto before = threadTicks();
    const auto start = std::chrono::steady_clock::now();
    do {
        work();
    } while (std::chrono::steady_clock::now() - start <
             std::chrono::milliseconds(500));
    const auto after = threadTicks();
    gpr::linalg::configureLinalgThreads(1);
    int busy = 0;
    for (const auto& [tid, ticks]: after) {
        if (tid == caller) continue;
        const auto earlier = before.find(tid);
        const long previous = earlier == before.end() ? 0 : earlier->second;
        if (ticks > previous) ++busy;
    }
    return busy;
}

TEST(TeamKernelThreads, ConfiguredCountReachesFactorSolveAndGram)
{
    const Eigen::MatrixXd covariance = spd(1024, 7);
    std::srand(11);
    const Eigen::MatrixXd rhs = Eigen::MatrixXd::Random(1024, 512);

    gpr::linalg::configureLinalgThreads(1);
    const Outputs serial = run(covariance, rhs);

    // Each kernel on its own, so a factor left on the caller cannot hide
    // behind threaded solves.
    Eigen::MatrixXd factor;
    EXPECT_GE(busyHelpers([&] {
                  factor = covariance;
                  EXPECT_TRUE(gpr::linalg::teamCholeskyLower(factor));
              }),
              1)
        << "no thread besides the caller ran the team factor";
    Eigen::MatrixXd solved;
    EXPECT_GE(busyHelpers([&] {
                  solved = rhs;
                  gpr::linalg::teamSolveLower(serial.factor, true, solved);
              }),
              1)
        << "no thread besides the caller ran the team solve";
    const Eigen::MatrixXd inverse_factor = serial.factor.inverse();
    Eigen::MatrixXd gram(covariance.rows(), covariance.cols());
    EXPECT_GE(busyHelpers([&] {
                  gpr::linalg::teamSymmetricGram(
                      inverse_factor.data(), inverse_factor.outerStride(),
                      gram.data(), gram.outerStride(), inverse_factor.rows());
              }),
              1)
        << "no thread besides the caller ran the team Gram";

    gpr::linalg::configureLinalgThreads(4);
    const Outputs threaded = run(covariance, rhs);
    gpr::linalg::configureLinalgThreads(1);
    expectSameBits(serial, threaded, "1024 x 512");
}

// A contiguous buffer and a strided view of the same matrix take different
// storage paths through the factor; both must run on the team and give the
// serial bits.
TEST(TeamKernelThreads, StridedAndContiguousFactorsAgree)
{
    const Eigen::Index n = 700;
    const Eigen::MatrixXd covariance = spd(n, 5);
    gpr::linalg::configureLinalgThreads(1);
    Eigen::MatrixXd serial = covariance;
    ASSERT_TRUE(gpr::linalg::teamCholeskyLower(serial));
    for (const int threads: {1, 4}) {
        gpr::linalg::configureLinalgThreads(threads);
        Eigen::MatrixXd contiguous = covariance;
        ASSERT_TRUE(gpr::linalg::teamCholeskyLower(contiguous));
        Eigen::MatrixXd padded = Eigen::MatrixXd::Zero(n + 9, n);
        padded.topRows(n) = covariance;
        ASSERT_TRUE(gpr::linalg::teamCholeskyLower(padded.data(),
                                                   padded.outerStride(), n));
        Eigen::MatrixXd strided = padded.topRows(n);
        contiguous.triangularView<Eigen::StrictlyUpper>() =
            serial.triangularView<Eigen::StrictlyUpper>();
        strided.triangularView<Eigen::StrictlyUpper>() =
            serial.triangularView<Eigen::StrictlyUpper>();
        const std::string what = std::to_string(threads) + " threads";
        EXPECT_TRUE(sameBits(serial, contiguous)) << what << ": contiguous";
        EXPECT_TRUE(sameBits(serial, strided)) << what << ": strided";
    }
    gpr::linalg::configureLinalgThreads(1);
}

TEST(TeamKernelThreads, BitsDoNotFollowTheThreadCount)
{
    const Eigen::Index orders[] = {31, 32, 47, 100, 257, 515, 1100};
    const Eigen::Index columns[] = {1, 2, 5, 33, 67, 301};
    for (const Eigen::Index n: orders) {
        const Eigen::MatrixXd covariance = spd(n, static_cast<unsigned>(n));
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

// The dense factor operations are the serial Eigen expressions to the bit in
// every build, including the one whose solves run on the team: a search that
// takes its factor and solves from them takes the same oracle calls whether
// or not the library was built with OpenMP. A vector and a one-column matrix
// are separate cases, since Eigen runs a different kernel for each.
TEST(TeamKernelThreads, DenseFactorOperationsTakeTheSerialEigenBits)
{
    for (const Eigen::Index n: {20, 100, 257}) {
        const Eigen::MatrixXd covariance = spd(n, static_cast<unsigned>(n));
        Eigen::MatrixXd lower = covariance;
        {
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> reference(lower);
            ASSERT_EQ(reference.info(), Eigen::Success);
        }
        lower.triangularView<Eigen::StrictlyUpper>().setZero();
        std::srand(static_cast<unsigned>(n));
        const Eigen::VectorXd vector = Eigen::VectorXd::Random(n);
        const Eigen::MatrixXd one = Eigen::MatrixXd::Random(n, 1);
        const Eigen::MatrixXd five = Eigen::MatrixXd::Random(n, 5);
        for (const int threads: {1, 4}) {
            gpr::linalg::configureLinalgThreads(threads);
            const std::string what =
                std::to_string(n) + " on " + std::to_string(threads);

            Eigen::MatrixXd factor = covariance;
            ASSERT_TRUE(gpr::linalg::teamCholeskyLower(factor));
            factor.triangularView<Eigen::StrictlyUpper>().setZero();
            EXPECT_TRUE(sameBits(lower, factor)) << what << ": factor";

            const Eigen::VectorXd forward =
                lower.triangularView<Eigen::Lower>().solve(vector);
            EXPECT_TRUE(
                sameBits(forward, gpr::linalg::forward_solve(lower, vector)))
                << what << ": forward solve of a vector";
            const Eigen::VectorXd back =
                lower.transpose().triangularView<Eigen::Upper>().solve(vector);
            EXPECT_TRUE(sameBits(back, gpr::linalg::back_solve(lower, vector)))
                << what << ": back solve of a vector";

            for (const Eigen::MatrixXd* rhs: {&one, &five}) {
                const Eigen::MatrixXd forward_mat =
                    lower.triangularView<Eigen::Lower>().solve(*rhs);
                EXPECT_TRUE(sameBits(
                    forward_mat, gpr::linalg::forward_solve_mat(lower, *rhs)))
                    << what << ": forward solve of " << rhs->cols()
                    << " columns";
                const Eigen::MatrixXd back_mat =
                    lower.transpose().triangularView<Eigen::Upper>().solve(
                        *rhs);
                EXPECT_TRUE(sameBits(back_mat,
                                     gpr::linalg::back_solve_mat(lower, *rhs)))
                    << what << ": back solve of " << rhs->cols() << " columns";
            }

            const Eigen::MatrixXd inverse_factor =
                lower.triangularView<Eigen::Lower>().solve(
                    Eigen::MatrixXd::Identity(n, n));
            Eigen::MatrixXd inverse(n, n);
            inverse.noalias() = inverse_factor.transpose() * inverse_factor;
            EXPECT_TRUE(sameBits(inverse, gpr::linalg::cholesky_inverse(lower)))
                << what << ": inverse";
        }
    }
    gpr::linalg::configureLinalgThreads(1);
}

}  // namespace
