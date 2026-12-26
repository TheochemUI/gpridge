// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../../../gpr/ml/RgminAbi.h"
#include "../../../gpr/ml/RgminLbfgs.h"

namespace gpr {
namespace tests {

namespace {
void rejectThrowingObjective(bool nonstandard, bool throw_after_trial)
{
    const Eigen::VectorXd initial = Eigen::VectorXd::Ones(2);
    Eigen::VectorXd w = initial;
    int evaluations = 0;
    auto objective = [&](const Eigen::VectorXd& x, double& energy,
                         Eigen::VectorXd& gradient) {
        if (++evaluations > (throw_after_trial ? 1 : 0)) {
            if (nonstandard) throw 17;
            throw std::runtime_error("rejected L-BFGS trial");
        }
        energy = x.squaredNorm();
        gradient = 2.0 * x;
    };
    funcmin::RgminLbfgs optimizer;
    optimizer.minimize(w, objective);
    std::exit(optimizer.failedOptim && w == initial ? 0 : 1);
}
}  // namespace

TEST(RgminLbfgsTest, ContainsObjectiveExceptions)
{
    EXPECT_EXIT(rejectThrowingObjective(false, false),
                ::testing::ExitedWithCode(0), "rejected L-BFGS trial");
}

TEST(RgminLbfgsTest, ContainsNonstandardExceptions)
{
    EXPECT_EXIT(rejectThrowingObjective(true, false),
                ::testing::ExitedWithCode(0), "non-standard exception");
}

TEST(RgminLbfgsTest, DoesNotPublishTrialAfterCallbackFailure)
{
    EXPECT_EXIT(rejectThrowingObjective(false, true),
                ::testing::ExitedWithCode(0), "rejected L-BFGS trial");
}

TEST(RgminLbfgsTest, QuadraticBowlReachesOrigin)
{
    Eigen::VectorXd w(2);
    w << 3.0, -4.0;
    auto bowl = [](const Eigen::VectorXd& x, double& e, Eigen::VectorXd& g) {
        e = x.squaredNorm();
        g = 2.0 * x;
    };
    funcmin::RgminLbfgs opt;
    opt.maxiter = 50;
    opt.gtol = 1e-10;
    opt.memory = 10;
    opt.minimize(w, bowl);
    EXPECT_FALSE(opt.failedOptim);
    EXPECT_NEAR(w(0), 0.0, 1e-6);
    EXPECT_NEAR(w(1), 0.0, 1e-6);
}

TEST(RgminLbfgsTest, EmptyIterateFailsClosed)
{
    Eigen::VectorXd w(0);
    auto bowl = [](const Eigen::VectorXd&, double& e, Eigen::VectorXd&) {
        e = 0.0;
    };
    funcmin::RgminLbfgs opt;
    opt.minimize(w, bowl);
    EXPECT_TRUE(opt.failedOptim);
}

TEST(RgminLbfgsTest, RosenbrockReachesClassicMinimum)
{
    Eigen::VectorXd w(2);
    w << -1.2, 1.0;
    int evals = 0;
    auto rosen = [&](const Eigen::VectorXd& x, double& e, Eigen::VectorXd& g) {
        ++evals;
        const double a = 1.0 - x(0);
        const double b = x(1) - x(0) * x(0);
        e = a * a + 100.0 * b * b;
        g(0) = -2.0 * a - 400.0 * x(0) * b;
        g(1) = 200.0 * b;
    };
    funcmin::RgminLbfgs opt;
    opt.maxiter = 80;
    opt.gtol = 1e-8;
    opt.memory = 10;
    opt.minimize(w, rosen);
    EXPECT_FALSE(opt.failedOptim);
    EXPECT_NEAR(w(0), 1.0, 1e-5);
    EXPECT_NEAR(w(1), 1.0, 1e-5);
    EXPECT_LT(opt.lastValue, 1e-10);
    EXPECT_LT(opt.lastSteps, 80u);
    EXPECT_LE(evals, 80u * 10u);
}

TEST(RgminLbfgsTest, BowlSolvesInFewOuterSteps)
{
    Eigen::VectorXd w(2);
    w << 3.0, -4.0;
    int evals = 0;
    auto bowl = [&](const Eigen::VectorXd& x, double& e, Eigen::VectorXd& g) {
        ++evals;
        e = x.squaredNorm();
        g = 2.0 * x;
    };
    funcmin::RgminLbfgs opt;
    opt.maxiter = 20;
    opt.gtol = 1e-10;
    opt.memory = 10;
    opt.minimize(w, bowl);
    EXPECT_FALSE(opt.failedOptim);
    EXPECT_NEAR(w(0), 0.0, 1e-8);
    EXPECT_NEAR(w(1), 0.0, 1e-8);
    EXPECT_LE(opt.lastSteps, 5u);
    EXPECT_LE(evals, 16);
}

namespace {
std::atomic<int> rejection_checks{0};

std::string rejectedStamp()
{
    ++rejection_checks;
    return "rejected library stamp";
}
}  // namespace

TEST(RgminAbiTest, SharesOneRejectionAcrossThreadsAndIsolatesOtherLibraries)
{
    std::atomic<int> rejections{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < 8; ++i) {
        workers.emplace_back([&] {
            try {
                native_abi::requireCompatible<rejectedStamp>();
            } catch (const std::runtime_error& error) {
                if (std::string(error.what()) == "rejected library stamp")
                    ++rejections;
            }
        });
    }
    for (auto& worker: workers)
        worker.join();
    EXPECT_EQ(rejection_checks.load(), 1);
    EXPECT_EQ(rejections.load(), 8);
    EXPECT_NO_THROW(rgmin_abi::requireCompatibleLibrary());
}

TEST(RgminAbiTest, LinkedLibraryAcceptsTheHeaderStamp)
{
    const auto header = gpr::rgmin_abi::headerStamp();
    const auto library = gpr::rgmin_abi::libraryStamp();
    RecordProperty("header_stamp", gpr::rgmin_abi::describe(header));
    RecordProperty("library_stamp", gpr::rgmin_abi::describe(library));
    EXPECT_EQ(header.major, static_cast<unsigned>(GPR_RGMIN_ABI_MAJOR));
    EXPECT_GE(header.minor, static_cast<unsigned>(GPR_RGMIN_ABI_MIN_MINOR));
    EXPECT_EQ(library.major, header.major);
    EXPECT_EQ(library.layout, header.layout);
    EXPECT_TRUE(gpr::rgmin_abi::linkedLibraryMismatch().empty())
        << gpr::rgmin_abi::linkedLibraryMismatch();
    EXPECT_NO_THROW(gpr::rgmin_abi::requireCompatibleLibrary());
}

TEST(RgminAbiTest, MismatchedStampsAreRefusedWithBothNamed)
{
    const gpr::rgmin_abi::Stamp header{1, 43, 2};
    EXPECT_TRUE(gpr::rgmin_abi::mismatch(header, {1, 43, 2}, true).empty());
    EXPECT_TRUE(gpr::rgmin_abi::mismatch(header, {1, 45, 2}, true).empty());

    const std::string major = gpr::rgmin_abi::mismatch(header, {2, 0, 2}, true);
    EXPECT_NE(major.find("rgmin.h 1.43 layout 2"), std::string::npos) << major;
    EXPECT_NE(major.find("reports 2.0 layout 2"), std::string::npos) << major;

    const std::string layout =
        gpr::rgmin_abi::mismatch(header, {1, 43, 3}, true);
    EXPECT_NE(layout.find("reports 1.43 layout 3"), std::string::npos)
        << layout;

    const std::string rejected =
        gpr::rgmin_abi::mismatch(header, {1, 20, 2}, false);
    EXPECT_NE(rejected.find("reports 1.20 layout 2"), std::string::npos)
        << rejected;
    EXPECT_NE(rejected.find("rejects the header's stamp"), std::string::npos)
        << rejected;
}

}  // namespace tests
}  // namespace gpr
