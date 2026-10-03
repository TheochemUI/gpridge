// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <sys/resource.h>
#include <unistd.h>

#include "../../../gpr/observation_models/LikGaussian.h"

TEST(LikelihoodStorage, DiagonalNeedsOnlyLinearAdditionalStorage)
{
    EXPECT_EXIT(
        {
            gpr::LikGaussian likelihood;
            likelihood.setSigma2(0.125);
            const gpr::Coord rows = gpr::Coord::Zero(4096, 7);
            rlimit limit{};
            if (getrlimit(RLIMIT_AS, &limit) != 0) _exit(2);
            unsigned long pages = 0;
            {
                std::ifstream statm("/proc/self/statm");
                if (!(statm >> pages)) _exit(3);
            }
            const long page_size = sysconf(_SC_PAGESIZE);
            if (page_size <= 0) _exit(4);
            // The query vector needs 32 KiB; a 4096-square temporary needs
            // 128 MiB. Limit only this child, with 4 MiB for the query.
            const rlim_t requested = static_cast<rlim_t>(pages) * page_size +
                                       4 * 1024 * 1024;
            limit.rlim_cur = std::min(limit.rlim_cur, requested);
            if (setrlimit(RLIMIT_AS, &limit) != 0) _exit(5);
            const Eigen::VectorXd diagonal =
                likelihood.evaluateTrainingVariance(rows);
            _exit(diagonal.size() == rows.rows() &&
                          (diagonal.array() == 0.125).all()
                      ? 0
                      : 6);
        },
        ::testing::ExitedWithCode(0), "");
}
