// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cstdlib>

#include "gpr/linalg/EnvironmentGpuExecutor.h"

// The host exports this optional hook, as an oracle runtime can do.
extern "C" void foreign_environment_runtime_hook() { }

TEST(EnvironmentGpuExecutorTest, OptionalDeviceHooksCannotBindToTheHost)
{
    const char* library = std::getenv("GPR_TEST_ENVIRONMENT_LIBRARY");
    ASSERT_NE(library, nullptr);
    EXPECT_NO_THROW({ gpr::linalg::EnvironmentGpuExecutor device(library); });
}
