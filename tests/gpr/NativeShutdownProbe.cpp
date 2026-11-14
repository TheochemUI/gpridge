// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
void recordShutdown()
{
    const char* directory = std::getenv("GPR_TEST_SHUTDOWN_DIRECTORY");
    if (!directory) return;
    const std::string path =
        std::string(directory) + "/" + std::to_string(getpid());
    if (FILE* file = std::fopen(path.c_str(), "w")) {
        std::fputs("exit handlers ran\n", file);
        std::fclose(file);
    }
}

__attribute__((constructor)) void registerShutdown()
{
    std::atexit(recordShutdown);
}
}  // namespace
