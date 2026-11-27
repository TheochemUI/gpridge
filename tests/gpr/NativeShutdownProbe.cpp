// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
pid_t registration_pid = -1;

void recordShutdown()
{
    // Open MPI may fork a helper after loading this probe. The child inherits
    // the parent's atexit list, but it is not a gpridge rank and must not be
    // counted as an additional gprn shutdown.
    if (getpid() != registration_pid) return;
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
    std::array<char, 4096> executable{};
    const ssize_t size =
        readlink("/proc/self/exe", executable.data(), executable.size() - 1);
    if (size <= 0) return;
    const std::string path(executable.data(), static_cast<std::size_t>(size));
    const std::size_t slash = path.find_last_of('/');
    const std::string name =
        slash == std::string::npos ? path : path.substr(slash + 1);
    // A bare Open MPI singleton execs its orted helper with LD_PRELOAD still
    // set. That helper is not a gpridge rank and must not register this probe.
    if (name != "gprn") return;
    registration_pid = getpid();
    std::atexit(recordShutdown);
}
}  // namespace
