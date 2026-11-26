// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Starts a program without a shell. Declared at file scope: an
// `extern "C" char** environ` inside an anonymous namespace has internal
// linkage, and the link then looks for (anonymous namespace)::environ.

#pragma once

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#endif

#include <cerrno>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if !defined(__APPLE__)
extern "C" char** environ;
#endif

// macOS has no POSIX environ symbol. *_NSGetEnviron() is that array.
inline char** processEnvironment()
{
#if defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

// Runs executable with arguments. argv is the executable plus those
// arguments, with no shell, so a quote or a space in the path stays one
// argument. A name with no slash is looked up on PATH. Combined stdout
// and stderr are written to combined_output. Returns the exit code, or
// -1 when the process does not start or does not exit.
inline int runExecutable(const std::string& executable,
                         const std::vector<std::string>& arguments,
                         const std::string& combined_output)
{
    std::vector<char*> argv;
    argv.reserve(arguments.size() + 2);
    argv.push_back(const_cast<char*>(executable.c_str()));
    for (const std::string& argument: arguments)
        argv.push_back(const_cast<char*>(argument.c_str()));
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) return -1;
    struct ActionsGuard {
        posix_spawn_file_actions_t* actions;
        ~ActionsGuard()
        {
            posix_spawn_file_actions_destroy(actions);
        }
    } guard{&actions};
    if (posix_spawn_file_actions_addopen(
            &actions, STDOUT_FILENO, combined_output.c_str(),
            O_WRONLY | O_CREAT | O_TRUNC, 0644) != 0)
        return -1;
    if (posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO,
                                         STDERR_FILENO) != 0)
        return -1;

    pid_t child = 0;
    const int spawned =
        posix_spawnp(&child, executable.c_str(), &actions, nullptr, argv.data(),
                     processEnvironment());
    if (spawned != 0) {
        std::ofstream error(combined_output);
        error << "could not start " << executable << ": "
              << std::strerror(spawned) << '\n';
        return -1;
    }
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited != child || !WIFEXITED(status)) return -1;
    return WEXITSTATUS(status);
}
