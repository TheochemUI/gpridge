// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// A child-process worker that evaluates ASE's LennardJones for the
// pentamer tests. Its pipe handling is covered by AseOraclePipeTest.cpp,
// which does not need ASE.

#pragma once

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ase_oracle {

constexpr int kAtoms = 5;

// The Python pin's oracle is ASE's LennardJones. NumPy's power ufunc does
// not round like a scalar cube, so a reimplementation drifts by an ulp and
// the longer max-atom search takes a different path. This worker is that
// calculator: epsilon = 1, sigma = 1, rc = 30, smooth = False, cell 30 A,
// pbc off.
class AseLennardJones {
public:
    AseLennardJones() : AseLennardJones(defaultPython(), kScript) { }

    AseLennardJones(const char* python_bin, const char* script)
    {
        int to_child[2] = {-1, -1};
        int from_child[2] = {-1, -1};
        if (pipe(to_child) != 0)
            throw std::runtime_error("ASE oracle pipe failed");
        if (pipe(from_child) != 0) {
            close(to_child[0]);
            close(to_child[1]);
            throw std::runtime_error("ASE oracle pipe failed");
        }
        pid_ = fork();
        if (pid_ < 0) {
            close(to_child[0]);
            close(to_child[1]);
            close(from_child[0]);
            close(from_child[1]);
            throw std::runtime_error("ASE oracle fork failed");
        }
        if (pid_ == 0) {
            dup2(to_child[0], STDIN_FILENO);
            dup2(from_child[1], STDOUT_FILENO);
            close(to_child[0]);
            close(to_child[1]);
            close(from_child[0]);
            close(from_child[1]);
            execlp(python_bin, python_bin, "-c", script,
                   static_cast<char*>(nullptr));
            _exit(127);
        }
        close(to_child[0]);
        close(from_child[1]);
        to_child_ = to_child[1];
        from_child_ = from_child[0];
        char ready = 0;
        if (!readAll(from_child_, &ready, 1) || ready != 'R') {
            throw std::runtime_error("ASE oracle startup failed: " +
                                     describeChildExit());
        }
    }

    ~AseLennardJones()
    {
        if (to_child_ >= 0) close(to_child_);
        if (from_child_ >= 0) close(from_child_);
        if (pid_ > 0) {
            int status = 0;
            while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) { }
        }
    }

    AseLennardJones(const AseLennardJones&) = delete;
    AseLennardJones& operator=(const AseLennardJones&) = delete;

    void evaluate(const double* positions, double* forces, double* energy)
    {
        if (!writeAll(to_child_, positions, sizeof(double) * 3 * kAtoms)) {
            throw std::runtime_error("ASE oracle write failed: " +
                                     describeChildExit());
        }
        double reply[1 + 3 * kAtoms];
        if (!readAll(from_child_, reply, sizeof(reply))) {
            throw std::runtime_error("ASE oracle read failed: " +
                                     describeChildExit());
        }
        if (energy) *energy = reply[0];
        if (forces) std::memcpy(forces, reply + 1, sizeof(double) * 3 * kAtoms);
    }

private:
    static const char* defaultPython()
    {
        const char* env = std::getenv("GPR_ASE_PYTHON");
        return (env != nullptr && env[0] != '\0') ? env : "python3";
    }

    static ssize_t writeWithoutSigpipe(int fd, const void* data,
                                       std::size_t bytes)
    {
        sigset_t sigpipe_mask;
        sigemptyset(&sigpipe_mask);
        sigaddset(&sigpipe_mask, SIGPIPE);
        sigset_t old_mask;
        const bool masked =
            pthread_sigmask(SIG_BLOCK, &sigpipe_mask, &old_mask) == 0;
        bool was_pending = false;
        if (masked) {
            sigset_t pending;
            sigemptyset(&pending);
            was_pending = sigpending(&pending) == 0 &&
                          sigismember(&pending, SIGPIPE) == 1;
        }

        ssize_t wrote = -1;
        int saved_errno = 0;
        do {
            wrote = ::write(fd, data, bytes);
            saved_errno = errno;
        } while (wrote < 0 && saved_errno == EINTR);

        if (masked) {
            if (wrote < 0 && saved_errno == EPIPE && !was_pending) {
                timespec zero{0, 0};
                sigtimedwait(&sigpipe_mask, nullptr, &zero);
            }
            pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
        }
        errno = saved_errno;
        return wrote;
    }

    static bool writeAll(int fd, const void* data, std::size_t bytes)
    {
        const auto* cursor = static_cast<const char*>(data);
        while (bytes > 0) {
            const ssize_t wrote = writeWithoutSigpipe(fd, cursor, bytes);
            if (wrote <= 0) return false;
            cursor += wrote;
            bytes -= static_cast<std::size_t>(wrote);
        }
        return true;
    }

    static bool readAll(int fd, void* data, std::size_t bytes)
    {
        auto* cursor = static_cast<char*>(data);
        while (bytes > 0) {
            ssize_t got = -1;
            do {
                got = ::read(fd, cursor, bytes);
            } while (got < 0 && errno == EINTR);
            if (got <= 0) return false;
            cursor += got;
            bytes -= static_cast<std::size_t>(got);
        }
        return true;
    }

    std::string describeChildExit()
    {
        if (to_child_ >= 0) {
            close(to_child_);
            to_child_ = -1;
        }
        if (from_child_ >= 0) {
            close(from_child_);
            from_child_ = -1;
        }
        if (pid_ <= 0) return "child process already closed";
        int status = 0;
        pid_t rc = -1;
        do {
            rc = waitpid(pid_, &status, 0);
        } while (rc < 0 && errno == EINTR);
        pid_ = -1;
        if (rc < 0)
            return std::string("waitpid failed: ") + std::strerror(errno);
        if (WIFEXITED(status)) {
            return "child exited with status " +
                   std::to_string(WEXITSTATUS(status));
        }
        if (WIFSIGNALED(status)) {
            return "child terminated by signal " +
                   std::to_string(WTERMSIG(status));
        }
        return "child stopped unexpectedly";
    }

    static constexpr const char* kScript =
        "import sys\n"
        "import numpy as np\n"
        "from ase import Atoms\n"
        "from ase.calculators.lj import LennardJones\n"
        "atoms = Atoms('Ne5', positions=np.zeros((5, 3)), "
        "cell=[30.0, 30.0, 30.0], pbc=False)\n"
        "atoms.calc = LennardJones(epsilon=1.0, sigma=1.0, rc=30.0, "
        "smooth=False)\n"
        "stdin = sys.stdin.buffer\n"
        "stdout = sys.stdout.buffer\n"
        "stdout.write(b'R')\n"
        "stdout.flush()\n"
        "while True:\n"
        "    raw = stdin.read(15 * 8)\n"
        "    if len(raw) < 15 * 8:\n"
        "        break\n"
        "    coords = np.frombuffer(raw, dtype='<f8').copy().reshape(5, 3)\n"
        "    atoms.set_positions(coords)\n"
        "    energy = np.float64(atoms.get_potential_energy())\n"
        "    forces = np.ascontiguousarray(atoms.get_forces(), "
        "dtype='<f8').reshape(-1)\n"
        "    stdout.write(energy.tobytes())\n"
        "    stdout.write(forces.tobytes())\n"
        "    stdout.flush()\n";

    int to_child_ = -1;
    int from_child_ = -1;
    pid_t pid_ = -1;
};

}  // namespace ase_oracle
