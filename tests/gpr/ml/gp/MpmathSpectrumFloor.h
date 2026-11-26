// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Condition floor of a kernel from an 80-decimal mpmath spectrum.
// The enclosure tests bracket a schur value with the adjacent binary64
// pair of an mpmath value at the same precision. This reference is the
// same computation applied to the condition floor
//   f = s2_max * n * eps / (1 - n * eps)
// which is the s2_min = 0 case of
//   (s2_max + f) / (s2_min + f) = 1 / (n * eps).
// A retained spectrum that does not span the observations uses s2_min = 0.

#pragma once

#include <gtest/gtest.h>
#include <unistd.h>

#include <Eigen/Core>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "RunExecutable.h"

struct MpmathSpectrumFloor {
    double floor = 0.0;
    double norm2 = 0.0;
    double s2_min = 0.0;
    int n = 0;
};

// The reference needs the mpmath module of the test interpreter.
// A bare name is looked up on PATH; there is no shell to quote.
inline bool mpmathAvailable()
{
    const char* configured = std::getenv("GPR_TEST_PYTHON");
    const std::string python =
        configured != nullptr && *configured != '\0' ? configured : "python3";
    return runExecutable(python, {"-c", "import mpmath"}, "/dev/null") == 0;
}

// meson test sets GPRIDGE_REQUIRE_MPMATH. A missing module is then a failure.
// Without the variable the comparison is skipped, and a process that skipped
// one and failed nothing exits 77 so Meson records a skip rather than a pass.
inline bool& mpmathComparisonSkipped()
{
    static bool skipped = false;
    return skipped;
}

inline bool mpmathIsRequired()
{
    const char* required = std::getenv("GPRIDGE_REQUIRE_MPMATH");
    return required != nullptr && required[0] != '\0' &&
           std::strcmp(required, "0") != 0;
}

class MpmathSkipExit final : public testing::EmptyTestEventListener {
public:
    void OnTestProgramEnd(const testing::UnitTest& unit) override
    {
        if (unit.failed_test_count() != 0 || !mpmathComparisonSkipped()) return;
        _exit(77);
    }
};

inline void registerMpmathSkipExit()
{
    static const bool once = [] {
        testing::UnitTest::GetInstance()->listeners().Append(
            new MpmathSkipExit);
        return true;
    }();
    (void)once;
}

// A macro because FAIL and GTEST_SKIP return from the test, not from a
// function they are called in.
#define requireMpmathOrSkip()                                               \
    do {                                                                    \
        if (!mpmathAvailable()) {                                           \
            if (mpmathIsRequired()) {                                       \
                FAIL() << "GPRIDGE_REQUIRE_MPMATH is set and the test "     \
                          "interpreter has no mpmath module";               \
            }                                                               \
            mpmathComparisonSkipped() = true;                               \
            registerMpmathSkipExit();                                       \
            GTEST_SKIP() << "the mpmath reference needs the mpmath module"; \
        }                                                                   \
    } while (0)

inline MpmathSpectrumFloor mpmathSpectrumFloor(const Eigen::MatrixXd& kernel)
{
    // A directory of this call's own: fixed names under /tmp are shared by
    // every test process and every user of the machine.
    std::string directory_template =
        (std::filesystem::temp_directory_path() / "gpridge-mpmath-XXXXXX")
            .string();
    if (mkdtemp(directory_template.data()) == nullptr) {
        throw std::runtime_error("could not create the mpmath floor directory");
    }
    const std::filesystem::path directory(directory_template);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup()
        {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    } cleanup{directory};
    const std::string script_path = (directory / "floor.py").string();
    const std::string input_path = (directory / "floor.json").string();
    const std::string output_path = (directory / "floor.out").string();
    const std::string error_path = (directory / "floor.err").string();
    // The interpreter that has mpmath is the environment's, not always
    // /usr/bin/python3; GPR_TEST_PYTHON names another.
    const char* configured = std::getenv("GPR_TEST_PYTHON");
    const std::string python =
        configured != nullptr && *configured != '\0' ? configured : "python3";
    {
        std::ofstream script(script_path);
        script << R"PY(
import json, sys
from mpmath import mp

mp.dps = 80

payload = json.load(open(sys.argv[1]))
rows = payload["kernel"]
n = len(rows)
matrix = mp.matrix(n)
for i in range(n):
    for j in range(n):
        matrix[i, j] = mp.mpf(rows[i][j])
values = [mp.mpf(v) for v in mp.eigsy(matrix, eigvals_only=True)]
s2_max = max(values)
s2_min = min(values)
norm2 = max(abs(v) for v in values)
eps = mp.power(2, -52)
neps = n * eps
kappa = 1 / neps
floor = (s2_max - kappa * mp.mpf(0)) / (kappa - 1)
with open(sys.argv[2], "w") as out:
    out.write(float(floor).hex() + "\n")
    out.write(float(norm2).hex() + "\n")
    out.write(float(s2_min).hex() + "\n")
    out.write(str(n) + "\n")
)PY";
        if (!script) {
            throw std::runtime_error("could not write the mpmath floor script");
        }
    }
    {
        std::ofstream input(input_path);
        input << "{\"kernel\":[";
        for (Eigen::Index row = 0; row < kernel.rows(); ++row) {
            if (row) input << ',';
            input << '[';
            for (Eigen::Index col = 0; col < kernel.cols(); ++col) {
                if (col) input << ',';
                input << std::setprecision(17) << kernel(row, col);
            }
            input << ']';
        }
        input << "]}";
        if (!input) {
            throw std::runtime_error("could not write the mpmath floor kernel");
        }
    }
    const std::string command = "'" + python + "' '" + script_path + "' '" +
                                input_path + "' '" + output_path + "' >'" +
                                error_path + "' 2>&1";
    if (std::system(command.c_str()) != 0) {
        std::ifstream error(error_path);
        std::stringstream buffer;
        buffer << error.rdbuf();
        throw std::runtime_error("mpmath floor reference failed: " +
                                 buffer.str());
    }
    std::ifstream output(output_path);
    MpmathSpectrumFloor reference;
    std::string floor_hex;
    std::string norm_hex;
    std::string min_hex;
    if (!(output >> floor_hex >> norm_hex >> min_hex >> reference.n)) {
        throw std::runtime_error("mpmath floor reference returned no value");
    }
    reference.floor = std::strtod(floor_hex.c_str(), nullptr);
    reference.norm2 = std::strtod(norm_hex.c_str(), nullptr);
    reference.s2_min = std::strtod(min_hex.c_str(), nullptr);
    return reference;
}

// |delta s^2| <= n * eps * ||K||_2, and the s2_min = 0 floor is
// proportional to s2_max with factor n * eps / (1 - n * eps). The
// product is the absolute tolerance on that floor and on eps_K, which
// is a sum of residuals of the same size.
inline double spectrumFloorTolerance(const MpmathSpectrumFloor& reference)
{
    const double eps = std::numeric_limits<double>::epsilon();
    const double neps = static_cast<double>(reference.n) * eps;
    const double shift = neps * reference.norm2;
    return shift * (neps / (1.0 - neps));
}
