// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Bounds on the bordered certificate that follow from the stored kernel and
// its 80-digit mpmath spectrum alone. They repeat no step of the factor's
// derivation and call none of the library's rounding helpers, so the same
// bounds hold for the x87 long double and for double-double.
//
// Soundness. A report certifies K + s I positive definite for every s above
// the gap and every kernel within the assembly error a of the stored one.
// K_sym - a v v^T, with v a unit eigenvector of lambda_min(K_sym) and K_sym
// the exact symmetric part of the stored K, is such a kernel, so a sound gap
// is at least a - lambda_min(K_sym).
//
// Resolution. eps_K adds to a the residuals of the binary64 eigenpairs of the
// equilibrated kernel measured in the working type, the most negative of those
// eigenvalues scaled back by max_i K_ii, and working-precision terms. A
// backward-stable binary64 eigensolver leaves eigenvalues of the unit-diagonal
// kernel within about n u ||K_eq||_2 <= n^2 u of the exact ones, u = 2^-53,
// so the gap is at most
//   a (1 + 2^-40) + 4 n^2 u max_i K_ii.
// That is the eigensolver's resolution, not a pin: a gap charged at binary64
// for the whole kernel, or one that lost the max_i K_ii scale, leaves it,
// while a change by a small factor within it does not.

#pragma once

#include <Eigen/Core>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <ios>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../../../support/ExactBinary128.h"
#include "RunExecutable.h"
#include "gpr/ml/gp/ExtendedReal.h"

namespace gpr_test {

#if defined(__SIZEOF_FLOAT128__)
using EnvelopeReal = __float128;
inline bool envelopeLessEqual(EnvelopeReal a, EnvelopeReal b)
{
    return exactLessEqual(a, b);
}
#elif LDBL_MANT_DIG == 113
using EnvelopeReal = long double;
inline bool envelopeLessEqual(EnvelopeReal a, EnvelopeReal b)
{
    return exactLessEqual(a, b);
}
#else
using EnvelopeReal = long double;
inline bool envelopeLessEqual(EnvelopeReal a, EnvelopeReal b)
{
    return a <= b;
}
#endif

inline EnvelopeReal toEnvelope(double value)
{
    return static_cast<EnvelopeReal>(value);
}

inline EnvelopeReal toEnvelope(long double value)
{
    return static_cast<EnvelopeReal>(value);
}

inline EnvelopeReal toEnvelope(const gpr::extended::DoubleDouble& value)
{
    return static_cast<EnvelopeReal>(value.hi) +
           static_cast<EnvelopeReal>(value.lo);
}

struct KernelSpectrum {
    // lambda_min of the exact symmetric part lies in [lower, upper].
    double lambda_min_lower = 0.0;
    double lambda_min_upper = 0.0;
    double max_diagonal = 0.0;
    int n = 0;
};

// The binary64 neighbours of the nearest double to an 80-digit eigenvalue
// enclose the exact one. The kernel goes in as hex floats, so mpmath sees
// the stored binary64 values, and is symmetrized there exactly.
inline KernelSpectrum mpmathKernelSpectrum(const Eigen::MatrixXd& kernel)
{
    const char* python = std::getenv("GPR_MPMATH_PYTHON");
    if (python == nullptr || python[0] == '\0') {
        throw std::runtime_error(
            "GPR_MPMATH_PYTHON is unset; the bordered certificate envelope "
            "needs the Python Meson configured with the mpmath module");
    }
    std::random_device seed;
    const std::string stem = "/tmp/gpridge-mpmath-gap-" +
                             std::to_string(seed()) + "-" +
                             std::to_string(seed());
    const std::string script_path = stem + ".py";
    const std::string input_path = stem + ".in";
    const std::string output_path = stem + ".out";
    const std::string error_path = stem + ".err";
    {
        std::ofstream script(script_path);
        script << R"PY(
import sys
from mpmath import mp

mp.dps = 80
rows = [[mp.mpf(float.fromhex(h)) for h in line.split()]
        for line in open(sys.argv[1]) if line.strip()]
n = len(rows)
sym = mp.matrix(n)
for i in range(n):
    for j in range(n):
        sym[i, j] = (rows[i][j] + rows[j][i]) / 2
values = mp.eigsy(sym, eigvals_only=True)
lam = min(mp.mpf(v) for v in values)
diag = max(sym[i, i] for i in range(n))
with open(sys.argv[2], "w") as out:
    out.write(float(lam).hex() + "\n")
    out.write(float(diag).hex() + "\n")
    out.write(str(n) + "\n")
)PY";
        if (!script) throw std::runtime_error("could not write the script");
    }
    {
        std::ofstream input(input_path);
        input << std::hexfloat;
        for (Eigen::Index row = 0; row < kernel.rows(); ++row) {
            for (Eigen::Index col = 0; col < kernel.cols(); ++col)
                input << kernel(row, col) << ' ';
            input << '\n';
        }
        if (!input) throw std::runtime_error("could not write the kernel");
    }
    const int status = runExecutable(
        python, {script_path, input_path, output_path}, error_path);
    std::string lambda_hex, diag_hex;
    KernelSpectrum out;
    bool read = false;
    {
        std::ifstream output(output_path);
        read = static_cast<bool>(output >> lambda_hex >> diag_hex >> out.n);
    }
    std::string error_text;
    {
        std::ifstream error(error_path);
        std::stringstream buffer;
        buffer << error.rdbuf();
        error_text = buffer.str();
    }
    for (const std::string& path:
         {script_path, input_path, output_path, error_path})
        std::remove(path.c_str());
    if (status != 0 || !read)
        throw std::runtime_error("mpmath kernel spectrum failed: " +
                                 error_text);
    const double lambda = std::strtod(lambda_hex.c_str(), nullptr);
    const double inf = std::numeric_limits<double>::infinity();
    out.lambda_min_lower = std::nextafter(lambda, -inf);
    out.lambda_min_upper = std::nextafter(lambda, inf);
    out.max_diagonal = std::strtod(diag_hex.c_str(), nullptr);
    return out;
}

struct CertificateGapEnvelope {
    EnvelopeReal lower = 0;
    EnvelopeReal upper = 0;
};

// In the units of the stored kernel, times `scale` (y_scale^2 for a report
// in physical units), widened by 2^-50 on either side for the binary128
// rounding of these few operations and of the scale.
inline CertificateGapEnvelope certificateGapEnvelope(
    const KernelSpectrum& spectrum, double assembly_error, double scale = 1.0)
{
    const EnvelopeReal a = toEnvelope(assembly_error);
    const EnvelopeReal margin = toEnvelope(std::ldexp(1.0, -40));
    const EnvelopeReal resolution = toEnvelope(std::ldexp(4.0, -53));
    const EnvelopeReal widen = toEnvelope(std::ldexp(1.0, -50));
    const EnvelopeReal n = toEnvelope(static_cast<double>(spectrum.n));
    const EnvelopeReal s = toEnvelope(scale);
    CertificateGapEnvelope out;
    out.lower = (a - toEnvelope(spectrum.lambda_min_upper)) * s *
                (EnvelopeReal(1) - widen);
    out.upper = (a * (EnvelopeReal(1) + margin) +
                 resolution * n * n * toEnvelope(spectrum.max_diagonal)) *
                s * (EnvelopeReal(1) + widen);
    return out;
}

inline bool envelopeContains(const CertificateGapEnvelope& envelope,
                             EnvelopeReal gap)
{
    return envelopeLessEqual(envelope.lower, gap) &&
           envelopeLessEqual(gap, envelope.upper);
}

// The unit roundoff 2^-p of a working type with p significand bits.
template <typename Work>
EnvelopeReal workingUnitRoundoff()
{
    return toEnvelope(std::ldexp(1.0, -std::numeric_limits<Work>::digits));
}

}  // namespace gpr_test
