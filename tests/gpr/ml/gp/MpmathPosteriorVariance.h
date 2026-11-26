// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// 80-decimal mpmath references for posterior variance reductions. Each
// reference takes the binary64 operands a reduction reads (factor or basis,
// cross covariance, prior diagonal) as exact and evaluates the Schur
// complement once, then rounds it to the nearest binary64. The remaining
// distance of an implementation from the reference is its own rounding:
// the triangular solve or basis projection, and the reduction.
//
// There is no fallback. A missing interpreter or mpmath module throws, so a
// test that calls these fails rather than passing without a reference.

#pragma once

#include <Eigen/Core>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mpmath_posterior_variance_detail {

inline void writeMatrix(std::ostream& out, const char* name,
                        const Eigen::MatrixXd& matrix)
{
    out << '"' << name << "\":[";
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
        if (row) out << ',';
        out << '[';
        for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
            if (col) out << ',';
            out << std::setprecision(17) << matrix(row, col);
        }
        out << ']';
    }
    out << ']';
}

inline Eigen::VectorXd run(const std::string& body, const std::string& payload,
                           Eigen::Index count)
{
    std::string directory_template =
        (std::filesystem::temp_directory_path() / "gpridge-mpvar-XXXXXX")
            .string();
    if (mkdtemp(directory_template.data()) == nullptr)
        throw std::runtime_error("could not create the mpmath directory");
    const std::filesystem::path directory(directory_template);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup()
        {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    } cleanup{directory};
    const std::string script_path = (directory / "variance.py").string();
    const std::string input_path = (directory / "variance.json").string();
    const std::string output_path = (directory / "variance.out").string();
    const std::string error_path = (directory / "variance.err").string();
    {
        std::ofstream script(script_path);
        script << "import json, sys\nfrom mpmath import mp\nmp.dps = 80\n"
                  "data = json.load(open(sys.argv[1]))\n"
                  "M = lambda rows: [[mp.mpf(v) for v in r] for r in rows]\n"
               << body
               << "with open(sys.argv[2], 'w') as out:\n"
                  "    for v in result:\n"
                  "        out.write(float(v).hex() + '\\n')\n";
        if (!script)
            throw std::runtime_error("could not write the mpmath script");
    }
    {
        std::ofstream input(input_path);
        input << payload;
        if (!input)
            throw std::runtime_error("could not write the mpmath operands");
    }
    const char* configured = std::getenv("GPR_TEST_PYTHON");
    if (configured == nullptr || *configured == '\0')
        configured = std::getenv("GPR_MPMATH_PYTHON");
    const std::string python =
        configured != nullptr && *configured != '\0' ? configured : "python3";
    const std::string command = "'" + python + "' '" + script_path + "' '" +
                                input_path + "' '" + output_path + "' >'" +
                                error_path + "' 2>&1";
    if (std::system(command.c_str()) != 0) {
        std::ifstream error(error_path);
        std::stringstream buffer;
        buffer << error.rdbuf();
        throw std::runtime_error("mpmath posterior variance failed: " +
                                 buffer.str());
    }
    std::ifstream output(output_path);
    Eigen::VectorXd values(count);
    for (Eigen::Index i = 0; i < count; ++i) {
        std::string hex;
        if (!(output >> hex))
            throw std::runtime_error("mpmath returned too few variances");
        values(i) = std::strtod(hex.c_str(), nullptr);
    }
    return values;
}

}  // namespace mpmath_posterior_variance_detail

// prior_j - || L^{-1} cross_j ||^2 for a lower triangular factor L.
inline Eigen::VectorXd mpmathCholeskyPosteriorVariance(
    const Eigen::MatrixXd& factor, const Eigen::MatrixXd& cross,
    const Eigen::VectorXd& prior)
{
    if (factor.rows() != factor.cols() || factor.rows() != cross.rows() ||
        cross.cols() != prior.size())
        throw std::invalid_argument("mpmath Cholesky operands disagree");
    std::ostringstream payload;
    payload << '{';
    mpmath_posterior_variance_detail::writeMatrix(payload, "L", factor);
    payload << ',';
    mpmath_posterior_variance_detail::writeMatrix(payload, "B", cross);
    payload << ',';
    mpmath_posterior_variance_detail::writeMatrix(payload, "p",
                                                  prior.transpose());
    payload << '}';
    const std::string body = R"PY(
L = M(data["L"]); B = M(data["B"]); p = M(data["p"])[0]
n = len(L); result = []
for j in range(len(p)):
    w = []
    for i in range(n):
        s = B[i][j] - mp.fsum(L[i][k] * w[k] for k in range(i))
        w.append(s / L[i][i])
    result.append(p[j] - mp.fsum(v * v for v in w))
)PY";
    return mpmath_posterior_variance_detail::run(body, payload.str(),
                                                 prior.size());
}

// prior_j - sum_i (psi_i^T cross_j)^2 / (s_i^2 + sigma2).
inline Eigen::VectorXd mpmathRangePosteriorVariance(
    const Eigen::MatrixXd& psi, const Eigen::VectorXd& singular, double sigma2,
    const Eigen::MatrixXd& cross, const Eigen::VectorXd& prior)
{
    if (psi.rows() != cross.rows() || psi.cols() != singular.size() ||
        cross.cols() != prior.size())
        throw std::invalid_argument("mpmath range operands disagree");
    std::ostringstream payload;
    payload << '{';
    mpmath_posterior_variance_detail::writeMatrix(payload, "U", psi);
    payload << ',';
    mpmath_posterior_variance_detail::writeMatrix(payload, "s",
                                                  singular.transpose());
    payload << ',';
    mpmath_posterior_variance_detail::writeMatrix(payload, "B", cross);
    payload << ',';
    mpmath_posterior_variance_detail::writeMatrix(payload, "p",
                                                  prior.transpose());
    payload << ",\"sigma2\":" << std::setprecision(17) << sigma2 << '}';
    const std::string body = R"PY(
U = M(data["U"]); s = M(data["s"])[0]; B = M(data["B"]); p = M(data["p"])[0]
sigma2 = mp.mpf(data["sigma2"]); n = len(U); result = []
for j in range(len(p)):
    terms = []
    for i in range(len(s)):
        z = mp.fsum(U[k][i] * B[k][j] for k in range(n))
        terms.append(z * z / (s[i] * s[i] + sigma2))
    result.append(p[j] - mp.fsum(terms))
)PY";
    return mpmath_posterior_variance_detail::run(body, payload.str(),
                                                 prior.size());
}

// The range posterior variance of a basis whose columns need not be
// orthonormal: prior_j - sum_i c_i^2 / (s_i^2 + sigma2), where c is the
// coefficient vector of the exact projection of cross_j onto span(psi). It is
// found from a modified Gram-Schmidt QR of psi carried at 80 digits,
// psi = Q R and c = R^{-1} Q^T cross_j, so it shares no projection formula
// with the one- or two-pass Psi^T cross the implementations evaluate.
inline Eigen::VectorXd mpmathQrRangePosteriorVariance(
    const Eigen::MatrixXd& psi, const Eigen::VectorXd& singular, double sigma2,
    const Eigen::MatrixXd& cross, const Eigen::VectorXd& prior)
{
    if (psi.rows() != cross.rows() || psi.cols() != singular.size() ||
        cross.cols() != prior.size())
        throw std::invalid_argument("mpmath QR range operands disagree");
    std::ostringstream payload;
    payload << '{';
    mpmath_posterior_variance_detail::writeMatrix(payload, "U", psi);
    payload << ',';
    mpmath_posterior_variance_detail::writeMatrix(payload, "s",
                                                  singular.transpose());
    payload << ',';
    mpmath_posterior_variance_detail::writeMatrix(payload, "B", cross);
    payload << ',';
    mpmath_posterior_variance_detail::writeMatrix(payload, "p",
                                                  prior.transpose());
    payload << ",\"sigma2\":" << std::setprecision(17) << sigma2 << '}';
    const std::string body = R"PY(
U = M(data["U"]); s = M(data["s"])[0]; B = M(data["B"]); p = M(data["p"])[0]
sigma2 = mp.mpf(data["sigma2"]); n = len(U); r = len(s)
V = [[U[i][j] for j in range(r)] for i in range(n)]
Q = [[mp.mpf(0)] * r for _ in range(n)]
R = [[mp.mpf(0)] * r for _ in range(r)]
for j in range(r):
    R[j][j] = mp.sqrt(mp.fsum(V[i][j] ** 2 for i in range(n)))
    for i in range(n):
        Q[i][j] = V[i][j] / R[j][j]
    for k in range(j + 1, r):
        R[j][k] = mp.fsum(Q[i][j] * V[i][k] for i in range(n))
        for i in range(n):
            V[i][k] -= R[j][k] * Q[i][j]
result = []
for j in range(len(p)):
    qb = [mp.fsum(Q[i][k] * B[i][j] for i in range(n)) for k in range(r)]
    c = [mp.mpf(0)] * r
    for k in range(r - 1, -1, -1):
        c[k] = (qb[k] - mp.fsum(R[k][m] * c[m] for m in range(k + 1, r))) / R[k][k]
    result.append(p[j] - mp.fsum(c[i] ** 2 / (s[i] ** 2 + sigma2) for i in range(r)))
)PY";
    return mpmath_posterior_variance_detail::run(body, payload.str(),
                                                 prior.size());
}
